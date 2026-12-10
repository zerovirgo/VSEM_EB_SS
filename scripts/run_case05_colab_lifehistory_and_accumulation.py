"""Case 05 (6T-SRAM MEOL) Full Electron Life-History & Single-Electron +1 Image Accumulation Runner.

Runs two decoupled, physics-exact stages on Google Colab GPU (strictly T4 or L4) or local CPU:
  Stage A: High-detail Monte Carlo tracking (``record_vertices=True``, ``record_trajectories=True``,
           ``max_vertices_per_track=65536``) across grounded MD, floating Open-MD DOI3, Si3N4 SAC cap,
           buried SAC short DOI1, RMG W, and STI/Fin/SiGe regions at 800 V, 3.8 kV, and 7.5 kV.
           Extracts 100% un-clamped birth-to-death trajectories, exact timestamps, scattering processes,
           traversed media, and ``(from_volume, from_material -> to_volume, to_material)`` crossings.
  Stage B: Frame-by-frame single-electron (``1 PE/px/frame``) scanning across ``lv_800v``, ``pvc_650v``
           (with 3D Poisson ChargingSolver PVC barrier recapture), and ``hv_7500v``, accumulating
           literal ``+1`` integer electron counts per detected hit into ``uint32`` SEM matrices.
  Stage C: Exports reusable raw bundles (``case05_electron_lifehistory.h5``, Zstd Parquet tables,
           ``sample_electron_biographies.jsonl``, ``README_RAW_DATA_SCHEMA.md``) and
           ``case05_animation_payload.json.gz``, syncing in-place to Google Drive when configured.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_g10e_wide_case_worker import (  # noqa: E402
    _extract_pvc_barrier_map_V,
    _make_clean_detectors,
    _make_g10e_collection_field,
)
from vsem_eb_ss.beam import BeamConfig, ScanConfig, ScanPattern, generate_beam_events  # noqa: E402
from vsem_eb_ss.charging import ChargingSolver  # noqa: E402
from vsem_eb_ss.core.backend import get_backend_info  # noqa: E402
from vsem_eb_ss.core.schema import BeamEvent  # noqa: E402
from vsem_eb_ss.geometry.sram_cases import (  # noqa: E402
    SRAMMEOLSpecimen,
    build_sram_chamber_geometry,
)
from vsem_eb_ss.pipeline import (  # noqa: E402
    PipelineConfig,
    SimulationPipeline,
    SingleElectronImageAccumulator,
    export_lifehistory_raw_bundle,
    extract_full_life_history,
    write_bytes_inplace_preserve_drive_id,
)
from vsem_eb_ss.transport import TransportEngine  # noqa: E402

FOV_NM = 540.0
BEAM_Z_NM = 210.0
R_CH_NM = 1530.0
WD_NM = 260.0

CASE05_SAMPLE_SITES: list[tuple[str, float, float]] = [
    ("Grounded_W_MD_Q", 0.0, 0.0),
    ("Grounded_W_MD_Left", -50.0, 20.0),
    ("DOI3_Floating_OpenMD_N", 0.0, 76.0),
    ("DOI3_Floating_OpenMD_SW", -200.0, -126.0),
    ("Si3N4_SAC_Cap_Bridge", 25.0, 15.0),
    ("DOI1_Buried_SAC_Short", 66.0, -57.0),
    ("STI_SiO2_Active_Fin", -37.0, -45.0),
    ("SiGe_S_D_Edge_RMG", 112.0, 40.0),
]

CONDITIONS_SPEC: list[dict[str, Any]] = [
    {
        "id": "lv_800v",
        "label": "800 V 接地表面 CMP 形貌 SE",
        "energy_eV": 800.0,
        "extractor_V_nm": -0.010,
        "is_pvc": False,
        "current_pA": 2.6,
        "dwell_ns": 75.0,
        "r_ko_nm": 12.1,
    },
    {
        "id": "pvc_650v",
        "label": "650 V 低壓預充電 MEOL PVC",
        "energy_eV": 650.0,
        "extractor_V_nm": -0.012,
        "is_pvc": True,
        "current_pA": 2.6,
        "dwell_ns": 75.0,
        "r_ko_nm": 9.8,
    },
    {
        "id": "hv_7500v",
        "label": "7.5 kV 高能透視埋藏 Gate-MD SAC 短路",
        "energy_eV": 7500.0,
        "extractor_V_nm": -0.008,
        "is_pvc": False,
        "current_pA": 1.6,
        "dwell_ns": 55.0,
        "r_ko_nm": 919.0,
    },
]


def _flush_status(
    out_dir: Path,
    drive_sync_dir: Path | None,
    payload: dict[str, Any],
) -> None:
    payload["updated_at_epoch"] = round(time.time(), 2)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    (out_dir / "case05_lifehistory_status.json").write_bytes(raw)
    if drive_sync_dir is not None:
        write_bytes_inplace_preserve_drive_id(drive_sync_dir / "case05_lifehistory_status.json", raw)


def _enforce_gpu_tier(backend_arg: str, *, colab_mode: bool) -> tuple[str, str]:
    info = get_backend_info(backend_arg)
    dev_upper = (info.device_name or "").upper()
    if any(forbidden in dev_upper for forbidden in ("A100", "H100", "V100")):
        raise RuntimeError(
            f"Forbidden GPU tier {info.device_name!r} detected! Per compute policy, switch Colab runtime to T4 or L4 only."
        )
    if colab_mode:
        if info.active_backend != "cuda":
            raise RuntimeError(
                "Colab GPU mode (--colab-mode) requires active CUDA GPU (Tesla T4 or NVIDIA L4), got CPU."
            )
        if "T4" not in dev_upper and "L4" not in dev_upper:
            raise RuntimeError(
                f"Colab GPU mode strictly allows ONLY T4 or L4 GPU; detected {info.device_name!r}."
            )
    return info.active_backend, (info.device_name or "CPU")


def _build_stage_a_events(
    *,
    nx: int,
    ny: int,
    n_total: int,
    rng: np.random.Generator,
) -> list[BeamEvent]:
    """Build stratified BeamEvents spanning key Case 05 regions & 800 / 3800 / 7500 eV energies."""
    energies = (800.0, 3800.0, 7500.0)
    events: list[BeamEvent] = []
    px_nm = FOV_NM / float(nx)
    for idx in range(n_total):
        site_name, sx, sy = CASE05_SAMPLE_SITES[idx % len(CASE05_SAMPLE_SITES)]
        _ = site_name
        e0 = energies[(idx // len(CASE05_SAMPLE_SITES)) % len(energies)]
        jx = float(rng.normal(0.0, 1.2))
        jy = float(rng.normal(0.0, 1.2))
        x = float(np.clip(sx + jx, -0.49 * FOV_NM, 0.49 * FOV_NM))
        y = float(np.clip(sy + jy, -0.49 * FOV_NM, 0.49 * FOV_NM))
        ix = int(np.clip(np.floor((x + 0.5 * FOV_NM) / px_nm), 0, nx - 1))
        iy = int(np.clip(np.floor((y + 0.5 * FOV_NM) / px_nm), 0, ny - 1))
        events.append(
            BeamEvent(
                event_id=idx,
                pixel_ix=ix,
                pixel_iy=iy,
                scan_time_ns=idx * 80.0,
                pos_nm=np.array([x, y, BEAM_Z_NM], dtype=np.float64),
                dir=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                energy_eV=e0,
                beam_current_pA=3.0,
                dwell_time_ns=80.0,
            )
        )
    return events


def _downsample_unclamped_polyline(
    pts: np.ndarray,
    tms: np.ndarray,
    engs: np.ndarray,
    important_times: set[float],
    max_pts: int = 84,
) -> list[list[float]]:
    """Preserve exact start, interface-crossing times, turning extrema, and end without clipping coords."""
    n = pts.shape[0]
    if n == 0:
        return []
    keep_idx: set[int] = {0, n - 1}
    # Match exact interface crossing & terminal timestamps to nearest polyline sample
    for t_imp in important_times:
        if n > 2:
            near = int(np.argmin(np.abs(tms - t_imp)))
            keep_idx.add(near)
    if n <= max_pts:
        keep_idx.update(range(n))
    else:
        # Preserve z extrema and spread uniform interior budget
        keep_idx.add(int(np.argmin(pts[:, 2])))
        keep_idx.add(int(np.argmax(pts[:, 2])))
        keep_idx.add(int(np.argmin(pts[:, 0])))
        keep_idx.add(int(np.argmax(pts[:, 0])))
        for k in np.linspace(0, n - 1, num=max(2, max_pts - len(keep_idx)), dtype=int):
            keep_idx.add(int(k))

    ordered = sorted(keep_idx)
    return [
        [
            round(float(pts[i, 0]), 2),
            round(float(pts[i, 1]), 2),
            round(float(pts[i, 2]), 2),
            round(float(tms[i]), 5),
            round(float(engs[i]), 2),
        ]
        for i in ordered
    ]


def _build_curated_tracks_for_animation(
    dataset: Any,
    max_curated: int = 210,
) -> list[dict[str, Any]]:
    """Select stratified real tracks across all species & detector/escape fates with un-clamped polylines."""
    tr = dataset.tracks
    le = dataset.life_events
    ic = dataset.interface_crossings
    tp = dataset.trajectory_points

    ev_rows_by_tid: dict[int, list[int]] = defaultdict(list)
    for i, tid in enumerate(le["track_id"]):
        ev_rows_by_tid[int(tid)].append(i)

    ic_rows_by_tid: dict[int, list[int]] = defaultdict(list)
    for i, tid in enumerate(ic["track_id"]):
        ic_rows_by_tid[int(tid)].append(i)

    pt_slices_by_tid: dict[int, tuple[int, int]] = {}
    if len(tp["track_id"]) > 0:
        tids_arr = tp["track_id"]
        start = 0
        for i in range(1, len(tids_arr) + 1):
            if i == len(tids_arr) or int(tids_arr[i]) != int(tids_arr[start]):
                pt_slices_by_tid[int(tids_arr[start])] = (start, i)
                start = i

    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx in range(len(tr["track_id"])):
        sp = str(tr["species"][idx])
        fate = str(tr["fate"][idx])
        tid = int(tr["track_id"][idx])
        if tid not in pt_slices_by_tid:
            continue
        p0, p1 = pt_slices_by_tid[tid]
        if p1 - p0 < 2:
            continue
        buckets[(sp, fate)].append(idx)

    selected_indices: list[int] = []
    # Prioritize detector hits and escaped tracks first, plus representative trapped/absorbed
    def _bucket_priority(item: tuple[tuple[str, str], list[int]]) -> tuple[int, str, str]:
        (sp, fate), _ = item
        prio = 0 if fate.startswith("det_") else (1 if fate == "escaped_world" else 2)
        return (prio, sp, fate)

    sorted_keys = [k for k, _ in sorted(buckets.items(), key=_bucket_priority)]
    pos_map = {k: 0 for k in sorted_keys}
    while len(selected_indices) < max_curated:
        added = False
        for k in sorted_keys:
            lst = buckets[k]
            cur_i = pos_map[k]
            if cur_i < len(lst):
                selected_indices.append(lst[cur_i])
                pos_map[k] = cur_i + 1
                added = True
                if len(selected_indices) >= max_curated:
                    break
        if not added:
            break

    curated: list[dict[str, Any]] = []
    for row_i in selected_indices:
        tid = int(tr["track_id"][row_i])
        p0, p1 = pt_slices_by_tid[tid]
        pts = np.column_stack(
            (tp["x_nm"][p0:p1], tp["y_nm"][p0:p1], tp["z_nm"][p0:p1])
        )
        tms = tp["time_ns"][p0:p1]
        engs = tp["energy_eV"][p0:p1]

        ic_list: list[list[Any]] = []
        imp_times: set[float] = set()
        for ir in ic_rows_by_tid.get(tid, []):
            it = float(ic["time_ns"][ir])
            imp_times.add(it)
            ic_list.append(
                [
                    round(it, 5),
                    round(float(ic["x_nm"][ir]), 2),
                    round(float(ic["y_nm"][ir]), 2),
                    round(float(ic["z_nm"][ir]), 2),
                    str(ic["from_volume"][ir]),
                    str(ic["from_material"][ir]),
                    str(ic["to_volume"][ir]),
                    str(ic["to_material"][ir]),
                    str(ic["process_type"][ir]),
                ]
            )

        ev_list: list[list[Any]] = []
        for er in ev_rows_by_tid.get(tid, [])[:160]:
            ev_list.append(
                [
                    int(le["step_seq"][er]),
                    round(float(le["time_ns"][er]), 5),
                    round(float(le["x_nm"][er]), 2),
                    round(float(le["y_nm"][er]), 2),
                    round(float(le["z_nm"][er]), 2),
                    str(le["event_kind"][er]),
                    str(le["process_type"][er]),
                    round(float(le["energy_before_eV"][er]), 2),
                    round(float(le["energy_after_eV"][er]), 2),
                    str(le["from_material"][er]),
                    str(le["to_material"][er]),
                ]
            )

        poly = _downsample_unclamped_polyline(pts, tms, engs, imp_times, max_pts=84)
        curated.append(
            {
                "track_id": tid,
                "parent_track_id": int(tr["parent_track_id"][row_i]),
                "event_id": int(tr["event_id"][row_i]),
                "generation": int(tr["generation"][row_i]),
                "sp": str(tr["species"][row_i]),
                "fg": str(tr["fate"][row_i]),
                "fate_label": str(tr["fate_label"][row_i]),
                "det": str(tr["detector_name"][row_i]),
                "det_id": int(tr["detector_id"][row_i]),
                "seg_id": int(tr["segment_id"][row_i]),
                "e0": round(float(tr["initial_energy_eV"][row_i]), 2),
                "e1": round(float(tr["exit_energy_eV"][row_i]), 2),
                "t0": round(float(tr["birth_time_ns"][row_i]), 5),
                "t1": round(float(tr["end_time_ns"][row_i]), 5),
                "len_nm": round(float(tr["path_length_nm"][row_i]), 2),
                "orig_vol": str(tr["origin_volume"][row_i]),
                "orig_mat": str(tr["origin_material"][row_i]),
                "term_vol": str(tr["terminal_volume"][row_i]),
                "term_mat": str(tr["terminal_material"][row_i]),
                "media": str(tr["media_sequence"][row_i]),
                "n_ic": int(tr["n_interface_crossings"][row_i]),
                "pts": poly,
                "interfaces": ic_list,
                "events": ev_list,
            }
        )
    return curated


def _sample_hit_stream_for_animation(
    stream: dict[str, np.ndarray],
    max_hits: int = 12000,
) -> list[list[Any]]:
    n_tot = len(stream["hit_seq"])
    if n_tot == 0:
        return []
    if n_tot <= max_hits:
        indices = np.arange(n_tot, dtype=np.int64)
    else:
        # Preserve dense first 4,000 hits so earliest +1 arrival pixels animate authentically,
        # then stride cleanly across the rest of the frames.
        head = min(4000, max_hits // 3)
        tail_n = max_hits - head
        tail_idx = np.linspace(head, n_tot - 1, num=tail_n, dtype=np.int64)
        indices = np.concatenate((np.arange(head, dtype=np.int64), tail_idx))

    out: list[list[Any]] = []
    for i in indices:
        out.append(
            [
                int(stream["hit_seq"][i]),
                int(stream["frame_idx"][i]),
                int(stream["display_row"][i]),
                int(stream["display_col"][i]),
                int(stream["detector_id"][i]),
                int(stream["segment_id"][i]),
                int(stream["species_id"][i]),
                round(float(stream["entry_energy_eV"][i]), 2),
                round(float(stream["hit_time_ns"][i]), 4),
            ]
        )
    return out


def run_case05_pipeline(
    *,
    out_dir: Path,
    drive_sync_dir: Path | None = None,
    colab_mode: bool = False,
    smoke_local: bool = False,
    backend_arg: str = "auto",
    frames_override: int = 0,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    active_backend, device_name = _enforce_gpu_tier(backend_arg, colab_mode=colab_mode)
    is_l4 = "L4" in device_name.upper()

    nx = 32 if smoke_local else 224
    ny = 32 if smoke_local else 224
    stage_a_n_pes = 72 if smoke_local else 960

    status: dict[str, Any] = {
        "state": "RUNNING",
        "step": "init_geometry",
        "backend": active_backend,
        "device_name": device_name,
        "colab_mode": colab_mode,
        "smoke_local": smoke_local,
        "nx": nx,
        "ny": ny,
        "stage_a_pes": stage_a_n_pes,
        "conditions_completed": [],
        "current_condition": "",
        "elapsed_s": 0.0,
    }
    _flush_status(out_dir, drive_sync_dir, status)

    print(
        f"[Case 05 LifeHistory] backend={active_backend} ({device_name}) | "
        f"grid={nx}x{ny} | Stage-A PEs={stage_a_n_pes}",
        flush=True,
    )

    spec = SRAMMEOLSpecimen(lx_nm=580.0, ly_nm=580.0)
    geo = build_sram_chamber_geometry(spec, chamber_model="g10e", verify_overlaps=False)
    compiled_geo = geo.compile()
    em_stage_a = _make_g10e_collection_field(
        R_CH_NM, WD_NM, etd_bias_V=220.0, b0_T=0.042, extractor_V_nm=-0.010
    )

    # ------------------------------------------------------------------
    # Stage A: Complete un-clamped per-electron birth-to-death tracking
    # ------------------------------------------------------------------
    status["step"] = "stage_a_full_lifehistory"
    status["elapsed_s"] = round(time.perf_counter() - t0_wall, 1)
    _flush_status(out_dir, drive_sync_dir, status)

    rng = np.random.default_rng(5405)
    stage_a_events = _build_stage_a_events(nx=nx, ny=ny, n_total=stage_a_n_pes, rng=rng)
    eng_a = TransportEngine(
        seed=5405,
        min_energy_eV=1.0,
        max_generation=8,
        enable_auger=True,
        enable_xray=True,
        enable_brem=True,
        record_vertices=True,
        max_vertices_per_track=16384 if smoke_local else 65536,
    )
    t_a0 = time.perf_counter()
    res_a = eng_a.run(
        compiled_geo,
        stage_a_events,
        em_field=em_stage_a,
        backend=active_backend,
        record_trajectories=True,
    )
    dataset = extract_full_life_history(
        res_a,
        stage_a_events,
        compiled_geo,
        include_trajectory_points=True,
        max_biography_samples=160 if smoke_local else 320,
    )
    t_a_elapsed = time.perf_counter() - t_a0
    print(
        f"[Stage A Done in {t_a_elapsed:.1f}s] tracks={len(dataset.tracks['track_id'])}, "
        f"events={len(dataset.life_events['track_id'])}, "
        f"interfaces={len(dataset.interface_crossings['track_id'])}, "
        f"traj_pts={len(dataset.trajectory_points['track_id'])}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Pre-charge 3D Poisson solve for PVC condition
    # ------------------------------------------------------------------
    status["step"] = "stage_b_pvc_precharge"
    status["elapsed_s"] = round(time.perf_counter() - t0_wall, 1)
    _flush_status(out_dir, drive_sync_dir, status)

    dets = _make_clean_detectors()
    charging_solver = ChargingSolver(
        grid_shape=(20, 20, 18),
        domain_min_nm=(-285.0, -285.0, -155.0),
        domain_max_nm=(285.0, 285.0, 75.0),
    )
    pre_eng = TransportEngine(
        seed=5411,
        min_energy_eV=4.5,
        max_generation=2,
        enable_auger=False,
        enable_xray=False,
        enable_brem=False,
        record_vertices=False,
        charging_update_interval_events=140,
    )
    pre_scan = ScanConfig(
        nx=12,
        ny=12,
        pixel_size_nm=FOV_NM / 12.0,
        dwell_time_ns=65.0,
        beam_current_pA=4.5,
        n_frames=1,
        origin_nm=(-0.5 * FOV_NM, -0.5 * FOV_NM),
    )
    SimulationPipeline(
        geometry=compiled_geo,
        charging_solver=charging_solver,
        em_field=None,
        transport_engine=pre_eng,
    ).run_all(
        PipelineConfig(
            geometry=compiled_geo,
            beam_config=BeamConfig(
                energy_eV=650.0,
                beam_current_pA=4.5,
                probe_diameter_nm=1.5,
                emission_z_nm=BEAM_Z_NM,
            ),
            beam_z_nm=BEAM_Z_NM,
            scan_config=pre_scan,
            detectors=dets,
            em_field=None,
            record_trajectories=False,
            backend=active_backend,
            seed=5411,
        )
    )

    px_nm = FOV_NM / float(nx)
    xs_grid = -0.5 * FOV_NM + (np.arange(nx, dtype=np.float64) + 0.5) * px_nm
    ys_grid = -0.5 * FOV_NM + (np.arange(ny, dtype=np.float64) + 0.5) * px_nm
    pvc_barrier_map = _extract_pvc_barrier_map_V(
        geo, charging_solver, xs_grid, ys_grid, extractor_V_nm=-0.012
    )

    # ------------------------------------------------------------------
    # Stage B: Frame-by-frame single-electron (+1) accumulation per cond
    # ------------------------------------------------------------------
    snap_set = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64)
    accum_map: dict[str, SingleElectronImageAccumulator] = {}

    # Reuse one TransportEngine across all Stage-B frames so compiled_materials & JIT caches persist
    f_eng = TransportEngine(
        seed=70000,
        min_energy_eV=4.5,
        max_generation=2,
        enable_auger=False,
        enable_xray=False,
        enable_brem=False,
        record_vertices=False,
    )

    # Budget total GPU simulation runtime <= 1560 s (26 min)
    total_wall_budget_s = 1560.0
    calibrated_budget = False
    target_frames_by_cond: dict[str, int] = {}
    if smoke_local:
        target_frames_by_cond = {"lv_800v": 4, "pvc_650v": 2, "hv_7500v": 2}
    elif frames_override > 0:
        for c in CONDITIONS_SPEC:
            target_frames_by_cond[c["id"]] = int(frames_override)
    else:
        target_frames_by_cond = (
            {"lv_800v": 48, "pvc_650v": 24, "hv_7500v": 24}
            if is_l4
            else {"lv_800v": 28, "pvc_650v": 16, "hv_7500v": 16}
        )

    for cond_idx, cond in enumerate(CONDITIONS_SPEC):
        cid = str(cond["id"])
        e0 = float(cond["energy_eV"])
        ext_V_nm = float(cond["extractor_V_nm"])
        ext_gain_eV = abs(ext_V_nm) * WD_NM
        use_pvc = bool(cond["is_pvc"])
        em_c = _make_g10e_collection_field(
            R_CH_NM, WD_NM, etd_bias_V=220.0, b0_T=0.042, extractor_V_nm=ext_V_nm
        )
        b_cfg = BeamConfig(
            energy_eV=e0,
            beam_current_pA=float(cond["current_pA"]),
            probe_diameter_nm=1.4 if e0 < 1200 else 1.8,
            emission_z_nm=BEAM_Z_NM,
        )

        n_frames = target_frames_by_cond[cid]
        acc = SingleElectronImageAccumulator(
            nx, ny, fov_x_nm=FOV_NM, fov_y_nm=FOV_NM, snapshot_frames=snap_set
        )
        accum_map[cid] = acc

        cond_scan = ScanConfig(
            nx=nx,
            ny=ny,
            pixel_size_nm=px_nm,
            dwell_time_ns=float(cond["dwell_ns"]),
            beam_current_pA=float(cond["current_pA"]),
            pattern=ScanPattern.RASTER,
            n_frames=1,
            origin_nm=(-0.5 * FOV_NM, -0.5 * FOV_NM),
            seed=5420 + cond_idx,
        )

        status["step"] = f"stage_b_{cid}"
        status["current_condition"] = cid
        status["target_frames"] = n_frames
        status["frames_done"] = 0
        _flush_status(out_dir, drive_sync_dir, status)

        f_idx = 0
        frame_times: list[float] = []
        while f_idx < n_frames:
            tf0 = time.perf_counter()
            frame_rng = np.random.default_rng(70000 + cond_idx * 1000 + f_idx)
            f_events = generate_beam_events(
                cond_scan,
                beam_optics=b_cfg,
                energy_eV=e0,
                z_start_nm=BEAM_Z_NM,
                fixed_electrons_per_pixel=1,
                frame_overhead_ns=float(f_idx) * float(nx * ny) * float(cond["dwell_ns"]),
                rng=frame_rng,
            )
            f_eng.seed = 70000 + cond_idx * 1000 + f_idx
            f_res = f_eng.run(
                compiled_geo,
                f_events,
                em_field=em_c,
                backend=active_backend,
                record_trajectories=False,
            )
            acc.add_frame_hits(
                f_res.detector_hits,
                frame_idx=f_idx,
                pvc_barrier_map_V=pvc_barrier_map if use_pvc else None,
                extractor_gain_eV=ext_gain_eV,
                etd_bias_V=220.0,
                r_ch_nm=R_CH_NM,
                wd_nm=WD_NM,
                extractor_V_nm=ext_V_nm,
                se_spec_energy_cutoff_eV=50.0,
                n_events_in_frame=len(f_events),
                n_tracks_in_frame=len(f_res.tracks),
            )
            dt_f = time.perf_counter() - tf0
            frame_times.append(dt_f)
            f_idx += 1

            # Dynamic time-budget calibration after 2 warm-up frames on condition 0
            if (
                not smoke_local
                and frames_override <= 0
                and not calibrated_budget
                and cond_idx == 0
                and f_idx == 2
            ):
                calibrated_budget = True
                avg_s = max(0.2, float(np.mean(frame_times)))
                rem_s = max(180.0, total_wall_budget_s - (time.perf_counter() - t0_wall) - 90.0)
                max_total_frames = max(24, int(rem_s / avg_s))
                desired_tot = sum(target_frames_by_cond.values()) - 2
                if desired_tot > max_total_frames:
                    scale = max_total_frames / float(desired_tot)
                    target_frames_by_cond["lv_800v"] = max(12, int(target_frames_by_cond["lv_800v"] * scale))
                    target_frames_by_cond["pvc_650v"] = max(8, int(target_frames_by_cond["pvc_650v"] * scale))
                    target_frames_by_cond["hv_7500v"] = max(8, int(target_frames_by_cond["hv_7500v"] * scale))
                    n_frames = target_frames_by_cond[cid]
                    status["target_frames"] = n_frames
                print(
                    f"[Auto-Calibrated Budget] {avg_s:.2f}s/frame -> plan {target_frames_by_cond}",
                    flush=True,
                )

            if (f_idx % 2 == 0) or f_idx == n_frames:
                status["frames_done"] = f_idx
                status["hits_recorded_cond"] = acc.total_hits_recorded
                status["elapsed_s"] = round(time.perf_counter() - t0_wall, 1)
                _flush_status(out_dir, drive_sync_dir, status)
                print(
                    f"  [{cid}] frame {f_idx}/{n_frames} | +{acc.total_hits_recorded:,} hits | "
                    f"{dt_f:.2f}s/frame | total={status['elapsed_s']:.0f}s",
                    flush=True,
                )

        # Ensure the exact final frame is stored in snapshots
        if acc.frames_completed not in acc.snapshots:
            acc.snapshots[acc.frames_completed] = {k: v.copy() for k, v in acc.counts.items()}
        status["conditions_completed"].append(cid)

    # ------------------------------------------------------------------
    # Stage C: Export HDF5/Parquet raw bundle + JSON.gz animation payload
    # ------------------------------------------------------------------
    status["step"] = "stage_c_export_raw_and_payload"
    status["elapsed_s"] = round(time.perf_counter() - t0_wall, 1)
    _flush_status(out_dir, drive_sync_dir, status)

    species_counts = dict(Counter(dataset.tracks["species"].tolist()))
    fate_counts = dict(Counter(dataset.tracks["fate"].tolist()))
    det_counts = dict(Counter(dataset.tracks["detector_name"].tolist()))
    meta = {
        "case_id": "05_sram_meol_post_mg",
        "title": "Case 5: 3×3 6T-SRAM MEOL Full Electron Life-History & +1 Pixel Accumulation",
        "fov_nm": FOV_NM,
        "nx": nx,
        "ny": ny,
        "pixel_size_nm": round(px_nm, 4),
        "backend": active_backend,
        "device_name": device_name,
        "stage_a_pes": stage_a_n_pes,
        "n_tracks": int(len(dataset.tracks["track_id"])),
        "n_life_events": int(len(dataset.life_events["track_id"])),
        "n_interface_crossings": int(len(dataset.interface_crossings["track_id"])),
        "n_trajectory_points": int(len(dataset.trajectory_points["track_id"])),
        "species_counts": species_counts,
        "fate_counts": fate_counts,
        "detector_counts": det_counts,
        "frames_per_condition": target_frames_by_cond,
        "hits_per_condition": {cid: acc.total_hits_recorded for cid, acc in accum_map.items()},
    }

    export_paths = export_lifehistory_raw_bundle(
        out_dir,
        dataset,
        accum_map,
        metadata=meta,
        inplace_sync_dir=drive_sync_dir,
    )

    # Extract active 3D detector sensor cores from volumes_meta for exact unified projection
    det_vols = [
        v for v in dataset.volumes_meta
        if (
            v["role"] == "DETECTOR"
            or any(k in str(v["volume_name"]) for k in ("InLens_Detector", "BSE_Seg_R0_", "BSE_LowAngle", "ETD_Scintillator", "ETD_CollectorGrid"))
        )
        and not any(s in str(v["volume_name"]) for s in ("Carrier", "Housing", "LightGuide", "BeamBooster"))
    ]
    curated_tracks = _build_curated_tracks_for_animation(dataset, max_curated=210)

    cond_payloads: list[dict[str, Any]] = []
    channels_to_keep = (
        "All_Detected",
        "InLens_SE",
        "InLens_BSE_50V",
        "InLens_Total",
        "ETD",
        "BSE_Annular",
        "BSE_Low",
    )
    for cond in CONDITIONS_SPEC:
        cid = str(cond["id"])
        acc = accum_map[cid]
        stream = acc.finalize_hit_stream()
        snaps_out: dict[str, dict[str, list[int]]] = {}
        for f_num in sorted(acc.snapshots.keys()):
            snaps_out[str(f_num)] = {
                ch: acc.snapshots[f_num][ch].ravel().astype(int).tolist()
                for ch in channels_to_keep
                if ch in acc.snapshots[f_num]
            }
        final_out = {
            ch: acc.counts[ch].ravel().astype(int).tolist()
            for ch in channels_to_keep
            if ch in acc.counts
        }
        cond_payloads.append(
            {
                **cond,
                "nx": nx,
                "ny": ny,
                "frames_completed": acc.frames_completed,
                "total_hits": acc.total_hits_recorded,
                "channel_totals": {ch: int(acc.counts[ch].sum()) for ch in channels_to_keep if ch in acc.counts},
                "final_counts": final_out,
                "snapshots": snaps_out,
                "hit_stream_sample": _sample_hit_stream_for_animation(stream, max_hits=12000),
            }
        )

    anim_payload = {
        "metadata": meta,
        "detector_volumes": det_vols,
        "curated_tracks": curated_tracks,
        "biographies_sample": dataset.biographies_sample[:120],
        "conditions": cond_payloads,
    }
    payload_path = out_dir / "case05_animation_payload.json.gz"
    payload_bytes = gzip.compress(json.dumps(anim_payload, ensure_ascii=False).encode("utf-8"), compresslevel=6)
    payload_path.write_bytes(payload_bytes)
    if drive_sync_dir is not None:
        write_bytes_inplace_preserve_drive_id(drive_sync_dir / "case05_animation_payload.json.gz", payload_path)

    status["state"] = "COMPLETED"
    status["step"] = "completed"
    status["elapsed_s"] = round(time.perf_counter() - t0_wall, 1)
    status["outputs"] = {
        "h5": str(export_paths["h5"]),
        "parquet_tar": str(export_paths["parquet_tar"]),
        "bio_jsonl": str(export_paths["bio_jsonl"]),
        "anim_payload_gz": str(payload_path),
    }
    status["metadata"] = meta
    _flush_status(out_dir, drive_sync_dir, status)
    print(
        f"[Case 05 LifeHistory COMPLETE in {status['elapsed_s']}s] "
        f"HDF5={export_paths['h5'].stat().st_size / 1e6:.2f} MB | "
        f"PayloadGZ={payload_path.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )
    return status


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Case 05 full un-clamped per-electron life history and +1 electron accumulation."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for raw HDF5/Parquet and payload.")
    parser.add_argument(
        "--drive-sync-dir",
        type=Path,
        default=None,
        help="Optional Google Drive checkpoint folder for in-place O_TRUNC + fsync updates.",
    )
    parser.add_argument(
        "--colab-mode",
        action="store_true",
        help="Enforce CUDA T4/L4 GPU only (224x224 high-res) and abort on CPU or A100/H100/V100.",
    )
    parser.add_argument(
        "--smoke-local",
        action="store_true",
        help="Fast CPU smoke dataset (32x32 4/2/2 frames + 72 Stage-A PEs) for tests & visual inspection.",
    )
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--frames-override", type=int, default=0)
    args = parser.parse_args()

    run_case05_pipeline(
        out_dir=args.out_dir,
        drive_sync_dir=args.drive_sync_dir,
        colab_mode=args.colab_mode,
        smoke_local=args.smoke_local,
        backend_arg=args.backend,
        frames_override=args.frames_override,
    )


if __name__ == "__main__":
    main()
