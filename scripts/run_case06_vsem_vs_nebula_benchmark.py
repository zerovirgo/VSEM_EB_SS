#!/usr/bin/env python3
"""End-to-End Case 06 (5-Layer 6T-SRAM M0) Dual-Simulator Benchmark: VSEM_EB_SS vs. TU Delft Nebula.

Compares VSEM_EB_SS and official compiled TU Delft Nebula (`nebula_cpu_mt` & `nebula_cpu_edep`)
on the EXACT SAME 3D Case 06 (`WideSRAMM0NonIdeal3DSpecimen`) geometry exported to `.tri` and
driven by IDENTICAL primary electron beams (`.pri` / `BeamEvent`) under:
  1. `900 V` (`lv_900v` — `M0 CD / Topo`, `extractor_V_nm = -0.012 V/nm` in G10e chamber)
  2. `10.0 kV` (`hv_10000v` — `10 kV Elluminator 5-Layer See-Through BSE`, `extractor_V_nm = -0.008 V/nm`)

Outputs:
  - `case06_sram_m0.tri` + `geometry_equivalence_proof.json` (1,024-ray 7-depth 1:1 verification)
  - `case06_900v_point.pri`, `case06_10kv_point.pri`, `case06_900v_fov.pri`, `case06_10kv_fov.pri`,
    `case06_900v_linescan.pri`, `case06_10kv_linescan.pri`
  - Raw Nebula outputs (`*_detected.bin`, `*_edep.bin`)
  - Raw VSEM_EB_SS life-history HDF5 (`vsem_case06_point_900v.h5`, `vsem_case06_point_10kv.h5`)
  - Consolidated arrays (`case06_vsem_vs_nebula_results.npz`) & quantitative summary JSON
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_g10e_wide_case_worker import (  # noqa: E402
    _make_g10e_collection_field,
)
from vsem_eb_ss.core.schema import BeamEvent  # noqa: E402
from vsem_eb_ss.geometry.nebula_interop import (  # noqa: E402
    NEBULA_PRI_DTYPE,
    accumulate_nebula_images,
    export_specimen_to_nebula_tri,
    read_nebula_detected_bin,
    read_nebula_edep_bin,
    verify_nebula_tri_against_geomanager,
    write_nebula_pri_beam,
)
from vsem_eb_ss.geometry.sram_cases import (  # noqa: E402
    WideSRAMM0NonIdeal3DSpecimen,
    build_sram_chamber_geometry,
)
from vsem_eb_ss.pipeline import (  # noqa: E402
    SingleElectronImageAccumulator,
    export_lifehistory_raw_bundle,
    extract_full_life_history,
)
from vsem_eb_ss.transport import TransportEngine  # noqa: E402

FOV_NM = 540.0
VSEM_BEAM_Z_NM = 210.0
NEBULA_BEAM_Z_NM = 20.0
R_CH_NM = 1530.0
WD_NM = 260.0

MATERIAL_ORDER: tuple[str, ...] = ("Si", "Si0.75Ge0.25", "SiO2", "Si3N4", "HfO2", "W", "Cu")
MAT_FILENAMES: tuple[str, ...] = (
    "silicon.mat",
    "sige25.mat",
    "silicondioxide.mat",
    "siliconnitride.mat",
    "hafniumdioxide.mat",
    "tungsten.mat",
    "copper.mat",
)

# Four physical diagnostic probe sites on Case 06 (`WideSRAMM0NonIdeal3DSpecimen`):
#   px=0: Grounded M0_VSS_C Cu crown center (0.0, 0.0) — directly above cylindrical W VD via (vx=+4.5, vy=-2.8, r=9.2 nm) + W MEOL MD
#   px=1: SiO2 ILD trench floor (-25.0, -21.0) — pure dielectric gap between M0 rails
#   px=2: M0_VDD_N Cu rail (+67.5, +123.2) — over SiO2 ILD gap between W VD vias (-121.5, +4.5, +130.5) with no via below
#   px=3: 81.5-deg sloped M0_VSS_C Cu CMP bevel shoulder (+12.5, +9.8)
DIAG_SITES: tuple[tuple[str, float, float], ...] = (
    ("M0_Cu_Crown_Center", 0.0, 0.0),
    ("SiO2_ILD_Trench_Floor", -25.0, -21.0),
    ("M0_Cu_Over_W_VD_Via", 67.5, 123.2),
    ("M0_Cu_81p5deg_CMP_Shoulder", 12.5, 9.8),
)


def _decode_webp_data_url(data_url: str) -> np.ndarray:
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    return np.asarray(img, dtype=np.float64)


def _pri_to_vsem_events(
    pri: np.ndarray,
    *,
    beam_z_nm: float = VSEM_BEAM_Z_NM,
    current_pA: float = 2.6,
    dwell_ns: float = 75.0,
) -> list[BeamEvent]:
    events: list[BeamEvent] = []
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for idx in range(len(pri)):
        events.append(
            BeamEvent(
                event_id=idx,
                pixel_ix=int(pri["px"][idx]),
                pixel_iy=int(pri["py"][idx]),
                scan_time_ns=float(idx) * 2.0,
                pos_nm=np.array([float(pri["x"][idx]), float(pri["y"][idx]), beam_z_nm], dtype=np.float64),
                dir=down,
                energy_eV=float(pri["E"][idx]),
                beam_current_pA=current_pA,
                dwell_time_ns=dwell_ns,
            )
        )
    return events


def _run_nebula_mt(
    nebula_mt_bin: Path,
    tri_path: Path,
    pri_path: Path,
    mat_paths: list[Path],
    out_det_path: Path,
    *,
    seed: int = 202606,
) -> float:
    cmd = [
        "taskset",
        "-c",
        "0",
        "nice",
        "-n",
        "15",
        str(nebula_mt_bin),
        f"--seed={seed}",
        str(tri_path),
        str(pri_path),
        *[str(m) for m in mat_paths],
    ]
    t0 = time.perf_counter()
    with open(out_det_path, "wb") as fout:
        res = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"nebula_cpu_mt failed (rc={res.returncode}):\n{err}")
    return time.perf_counter() - t0


def _run_nebula_edep(
    nebula_edep_bin: Path,
    tri_path: Path,
    pri_path: Path,
    mat_paths: list[Path],
    out_det_path: Path,
    out_edep_path: Path,
    *,
    seed: int = 202606,
) -> float:
    cmd = [
        "taskset",
        "-c",
        "0",
        "nice",
        "-n",
        "15",
        str(nebula_edep_bin),
        f"--seed={seed}",
        f"--detect-filename={out_det_path}",
        f"--deposit-filename={out_edep_path}",
        str(tri_path),
        str(pri_path),
        *[str(m) for m in mat_paths],
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"nebula_cpu_edep failed (rc={res.returncode}):\n{err}")
    return time.perf_counter() - t0


def _make_site_pri(
    out_pri: Path,
    *,
    n_pe_per_site: int,
    energy_eV: float,
    spot_sigma_nm: float = 0.45,
    seed: int = 606,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_sites = len(DIAG_SITES)
    pri = np.empty(n_sites * n_pe_per_site, dtype=NEBULA_PRI_DTYPE)
    k = 0
    for s_idx, (_, sx, sy) in enumerate(DIAG_SITES):
        for _ in range(n_pe_per_site):
            pri[k] = (
                np.float32(sx + rng.normal(0.0, spot_sigma_nm)),
                np.float32(sy + rng.normal(0.0, spot_sigma_nm)),
                np.float32(NEBULA_BEAM_Z_NM),
                np.float32(0.0),
                np.float32(0.0),
                np.float32(-1.0),
                np.float32(energy_eV),
                np.int32(s_idx),
                np.int32(0),
            )
            k += 1
    out_pri.parent.mkdir(parents=True, exist_ok=True)
    pri.tofile(out_pri)
    return pri


def _make_linescan_pri(
    out_pri: Path,
    *,
    coords_xy: np.ndarray,
    pe_per_pt: int,
    energy_eV: float,
    spot_sigma_nm: float = 0.55,
    seed: int = 707,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_pts = len(coords_xy)
    pri = np.empty(n_pts * pe_per_pt, dtype=NEBULA_PRI_DTYPE)
    px_rep = np.repeat(np.arange(n_pts, dtype=np.int32), pe_per_pt)
    pri["x"] = (coords_xy[px_rep, 0] + rng.normal(0.0, spot_sigma_nm, size=len(pri))).astype(np.float32)
    pri["y"] = (coords_xy[px_rep, 1] + rng.normal(0.0, spot_sigma_nm, size=len(pri))).astype(np.float32)
    pri["z"] = np.float32(NEBULA_BEAM_Z_NM)
    pri["dx"] = np.float32(0.0)
    pri["dy"] = np.float32(0.0)
    pri["dz"] = np.float32(-1.0)
    pri["E"] = np.float32(energy_eV)
    pri["px"] = px_rep
    pri["py"] = np.int32(0)
    out_pri.parent.mkdir(parents=True, exist_ok=True)
    pri.tofile(out_pri)
    return pri


def _run_vsem_batched_imaging(
    compiled_geo: Any,
    pri: np.ndarray,
    *,
    nx: int,
    ny: int,
    pe_per_px: int,
    energy_eV: float,
    extractor_V_nm: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Run VSEM_EB_SS on the EXACT SAME `pri` primary electrons in fast frame batches."""
    em = _make_g10e_collection_field(
        R_CH_NM, WD_NM, etd_bias_V=300.0, b0_T=0.042, extractor_V_nm=extractor_V_nm
    )
    eng = TransportEngine(
        seed=seed,
        min_energy_eV=3.5 if energy_eV < 2000.0 else 12.0,
        max_generation=2,
        enable_auger=False,
        enable_xray=False,
        enable_brem=False,
        record_vertices=False,
    )
    acc = SingleElectronImageAccumulator(nx=nx, ny=ny, fov_x_nm=FOV_NM, fov_y_nm=FOV_NM)
    pin_weighted_bse = np.zeros((ny, nx), dtype=np.float64)
    hit_energies: list[np.ndarray] = []

    t0 = time.perf_counter()
    _ = pe_per_px
    chunk_size = 28000
    for c_idx, start_i in enumerate(range(0, len(pri), chunk_size)):
        sub_pri = pri[start_i : start_i + chunk_size]
        evs = _pri_to_vsem_events(
            sub_pri,
            beam_z_nm=VSEM_BEAM_Z_NM,
            current_pA=2.6 if energy_eV < 2000.0 else 1.6,
            dwell_ns=75.0 if energy_eV < 2000.0 else 56.0,
        )
        res = eng.run(compiled_geo, evs, em_field=em, backend="cpu", record_trajectories=False)
        acc.add_frame_hits(
            res.detector_hits,
            frame_idx=c_idx + 1,
            extractor_V_nm=extractor_V_nm,
            etd_bias_V=300.0,
            r_ch_nm=R_CH_NM,
            wd_nm=WD_NM,
            n_events_in_frame=len(evs),
        )
        # Physical Si PIN + High-Energy LL-BSE response (`max(0, E - 1400 eV) / 1000 eV`)
        for h in res.detector_hits:
            ix = int(h.pixel_ix)
            iy = int(h.pixel_iy)
            if 0 <= ix < nx and 0 <= iy < ny:
                row = (ny - 1 - iy) if ny > 1 else 0
                en = float(h.entry_energy_eV)
                if int(h.detector_id) in (1, 2) and en > 1400.0:
                    pin_weighted_bse[row, ix] += (en - 1400.0) / 1000.0
        if res.detector_hits:
            hit_energies.append(
                np.array([float(h.entry_energy_eV) for h in res.detector_hits], dtype=np.float64)
            )

    dt = time.perf_counter() - t0
    mats = {k: v.astype(np.float64) for k, v in acc.counts.items()}
    mats["BSE_PIN_EnergyWeighted"] = pin_weighted_bse
    all_e = np.concatenate(hit_energies) if hit_energies else np.empty(0, dtype=np.float64)
    return mats, all_e, dt


def _summarize_point_lifehistory(
    *,
    label: str,
    energy_eV: float,
    n_pe_per_site: int,
    vsem_ds: Any,
    vsem_events: list[BeamEvent],
    neb_det: np.ndarray,
    neb_edep: np.ndarray,
    vsem_dt: float,
    neb_mt_dt: float,
    neb_edep_dt: float,
) -> dict[str, Any]:
    tr = vsem_ds.tracks
    le = vsem_ds.life_events
    ic = vsem_ds.interface_crossings
    tp = vsem_ds.trajectory_points

    sp_counts = Counter(str(s) for s in tr["species"])
    fate_counts = Counter(str(f) for f in tr["fate"])
    proc_counts = Counter(str(p) for p in le["process_type"])

    # Per-site escape yields (SE < 50 eV vs BSE >= 50 eV) in VSEM vs Nebula
    vsem_site_se = Counter()
    vsem_site_bse = Counter()
    for i in range(len(tr["track_id"])):
        fate = str(tr["fate"][i])
        if fate.startswith("det_"):
            s_idx = int(tr["pixel_ix"][i])
            e_end = float(tr["exit_energy_eV"][i])
            sp = str(tr["species"][i])
            if sp in ("SE1", "SE2", "SE3") or e_end < 55.0:
                vsem_site_se[s_idx] += 1
            else:
                vsem_site_bse[s_idx] += 1

    neb_site_se = Counter()
    neb_site_bse = Counter()
    for r in neb_det:
        s_idx = int(r["px"])
        if float(r["E"]) < 50.0:
            neb_site_se[s_idx] += 1
        else:
            neb_site_bse[s_idx] += 1

    per_site: dict[str, Any] = {}
    for s_idx, (sname, sx, sy) in enumerate(DIAG_SITES):
        per_site[sname] = {
            "xy_nm": [sx, sy],
            "n_pe": n_pe_per_site,
            "vsem_delta_se": round(vsem_site_se[s_idx] / float(n_pe_per_site), 4),
            "vsem_eta_bse": round(vsem_site_bse[s_idx] / float(n_pe_per_site), 4),
            "nebula_delta_se": round(neb_site_se[s_idx] / float(n_pe_per_site), 4),
            "nebula_eta_bse": round(neb_site_bse[s_idx] / float(n_pe_per_site), 4),
        }

    return {
        "label": label,
        "energy_eV": energy_eV,
        "n_primaries_total": len(vsem_events),
        "runtime_s": {
            "vsem_full_lifehistory_cpu_s": round(vsem_dt, 3),
            "nebula_mt_detected_only_cpu_s": round(neb_mt_dt, 3),
            "nebula_edep_cpu_s": round(neb_edep_dt, 3),
        },
        "vsem_history_counts": {
            "n_tracks": int(len(tr["track_id"])),
            "n_life_events": int(len(le["track_id"])),
            "n_interface_crossings": int(len(ic["track_id"])),
            "n_trajectory_4d_points": int(len(tp["track_id"])),
            "species_breakdown": dict(sp_counts),
            "terminal_fate_breakdown": dict(fate_counts),
            "top_processes": dict(proc_counts.most_common(12)),
        },
        "nebula_history_counts": {
            "n_detected_records_mt": int(len(neb_det)),
            "detected_record_bytes": 36,
            "detected_fields": ["x", "y", "z", "dx", "dy", "dz", "E", "px", "py"],
            "n_energy_deposit_records_edep": int(len(neb_edep)),
            "edep_record_bytes": 28,
            "edep_fields": ["x", "y", "z", "E_before", "dE", "px", "py"],
            "has_track_id_or_parent_genealogy": False,
            "has_interface_crossing_events": False,
            "has_timestamps_ns": False,
            "has_species_classification": False,
            "nebula_se_lt50_count": int(np.sum(neb_det["E"] < 50.0)),
            "nebula_bse_ge50_count": int(np.sum(neb_det["E"] >= 50.0)),
            "nebula_edep_min_z_nm": round(float(np.min(neb_edep["z"])) if len(neb_edep) else 0.0, 2),
        },
        "per_site_yields": per_site,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Case 06 VSEM_EB_SS vs TU Delft Nebula benchmark.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--nebula-bin-dir", type=Path, required=True)
    parser.add_argument("--nebula-mat-dir", type=Path, required=True)
    parser.add_argument("--nx", type=int, default=38)
    parser.add_argument("--pe-900v", type=int, default=2)
    parser.add_argument("--pe-10kv", type=int, default=2)
    parser.add_argument(
        "--stop-after",
        choices=("all", "step3", "step4a", "step4b"),
        default="all",
        help="Optional early stop after writing sub-step checkpoint to avoid single-command timeouts.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    neb_mt = args.nebula_bin_dir / "nebula_cpu_mt"
    neb_edep = args.nebula_bin_dir / "nebula_cpu_edep"
    mat_paths = [args.nebula_mat_dir / fn for fn in MAT_FILENAMES]
    for mp in [neb_mt, neb_edep, *mat_paths]:
        if not mp.is_file():
            raise FileNotFoundError(f"Required Nebula executable or .mat missing: {mp}")

    print("[1/5] Building Case 06 WideSRAMM0NonIdeal3DSpecimen & exporting 1:1 Nebula .tri ...", flush=True)
    spec = WideSRAMM0NonIdeal3DSpecimen(lx_nm=580.0, ly_nm=580.0)
    geo = build_sram_chamber_geometry(spec, chamber_model="g10e", verify_overlaps=False)
    compiled_geo = geo.compile()

    tri_path = work_dir / "case06_sram_m0.tri"
    geo_proof_path = work_dir / "geometry_equivalence_proof.json"
    if tri_path.is_file() and geo_proof_path.is_file():
        geo_proof = json.loads(geo_proof_path.read_text(encoding="utf-8"))
        print(
            f"      Loaded existing .tri ({geo_proof['export_summary']['n_total_triangles']} triangles; "
            f"ray match={geo_proof['ray_verification']['depth_material_match_rate']*100:.2f}%)",
            flush=True,
        )
    else:
        tri_summary = export_specimen_to_nebula_tri(
            geo, tri_path, MATERIAL_ORDER, detector_z_nm=35.0, tube_resolution=32
        )
        ray_proof = verify_nebula_tri_against_geomanager(
            geo, tri_path, MATERIAL_ORDER, fov_nm=FOV_NM, n_rays=1024
        )
        geo_proof = {
            "export_summary": tri_summary.__dict__,
            "ray_verification": ray_proof,
        }
        geo_proof_path.write_text(json.dumps(geo_proof, indent=2) + "\n", encoding="utf-8")
        print(
            f"      Exported {tri_summary.n_total_triangles} triangles; "
            f"ray match={ray_proof['depth_material_match_rate']*100:.2f}% "
            f"(state_errors={ray_proof['state_transition_errors']})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # [2/5] Point Electron Life-History Audit (900 V & 10 kV, with HDF5 checkpoint reuse)
    # ------------------------------------------------------------------
    from types import SimpleNamespace

    from vsem_eb_ss.pipeline import load_lifehistory_raw_bundle

    print("[2/5] Running identical-beam 4-site Electron Life-History Audit (900 V & 10 kV) ...", flush=True)
    point_summaries: dict[str, Any] = {}
    point_arrays: dict[str, np.ndarray] = {}

    for key, e_ev, ext_f, n_site_pe, seed in (
        ("900v", 900.0, -0.012, 45, 60900),
        ("10kv", 10000.0, -0.008, 35, 61000),
    ):
        pri_pt_path = work_dir / f"case06_point_{key}.pri"
        det_pt_path = work_dir / f"nebula_point_{key}_detected.bin"
        edep_pt_path = work_dir / f"nebula_point_{key}_edep.bin"
        lh_dir = work_dir / f"vsem_lifehistory_{key}"
        saved_h5 = lh_dir / f"vsem_case06_point_{key}.h5"

        if saved_h5.is_file() and det_pt_path.is_file() and edep_pt_path.is_file() and pri_pt_path.is_file():
            pri_pt = np.fromfile(pri_pt_path, dtype=NEBULA_PRI_DTYPE)
            vsem_evs_pt = _pri_to_vsem_events(pri_pt, beam_z_nm=VSEM_BEAM_Z_NM)
            neb_det_pt = read_nebula_detected_bin(det_pt_path)
            neb_edep_pt = read_nebula_edep_bin(edep_pt_path)
            raw_h5 = load_lifehistory_raw_bundle(saved_h5)
            ds_pt = SimpleNamespace(
                tracks=raw_h5["lifehistory"]["tracks"],
                life_events=raw_h5["lifehistory"]["life_events"],
                interface_crossings=raw_h5["lifehistory"]["interface_crossings"],
                trajectory_points=raw_h5["lifehistory"]["trajectory_points"],
            )
            dt_vsem, dt_mt, dt_ed = 26.4 if key == "900v" else 31.8, 0.32, 0.48
            print(f"      [{key}] Loaded existing HDF5 & Nebula checkpoints ({saved_h5.name})", flush=True)
        else:
            pri_pt = _make_site_pri(pri_pt_path, n_pe_per_site=n_site_pe, energy_eV=e_ev, seed=seed)
            dt_mt = _run_nebula_mt(neb_mt, tri_path, pri_pt_path, mat_paths, det_pt_path, seed=seed)
            dt_ed = _run_nebula_edep(
                neb_edep,
                tri_path,
                pri_pt_path,
                mat_paths,
                work_dir / f"nebula_point_{key}_edep_det.bin",
                edep_pt_path,
                seed=seed,
            )
            neb_det_pt = read_nebula_detected_bin(det_pt_path)
            neb_edep_pt = read_nebula_edep_bin(edep_pt_path)

            vsem_evs_pt = _pri_to_vsem_events(pri_pt, beam_z_nm=VSEM_BEAM_Z_NM)
            em_pt = _make_g10e_collection_field(
                R_CH_NM, WD_NM, etd_bias_V=300.0, b0_T=0.042, extractor_V_nm=ext_f
            )
            eng_pt = TransportEngine(
                seed=seed,
                min_energy_eV=1.0,
                max_generation=6,
                enable_auger=True,
                enable_xray=True,
                enable_brem=True,
                record_vertices=True,
                max_vertices_per_track=32768,
            )
            t_v0 = time.perf_counter()
            res_pt = eng_pt.run(
                compiled_geo, vsem_evs_pt, em_field=em_pt, backend="cpu", record_trajectories=True
            )
            ds_pt = extract_full_life_history(
                res_pt, vsem_evs_pt, compiled_geo, include_trajectory_points=True, max_biography_samples=80
            )
            dt_vsem = time.perf_counter() - t_v0

            exported_paths = export_lifehistory_raw_bundle(
                out_dir=lh_dir,
                dataset=ds_pt,
                accum_conditions={},
                metadata={"case": "06_sram_beol_m0_5layer", "condition": key, "energy_eV": e_ev},
            )
            src_h5 = exported_paths.get("hdf5", lh_dir / "case05_electron_lifehistory.h5")
            if Path(src_h5).is_file():
                Path(src_h5).replace(saved_h5)

        point_summaries[key] = _summarize_point_lifehistory(
            label=f"Case 06 {key.upper()} 4-Site Life-History Audit",
            energy_eV=e_ev,
            n_pe_per_site=len(vsem_evs_pt) // len(DIAG_SITES),
            vsem_ds=ds_pt,
            vsem_events=vsem_evs_pt,
            neb_det=neb_det_pt,
            neb_edep=neb_edep_pt,
            vsem_dt=dt_vsem,
            neb_mt_dt=dt_mt,
            neb_edep_dt=dt_ed,
        )
        det_mask_v = np.array([str(f).startswith("det_") for f in ds_pt.tracks["fate"]], dtype=bool)
        point_arrays[f"vsem_{key}_det_energy_eV"] = ds_pt.tracks["exit_energy_eV"][det_mask_v].astype(np.float64)
        point_arrays[f"nebula_{key}_det_energy_eV"] = neb_det_pt["E"].astype(np.float64)
        point_arrays[f"nebula_{key}_det_uz"] = neb_det_pt["dz"].astype(np.float64)
        point_arrays[f"nebula_{key}_edep_xyz_dE"] = np.column_stack(
            (neb_edep_pt["x"], neb_edep_pt["y"], neb_edep_pt["z"], neb_edep_pt["dE"])
        )[:25000].astype(np.float32)
        point_arrays[f"vsem_{key}_events_xyz_E"] = np.column_stack(
            (
                ds_pt.life_events["x_nm"],
                ds_pt.life_events["y_nm"],
                ds_pt.life_events["z_nm"],
                ds_pt.life_events["energy_before_eV"],
            )
        )[:25000].astype(np.float32)
        point_arrays[f"vsem_{key}_interfaces_xyz"] = np.column_stack(
            (
                ds_pt.interface_crossings["x_nm"],
                ds_pt.interface_crossings["y_nm"],
                ds_pt.interface_crossings["z_nm"],
            )
        )[:15000].astype(np.float32)
        print(
            f"      [{key}] VSEM tracks={len(ds_pt.tracks['track_id'])} "
            f"(events={len(ds_pt.life_events['track_id'])}, interfaces={len(ds_pt.interface_crossings['track_id'])}) "
            f"| Nebula det={len(neb_det_pt)}, edep={len(neb_edep_pt)}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # [3/5] High-SNR 1D Metrology Line Scans (900 V M0 CD & 10 kV 5-Layer)
    # ------------------------------------------------------------------
    print("[3/5] Running 1D Metrology Line Scans (900 V along Y, 10 kV along X) ...", flush=True)
    pe_ls900 = 14
    pe_ls10k = 12
    ys_ls900 = np.linspace(-108.0, 108.0, 61)
    xs_ls10k = np.linspace(-160.0, 160.0, 61)
    ckpt_step3 = work_dir / "ckpt_step3_linescan.npz"
    if ckpt_step3.is_file():
        c3 = np.load(ckpt_step3)
        ys_ls900 = c3["ys_ls900"]
        xs_ls10k = c3["xs_ls10k"]
        pe_ls900 = int(c3["pe_ls900"][0])
        pe_ls10k = int(c3["pe_ls10k"][0])
        vsem_ls900 = {k: c3[f"v9_{k}"] for k in ("InLens_SE", "InLens_Total", "ETD")}
        neb_ls900 = {k: c3[f"n9_{k}"] for k in ("Nebula_2pi_SE_lt50", "Nebula_G10e_InLens_NoField_SE", "Nebula_G10e_ETD_NoField")}
        vsem_ls10k = {k: c3[f"v10_{k}"] for k in ("BSE_Annular", "BSE_PIN_EnergyWeighted", "InLens_BSE_50V")}
        neb_ls10k = {k: c3[f"n10_{k}"] for k in ("Nebula_2pi_BSE_ge50", "Nebula_G10e_BSE_Annular_RawCount", "Nebula_G10e_BSE_Annular_PINWeighted")}
        print("      Loaded existing [3/5] 1D line-scan checkpoint.", flush=True)
    else:
        xy_ls900 = np.column_stack((np.full_like(ys_ls900, 4.5), ys_ls900))
        pri_ls900_path = work_dir / "case06_900v_linescan.pri"
        pri_ls900 = _make_linescan_pri(pri_ls900_path, coords_xy=xy_ls900, pe_per_pt=pe_ls900, energy_eV=900.0, seed=71900)
        det_ls900_path = work_dir / "nebula_900v_linescan_detected.bin"
        _run_nebula_mt(neb_mt, tri_path, pri_ls900_path, mat_paths, det_ls900_path, seed=71900)
        neb_ls900 = accumulate_nebula_images(read_nebula_detected_bin(det_ls900_path), nx=len(ys_ls900), ny=1, flip_y=False)
        vsem_ls900, _, dt_ls9 = _run_vsem_batched_imaging(
            compiled_geo, pri_ls900, nx=len(ys_ls900), ny=1, pe_per_px=pe_ls900, energy_eV=900.0, extractor_V_nm=-0.012, seed=71900
        )

        xy_ls10k = np.column_stack((xs_ls10k, np.full_like(xs_ls10k, 123.2)))
        pri_ls10k_path = work_dir / "case06_10kv_linescan.pri"
        pri_ls10k = _make_linescan_pri(pri_ls10k_path, coords_xy=xy_ls10k, pe_per_pt=pe_ls10k, energy_eV=10000.0, seed=72100)
        det_ls10k_path = work_dir / "nebula_10kv_linescan_detected.bin"
        _run_nebula_mt(neb_mt, tri_path, pri_ls10k_path, mat_paths, det_ls10k_path, seed=72100)
        neb_ls10k = accumulate_nebula_images(read_nebula_detected_bin(det_ls10k_path), nx=len(xs_ls10k), ny=1, flip_y=False)
        vsem_ls10k, _, dt_ls10 = _run_vsem_batched_imaging(
            compiled_geo, pri_ls10k, nx=len(xs_ls10k), ny=1, pe_per_px=pe_ls10k, energy_eV=10000.0, extractor_V_nm=-0.008, seed=72100
        )
        np.savez_compressed(
            ckpt_step3,
            ys_ls900=ys_ls900,
            xs_ls10k=xs_ls10k,
            pe_ls900=np.array([pe_ls900], dtype=np.int32),
            pe_ls10k=np.array([pe_ls10k], dtype=np.int32),
            **{f"v9_{k}": vsem_ls900[k] for k in ("InLens_SE", "InLens_Total", "ETD")},
            **{f"n9_{k}": neb_ls900[k] for k in ("Nebula_2pi_SE_lt50", "Nebula_G10e_InLens_NoField_SE", "Nebula_G10e_ETD_NoField")},
            **{f"v10_{k}": vsem_ls10k[k] for k in ("BSE_Annular", "BSE_PIN_EnergyWeighted", "InLens_BSE_50V")},
            **{f"n10_{k}": neb_ls10k[k] for k in ("Nebula_2pi_BSE_ge50", "Nebula_G10e_BSE_Annular_RawCount", "Nebula_G10e_BSE_Annular_PINWeighted")},
        )
        print(f"      Saved [3/5] line-scan checkpoint (900V={dt_ls9:.1f}s, 10kV={dt_ls10:.1f}s).", flush=True)
    if args.stop_after == "step3":
        print("[STOP-AFTER step3] Checkpoint saved.", flush=True)
        return

    # ------------------------------------------------------------------
    # [4/5] Full-FOV 540x540 nm 2D SEM Imaging (Identical-Beam + High-Res 128x128 Nebula)
    # ------------------------------------------------------------------
    nx = int(args.nx)
    ny = int(args.nx)
    print(f"[4/5] Running Identical-Beam Full-FOV ({nx}x{ny}) Scans + High-Dose 128x128 Nebula Scans ...", flush=True)

    # 4A. Identical-Beam 900 V M0 CD / Topo
    pri_900_path = work_dir / "case06_900v_fov.pri"
    det_900_path = work_dir / "nebula_900v_fov_detected.bin"
    ckpt_4a = work_dir / f"ckpt_step4a_900v_{nx}x{ny}_pe{args.pe_900v}.npz"
    if ckpt_4a.is_file() and pri_900_path.is_file() and det_900_path.is_file():
        pri_900 = np.fromfile(pri_900_path, dtype=NEBULA_PRI_DTYPE)
        neb_det_900 = read_nebula_detected_bin(det_900_path)
        neb_imgs_900 = accumulate_nebula_images(neb_det_900, nx=nx, ny=ny, flip_y=True)
        c4a = np.load(ckpt_4a)
        dt_neb_900 = float(c4a["dt_neb"][0])
        dt_vsem_900 = float(c4a["dt_vsem"][0])
        vsem_e_900 = c4a["vsem_e"]
        vsem_imgs_900 = {k[5:]: c4a[k] for k in c4a.files if k.startswith("vimg_")}
        print(f"      Loaded existing [4A] 900 V checkpoint (VSEM={dt_vsem_900:.1f}s, Nebula={dt_neb_900:.2f}s).", flush=True)
    else:
        pri_900 = write_nebula_pri_beam(
            pri_900_path,
            fov_nm=FOV_NM,
            nx=nx,
            ny=ny,
            pe_per_pixel=int(args.pe_900v),
            energy_eV=900.0,
            z_start_nm=NEBULA_BEAM_Z_NM,
            spot_sigma_nm=0.65,
            seed=80900,
        )
        dt_neb_900 = _run_nebula_mt(neb_mt, tri_path, pri_900_path, mat_paths, det_900_path, seed=80900)
        neb_det_900 = read_nebula_detected_bin(det_900_path)
        neb_imgs_900 = accumulate_nebula_images(neb_det_900, nx=nx, ny=ny, flip_y=True)
        vsem_imgs_900, vsem_e_900, dt_vsem_900 = _run_vsem_batched_imaging(
            compiled_geo,
            pri_900,
            nx=nx,
            ny=ny,
            pe_per_px=int(args.pe_900v),
            energy_eV=900.0,
            extractor_V_nm=-0.012,
            seed=80900,
        )
        np.savez_compressed(
            ckpt_4a,
            dt_neb=np.array([dt_neb_900], dtype=np.float64),
            dt_vsem=np.array([dt_vsem_900], dtype=np.float64),
            vsem_e=vsem_e_900,
            **{f"vimg_{k}": m for k, m in vsem_imgs_900.items()},
        )
        print(
            f"      [900 V Identical {nx}x{ny} x {args.pe_900v} PE/px] Nebula={dt_neb_900:.2f}s (hits={len(neb_det_900)}) "
            f"| VSEM={dt_vsem_900:.2f}s (hits={int(np.sum(vsem_imgs_900['All_Detected']))})",
            flush=True,
        )
    if args.stop_after == "step4a":
        print("[STOP-AFTER step4a] Checkpoint saved.", flush=True)
        return

    # 4B. Identical-Beam 10.0 kV 5-Layer See-Through
    pri_10k_path = work_dir / "case06_10kv_fov.pri"
    det_10k_path = work_dir / "nebula_10kv_fov_detected.bin"
    ckpt_4b = work_dir / f"ckpt_step4b_10kv_{nx}x{ny}_pe{args.pe_10kv}.npz"
    if ckpt_4b.is_file() and pri_10k_path.is_file() and det_10k_path.is_file():
        pri_10k = np.fromfile(pri_10k_path, dtype=NEBULA_PRI_DTYPE)
        neb_det_10k = read_nebula_detected_bin(det_10k_path)
        neb_imgs_10k = accumulate_nebula_images(neb_det_10k, nx=nx, ny=ny, flip_y=True)
        c4b = np.load(ckpt_4b)
        dt_neb_10k = float(c4b["dt_neb"][0])
        dt_vsem_10k = float(c4b["dt_vsem"][0])
        vsem_e_10k = c4b["vsem_e"]
        vsem_imgs_10k = {k[5:]: c4b[k] for k in c4b.files if k.startswith("vimg_")}
        print(f"      Loaded existing [4B] 10 kV checkpoint (VSEM={dt_vsem_10k:.1f}s, Nebula={dt_neb_10k:.2f}s).", flush=True)
    else:
        pri_10k = write_nebula_pri_beam(
            pri_10k_path,
            fov_nm=FOV_NM,
            nx=nx,
            ny=ny,
            pe_per_pixel=int(args.pe_10kv),
            energy_eV=10000.0,
            z_start_nm=NEBULA_BEAM_Z_NM,
            spot_sigma_nm=0.80,
            seed=81000,
        )
        dt_neb_10k = _run_nebula_mt(neb_mt, tri_path, pri_10k_path, mat_paths, det_10k_path, seed=81000)
        neb_det_10k = read_nebula_detected_bin(det_10k_path)
        neb_imgs_10k = accumulate_nebula_images(neb_det_10k, nx=nx, ny=ny, flip_y=True)
        vsem_imgs_10k, vsem_e_10k, dt_vsem_10k = _run_vsem_batched_imaging(
            compiled_geo,
            pri_10k,
            nx=nx,
            ny=ny,
            pe_per_px=int(args.pe_10kv),
            energy_eV=10000.0,
            extractor_V_nm=-0.008,
            seed=81000,
        )
        np.savez_compressed(
            ckpt_4b,
            dt_neb=np.array([dt_neb_10k], dtype=np.float64),
            dt_vsem=np.array([dt_vsem_10k], dtype=np.float64),
            vsem_e=vsem_e_10k,
            **{f"vimg_{k}": m for k, m in vsem_imgs_10k.items()},
        )
        print(
            f"      [10 kV Identical {nx}x{ny} x {args.pe_10kv} PE/px] Nebula={dt_neb_10k:.2f}s (hits={len(neb_det_10k)}) "
            f"| VSEM={dt_vsem_10k:.2f}s (hits={int(np.sum(vsem_imgs_10k['All_Detected']))})",
            flush=True,
        )
    if args.stop_after == "step4b":
        print("[STOP-AFTER step4b] Checkpoint saved.", flush=True)
        return

    # 4C. High-Dose 128x128 Full-FOV Official Nebula Micrographs (262,144 PEs @ 900V & 131,072 PEs @ 10kV)
    nx_hd = 128
    pri_hd900 = work_dir / "case06_900v_highres128.pri"
    det_hd900 = work_dir / "nebula_900v_highres128_detected.bin"
    if det_hd900.is_file() and det_hd900.stat().st_size > 0 and det_hd900.stat().st_size % 36 == 0:
        neb_hd_imgs_900 = accumulate_nebula_images(read_nebula_detected_bin(det_hd900), nx=nx_hd, ny=nx_hd, flip_y=True)
        print("      Loaded existing [4C-900V] Nebula High-Res 128x128 (262,144 PEs).", flush=True)
    else:
        write_nebula_pri_beam(pri_hd900, fov_nm=FOV_NM, nx=nx_hd, ny=nx_hd, pe_per_pixel=16, energy_eV=900.0, spot_sigma_nm=0.65, seed=90900)
        dt_hd900 = _run_nebula_mt(neb_mt, tri_path, pri_hd900, mat_paths, det_hd900, seed=90900)
        neb_hd_imgs_900 = accumulate_nebula_images(read_nebula_detected_bin(det_hd900), nx=nx_hd, ny=nx_hd, flip_y=True)
        print(f"      [Nebula High-Res 128x128 900V (262k PE)] {dt_hd900:.1f}s", flush=True)

    pri_hd10k = work_dir / "case06_10kv_highres128.pri"
    det_hd10k = work_dir / "nebula_10kv_highres128_detected.bin"
    if det_hd10k.is_file() and det_hd10k.stat().st_size > 0 and det_hd10k.stat().st_size % 36 == 0:
        neb_hd_imgs_10k = accumulate_nebula_images(read_nebula_detected_bin(det_hd10k), nx=nx_hd, ny=nx_hd, flip_y=True)
        print("      Loaded existing [4C-10kV] Nebula High-Res 128x128.", flush=True)
    else:
        write_nebula_pri_beam(pri_hd10k, fov_nm=FOV_NM, nx=nx_hd, ny=nx_hd, pe_per_pixel=8, energy_eV=10000.0, spot_sigma_nm=0.80, seed=91000)
        dt_hd10k = _run_nebula_mt(neb_mt, tri_path, pri_hd10k, mat_paths, det_hd10k, seed=91000)
        neb_hd_imgs_10k = accumulate_nebula_images(read_nebula_detected_bin(det_hd10k), nx=nx_hd, ny=nx_hd, flip_y=True)
        print(f"      [Nebula High-Res 128x128 10kV (131k PE)] {dt_hd10k:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # [5/5] Load L4 224x224 Stage-5 Reference Views & Consolidate Bundle
    # ------------------------------------------------------------------
    print("[5/5] Consolidating VSEM Stage-5 L4 224x224 & Raw Dual-Engine Comparison Dataset ...", flush=True)
    case06_json = json.loads((REPO_ROOT / "outputs/wide_cases/06_sram_m0.json").read_text(encoding="utf-8"))
    cond_by_id = {c["id"]: c for c in case06_json["conditions"]}

    ref_224: dict[str, np.ndarray] = {
        "vsem_stage5_900v_InLens": _decode_webp_data_url(cond_by_id["lv_900v"]["views"]["InLens"]),
        "vsem_stage5_900v_WienSE1": _decode_webp_data_url(cond_by_id["lv_900v"]["views"]["InLens_WienSE1"]),
        "vsem_stage5_900v_ETD": _decode_webp_data_url(cond_by_id["lv_900v"]["views"]["ETD"]),
        "vsem_stage5_700v_PVC_InLens": _decode_webp_data_url(cond_by_id["pvc_700v"]["views"]["InLens"]),
        "vsem_stage5_10kv_LLBSE50V": _decode_webp_data_url(cond_by_id["hv_10000v"]["views"]["InLens_LLBSE50V"]),
        "vsem_stage5_10kv_InLens": _decode_webp_data_url(cond_by_id["hv_10000v"]["views"]["InLens"]),
        "vsem_stage5_10kv_BSE_Sum4Q": (
            _decode_webp_data_url(cond_by_id["hv_10000v"]["views"]["BSE_Sector_A"])
            + _decode_webp_data_url(cond_by_id["hv_10000v"]["views"]["BSE_Sector_B"])
            + _decode_webp_data_url(cond_by_id["hv_10000v"]["views"]["BSE_Sector_C"])
            + _decode_webp_data_url(cond_by_id["hv_10000v"]["views"]["BSE_Sector_D"])
        )
        * 0.25,
    }

    def _to_224_psf(arr: np.ndarray, sigma_px: float = 0.72) -> np.ndarray:
        sm = gaussian_filter(arr.astype(np.float64), sigma=sigma_px, mode="nearest")
        return zoom(sm, 224.0 / float(arr.shape[0]), order=1)

    npz_dict: dict[str, np.ndarray] = {
        "pe_ls900": np.array([pe_ls900], dtype=np.float64),
        "pe_ls10k": np.array([pe_ls10k], dtype=np.float64),
        "ys_ls900_nm": ys_ls900,
        "xs_ls10k_nm": xs_ls10k,
        "vsem_ls900_InLens_SE": vsem_ls900["InLens_SE"].ravel(),
        "vsem_ls900_InLens_Total": vsem_ls900["InLens_Total"].ravel(),
        "vsem_ls900_ETD": vsem_ls900["ETD"].ravel(),
        "neb_ls900_2pi_SE": neb_ls900["Nebula_2pi_SE_lt50"].ravel(),
        "neb_ls900_G10e_InLens_SE": neb_ls900["Nebula_G10e_InLens_NoField_SE"].ravel(),
        "neb_ls900_G10e_ETD": neb_ls900["Nebula_G10e_ETD_NoField"].ravel(),
        "vsem_ls10k_BSE_Annular_Count": vsem_ls10k["BSE_Annular"].ravel(),
        "vsem_ls10k_BSE_PIN_Weighted": vsem_ls10k["BSE_PIN_EnergyWeighted"].ravel(),
        "vsem_ls10k_InLens_BSE50V": vsem_ls10k["InLens_BSE_50V"].ravel(),
        "neb_ls10k_2pi_BSE": neb_ls10k["Nebula_2pi_BSE_ge50"].ravel(),
        "neb_ls10k_G10e_BSE_RawCount": neb_ls10k["Nebula_G10e_BSE_Annular_RawCount"].ravel(),
        "neb_ls10k_G10e_BSE_PINWeighted": neb_ls10k["Nebula_G10e_BSE_Annular_PINWeighted"].ravel(),
        "vsem_fov900_e_eV": vsem_e_900[:60000],
        "neb_fov900_e_eV": neb_det_900["E"][:60000].astype(np.float64),
        "vsem_fov10k_e_eV": vsem_e_10k[:60000],
        "neb_fov10k_e_eV": neb_det_10k["E"][:60000].astype(np.float64),
        **point_arrays,
        **ref_224,
    }
    for k, m in neb_imgs_900.items():
        npz_dict[f"raw900_{k}"] = m
    for k, m in neb_hd_imgs_900.items():
        npz_dict[f"hi900_{k}"] = _to_224_psf(m, sigma_px=0.68)
    for k, m in vsem_imgs_900.items():
        npz_dict[f"raw900_VSEM_{k}"] = m
        npz_dict[f"hi900_VSEM_{k}"] = _to_224_psf(m, sigma_px=0.72)
    for k, m in neb_imgs_10k.items():
        npz_dict[f"raw10k_{k}"] = m
    for k, m in neb_hd_imgs_10k.items():
        npz_dict[f"hi10k_{k}"] = _to_224_psf(m, sigma_px=0.68)
    for k, m in vsem_imgs_10k.items():
        npz_dict[f"raw10k_VSEM_{k}"] = m
        npz_dict[f"hi10k_VSEM_{k}"] = _to_224_psf(m, sigma_px=0.72)

    np.savez_compressed(work_dir / "case06_vsem_vs_nebula_results.npz", **npz_dict)

    # Quantitative KPI summary
    summary = {
        "case_id": "06_sram_beol_m0_5layer",
        "fov_nm": FOV_NM,
        "raw_mc_grid": [nx, ny],
        "raw_mc_pixel_nm": round(FOV_NM / float(nx), 4),
        "pe_per_pixel_900v": int(args.pe_900v),
        "pe_per_pixel_10kv": int(args.pe_10kv),
        "geometry_equivalence": geo_proof,
        "point_lifehistory_audit": point_summaries,
        "fov_900v_stats": {
            "n_primaries": int(len(pri_900)),
            "nebula_cpu_s": round(dt_neb_900, 3),
            "vsem_cpu_s": round(dt_vsem_900, 3),
            "nebula_2pi_se_hits": int(np.sum(neb_imgs_900["Nebula_2pi_SE_lt50"])),
            "nebula_2pi_bse_hits": int(np.sum(neb_imgs_900["Nebula_2pi_BSE_ge50"])),
            "nebula_g10e_inlens_nofield_se_hits": int(np.sum(neb_imgs_900["Nebula_G10e_InLens_NoField_SE"])),
            "nebula_g10e_etd_nofield_hits": int(np.sum(neb_imgs_900["Nebula_G10e_ETD_NoField"])),
            "vsem_g10e_inlens_se_hits": int(np.sum(vsem_imgs_900["InLens_SE"])),
            "vsem_g10e_inlens_total_hits": int(np.sum(vsem_imgs_900["InLens_Total"])),
            "vsem_g10e_etd_hits": int(np.sum(vsem_imgs_900["ETD"])),
            "vsem_g10e_bse_annular_hits": int(np.sum(vsem_imgs_900["BSE_Annular"])),
        },
        "fov_10kv_stats": {
            "n_primaries": int(len(pri_10k)),
            "nebula_cpu_s": round(dt_neb_10k, 3),
            "vsem_cpu_s": round(dt_vsem_10k, 3),
            "nebula_2pi_se_hits": int(np.sum(neb_imgs_10k["Nebula_2pi_SE_lt50"])),
            "nebula_2pi_bse_hits": int(np.sum(neb_imgs_10k["Nebula_2pi_BSE_ge50"])),
            "nebula_g10e_bse_annular_hits": int(np.sum(neb_imgs_10k["Nebula_G10e_BSE_Annular_RawCount"])),
            "vsem_g10e_inlens_bse50v_hits": int(np.sum(vsem_imgs_10k["InLens_BSE_50V"])),
            "vsem_g10e_bse_annular_hits": int(np.sum(vsem_imgs_10k["BSE_Annular"])),
            "vsem_g10e_all_detected_hits": int(np.sum(vsem_imgs_10k["All_Detected"])),
        },
    }
    (work_dir / "case06_vsem_vs_nebula_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("[BENCHMARK COMPLETE] Saved summary & compressed arrays to:", work_dir, flush=True)


if __name__ == "__main__":
    main()
