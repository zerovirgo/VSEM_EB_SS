"""Complete birth-to-death per-electron life-history extraction, single-electron +1 pixel accumulation, and HDF5/Parquet raw data I/O.

Every simulated track is resolved chronologically from exact birth coordinates and time
(``t_birth_ns``) through every bulk scattering interaction, every explicit material
interface crossing (``from_volume / from_material -> to_volume / to_material``), quantum
surface-barrier reflection, and final termination (``DETECTOR_HIT``, ``POLARON_TRAP``,
``ABSORBED_SUBCUTOFF``, or ``ESCAPED_WORLD``).

All 3D trajectory points are preserved un-clamped and un-decimated alongside the
chronological single-electron detector hit stream where each hit literally increments
``counts[display_row, display_col] += 1`` on the target SEM image matrix.
"""

from __future__ import annotations

import json
import os
import tarfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vsem_eb_ss.core.schema import (
    BeamEvent,
    DetectorSimHit,
    ParticleSpecies,
    ProcessType,
    SimTrack,
    SimVertex,
    TrackFlag,
)
from vsem_eb_ss.geometry.navigator import CompiledGeometry, Navigator
from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.pipeline.io import SimResult

DEFAULT_ACCUM_CHANNELS: tuple[str, ...] = (
    "All_Detected",
    "InLens_Total",
    "InLens_SE",
    "InLens_BSE_50V",
    "ETD",
    "BSE_Annular",
    "BSE_Q0",
    "BSE_Q1",
    "BSE_Q2",
    "BSE_Q3",
    "BSE_Low",
)

DETECTOR_NAMES: dict[int, str] = {
    -1: "None",
    0: "ETD",
    1: "InLens",
    2: "BSE_SSD",
}


def write_bytes_inplace_preserve_drive_id(
    target_path: Path,
    payload: bytes | Path,
    *,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> Path:
    """Overwrite ``target_path`` in-place (preserving Google Drive FUSE file_id) and fsync."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if target_path.exists() else "wb"
    with open(target_path, mode) as dst:
        dst.seek(0)
        if isinstance(payload, (bytes, bytearray, memoryview)):
            dst.write(payload)
        else:
            src_path = Path(payload)
            with open(src_path, "rb") as src:
                while True:
                    buf = src.read(chunk_bytes)
                    if not buf:
                        break
                    dst.write(buf)
        if mode == "r+b":
            dst.truncate()
        dst.flush()
        os.fsync(dst.fileno())
    return target_path


def _resolve_nav_compiled(
    geometry: GeoManager | CompiledGeometry | Navigator,
) -> tuple[CompiledGeometry, Navigator]:
    if isinstance(geometry, Navigator):
        return geometry.compiled, geometry
    if isinstance(geometry, CompiledGeometry):
        return geometry, Navigator(geometry)
    compiled = geometry.compile()
    return compiled, Navigator(compiled)


def _clean_vol_name(raw_name: str) -> str:
    if not raw_name or raw_name == "/":
        return "World_Vacuum"
    leaf = raw_name.strip("/").split("/")[-1]
    return leaf or "World_Vacuum"


def _normalize_species_name(sp: ParticleSpecies, trk: SimTrack) -> str:
    if sp == ParticleSpecies.ABSORBED:
        gen = int(trk.generation)
        if gen == 0:
            return "PE" if not (int(trk.flags) & int(TrackFlag.ESCAPED)) else "BSE"
        return "SE1" if gen == 1 else "SE2"
    return sp.name


def _classify_track_fate(trk: SimTrack, hit: DetectorSimHit | None) -> tuple[str, str]:
    flags = int(trk.flags)
    if hit is not None:
        did = int(hit.detector_id)
        sid = int(hit.segment_id)
        if did == 0:
            return "det_etd", f"ETD(S{sid})"
        if did == 2:
            if sid in (4, 5):
                tag = "Front" if sid == 4 else "Rear"
                return "det_bse_low", f"BSE_Low({tag})"
            return "det_bse_annular", f"BSE_Annular(Q{sid})"
        return "det_inlens", f"InLens(S{sid})"
    if flags & int(TrackFlag.DETECTED):
        return "det_inlens", "Detector"
    if flags & int(TrackFlag.TRAPPED):
        return "trapped", "Polaron_Trapped"
    if flags & int(TrackFlag.ESCAPED):
        return "escaped_world", "Escaped_World"
    return "absorbed_specimen", "Absorbed_SubCutoff"


def _canonical_process_label(proc: ProcessType, d_eV: float) -> str:
    if proc == ProcessType.PHONON_LO:
        return "PHONON_LO_EMIT" if d_eV >= 0.0 else "PHONON_LO_ABSORB"
    return proc.name


@dataclass
class LifeHistoryDataset:
    """Columnar container holding 100% of birth-to-death electron life histories."""

    volumes_meta: list[dict[str, Any]]
    tracks: dict[str, np.ndarray]
    life_events: dict[str, np.ndarray]
    interface_crossings: dict[str, np.ndarray]
    trajectory_points: dict[str, np.ndarray]
    biographies_sample: list[dict[str, Any]] = field(default_factory=list)


def extract_full_life_history(
    sim_result: SimResult,
    beam_events: Sequence[BeamEvent],
    geometry: GeoManager | CompiledGeometry | Navigator,
    *,
    include_trajectory_points: bool = True,
    max_biography_samples: int = 240,
) -> LifeHistoryDataset:
    """Reconstruct complete per-electron life history, media traversal, and interface crossings."""
    compiled, nav = _resolve_nav_compiled(geometry)

    n_nodes = len(compiled.node_paths)
    vol_names: dict[int, str] = {-1: "Outside_World"}
    vol_mats: dict[int, str] = {-1: "Outside_World"}
    vol_roles: dict[int, str] = {-1: "OUTSIDE"}
    volumes_meta: list[dict[str, Any]] = []
    for nid in range(n_nodes):
        raw_path = compiled.node_paths[nid]
        clean_nm = _clean_vol_name(raw_path)
        mid = int(compiled.node_medium_id[nid])
        med_obj = compiled.medium_map.get(mid)
        mat_nm = med_obj.material.name if med_obj is not None else "Vacuum"
        role_id = int(compiled.node_role[nid])
        try:
            role_nm = VolumeRole(role_id).name
        except ValueError:
            role_nm = "SPECIMEN"
        vol_names[nid] = clean_nm
        vol_mats[nid] = mat_nm
        vol_roles[nid] = role_nm
        bmin = compiled.node_bbox_min[nid]
        bmax = compiled.node_bbox_max[nid]
        volumes_meta.append(
            {
                "volume_id": nid,
                "volume_path": raw_path,
                "volume_name": clean_nm,
                "material": mat_nm,
                "role": role_nm,
                "bbox_min_nm": [round(float(x), 3) for x in bmin],
                "bbox_max_nm": [round(float(x), 3) for x in bmax],
            }
        )

    ev_by_id: dict[int, BeamEvent] = {int(ev.event_id): ev for ev in beam_events}
    hit_by_tid: dict[int, DetectorSimHit] = {int(h.track_id): h for h in sim_result.detector_hits}
    vtx_by_tid: dict[int, list[SimVertex]] = defaultdict(list)
    for vx in sim_result.vertices:
        vtx_by_tid[int(vx.track_id)].append(vx)
    for tid_k in vtx_by_tid:
        vtx_by_tid[tid_k].sort(key=lambda v: (float(v.time_ns), int(v.vertex_id)))

    # Pre-locate all trajectory points in a single batch Numba BVH call
    traj_tids: list[int] = []
    traj_seq_idx: list[int] = []
    traj_pos_chunks: list[np.ndarray] = []
    traj_time_chunks: list[np.ndarray] = []
    traj_e_chunks: list[np.ndarray] = []
    if include_trajectory_points:
        for trk in sim_result.tracks:
            if trk.traj_pos_nm is None or len(trk.traj_pos_nm) == 0:
                continue
            pts = np.asarray(trk.traj_pos_nm, dtype=np.float64)
            m_pts = pts.shape[0]
            tms = (
                np.asarray(trk.traj_time_ns, dtype=np.float64)
                if trk.traj_time_ns is not None and len(trk.traj_time_ns) == m_pts
                else np.zeros(m_pts, dtype=np.float64)
            )
            engs = (
                np.asarray(trk.traj_energy_eV, dtype=np.float64)
                if trk.traj_energy_eV is not None and len(trk.traj_energy_eV) == m_pts
                else np.linspace(float(trk.initial_energy_eV), float(trk.exit_energy_eV), m_pts)
            )
            traj_tids.extend([int(trk.track_id)] * m_pts)
            traj_seq_idx.extend(range(m_pts))
            traj_pos_chunks.append(pts)
            traj_time_chunks.append(tms)
            traj_e_chunks.append(engs)

    if traj_pos_chunks:
        all_traj_pos = np.vstack(traj_pos_chunks)
        traj_vol_arr, _ = nav.locate_points_batch(all_traj_pos)
        all_traj_time = np.concatenate(traj_time_chunks)
        all_traj_e = np.concatenate(traj_e_chunks)
        traj_vol_i32 = np.asarray(traj_vol_arr, dtype=np.int32)
        traj_table = {
            "track_id": np.asarray(traj_tids, dtype=np.int64),
            "pt_seq": np.asarray(traj_seq_idx, dtype=np.int32),
            "time_ns": np.asarray(all_traj_time, dtype=np.float64),
            "x_nm": np.ascontiguousarray(all_traj_pos[:, 0], dtype=np.float64),
            "y_nm": np.ascontiguousarray(all_traj_pos[:, 1], dtype=np.float64),
            "z_nm": np.ascontiguousarray(all_traj_pos[:, 2], dtype=np.float64),
            "energy_eV": np.asarray(all_traj_e, dtype=np.float64),
            "volume_id": traj_vol_i32,
            "volume_name": np.array([vol_names.get(int(v), "Outside_World") for v in traj_vol_i32], dtype=object),
            "material": np.array([vol_mats.get(int(v), "Outside_World") for v in traj_vol_i32], dtype=object),
        }
    else:
        traj_table = {
            "track_id": np.empty(0, dtype=np.int64),
            "pt_seq": np.empty(0, dtype=np.int32),
            "time_ns": np.empty(0, dtype=np.float64),
            "x_nm": np.empty(0, dtype=np.float64),
            "y_nm": np.empty(0, dtype=np.float64),
            "z_nm": np.empty(0, dtype=np.float64),
            "energy_eV": np.empty(0, dtype=np.float64),
            "volume_id": np.empty(0, dtype=np.int32),
            "volume_name": np.empty(0, dtype=object),
            "material": np.empty(0, dtype=object),
        }

    # Build per-track summaries, life events, and interface crossings
    t_rows: list[tuple[Any, ...]] = []
    ev_rows: list[tuple[Any, ...]] = []
    ic_rows: list[tuple[Any, ...]] = []
    bio_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)

    sorted_tracks = sorted(sim_result.tracks, key=lambda t: int(t.track_id))
    for trk in sorted_tracks:
        tid = int(trk.track_id)
        eid = int(trk.event_id)
        beam_ev = ev_by_id.get(eid)
        pix_ix = int(beam_ev.pixel_ix) if beam_ev is not None else 0
        pix_iy = int(beam_ev.pixel_iy) if beam_ev is not None else 0
        sp_name = _normalize_species_name(trk.species, trk)
        hit = hit_by_tid.get(tid)
        fate_code, fate_label = _classify_track_fate(trk, hit)
        v_list = vtx_by_tid.get(tid, [])

        if trk.traj_pos_nm is not None and len(trk.traj_pos_nm) > 0:
            birth_pos = np.asarray(trk.traj_pos_nm[0], dtype=np.float64)
            end_pos = np.asarray(trk.traj_pos_nm[-1], dtype=np.float64)
        elif v_list:
            birth_pos = np.asarray(v_list[0].pos_nm, dtype=np.float64)
            end_pos = np.asarray(v_list[-1].pos_nm, dtype=np.float64)
        elif beam_ev is not None:
            birth_pos = np.asarray(beam_ev.pos_nm, dtype=np.float64)
            end_pos = np.asarray(hit.entry_pos_nm if hit is not None else beam_ev.pos_nm, dtype=np.float64)
        else:
            birth_pos = np.zeros(3, dtype=np.float64)
            end_pos = np.zeros(3, dtype=np.float64)

        if trk.traj_time_ns is not None and len(trk.traj_time_ns) > 0:
            birth_t = float(trk.traj_time_ns[0])
            end_t = float(trk.traj_time_ns[-1])
        elif v_list:
            birth_t = float(v_list[0].time_ns)
            end_t = float(v_list[-1].time_ns)
        elif beam_ev is not None:
            birth_t = float(beam_ev.scan_time_ns)
            end_t = float(hit.tof_ns if hit is not None else beam_ev.scan_time_ns)
        else:
            birth_t = 0.0
            end_t = 0.0

        if hit is not None:
            end_pos = np.asarray(hit.entry_pos_nm, dtype=np.float64)
            end_t = max(end_t, float(hit.tof_ns))

        orig_vid = int(trk.origin_volume_id)
        if orig_vid not in vol_names:
            loc_o, _ = nav.locate_point(birth_pos)
            orig_vid = int(loc_o)
        orig_vname = vol_names.get(orig_vid, "Vacuum")
        orig_mat = vol_mats.get(orig_vid, "Vacuum")

        cur_vid = orig_vid
        cur_e = float(trk.initial_energy_eV)
        media_seq: list[str] = [orig_mat]
        vol_seq: list[str] = [orig_vname]
        interfaces_list: list[str] = []
        track_events_list: list[dict[str, Any]] = []

        # Event 0: Exact BIRTH record
        birth_proc = "PRIMARY_EMISSION" if int(trk.generation) == 0 else f"SECONDARY_BIRTH_{sp_name}"
        step_seq = 0
        birth_ev_row = (
            tid,
            int(trk.parent_track_id),
            eid,
            pix_ix,
            pix_iy,
            step_seq,
            birth_t,
            float(birth_pos[0]),
            float(birth_pos[1]),
            float(birth_pos[2]),
            "BIRTH",
            birth_proc,
            cur_e,
            cur_e,
            0.0,
            0,
            orig_vid,
            orig_vname,
            orig_mat,
            orig_vid,
            orig_vname,
            orig_mat,
        )
        ev_rows.append(birth_ev_row)
        track_events_list.append(
            {
                "step": step_seq,
                "t_ns": round(birth_t, 6),
                "pos": [round(float(x), 3) for x in birth_pos],
                "kind": "BIRTH",
                "proc": birth_proc,
                "e_before": round(cur_e, 3),
                "e_after": round(cur_e, 3),
                "from_vol": orig_vname,
                "from_mat": orig_mat,
                "to_vol": orig_vname,
                "to_mat": orig_mat,
            }
        )
        step_seq += 1

        last_kind = "BIRTH"
        n_ifaces = 0
        flags = int(trk.flags)

        for v_idx, vx in enumerate(v_list):
            if vx.process_type == ProcessType.PRIMARY and v_idx == 0:
                continue
            vt = max(float(track_events_list[-1]["t_ns"]), float(vx.time_ns))
            vp = np.asarray(vx.pos_nm, dtype=np.float64)
            de_loss = float(vx.energy_loss_eV)
            vx_vid = int(vx.volume_id)

            is_ic = 0
            if vx.process_type == ProcessType.BOUNDARY_CROSS:
                if (
                    vx_vid == cur_vid
                    and (flags & int(TrackFlag.ESCAPED))
                    and not (flags & int(TrackFlag.DETECTED))
                    and v_idx == len(v_list) - 1
                ):
                    kind = "ESCAPED_WORLD"
                    proc_str = "ESCAPED_WORLD"
                    from_vid, to_vid = cur_vid, -1
                    e_before, e_after = cur_e, cur_e
                    is_ic = 1
                    cur_vid = -1
                else:
                    kind = "INTERFACE_CROSS"
                    proc_str = "BOUNDARY_CROSS"
                    from_vid, to_vid = cur_vid, vx_vid
                    e_before = cur_e
                    e_after = max(0.0, cur_e - de_loss)
                    cur_e = e_after
                    cur_vid = vx_vid
                    is_ic = 1
            elif vx.process_type == ProcessType.SURFACE_BARRIER:
                kind = "INTERFACE_REFLECT"
                proc_str = "SURFACE_BARRIER"
                from_vid, to_vid = cur_vid, cur_vid
                e_before, e_after = cur_e, cur_e
                is_ic = 1
            elif vx.process_type == ProcessType.DETECTOR_HIT:
                kind = "DETECTOR_HIT"
                proc_str = "DETECTOR_HIT"
                from_vid, to_vid = cur_vid, vx_vid
                e_before = float(hit.entry_energy_eV) if hit is not None else cur_e
                e_after = 0.0
                cur_e = 0.0
                cur_vid = vx_vid
                is_ic = 1
            elif vx.process_type == ProcessType.POLARON_TRAP:
                kind = "TRAPPED"
                proc_str = "POLARON_TRAP"
                from_vid, to_vid = (vx_vid if vx_vid >= 0 else cur_vid), (vx_vid if vx_vid >= 0 else cur_vid)
                e_before = cur_e
                e_after = 0.0
                cur_e = 0.0
            else:
                kind = "BULK_SCATTER"
                proc_str = _canonical_process_label(vx.process_type, de_loss)
                use_vid = vx_vid if vx_vid >= 0 else cur_vid
                from_vid, to_vid = use_vid, use_vid
                e_before = cur_e
                if vx.process_type in (ProcessType.AUGER_EMIT, ProcessType.XRAY_EMIT):
                    e_after = cur_e
                else:
                    e_after = max(0.0, cur_e - de_loss)
                    cur_e = e_after

            f_vname = vol_names.get(from_vid, "Outside_World")
            f_mat = vol_mats.get(from_vid, "Outside_World")
            t_vname = vol_names.get(to_vid, "Outside_World")
            t_mat = vol_mats.get(to_vid, "Outside_World")

            if to_vid != from_vid:
                media_seq.append(t_mat)
                vol_seq.append(t_vname)
            elif len(media_seq) == 0 or media_seq[-1] != t_mat:
                media_seq.append(t_mat)
                vol_seq.append(t_vname)

            if is_ic:
                crossed_flag = 0 if kind == "INTERFACE_REFLECT" else 1
                ic_rows.append(
                    (
                        tid,
                        eid,
                        pix_ix,
                        pix_iy,
                        sp_name,
                        step_seq,
                        vt,
                        float(vp[0]),
                        float(vp[1]),
                        float(vp[2]),
                        proc_str,
                        crossed_flag,
                        from_vid,
                        f_vname,
                        f_mat,
                        to_vid,
                        t_vname,
                        t_mat,
                        e_before,
                        e_after,
                    )
                )
                if crossed_flag == 1:
                    n_ifaces += 1
                    interfaces_list.append(f"{f_vname}({f_mat}) -> {t_vname}({t_mat}) @t={vt:.5f}ns")

            ev_rows.append(
                (
                    tid,
                    int(trk.parent_track_id),
                    eid,
                    pix_ix,
                    pix_iy,
                    step_seq,
                    vt,
                    float(vp[0]),
                    float(vp[1]),
                    float(vp[2]),
                    kind,
                    proc_str,
                    e_before,
                    e_after,
                    e_after - e_before,
                    is_ic,
                    from_vid,
                    f_vname,
                    f_mat,
                    to_vid,
                    t_vname,
                    t_mat,
                )
            )
            track_events_list.append(
                {
                    "step": step_seq,
                    "t_ns": round(vt, 6),
                    "pos": [round(float(x), 3) for x in vp],
                    "kind": kind,
                    "proc": proc_str,
                    "e_before": round(e_before, 3),
                    "e_after": round(e_after, 3),
                    "from_vol": f_vname,
                    "from_mat": f_mat,
                    "to_vol": t_vname,
                    "to_mat": t_mat,
                }
            )
            step_seq += 1
            last_kind = kind

        # Guarantee explicit terminal fate record for every electron
        if last_kind not in ("DETECTOR_HIT", "TRAPPED", "ESCAPED_WORLD", "ABSORBED"):
            term_t = max(end_t, track_events_list[-1]["t_ns"])
            if hit is not None:
                det_nid, _ = nav.locate_point(end_pos)
                if det_nid < 0:
                    det_nid = cur_vid
                t_kind = "DETECTOR_HIT"
                t_proc = "DETECTOR_HIT"
                from_vid = cur_vid
                to_vid = int(det_nid)
                e_before = float(hit.entry_energy_eV)
                e_after = 0.0
                is_ic = 1
                cur_vid = to_vid
            elif (flags & int(TrackFlag.ESCAPED)) and not (flags & int(TrackFlag.DETECTED)):
                t_kind = "ESCAPED_WORLD"
                t_proc = "ESCAPED_WORLD"
                from_vid, to_vid = cur_vid, -1
                e_before = max(cur_e, float(trk.exit_energy_eV))
                e_after = e_before
                is_ic = 1
                cur_vid = -1
            else:
                loc_end, _ = nav.locate_point(end_pos)
                use_vid = int(loc_end) if int(loc_end) >= 0 else cur_vid
                t_kind = "TRAPPED" if (flags & int(TrackFlag.TRAPPED)) else "ABSORBED"
                t_proc = "POLARON_TRAP" if (flags & int(TrackFlag.TRAPPED)) else "ABSORBED_SUBCUTOFF"
                from_vid, to_vid = use_vid, use_vid
                e_before = max(cur_e, float(trk.exit_energy_eV))
                e_after = 0.0
                is_ic = 0
                cur_vid = use_vid

            f_vname = vol_names.get(from_vid, "Outside_World")
            f_mat = vol_mats.get(from_vid, "Outside_World")
            t_vname = vol_names.get(to_vid, "Outside_World")
            t_mat = vol_mats.get(to_vid, "Outside_World")
            if to_vid != from_vid:
                media_seq.append(t_mat)
                vol_seq.append(t_vname)
                n_ifaces += 1
                interfaces_list.append(f"{f_vname}({f_mat}) -> {t_vname}({t_mat}) @t={term_t:.5f}ns")
                ic_rows.append(
                    (
                        tid,
                        eid,
                        pix_ix,
                        pix_iy,
                        sp_name,
                        step_seq,
                        term_t,
                        float(end_pos[0]),
                        float(end_pos[1]),
                        float(end_pos[2]),
                        t_proc,
                        1,
                        from_vid,
                        f_vname,
                        f_mat,
                        to_vid,
                        t_vname,
                        t_mat,
                        e_before,
                        e_after,
                    )
                )

            ev_rows.append(
                (
                    tid,
                    int(trk.parent_track_id),
                    eid,
                    pix_ix,
                    pix_iy,
                    step_seq,
                    term_t,
                    float(end_pos[0]),
                    float(end_pos[1]),
                    float(end_pos[2]),
                    t_kind,
                    t_proc,
                    e_before,
                    e_after,
                    e_after - e_before,
                    is_ic,
                    from_vid,
                    f_vname,
                    f_mat,
                    to_vid,
                    t_vname,
                    t_mat,
                )
            )
            track_events_list.append(
                {
                    "step": step_seq,
                    "t_ns": round(term_t, 6),
                    "pos": [round(float(x), 3) for x in end_pos],
                    "kind": t_kind,
                    "proc": t_proc,
                    "e_before": round(e_before, 3),
                    "e_after": round(e_after, 3),
                    "from_vol": f_vname,
                    "from_mat": f_mat,
                    "to_vol": t_vname,
                    "to_mat": t_mat,
                }
            )
            step_seq += 1

        # Deduplicate consecutive identical material names for compact media_sequence summary
        compact_media: list[str] = []
        for mm in media_seq:
            if not compact_media or compact_media[-1] != mm:
                compact_media.append(mm)
        media_str = " -> ".join(compact_media)
        term_vname = vol_names.get(cur_vid, "Outside_World")
        term_mat = vol_mats.get(cur_vid, "Outside_World")
        det_id = int(hit.detector_id) if hit is not None else -1
        seg_id = int(hit.segment_id) if hit is not None else -1
        det_nm = DETECTOR_NAMES.get(det_id, "None")

        t_rows.append(
            (
                tid,
                int(trk.parent_track_id),
                eid,
                pix_ix,
                pix_iy,
                int(trk.generation),
                sp_name,
                birth_t,
                max(end_t, float(track_events_list[-1]["t_ns"])),
                float(birth_pos[0]),
                float(birth_pos[1]),
                float(birth_pos[2]),
                float(end_pos[0]),
                float(end_pos[1]),
                float(end_pos[2]),
                float(trk.initial_energy_eV),
                float(hit.entry_energy_eV if hit is not None else trk.exit_energy_eV),
                float(trk.path_length_nm),
                orig_vid,
                orig_vname,
                orig_mat,
                cur_vid,
                term_vname,
                term_mat,
                fate_code,
                fate_label,
                det_id,
                seg_id,
                det_nm,
                len(track_events_list),
                n_ifaces,
                media_str,
            )
        )

        b_key = f"{sp_name}:{fate_code}"
        if len(bio_candidates[b_key]) < 16:
            bio_candidates[b_key].append(
                {
                    "track_id": tid,
                    "parent_track_id": int(trk.parent_track_id),
                    "event_id": eid,
                    "pixel_ix": pix_ix,
                    "pixel_iy": pix_iy,
                    "generation": int(trk.generation),
                    "species": sp_name,
                    "fate": fate_code,
                    "fate_label": fate_label,
                    "initial_energy_eV": round(float(trk.initial_energy_eV), 2),
                    "exit_energy_eV": round(
                        float(hit.entry_energy_eV if hit is not None else trk.exit_energy_eV), 2
                    ),
                    "path_length_nm": round(float(trk.path_length_nm), 2),
                    "birth_time_ns": round(birth_t, 6),
                    "end_time_ns": round(max(end_t, float(track_events_list[-1]["t_ns"])), 6),
                    "media_sequence": media_str,
                    "interfaces_crossed": interfaces_list,
                    "events": track_events_list,
                }
            )

    # Flatten stratified biography samples
    biographies_sample: list[dict[str, Any]] = []
    if bio_candidates:
        keys = sorted(bio_candidates.keys())
        idx_map = {k: 0 for k in keys}
        while len(biographies_sample) < max_biography_samples:
            prog = False
            for k in keys:
                i_k = idx_map[k]
                if i_k < len(bio_candidates[k]):
                    biographies_sample.append(bio_candidates[k][i_k])
                    idx_map[k] = i_k + 1
                    prog = True
                    if len(biographies_sample) >= max_biography_samples:
                        break
            if not prog:
                break

    tracks_cols = _pack_rows(
        t_rows,
        [
            ("track_id", np.int64),
            ("parent_track_id", np.int64),
            ("event_id", np.int64),
            ("pixel_ix", np.int32),
            ("pixel_iy", np.int32),
            ("generation", np.int32),
            ("species", object),
            ("birth_time_ns", np.float64),
            ("end_time_ns", np.float64),
            ("birth_x_nm", np.float64),
            ("birth_y_nm", np.float64),
            ("birth_z_nm", np.float64),
            ("end_x_nm", np.float64),
            ("end_y_nm", np.float64),
            ("end_z_nm", np.float64),
            ("initial_energy_eV", np.float64),
            ("exit_energy_eV", np.float64),
            ("path_length_nm", np.float64),
            ("origin_volume_id", np.int32),
            ("origin_volume", object),
            ("origin_material", object),
            ("terminal_volume_id", np.int32),
            ("terminal_volume", object),
            ("terminal_material", object),
            ("fate", object),
            ("fate_label", object),
            ("detector_id", np.int32),
            ("segment_id", np.int32),
            ("detector_name", object),
            ("n_events", np.int32),
            ("n_interface_crossings", np.int32),
            ("media_sequence", object),
        ],
    )
    events_cols = _pack_rows(
        ev_rows,
        [
            ("track_id", np.int64),
            ("parent_track_id", np.int64),
            ("event_id", np.int64),
            ("pixel_ix", np.int32),
            ("pixel_iy", np.int32),
            ("step_seq", np.int32),
            ("time_ns", np.float64),
            ("x_nm", np.float64),
            ("y_nm", np.float64),
            ("z_nm", np.float64),
            ("event_kind", object),
            ("process_type", object),
            ("energy_before_eV", np.float64),
            ("energy_after_eV", np.float64),
            ("energy_delta_eV", np.float64),
            ("is_interface_crossing", np.int8),
            ("from_volume_id", np.int32),
            ("from_volume", object),
            ("from_material", object),
            ("to_volume_id", np.int32),
            ("to_volume", object),
            ("to_material", object),
        ],
    )
    ic_cols = _pack_rows(
        ic_rows,
        [
            ("track_id", np.int64),
            ("event_id", np.int64),
            ("pixel_ix", np.int32),
            ("pixel_iy", np.int32),
            ("species", object),
            ("step_seq", np.int32),
            ("time_ns", np.float64),
            ("x_nm", np.float64),
            ("y_nm", np.float64),
            ("z_nm", np.float64),
            ("process_type", object),
            ("crossed", np.int8),
            ("from_volume_id", np.int32),
            ("from_volume", object),
            ("from_material", object),
            ("to_volume_id", np.int32),
            ("to_volume", object),
            ("to_material", object),
            ("energy_before_eV", np.float64),
            ("energy_after_eV", np.float64),
        ],
    )

    return LifeHistoryDataset(
        volumes_meta=volumes_meta,
        tracks=tracks_cols,
        life_events=events_cols,
        interface_crossings=ic_cols,
        trajectory_points=traj_table,
        biographies_sample=biographies_sample,
    )


def _pack_rows(
    rows: list[tuple[Any, ...]],
    schema: list[tuple[str, Any]],
) -> dict[str, np.ndarray]:
    if not rows:
        return {name: np.empty(0, dtype=dtype) for name, dtype in schema}
    cols: dict[str, np.ndarray] = {}
    for col_idx, (name, dtype) in enumerate(schema):
        cols[name] = np.array([r[col_idx] for r in rows], dtype=dtype)
    return cols


class SingleElectronImageAccumulator:
    """Accumulates individual chronological detector hits (+1 count per electron) into 2D SEM matrices."""

    def __init__(
        self,
        nx: int,
        ny: int,
        *,
        fov_x_nm: float,
        fov_y_nm: float,
        snapshot_frames: Sequence[int] = (1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 80),
    ) -> None:
        self.nx = int(nx)
        self.ny = int(ny)
        self.fov_x_nm = float(fov_x_nm)
        self.fov_y_nm = float(fov_y_nm)
        self.snapshot_frames = set(int(f) for f in snapshot_frames)

        self.counts: dict[str, np.ndarray] = {
            ch: np.zeros((self.ny, self.nx), dtype=np.uint32)
            for ch in DEFAULT_ACCUM_CHANNELS
        }
        self.snapshots: dict[int, dict[str, np.ndarray]] = {}
        self.frames_completed: int = 0
        self.total_hits_recorded: int = 0

        # Chunked raw hit stream buffers (concatenated cleanly on finalize)
        self._chunks: list[dict[str, np.ndarray]] = []
        self._event_offset: int = 0
        self._track_offset: int = 0

    def add_frame_hits(
        self,
        hits: Sequence[DetectorSimHit],
        *,
        frame_idx: int,
        pvc_barrier_map_V: np.ndarray | None = None,
        extractor_gain_eV: float = 0.0,
        etd_bias_V: float = 0.0,
        r_ch_nm: float = 1530.0,
        wd_nm: float = 260.0,
        extractor_V_nm: float | None = None,
        se_spec_energy_cutoff_eV: float = 50.0,
        n_events_in_frame: int = 0,
        n_tracks_in_frame: int = 0,
    ) -> int:
        """Sort frame hits chronologically, filter physical PVC barrier if given, and increment +1 per hit."""
        sorted_hits = sorted(hits, key=lambda h: (float(h.tof_ns), int(h.hit_id)))

        h_seq: list[int] = []
        f_idx_l: list[int] = []
        ev_id_l: list[int] = []
        tr_id_l: list[int] = []
        tof_l: list[float] = []
        pix_x_l: list[int] = []
        pix_y_l: list[int] = []
        disp_r_l: list[int] = []
        disp_c_l: list[int] = []
        det_id_l: list[int] = []
        seg_id_l: list[int] = []
        sp_id_l: list[int] = []
        e_hit_l: list[float] = []
        x_l: list[float] = []
        y_l: list[float] = []
        z_l: list[float] = []
        ovol_l: list[int] = []

        use_pot_gain = (extractor_V_nm is not None) or (etd_bias_V > 0.0)
        etd_r = min(0.22 * r_ch_nm, min(0.085 * r_ch_nm, 0.18 * wd_nm) * 3.2)
        r0_etd = 0.72 * etd_r
        cx_etd, cz_etd = 0.68 * r_ch_nm, 0.50 * wd_nm
        lam_etd = 1.15 * r_ch_nm
        e_ext_val = max(0.0, -float(extractor_V_nm)) if extractor_V_nm is not None else 0.0
        px_nm = self.fov_x_nm / float(self.nx)
        py_nm = self.fov_y_nm / float(self.ny)

        def _phi_etd_v(px: float, py: float, pz: float) -> float:
            if etd_bias_V <= 0.0:
                return 0.0
            r = ((px - cx_etd) ** 2 + py * py + (pz - cz_etd) ** 2) ** 0.5
            if r <= r0_etd:
                return float(etd_bias_V)
            return float(etd_bias_V) * (r0_etd / r) * np.exp(-(r - r0_etd) / lam_etd)

        accepted = 0
        for h in sorted_hits:
            ix = int(h.pixel_ix)
            iy = int(h.pixel_iy)
            if not (0 <= ix < self.nx and 0 <= iy < self.ny):
                continue
            disp_r = (self.ny - 1) - iy
            disp_c = ix
            did = int(h.detector_id)
            sid = int(h.segment_id)
            e_hit = float(h.entry_energy_eV)
            if use_pot_gain:
                x_em = -0.5 * self.fov_x_nm + (ix + 0.5) * px_nm
                y_em = -0.5 * self.fov_y_nm + (iy + 0.5) * py_nm
                phi_emit = float(_phi_etd_v(x_em, y_em, 0.0))
                z_clamped = max(-150.0, min(float(wd_nm), float(h.entry_pos_nm[2])))
                phi_hit = float(
                    _phi_etd_v(
                        float(h.entry_pos_nm[0]),
                        float(h.entry_pos_nm[1]),
                        float(h.entry_pos_nm[2]),
                    )
                ) + e_ext_val * z_clamped
                vac_gain = max(0.0, phi_hit - phi_emit)
            else:
                vac_gain = float(extractor_gain_eV)
            e_spec = max(0.0, e_hit - vac_gain)

            # Optional physical floating-conductor PVC barrier recapture for low-energy SEs
            if pvc_barrier_map_V is not None and did in (0, 1):
                v_bar = float(pvc_barrier_map_V[iy, ix])
                if v_bar > 0.0 and e_spec <= se_spec_energy_cutoff_eV and e_spec < v_bar:
                    continue

            # Explicit electron-by-electron +1 count update!
            self.counts["All_Detected"][disp_r, disp_c] += 1
            if did == 1:
                self.counts["InLens_Total"][disp_r, disp_c] += 1
                if e_spec <= se_spec_energy_cutoff_eV:
                    self.counts["InLens_SE"][disp_r, disp_c] += 1
                else:
                    self.counts["InLens_BSE_50V"][disp_r, disp_c] += 1
            elif did == 0:
                self.counts["ETD"][disp_r, disp_c] += 1
            elif did == 2:
                if sid in (4, 5):
                    self.counts["BSE_Low"][disp_r, disp_c] += 1
                else:
                    self.counts["BSE_Annular"][disp_r, disp_c] += 1
                    q_key = f"BSE_Q{max(0, min(3, sid))}"
                    self.counts[q_key][disp_r, disp_c] += 1

            h_seq.append(self.total_hits_recorded)
            f_idx_l.append(int(frame_idx))
            ev_id_l.append(int(h.event_id) + self._event_offset)
            tr_id_l.append(int(h.track_id) + self._track_offset)
            tof_l.append(float(h.tof_ns))
            pix_x_l.append(ix)
            pix_y_l.append(iy)
            disp_r_l.append(disp_r)
            disp_c_l.append(disp_c)
            det_id_l.append(did)
            seg_id_l.append(sid)
            sp_id_l.append(int(h.species))
            e_hit_l.append(e_hit)
            x_l.append(float(h.entry_pos_nm[0]))
            y_l.append(float(h.entry_pos_nm[1]))
            z_l.append(float(h.entry_pos_nm[2]))
            ovol_l.append(int(h.origin_volume_id))

            self.total_hits_recorded += 1
            accepted += 1

        if accepted > 0:
            self._chunks.append(
                {
                    "hit_seq": np.asarray(h_seq, dtype=np.int64),
                    "frame_idx": np.asarray(f_idx_l, dtype=np.int32),
                    "event_id": np.asarray(ev_id_l, dtype=np.int64),
                    "track_id": np.asarray(tr_id_l, dtype=np.int64),
                    "hit_time_ns": np.asarray(tof_l, dtype=np.float64),
                    "pixel_ix": np.asarray(pix_x_l, dtype=np.int16),
                    "pixel_iy": np.asarray(pix_y_l, dtype=np.int16),
                    "display_row": np.asarray(disp_r_l, dtype=np.int16),
                    "display_col": np.asarray(disp_c_l, dtype=np.int16),
                    "detector_id": np.asarray(det_id_l, dtype=np.int8),
                    "segment_id": np.asarray(seg_id_l, dtype=np.int8),
                    "species_id": np.asarray(sp_id_l, dtype=np.int8),
                    "entry_energy_eV": np.asarray(e_hit_l, dtype=np.float32),
                    "entry_x_nm": np.asarray(x_l, dtype=np.float32),
                    "entry_y_nm": np.asarray(y_l, dtype=np.float32),
                    "entry_z_nm": np.asarray(z_l, dtype=np.float32),
                    "origin_volume_id": np.asarray(ovol_l, dtype=np.int16),
                }
            )

        self._event_offset += max(n_events_in_frame, self.nx * self.ny)
        self._track_offset += max(n_tracks_in_frame, accepted + 1)
        self.frames_completed += 1

        if self.frames_completed in self.snapshot_frames:
            self.snapshots[self.frames_completed] = {
                ch: arr.copy() for ch, arr in self.counts.items()
            }
        return accepted

    def finalize_hit_stream(self) -> dict[str, np.ndarray]:
        if not self._chunks:
            return {
                "hit_seq": np.empty(0, dtype=np.int64),
                "frame_idx": np.empty(0, dtype=np.int32),
                "event_id": np.empty(0, dtype=np.int64),
                "track_id": np.empty(0, dtype=np.int64),
                "hit_time_ns": np.empty(0, dtype=np.float64),
                "pixel_ix": np.empty(0, dtype=np.int16),
                "pixel_iy": np.empty(0, dtype=np.int16),
                "display_row": np.empty(0, dtype=np.int16),
                "display_col": np.empty(0, dtype=np.int16),
                "detector_id": np.empty(0, dtype=np.int8),
                "segment_id": np.empty(0, dtype=np.int8),
                "species_id": np.empty(0, dtype=np.int8),
                "entry_energy_eV": np.empty(0, dtype=np.float32),
                "entry_x_nm": np.empty(0, dtype=np.float32),
                "entry_y_nm": np.empty(0, dtype=np.float32),
                "entry_z_nm": np.empty(0, dtype=np.float32),
                "origin_volume_id": np.empty(0, dtype=np.int16),
            }
        keys = list(self._chunks[0].keys())
        return {k: np.concatenate([c[k] for c in self._chunks]) for k in keys}


def _write_columns_hdf5_group(grp: h5py.Group, cols: Mapping[str, np.ndarray]) -> None:
    str_dt = h5py.string_dtype(encoding="utf-8")
    for k, arr in cols.items():
        if arr.dtype == object:
            data = [str(x) if x is not None else "" for x in arr.tolist()]
            grp.create_dataset(k, data=data, dtype=str_dt)
        elif arr.size > 0:
            grp.create_dataset(k, data=arr, compression="gzip", compression_opts=4)
        else:
            grp.create_dataset(k, data=arr)


def _write_columns_parquet(path: Path, cols: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, pa.Array] = {}
    for k, arr in cols.items():
        if arr.dtype == object:
            arrays[k] = pa.array([str(x) if x is not None else "" for x in arr.tolist()], type=pa.string())
        else:
            arrays[k] = pa.array(arr)
    table = pa.table(arrays)
    pq.write_table(table, path, compression="zstd")


def export_lifehistory_raw_bundle(
    out_dir: Path,
    dataset: LifeHistoryDataset,
    accum_conditions: Mapping[str, SingleElectronImageAccumulator],
    *,
    metadata: Mapping[str, Any] | None = None,
    inplace_sync_dir: Path | None = None,
) -> dict[str, Path]:
    """Export full raw life-history, interface crossings, and +1 hit stream to HDF5, Parquet, JSONL, and Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = out_dir / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write HDF5 master raw file
    h5_path = out_dir / "case05_electron_lifehistory.h5"
    finalized_streams: dict[str, dict[str, np.ndarray]] = {}
    with h5py.File(h5_path, "w") as hf:
        hf.attrs["schema"] = "vsem_eb_ss_full_lifehistory_v1"
        hf.attrs["volumes_json"] = json.dumps(dataset.volumes_meta, ensure_ascii=False)
        if metadata is not None:
            hf.attrs["metadata_json"] = json.dumps(dict(metadata), ensure_ascii=False)

        lh_grp = hf.create_group("lifehistory")
        _write_columns_hdf5_group(lh_grp.create_group("tracks"), dataset.tracks)
        _write_columns_hdf5_group(lh_grp.create_group("life_events"), dataset.life_events)
        _write_columns_hdf5_group(
            lh_grp.create_group("interface_crossings"), dataset.interface_crossings
        )
        _write_columns_hdf5_group(
            lh_grp.create_group("trajectory_points"), dataset.trajectory_points
        )

        acc_grp = hf.create_group("accumulation")
        for cond_id, acc in accum_conditions.items():
            cg = acc_grp.create_group(cond_id)
            cg.attrs["nx"] = acc.nx
            cg.attrs["ny"] = acc.ny
            cg.attrs["fov_x_nm"] = acc.fov_x_nm
            cg.attrs["fov_y_nm"] = acc.fov_y_nm
            cg.attrs["frames_completed"] = acc.frames_completed
            cg.attrs["total_hits_recorded"] = acc.total_hits_recorded

            stream = acc.finalize_hit_stream()
            finalized_streams[cond_id] = stream
            _write_columns_hdf5_group(cg.create_group("detector_hit_stream"), stream)

            cnt_grp = cg.create_group("final_counts_uint32")
            for ch, arr in acc.counts.items():
                cnt_grp.create_dataset(ch, data=arr, compression="gzip", compression_opts=4)

            if acc.snapshots:
                snap_grp = cg.create_group("progressive_snapshots_uint32")
                for f_num, snap_dict in sorted(acc.snapshots.items()):
                    fg = snap_grp.create_group(f"frame_{f_num:04d}")
                    for ch, arr in snap_dict.items():
                        fg.create_dataset(ch, data=arr, compression="gzip", compression_opts=4)

    # 2. Write Apache Parquet tables + tar.gz bundle
    _write_columns_parquet(parquet_dir / "tracks.parquet", dataset.tracks)
    _write_columns_parquet(parquet_dir / "life_events.parquet", dataset.life_events)
    _write_columns_parquet(parquet_dir / "interface_crossings.parquet", dataset.interface_crossings)
    _write_columns_parquet(parquet_dir / "trajectory_points.parquet", dataset.trajectory_points)
    for cond_id, stream in finalized_streams.items():
        _write_columns_parquet(parquet_dir / f"detector_hits_{cond_id}.parquet", stream)

    # 3. Write human-readable JSONL sample biographies + Schema documentation
    bio_path = out_dir / "sample_electron_biographies.jsonl"
    with open(bio_path, "w", encoding="utf-8") as bf:
        for row in dataset.biographies_sample:
            bf.write(json.dumps(row, ensure_ascii=False) + "\n")

    schema_md = out_dir / "README_RAW_DATA_SCHEMA.md"
    schema_md.write_text(
        "# VSEM_EB_SS Case 05 Full Electron Life-History & Single-Electron +1 Accumulation Raw Data Schema\n\n"
        "- `case05_electron_lifehistory.h5`: Master HDF5 containing:\n"
        "  - `/lifehistory/tracks`: One row per simulated electron/particle with `track_id`, `parent_track_id`, `event_id`, `(pixel_ix, pixel_iy)`, `species`, `birth_time_ns`, `end_time_ns`, `(birth_x/y/z_nm)`, `(end_x/y/z_nm)`, `origin_volume/material`, `terminal_volume/material`, `fate`, `media_sequence`, `n_events`, `n_interface_crossings`.\n"
        "  - `/lifehistory/life_events`: Every chronological event (`BIRTH`, `INTERFACE_CROSS`, `INTERFACE_REFLECT`, `BULK_SCATTER`, `DETECTOR_HIT`, `TRAPPED`, `ABSORBED`, `ESCAPED_WORLD`) with `(time_ns, x_nm, y_nm, z_nm)`, `energy_before_eV -> energy_after_eV`, `from_volume (from_material) -> to_volume (to_material)`.\n"
        "  - `/lifehistory/interface_crossings`: Dedicated table of every material boundary crossing and surface-barrier reflection.\n"
        "  - `/lifehistory/trajectory_points`: Un-clamped 4D `(track_id, pt_seq, time_ns, x_nm, y_nm, z_nm, energy_eV, volume_name, material)` coordinates.\n"
        "  - `/accumulation/<cond_id>/detector_hit_stream`: Chronological individual detected electron stream; each hit adds `+1` to `(display_row, display_col)`.\n"
        "  - `/accumulation/<cond_id>/final_counts_uint32/<channel>`: Exact raw `uint32` integer counts summed `+1` per detected electron.\n"
        "  - `/accumulation/<cond_id>/progressive_snapshots_uint32/frame_XXXX/<channel>`: Cumulative snapshots across progressive frames.\n"
        "- `parquet/*.parquet`: Identical columnar tables in Zstd-compressed Apache Parquet for Pandas/Polars/DuckDB/PyArrow.\n"
        "- `sample_electron_biographies.jsonl`: Complete JSON life stories for representative tracks across all species and detector/absorption fates.\n",
        encoding="utf-8",
    )

    parquet_tar = out_dir / "case05_raw_parquet_bundle.tar.gz"
    with tarfile.open(parquet_tar, "w:gz") as tf:
        for fp in sorted(parquet_dir.glob("*.parquet")):
            tf.add(fp, arcname=f"parquet/{fp.name}")
        tf.add(bio_path, arcname=bio_path.name)
        tf.add(schema_md, arcname=schema_md.name)

    out_paths = {
        "h5": h5_path,
        "parquet_tar": parquet_tar,
        "bio_jsonl": bio_path,
        "schema_md": schema_md,
    }

    if inplace_sync_dir is not None:
        sync_dir = Path(inplace_sync_dir)
        sync_dir.mkdir(parents=True, exist_ok=True)
        for src in (h5_path, parquet_tar):
            write_bytes_inplace_preserve_drive_id(sync_dir / src.name, src)

    return out_paths


def load_lifehistory_raw_bundle(h5_path: Path) -> dict[str, Any]:
    """Load life-history tables, volume metadata, and +1 count matrices from ``case05_electron_lifehistory.h5``."""
    out: dict[str, Any] = {
        "volumes": [],
        "metadata": {},
        "lifehistory": {},
        "accumulation": {},
    }
    with h5py.File(h5_path, "r") as hf:
        if "volumes_json" in hf.attrs:
            out["volumes"] = json.loads(str(hf.attrs["volumes_json"]))
        if "metadata_json" in hf.attrs:
            out["metadata"] = json.loads(str(hf.attrs["metadata_json"]))

        for tname in ("tracks", "life_events", "interface_crossings", "trajectory_points"):
            if "lifehistory" in hf and tname in hf["lifehistory"]:
                grp = hf["lifehistory"][tname]
                cols: dict[str, np.ndarray] = {}
                for k in grp.keys():
                    ds = grp[k]
                    if h5py.check_string_dtype(ds.dtype) is not None:
                        vals = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in ds[:]]
                        cols[k] = np.array(vals, dtype=object)
                    else:
                        cols[k] = ds[:]
                out["lifehistory"][tname] = cols

        if "accumulation" in hf:
            for cond_id in hf["accumulation"].keys():
                cg = hf["accumulation"][cond_id]
                c_obj: dict[str, Any] = {
                    "nx": int(cg.attrs.get("nx", 224)),
                    "ny": int(cg.attrs.get("ny", 224)),
                    "fov_x_nm": float(cg.attrs.get("fov_x_nm", 540.0)),
                    "fov_y_nm": float(cg.attrs.get("fov_y_nm", 540.0)),
                    "frames_completed": int(cg.attrs.get("frames_completed", 0)),
                    "total_hits_recorded": int(cg.attrs.get("total_hits_recorded", 0)),
                    "final_counts": {},
                    "snapshots": {},
                    "detector_hit_stream": {},
                }
                if "final_counts_uint32" in cg:
                    for ch in cg["final_counts_uint32"].keys():
                        c_obj["final_counts"][ch] = cg["final_counts_uint32"][ch][:]
                if "progressive_snapshots_uint32" in cg:
                    for fk in cg["progressive_snapshots_uint32"].keys():
                        fnum = int(fk.split("_")[-1])
                        c_obj["snapshots"][fnum] = {
                            ch: cg["progressive_snapshots_uint32"][fk][ch][:]
                            for ch in cg["progressive_snapshots_uint32"][fk].keys()
                        }
                if "detector_hit_stream" in cg:
                    sg = cg["detector_hit_stream"]
                    c_obj["detector_hit_stream"] = {k: sg[k][:] for k in sg.keys()}
                out["accumulation"][cond_id] = c_obj
    return out
