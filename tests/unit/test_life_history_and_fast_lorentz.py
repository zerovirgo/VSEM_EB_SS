"""Unit tests for un-clamped trajectory clipping, fast CPU/CUDA vacuum Lorentz pushers,
full birth-to-death per-electron life-history extraction, +1 image accumulation, and HDF5/Parquet I/O.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from vsem_eb_ss.core.schema import (
    BeamEvent,
    DetectorSimHit,
    ParticleSpecies,
    ProcessType,
    TrackFlag,
)
from vsem_eb_ss.fields.em_fields import (
    CompositeEMField,
    ExtractorField,
    MagneticImmersionLens,
    RetardingField,
)
from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, VolumeRole, translation_matrix
from vsem_eb_ss.geometry.sram_cases import SRAMMEOLSpecimen, build_sram_chamber_geometry
from vsem_eb_ss.materials import get_material
from vsem_eb_ss.pipeline import (
    SingleElectronImageAccumulator,
    export_lifehistory_raw_bundle,
    extract_full_life_history,
    load_lifehistory_raw_bundle,
    write_bytes_inplace_preserve_drive_id,
)
from vsem_eb_ss.transport import TransportEngine
from vsem_eb_ss.viz.g10e_viewer import _clip_polyline_to_envelope


def _build_two_layer_det_geometry(*, world_z_nm: float = 700.0) -> GeoManager:
    """Build a 2-layer W-cap / SiO2-ILD / Si-sub specimen plus an overhead InLens detector."""
    mgr = GeoManager("two_layer_lifehistory")
    med_vac = mgr.create_medium("Vacuum", get_material("Vacuum"), medium_id=0)
    med_si = mgr.create_medium("Si", get_material("Si"), medium_id=1)
    med_ox = mgr.create_medium("SiO2", get_material("SiO2"), medium_id=2)
    med_w = mgr.create_medium("W", get_material("W"), medium_id=3)
    med_det = mgr.create_medium(
        "InLens_Si",
        get_material("Si"),
        medium_id=4,
        is_sensitive_detector=True,
        detector_id=1,
    )

    world = GeoVolume("World", Box(1800.0, 1800.0, world_z_nm), med_vac)
    world.add_node(
        GeoVolume("SiSub", Box(900.0, 900.0, 80.0), med_si),
        name="L0_SiSub",
        transform_4x4=translation_matrix(0.0, 0.0, -70.0),
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    world.add_node(
        GeoVolume("SiO2Layer", Box(900.0, 900.0, 20.0), med_ox),
        name="L1_SiO2",
        transform_4x4=translation_matrix(0.0, 0.0, -20.0),
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    world.add_node(
        GeoVolume("WCap", Box(400.0, 400.0, 10.0), med_w),
        name="L2_WCap",
        transform_4x4=translation_matrix(0.0, 0.0, -5.0),
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    world.add_node(
        GeoVolume("InLensPlate", Box(1200.0, 1200.0, 30.0), med_det),
        name="InLens_Detector",
        transform_4x4=translation_matrix(0.0, 0.0, 215.0),
        metadata={"role": int(VolumeRole.DETECTOR), "segment_id": 0},
    )
    mgr.set_top_volume(world)
    return mgr


def _make_beam_events(n: int = 24, energy_eV: float = 1200.0, z0_nm: float = 120.0) -> list[BeamEvent]:
    events: list[BeamEvent] = []
    for idx in range(n):
        ix = idx % 2
        iy = (idx // 2) % 2
        x = -20.0 if ix == 0 else 20.0
        y = -20.0 if iy == 0 else 20.0
        events.append(
            BeamEvent(
                event_id=idx,
                pixel_ix=ix,
                pixel_iy=iy,
                scan_time_ns=idx * 50.0,
                pos_nm=np.array([x, y, z0_nm], dtype=np.float64),
                dir=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                energy_eV=energy_eV,
                beam_current_pA=10.0,
                dwell_time_ns=50.0,
            )
        )
    return events


def test_clip_polyline_never_flattens_out_of_box_se3_tracks() -> None:
    """Out-of-envelope SE3 tracks must return empty (0, 3), never clamped flat along z_max."""
    se3_chamber_wall = np.array(
        [
            [620.0, 40.0, 210.0],
            [700.0, 65.0, 185.0],
            [880.0, 90.0, 140.0],
        ],
        dtype=np.float64,
    )
    clipped_out = _clip_polyline_to_envelope(se3_chamber_wall, env_xy=270.0, env_z_min=-145.0, env_z_max=95.0)
    assert clipped_out.shape == (0, 3)

    crossing = np.array(
        [
            [10.0, -5.0, 12.0],
            [45.0, 10.0, 150.0],
        ],
        dtype=np.float64,
    )
    clipped_cross = _clip_polyline_to_envelope(crossing, env_xy=270.0, env_z_min=-145.0, env_z_max=95.0)
    assert clipped_cross.shape[0] == 2
    assert np.allclose(clipped_cross[0], [10.0, -5.0, 12.0], atol=1e-6)
    assert np.isclose(clipped_cross[-1, 2], 95.0, atol=1e-4)


def test_fast_cpu_vacuum_lorentz_extraction_retarding_and_world_exit() -> None:
    """Fast CPU vacuum Lorentz kernel must match Boris/RK45 physics, mirror low-E SEs, and log world exit."""
    geo = _build_two_layer_det_geometry(world_z_nm=700.0)
    em_extract = CompositeEMField(
        [
            ExtractorField(E_ext_V_nm=-0.015, z_min_nm=0.0, z_max_nm=260.0),
            MagneticImmersionLens(B0_T=0.04, a_nm=400.0, z0_nm=0.0, profile="glaser"),
        ]
    )
    events = _make_beam_events(n=36, energy_eV=1000.0, z0_nm=110.0)

    eng_fast = TransportEngine(seed=101, vacuum_lorentz_method="boris", record_vertices=True, max_vertices_per_track=512)
    res_fast = eng_fast.run(geo, events, em_field=em_extract, backend="cpu", record_trajectories=True)

    eng_ref = TransportEngine(seed=101, vacuum_lorentz_method="rk45", record_vertices=True, max_vertices_per_track=512)
    res_ref = eng_ref.run(geo, events, em_field=em_extract, backend="cpu", record_trajectories=True)

    assert len(res_fast.detector_hits) > 0
    assert len(res_ref.detector_hits) > 0
    rel_diff = abs(len(res_fast.detector_hits) - len(res_ref.detector_hits)) / max(1, len(res_ref.detector_hits))
    assert rel_diff < 0.25

    # Retarding barrier V_top = -18 V above sample must turn around ultra-low-energy SEs
    em_retard = CompositeEMField(
        [
            RetardingField(z_min_nm=0.5, z_max_nm=80.0, V_bottom_V=0.0, V_top_V=-18.0),
        ]
    )
    geo_open = _build_two_layer_det_geometry(world_z_nm=500.0)
    eng_ret = TransportEngine(seed=202, vacuum_lorentz_method="boris", record_vertices=True, max_vertices_per_track=512)
    res_ret = eng_ret.run(geo_open, _make_beam_events(n=30, energy_eV=800.0, z0_nm=100.0), em_field=em_retard, backend="cpu", record_trajectories=True)

    # Check escaped-world tracks (ESCAPED and not DETECTED) terminate explicitly with BOUNDARY_CROSS near world bounds without NaNs
    escaped = [
        t
        for t in res_ret.tracks
        if (int(t.flags) & int(TrackFlag.ESCAPED)) and not (int(t.flags) & int(TrackFlag.DETECTED))
    ]
    assert len(escaped) > 0
    v_by_tid: dict[int, list] = {}
    for v in res_ret.vertices:
        v_by_tid.setdefault(int(v.track_id), []).append(v)
    for t in escaped[:15]:
        tverts = sorted(v_by_tid.get(int(t.track_id), []), key=lambda x: (x.time_ns, x.vertex_id))
        assert len(tverts) >= 1
        assert tverts[-1].process_type == ProcessType.BOUNDARY_CROSS
        assert np.all(np.isfinite(tverts[-1].pos_nm))
        assert np.max(np.abs(tverts[-1].pos_nm)) <= 901.0

    # Retarding field V_top = -18 V must block all electrons born <= 18 eV from crossing to the overhead detector
    res_no_ret = TransportEngine(seed=202, vacuum_lorentz_method="boris").run(
        geo_open, _make_beam_events(n=30, energy_eV=800.0, z0_nm=100.0), em_field=None, backend="cpu"
    )
    t_map = {int(t.track_id): t for t in res_ret.tracks}
    assert len(res_ret.detector_hits) < len(res_no_ret.detector_hits) * 0.65
    assert all(float(t_map[int(h.track_id)].initial_energy_eV) > 18.0 for h in res_ret.detector_hits)


def test_fast_cuda_cudasim_vacuum_lorentz_parity() -> None:
    """NUMBA_ENABLE_CUDASIM=1 must invoke CUDA wavefront + kernel_vacuum_lorentz_cuda without error."""
    code = """
import numpy as np
from vsem_eb_ss.core.schema import BeamEvent
from vsem_eb_ss.fields.em_fields import CompositeEMField, ExtractorField, MagneticImmersionLens
from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, VolumeRole, translation_matrix
from vsem_eb_ss.materials import get_material
from vsem_eb_ss.transport import TransportEngine

mgr = GeoManager("cudasim_vac")
mv = mgr.create_medium("Vacuum", get_material("Vacuum"), medium_id=0)
msi = mgr.create_medium("Si", get_material("Si"), medium_id=1)
md = mgr.create_medium("InLens", get_material("Si"), medium_id=2, is_sensitive_detector=True, detector_id=1)
w = GeoVolume("World", Box(1600.0, 1600.0, 700.0), mv)
w.add_node(GeoVolume("Wafer", Box(800.0, 800.0, 100.0), msi), name="Wafer_0", transform_4x4=translation_matrix(0, 0, -50.0), metadata={"role": int(VolumeRole.SPECIMEN)})
w.add_node(GeoVolume("Det", Box(1200.0, 1200.0, 30.0), md), name="InLens_Det", transform_4x4=translation_matrix(0, 0, 210.0), metadata={"role": int(VolumeRole.DETECTOR), "segment_id": 0})
mgr.set_top_volume(w)
events = [
    BeamEvent(i, i % 2, 0, i * 20.0, np.array([0.0, 0.0, 110.0]), np.array([0.0, 0.0, -1.0]), 1200.0, 10.0, 20.0)
    for i in range(12)
]
em = CompositeEMField([ExtractorField(-0.012, 0.0, 220.0), MagneticImmersionLens(0.04, 400.0, 0.0)])
res_cu = TransportEngine(seed=77, record_vertices=True, max_vertices_per_track=256).run(mgr, events, em_field=em, backend="cuda", record_trajectories=True)
assert len(res_cu.tracks) > 12
assert len(res_cu.detector_hits) >= 1
print("CUDASIM_OK", len(res_cu.tracks), len(res_cu.detector_hits))
"""
    env = os.environ.copy()
    env["NUMBA_ENABLE_CUDASIM"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"CUDASIM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CUDASIM_OK" in proc.stdout


def test_full_life_history_and_hdf5_parquet_roundtrip(tmp_path: Path) -> None:
    """Every track must record BIRTH, monotonic time_ns, exact interface crossings, terminal fate, and lossless I/O."""
    spec = SRAMMEOLSpecimen(lx_nm=580.0, ly_nm=580.0)
    geo = build_sram_chamber_geometry(spec, chamber_model="g10e", verify_overlaps=False)
    em = CompositeEMField(
        [
            ExtractorField(E_ext_V_nm=-0.010, z_min_nm=0.0, z_max_nm=260.0),
            MagneticImmersionLens(B0_T=0.042, a_nm=380.0, z0_nm=0.0),
        ]
    )
    # 16 PEs hitting W MD bar + Si3N4 SAC + OpenMD at 1500 eV so particles traverse multi-layer interfaces and reach chamber
    pts_xy = [(0.0, 0.0), (25.0, 0.0), (0.0, 75.0), (-50.0, 20.0)]
    events = [
        BeamEvent(
            event_id=i,
            pixel_ix=i % 4,
            pixel_iy=i // 4,
            scan_time_ns=i * 60.0,
            pos_nm=np.array([pts_xy[i % 4][0], pts_xy[i % 4][1], 210.0], dtype=np.float64),
            dir=np.array([0.0, 0.0, -1.0], dtype=np.float64),
            energy_eV=1500.0,
            beam_current_pA=10.0,
            dwell_time_ns=60.0,
        )
        for i in range(16)
    ]

    eng = TransportEngine(seed=303, record_vertices=True, max_vertices_per_track=2048)
    sim_res = eng.run(geo, events, em_field=em, backend="cpu", record_trajectories=True)

    ds = extract_full_life_history(sim_res, events, geo, include_trajectory_points=True, max_biography_samples=64)
    n_tracks = len(ds.tracks["track_id"])
    assert n_tracks == len(sim_res.tracks)
    assert "ABSORBED" not in set(ds.tracks["species"].tolist())
    assert "PE" in set(ds.tracks["species"].tolist())
    assert len(ds.interface_crossings["track_id"]) > 0
    assert np.all(ds.tracks["n_events"] >= 2)
    assert np.all(ds.tracks["end_time_ns"] >= ds.tracks["birth_time_ns"])

    # Verify BIRTH step_seq == 0 and monotonic time_ns + terminal event per track
    le = ds.life_events
    ev_by_tid: dict[int, list[int]] = {}
    for row_i, tid in enumerate(le["track_id"]):
        ev_by_tid.setdefault(int(tid), []).append(row_i)

    valid_terms = {"DETECTOR_HIT", "TRAPPED", "ABSORBED", "ESCAPED_WORLD"}
    for tid in ds.tracks["track_id"]:
        rows = ev_by_tid[int(tid)]
        seqs = [int(le["step_seq"][r]) for r in rows]
        times = [float(le["time_ns"][r]) for r in rows]
        assert seqs == list(range(len(rows)))
        assert all(times[k + 1] >= times[k] - 1e-12 for k in range(len(times) - 1))
        assert str(le["event_kind"][rows[0]]) == "BIRTH"
        assert str(le["event_kind"][rows[-1]]) in valid_terms

    # Verify interface crossings specify non-empty from/to materials and cross specimen <-> vacuum/layers
    ic = ds.interface_crossings
    assert any(
        str(ic["from_material"][k]) != str(ic["to_material"][k])
        or str(ic["from_volume"][k]) != str(ic["to_volume"][k])
        for k in range(len(ic["track_id"]))
    )

    # Verify chamber tracks remain un-clamped above z = 95 nm!
    assert float(np.max(ds.trajectory_points["z_nm"])) > 100.0

    # SingleElectronImageAccumulator integration & HDF5/Parquet roundtrip
    acc = SingleElectronImageAccumulator(4, 4, fov_x_nm=540.0, fov_y_nm=540.0, snapshot_frames=(1, 2))
    acc.add_frame_hits(sim_res.detector_hits, frame_idx=0, n_events_in_frame=len(events), n_tracks_in_frame=n_tracks)
    assert int(acc.counts["All_Detected"].sum()) == acc.total_hits_recorded

    sync_dir = tmp_path / "inplace_sync"
    sync_dir.mkdir()
    pre_h5 = sync_dir / "case05_electron_lifehistory.h5"
    pre_h5.write_bytes(b"placeholder")
    inode_before = pre_h5.stat().st_ino

    out_paths = export_lifehistory_raw_bundle(
        tmp_path,
        ds,
        {"lv_1500v": acc},
        metadata={"case_id": "05_test"},
        inplace_sync_dir=sync_dir,
    )
    assert out_paths["h5"].exists()
    assert out_paths["parquet_tar"].exists()
    assert out_paths["bio_jsonl"].exists()
    assert out_paths["schema_md"].exists()
    assert pre_h5.stat().st_ino == inode_before

    loaded = load_lifehistory_raw_bundle(out_paths["h5"])
    assert len(loaded["lifehistory"]["tracks"]["track_id"]) == n_tracks
    assert len(loaded["lifehistory"]["interface_crossings"]["track_id"]) == len(ic["track_id"])
    assert np.array_equal(loaded["accumulation"]["lv_1500v"]["final_counts"]["All_Detected"], acc.counts["All_Detected"])

    pq_tracks = pq.read_table(tmp_path / "parquet" / "tracks.parquet")
    assert pq_tracks.num_rows == n_tracks
    with tarfile.open(out_paths["parquet_tar"], "r:gz") as tf:
        assert "parquet/tracks.parquet" in tf.getnames()

    # Check direct helper on bytes & Path
    txt_target = tmp_path / "in_place.txt"
    txt_target.write_bytes(b"old-long-content-123456")
    inod = txt_target.stat().st_ino
    write_bytes_inplace_preserve_drive_id(txt_target, b"short")
    assert txt_target.stat().st_ino == inod
    assert txt_target.read_bytes() == b"short"


def test_single_electron_accumulator_conservation_flip_y_and_pvc() -> None:
    """Accumulator must sum +1 per hit on flipped display rows, partition channels cleanly, and enforce PVC."""
    acc = SingleElectronImageAccumulator(4, 4, fov_x_nm=100.0, fov_y_nm=100.0, snapshot_frames=(1, 2))
    hits_f1 = [
        # ix=1, iy=3 -> display_row = (4 - 1) - 3 = 0, display_col = 1 -> InLens SE
        DetectorSimHit(0, 0, 10, detector_id=1, segment_id=0, entry_pos_nm=np.zeros(3), entry_dir=np.array([0, 0, 1.0]), entry_energy_eV=8.0, deposited_energy_eV=8.0, tof_ns=3.5, pixel_ix=1, pixel_iy=3, species=ParticleSpecies.SE1, origin_volume_id=1),
        # ix=2, iy=0 -> display_row = 3, display_col = 2 -> InLens BSE (>50V)
        DetectorSimHit(1, 1, 11, detector_id=1, segment_id=0, entry_pos_nm=np.zeros(3), entry_dir=np.array([0, 0, 1.0]), entry_energy_eV=120.0, deposited_energy_eV=120.0, tof_ns=1.2, pixel_ix=2, pixel_iy=0, species=ParticleSpecies.BSE, origin_volume_id=1),
        # ETD
        DetectorSimHit(2, 2, 12, detector_id=0, segment_id=0, entry_pos_nm=np.zeros(3), entry_dir=np.array([1.0, 0, 0]), entry_energy_eV=6.0, deposited_energy_eV=6.0, tof_ns=8.0, pixel_ix=1, pixel_iy=3, species=ParticleSpecies.SE2, origin_volume_id=1),
        # BSE Quad Q2
        DetectorSimHit(3, 3, 13, detector_id=2, segment_id=2, entry_pos_nm=np.zeros(3), entry_dir=np.array([0, 0, 1.0]), entry_energy_eV=600.0, deposited_energy_eV=600.0, tof_ns=2.0, pixel_ix=0, pixel_iy=1, species=ParticleSpecies.BSE, origin_volume_id=1),
        # Low-angle BSE (seg=4)
        DetectorSimHit(4, 4, 14, detector_id=2, segment_id=4, entry_pos_nm=np.zeros(3), entry_dir=np.array([0, 1.0, 0]), entry_energy_eV=520.0, deposited_energy_eV=520.0, tof_ns=2.1, pixel_ix=0, pixel_iy=1, species=ParticleSpecies.BSE, origin_volume_id=1),
    ]
    n_acc1 = acc.add_frame_hits(hits_f1, frame_idx=0, pvc_barrier_map_V=None)
    assert n_acc1 == 5
    assert acc.counts["InLens_SE"][0, 1] == 1
    assert acc.counts["InLens_BSE_50V"][3, 2] == 1
    assert acc.counts["ETD"][0, 1] == 1
    assert acc.counts["BSE_Q2"][2, 0] == 1
    assert acc.counts["BSE_Low"][2, 0] == 1
    assert np.array_equal(
        acc.counts["All_Detected"],
        acc.counts["InLens_Total"] + acc.counts["ETD"] + acc.counts["BSE_Annular"] + acc.counts["BSE_Low"],
    )
    assert np.array_equal(acc.counts["InLens_Total"], acc.counts["InLens_SE"] + acc.counts["InLens_BSE_50V"])
    assert 1 in acc.snapshots

    # Frame 2 with PVC barrier at (iy=3, ix=1) = 15.0 V recaptures the 8.0 eV SE1 and 6.0 eV SE2, keeps 120 eV BSE & SSD hits
    pvc_map = np.zeros((4, 4), dtype=np.float64)
    pvc_map[3, 1] = 15.0
    n_acc2 = acc.add_frame_hits(hits_f1, frame_idx=1, pvc_barrier_map_V=pvc_map)
    assert n_acc2 == 3
    assert acc.total_hits_recorded == 8
    assert int(acc.counts["All_Detected"].sum()) == 8
    stream = acc.finalize_hit_stream()
    assert len(stream["hit_seq"]) == 8
    assert acc.frames_completed == 2

    # Realistic ETD SE hit (~222 eV after +220 V Yukawa collector gain) must also be recaptured by 15 V PVC barrier
    acc_etd = SingleElectronImageAccumulator(4, 4, fov_x_nm=540.0, fov_y_nm=540.0, snapshot_frames=(1,))
    etd_real_hit = DetectorSimHit(
        0,
        0,
        10,
        detector_id=0,
        segment_id=0,
        entry_pos_nm=np.array([1015.0, 0.0, 130.0]),
        entry_dir=np.array([1.0, 0.0, 0.0]),
        entry_energy_eV=222.0,
        deposited_energy_eV=222.0,
        tof_ns=8.0,
        pixel_ix=1,
        pixel_iy=3,
        species=ParticleSpecies.SE1,
        origin_volume_id=1,
    )
    assert acc_etd.add_frame_hits(
        [etd_real_hit],
        frame_idx=0,
        pvc_barrier_map_V=pvc_map,
        etd_bias_V=220.0,
        r_ch_nm=1530.0,
        wd_nm=260.0,
        extractor_V_nm=-0.012,
    ) == 0
