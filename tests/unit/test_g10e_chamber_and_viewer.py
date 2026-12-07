"""Unit tests for SEMVision G10e 3D chamber geometry, 6-channel BSE SSD, and Three.js Atlas viewer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vsem_eb_ss.beam.optics import BeamConfig
from vsem_eb_ss.charging.poisson import ChargingSolver
from vsem_eb_ss.cli import main as cli_main
from vsem_eb_ss.core.schema import DetectorSimHit, ParticleSpecies, ScanConfig
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.geometry import (
    FinFET,
    SEMVisionG10ChamberBuilder,
    VolumeRole,
    build_g10_chamber_geometry,
)
from vsem_eb_ss.geometry.sram_cases import SRAMMEOLSpecimen, build_sram_chamber_geometry
from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline
from vsem_eb_ss.viz import (
    G10eViewerBuilder,
    build_g10e_viewer_html,
    export_g10e_project_dir,
    serialize_g10e_case,
    serialize_sem_condition,
)


def test_g10e_chamber_builder_macro_zero_overlaps_and_subsystems() -> None:
    """Macro-scale SEMVision G10e chamber builds all 7 hardware subsystems with zero overlaps."""
    builder = SEMVisionG10ChamberBuilder(bse_n_quadrants=4, bse_n_rings=1, include_low_angle_bse=True)
    geo = builder.build()

    overlaps = geo.check_overlaps(n_samples=64)
    assert overlaps == [], f"Unexpected G10e macro chamber overlaps: {overlaps[:3]}"

    nodes = geo.get_all_nodes()
    assert len(nodes) == 33
    vol_names = {n.volume.name for n in nodes}

    expected_parts = {
        "Chamber_Wall",
        "Chamber_TopPlate",
        "Chamber_BottomPlate",
        "Optical_Navigation_Viewport",
        "ESC_CeramicChuck",
        "Stage_MetrologyBase",
        "Specimen_BiasTerminal",
        "Objective_PoleNose",
        "Beam_Liner_Tube",
        "Objective_ExcitationCoil",
        "Objective_MagneticYoke",
        "InLens_Detector",
        "InLens_BeamBooster",
        "Octopole_Stigmator",
        "Column_Aperture_Strip",
        "ETD_CollectorGrid",
        "ETD_Housing",
        "ETD_Scintillator",
        "ETD_LightGuide",
        "BSE_CeramicCarrier",
        "BSE_Seg_R0_Q0",
        "BSE_Seg_R0_Q1",
        "BSE_Seg_R0_Q2",
        "BSE_Seg_R0_Q3",
        "BSE_LowAngle_Front",
        "BSE_LowAngle_Front_Carrier",
        "BSE_LowAngle_Rear",
        "BSE_LowAngle_Rear_Carrier",
        "ACC_ControlElectrode",
        "ACC_FloodGun_Housing",
        "ACC_FloodEmitter",
        "Surface_Field_ControlRing",
    }
    assert expected_parts.issubset(vol_names)

    # Verify sensitive detectors: ETD (0), InLens (1), 4 annular + 2 grazing BSE (2, seg 0..5)
    sens_nodes = [n for n in nodes if n.volume.medium.is_sensitive_detector]
    det_ids = sorted(n.volume.medium.detector_id for n in sens_nodes)
    assert det_ids == [0, 1, 2, 2, 2, 2, 2, 2]
    bse_segs = sorted(
        int(n.metadata["segment_id"]) for n in sens_nodes if n.volume.medium.detector_id == 2
    )
    assert bse_segs == [0, 1, 2, 3, 4, 5]


def test_build_g10_chamber_geometry_compact_and_sram_zero_overlaps() -> None:
    """Compact nanoscale G10e chamber wraps FinFET and SRAM MEOL specimens with zero overlaps."""
    finfet = FinFET()
    geo_fin = build_g10_chamber_geometry(finfet)
    assert geo_fin.check_overlaps(n_samples=64) == []
    roles = {n.metadata.get("role") for n in geo_fin.get_all_nodes()}
    assert int(VolumeRole.SPECIMEN) in roles
    assert int(VolumeRole.POLE_PIECE) in roles
    assert int(VolumeRole.DETECTOR) in roles

    sram = SRAMMEOLSpecimen()
    geo_sram = build_sram_chamber_geometry(sram, chamber_model="g10e")
    assert geo_sram.check_overlaps(n_samples=48) == []


def test_g10e_chamber_validation_errors() -> None:
    """Invalid geometric parameters raise clean ValueError."""
    with pytest.raises(ValueError, match="positive"):
        SEMVisionG10ChamberBuilder(working_distance_nm=-10.0)
    with pytest.raises(ValueError, match="inner_radius < outer_radius"):
        SEMVisionG10ChamberBuilder(
            pole_piece_inner_radius_nm=500.0,
            pole_piece_outer_radius_nm=400.0,
        )
    with pytest.raises(ValueError, match="inlens_r_min_frac"):
        SEMVisionG10ChamberBuilder(inlens_r_min_frac=0.95, inlens_r_max_frac=0.5)


def test_bse_ssd_six_channel_low_angle_synthesis_and_backward_compat() -> None:
    """SegmentedBSEDetector synthesizes low-angle Front/Rear channels when n_low_angle=2."""
    scan = ScanConfig(nx=2, ny=2, pixel_size_nm=10.0, dwell_time_ns=50.0, beam_current_pA=20.0)

    hits = [
        # Annular Q0 at pixel (0, 0)
        DetectorSimHit(
            hit_id=0, event_id=0, track_id=1, detector_id=2, segment_id=0,
            entry_pos_nm=np.array([5.0, 5.0, 80.0]),
            entry_dir=np.array([0.0, 0.0, 1.0]),
            entry_energy_eV=1800.0, deposited_energy_eV=1800.0,
            tof_ns=2.0, pixel_ix=0, pixel_iy=0, species=ParticleSpecies.BSE,
            origin_volume_id=1,
        ),
        # Low-angle Front (seg 4) at pixel (1, 0)
        DetectorSimHit(
            hit_id=1, event_id=1, track_id=2, detector_id=2, segment_id=4,
            entry_pos_nm=np.array([0.0, -40.0, 30.0]),
            entry_dir=np.array([0.0, -0.8, 0.6]),
            entry_energy_eV=1600.0, deposited_energy_eV=1600.0,
            tof_ns=3.0, pixel_ix=1, pixel_iy=0, species=ParticleSpecies.BSE,
            origin_volume_id=1,
        ),
        # Low-angle Rear (seg 5) at pixel (0, 1)
        DetectorSimHit(
            hit_id=2, event_id=2, track_id=3, detector_id=2, segment_id=5,
            entry_pos_nm=np.array([0.0, 40.0, 30.0]),
            entry_dir=np.array([0.0, 0.8, 0.6]),
            entry_energy_eV=1600.0, deposited_energy_eV=1600.0,
            tof_ns=4.0, pixel_ix=0, pixel_iy=1, species=ParticleSpecies.BSE,
            origin_volume_id=1,
        ),
    ]

    det6 = SegmentedBSEDetector(
        BSESSDConfig(
            detector_id=2,
            n_quadrants=4,
            n_rings=1,
            n_low_angle=2,
            dead_layer_nm=2.0,
            thermal_noise_enabled=False,
            dark_current_pA=0.0,
            dead_time_ns=0.0,
            bandwidth_MHz=500.0,
        )
    )
    assert det6.config.n_annular_segments == 4
    assert det6.config.n_segments == 6

    seg_digis6 = det6.digitize_segments(hits, scan, rng=np.random.default_rng(7))
    channels6 = det6.synthesize_channels(seg_digis6)

    for expected_ch in (
        "BSE_A_plus_B",
        "BSE_A_minus_B",
        "BSE_SUM",
        "BSE_LOW_FRONT",
        "BSE_LOW_REAR",
        "BSE_LOW_SUM",
        "BSE_LOW_DIFF",
        "BSE_ALL_SUM",
    ):
        assert expected_ch in channels6

    assert channels6["BSE_LOW_FRONT"][0, 1] > channels6["BSE_LOW_FRONT"][0, 0]
    assert channels6["BSE_LOW_REAR"][1, 0] > channels6["BSE_LOW_REAR"][0, 0]
    assert channels6["BSE_LOW_DIFF"][0, 1] > 0.0
    assert channels6["BSE_LOW_DIFF"][1, 0] < 0.0
    np.testing.assert_allclose(
        channels6["BSE_ALL_SUM"],
        channels6["BSE_SUM"] + channels6["BSE_LOW_SUM"],
    )

    # Backward compatibility: default n_low_angle=0 produces only annular channels
    det4 = SegmentedBSEDetector(BSESSDConfig(detector_id=2, n_quadrants=4, n_rings=1))
    assert det4.config.n_segments == 4
    seg_digis4 = det4.digitize_segments(hits[:1], scan, rng=np.random.default_rng(7))
    channels4 = det4.synthesize_channels(seg_digis4)
    assert "BSE_A_plus_B" in channels4
    assert "BSE_LOW_FRONT" not in channels4


def test_g10e_end_to_end_pipeline_and_viewer_export(tmp_path: Path) -> None:
    """Full 5-stage pipeline inside G10e chamber serializes into self-contained HTML & project dir."""
    spec = FinFET()
    geo = build_g10_chamber_geometry(spec)
    solver = ChargingSolver(
        grid_shape=(8, 8, 8),
        domain_min_nm=(-80.0, -80.0, -90.0),
        domain_max_nm=(80.0, 80.0, 30.0),
    )
    scan = ScanConfig(nx=3, ny=3, pixel_size_nm=18.0, dwell_time_ns=30.0, beam_current_pA=10.0, n_frames=1)
    detectors = [
        EverhartThornleyDetector(ETDConfig(detector_id=0, name="ETD")),
        InLensDetector(InLensConfig(detector_id=1, name="InLens")),
        SegmentedBSEDetector(BSESSDConfig(detector_id=2, name="BSE_SSD", n_low_angle=2)),
    ]
    out = SimulationPipeline(geometry=geo, charging_solver=solver).run_all(
        PipelineConfig(
            scan_config=scan,
            beam_config=BeamConfig(energy_eV=1200.0, beam_current_pA=10.0, probe_diameter_nm=1.2),
            beam_z_nm=120.0,
            detectors=detectors,
            record_trajectories=True,
            backend="cpu",
            seed=123,
        )
    )

    assert "InLens" in out.sem_image.channels
    assert "ETD" in out.sem_image.channels
    assert "BSE_ALL_SUM" in out.sem_image.channels

    case_dict = serialize_g10e_case(
        "finfet_test",
        "FinFET G10e Test",
        subtitle="1.2 keV G10e Pipeline",
        geometry=geo,
        tracks=out.sim_result.tracks,
        sem_image=out.sem_image,
        field_source=solver,
        recipe={"energy_label": "1.2 kV", "acc_mode": "OFF"},
    )
    assert len(case_dict["meshes"]) > 0
    assert len(case_dict["tracks_by_species"]) > 0
    assert "InLens" in case_dict["channels"]
    assert case_dict["field_slice"] is not None
    assert case_dict["field_slice"]["image_b64"].startswith("data:image/png;base64,")

    html_path = tmp_path / "g10e_standalone.html"
    build_g10e_viewer_html(html_path, cases=[case_dict], default_tab="sim", default_nano_view=True)
    html_text = html_path.read_text(encoding="utf-8")
    assert "window.VSEM_G10E_DATA =" in html_text
    assert "inlens-detector" in html_text
    assert "simTab" in html_text
    assert "FinFET G10e Test" in html_text

    proj_dir = tmp_path / "SEM_3D_Project_G10e"
    export_g10e_project_dir(proj_dir, cases=[case_dict], default_tab="sim")
    assert (proj_dir / "index.html").is_file()
    assert (proj_dir / "sim_data.js").is_file()
    assert (proj_dir / "column.js").is_file()
    assert (proj_dir / "viewer.js").is_file()
    assert (proj_dir / "vendor" / "three.min.js").is_file()

    builder = G10eViewerBuilder(title="Custom G10e")
    builder.add_serialized_case(case_dict)
    payload = builder.build_data_payload(default_tab="sim", default_nano_view=False)
    assert len(payload["cases"]) == 1


def test_cli_g10e_chamber_and_viewer_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI vsem-sim run and export-mesh support --chamber-model g10e and --export-g10e-html."""
    g10e_html = tmp_path / "cli_g10e.html"
    rc = cli_main(
        [
            "run",
            "--geometry", "trench",
            "--chamber-model", "g10e",
            "--nx", "3",
            "--ny", "3",
            "--dwell", "40",
            "--current", "20",
            "--energy", "1000",
            "--backend", "cpu",
            "--export-g10e-html", str(g10e_html),
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["chamber_model"] == "g10e"
    assert "BSE_ALL_SUM" in summary["channels"]
    assert g10e_html.is_file()
    assert g10e_html.stat().st_size > 500_000

    glb_out = tmp_path / "g10e_chamber.glb"
    rc_mesh = cli_main(
        [
            "export-mesh",
            "--geometry", "finfet",
            "--with-chamber",
            "--chamber-model", "g10e",
            "--output", str(glb_out),
        ]
    )
    assert rc_mesh == 0
    assert glb_out.is_file()
    assert glb_out.stat().st_size > 1_000


def test_g10e_sample_only_interaction_serialization(tmp_path: Path) -> None:
    """Per-scan-point electron genealogy, detector/absorption/escape attribution, and Sample-Only HTML assets serialize cleanly."""
    spec = FinFET()
    geo = build_g10_chamber_geometry(spec)
    scan = ScanConfig(nx=3, ny=2, pixel_size_nm=22.0, dwell_time_ns=80.0, beam_current_pA=12.0, n_frames=1)
    detectors = [
        EverhartThornleyDetector(ETDConfig(detector_id=0, name="ETD")),
        InLensDetector(InLensConfig(detector_id=1, name="InLens")),
        SegmentedBSEDetector(BSESSDConfig(detector_id=2, name="BSE_SSD", n_low_angle=2)),
    ]
    out = SimulationPipeline(geometry=geo).run_all(
        PipelineConfig(
            scan_config=scan,
            beam_config=BeamConfig(energy_eV=1500.0, beam_current_pA=12.0, probe_diameter_nm=1.2),
            beam_z_nm=110.0,
            detectors=detectors,
            record_trajectories=True,
            backend="cpu",
            seed=2026,
        )
    )

    cond_lv = serialize_sem_condition(
        "lv_1500v",
        "1.5 kV Surface",
        energy_eV=1500.0,
        raw_views=out.sem_image.channels,
        mode_badge="Surface SE",
        energy_filters={"open_0v": {"label": "0 V Open", "inlens_ch": "InLens"}},
    )
    assert "InLens" in cond_lv["views"]
    assert "BSE_Sector_A" in cond_lv["views"]

    case_dict = serialize_g10e_case(
        "finfet_sample_only",
        "FinFET Sample Interaction",
        geometry=geo,
        tracks=out.sim_result.tracks,
        beam_events=out.beam_events,
        vertices=out.sim_result.vertices,
        detector_hits=out.detector_hits,
        sem_image=out.sem_image,
        conditions=[cond_lv],
        max_interaction_tracks=300,
    )
    assert len(case_dict["conditions"]) == 1
    assert "BSE_Sector_A" in case_dict["channels"]
    inter = case_dict["interaction"]
    assert inter["total_sim_tracks"] >= inter["stored_tracks"] > 0
    assert len(inter["scan_points"]) == 6
    assert sum(p["n_tracks"] for p in inter["scan_points"]) > 0
    assert "physics_catalog" in inter and "ELASTIC" in inter["physics_catalog"]
    assert "material_catalog" in inter and "Si" in inter["material_catalog"]
    iv = inter["interaction_volume"]
    assert iv["r_ko_nm"] > 0.0
    assert set(iv["zones"].keys()) == {"auger", "se", "bse", "char_xray", "continuum_teardrop"}
    assert "interaction_volume" in inter["scan_points"][0]
    audit = inter["physics_audit"]
    assert audit["audited_tracks"] == inter["stored_tracks"]
    assert audit["audited_vertices"] > 0
    assert audit["pass_rate_pct"] == 100.0

    for pt in inter["scan_points"]:
        assert set(pt["det_counts"].keys()) == {"det_inlens", "det_etd", "det_bse_annular", "det_bse_low"}
        assert set(pt["stored_det_counts"].keys()) == {"det_inlens", "det_etd", "det_bse_annular", "det_bse_low"}

    valid_fates = {
        "det_inlens",
        "det_etd",
        "det_bse_annular",
        "det_bse_low",
        "absorbed_specimen",
        "escaped_out",
    }
    env_xy, env_z_min, env_z_max = inter["envelope_nm"]
    track_species = {trk["sp"] for trk in inter["tracks"]}
    assert "PE" in track_species
    assert "ABSORBED" not in track_species
    saw_audited_vtx = False
    for trk in inter["tracks"]:
        assert trk["fg"] in valid_fates
        assert trk["b_proc"]
        assert trk["ok"] == 1
        for vx in trk["vtx"]:
            assert len(vx) == 10
            assert vx[5] in inter["physics_catalog"]
            assert vx[8] == 1
            assert isinstance(vx[9], str) and len(vx[9]) > 0
            saw_audited_vtx = True
        assert len(trk["pts"]) >= 6 and len(trk["pts"]) % 3 == 0
        xs = trk["pts"][0::3]
        ys = trk["pts"][1::3]
        zs = trk["pts"][2::3]
        assert max(abs(x) for x in xs) <= env_xy + 0.5
        assert max(abs(y) for y in ys) <= env_xy + 0.5
        assert min(zs) >= env_z_min - 0.5 and max(zs) <= env_z_max + 0.5
    assert saw_audited_vtx

    html_path = tmp_path / "sample_only_viewer.html"
    build_g10e_viewer_html(
        html_path,
        cases=[case_dict],
        default_tab="interact",
        default_sample_view=True,
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert '"defaultTab":"interact"' in html_text
    assert '"defaultSampleView":true' in html_text
    assert 'id="interactTab"' in html_text
    assert 'id="sampleQuickBtn"' in html_text
    assert "setSampleOnlyMode" in html_text
    assert "renderPctSlider" in html_text
    assert "scanPointSelect" in html_text
    assert "modeDetectedOnlyBtn" in html_text
    assert "vtx-audit-list" in html_text
    assert "ivTeardropCanvas" in html_text
    assert "autoRenormChk" in html_text
    assert "focusPt0DenseBtn" in html_text


def test_wide_fov_sram_meol_periodic_array_zero_overlaps() -> None:
    """Wide-FOV (>= 500x500 nm) periodic 3x3 SRAM MEOL array builds with zero overlaps inside G10e chamber."""
    wide_sram = SRAMMEOLSpecimen(lx_nm=580.0, ly_nm=580.0)
    geo_wide = build_sram_chamber_geometry(wide_sram, chamber_model="g10e")
    assert geo_wide.check_overlaps(n_samples=32) == []

