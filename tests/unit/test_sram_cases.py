"""Unit tests for zero-overlap 3D 6T-SRAM MEOL & BEOL M0 specimens and chunked LV/HV execution."""

from __future__ import annotations

import numpy as np

from vsem_eb_ss.beam.optics import BeamConfig
from vsem_eb_ss.core.schema import ScanConfig
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.geometry import (
    Navigator,
    SRAMBEOLM0Specimen,
    SRAMMEOLSpecimen,
    WideSRAMM0NonIdeal3DSpecimen,
    build_sram_chamber_geometry,
)
from vsem_eb_ss.pipeline.chunked import VRAMBudgetConfig, run_chunked_pipeline
from vsem_eb_ss.pipeline.runner import PipelineConfig


def test_sram_meol_zero_overlaps_and_buried_short_locations() -> None:
    geo = build_sram_chamber_geometry(SRAMMEOLSpecimen())
    assert geo.check_overlaps() == []

    nav = Navigator(geo)
    pts = np.array(
        [
            [65.0, -57.0, -16.0],  # DOI #1 Buried SAC-Chamfer Short (W)
            [65.0, -57.0, -4.0],   # Above DOI #1 at surface (SiO2/Si3N4)
            [0.0, 76.0, -5.0],     # DOI #3 Floating Open-MD top (floating W)
            [0.0, 76.0, -45.0],    # DOI #3 Under-etched bottom oxide (SiO2)
        ],
        dtype=np.float64,
    )
    _, med_ids = nav.locate_points_batch(pts)
    mmap = nav.compiled.medium_map
    assert mmap[int(med_ids[0])].material.name == "W"
    assert mmap[int(med_ids[1])].material.name in ("SiO2", "Si3N4")
    assert mmap[int(med_ids[2])].is_floating_conductor is True
    assert mmap[int(med_ids[3])].material.name == "SiO2"


def test_sram_beol_m0_zero_overlaps_and_5layer_stack() -> None:
    geo = build_sram_chamber_geometry(SRAMBEOLM0Specimen())
    assert geo.check_overlaps() == []

    nav = Navigator(geo)
    pts = np.array(
        [
            [0.0, 0.0, -10.0],     # 1) M0_VDD Cu
            [4.2, -2.6, -34.0],    # 2) Shifted VD Via W
            [0.0, 0.0, -56.0],     # 3) Buried MEOL MD W
            [-25.0, 0.0, -85.0],   # 4) Buried FEOL RMG Gate W
            [60.0, 36.0, -10.0],   # 5) DOI #4 Floating M0_QB Island (floating Cu)
            [54.2, 33.4, -34.0],   # 6) DOI #4 Missing/Open VD Via (SiO2)
        ],
        dtype=np.float64,
    )
    _, med_ids = nav.locate_points_batch(pts)
    mmap = nav.compiled.medium_map
    assert mmap[int(med_ids[0])].material.name == "Cu"
    assert mmap[int(med_ids[1])].material.name == "W"
    assert mmap[int(med_ids[2])].material.name == "W"
    assert mmap[int(med_ids[3])].material.name == "W"
    assert mmap[int(med_ids[4])].is_floating_conductor is True
    assert mmap[int(med_ids[5])].material.name == "SiO2"


def test_sram_m0_chunked_lv_and_hv_smoke() -> None:
    geo = build_sram_chamber_geometry(SRAMBEOLM0Specimen())
    dets = [
        InLensDetector(InLensConfig(detector_id=1, name="InLens", dead_time_ns=0.0, bandwidth_MHz=50.0)),
        SegmentedBSEDetector(BSESSDConfig(detector_id=2, name="BSE_SSD", dead_layer_nm=5.0, dead_time_ns=0.0, bandwidth_MHz=50.0)),
    ]
    scan = ScanConfig(nx=6, ny=6, pixel_size_nm=32.0, dwell_time_ns=40.0, beam_current_pA=12.0, n_frames=2)
    budget = VRAMBudgetConfig(vram_limit_gb=24.0, max_pe_per_subbatch=60, verbose=False)

    res_lv = run_chunked_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=700.0, beam_current_pA=12.0, probe_diameter_nm=1.1),
            beam_z_nm=95.0,
            scan_config=scan,
            detectors=dets,
            backend="cpu",
            seed=701,
        ),
        budget=budget,
    )
    assert res_lv.sem_image.channels["InLens"].shape == (6, 6)
    assert res_lv.batch_plan.total_subbatches >= 2


def test_wide_sram_m0_nonideal_3d_zero_overlaps_and_5layer_stack() -> None:
    geo = build_sram_chamber_geometry(WideSRAMM0NonIdeal3DSpecimen(), chamber_model="g10e", verify_overlaps=True)

    nav = Navigator(geo)
    pts = np.array(
        [
            [0.0, 0.0, 0.0],        # 1) Layer 5B Non-ideal 3D lofted M0_VSS_C Cu crown
            [0.0, 0.0, -12.0],      # 2) Layer 5A Damascene M0_VSS_C Cu trench body
            [4.5, -2.8, -34.0],     # 3) Layer 4 Cylindrical Tube VD Via W (+4.5, -2.8 nm shift)
            [0.0, 0.0, -56.0],      # 4) Layer 3 Buried MEOL MD_VSS_Center W
            [-31.5, 0.0, -85.0],    # 5) Layer 2 Buried FEOL RMG Gate W
            [0.0, -94.0, -118.0],   # 6) Layer 1 Horizontal Active Si Fin (cy=-126 + yf=+32 -> y=-94)
            [63.0, 168.0, 0.0],     # 7) DOI #4 Open-Via Floating M0_QB 3D Cu crown
            [67.5, 165.2, -34.0],   # 8) DOI #4 Missing/Open VD Via under NE M0_QB (SiO2)
            [99.0, 165.2, -34.0],   # 9) DOI #4 Missing/Open VG Via under NE M0_QB (SiO2)
            [225.0, 165.2, -34.0],  # 10) Grounded VG Via under neighbor M0_QB_N_3 (W)
            [58.0, 42.0, 0.0],      # 11) DOI #3 Rounded EUV BL Line-Break gap (vacuum above ILD)
        ],
        dtype=np.float64,
    )
    _, med_ids = nav.locate_points_batch(pts)
    mmap = nav.compiled.medium_map
    assert mmap[int(med_ids[0])].material.name == "Cu"
    assert mmap[int(med_ids[1])].material.name == "Cu"
    assert mmap[int(med_ids[2])].material.name == "W"
    assert mmap[int(med_ids[3])].material.name == "W"
    assert mmap[int(med_ids[4])].material.name == "W"
    assert mmap[int(med_ids[5])].material.name == "Si"
    assert mmap[int(med_ids[6])].material.name == "Cu"
    assert mmap[int(med_ids[6])].is_floating_conductor is True
    assert mmap[int(med_ids[7])].material.name == "SiO2"
    assert mmap[int(med_ids[8])].material.name == "SiO2"
    assert mmap[int(med_ids[9])].material.name == "W"
    assert mmap[int(med_ids[10])].material.category.name == "VACUUM"

