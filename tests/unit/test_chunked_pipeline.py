"""Unit tests for VRAM-budgeted multi-batch simulation splitting and signal merging."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vsem_eb_ss.beam.optics import BeamConfig
from vsem_eb_ss.core.schema import ScanConfig
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.geometry.semiconductor import FinFET
from vsem_eb_ss.pipeline.chunked import (
    VRAMBudgetConfig,
    flush_gpu_memory,
    plan_vram_batches,
    run_chunked_pipeline,
)
from vsem_eb_ss.pipeline.runner import PipelineConfig


def _make_mini_chamber():
    return FinFET(include_chamber=True).build()


def test_plan_vram_batches_all_three_strategies() -> None:
    # 1. Small per-frame dose -> multi_frame_pack
    sc_small = ScanConfig(nx=16, ny=16, pixel_size_nm=4.0, dwell_time_ns=40.0, beam_current_pA=20.0, n_frames=16)
    p1 = plan_vram_batches(
        sc_small,
        beam_energy_eV=800.0,
        backend="cpu",
        budget=VRAMBudgetConfig(vram_limit_gb=24.0, max_pe_per_subbatch=5000, verbose=False),
    )
    assert p1.strategy == "multi_frame_pack"
    assert 1 <= p1.frames_per_subbatch <= 16
    assert p1.rows_per_stripe == 16

    # 2. Large frame that exceeds max_pe_per_subbatch, while 1 row fits -> row_stripe_tiling
    sc_med = ScanConfig(nx=64, ny=64, pixel_size_nm=2.0, dwell_time_ns=100.0, beam_current_pA=50.0, n_frames=8)
    p2 = plan_vram_batches(
        sc_med,
        beam_energy_eV=2000.0,
        backend="cpu",
        budget=VRAMBudgetConfig(vram_limit_gb=24.0, max_pe_per_subbatch=10_000, verbose=False),
    )
    assert p2.strategy == "row_stripe_tiling"
    assert 1 <= p2.rows_per_stripe < 64
    assert p2.sub_exposures_per_stripe == 1

    # 3. Massive ultra-high-dose scan that would OOM 24GB unchunked & exceeds per-row cap -> row_stripe_plus_subexposure
    sc_huge = ScanConfig(nx=512, ny=512, pixel_size_nm=1.0, dwell_time_ns=200.0, beam_current_pA=800.0, n_frames=64)
    p3 = plan_vram_batches(
        sc_huge,
        beam_energy_eV=5000.0,
        backend="cpu",
        budget=VRAMBudgetConfig(vram_limit_gb=24.0, max_pe_per_subbatch=2000, verbose=False),
    )
    assert p3.strategy == "row_stripe_plus_subexposure"
    assert p3.rows_per_stripe == 1
    assert p3.sub_exposures_per_stripe > 1
    assert p3.would_oom_unchunked is True
    assert p3.est_subbatch_peak_vram_gb < 1.0


def test_run_chunked_pipeline_multi_frame_and_checkpoint_resume(tmp_path: Path) -> None:
    geo = _make_mini_chamber()
    dets = [
        InLensDetector(InLensConfig(detector_id=1, name="InLens", bandwidth_MHz=50.0)),
        EverhartThornleyDetector(ETDConfig(detector_id=0, name="ETD", bandwidth_MHz=50.0)),
        SegmentedBSEDetector(BSESSDConfig(detector_id=2, name="BSE_SSD", bandwidth_MHz=50.0)),
    ]
    ckpt = tmp_path / "finfet_accum_ckpt.npz"
    sc_part1 = ScanConfig(nx=6, ny=4, pixel_size_nm=8.0, dwell_time_ns=80.0, beam_current_pA=10.0, n_frames=2)
    cfg1 = PipelineConfig(
        geometry=geo,
        beam_config=BeamConfig(energy_eV=800.0, beam_current_pA=10.0, probe_diameter_nm=1.2),
        beam_z_nm=90.0,
        scan_config=sc_part1,
        detectors=dets,
        backend="cpu",
        seed=101,
    )
    out1 = run_chunked_pipeline(
        cfg1,
        budget=VRAMBudgetConfig(
            max_pe_per_subbatch=500,
            checkpoint_path=ckpt,
            checkpoint_every_frames=1,
            snapshot_frames=(1, 2, 4),
            verbose=False,
        ),
    )
    assert ckpt.exists()
    assert len(out1.progress_history) == 2
    assert 1 in out1.frame_snapshots and 2 in out1.frame_snapshots

    # Resume from frame 2 up to frame 4
    sc_part2 = ScanConfig(nx=6, ny=4, pixel_size_nm=8.0, dwell_time_ns=80.0, beam_current_pA=10.0, n_frames=4)
    cfg2 = PipelineConfig(
        geometry=geo,
        beam_config=BeamConfig(energy_eV=800.0, beam_current_pA=10.0, probe_diameter_nm=1.2),
        beam_z_nm=90.0,
        scan_config=sc_part2,
        detectors=dets,
        backend="cpu",
        seed=101,
    )
    out2 = run_chunked_pipeline(
        cfg2,
        budget=VRAMBudgetConfig(
            max_pe_per_subbatch=500,
            checkpoint_path=ckpt,
            checkpoint_every_frames=1,
            snapshot_frames=(1, 2, 4),
            resume_from_checkpoint=True,
            verbose=False,
        ),
    )
    assert out2.sem_image.frame_count == 4
    assert out2.sem_image.channels["InLens"].shape == (4, 6)
    assert "BSE_A_plus_B" in out2.sem_image.channels
    assert out2.total_primaries_simulated > out1.total_primaries_simulated
    assert len(out2.progress_history) == 2  # Only simulated remaining frames 3 and 4!


def test_run_chunked_pipeline_row_stripe_and_subexposure() -> None:
    geo = _make_mini_chamber()
    dets = [InLensDetector(InLensConfig(detector_id=1, name="InLens", bandwidth_MHz=50.0))]
    # Force row_stripe_plus_subexposure by setting tiny max_pe_per_subbatch = 8
    sc = ScanConfig(nx=4, ny=4, pixel_size_nm=10.0, dwell_time_ns=100.0, beam_current_pA=8.0, n_frames=2)
    cfg = PipelineConfig(
        geometry=geo,
        beam_config=BeamConfig(energy_eV=600.0, beam_current_pA=8.0, probe_diameter_nm=1.5),
        beam_z_nm=90.0,
        scan_config=sc,
        detectors=dets,
        backend="cpu",
        seed=202,
    )
    out = run_chunked_pipeline(
        cfg,
        budget=VRAMBudgetConfig(max_pe_per_subbatch=8, verbose=False),
    )
    assert out.batch_plan.strategy == "row_stripe_plus_subexposure"
    assert out.sem_image.channels["InLens"].shape == (4, 4)
    assert np.all(np.isfinite(out.sem_image.channels["InLens"]))
    assert out.total_primaries_simulated > 0
    flush_gpu_memory("cpu")
