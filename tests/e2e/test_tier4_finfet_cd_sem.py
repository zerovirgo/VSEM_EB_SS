"""Tier 4 E2E Scenario 3 — FinFET 3D Nanoscale CD-SEM Imaging at 0.5 nm/px (ETD & In-Lens).

End-to-end 10 nm FinFET CD-SEM inspection verifying 0.5 nm/px resolution,
sidewall topographic edge bloom (>= 15%), CD peak-to-peak width accuracy, and
In-Lens SE3 rejection relative to chamber ETD.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier4


def test_t4_scenario3_finfet_cd_sem_0p5nm_dual_channels(
    etd_se_config: dict[str, Any],
    inlens_config: dict[str, Any],
) -> None:
    """Scenario 3: 10 nm FinFET CD-SEM at 0.5 nm/px with dual ETD + In-Lens channels."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        get_channel,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.detectors.inlens import InLensDetector
    from vsem_eb_ss.geometry.semiconductor import FinFET
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    nominal_cd_nm = 10.0
    geo = FinFET(fin_width_nm=nominal_cd_nm, fin_height_nm=30.0, include_chamber=True).build()
    assert len(geo.check_overlaps()) == 0

    # 60x4 px at 0.5 nm/px -> 30 nm FOV centered on the 10 nm fin (sidewalls near ix=20 and ix=40)
    scan_cfg = make_scan_config(nx=60, ny=4, pixel_size_nm=0.5, dwell_time_ns=25.0, frame_count=1)
    beam_cfg = make_beam_config(energy_eV=800.0, beam_current_pA=50.0, probe_diameter_nm=1.0)

    out = SimulationPipeline().run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_cfg,
            scan_config=scan_cfg,
            detectors=[ETDDetector(**etd_se_config), InLensDetector(**inlens_config)],
            backend="cpu",
            seed=4301,
        )
    )

    img = out.sem_image
    assert img.pixel_size_nm == pytest.approx(0.5, abs=1e-6)

    etd_ch = np.asarray(get_channel(img, "etd"), dtype=np.float64)
    inlens_ch = np.asarray(get_channel(img, "inlens"), dtype=np.float64)
    assert etd_ch.shape == (4, 60)
    assert inlens_ch.shape == (4, 60)
    assert_finite(etd_ch, "FinFET ETD")
    assert_finite(inlens_ch, "FinFET In-Lens")

    # 1D CD-SEM intensity profile averaged across 4 scan lines
    profile = inlens_ch.mean(axis=0)
    left_half = profile[:30]
    right_half = profile[30:]
    idx_left = int(np.argmax(left_half))
    idx_right = 30 + int(np.argmax(right_half))

    # Edge bloom: sidewall peaks exceed flat outer substrate baseline by >= 15%
    baseline = float(np.mean(np.concatenate([profile[:8], profile[-8:]])))
    peak_avg = 0.5 * (float(profile[idx_left]) + float(profile[idx_right]))
    assert peak_avg >= 1.15 * max(baseline, 1e-9), (
        f"Sidewall edge bloom too weak: peak={peak_avg:.2f}, baseline={baseline:.2f}"
    )

    # Measured CD between left and right sidewall peaks within +-3.5 nm of 10 nm
    measured_cd_nm = (idx_right - idx_left) * 0.5
    assert abs(measured_cd_nm - nominal_cd_nm) <= 3.5, (
        f"Measured FinFET CD {measured_cd_nm:.2f} nm deviates >3.5 nm from {nominal_cd_nm} nm"
    )

    # In-Lens rejects SE3 relative to chamber ETD
    etd_hits = [h for h in out.sim_result.detector_hits if h.detector_id == etd_se_config["detector_id"]]
    inlens_hits = [h for h in out.sim_result.detector_hits if h.detector_id == inlens_config["detector_id"]]
    if etd_hits and inlens_hits:
        etd_se3_frac = sum(1 for h in etd_hits if h.species == ParticleSpecies.SE3) / len(etd_hits)
        inlens_se3_frac = sum(1 for h in inlens_hits if h.species == ParticleSpecies.SE3) / len(inlens_hits)
        assert inlens_se3_frac <= etd_se3_frac
