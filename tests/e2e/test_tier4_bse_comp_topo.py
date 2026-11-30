"""Tier 4 E2E Scenario 4 — Multi-Layer Si/SiO2/Cu/W Compositional (A+B) vs Topographic (A-B) SSD-BSE.

End-to-end 12 keV HV-SEM inspection verifying Rutherford/Mott Z-contrast
monotonicity (W > Cu > Si) in the compositional A+B channel and opposite-sign
sidewall polarity in the topographic A-B channel.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier4


def test_t4_scenario4_multilayer_bse_comp_vs_topo(ssd_bse_config: dict[str, Any]) -> None:
    """Scenario 4: 4-quadrant annular SSD-BSE resolves Z-contrast (A+B) and step polarity (A-B)."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        get_channel,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.detectors.bse_ssd import SSDBSEDetector
    from vsem_eb_ss.geometry.semiconductor import build_bse_comp_topo_test_wafer
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    # 4 adjacent material strips (SiO2, Si, Cu, W) + 40 nm topographic step along x
    geo = build_bse_comp_topo_test_wafer(
        materials=("SiO2", "Si", "Cu", "W"),
        strip_width_nm=80.0,
        step_height_nm=40.0,
    )
    assert len(geo.check_overlaps()) == 0

    # 32x4 px at 10 nm/px -> 320 nm FOV spanning 4 strips (8 cols per material)
    scan_cfg = make_scan_config(nx=32, ny=4, pixel_size_nm=10.0, dwell_time_ns=25.0, frame_count=1)
    beam_cfg = make_beam_config(energy_eV=12000.0, beam_current_pA=60.0)

    out = SimulationPipeline().run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_cfg,
            scan_config=scan_cfg,
            detectors=[SSDBSEDetector(**ssd_bse_config)],
            backend="cpu",
            seed=4401,
        )
    )

    img = out.sem_image
    comp = np.asarray(get_channel(img, "comp"), dtype=np.float64)
    topo = np.asarray(get_channel(img, "topo"), dtype=np.float64)
    assert comp.shape == (4, 32) and topo.shape == (4, 32)
    assert_finite(comp, "BSE Comp A+B")
    assert_finite(topo, "BSE Topo A-B")

    # Compositional Z-contrast monotonicity: W > Cu > Si and W > 1.3 * SiO2
    mu_sio2 = float(np.mean(comp[:, 1:7]))
    mu_si = float(np.mean(comp[:, 9:15]))
    mu_cu = float(np.mean(comp[:, 17:23]))
    mu_w = float(np.mean(comp[:, 25:31]))

    assert mu_w > mu_cu > mu_si, f"Expected W > Cu > Si in BSE A+B: W={mu_w:.2f}, Cu={mu_cu:.2f}, Si={mu_si:.2f}"
    assert mu_w > 1.3 * max(mu_sio2, 1e-9), f"Expected W > 1.3x SiO2: W={mu_w:.2f}, SiO2={mu_sio2:.2f}"

    # Topographic A-B polarity reversal across left vs right step sidewalls
    topo_1d = topo.mean(axis=0)
    max_abs = float(np.max(np.abs(topo_1d)))
    flat_mean = float(np.mean(topo_1d[1:6]))
    assert abs(flat_mean) < 0.25 * max(max_abs, 1e-9), "Flat region A-B should be near zero"
    assert float(np.min(topo_1d)) < 0.0 < float(np.max(topo_1d)), (
        "Expected opposite-sign topographic A-B peaks across opposing step sidewalls"
    )
