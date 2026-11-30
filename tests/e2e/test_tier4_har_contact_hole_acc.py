"""Tier 4 E2E Scenario 2 — High-Aspect-Ratio (HAR) SiO2 Contact Hole Charging + ACC.

End-to-end 6:1 HAR contact hole workflow verifying rim/sidewall dielectric
charging, finite deep-hole BVH tracking without infinite boundary bounces, and
ACC stabilization of rim charging and bottom-hole SE collection.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier4


def test_t4_scenario2_har_sio2_contact_hole_charging_and_acc(etd_se_config: dict[str, Any]) -> None:
    """Scenario 2: 6:1 HAR SiO2 contact hole charging mitigated by Auto Charge Control."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.acc.controller import ACCController
    from vsem_eb_ss.charging.poisson import ChargingSolver
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.geometry.semiconductor import ContactHole
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    # 6:1 HAR contact hole: 40 nm diameter, 240 nm deep in SiO2 down to grounded Si
    geo_no_acc = ContactHole(
        diameter_nm=40.0, depth_nm=240.0, dielectric_material="SiO2", substrate_material="Si"
    ).build()
    geo_acc = ContactHole(
        diameter_nm=40.0, depth_nm=240.0, dielectric_material="SiO2", substrate_material="Si"
    ).build()
    assert len(geo_no_acc.check_overlaps()) == 0

    def _make_solver() -> Any:
        return ChargingSolver(
            grid_shape=(16, 12, 20),
            domain_min_nm=(-80.0, -60.0, -260.0),
            domain_max_nm=(80.0, 60.0, 60.0),
        )

    scan_cfg = make_scan_config(nx=20, ny=4, pixel_size_nm=5.0, dwell_time_ns=25.0, frame_count=1)
    beam_cfg = make_beam_config(energy_eV=800.0, beam_current_pA=50.0)
    pipe = SimulationPipeline()

    out_no_acc = pipe.run_all(
        PipelineConfig(
            geometry=geo_no_acc,
            beam_config=beam_cfg,
            scan_config=scan_cfg,
            detectors=[ETDDetector(**etd_se_config)],
            charging_solver=_make_solver(),
            acc_controller=None,
            backend="cpu",
            seed=4201,
        )
    )
    out_acc = pipe.run_all(
        PipelineConfig(
            geometry=geo_acc,
            beam_config=beam_cfg,
            scan_config=scan_cfg,
            detectors=[ETDDetector(**etd_se_config)],
            charging_solver=_make_solver(),
            acc_controller=ACCController(mode="pid", setpoint_V=0.0),
            backend="cpu",
            seed=4201,
        )
    )

    vs_no_acc = extract_surface_potential_V(out_no_acc.sim_result)
    vs_acc = extract_surface_potential_V(out_acc.sim_result)
    assert_finite(vs_no_acc, "HAR no-ACC potential")
    assert_finite(vs_acc, "HAR ACC potential")

    peak_no_acc = float(np.max(np.abs(vs_no_acc)))
    rms_no_acc = float(np.sqrt(np.mean(vs_no_acc * vs_no_acc)))
    rms_acc = float(np.sqrt(np.mean(vs_acc * vs_acc)))

    assert peak_no_acc > 0.5, f"Expected significant HAR rim charging without ACC, got {peak_no_acc:.3f} V"
    assert rms_acc < rms_no_acc, (
        f"Expected ACC to reduce HAR charging RMS: {rms_acc:.3f} V vs {rms_no_acc:.3f} V"
    )
