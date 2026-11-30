"""Tier 4 E2E Scenario 1 — Grounded vs Floating Cu/W Via Passive Voltage Contrast (PVC) EBI.

End-to-end semiconductor E-Beam Inspection workflow verifying that an open
(floating) via charges positively under E0=900 eV (sigma > 1) and appears
measurably darker ("dark via = open") than an adjacent grounded via.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier4


def test_t4_scenario1_grounded_vs_floating_via_pvc_ebi(etd_se_config: dict[str, Any]) -> None:
    """Scenario 1: Full PVC EBI inspection distinguishes grounded vs floating Cu via."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        get_channel,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.charging.poisson import ChargingSolver
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.geometry.semiconductor import build_pvc_via_pair
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    # Grounded Cu via at x = -60 nm, Floating Cu via at x = +60 nm (diameter 40 nm, pitch 120 nm)
    geo = build_pvc_via_pair(
        via_material="Cu",
        ild_material="SiO2",
        substrate_material="Si",
        via_diameter_nm=40.0,
        via_pitch_nm=120.0,
        ild_thickness_nm=150.0,
    )
    assert len(geo.check_overlaps()) == 0

    solver = ChargingSolver(
        grid_shape=(20, 12, 16),
        domain_min_nm=(-140.0, -60.0, -160.0),
        domain_max_nm=(140.0, 60.0, 80.0),
    )

    # 24x8 px at 10 nm/px -> x spans [-115, +115] nm covering both vias; 40 MHz EBI scan rate
    scan_cfg = make_scan_config(
        nx=24, ny=8, pixel_size_nm=10.0, scan_rate_MHz=40.0, frame_count=2
    )
    beam_cfg = make_beam_config(energy_eV=900.0, beam_current_pA=35.0)

    out = SimulationPipeline().run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_cfg,
            scan_config=scan_cfg,
            detectors=[ETDDetector(**etd_se_config)],
            charging_solver=solver,
            backend="cpu",
            seed=4101,
        )
    )

    img = out.sem_image
    assert img.scan_rate_MHz >= 10.0
    se_ch = np.asarray(get_channel(img, "etd"), dtype=np.float64)
    assert se_ch.shape == (8, 24)
    assert_finite(se_ch, "PVC ETD image")

    # Surface potential on floating side (right half) exceeds grounded side (left half)
    vs = extract_surface_potential_V(out.sim_result)
    assert_finite(vs, "PVC surface potential")
    mid_x = vs.shape[0] // 2
    v_gnd = float(np.mean(vs[:mid_x]))
    v_flt = float(np.mean(vs[mid_x:]))
    assert v_flt > v_gnd + 0.5, f"Floating via did not charge positively vs grounded: {v_flt:.2f} vs {v_gnd:.2f} V"

    # Grounded via ROI (left cols 4..8) brighter than floating via ROI (right cols 16..20)
    mu_gnd = float(np.mean(se_ch[2:6, 4:8]))
    mu_flt = float(np.mean(se_ch[2:6, 16:20]))
    contrast = (mu_gnd - mu_flt) / max(mu_gnd + mu_flt, 1e-12)
    assert mu_gnd > mu_flt, f"Expected grounded via ({mu_gnd:.2f}) brighter than floating ({mu_flt:.2f})"
    assert contrast > 0.08, f"Insufficient PVC Michelson contrast: {contrast:.3f}"

    for snr in img.snr_by_channel.values():
        assert_finite(snr, "PVC SNR")
        assert snr >= 0.0
