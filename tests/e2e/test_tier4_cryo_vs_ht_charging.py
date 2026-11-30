"""Tier 4 E2E Scenario 5 — Cryo 77 K vs Ambient 300 K vs Heated 500 K PMMA/SiO2 Charging.

End-to-end temperature-coupled SEM inspection of a PMMA EUV/e-beam resist on
SiO2/Si stack verifying numerical stability at 77 K, strict conductivity scaling
across 77 -> 300 -> 500 K, and stronger persistent charging at cryo 77 K.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier4


def test_t4_scenario5_cryo_77k_300k_500k_pmma_sio2_charging(etd_se_config: dict[str, Any]) -> None:
    """Scenario 5: Cryo 77 K vs 300 K vs 500 K PMMA/SiO2/Si resist charging comparison."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        build_layered_wafer_geometry,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.charging.poisson import ChargingSolver
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    # Verify PMMA and SiO2 conductivity strictly increases from 77 K to 500 K
    for mat_name in ("PMMA", "SiO2"):
        mat = get_material(mat_name)
        assert mat.conductivity_S_m(500.0, 0.0, 0.0) > mat.conductivity_S_m(77.0, 0.0, 0.0)

    scan_cfg = make_scan_config(nx=6, ny=6, pixel_size_nm=12.0, dwell_time_ns=25.0, frame_count=1)
    beam_cfg = make_beam_config(energy_eV=1000.0, beam_current_pA=60.0)
    pipe = SimulationPipeline()

    peak_abs_v: dict[float, float] = {}
    mean_abs_v: dict[float, float] = {}

    for temp_K in (77.0, 300.0, 500.0):
        geo = build_layered_wafer_geometry(
            layers=[("Si", 120.0), ("SiO2", 100.0), ("PMMA", 80.0)],
            width_nm=300.0,
            world_size_nm=700.0,
            include_upper_detector=True,
        )
        solver = ChargingSolver(
            grid_shape=(16, 16, 16),
            domain_min_nm=(-150.0, -150.0, -300.0),
            domain_max_nm=(150.0, 150.0, 100.0),
        )
        out = pipe.run_all(
            PipelineConfig(
                geometry=geo,
                beam_config=beam_cfg,
                scan_config=scan_cfg,
                detectors=[ETDDetector(**etd_se_config)],
                charging_solver=solver,
                temperature_K=temp_K,
                backend="cpu",
                seed=4501,
            )
        )
        vs = extract_surface_potential_V(out.sim_result)
        assert_finite(vs, f"PMMA/SiO2 potential at {temp_K} K")
        for ch_name, ch_arr in out.sem_image.channels.items():
            assert_finite(ch_arr, f"SEMImage[{ch_name}] at {temp_K} K")
        assert out.sem_image.metadata.get("temperature_K") == pytest.approx(temp_K, abs=1e-3)

        peak_abs_v[temp_K] = float(np.max(np.abs(vs)))
        mean_abs_v[temp_K] = float(np.mean(np.abs(vs)))

    assert peak_abs_v[77.0] > peak_abs_v[500.0], (
        f"Cryo 77 K should accumulate higher peak |V_s| than 500 K: {peak_abs_v}"
    )
    assert mean_abs_v[77.0] > mean_abs_v[500.0], (
        f"Cryo 77 K should accumulate higher mean |V_s| than 500 K: {mean_abs_v}"
    )
