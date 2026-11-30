"""Tier 3 E2E tests — Cross-Feature Charging Interactions (Pairs 1, 2, 3).

Pair 1: Dynamic 3D Charging + Auto Charge Control (ACC) Neutralization
Pair 2: Dynamic Temperature (77 K vs 300 K vs 500 K) + Charging & Arrhenius Detrapping
Pair 3: Scan Pattern (LEAPFROG / INTERLACED vs RASTER) + Dynamic Charging
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier3


def _build_sio2_charging_setup() -> tuple[Any, Any]:
    """Construct compact 200 nm SiO2 on grounded Si wafer + 16x16x16 ChargingSolver."""
    from tests.e2e.helpers import build_layered_wafer_geometry

    from vsem_eb_ss.charging.poisson import ChargingSolver

    geo = build_layered_wafer_geometry(
        layers=[("Si", 200.0), ("SiO2", 200.0)],
        width_nm=400.0,
        world_size_nm=800.0,
        include_upper_detector=True,
    )
    solver = ChargingSolver(
        grid_shape=(16, 16, 16),
        domain_min_nm=(-200.0, -200.0, -200.0),
        domain_max_nm=(200.0, 200.0, 200.0),
    )
    return geo, solver


def test_t3_charging_acc_interleaved_reduces_surface_potential(rng: Any) -> None:
    """Pair 1a: Interleaved extractor/suppressor ACC reduces peak surface potential vs no ACC."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.acc.controller import ACCController
    from vsem_eb_ss.beam.scanner import ScanGenerator
    from vsem_eb_ss.transport.engine import TransportEngine

    geo_a, solver_a = _build_sio2_charging_setup()
    geo_b, solver_b = _build_sio2_charging_setup()

    scan_cfg = make_scan_config(nx=6, ny=6, pixel_size_nm=12.0, dwell_time_ns=25.0, frame_count=2)
    beam_cfg = make_beam_config(energy_eV=800.0, beam_current_pA=50.0)
    events = ScanGenerator().generate(scan_cfg, beam_cfg, rng=rng)

    res_no_acc = TransportEngine(seed=42).run(
        geo_a, events, charging_solver=solver_a, acc_controller=None, backend="cpu"
    )
    acc = ACCController(mode="interleaved", period_ns=200.0)
    res_acc = TransportEngine(seed=42).run(
        geo_b, events, charging_solver=solver_b, acc_controller=acc, backend="cpu"
    )

    vs_no_acc = extract_surface_potential_V(res_no_acc)
    vs_acc = extract_surface_potential_V(res_acc)
    assert_finite(vs_no_acc, "vs_no_acc")
    assert_finite(vs_acc, "vs_acc")

    peak_no_acc = float(np.max(np.abs(vs_no_acc)))
    peak_acc = float(np.max(np.abs(vs_acc)))
    assert peak_no_acc > 0.5, f"Expected non-trivial charging without ACC, got {peak_no_acc:.3f} V"
    assert peak_acc < 0.8 * peak_no_acc, (
        f"Interleaved ACC did not reduce peak |V_s| by >=20%: {peak_acc:.3f} vs {peak_no_acc:.3f} V"
    )


def test_t3_charging_acc_pid_and_flood_stabilize_se_signal(rng: Any) -> None:
    """Pair 1b: Closed-loop PID ACC reduces surface potential and stabilizes early vs late SE yield."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.acc.controller import ACCController
    from vsem_eb_ss.beam.scanner import ScanGenerator
    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.transport.engine import TransportEngine

    geo_a, solver_a = _build_sio2_charging_setup()
    geo_b, solver_b = _build_sio2_charging_setup()

    scan_cfg = make_scan_config(nx=6, ny=6, pixel_size_nm=12.0, dwell_time_ns=25.0, frame_count=2)
    beam_cfg = make_beam_config(energy_eV=800.0, beam_current_pA=50.0)
    events = ScanGenerator().generate(scan_cfg, beam_cfg, rng=rng)

    res_no_acc = TransportEngine(seed=43).run(
        geo_a, events, charging_solver=solver_a, acc_controller=None, backend="cpu"
    )
    acc_pid = ACCController(mode="pid", setpoint_V=0.0)
    res_pid = TransportEngine(seed=43).run(
        geo_b, events, charging_solver=solver_b, acc_controller=acc_pid, backend="cpu"
    )

    vs_no_acc = extract_surface_potential_V(res_no_acc)
    vs_pid = extract_surface_potential_V(res_pid)
    assert_finite(vs_no_acc, "vs_no_acc")
    assert_finite(vs_pid, "vs_pid")
    assert float(np.max(np.abs(vs_pid))) < 0.8 * float(np.max(np.abs(vs_no_acc)))

    # Compare early-half vs late-half SE yield drift
    mid_ev = len(events) // 2
    se_species = {ParticleSpecies.SE1, ParticleSpecies.SE2, ParticleSpecies.SE3, ParticleSpecies.SE4}

    def _se_drift(res: Any) -> float:
        early = sum(1 for h in res.detector_hits if h.species in se_species and h.event_id < mid_ev)
        late = sum(1 for h in res.detector_hits if h.species in se_species and h.event_id >= mid_ev)
        return abs(late - early) / max(float(early), 1.0)

    assert _se_drift(res_pid) <= _se_drift(res_no_acc) + 0.05


def test_t3_temperature_77k_300k_500k_charging_trend(rng: Any) -> None:
    """Pair 2: Cryo 77 K accumulates stronger persistent charging than 500 K due to conductivity/detrapping."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.beam.scanner import ScanGenerator
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.transport.engine import TransportEngine

    sio2 = get_material("SiO2")
    assert (
        sio2.conductivity_S_m(500.0, 0.0, 0.0)
        > sio2.conductivity_S_m(300.0, 0.0, 0.0)
        >= sio2.conductivity_S_m(77.0, 0.0, 0.0)
    )

    scan_cfg = make_scan_config(nx=6, ny=6, pixel_size_nm=12.0, dwell_time_ns=25.0, frame_count=1)
    beam_cfg = make_beam_config(energy_eV=1000.0, beam_current_pA=50.0)
    events = ScanGenerator().generate(scan_cfg, beam_cfg, rng=rng)

    peaks: dict[float, float] = {}
    for temp_K in (77.0, 300.0, 500.0):
        geo, solver = _build_sio2_charging_setup()
        res = TransportEngine(seed=77).run(
            geo, events, charging_solver=solver, temperature_K=temp_K, backend="cpu"
        )
        vs = extract_surface_potential_V(res)
        assert_finite(vs, f"potential at {temp_K} K")
        peaks[temp_K] = float(np.max(np.abs(vs)))

    assert peaks[77.0] > peaks[500.0], f"Expected |V_s(77 K)| > |V_s(500 K)|, got {peaks}"
    assert 0.85 * peaks[500.0] <= peaks[300.0] <= 1.15 * peaks[77.0], f"Unexpected 300 K peak: {peaks}"


def test_t3_scan_pattern_leapfrog_vs_raster_dynamic_charging() -> None:
    """Pair 3a: LEAPFROG spatial charge spreading lowers peak local |V_s| vs contiguous RASTER."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.beam.scanner import ScanGenerator
    from vsem_eb_ss.transport.engine import TransportEngine

    beam_cfg = make_beam_config(energy_eV=1000.0, beam_current_pA=40.0)
    gen = ScanGenerator()

    ev_raster = gen.generate(
        make_scan_config(nx=8, ny=8, pixel_size_nm=8.0, pattern="RASTER", dwell_time_ns=25.0),
        beam_cfg,
        rng=np.random.default_rng(100),
    )
    ev_leap = gen.generate(
        make_scan_config(nx=8, ny=8, pixel_size_nm=8.0, pattern="LEAPFROG", dwell_time_ns=25.0),
        beam_cfg,
        rng=np.random.default_rng(100),
    )

    geo_r, solver_r = _build_sio2_charging_setup()
    geo_l, solver_l = _build_sio2_charging_setup()

    res_r = TransportEngine(seed=101).run(geo_r, ev_raster, charging_solver=solver_r, backend="cpu")
    res_l = TransportEngine(seed=101).run(geo_l, ev_leap, charging_solver=solver_l, backend="cpu")

    vs_r = extract_surface_potential_V(res_r)
    vs_l = extract_surface_potential_V(res_l)
    assert_finite(vs_r, "vs_raster")
    assert_finite(vs_l, "vs_leapfrog")

    peak_r = float(np.max(np.abs(vs_r)))
    peak_l = float(np.max(np.abs(vs_l)))
    std_r = float(np.std(vs_r))
    std_l = float(np.std(vs_l))
    assert (peak_l < 0.95 * peak_r) or (std_l < std_r), (
        f"Expected LEAPFROG to reduce peak/non-uniformity vs RASTER: "
        f"peak ({peak_l:.3f} vs {peak_r:.3f}), std ({std_l:.3f} vs {std_r:.3f})"
    )


def test_t3_scan_pattern_interlaced_vs_raster_local_peak_potential() -> None:
    """Pair 3b: INTERLACED scan reduces local peak charging/non-uniformity vs RASTER."""
    import numpy as np
    from tests.e2e.helpers import (
        assert_finite,
        extract_surface_potential_V,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.beam.scanner import ScanGenerator
    from vsem_eb_ss.transport.engine import TransportEngine

    beam_cfg = make_beam_config(energy_eV=1000.0, beam_current_pA=40.0)
    gen = ScanGenerator()

    ev_raster = gen.generate(
        make_scan_config(nx=8, ny=8, pixel_size_nm=8.0, pattern="RASTER", dwell_time_ns=25.0),
        beam_cfg,
        rng=np.random.default_rng(200),
    )
    ev_inter = gen.generate(
        make_scan_config(nx=8, ny=8, pixel_size_nm=8.0, pattern="INTERLACED", dwell_time_ns=25.0),
        beam_cfg,
        rng=np.random.default_rng(200),
    )

    geo_r, solver_r = _build_sio2_charging_setup()
    geo_i, solver_i = _build_sio2_charging_setup()

    res_r = TransportEngine(seed=201).run(geo_r, ev_raster, charging_solver=solver_r, backend="cpu")
    res_i = TransportEngine(seed=201).run(geo_i, ev_inter, charging_solver=solver_i, backend="cpu")

    vs_r = extract_surface_potential_V(res_r)
    vs_i = extract_surface_potential_V(res_i)
    assert_finite(vs_r, "vs_raster")
    assert_finite(vs_i, "vs_interlaced")

    assert (float(np.max(np.abs(vs_i))) < 0.95 * float(np.max(np.abs(vs_r)))) or (
        float(np.std(vs_i)) < float(np.std(vs_r))
    )
