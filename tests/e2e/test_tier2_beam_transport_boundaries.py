"""Tier 2 E2E tests — Beam Optics, Scan Rate, and Wavefront Transport Boundary Cases.

Covers 0.1 vs 10 nm/px areal dose extremes, 800 MHz Poisson zero-electron pixels,
invalid scan/beam parameters, 70° grazing tilt yield enhancement, quantum barrier
total internal reflection, and empty beam_events handling.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytestmark = pytest.mark.tier2


def test_t2_pixel_size_extremes_0p1nm_vs_10nm_oversampling_dose(rng: Any) -> None:
    """Features #20, #21: 0.1 nm/px vs 10 nm/px span 0.7 vs 70 nm with 10^4x areal dose ratio."""
    import numpy as np
    from tests.e2e.helpers import make_beam_config, make_scan_config

    from vsem_eb_ss.beam.scanner import ScanGenerator

    beam = make_beam_config(energy_eV=1000.0, beam_current_pA=100.0, probe_diameter_nm=0.0)
    gen = ScanGenerator()

    ev_fine = gen.generate(make_scan_config(nx=8, ny=8, pixel_size_nm=0.1, dwell_time_ns=50.0), beam, rng=rng)
    ev_coarse = gen.generate(make_scan_config(nx=8, ny=8, pixel_size_nm=10.0, dwell_time_ns=50.0), beam, rng=rng)

    span_fine = float(np.ptp([e.pos_nm[0] for e in ev_fine]))
    span_coarse = float(np.ptp([e.pos_nm[0] for e in ev_coarse]))
    assert span_fine == pytest.approx(0.7, rel=0.2, abs=0.1)
    assert span_coarse == pytest.approx(70.0, rel=0.2, abs=5.0)

    dose_fine = len(ev_fine) / (64.0 * 0.1 * 0.1)
    dose_coarse = len(ev_coarse) / (64.0 * 10.0 * 10.0)
    ratio = dose_fine / max(dose_coarse, 1e-12)
    assert 5000.0 <= ratio <= 20000.0, f"Expected ~10,000x areal dose ratio, got {ratio}"


def test_t2_high_speed_ebi_800mhz_low_current_poisson_zero_pixels(rng: Any) -> None:
    """Feature #21: 800 MHz EBI (1.25 ns dwell) at 100 pA produces genuine Poisson 0-electron pixels."""
    from collections import Counter

    from tests.e2e.helpers import make_beam_config, make_scan_config

    from vsem_eb_ss.beam.scanner import ScanGenerator

    cfg = make_scan_config(nx=16, ny=16, pixel_size_nm=5.0, scan_rate_MHz=800.0)
    beam = make_beam_config(energy_eV=1000.0, beam_current_pA=100.0)  # mean N_p ~ 0.78 e-/px
    events = ScanGenerator().generate(cfg, beam, rng=rng)

    counts = Counter((e.pixel_ix, e.pixel_iy) for e in events)
    zero_pixels = sum(1 for ix in range(16) for iy in range(16) if counts.get((ix, iy), 0) == 0)
    zero_frac = zero_pixels / 256.0
    # Theoretical P(0) = exp(-0.78) ~ 0.458
    assert 0.25 <= zero_frac <= 0.65, f"Unexpected 0-electron pixel fraction at 800 MHz: {zero_frac:.3f}"


def test_t2_invalid_pixel_size_energy_and_scan_rate_rejected() -> None:
    """Features #20, #21: Non-positive pixel_size, energy, scan_rate, negative current, bad pattern rejected."""
    from tests.e2e.helpers import make_beam_config, make_scan_config

    with pytest.raises(ValueError):
        make_scan_config(pixel_size_nm=0.0)
    with pytest.raises(ValueError):
        make_scan_config(pixel_size_nm=-1.0)
    with pytest.raises(ValueError):
        make_scan_config(scan_rate_MHz=0.0)
    with pytest.raises(ValueError):
        make_scan_config(pattern="UNKNOWN_SCAN_MODE_XYZ")
    with pytest.raises(ValueError):
        make_beam_config(energy_eV=0.0)
    with pytest.raises(ValueError):
        make_beam_config(beam_current_pA=-10.0)


def test_t2_extreme_stage_tilt_70deg_yield_enhancement(flat_si_wafer_geo: Any) -> None:
    """Features #20, #22: 70° grazing tilt increases total SE+BSE yield over 0°; invalid tilt rejected."""
    from tests.e2e.helpers import make_beam_config, make_primary_events

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.transport.engine import TransportEngine

    n_pe = 200
    ev_normal = make_primary_events(n_pe, energy_eV=1000.0, pos_nm=(0.0, 0.0, 30.0), direction=(0.0, 0.0, -1.0))
    theta = math.radians(70.0)
    ev_tilt = make_primary_events(
        n_pe,
        energy_eV=1000.0,
        pos_nm=(-40.0, 0.0, 20.0),
        direction=(math.sin(theta), 0.0, -math.cos(theta)),
    )

    res_0 = TransportEngine(seed=51).run(flat_si_wafer_geo, ev_normal, backend="cpu")
    res_70 = TransportEngine(seed=52).run(flat_si_wafer_geo, ev_tilt, backend="cpu")

    emitted_species = {
        ParticleSpecies.BSE,
        ParticleSpecies.SE1,
        ParticleSpecies.SE2,
        ParticleSpecies.SE3,
        ParticleSpecies.SE4,
    }
    y0 = sum(1 for t in res_0.tracks if t.species in emitted_species) / float(n_pe)
    y70 = sum(1 for t in res_70.tracks if t.species in emitted_species) / float(n_pe)
    assert y70 > y0, f"Expected 70 deg tilt yield ({y70:.3f}) > 0 deg yield ({y0:.3f})"

    with pytest.raises(ValueError):
        make_beam_config(tilt_deg=95.0)
    with pytest.raises(ValueError):
        make_beam_config(tilt_deg=-5.0)


def test_t2_quantum_barrier_grazing_total_internal_reflection() -> None:
    """Feature #22: Sub-barrier / grazing internal electrons experience 0% transmission (no NaN)."""
    import math as _m

    from vsem_eb_ss.transport.kernels_cpu import quantum_barrier_transmission

    # Below barrier: E = 2.0 eV < U = 4.5 eV -> strict total internal reflection
    t_sub = quantum_barrier_transmission(energy_eV=2.0, cos_theta=1.0, barrier_eV=4.5)
    assert _m.isfinite(t_sub) and t_sub == 0.0

    # Grazing incidence: E = 10.0 eV, cos_theta = 0.2 -> E*cos^2(theta) = 0.4 eV < 4.5 eV
    t_grazing = quantum_barrier_transmission(energy_eV=10.0, cos_theta=0.2, barrier_eV=4.5)
    assert _m.isfinite(t_grazing) and t_grazing == 0.0

    # Above barrier normal incidence: positive finite probability in (0, 1]
    t_above = quantum_barrier_transmission(energy_eV=20.0, cos_theta=1.0, barrier_eV=4.5)
    assert _m.isfinite(t_above) and 0.0 < t_above <= 1.0


def test_t2_empty_beam_events_and_zero_electrons_handled_gracefully(flat_si_wafer_geo: Any) -> None:
    """Features #2, #8, #23: Empty beam_events list returns valid empty SimResult without crashing."""
    from vsem_eb_ss.transport.engine import TransportEngine

    res = TransportEngine(seed=1).run(flat_si_wafer_geo, beam_events=[], backend="cpu")
    assert len(res.tracks) == 0
    assert len(res.vertices) == 0
    assert len(res.detector_hits) == 0
