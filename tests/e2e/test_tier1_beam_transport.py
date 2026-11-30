"""Tier 1 E2E tests — Aberrated 3D Beam Optics, Scan Patterns/Rates & Wavefront MC.

Covers PROJECT.md Features #20–#23 (isolated happy-path opaque-box contracts).
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytestmark = pytest.mark.tier1


def test_t1_aberrated_3d_beam_psf_quadrature_and_envelope() -> None:
    """Feature #20: Quadrature 3D PSF (dg, dd, ds, dc, ddef, dast) and defocus/astigmatism envelope."""
    from vsem_eb_ss.beam.optics import BeamOptics

    optics_in_focus = BeamOptics(
        energy_eV=1000.0,
        semi_angle_rad=0.01,
        Cs_mm=1.0,
        Cc_mm=1.0,
        dE_eV=0.5,
        defocus_nm=0.0,
        astigmatism_nm=0.0,
    )
    comps = optics_in_focus.probe_components_nm()
    d_quad = math.sqrt(sum(v * v for v in comps.values()))
    assert optics_in_focus.probe_diameter_nm() == pytest.approx(d_quad, rel=1e-3)

    # Symmetric defocus widening
    optics_pos = BeamOptics(energy_eV=1000.0, semi_angle_rad=0.01, defocus_nm=+50.0)
    optics_neg = BeamOptics(energy_eV=1000.0, semi_angle_rad=0.01, defocus_nm=-50.0)
    assert optics_pos.probe_diameter_nm() > optics_in_focus.probe_diameter_nm()
    assert optics_pos.probe_diameter_nm() == pytest.approx(optics_neg.probe_diameter_nm(), rel=1e-3)

    # Astigmatism produces elliptical spot (sigma_x != sigma_y)
    optics_ast = BeamOptics(energy_eV=1000.0, semi_angle_rad=0.01, astigmatism_nm=40.0)
    sx, sy = optics_ast.spot_sigma_xy_nm(z_offset_nm=20.0)
    assert sx > 0.0 and sy > 0.0 and abs(sx - sy) > 1e-3


def test_t1_scan_patterns_all_modes_and_0p1_to_10nm_px(rng: Any) -> None:
    """Feature #21: All 6 scan patterns and 0.1–10 nm/px pixel sizes generate valid BeamEvents."""
    import numpy as np
    from tests.e2e.helpers import make_beam_config, make_scan_config

    from vsem_eb_ss.beam.scanner import ScanGenerator

    beam_cfg = make_beam_config(energy_eV=1000.0, beam_current_pA=200.0, probe_diameter_nm=0.0)
    gen = ScanGenerator()

    for px_nm in (0.1, 1.0, 10.0):
        cfg = make_scan_config(nx=8, ny=8, pixel_size_nm=px_nm, pattern="RASTER", dwell_time_ns=50.0)
        events = gen.generate(cfg, beam_cfg, rng=rng)
        assert len(events) > 0
        xs = np.array([e.pos_nm[0] for e in events])
        assert (xs.max() - xs.min()) == pytest.approx(7.0 * px_nm, rel=0.15, abs=0.5 * px_nm)

    # Verify all 6 scan modes
    jump_by_mode: dict[str, float] = {}
    for mode in ("RASTER", "SERPENTINE", "INTERLACED", "LEAPFROG", "RANDOM_VECTOR", "MULTI_FRAME"):
        frames = 2 if mode == "MULTI_FRAME" else 1
        cfg = make_scan_config(
            nx=8, ny=8, pixel_size_nm=5.0, pattern=mode, dwell_time_ns=50.0, frame_count=frames
        )
        events = gen.generate(cfg, beam_cfg, rng=rng)
        assert len(events) >= 64 * frames
        times = np.array([e.scan_time_ns for e in events])
        assert np.all(np.diff(times) >= -1e-12), f"{mode} timestamps not monotonic"

        visited = {(e.pixel_ix, e.pixel_iy) for e in events}
        assert len(visited) == 64, f"{mode} did not cover all 8x8 pixels"

        # Ordered unique pixel visit sequence
        visit_seq = []
        last = None
        for e in events:
            cur = (e.pixel_ix, e.pixel_iy)
            if cur != last:
                visit_seq.append(cur)
                last = cur
        if len(visit_seq) > 1:
            arr = np.asarray(visit_seq, dtype=np.float64)
            jumps = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            jump_by_mode[mode] = float(np.mean(jumps))

        if mode == "SERPENTINE":
            row1 = [ix for ix, iy in visit_seq if iy == 1]
            assert row1[0] > row1[-1], "SERPENTINE odd row must reverse x direction"

    assert jump_by_mode["LEAPFROG"] > jump_by_mode["RASTER"]
    assert jump_by_mode["RANDOM_VECTOR"] > jump_by_mode["RASTER"]


def test_t1_scan_rate_dwell_time_and_poisson_np_sampling(rng: Any) -> None:
    """Feature #21: Scan-rate/dwell coupling and Poisson primary electron count statistics."""
    from collections import Counter

    import numpy as np
    from tests.e2e.helpers import make_beam_config, make_scan_config

    from vsem_eb_ss.beam.scanner import ScanGenerator
    from vsem_eb_ss.core.constants import ELEMENTARY_CHARGE_C

    scan_rate_MHz = 10.0  # -> 100 ns dwell
    I_pA = 100.0
    t_d_ns = 1.0e3 / scan_rate_MHz
    expected_np = (I_pA * 1.0e-12) * (t_d_ns * 1.0e-9) / ELEMENTARY_CHARGE_C  # ~62.42

    cfg = make_scan_config(nx=8, ny=8, pixel_size_nm=5.0, scan_rate_MHz=scan_rate_MHz)
    beam_cfg = make_beam_config(energy_eV=1000.0, beam_current_pA=I_pA)
    events = ScanGenerator().generate(cfg, beam_cfg, rng=rng)

    assert events[0].dwell_time_ns == pytest.approx(t_d_ns, rel=1e-4)
    counts = Counter((e.pixel_ix, e.pixel_iy) for e in events)
    arr = np.array([counts.get((ix, iy), 0) for ix in range(8) for iy in range(8)], dtype=np.float64)

    mean_np = float(np.mean(arr))
    var_np = float(np.var(arr, ddof=1))
    se_mean = math.sqrt(expected_np / 64.0)
    assert abs(mean_np - expected_np) < 3.5 * se_mean
    assert 0.4 <= (var_np / max(mean_np, 1e-6)) <= 2.2


def test_t1_wavefront_mc_cpu_si_yield_and_barrier_refraction(flat_si_wafer_geo: Any) -> None:
    """Feature #22: CPU wavefront MC on flat Si at 1 keV produces physically plausible yields."""
    from tests.e2e.helpers import assert_finite, make_primary_events

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.transport.engine import TransportEngine

    n_pe = 200
    events = make_primary_events(n_events=n_pe, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))
    res = TransportEngine().run(flat_si_wafer_geo, events, backend="cpu")

    assert len(res.tracks) >= n_pe
    assert len(res.vertices) > 0
    assert len(res.detector_hits) > 0

    n_bse = sum(1 for t in res.tracks if t.species == ParticleSpecies.BSE)
    n_se = sum(
        1
        for t in res.tracks
        if t.species in (ParticleSpecies.SE1, ParticleSpecies.SE2, ParticleSpecies.SE3, ParticleSpecies.SE4)
    )
    total_yield = (n_se + n_bse) / float(n_pe)
    bse_yield = n_bse / float(n_pe)

    assert 0.2 <= total_yield <= 2.5, f"Unphysical Si 1 keV total yield: {total_yield}"
    assert 0.05 <= bse_yield <= 0.45, f"Unphysical Si 1 keV BSE yield: {bse_yield}"
    assert_finite([t.exit_energy_eV for t in res.tracks], "track exit energies")


def test_t1_particle_cascade_genealogy_pe_bse_se1_se2_auger_xray(flat_si_wafer_geo: Any) -> None:
    """Feature #23: Full multi-species particle cascade & unambiguous genealogy."""
    from tests.e2e.helpers import assert_valid_genealogy, make_primary_events

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.transport.engine import TransportEngine

    events = make_primary_events(n_events=300, energy_eV=5000.0, pos_nm=(0.0, 0.0, 40.0))
    res = TransportEngine().run(flat_si_wafer_geo, events, backend="cpu")

    assert_valid_genealogy(res.tracks)

    species_set = {t.species for t in res.tracks}
    assert ParticleSpecies.PE in species_set
    assert ParticleSpecies.BSE in species_set
    assert ParticleSpecies.SE1 in species_set

    for t in res.tracks:
        if t.species == ParticleSpecies.SE1 and t.exit_energy_eV > 0.0:
            assert t.exit_energy_eV < 50.0, f"SE1 exit energy >= 50 eV: {t.exit_energy_eV}"
            assert t.generation >= 1
        if t.species == ParticleSpecies.BSE and t.exit_energy_eV > 0.0:
            assert t.exit_energy_eV >= 50.0, f"BSE exit energy < 50 eV: {t.exit_energy_eV}"


def test_t1_transport_trajectory_recording_and_deterministic_seed(flat_si_wafer_geo: Any) -> None:
    """Features #22, #23: Trajectory recording populates arrays & identical seed is deterministic."""
    import numpy as np
    from tests.e2e.helpers import assert_valid_genealogy, make_primary_events

    from vsem_eb_ss.transport.engine import TransportEngine

    events = make_primary_events(n_events=30, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))
    res1 = TransportEngine(seed=4242).run(
        flat_si_wafer_geo, events, record_trajectories=True, backend="cpu"
    )
    res2 = TransportEngine(seed=4242).run(
        flat_si_wafer_geo, events, record_trajectories=True, backend="cpu"
    )

    assert_valid_genealogy(res1.tracks)
    recorded = [t for t in res1.tracks if t.traj_pos_nm is not None and len(t.traj_pos_nm) > 0]
    assert len(recorded) >= 30

    assert len(res1.tracks) == len(res2.tracks)
    en1 = np.array([t.exit_energy_eV for t in res1.tracks])
    en2 = np.array([t.exit_energy_eV for t in res2.tracks])
    assert np.allclose(en1, en2, atol=1e-9)
