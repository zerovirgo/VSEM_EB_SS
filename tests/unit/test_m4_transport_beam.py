"""Comprehensive unit tests for Milestone M4: beam optics, scanner, CPU/CUDA MC, and TransportEngine.

Covers Features #20, #21, #22 (including NUMBA_ENABLE_CUDASIM=1 subprocess parity), and #23.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from vsem_eb_ss.acc import ACCConfig, ACCController, ACCMode
from vsem_eb_ss.beam import (
    FWHM_TO_SIGMA,
    BeamConfig,
    BeamOptics,
    BeamScanner,
    ScanConfig,
    ScanPattern,
    generate_beam_events,
    make_scan_config,
    pixel_scan_order,
)
from vsem_eb_ss.charging import ChargingSolver
from vsem_eb_ss.core.constants import E_PER_PA_NS, de_broglie_wavelength_nm
from vsem_eb_ss.core.schema import (
    BeamEvent,
    ParticleSpecies,
    ProcessType,
    TrackFlag,
)
from vsem_eb_ss.detectors.base import pixel_scan_order as detector_pixel_scan_order
from vsem_eb_ss.fields import CompositeEMField, ExtractorField, RetardingField
from vsem_eb_ss.geometry import (
    Box,
    ChamberBuilder,
    GeoManager,
    GeoVolume,
    Navigator,
    VolumeRole,
    WaferStack,
    translation_matrix,
)
from vsem_eb_ss.materials import get_material
from vsem_eb_ss.transport import (
    SimResult,
    TransportEngine,
    compile_materials,
    surface_barrier_transmission,
)

# ---------------------------------------------------------------------------
# Helpers for fast, deterministic test geometries
# ---------------------------------------------------------------------------


def _build_simple_wafer_with_detector(
    material_name: str = "Si",
    wafer_thickness_nm: float = 300.0,
    with_detector: bool = True,
) -> GeoManager:
    """Build a compact wafer + vacuum (+ optional overhead sensitive detector) geometry."""
    mgr = GeoManager(f"wafer_{material_name}")
    med_vac = mgr.create_medium("Vacuum", get_material("Vacuum"), medium_id=0)
    med_mat = mgr.create_medium(material_name, get_material(material_name), medium_id=1)

    world = GeoVolume("World", Box(2000.0, 2000.0, 1200.0), med_vac)
    wafer = GeoVolume(
        "Wafer",
        Box(1600.0, 1600.0, wafer_thickness_nm),
        med_mat,
    )
    world.add_node(
        wafer,
        name="Wafer_0",
        transform_4x4=translation_matrix(0.0, 0.0, -0.5 * wafer_thickness_nm),
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )

    if with_detector:
        med_det = mgr.create_medium(
            "Detector_Si",
            get_material("Si"),
            medium_id=2,
            is_sensitive_detector=True,
            detector_id=0,
        )
        # Overhead planar detector at z = +260..+300 nm (beam starts at z = +200 nm going -z)
        det_vol = GeoVolume("OverheadDet", Box(1400.0, 1400.0, 40.0), med_det)
        world.add_node(
            det_vol,
            name="Detector_0",
            transform_4x4=translation_matrix(0.0, 0.0, 280.0),
            metadata={"role": int(VolumeRole.DETECTOR), "segment_id": 2},
        )

    mgr.set_top_volume(world)
    return mgr


def _make_pencil_events(
    n: int,
    energy_eV: float = 5000.0,
    z_start_nm: float = 150.0,
    x_nm: float = 0.0,
    y_nm: float = 0.0,
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
    dwell_ns: float = 10.0,
) -> list[BeamEvent]:
    d = np.array(direction, dtype=np.float64)
    d /= np.linalg.norm(d)
    return [
        BeamEvent(
            event_id=i,
            pixel_ix=i % 4,
            pixel_iy=i // 4,
            scan_time_ns=(i + 0.5) * dwell_ns,
            pos_nm=np.array([x_nm, y_nm, z_start_nm], dtype=np.float64),
            dir=d.copy(),
            energy_eV=energy_eV,
            beam_current_pA=100.0,
            dwell_time_ns=dwell_ns,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Feature #20: Aberrated 3D Beam Optics & Quadrature PSF
# ---------------------------------------------------------------------------


def test_beam_optics_psf_quadrature_formula() -> None:
    cfg = BeamConfig(
        energy_eV=5000.0,
        source_size_nm=0.8,
        convergence_angle_rad=12.0e-3,
        spherical_aberration_nm=1.2e6,
        chromatic_aberration_nm=1.5e6,
        energy_spread_eV=0.6,
        defocus_nm=150.0,
        astigmatism_nm=80.0,
        astigmatism_angle_deg=30.0,
    )
    optics = BeamOptics(cfg)
    psf = optics.psf_breakdown()

    lam = de_broglie_wavelength_nm(5000.0)
    alpha = 12.0e-3
    assert math.isclose(psf.wavelength_nm, lam, rel_tol=1e-12)
    assert math.isclose(psf.d_g_nm, 0.8, rel_tol=1e-12)
    assert math.isclose(psf.d_d_nm, 0.6 * lam / alpha, rel_tol=1e-12)
    assert math.isclose(psf.d_s_nm, 0.5 * 1.2e6 * (alpha**3), rel_tol=1e-12)
    assert math.isclose(psf.d_c_nm, 1.5e6 * (0.6 / 5000.0) * alpha, rel_tol=1e-12)
    assert math.isclose(psf.d_def_nm, 2.0 * alpha * 150.0, rel_tol=1e-12)
    assert math.isclose(psf.d_ast_nm, alpha * 80.0, rel_tol=1e-12)

    expected_tot = math.sqrt(
        psf.d_g_nm**2
        + psf.d_d_nm**2
        + psf.d_s_nm**2
        + psf.d_c_nm**2
        + psf.d_def_nm**2
        + psf.d_ast_nm**2
    )
    assert math.isclose(psf.d_tot_nm, expected_tot, rel_tol=1e-12)
    assert math.isclose(optics.psf_diameter_nm(), expected_tot, rel_tol=1e-12)
    # RMS of elliptical axes equals d_tot identically
    rms = math.sqrt(0.5 * (psf.d_major_nm**2 + psf.d_minor_nm**2))
    assert math.isclose(rms, psf.d_tot_nm, rel_tol=1e-12)
    assert psf.d_major_nm > psf.d_minor_nm

    # Energy bounds validation: [100 eV, 30 keV]
    with pytest.raises(ValueError):
        BeamConfig(energy_eV=99.0)
    with pytest.raises(ValueError):
        BeamConfig(energy_eV=30_001.0)
    assert BeamOptics(BeamConfig(energy_eV=100.0)).psf_diameter_nm() > 0.0
    assert BeamOptics(BeamConfig(energy_eV=30_000.0)).psf_diameter_nm() > 0.0


def test_beam_optics_diffraction_and_aberration_scaling() -> None:
    low_e = BeamOptics(BeamConfig(energy_eV=1000.0, convergence_angle_rad=10.0e-3)).psf_breakdown()
    high_e = BeamOptics(BeamConfig(energy_eV=20_000.0, convergence_angle_rad=10.0e-3)).psf_breakdown()
    assert low_e.d_d_nm > high_e.d_d_nm
    assert low_e.d_c_nm > high_e.d_c_nm

    a1 = BeamOptics(BeamConfig(energy_eV=5000.0, convergence_angle_rad=5.0e-3)).psf_breakdown()
    a2 = BeamOptics(BeamConfig(energy_eV=5000.0, convergence_angle_rad=10.0e-3)).psf_breakdown()
    assert math.isclose(a2.d_s_nm / a1.d_s_nm, 8.0, rel_tol=1e-12)
    assert math.isclose(a2.d_d_nm / a1.d_d_nm, 0.5, rel_tol=1e-12)
    assert math.isclose(a2.d_c_nm / a1.d_c_nm, 2.0, rel_tol=1e-12)


def test_beam_optics_tilt_and_thermal_drift() -> None:
    cfg = BeamConfig(
        energy_eV=5000.0,
        tilt_polar_deg=30.0,
        tilt_azimuth_deg=45.0,
        drift_velocity_nm_s=(10.0, -5.0),
        drift_temp_coeff_nm_s_K=(2.0, 1.0),
        temperature_K=350.0,
        ref_temperature_K=300.0,
    )
    optics = BeamOptics(cfg)
    d0 = optics.nominal_direction()
    expected_d0 = np.array(
        [
            math.sin(math.radians(30.0)) * math.cos(math.radians(45.0)),
            math.sin(math.radians(30.0)) * math.sin(math.radians(45.0)),
            -math.cos(math.radians(30.0)),
        ]
    )
    assert np.allclose(d0, expected_d0, atol=1e-12)

    # Effective velocity at 350 K (dT = +50 K): (10 + 100, -5 + 50) = (110, 45) nm/s
    dx, dy = optics.thermal_drift_offset_nm(scan_time_ns=1.0e9)
    assert math.isclose(dx, 110.0, rel_tol=1e-12)
    assert math.isclose(dy, 45.0, rel_tol=1e-12)


def test_beam_optics_sample_distribution() -> None:
    cfg = BeamConfig(
        energy_eV=2000.0,
        source_size_nm=2.0,
        convergence_angle_rad=10.0e-3,
        spherical_aberration_nm=0.0,
        chromatic_aberration_nm=0.0,
        energy_spread_eV=1.0,
        astigmatism_nm=400.0,
        astigmatism_angle_deg=0.0,
        emission_z_nm=400.0,
        focus_z_nm=0.0,
    )
    optics = BeamOptics(cfg)
    psf = optics.psf_breakdown()
    rng = np.random.default_rng(123)
    n = 8000
    targets = np.zeros((n, 2), dtype=np.float64)
    pos, dirs, energies = optics.sample_rays_batch(targets, rng=rng)

    assert np.allclose(pos[:, 2], 400.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
    # Propagate rays to z = focus_z_nm = 0
    t_foc = (0.0 - pos[:, 2]) / dirs[:, 2]
    p_foc = pos + t_foc[:, None] * dirs
    assert abs(np.std(p_foc[:, 0]) - psf.sigma_major_nm) / psf.sigma_major_nm < 0.05
    assert abs(np.std(p_foc[:, 1]) - psf.sigma_minor_nm) / psf.sigma_minor_nm < 0.05
    assert np.std(p_foc[:, 0]) > np.std(p_foc[:, 1])
    expected_sigma_e = 1.0 * FWHM_TO_SIGMA
    assert abs(np.std(energies) - expected_sigma_e) / expected_sigma_e < 0.05


# ---------------------------------------------------------------------------
# Feature #21: Scan Patterns, 0.1-10 nm/px Resolution & Scan-Rate Coupling
# ---------------------------------------------------------------------------


def test_scanner_all_six_patterns() -> None:
    for pattern in ScanPattern:
        n_frames = 2 if pattern == ScanPattern.MULTI_FRAME else 1
        cfg = ScanConfig(
            nx=4,
            ny=4,
            pixel_size_nm=1.0,
            dwell_time_ns=50.0,
            pattern=pattern,
            n_frames=n_frames,
            seed=99,
        )
        order = pixel_scan_order(cfg)
        det_order = detector_pixel_scan_order(cfg)
        assert np.array_equal(order, det_order), f"Scan order mismatch with detectors for {pattern}"
        assert order.shape == (16, 2)
        visited = {(int(r[0]), int(r[1])) for r in order}
        assert len(visited) == 16

        scanner = BeamScanner(cfg, fixed_electrons_per_pixel=1)
        events = scanner.generate(rng=np.random.default_rng(7))
        assert len(events) == 16 * n_frames
        counts_2d = scanner.pixel_counts_2d(events)
        assert np.all(counts_2d == n_frames)


def test_scanner_pixel_size_range_and_scan_rates() -> None:
    # Fast EBI: 800 MHz -> 1.25 ns/px, 0.1 nm/px
    cfg_ebi = make_scan_config(
        nx=4,
        ny=3,
        pixel_size_nm=0.1,
        scan_rate_MHz=800.0,
        flyback_time_ns=5.0,
    )
    assert math.isclose(cfg_ebi.dwell_time_ns, 1.25, rel_tol=1e-12)
    assert math.isclose(cfg_ebi.scan_rate_MHz, 800.0, rel_tol=1e-12)

    # Slow SEM: 0.01 MHz -> 100 us/px, 10 nm/px
    cfg_sem = make_scan_config(
        nx=3,
        ny=2,
        pixel_size_nm=10.0,
        scan_rate_MHz=0.01,
        flyback_time_ns=500.0,
    )
    assert math.isclose(cfg_sem.dwell_time_ns, 100_000.0, rel_tol=1e-12)

    events = generate_beam_events(
        cfg_ebi,
        energy_eV=1000.0,
        z_start_nm=300.0,
        fixed_electrons_per_pixel=2,
        rng=np.random.default_rng(11),
    )
    assert len(events) == 24
    times = np.array([e.scan_time_ns for e in events])
    assert np.all(np.diff(times) > 0.0)


def test_scanner_poisson_electron_counts() -> None:
    cfg = make_scan_config(
        nx=20,
        ny=20,
        pixel_size_nm=2.0,
        scan_rate_MHz=10.0,  # 100 ns dwell
        beam_current_pA=1600.0,  # ~1.0 e/ns -> ~100 e/px? Wait: 1600 * 100 * 6.2415e-3 ~= 998.6
    )
    expected_mean = 1600.0 * 100.0 * E_PER_PA_NS
    scanner = BeamScanner(cfg)
    data = scanner.generate_arrays(rng=np.random.default_rng(42))
    counts = np.zeros((cfg.ny, cfg.nx), dtype=np.int64)
    np.add.at(counts, (data["pixel_iy"], data["pixel_ix"]), 1)
    assert abs(float(np.mean(counts)) - expected_mean) / expected_mean < 0.03
    assert abs(float(np.var(counts)) - expected_mean) / expected_mean < 0.25


# ---------------------------------------------------------------------------
# Feature #22: Surface Barrier, CPU Wavefront MC & CUDASIM Parity
# ---------------------------------------------------------------------------


def test_surface_barrier_quantum_transmission_and_snell() -> None:
    u0 = 10.0
    assert surface_barrier_transmission(5.0, u0) == 0.0
    assert surface_barrier_transmission(10.0, u0) == 0.0
    t_low = surface_barrier_transmission(12.0, u0)
    t_mid = surface_barrier_transmission(50.0, u0)
    t_high = surface_barrier_transmission(5000.0, u0)
    assert 0.0 < t_low < t_mid < t_high < 1.0
    assert t_high > 0.999

    # Verify analytic Snell relation for electron crossing barrier
    e_in = 30.0
    theta_in = math.radians(25.0)
    e_perp = e_in * (math.cos(theta_in) ** 2)
    e_out = e_in - u0
    sin_out = math.sqrt(e_in / e_out) * math.sin(theta_in)
    assert math.isclose(math.sqrt(e_in) * math.sin(theta_in), math.sqrt(e_out) * sin_out, rel_tol=1e-12)
    assert surface_barrier_transmission(e_perp, u0) > 0.5


def test_wavefront_cpu_si_vs_au_bse_yield() -> None:
    mgr_si = _build_simple_wafer_with_detector("Si", with_detector=False)
    mgr_au = _build_simple_wafer_with_detector("Au", with_detector=False)
    events = _make_pencil_events(120, energy_eV=5000.0, z_start_nm=100.0)

    engine = TransportEngine(seed=101, record_vertices=False)
    res_si = engine.run(mgr_si, events, backend="cpu")
    res_au = engine.run(mgr_au, events, backend="cpu")

    assert res_au.bse_yield > res_si.bse_yield
    assert res_au.bse_yield > 0.20
    assert res_si.bse_yield >= 0.0


def test_wavefront_cpu_energy_conservation_and_determinism() -> None:
    mgr = _build_simple_wafer_with_detector("Si", with_detector=True)
    compiled = mgr.compile()
    events = _make_pencil_events(30, energy_eV=3000.0, z_start_nm=150.0)

    res1 = TransportEngine(seed=777).run(compiled, events, backend="cpu")
    res2 = TransportEngine(seed=777).run(compiled, events, backend="cpu")

    assert res1.n_tracks == res2.n_tracks
    assert res1.n_detector_hits == res2.n_detector_hits
    assert [t.species for t in res1.tracks] == [t.species for t in res2.tracks]
    assert np.allclose(
        [t.exit_energy_eV for t in res1.tracks],
        [t.exit_energy_eV for t in res2.tracks],
        atol=1e-12,
    )
    # Without accelerating EM field, no escaped particle exceeds E_0 + work function margin
    for tr in res1.tracks:
        assert math.isfinite(tr.exit_energy_eV)
        assert tr.exit_energy_eV >= 0.0
        assert tr.exit_energy_eV <= 3000.0 + 30.0


def test_wavefront_cpu_temperature_dependence() -> None:
    mgr = _build_simple_wafer_with_detector("SiO2", with_detector=False)
    compiled = mgr.compile()
    mats_77 = compile_materials(compiled, temperature_K=77.0)
    mats_500 = compile_materials(compiled, temperature_K=500.0)
    # Phonon absorption rate must be strictly higher at 500 K than at 77 K
    assert float(np.max(mats_500.rate_phonon_lo_ab[1])) > float(
        np.max(mats_77.rate_phonon_lo_ab[1])
    )

    events = _make_pencil_events(25, energy_eV=1500.0, z_start_nm=100.0)
    res_77 = TransportEngine(seed=42, record_vertices=False).run(
        compiled, events, temperature_K=77.0, backend="cpu"
    )
    res_500 = TransportEngine(seed=42, record_vertices=False).run(
        compiled, events, temperature_K=500.0, backend="cpu"
    )
    assert res_77.n_primaries == 25
    assert res_500.n_primaries == 25
    assert res_77.metadata["temperature_K"] == 77.0
    assert res_500.metadata["temperature_K"] == 500.0


def test_wavefront_cuda_cudasim_parity_subprocess() -> None:
    """Verify exact CPU vs. NUMBA_ENABLE_CUDASIM=1 parity in a clean subprocess."""
    mgr = _build_simple_wafer_with_detector("Si", with_detector=True)
    events = _make_pencil_events(4, energy_eV=600.0, z_start_nm=120.0)
    res_cpu = TransportEngine(seed=12345, max_generation=2, record_vertices=False).run(
        mgr, events, backend="cpu"
    )
    cpu_summary = {
        "n_tracks": res_cpu.n_tracks,
        "n_hits": res_cpu.n_detector_hits,
        "se_yield": res_cpu.se_yield,
        "bse_yield": res_cpu.bse_yield,
        "species_counts": {sp.name: cnt for sp, cnt in res_cpu.species_counts.items()},
    }

    script = """
import json
import numpy as np
from vsem_eb_ss.core.schema import BeamEvent
from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, VolumeRole, translation_matrix
from vsem_eb_ss.materials import get_material
from vsem_eb_ss.transport import TransportEngine

mgr = GeoManager("wafer_Si")
med_vac = mgr.create_medium("Vacuum", get_material("Vacuum"), medium_id=0)
med_mat = mgr.create_medium("Si", get_material("Si"), medium_id=1)
med_det = mgr.create_medium(
    "Detector_Si", get_material("Si"), medium_id=2, is_sensitive_detector=True, detector_id=0
)
world = GeoVolume("World", Box(2000.0, 2000.0, 1200.0), med_vac)
world.add_node(
    GeoVolume("Wafer", Box(1600.0, 1600.0, 300.0), med_mat),
    name="Wafer_0",
    transform_4x4=translation_matrix(0.0, 0.0, -150.0),
    metadata={"role": int(VolumeRole.SPECIMEN)},
)
world.add_node(
    GeoVolume("OverheadDet", Box(1400.0, 1400.0, 40.0), med_det),
    name="Detector_0",
    transform_4x4=translation_matrix(0.0, 0.0, 280.0),
    metadata={"role": int(VolumeRole.DETECTOR), "segment_id": 2},
)
mgr.set_top_volume(world)

events = [
    BeamEvent(
        event_id=i,
        pixel_ix=i % 4,
        pixel_iy=i // 4,
        scan_time_ns=(i + 0.5) * 10.0,
        pos_nm=np.array([0.0, 0.0, 120.0], dtype=np.float64),
        dir=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        energy_eV=600.0,
        beam_current_pA=100.0,
        dwell_time_ns=10.0,
    )
    for i in range(4)
]

res = TransportEngine(seed=12345, max_generation=2, record_vertices=False).run(
    mgr, events, backend="cudasim"
)
out = {
    "active_backend": res.metadata["active_backend"],
    "n_tracks": res.n_tracks,
    "n_hits": res.n_detector_hits,
    "se_yield": res.se_yield,
    "bse_yield": res.bse_yield,
    "species_counts": {sp.name: cnt for sp, cnt in res.species_counts.items()},
}
print(json.dumps(out))
"""
    env = {**os.environ, "NUMBA_ENABLE_CUDASIM": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    cuda_summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert cuda_summary["active_backend"] == "cudasim"
    assert cuda_summary["n_tracks"] == cpu_summary["n_tracks"]
    assert cuda_summary["n_hits"] == cpu_summary["n_hits"]
    assert math.isclose(cuda_summary["se_yield"], cpu_summary["se_yield"], rel_tol=1e-12)
    assert math.isclose(cuda_summary["bse_yield"], cpu_summary["bse_yield"], rel_tol=1e-12)
    assert cuda_summary["species_counts"] == cpu_summary["species_counts"]


# ---------------------------------------------------------------------------
# Feature #23: TransportEngine, Genealogy, Detectors, EM, Charging, ACC
# ---------------------------------------------------------------------------


def test_engine_accepts_geomanager_and_compiled_geometry() -> None:
    mgr = _build_simple_wafer_with_detector("Si", with_detector=False)
    compiled = mgr.compile()
    nav = Navigator(compiled)
    events = _make_pencil_events(15, energy_eV=2000.0, z_start_nm=100.0)

    r_mgr = TransportEngine(seed=55, record_vertices=False).run(mgr, events, backend="cpu")
    r_cmp = TransportEngine(seed=55, record_vertices=False).run(compiled, events, backend="cpu")
    r_nav = TransportEngine(seed=55, record_vertices=False).run(nav, events, backend="cpu")

    assert r_mgr.n_tracks == r_cmp.n_tracks == r_nav.n_tracks
    assert r_mgr.species_counts == r_cmp.species_counts == r_nav.species_counts


def test_engine_empty_beam_events() -> None:
    mgr = _build_simple_wafer_with_detector("Si", with_detector=False)
    res = TransportEngine().run(mgr, [], backend="cpu")
    assert isinstance(res, SimResult)
    assert res.n_tracks == 0
    assert res.n_vertices == 0
    assert res.n_detector_hits == 0
    assert res.charging_state is None
    assert res.metadata["n_events"] == 0


def test_genealogy_pe_bse_se1_se2_absorbed() -> None:
    mgr = WaferStack([("Au_layer", "Au", 400.0)], width_x_nm=1600.0, width_y_nm=1600.0).build()
    events = _make_pencil_events(100, energy_eV=5000.0, z_start_nm=100.0)
    res = TransportEngine(seed=314, record_vertices=False).run(mgr, events, backend="cpu")

    track_ids = {t.track_id for t in res.tracks}
    assert len(track_ids) == res.n_tracks
    for tr in res.tracks:
        if tr.generation == 0:
            assert tr.parent_track_id == -1
            assert tr.species in (ParticleSpecies.PE, ParticleSpecies.BSE, ParticleSpecies.ABSORBED)
        else:
            assert tr.parent_track_id in track_ids

    counts = res.species_counts
    assert counts[ParticleSpecies.BSE] > 0
    assert counts[ParticleSpecies.SE1] > 0
    assert counts[ParticleSpecies.SE2] > 0
    assert counts[ParticleSpecies.ABSORBED] > 0


def test_genealogy_se3_and_se4_in_physical_chamber() -> None:
    # Build a compact physical chamber with W pole piece/aperture and Au wafer
    mgr = GeoManager("chamber_se3_se4")
    med_vac = mgr.create_medium("Vacuum", get_material("Vacuum"), medium_id=0)
    med_au = mgr.create_medium("Au", get_material("Au"), medium_id=1)
    med_w = mgr.create_medium("W", get_material("W"), medium_id=2)
    world = GeoVolume("World", Box(2000.0, 2000.0, 1200.0), med_vac)

    # Wafer at z = -200..0
    world.add_node(
        GeoVolume("Wafer", Box(1400.0, 1400.0, 200.0), med_au),
        name="Wafer_0",
        transform_4x4=translation_matrix(0.0, 0.0, -100.0),
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    # Pole piece / aperture plate at z = +180..+240 covering x in [10, 600] (leaving central opening)
    world.add_node(
        GeoVolume("PolePiece", Box(590.0, 1400.0, 60.0), med_w),
        name="PolePiece_0",
        transform_4x4=translation_matrix(305.0, 0.0, 210.0),
        metadata={"role": int(VolumeRole.POLE_PIECE)},
    )
    mgr.set_top_volume(world)

    # 1) Incoming primaries striking the pole piece directly (before specimen) -> SE4
    ev_se4 = _make_pencil_events(40, energy_eV=3000.0, z_start_nm=300.0, x_nm=25.0)
    res_se4 = TransportEngine(seed=21, record_vertices=False).run(mgr, ev_se4, backend="cpu")
    assert res_se4.species_counts[ParticleSpecies.SE4] > 0

    # 2) Incoming primaries hitting Au wafer at x = -20 -> BSEs strike W pole piece -> SE3
    ev_se3 = _make_pencil_events(120, energy_eV=5000.0, z_start_nm=150.0, x_nm=200.0)
    res_se3 = TransportEngine(seed=22, record_vertices=False).run(mgr, ev_se3, backend="cpu")
    assert res_se3.species_counts[ParticleSpecies.SE3] > 0


def test_genealogy_auger_xray_char_and_brem() -> None:
    # Al at 15 keV excites Al K-shell (1.56 keV) & L-shell -> AUGER, XRAY_CHAR, and XRAY_BREM
    mgr = _build_simple_wafer_with_detector("Al", wafer_thickness_nm=800.0, with_detector=False)
    events = _make_pencil_events(500, energy_eV=15_000.0, z_start_nm=100.0)
    res = TransportEngine(seed=2026, max_generation=1, record_vertices=True).run(
        mgr, events, backend="cpu"
    )

    counts = res.species_counts
    assert counts[ParticleSpecies.AUGER] > 0
    assert counts[ParticleSpecies.XRAY_CHAR] > 0
    assert counts[ParticleSpecies.XRAY_BREM] > 0

    vtx_procs = {v.process_type for v in res.vertices}
    assert ProcessType.AUGER_EMIT in vtx_procs
    assert ProcessType.XRAY_EMIT in vtx_procs


def test_engine_detector_hit_recording_and_segments() -> None:
    mgr = _build_simple_wafer_with_detector("Au", with_detector=True)
    events = _make_pencil_events(60, energy_eV=5000.0, z_start_nm=150.0)
    res = TransportEngine(seed=88, record_vertices=True).run(mgr, events, backend="cpu")

    assert res.n_detector_hits > 0
    ev_time_by_id = {ev.event_id: ev.scan_time_ns for ev in events}
    for hit in res.detector_hits:
        assert hit.detector_id == 0
        assert hit.segment_id == 2
        assert hit.entry_energy_eV >= 0.0
        # Absolute arrival time (scan_time_ns + flight_time_ns) for M5 dead-time sorting
        assert hit.tof_ns >= ev_time_by_id[hit.event_id]
        assert hit.entry_pos_nm.shape == (3,)
        assert math.isclose(float(np.linalg.norm(hit.entry_dir)), 1.0, rel_tol=1e-6)
        assert hit.origin_volume_id >= 0

    # Also verify ChamberBuilder compiles and runs cleanly
    chamber = ChamberBuilder().build()
    res_ch = TransportEngine(seed=9, record_vertices=False).run(
        chamber, _make_pencil_events(5, energy_eV=5000.0, z_start_nm=100.0), backend="cpu"
    )
    assert res_ch.n_primaries == 5


def test_engine_record_trajectories_flag() -> None:
    mgr = _build_simple_wafer_with_detector("Si", with_detector=True)
    events = _make_pencil_events(10, energy_eV=2000.0, z_start_nm=120.0)

    res_no = TransportEngine(seed=33, record_vertices=False).run(
        mgr, events, record_trajectories=False, backend="cpu"
    )
    assert all(t.traj_pos_nm is None for t in res_no.tracks)

    res_yes = TransportEngine(seed=33, record_vertices=False).run(
        mgr, events, record_trajectories=True, backend="cpu"
    )
    assert res_yes.n_tracks > 0
    for tr in res_yes.tracks:
        assert tr.traj_pos_nm is not None
        assert tr.traj_energy_eV is not None
        assert tr.traj_time_ns is not None
        assert tr.traj_pos_nm.ndim == 2 and tr.traj_pos_nm.shape[1] == 3
        assert tr.traj_pos_nm.shape[0] >= 2
        assert tr.traj_energy_eV.shape == (tr.traj_pos_nm.shape[0],)
        assert tr.traj_time_ns.shape == (tr.traj_pos_nm.shape[0],)
        assert np.all(np.diff(tr.traj_time_ns) >= -1e-12)


def test_engine_vacuum_em_field_extraction_and_retarding_mirror() -> None:
    mgr = _build_simple_wafer_with_detector("Au", with_detector=True)
    # Shoot low-energy upward SEs directly from just above wafer surface (z = 5 nm) toward overhead detector
    upward_se = _make_pencil_events(
        20,
        energy_eV=15.0,
        z_start_nm=5.0,
        direction=(0.0, 0.0, 1.0),
    )

    # 1. Extractor field (E_ext_V_nm > 0 accelerates electrons +z upward into detector)
    ext_field = CompositeEMField([ExtractorField(E_ext_V_nm=0.05, z_min_nm=0.0, z_max_nm=300.0)])
    res_ext = TransportEngine(seed=10, vacuum_max_step_nm=20.0, record_vertices=False).run(
        mgr, upward_se, em_field=ext_field, backend="cpu"
    )

    # 2. Strong retarding field (V_top = -100 V over 0..300 nm pushes 15 eV electrons back downward -> mirror!)
    ret_field = CompositeEMField(
        [RetardingField(z_min_nm=0.0, z_max_nm=300.0, V_bottom_V=0.0, V_top_V=-100.0)]
    )
    res_ret = TransportEngine(seed=10, vacuum_max_step_nm=15.0, record_vertices=False).run(
        mgr, upward_se, em_field=ret_field, backend="cpu"
    )

    assert res_ext.n_detector_hits == 20
    assert res_ret.n_detector_hits < res_ext.n_detector_hits
    assert any(bool(tr.flags & int(TrackFlag.REFLECTED)) for tr in res_ret.tracks)


def test_engine_dynamic_charging_coupling() -> None:
    mgr = WaferStack(
        [("SiO2_top", "SiO2", 100.0), ("Si_sub", "Si", 40.0)],
        width_x_nm=160.0,
        width_y_nm=160.0,
    ).build()
    solver = ChargingSolver.from_geometry(mgr, spacing_nm=20.0, z_vacuum_pad_nm=40.0)
    events = _make_pencil_events(16, energy_eV=2000.0, z_start_nm=30.0)

    res = TransportEngine(
        seed=42,
        charging_update_interval_events=8,
        vacuum_max_step_nm=15.0,
        record_vertices=False,
    ).run(mgr, events, charging_solver=solver, backend="cpu")

    assert res.charging_state is not None
    assert "potential_3d_V" in res.charging_state
    assert "surface_potential_map_V" in res.charging_state
    assert "net_charge_density_e_nm3" in res.charging_state
    assert float(np.max(np.abs(res.charging_state["net_charge_density_e_nm3"]))) > 0.0
    assert float(np.max(np.abs(res.charging_state["potential_3d_V"]))) > 0.0


def test_engine_acc_controller_coupling() -> None:
    mgr = WaferStack(
        [("SiO2_top", "SiO2", 100.0), ("Si_sub", "Si", 40.0)],
        width_x_nm=160.0,
        width_y_nm=160.0,
    ).build()
    solver = ChargingSolver.from_geometry(mgr, spacing_nm=20.0, z_vacuum_pad_nm=40.0)
    em_field = CompositeEMField(
        [
            ExtractorField(E_ext_V_nm=0.01, z_min_nm=0.0, z_max_nm=100.0),
            RetardingField(z_min_nm=0.0, z_max_nm=100.0, V_bottom_V=0.0, V_top_V=0.0),
        ]
    )
    acc = ACCController(
        ACCConfig(
            mode=ACCMode.HYBRID,
            target_surface_potential_V=0.0,
            pre_scan_flood_duration_ns=50.0,
            flood_current_pA=200.0,
        )
    )
    events = _make_pencil_events(12, energy_eV=2000.0, z_start_nm=30.0, dwell_ns=20.0)

    res = TransportEngine(
        seed=7,
        charging_update_interval_events=4,
        vacuum_max_step_nm=15.0,
        record_vertices=False,
    ).run(mgr, events, em_field=em_field, charging_solver=solver, acc_controller=acc, backend="cpu")

    assert res.charging_state is not None
    assert "acc_history" in res.metadata
    assert len(res.metadata["acc_history"]) >= 3
    assert any(entry["flood_on"] for entry in res.metadata["acc_history"])


def test_sim_result_pipeline_io_compatibility() -> None:
    mgr = _build_simple_wafer_with_detector("Si", with_detector=True)
    events = _make_pencil_events(20, energy_eV=3000.0, z_start_nm=120.0)
    res = TransportEngine(seed=19).run(mgr, events, backend="cpu")

    # Exact 5 dataclass fields expected by M5 pipeline/io.py
    assert hasattr(res, "tracks")
    assert hasattr(res, "vertices")
    assert hasattr(res, "detector_hits")
    assert hasattr(res, "charging_state")
    assert hasattr(res, "metadata")
    # Summary properties
    assert res.n_primaries == 20
    assert res.se_yield >= 0.0
    assert res.bse_yield >= 0.0
    assert math.isclose(res.total_yield, res.se_yield + res.bse_yield, rel_tol=1e-12)
    assert sum(res.species_counts.values()) == res.n_tracks


def test_subthreshold_inner_shell_no_spurious_relaxation() -> None:
    """Regression test for BUG-1: sub-threshold electrons must never trigger inner-shell relaxation.

    In Si (L-shell E_b = 99.8 eV, K-shell E_b = 1839.0 eV), linear interpolation of
    rate_ionization across the log-energy grid bin straddling 99.8 eV yields a small
    positive r_ion at E = 99.0 eV. Phase C Channel 3 must treat s_tot <= 0.0 as a
    clean null scatter (no INELASTIC_IONIZATION vertex, no XRAY_CHAR/AUGER emission,
    no energy loss or charge deposition), and all emitted secondaries must obey
    E_sec <= E_in.
    """
    from vsem_eb_ss.transport.kernels_cpu import (
        ACTION_BULK_SCATTER,
        PROC_INELASTIC_IONIZATION,
        SPECIES_AUGER,
        SPECIES_XRAY_CHAR,
        _lookup_rate,
        kernel_phase_c_scatter_cpu,
        splitmix64,
    )

    mgr = _build_simple_wafer_with_detector("Si", with_detector=False)
    compiled = mgr.compile()
    mats = compile_materials(compiled, temperature_K=300.0)

    si_med = 1
    e_in = 99.0  # Strictly below Si L-shell binding energy (99.8 eV)
    assert mats.shell_count[si_med] >= 2
    assert float(np.min(mats.shell_binding_eV[si_med, : mats.shell_count[si_med]])) > e_in

    # Confirm the interpolated ionization rate is strictly positive at 99.0 eV
    # so the test genuinely exercises the straddling log-grid bin.
    r_ion_interp = float(
        _lookup_rate(
            mats.rate_ionization,
            si_med,
            e_in,
            mats.e_min_eV,
            mats.log_e_min,
            mats.inv_dlog_e,
            mats.n_energy,
        )
    )
    assert r_ion_interp > 0.0

    n_trials = 500_000
    pos = np.zeros((n_trials, 3), dtype=np.float64)
    pos[:, 2] = -50.0
    direction = np.zeros((n_trials, 3), dtype=np.float64)
    direction[:, 2] = -1.0
    energy = np.full(n_trials, e_in, dtype=np.float64)
    time_ns = np.zeros(n_trials, dtype=np.float64)
    track_id = np.arange(n_trials, dtype=np.int64)
    event_id = np.zeros(n_trials, dtype=np.int64)
    event_time_ns = np.zeros(n_trials, dtype=np.float64)
    pixel_ix = np.zeros(n_trials, dtype=np.int32)
    pixel_iy = np.zeros(n_trials, dtype=np.int32)
    generation = np.zeros(n_trials, dtype=np.int32)
    species_hint = np.zeros(n_trials, dtype=np.int32)
    node_id = np.ones(n_trials, dtype=np.int32)
    medium_id = np.full(n_trials, si_med, dtype=np.int32)
    alive = np.ones(n_trials, dtype=np.int8)
    flags = np.zeros(n_trials, dtype=np.uint32)
    bse_flag = np.zeros(n_trials, dtype=np.int8)
    entered_specimen = np.ones(n_trials, dtype=np.int8)
    rng_state = np.array(
        [splitmix64(np.uint64(20261130 + idx)) for idx in range(n_trials)],
        dtype=np.uint64,
    )
    step_action = np.full(n_trials, ACTION_BULK_SCATTER, dtype=np.int8)

    n_sec = 2 * n_trials
    sec_valid = np.zeros(n_sec, dtype=np.int8)
    sec_pos = np.zeros((n_sec, 3), dtype=np.float64)
    sec_dir = np.zeros((n_sec, 3), dtype=np.float64)
    sec_energy = np.zeros(n_sec, dtype=np.float64)
    sec_time_ns = np.zeros(n_sec, dtype=np.float64)
    sec_parent_id = np.zeros(n_sec, dtype=np.int64)
    sec_event_id = np.zeros(n_sec, dtype=np.int64)
    sec_event_time_ns = np.zeros(n_sec, dtype=np.float64)
    sec_pixel_ix = np.zeros(n_sec, dtype=np.int32)
    sec_pixel_iy = np.zeros(n_sec, dtype=np.int32)
    sec_generation = np.zeros(n_sec, dtype=np.int32)
    sec_species = np.zeros(n_sec, dtype=np.int32)
    sec_node_id = np.zeros(n_sec, dtype=np.int32)
    sec_medium_id = np.zeros(n_sec, dtype=np.int32)
    sec_bse_flag = np.zeros(n_sec, dtype=np.int8)
    sec_entered_specimen = np.zeros(n_sec, dtype=np.int8)
    sec_rng_seed = np.zeros(n_sec, dtype=np.uint64)

    vtx_valid = np.zeros(n_trials, dtype=np.int8)
    vtx_track_id = np.zeros(n_trials, dtype=np.int64)
    vtx_pos = np.zeros((n_trials, 3), dtype=np.float64)
    vtx_time_ns = np.zeros(n_trials, dtype=np.float64)
    vtx_process = np.zeros(n_trials, dtype=np.int32)
    vtx_vol_id = np.zeros(n_trials, dtype=np.int32)
    vtx_dE = np.zeros(n_trials, dtype=np.float64)

    edep_valid = np.zeros(n_trials, dtype=np.int8)
    edep_pos = np.zeros((n_trials, 3), dtype=np.float64)
    edep_charge_e = np.zeros(n_trials, dtype=np.float64)
    edep_energy_eV = np.zeros(n_trials, dtype=np.float64)

    node_role = np.array(
        [int(VolumeRole.VACUUM), int(VolumeRole.SPECIMEN)],
        dtype=np.int32,
    )

    kernel_phase_c_scatter_cpu(
        n_trials,
        pos,
        direction,
        energy,
        time_ns,
        track_id,
        event_id,
        event_time_ns,
        pixel_ix,
        pixel_iy,
        generation,
        species_hint,
        node_id,
        medium_id,
        alive,
        flags,
        bse_flag,
        entered_specimen,
        rng_state,
        step_action,
        sec_valid,
        sec_pos,
        sec_dir,
        sec_energy,
        sec_time_ns,
        sec_parent_id,
        sec_event_id,
        sec_event_time_ns,
        sec_pixel_ix,
        sec_pixel_iy,
        sec_generation,
        sec_species,
        sec_node_id,
        sec_medium_id,
        sec_bse_flag,
        sec_entered_specimen,
        sec_rng_seed,
        vtx_valid,
        vtx_track_id,
        vtx_pos,
        vtx_time_ns,
        vtx_process,
        vtx_vol_id,
        vtx_dE,
        edep_valid,
        edep_pos,
        edep_charge_e,
        edep_energy_eV,
        node_role,
        mats.mat_is_metal,
        mats.mat_Z_eff,
        mats.mat_fermi_eV,
        mats.mat_band_gap_eV,
        mats.mat_plasmon_eV,
        mats.mat_lo_phonon_eV,
        mats.mat_min_energy_eV,
        mats.rate_elastic,
        mats.rate_inelastic,
        mats.rate_ionization,
        mats.rate_phonon_ac,
        mats.rate_phonon_lo_em,
        mats.rate_phonon_lo_ab,
        mats.rate_polaron,
        mats.rate_brem,
        mats.rate_total,
        mats.inel_omega,
        mats.inel_cdf,
        mats.elem_count,
        mats.elem_Z,
        mats.elem_n_nm3,
        mats.shell_count,
        mats.shell_binding_eV,
        mats.shell_n_elec,
        mats.shell_elem_n_nm3,
        mats.shell_fluor_yield,
        mats.shell_xray_eV,
        mats.shell_auger_eV,
        mats.e_min_eV,
        mats.log_e_min,
        mats.inv_dlog_e,
        mats.n_energy,
        mats.n_omega,
        4,  # max_generation
        1,  # enable_auger
        1,  # enable_xray
        1,  # enable_brem
    )

    # 1. ZERO INELASTIC_IONIZATION vertices
    ion_mask = (vtx_valid == 1) & (vtx_process == PROC_INELASTIC_IONIZATION)
    assert int(np.sum(ion_mask)) == 0

    # 2. ZERO XRAY_CHAR or AUGER emissions
    valid_sec = sec_valid == 1
    assert int(np.sum(valid_sec & (sec_species == SPECIES_XRAY_CHAR))) == 0
    assert int(np.sum(valid_sec & (sec_species == SPECIES_AUGER))) == 0

    # 3. Every emitted secondary/photon strictly satisfies 0 <= E_sec <= E_in
    if np.any(valid_sec):
        emitted_e = sec_energy[valid_sec]
        assert float(np.min(emitted_e)) >= 0.0
        assert float(np.max(emitted_e)) <= e_in

    # 4. Null-scattered sub-threshold trials must preserve energy & deposit nothing
    null_mask = vtx_valid == 0
    assert int(np.sum(null_mask)) > 0  # Confirms Channel 3 was actually hit and guarded
    assert np.all(energy[null_mask] == e_in)
    assert int(np.sum(edep_valid[null_mask])) == 0

