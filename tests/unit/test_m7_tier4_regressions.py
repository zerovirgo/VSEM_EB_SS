"""M7 Phase 1 — Tier 4 unit regression tests.

Covers all genuine physical and structural fixes introduced to pass Tier 4 E2E
semiconductor SEM/EBI scenarios:
1. ``build_pvc_via_pair`` zero-overlap geometry, floating open-via isolation,
   wide-aperture upper ETD collector, and argument validation.
2. ``build_bse_comp_topo_test_wafer`` multi-material strips, topographic step,
   4-quadrant annular SSD-BSE detector, and argument validation.
3. ``FinFET`` conformal RMG gate with Si3N4 SAC cap & TiN sidewall rims and
   high-NA ``include_chamber=True`` immersion CD-SEM objective.
4. ``ChamberBuilder`` ``inlens_r_min_frac`` / ``inlens_r_max_frac`` validation.
5. ``SegmentedBSEDetector`` ``BSE_COMP`` compositional channel alias parity.
6. ``ScanConfig`` / ``make_scan_config`` centered default ``origin_nm``.
7. ``BeamOptics`` explicit ``probe_diameter_nm`` override vs full aberration PSF.
8. ``SimulationPipeline`` seed determinism and variation via ``run_gen`` / ``run_digi``.
9. Analog current-mode detector defaults (``dead_time_ns=0.0``) vs opt-in
   pulse-counting dead-time clipping on ``ETDDetector`` and ``InLensDetector``.
10. ``TransportEngine`` vacuum Lorentz world-exit handling under zero-magnitude EM fields.
11. ``ChargingSolver`` sub-voxel floating-conductor fallback across coarse Poisson grids
    (both ``sync_from_geometry`` and ``from_geometry``), out-of-domain exclusion,
    and shifted coarse-grid charge deposition & conservative-gradient field updates.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vsem_eb_ss.beam.optics import BeamConfig, BeamOptics
from vsem_eb_ss.beam.scanner import make_scan_config
from vsem_eb_ss.core.schema import (
    BeamEvent,
    DetectorSimHit,
    ParticleSpecies,
    ScanConfig,
)
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, ETDDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.fields.em_fields import ExtractorField
from vsem_eb_ss.geometry import (
    ChamberBuilder,
    FinFET,
    Navigator,
    WaferStack,
    build_bse_comp_topo_test_wafer,
    build_pvc_via_pair,
)
from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline
from vsem_eb_ss.transport.engine import TransportEngine


def _make_hit(
    hit_id: int,
    *,
    detector_id: int,
    segment_id: int = 0,
    energy_eV: float = 15.0,
    tof_ns: float = 0.0,
    ix: int = 0,
    iy: int = 0,
    species: ParticleSpecies = ParticleSpecies.SE1,
) -> DetectorSimHit:
    return DetectorSimHit(
        hit_id=hit_id,
        event_id=hit_id,
        track_id=hit_id + 1,
        detector_id=detector_id,
        segment_id=segment_id,
        entry_pos_nm=np.array([0.0, 0.0, 100.0], dtype=np.float64),
        entry_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        entry_energy_eV=energy_eV,
        deposited_energy_eV=energy_eV,
        tof_ns=tof_ns,
        pixel_ix=ix,
        pixel_iy=iy,
        species=species,
        origin_volume_id=1,
    )


class TestPVCViaPairBuilder:
    """Verify build_pvc_via_pair geometry, isolation, collector aperture, and validation."""

    def test_zero_overlaps_materials_and_electrical_roles(self) -> None:
        geo = build_pvc_via_pair(
            via_material="Cu",
            ild_material="SiO2",
            substrate_material="Si",
            via_diameter_nm=40.0,
            via_pitch_nm=120.0,
            ild_thickness_nm=150.0,
        )
        assert geo.check_overlaps() == []

        nav = Navigator(geo)
        compiled = nav.compiled

        # Grounded via at x = -60 nm extends down to z = -150 nm
        nid_gnd_top, mid_gnd_top = nav.locate_point(np.array([-60.0, 0.0, -5.0]))
        nid_gnd_bot, mid_gnd_bot = nav.locate_point(np.array([-60.0, 0.0, -140.0]))
        assert compiled.medium_map[mid_gnd_top].material.name == "Cu"
        assert compiled.medium_map[mid_gnd_bot].material.name == "Cu"
        assert bool(compiled.node_is_floating[nid_gnd_top]) is False

        # Floating open-via cap at x = +60 nm is Cu near surface and SiO2 below gap
        nid_flt_top, mid_flt_top = nav.locate_point(np.array([60.0, 0.0, -5.0]))
        _, mid_flt_gap = nav.locate_point(np.array([60.0, 0.0, -80.0]))
        assert compiled.medium_map[mid_flt_top].material.name == "Cu"
        assert bool(compiled.node_is_floating[nid_flt_top]) is True
        assert compiled.medium_map[mid_flt_gap].material.name == "SiO2"

        # Wide-aperture upper ETD collector (detector_id=0) at z = 500 nm (~46 deg acceptance)
        nid_det, mid_det = nav.locate_point(np.array([0.0, 0.0, 500.0]))
        assert bool(compiled.node_is_sensitive[nid_det]) is True
        assert int(compiled.node_detector_id[nid_det]) == 0
        assert compiled.medium_map[mid_det].is_sensitive_detector is True
        det_span_x = float(compiled.node_bbox_max[nid_det, 0] - compiled.node_bbox_min[nid_det, 0])
        det_span_y = float(compiled.node_bbox_max[nid_det, 1] - compiled.node_bbox_min[nid_det, 1])
        assert det_span_x >= 900.0
        assert det_span_y >= 900.0

    def test_optional_no_detector_and_invalid_args(self) -> None:
        geo_no_det = build_pvc_via_pair(include_upper_detector=False)
        assert geo_no_det.check_overlaps() == []
        compiled = geo_no_det.compile()
        assert not np.any(compiled.node_is_sensitive)

        with pytest.raises(ValueError, match="via_pitch_nm"):
            build_pvc_via_pair(via_diameter_nm=50.0, via_pitch_nm=50.0)
        with pytest.raises(ValueError, match="floating_bottom_gap_nm"):
            build_pvc_via_pair(ild_thickness_nm=100.0, floating_bottom_gap_nm=100.0)
        with pytest.raises(ValueError, match="positive"):
            build_pvc_via_pair(via_diameter_nm=-10.0)


class TestBSECompTopoWaferBuilder:
    """Verify build_bse_comp_topo_test_wafer strips, step, and 4-quadrant SSD-BSE."""

    def test_zero_overlaps_strips_raised_step_and_quadrants(self) -> None:
        geo = build_bse_comp_topo_test_wafer(
            materials=("SiO2", "Si", "Cu", "W"),
            strip_width_nm=80.0,
            step_height_nm=40.0,
        )
        assert geo.check_overlaps() == []

        nav = Navigator(geo)
        compiled = nav.compiled

        # Strip centers: -120 (SiO2), -40 (Si), +40 (Cu), +120 (W raised +40 nm)
        _, m0 = nav.locate_point(np.array([-120.0, 0.0, -15.0]))
        _, m1 = nav.locate_point(np.array([-40.0, 0.0, -15.0]))
        _, m2 = nav.locate_point(np.array([40.0, 0.0, -15.0]))
        _, m3_raised = nav.locate_point(np.array([120.0, 0.0, 20.0]))
        _, m0_above = nav.locate_point(np.array([-120.0, 0.0, 20.0]))
        assert compiled.medium_map[m0].material.name == "SiO2"
        assert compiled.medium_map[m1].material.name == "Si"
        assert compiled.medium_map[m2].material.name == "Cu"
        assert compiled.medium_map[m3_raised].material.name == "W"
        assert compiled.medium_map[m0_above].material.name == "Vacuum"

        # 4 sensitive BSE quadrants (detector_id=2, segment_ids 0..3)
        bse_segs = {
            int(compiled.node_segment_id[nid])
            for nid in range(compiled.n_geo_nodes)
            if compiled.node_is_sensitive[nid] and int(compiled.node_detector_id[nid]) == 2
        }
        assert bse_segs == {0, 1, 2, 3}

    def test_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="materials"):
            build_bse_comp_topo_test_wafer(materials=())
        with pytest.raises(ValueError, match="step_height_nm"):
            build_bse_comp_topo_test_wafer(step_height_nm=-5.0)
        geo_plain = build_bse_comp_topo_test_wafer(include_bse_detector=False)
        assert geo_plain.check_overlaps() == []
        assert not np.any(geo_plain.compile().node_is_sensitive)


class TestFinFETRMGAndChamber:
    """Verify FinFET conformal RMG SAC cap, TiN rims, and high-NA chamber."""

    def test_finfet_sac_cap_sidewall_rims_and_chamber_zero_overlaps(self) -> None:
        geo = FinFET(fin_width_nm=10.0, fin_height_nm=30.0, include_chamber=True).build()
        assert geo.check_overlaps() == []

        nav = Navigator(geo)
        compiled = nav.compiled

        # Subregions at y=0: Si fin, HfO2 oxide, TiN gate base & rims, Si3N4 SAC cap
        _, m_fin = nav.locate_point(np.array([0.0, 0.0, 15.0]))
        _, m_ox = nav.locate_point(np.array([0.0, 0.0, 31.0]))
        _, m_gate_base = nav.locate_point(np.array([0.0, 0.0, 42.0]))
        _, m_sac_center = nav.locate_point(np.array([0.0, 0.0, 55.0]))
        _, m_rim_left = nav.locate_point(np.array([-4.25, 0.0, 55.0]))
        _, m_rim_right = nav.locate_point(np.array([4.25, 0.0, 55.0]))
        _, m_flank_cap = nav.locate_point(np.array([-12.0, 0.0, 22.0]))

        assert compiled.medium_map[m_fin].material.name == "Si"
        assert compiled.medium_map[m_ox].material.name == "HfO2"
        assert compiled.medium_map[m_gate_base].material.name == "TiN"
        assert compiled.medium_map[m_sac_center].material.name == "Si3N4"
        assert compiled.medium_map[m_rim_left].material.name == "TiN"
        assert compiled.medium_map[m_rim_right].material.name == "TiN"
        assert compiled.medium_map[m_flank_cap].material.name == "Si3N4"

        # Sensitive detectors present: ETD (0), InLens (1), BSE (2)
        det_ids = {
            int(compiled.node_detector_id[nid])
            for nid in range(compiled.n_geo_nodes)
            if compiled.node_is_sensitive[nid]
        }
        assert det_ids == {0, 1, 2}

    def test_chamber_builder_validates_inlens_radial_fractions(self) -> None:
        with pytest.raises(ValueError, match="inlens_r_min_frac"):
            ChamberBuilder(inlens_r_min_frac=0.0, inlens_r_max_frac=0.8)
        with pytest.raises(ValueError, match="inlens_r_min_frac"):
            ChamberBuilder(inlens_r_min_frac=0.8, inlens_r_max_frac=0.5)
        with pytest.raises(ValueError, match="inlens_r_min_frac"):
            ChamberBuilder(inlens_r_min_frac=0.2, inlens_r_max_frac=1.1)


class TestBSECompAliasAndScanBeamPipeline:
    """Verify BSE_COMP alias, centered ScanConfig origin, BeamOptics PSF, and seed forwarding."""

    def test_bse_ssd_synthesizes_bse_comp_alias(self) -> None:
        det = SegmentedBSEDetector(
            BSESSDConfig(n_quadrants=4, n_rings=1, temperature_K=0.0, dark_current_pA=0.0)
        )
        sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=100.0)
        hits = [
            _make_hit(k, detector_id=2, segment_id=k % 4, energy_eV=6000.0, ix=k % 2, iy=(k // 2) % 2, species=ParticleSpecies.BSE)
            for k in range(16)
        ]
        seg_digis = det.digitize_segments(hits, sc, rng=np.random.default_rng(7))
        channels = det.synthesize_channels(seg_digis)
        assert "BSE_COMP" in channels
        assert np.array_equal(channels["BSE_COMP"], channels["BSE_A_plus_B"])
        assert np.array_equal(channels["BSE_COMP"], channels["BSE_SUM"])

    def test_scan_config_default_origin_and_pipeline_centering(self) -> None:
        sc_default = ScanConfig(nx=24, ny=8, pixel_size_nm=10.0, dwell_time_ns=25.0)
        assert sc_default.origin_nm == (0.0, 0.0)
        assert getattr(sc_default, "_origin_defaulted", False) is True

        sc_helper = make_scan_config(nx=60, ny=4, pixel_size_nm=0.5, dwell_time_ns=25.0)
        assert sc_helper.origin_nm == (0.0, 0.0)
        assert getattr(sc_helper, "_origin_defaulted", False) is True

        sc_explicit = make_scan_config(
            nx=10, ny=10, pixel_size_nm=2.0, dwell_time_ns=50.0, origin_nm=(5.0, -3.0)
        )
        assert sc_explicit.origin_nm == (5.0, -3.0)
        assert getattr(sc_explicit, "_origin_defaulted", False) is False

        # SimulationPipeline.run_gen auto-centers defaulted scans onto specimen (0, 0)
        geo = WaferStack(layers=[("Si", 50.0)], width_nm=300.0, world_margin_nm=80.0).build()
        pipe = SimulationPipeline()
        evs_centered = pipe.run_gen(
            PipelineConfig(
                geometry=geo,
                beam_config=BeamConfig(energy_eV=1000.0, beam_current_pA=100.0, probe_diameter_nm=0.0),
                scan_config=sc_default,
                detectors=[ETDDetector()],
                seed=7,
            )
        )
        xs = np.array([e.pos_nm[0] for e in evs_centered])
        assert xs.min() < -50.0 and xs.max() > 50.0

        # Explicit origin_nm is preserved without auto-centering
        evs_explicit = pipe.run_gen(
            PipelineConfig(
                geometry=geo,
                beam_config=BeamConfig(energy_eV=1000.0, beam_current_pA=100.0, probe_diameter_nm=0.0),
                scan_config=sc_explicit,
                detectors=[ETDDetector()],
                seed=7,
            )
        )
        xs_exp = np.array([e.pos_nm[0] for e in evs_explicit])
        assert xs_exp.min() >= 5.0 - 1e-6

    def test_beam_optics_explicit_probe_diameter_overrides_default_aberrations(self) -> None:
        opt = BeamOptics(BeamConfig(energy_eV=800.0, probe_diameter_nm=1.0))
        psf = opt.psf_breakdown()
        assert psf.d_g_nm == pytest.approx(1.0)
        assert psf.d_d_nm == 0.0
        assert psf.d_s_nm == 0.0
        assert psf.d_c_nm == 0.0
        assert psf.d_tot_nm == pytest.approx(1.0)

        # Defocus & astigmatism still contribute in quadrature on top of explicit probe_diameter_nm
        opt_def = BeamOptics(
            BeamConfig(energy_eV=800.0, probe_diameter_nm=1.0, defocus_nm=50.0, convergence_angle_rad=0.01)
        )
        assert opt_def.psf_diameter_nm() == pytest.approx(math.hypot(1.0, 1.0))

        # Full aberration mode when probe_diameter_nm is None
        opt_full = BeamOptics(BeamConfig(energy_eV=800.0))
        assert opt_full.psf_breakdown().d_d_nm > 0.0

    def test_pipeline_seed_determinism_and_variation(self) -> None:
        geo = WaferStack(layers=[("Si", 60.0)], width_nm=100.0, world_margin_nm=80.0).build()
        sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=20.0, beam_current_pA=20.0)
        beam = BeamConfig(energy_eV=1000.0, beam_current_pA=20.0, probe_diameter_nm=1.0)

        pipe = SimulationPipeline()
        out_a1 = pipe.run_all(
            PipelineConfig(geometry=geo, beam_config=beam, scan_config=sc, detectors=[ETDDetector()], seed=1234)
        )
        out_a2 = pipe.run_all(
            PipelineConfig(geometry=geo, beam_config=beam, scan_config=sc, detectors=[ETDDetector()], seed=1234)
        )
        out_b = pipe.run_all(
            PipelineConfig(geometry=geo, beam_config=beam, scan_config=sc, detectors=[ETDDetector()], seed=5678)
        )

        assert len(out_a1.sim_result.tracks) == len(out_a2.sim_result.tracks)
        assert np.allclose(
            [t.exit_energy_eV for t in out_a1.sim_result.tracks],
            [t.exit_energy_eV for t in out_a2.sim_result.tracks],
        )
        e_a = [t.exit_energy_eV for t in out_a1.sim_result.tracks]
        e_b = [t.exit_energy_eV for t in out_b.sim_result.tracks]
        assert e_a != e_b


class TestDetectorAnalogDefaultsAndVacuumFastPath:
    """Verify analog current-mode defaults, opt-in dead time, conservative E-field, and charging ILD."""

    def test_etd_and_inlens_default_analog_mode_and_opt_in_dead_time(self) -> None:
        assert ETDConfig().dead_time_ns == 0.0
        assert InLensConfig().dead_time_ns == 0.0

        sc = ScanConfig(nx=2, ny=1, pixel_size_nm=5.0, dwell_time_ns=25.0)
        etd_hits = [
            _make_hit(k, detector_id=0, energy_eV=15.0, tof_ns=k * 1.0, ix=0, iy=0, species=ParticleSpecies.SE1)
            for k in range(20)
        ]
        inlens_hits = [
            _make_hit(k, detector_id=1, energy_eV=15.0, tof_ns=k * 1.0, ix=0, iy=0, species=ParticleSpecies.SE1)
            for k in range(20)
        ]

        # Default analog current mode preserves all dense 40 MHz EBI arrivals (0 dead-time loss)
        etd_analog = ETDDetector(ETDConfig(grid_bias_V=400.0, temperature_K=0.0))
        d_etd_analog = etd_analog.digitize(etd_hits, sc, rng=np.random.default_rng(11))
        assert d_etd_analog.dead_time_lost_hits == 0
        assert int(d_etd_analog.n_hits[0, 0]) >= 18

        il_analog = InLensDetector(
            InLensConfig(se1_collection_efficiency=1.0, temperature_K=0.0)
        )
        d_il_analog = il_analog.digitize(inlens_hits, sc, rng=np.random.default_rng(11))
        assert d_il_analog.dead_time_lost_hits == 0
        assert int(d_il_analog.n_hits[0, 0]) == 20

        # Opt-in pulse-counting dead time clips dense bursts cleanly
        etd_pulse = ETDDetector(ETDConfig(grid_bias_V=400.0, dead_time_ns=10.0, temperature_K=0.0))
        d_etd_pulse = etd_pulse.digitize(etd_hits, sc, rng=np.random.default_rng(11))
        assert d_etd_pulse.dead_time_lost_hits > 10
        assert int(d_etd_pulse.n_hits[0, 0]) <= 3

        il_pulse = InLensDetector(
            InLensConfig(se1_collection_efficiency=1.0, dead_time_ns=5.0, temperature_K=0.0)
        )
        d_il_pulse = il_pulse.digitize(inlens_hits, sc, rng=np.random.default_rng(11))
        assert d_il_pulse.dead_time_lost_hits >= 15
        assert int(d_il_pulse.n_hits[0, 0]) <= 5

    def test_grid_potential_efield_exact_conservative_gradient_at_surface_peak(self) -> None:
        from vsem_eb_ss.fields.em_fields import GridPotentialEField

        # Potential peaks at iz=2 (z=0): [0, 2, 6, 3, 0] with dz=10 nm
        phi = np.zeros((3, 3, 5), dtype=np.float64)
        for iz, val in enumerate((0.0, 2.0, 6.0, 3.0, 0.0)):
            phi[:, :, iz] = val
        field = GridPotentialEField(
            origin_nm=(-10.0, -10.0, -20.0),
            spacing_nm=(10.0, 10.0, 10.0),
            potential_V=phi,
            outside_mode="zero",
            conservative_gradient=True,
        )
        # Just above surface peak (z = +0.1 nm, inside cell [iz=2, iz=3]):
        # exact -d(phi)/dz = -(3 - 6) / 10 = +0.30 V/nm (no central-difference smearing)
        e_vec, _ = field.evaluate(np.array([0.0, 0.0, 0.1]))
        assert e_vec[2] == pytest.approx(0.30, rel=1e-12)

        # Conservative line integral along z in [0, 20] equals phi(0) - phi(20) = 6.0 V
        zs = np.linspace(0.0, 20.0, 2001)
        pts = np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs])
        e_batch, _ = field.evaluate_batch(pts)
        integral_v = float(np.trapezoid(e_batch[:, 2], zs))
        assert integral_v == pytest.approx(6.0, rel=1e-3)

    def test_charging_solver_preserves_non_charging_insulator_as_dielectric(self) -> None:
        from vsem_eb_ss.charging.poisson import ChargingSolver

        geo = build_pvc_via_pair(
            via_material="Cu", ild_material="SiO2", substrate_material="Si",
            via_diameter_nm=40.0, via_pitch_nm=120.0, ild_thickness_nm=150.0,
        )
        nav = Navigator(geo)
        solver = ChargingSolver(
            grid_shape=(20, 12, 16),
            domain_min_nm=(-140.0, -60.0, -160.0),
            domain_max_nm=(140.0, 60.0, 80.0),
        )
        solver.sync_from_geometry(nav.compiled, nav)

        # ILD point at (0, 0, -50 nm) must be dielectric (eps_r=3.9, NOT Dirichlet) and ignore deposition
        idx_ild = solver.grid.pos_to_index(np.array([0.0, 0.0, -50.0]))
        assert idx_ild is not None
        assert bool(solver.poisson_solver.dirichlet_mask[idx_ild]) is False
        assert solver.poisson_solver.eps_r[idx_ild] == pytest.approx(3.9, rel=1e-3)
        solver.deposit_charge(np.array([0.0, 0.0, -50.0]), charge_e=-50.0, energy_dep_eV=100.0)
        assert float(solver.transport_model.net_charge_density_e_nm3()[idx_ild]) == 0.0

        # Floating via at (+60, 0, -5 nm) still accumulates charge and rises cleanly in potential
        solver.deposit_charge(np.array([60.0, 0.0, -5.0]), charge_e=+100.0, energy_dep_eV=100.0)
        solver.update_fields(dt_ns=1.0)
        flt_pots = solver.get_floating_potentials()
        assert len(flt_pots) == 1
        assert next(iter(flt_pots.values())) > 2.0

    def test_vacuum_lorentz_zero_field_fast_path_exits_world_cleanly(self) -> None:
        geo = WaferStack(layers=[("Si", 50.0)], width_nm=80.0, world_margin_nm=60.0).build()
        # Upward electron escaping in a zero-magnitude ExtractorField exercises vacuum fast path
        zero_field = ExtractorField(E_ext_V_nm=0.0, z_min_nm=0.0, z_max_nm=50.0)
        ev = BeamEvent(
            event_id=0,
            pixel_ix=0,
            pixel_iy=0,
            scan_time_ns=0.0,
            pos_nm=np.array([0.0, 0.0, 20.0], dtype=np.float64),
            dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            energy_eV=100.0,
            beam_current_pA=10.0,
            dwell_time_ns=10.0,
        )
        res = TransportEngine(seed=7).run(geo, [ev], em_field=zero_field, backend="cpu")
        assert len(res.tracks) == 1
        assert res.tracks[0].exit_energy_eV == pytest.approx(100.0, rel=1e-6)
        assert res.tracks[0].path_length_nm > 10.0


class TestCoarseGridFloatingConductorFallback:
    """Verify sub-voxel floating-conductor capture across shifted coarse Poisson grids."""

    def test_28_coarse_z_grids_never_miss_floating_via_and_exclude_out_of_domain(self) -> None:
        from vsem_eb_ss.charging.poisson import ChargingSolver

        geo = build_pvc_via_pair(
            via_material="Cu",
            ild_material="SiO2",
            substrate_material="Si",
            via_diameter_nm=40.0,
            via_pitch_nm=120.0,
            ild_thickness_nm=150.0,
        )
        nav = Navigator(geo)

        missed_sync: list[tuple[float, int]] = []
        missed_from: list[tuple[float, int]] = []
        for z_min in (-175.0, -170.0, -165.0, -160.0, -155.0, -150.0, -145.0):
            for nz in (12, 14, 16, 18):
                solver_sync = ChargingSolver(
                    grid_shape=(20, 12, nz),
                    domain_min_nm=(-140.0, -60.0, z_min),
                    domain_max_nm=(140.0, 60.0, 80.0),
                )
                solver_sync.sync_from_geometry(nav.compiled, nav)
                if len(solver_sync.poisson_solver._floating_id_to_dof) == 0:
                    missed_sync.append((z_min, nz))
                assert solver_sync.as_charging_field().conservative_gradient is True

                # Repeated sync_from_geometry must remain idempotent
                flt_mask_before = (solver_sync.poisson_solver.floating_id_grid > 0).copy()
                nc_mask_before = solver_sync._non_charging_mask.copy()
                solver_sync.sync_from_geometry(nav.compiled, nav)
                assert np.array_equal(
                    flt_mask_before, solver_sync.poisson_solver.floating_id_grid > 0
                )
                assert np.array_equal(nc_mask_before, solver_sync._non_charging_mask)

                solver_from = ChargingSolver.from_geometry(geo, grid=solver_sync.grid)
                if len(solver_from.poisson_solver._floating_id_to_dof) == 0:
                    missed_from.append((z_min, nz))
                assert solver_from.as_charging_field().conservative_gradient is True

        assert missed_sync == []
        assert missed_from == []

        # Verify zero below-via ILD leakage, zero lateral ILD leakage, and exact 50.0 e
        # in-via conservation across all 28 coarse grids (upper/lower fallback + cell-center)
        below_via_leaks: list[tuple[float, int, float]] = []
        side_ild_leaks: list[tuple[float, int, float]] = []
        in_via_conservation_fail: list[tuple[float, int, float]] = []
        for z_min in (-175.0, -170.0, -165.0, -160.0, -155.0, -150.0, -145.0):
            for nz in (12, 14, 16, 18):
                solver = ChargingSolver(
                    grid_shape=(20, 12, nz),
                    domain_min_nm=(-140.0, -60.0, z_min),
                    domain_max_nm=(140.0, 60.0, 80.0),
                )
                solver.sync_from_geometry(nav.compiled, nav)
                fid = next(iter(solver.poisson_solver._floating_id_to_dof))

                solver.deposit_charge(np.array([60.0, 0.0, -15.0]), charge_e=-30.0)
                if abs(solver.floating_charges_e[fid]) > 0.0:
                    below_via_leaks.append((z_min, nz, solver.floating_charges_e[fid]))
                solver.floating_charges_e[fid] = 0.0

                solver.deposit_charge(np.array([39.0, 0.0, -2.0]), charge_e=-40.0)
                solver.deposit_charge(np.array([39.0, 5.0, -2.0]), charge_e=-30.0)
                if abs(solver.floating_charges_e[fid]) > 0.0:
                    side_ild_leaks.append((z_min, nz, solver.floating_charges_e[fid]))
                solver.floating_charges_e[fid] = 0.0

                for z_via in (-0.5, -2.0, -5.0, -8.0, -9.5):
                    solver.deposit_charge(np.array([60.0, 0.0, z_via]), charge_e=+10.0)
                if abs(solver.floating_charges_e[fid] - 50.0) > 1.0e-9:
                    in_via_conservation_fail.append((z_min, nz, solver.floating_charges_e[fid]))

        assert below_via_leaks == []
        assert side_ild_leaks == []
        assert in_via_conservation_fail == []

        # Floating via at x in [40, 80] is strictly outside domain x in [-140, 20] -> must NOT be mapped
        solver_out_sync = ChargingSolver(
            grid_shape=(16, 12, 16),
            domain_min_nm=(-140.0, -60.0, -150.0),
            domain_max_nm=(20.0, 60.0, 80.0),
        )
        solver_out_sync.sync_from_geometry(nav.compiled, nav)
        assert len(solver_out_sync.poisson_solver._floating_id_to_dof) == 0
        assert solver_out_sync.as_charging_field().conservative_gradient is False

        solver_out_from = ChargingSolver.from_geometry(geo, grid=solver_out_sync.grid)
        assert len(solver_out_from.poisson_solver._floating_id_to_dof) == 0
        assert solver_out_from.as_charging_field().conservative_gradient is False

    def test_shifted_coarse_grid_deposit_charge_and_update_fields_charge_floating_via(self) -> None:
        from vsem_eb_ss.charging.poisson import ChargingSolver

        geo = build_pvc_via_pair(
            via_material="Cu",
            ild_material="SiO2",
            substrate_material="Si",
            via_diameter_nm=40.0,
            via_pitch_nm=120.0,
            ild_thickness_nm=150.0,
        )
        nav = Navigator(geo)

        # On z_min=-150, nz=16 (dz=14.375 nm), voxel centers z[9]=-13.44 and z[10]=+0.94 straddle [-10, 0]
        solver = ChargingSolver(
            grid_shape=(20, 12, 16),
            domain_min_nm=(-140.0, -60.0, -150.0),
            domain_max_nm=(140.0, 60.0, 80.0),
        )
        solver.sync_from_geometry(nav.compiled, nav)
        assert solver.as_charging_field().conservative_gradient is True

        # Non-charging ILD outside via footprint still rejects charge deposition
        idx_ild = solver.grid.pos_to_index(np.array([0.0, 0.0, -50.0]))
        assert idx_ild is not None
        assert bool(solver.poisson_solver.dirichlet_mask[idx_ild]) is False
        solver.deposit_charge(np.array([0.0, 0.0, -50.0]), charge_e=-40.0, energy_dep_eV=40.0)
        assert float(solver.transport_model.net_charge_density_e_nm3()[idx_ild]) == 0.0

        # Grounded via near surface (-60, 0, -2.0) maps to vacuum-centered iz=10 (+0.94 nm)
        # and must route to grounded solid below instead of trapping charge in vacuum
        idx_gnd_surf = solver.grid.pos_to_index(np.array([-60.0, 0.0, -2.0]))
        assert idx_gnd_surf is not None
        solver.deposit_charge(np.array([-60.0, 0.0, -2.0]), charge_e=+60.0, energy_dep_eV=60.0)
        assert float(solver.transport_model.net_charge_density_e_nm3()[idx_gnd_surf]) == 0.0

        # ILD directly beneath the 10 nm floating via (60, 0, -15.0) must not pollute floating charge
        solver.deposit_charge(np.array([60.0, 0.0, -15.0]), charge_e=-30.0, energy_dep_eV=30.0)

        # Deposit across both sub-voxel z-intervals of [-10, 0]: [-10, -6.25] and [-6.25, 0]
        solver.deposit_charge(np.array([60.0, 0.0, -2.0]), charge_e=+50.0, energy_dep_eV=50.0)
        solver.deposit_charge(np.array([60.0, 0.0, -8.0]), charge_e=+50.0, energy_dep_eV=50.0)
        solver.update_fields(dt_ns=1.0)

        flt_pots = solver.get_floating_potentials()
        assert len(flt_pots) == 1
        fid, v_flt = next(iter(flt_pots.items()))
        assert solver.floating_charges_e[fid] == pytest.approx(100.0, rel=1e-9)
        assert v_flt > 1.0
        assert solver.as_charging_field().conservative_gradient is True

    def test_geometry_authoritative_deposition_isolates_dielectric_vacuum_dirichlet_and_avc(
        self,
    ) -> None:
        from vsem_eb_ss.charging.poisson import ChargingSolver, Grid3D, PoissonSolver3D
        from vsem_eb_ss.charging.transport import ChargeTransportModel
        from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, translation_matrix
        from vsem_eb_ss.materials import VACUUM, GeoMedium, get_material

        # 1. Charging SiO2 adjacent to thin floating Box (x in [35, 65], z in [-8, 0]) on dz=14 nm grid
        gm_chg = GeoManager("charging_adj_floating")
        med_vac = GeoMedium("Vac", VACUUM)
        med_sio2_chg = GeoMedium("SiO2_chg", get_material("SiO2"), charging_enabled=True)
        med_cu_flt = GeoMedium(
            "Cu_flt", get_material("Cu"), is_floating_conductor=True, charging_enabled=False
        )
        med_cu_gnd = GeoMedium(
            "Cu_gnd",
            get_material("Cu"),
            is_floating_conductor=False,
            bias_voltage_V=0.0,
            charging_enabled=False,
        )
        world = GeoVolume("World", Box(400.0, 200.0, 300.0), med_vac)
        ild = GeoVolume("ILD", Box(360.0, 160.0, 100.0), med_sio2_chg)
        flt_b = GeoVolume("Flt_B", Box(30.0, 30.0, 8.0), med_cu_flt)
        ild.add_node(flt_b, 1, translation_matrix(50.0, 0.0, 46.0))
        world.add_node(ild, 1, translation_matrix(0.0, 0.0, -50.0))
        gm_chg.set_top_volume(world)
        gm_chg.close_geometry()
        nav_chg = Navigator(gm_chg)

        solver_chg = ChargingSolver(
            grid_shape=(20, 10, 10),
            domain_min_nm=(-120.0, -50.0, -90.0),
            domain_max_nm=(120.0, 50.0, 50.0),
        )
        solver_chg.sync_from_geometry(nav_chg.compiled, nav_chg)
        fid_b = next(iter(solver_chg.poisson_solver._floating_id_to_dof))

        # -50 e in charging SiO2 2 nm outside Flt_B stays 100% in dielectric, 0.0 in Flt_B
        solver_chg.deposit_charge(np.array([33.0, 0.0, -2.0]), charge_e=-50.0)
        total_diel_q = float(
            np.sum(solver_chg.transport_model.net_charge_density_e_nm3())
            * solver_chg.grid.cell_volume_nm3
        )
        assert solver_chg.floating_charges_e[fid_b] == 0.0
        assert total_diel_q == pytest.approx(-50.0, abs=1e-9)

        # True vacuum point (-100, 0, +2) deposits 0.0
        solver_chg.deposit_charge(np.array([-100.0, 0.0, 2.0]), charge_e=-50.0)
        total_diel_q_after_vac = float(
            np.sum(solver_chg.transport_model.net_charge_density_e_nm3())
            * solver_chg.grid.cell_volume_nm3
        )
        assert total_diel_q_after_vac == pytest.approx(-50.0, abs=1e-9)

        # set_conductor_voltage(fid_b, 5.0) stops subsequent floating charge accumulation
        solver_chg.set_conductor_voltage(fid_b, 5.0)
        assert fid_b not in solver_chg.poisson_solver._floating_id_to_dof
        solver_chg.deposit_charge(np.array([50.0, 0.0, -2.0]), charge_e=+25.0)
        assert solver_chg.floating_charges_e[fid_b] == 0.0

        # 2. Adjacent grounded Dirichlet conductor below thin floating conductor sharing a coarse voxel
        gm_stack = GeoManager("gnd_below_thin_flt")
        w_stack = GeoVolume("World", Box(400.0, 200.0, 300.0), med_vac)
        ild_nc = GeoVolume(
            "ILD",
            Box(360.0, 160.0, 100.0),
            GeoMedium("SiO2_nc", get_material("SiO2"), charging_enabled=False),
        )
        flt_thin = GeoVolume("Flt_Thin", Box(30.0, 30.0, 5.0), med_cu_flt)  # z in [-5, 0]
        gnd_below = GeoVolume("Gnd_Below", Box(30.0, 30.0, 8.0), med_cu_gnd)  # z in [-15, -7]
        ild_nc.add_node(flt_thin, 1, translation_matrix(50.0, 0.0, 47.5))
        ild_nc.add_node(gnd_below, 1, translation_matrix(50.0, 0.0, 39.0))
        w_stack.add_node(ild_nc, 1, translation_matrix(0.0, 0.0, -50.0))
        gm_stack.set_top_volume(w_stack)
        gm_stack.close_geometry()
        nav_stack = Navigator(gm_stack)

        # iz=6 spans [-13, +1] (center -6 in the 2 nm ILD gap) so Flt_Thin & Gnd_Below share iz=6
        solver_stack = ChargingSolver(
            grid_shape=(20, 10, 10),
            domain_min_nm=(-120.0, -50.0, -97.0),
            domain_max_nm=(120.0, 50.0, 43.0),
        )
        solver_stack.sync_from_geometry(nav_stack.compiled, nav_stack)
        fid_thin = next(iter(solver_stack.poisson_solver._floating_id_to_dof))
        idx_flt = solver_stack.grid.pos_to_index(np.array([50.0, 0.0, -2.5]))
        idx_gnd = solver_stack.grid.pos_to_index(np.array([50.0, 0.0, -10.0]))
        assert idx_flt is not None and idx_flt == idx_gnd
        assert int(solver_stack.poisson_solver.floating_id_grid[idx_gnd]) == fid_thin

        solver_stack.deposit_charge(np.array([50.0, 0.0, -2.5]), charge_e=+100.0)
        solver_stack.deposit_charge(np.array([50.0, 0.0, -10.0]), charge_e=-50.0)
        assert solver_stack.floating_charges_e[fid_thin] == pytest.approx(100.0, abs=1e-9)

        # 3. Direct 3-arg ChargingSolver(grid, ps, tm) without geometry preserves vacuum deposition
        grid_raw = Grid3D(
            origin_nm=(-45.0, -45.0, -45.0), spacing_nm=(10.0, 10.0, 10.0), shape=(10, 10, 10)
        )
        ps_raw = PoissonSolver3D(grid=grid_raw, eps_r=np.ones((10, 10, 10), dtype=np.float64))
        tm_raw = ChargeTransportModel(
            grid=grid_raw,
            material_id_grid=np.zeros((10, 10, 10), dtype=np.int32),
            material_map={0: VACUUM},
        )
        solver_raw = ChargingSolver(grid=grid_raw, poisson_solver=ps_raw, transport_model=tm_raw)
        solver_raw.deposit_charge(np.array([1.0, 1.0, 1.0]), charge_e=+20.0)
        assert float(np.sum(np.abs(solver_raw.transport_model.net_charge_density_e_nm3()))) > 0.0


