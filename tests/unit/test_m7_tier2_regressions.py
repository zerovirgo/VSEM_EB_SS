"""Focused unit regression tests for Milestone M7 Tier 2 hardening fixes."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vsem_eb_ss.acc.controller import ACCConfig, ACCController
from vsem_eb_ss.charging.poisson import Grid3D, PoissonSolver3D
from vsem_eb_ss.charging.transport import (
    ChargeTransportModel,
    compute_dose_rate_Gy_s,
    fowler_nordheim_current_A_m2,
    poole_frenkel_factor,
    srh_trap_detrap_step,
)
from vsem_eb_ss.charging.voltage_contrast import ChargingSolver
from vsem_eb_ss.core.schema import DetectorSimHit, ParticleSpecies, ScanConfig
from vsem_eb_ss.detectors.base import quantize_adc_16bit
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, ETDDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.geometry.semiconductor import FinFET
from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
from vsem_eb_ss.materials.library import VACUUM, get_material
from vsem_eb_ss.materials.material import GeoMaterial, MaterialCategory
from vsem_eb_ss.pipeline.io import _PARQUET_AUX_FILE_KEY, load_parquet, load_root, save_root
from vsem_eb_ss.transport import (
    SimResult,
    surface_barrier_transmission,
)
from vsem_eb_ss.transport import (
    quantum_barrier_transmission as transport_qbt,
)
from vsem_eb_ss.transport.kernels_cpu import quantum_barrier_transmission


class TestMaterialsCrossSectionValidation:
    """Verify strict energy/temperature validation and GeoMaterial Z/A aliases."""

    def test_imfp_and_sampling_reject_nonpositive_or_nonfinite_inputs(self) -> None:
        si = get_material("Si")
        cs_si = MaterialCrossSections(si)
        cs_vac = MaterialCrossSections(VACUUM)
        rng = np.random.default_rng(42)

        for cs in (cs_si, cs_vac):
            for bad_e in (-10.0, 0.0, float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValueError, match="energy_eV"):
                    cs.total_imfp_nm(bad_e, 300.0)
                with pytest.raises(ValueError, match="energy_eV"):
                    cs.sample_scattering(bad_e, 300.0, rng)

            for bad_t in (-5.0, 0.0, float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValueError, match="temperature_K"):
                    cs.total_imfp_nm(100.0, bad_t)
                with pytest.raises(ValueError, match="temperature_K"):
                    cs.sample_scattering(100.0, bad_t, rng)

        # Small positive energy and cryogenic positive temperature must remain valid
        assert cs_si.total_imfp_nm(0.05, 1.0) > 0.0
        assert math.isinf(cs_vac.total_imfp_nm(100.0, 300.0))

    def test_geomaterial_z_a_aliases_and_density_validation(self) -> None:
        mat = GeoMaterial(name="custom_si", density_g_cm3=2.33, Z=14, A=28.085)
        assert mat.Z_eff == pytest.approx(14.0)
        assert mat.A_eff == pytest.approx(28.085)
        d = mat.to_dict()
        assert "Z" not in d and "A" not in d
        assert d["Z_eff"] == pytest.approx(14.0)
        assert d["A_eff"] == pytest.approx(28.085)

        reloaded = GeoMaterial.from_dict(
            {"name": "from_za", "density_g_cm3": 2.33, "Z": 14, "A": 28.085}
        )
        assert reloaded.Z_eff == pytest.approx(14.0)
        assert reloaded.A_eff == pytest.approx(28.085)

        for bad_rho in (0.0, -2.33, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                GeoMaterial(name="bad_mat", density_g_cm3=bad_rho, Z=14, A=28.085)

        # VACUUM carve-out must remain intact
        vac = GeoMaterial(
            name="vac_test",
            category=MaterialCategory.VACUUM,
            density_g_cm3=0.0,
            Z=0.0,
            A=0.0,
        )
        assert vac.density_g_cm3 == 0.0


class TestFinFETPitchValidation:
    """Verify FinFET fin_pitch_nm validation without altering default geometry."""

    def test_fin_pitch_nm_rejects_invalid_and_allows_valid(self) -> None:
        with pytest.raises(ValueError, match="fin_pitch_nm"):
            FinFET(fin_width_nm=100.0, fin_pitch_nm=40.0, fin_height_nm=30.0)
        with pytest.raises(ValueError, match="fin_pitch_nm"):
            FinFET(fin_width_nm=40.0, fin_pitch_nm=40.0, fin_height_nm=30.0)
        with pytest.raises(ValueError, match="fin_pitch_nm"):
            FinFET(fin_width_nm=8.0, fin_pitch_nm=-10.0)
        with pytest.raises(ValueError, match="fin_pitch_nm"):
            FinFET(fin_width_nm=8.0, fin_pitch_nm=float("nan"))

        valid = FinFET(fin_width_nm=8.0, fin_pitch_nm=30.0)
        mgr = valid.build()
        assert mgr.check_overlaps() == []


class TestChargingTransportAndBreakdown:
    """Verify trap_depth_eV cryo guard and standalone ChargingSolver breakdown clamping."""

    def test_trap_depth_override_at_77k_and_underflow_guard(self) -> None:
        sio2 = get_material("SiO2")
        ctm_2eV = ChargeTransportModel(material=sio2, trap_depth_eV=2.0)
        rate_77 = ctm_2eV.srh_detrapping_rate_s(temperature_K=77.0)
        assert math.isfinite(rate_77)
        assert rate_77 >= 0.0

        # Deep trap triggers x > 700 underflow guard cleanly -> exact 0.0
        ctm_deep = ChargeTransportModel(material=sio2, trap_depth_eV=10.0)
        assert ctm_deep.srh_detrapping_rate_s(temperature_K=77.0) == 0.0

        # Shallower trap detraps strictly faster than deeper trap at 300 K
        ctm_shallow = ChargeTransportModel(material=sio2, trap_depth_eV=0.5)
        assert ctm_shallow.srh_detrapping_rate_s(300.0) > ctm_2eV.srh_detrapping_rate_s(300.0)

        with pytest.raises(ValueError, match="trap_depth_eV"):
            ChargeTransportModel(material=sio2, trap_depth_eV=-0.5)
        with pytest.raises(ValueError, match="temperature_K"):
            ctm_2eV.srh_detrapping_rate_s(temperature_K=0.0)

    def test_standalone_charging_solver_breakdown_field_clamp(self) -> None:
        solver = ChargingSolver(
            grid_shape=(12, 12, 12),
            domain_min_nm=(-12.0, -12.0, -12.0),
            domain_max_nm=(12.0, 12.0, 12.0),
            breakdown_field_V_nm=0.5,
        )
        solver.deposit_charge(
            np.array([0.0, 0.0, 0.0]),
            charge_e=-1.0e6,
            energy_dep_eV=1.0e8,
            dt_ns=1.0,
        )
        phi = solver.update_fields(dt_ns=1.0, temperature_K=300.0)
        assert np.all(np.isfinite(phi))
        gx, gy, gz = np.gradient(phi, 2.0)
        e_mag = np.sqrt(gx * gx + gy * gy + gz * gz)
        assert float(np.max(e_mag)) <= 0.6

        with pytest.raises(ValueError, match="breakdown_field_V_nm"):
            ChargingSolver(
                grid_shape=(6, 6, 6),
                domain_min_nm=(-6.0, -6.0, -6.0),
                domain_max_nm=(6.0, 6.0, 6.0),
                breakdown_field_V_nm=-0.1,
            )


class TestACCControllerValidation:
    """Verify ACCController symmetric bound kwargs, flood_energy_eV, and NaN rejection."""

    def test_acc_bounds_and_invalid_inputs(self) -> None:
        acc = ACCController(
            mode="pid",
            setpoint_V=0.0,
            max_E_ext_V_nm=0.05,
            max_V_ret_V=50.0,
        )
        assert acc.config.E_ext_min_V_nm == pytest.approx(-0.05)
        assert acc.config.E_ext_max_V_nm == pytest.approx(0.05)
        assert acc.config.V_ret_min_V == pytest.approx(-50.0)
        assert acc.config.V_ret_max_V == pytest.approx(50.0)

        for v_surf in (-1.0e4, 1.0e4):
            act = acc.step_phase(time_ns=10.0, current_surface_potential_V=v_surf)
            assert -0.05 <= act.E_ext_V_nm <= 0.05
            assert -50.0 <= act.V_ret_V <= 50.0

        acc_flood = ACCController(mode="flood", flood_energy_eV=35.0)
        assert acc_flood.config.electron_flood_energy_eV == pytest.approx(35.0)
        assert acc_flood.config.ion_flood_energy_eV == pytest.approx(35.0)

        with pytest.raises(ValueError, match="target_surface_potential_V"):
            ACCController(mode="pid", setpoint_V=float("nan"))
        with pytest.raises(ValueError, match="target_surface_potential_V"):
            ACCConfig(target_surface_potential_V=float("inf"))
        with pytest.raises(ValueError, match="flood_energy_eV"):
            ACCController(mode="flood", flood_energy_eV=-10.0)
        with pytest.raises(ValueError, match="flood_energy_eV"):
            ACCController(mode="flood", flood_energy_eV=0.0)
        with pytest.raises(ValueError, match="max_E_ext_V_nm"):
            ACCController(mode="pid", max_E_ext_V_nm=-0.01)


class TestQuantumBarrierTransmission:
    """Verify quantum_barrier_transmission export and physical limits."""

    def test_barrier_limits_and_consistency(self) -> None:
        assert transport_qbt is quantum_barrier_transmission
        # Sub-barrier and grazing total internal reflection
        assert quantum_barrier_transmission(2.0, 1.0, 4.5) == 0.0
        assert quantum_barrier_transmission(10.0, 0.2, 4.5) == 0.0
        # Non-positive energy or inward direction
        assert quantum_barrier_transmission(0.0, 1.0, 4.5) == 0.0
        assert quantum_barrier_transmission(-5.0, 1.0, 4.5) == 0.0
        assert quantum_barrier_transmission(20.0, -0.5, 4.5) == 0.0
        # Above barrier matches surface_barrier_transmission(E * cos^2, U_0)
        t_val = quantum_barrier_transmission(20.0, 0.8, 4.5)
        expected = surface_barrier_transmission(20.0 * 0.64, 4.5)
        assert 0.0 < t_val <= 1.0
        assert t_val == pytest.approx(expected, rel=1e-12)


class TestDetectorsHardeningAndADC:
    """Verify dark_current_nA, thermal_noise_enabled, grid_bias_V bounds, and unipolar ADC."""

    def test_quantize_adc_flag_underflow_modes(self) -> None:
        arr = np.array([-0.5, -1e-5, 0.0, 5.0, 10.0, 12.5])
        counts_default, sat_default = quantize_adc_16bit(arr, 0.0, 10.0)
        assert sat_default.tolist() == [True, True, False, False, True, True]
        assert counts_default[0] == 0 and counts_default[-1] == 65535

        counts_unipolar, sat_unipolar = quantize_adc_16bit(
            arr, 0.0, 10.0, flag_underflow=False
        )
        assert sat_unipolar.tolist() == [False, False, False, False, True, True]
        assert counts_unipolar[0] == 0 and counts_unipolar[-1] == 65535

    def test_etd_grid_bias_bounds_and_noise_dark_current(self) -> None:
        # Preserve M5 [-100, +400] V range
        assert ETDConfig(grid_bias_V=-100.0).grid_bias_V == -100.0
        assert ETDConfig(grid_bias_V=400.0).grid_bias_V == 400.0

        for bad_vg in (-500.0, 5000.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="grid_bias_V"):
                ETDDetector(V_grid_V=bad_vg)

        with pytest.raises(ValueError, match="dark_current_nA"):
            ETDConfig(dark_current_nA=-1.0)

        scan = ScanConfig(nx=4, ny=4, pixel_size_nm=2.0, dwell_time_ns=50.0)
        det_quiet = ETDDetector(dark_current_nA=2.5, thermal_noise_enabled=False)
        digi_quiet = det_quiet.digitize([], scan, np.random.default_rng(1))
        assert digi_quiet.metadata["johnson_rms_V"] == 0.0
        assert digi_quiet.metadata["dark_baseline_nA"] == pytest.approx(2.5)
        assert np.allclose(digi_quiet.signal_analog, 2.5)

    def test_unipolar_dark_pixels_never_flag_saturated_across_seeds(self) -> None:
        scan = ScanConfig(nx=8, ny=8, pixel_size_nm=2.0, dwell_time_ns=50.0)
        etd = ETDDetector(V_grid_V=300.0, pmt_gain=1.0e8, bandwidth_MHz=20.0)
        ssd = SegmentedBSEDetector(n_segments=4, dark_current_nA=0.0, bandwidth_MHz=5.0)
        inlens = InLensDetector(bandwidth_MHz=20.0)

        hot_hit = DetectorSimHit(
            hit_id=0,
            event_id=0,
            track_id=0,
            detector_id=0,
            segment_id=0,
            entry_pos_nm=np.zeros(3),
            entry_dir=np.array([0.0, 0.0, 1.0]),
            entry_energy_eV=10.0,
            deposited_energy_eV=10.0,
            tof_ns=1.0,
            pixel_ix=3,
            pixel_iy=4,
            species=ParticleSpecies.SE1,
            origin_volume_id=1,
        )

        for seed in range(20):
            d_etd = etd.digitize([hot_hit], scan, np.random.default_rng(seed))
            assert bool(d_etd.saturated[4, 3]) is True
            assert int(d_etd.adc_counts[4, 3]) == 65535
            assert bool(d_etd.saturated[0, 0]) is False

            d_ssd = ssd.digitize([], scan, np.random.default_rng(seed))
            assert not bool(np.any(d_ssd.saturated))

            d_in = inlens.digitize([], scan, np.random.default_rng(seed))
            assert not bool(np.any(d_in.saturated))

    def test_ssd_and_inlens_dark_current_and_thermal_noise_toggle(self) -> None:
        scan = ScanConfig(nx=4, ny=4, pixel_size_nm=2.0, dwell_time_ns=50.0)
        ssd = SegmentedBSEDetector(
            n_segments=4, dark_current_nA=0.25, thermal_noise_enabled=False
        )
        assert ssd.config.dark_current_pA == pytest.approx(250.0)
        d_ssd = ssd.digitize([], scan, np.random.default_rng(7))
        assert d_ssd.metadata["dark_baseline_nA"] == pytest.approx(1.0)
        assert BSESSDConfig(thermal_noise_enabled=False).thermal_noise_enabled is False

        with pytest.raises(ValueError, match="dark_current_nA"):
            SegmentedBSEDetector(dark_current_nA=-0.5)

        inlens = InLensDetector(dark_current_nA=1.5, thermal_noise_enabled=False)
        d_in = inlens.digitize([], scan, np.random.default_rng(7))
        assert d_in.metadata["johnson_rms_V"] == 0.0
        assert d_in.metadata["dark_baseline_nA"] == pytest.approx(1.5)
        assert np.allclose(d_in.signal_analog, 1.5)
        with pytest.raises(ValueError, match="dark_current_nA"):
            InLensConfig(dark_current_nA=-0.1)


class TestSaveRootValidation:
    """Verify save_root rejects (None, None) without creating directories."""

    def test_save_root_rejects_both_none_and_allows_empty_simresult(
        self, tmp_path: Path
    ) -> None:
        missing_dir = tmp_path / "should_not_exist" / "out.root"
        with pytest.raises(ValueError, match="At least one of sim_result or sem_image"):
            save_root(missing_dir, None, None)
        assert not missing_dir.parent.exists()

        valid_path = tmp_path / "empty_sim.root"
        save_root(valid_path, SimResult(), None)
        loaded_sim, loaded_img = load_root(valid_path)
        assert loaded_sim.tracks == []
        assert loaded_img is None


class TestIteration2HardeningRegressions:
    """Iteration 2 regressions: detector finiteness, transport NaN/Inf, symlink guard, __main__, QBT & ACC."""

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_detector_configs_reject_nonfinite_floats(self, bad_val: float) -> None:
        etd_fields = (
            "grid_bias_V",
            "post_accel_V",
            "al_dead_layer_nm",
            "al_threshold_eV",
            "light_pipe_efficiency",
            "photocathode_qe",
            "pmt_gain",
            "pmt_excess_noise_factor",
            "load_resistance_ohm",
            "bandwidth_MHz",
            "temperature_K",
            "dead_time_ns",
            "adc_v_min_V",
            "adc_v_max_V",
            "se_zero_bias_efficiency",
            "se_saturation_bias_V",
            "dark_current_nA",
        )
        for field in etd_fields:
            with pytest.raises(ValueError, match=field):
                ETDConfig(**{field: bad_val})
        with pytest.raises(ValueError, match="pmt_gain"):
            ETDDetector(pmt_gain=bad_val)
        with pytest.raises(ValueError, match="bandwidth_MHz"):
            ETDDetector(bandwidth_MHz=bad_val)

        ssd_fields = (
            "dead_layer_nm",
            "dead_layer_threshold_eV",
            "eh_pair_energy_eV",
            "fano_factor",
            "charge_collection_efficiency",
            "tia_gain_ohm",
            "bandwidth_MHz",
            "dark_current_pA",
            "temperature_K",
            "dead_time_ns",
            "adc_v_min_V",
            "adc_v_max_V",
        )
        for field in ssd_fields:
            with pytest.raises(ValueError, match=field):
                BSESSDConfig(**{field: bad_val})
        with pytest.raises(ValueError, match="bandwidth_MHz"):
            SegmentedBSEDetector(bandwidth_MHz=bad_val)
        with pytest.raises(ValueError, match="dark_current_pA"):
            SegmentedBSEDetector(dark_current_pA=bad_val)

        inlens_fields = (
            "se1_collection_efficiency",
            "se2_collection_efficiency",
            "se4_collection_efficiency",
            "bse_collection_efficiency",
            "retarding_grid_V",
            "retarding_resolution_eV",
            "wien_center_eV",
            "wien_fwhm_eV",
            "wien_E_V_nm",
            "wien_B_T",
            "gain",
            "excess_noise_factor",
            "load_resistance_ohm",
            "bandwidth_MHz",
            "temperature_K",
            "dead_time_ns",
            "adc_v_min_V",
            "adc_v_max_V",
            "dark_current_nA",
        )
        for field in inlens_fields:
            with pytest.raises(ValueError, match=field):
                InLensConfig(**{field: bad_val})
        with pytest.raises(ValueError, match="gain"):
            InLensDetector(gain=bad_val)
        with pytest.raises(ValueError, match="bandwidth_MHz"):
            InLensDetector(bandwidth_MHz=bad_val)
        with pytest.raises(ValueError, match="retarding_grid_V"):
            InLensDetector(V_ret_V=bad_val)

    def test_detector_configs_preserve_valid_zero_settings(self) -> None:
        etd_cfg = ETDConfig(temperature_K=0.0, bandwidth_MHz=0.0, dark_current_nA=0.0)
        assert etd_cfg.temperature_K == 0.0 and etd_cfg.bandwidth_MHz == 0.0
        ssd_cfg = BSESSDConfig(temperature_K=0.0, bandwidth_MHz=0.0, dark_current_pA=0.0)
        assert ssd_cfg.temperature_K == 0.0 and ssd_cfg.dark_current_pA == 0.0
        in_cfg = InLensConfig(temperature_K=0.0, bandwidth_MHz=0.0, dark_current_nA=0.0)
        assert in_cfg.temperature_K == 0.0 and in_cfg.bandwidth_MHz == 0.0

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_charging_transport_helpers_reject_nonfinite(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="temperature_K"):
            poole_frenkel_factor(0.1, temperature_K=bad_val)
        with pytest.raises(ValueError, match="e_field_V_nm"):
            poole_frenkel_factor(bad_val, temperature_K=300.0)
        with pytest.raises(ValueError, match="e_field_V_nm"):
            poole_frenkel_factor(np.array([0.1, bad_val]), temperature_K=300.0)
        with pytest.raises(ValueError, match="eps_r_inf"):
            poole_frenkel_factor(0.1, temperature_K=300.0, eps_r_inf=bad_val)

        with pytest.raises(ValueError, match="dt_ns"):
            compute_dose_rate_Gy_s(100.0, 2.2, 1000.0, dt_ns=bad_val)
        with pytest.raises(ValueError, match="finite"):
            compute_dose_rate_Gy_s(bad_val, 2.2, 1000.0, dt_ns=1.0)

        with pytest.raises(ValueError, match="dt_ns"):
            srh_trap_detrap_step(1.0, 0.5, 2.0, 0.1, 0.05, dt_ns=bad_val)
        with pytest.raises(ValueError, match="finite"):
            srh_trap_detrap_step(bad_val, 0.5, 2.0, 0.1, 0.05, dt_ns=1.0)

        with pytest.raises(ValueError, match="e_field_V_nm"):
            fowler_nordheim_current_A_m2(bad_val)

        sio2 = get_material("SiO2")
        ctm = ChargeTransportModel(material=sio2, trap_depth_eV=1.0)
        with pytest.raises(ValueError, match="e_field_V_nm"):
            ctm.srh_detrapping_rate_s(300.0, e_field_V_nm=bad_val)

        grid = Grid3D(origin_nm=(0.0, 0.0, 0.0), spacing_nm=(10.0, 10.0, 10.0), shape=(3, 3, 3))
        poisson = PoissonSolver3D(grid=grid, eps_r=np.full(grid.shape, sio2.eps_r_static))
        ctm3d = ChargeTransportModel(
            grid=grid,
            material_id_grid=np.ones(grid.shape, dtype=np.int32),
            material_map={1: sio2},
        )
        with pytest.raises(ValueError, match="dt_ns"):
            ctm3d.step_transport(poisson, dt_ns=bad_val, temperature_K=300.0)
        with pytest.raises(ValueError, match="temperature_K"):
            ctm3d.step_transport(poisson, dt_ns=1.0, temperature_K=bad_val)

    def test_srh_trap_detrap_zero_dt_preserved(self) -> None:
        nf, nt = srh_trap_detrap_step(2.0, 1.0, 5.0, 0.2, 0.1, dt_ns=0.0)
        assert nf == pytest.approx(2.0)
        assert nt == pytest.approx(1.0)

    def test_load_parquet_rejects_same_directory_symlink_sidecar(self, tmp_path: Path) -> None:
        real_sidecar = tmp_path / "real_target.vsem_aux"
        real_sidecar.write_bytes(b"not-a-valid-sidecar")
        link_sidecar = tmp_path / "linked.vsem_aux"
        link_sidecar.symlink_to(real_sidecar)

        pq_path = tmp_path / "probe.parquet"
        table = pa.table({"hit_id": pa.array([], type=pa.int64())})
        table = table.replace_schema_metadata({_PARQUET_AUX_FILE_KEY: b"linked.vsem_aux"})
        pq.write_table(table, pq_path)

        with pytest.raises(ValueError, match="symlink"):
            load_parquet(pq_path)

    def test_package_module_cli_entrypoint(self) -> None:
        proc_ver = subprocess.run(
            [sys.executable, "-m", "vsem_eb_ss", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ver.returncode == 0
        assert proc_ver.stdout.strip()
        assert "Traceback" not in proc_ver.stderr

        proc_bad = subprocess.run(
            [sys.executable, "-m", "vsem_eb_ss", "--nonexistent-flag-xyz"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode != 0
        assert "Traceback" not in proc_bad.stderr
        assert proc_bad.stderr.strip()

    def test_quantum_barrier_nan_and_acc_step_phase_guards(self) -> None:
        nan = float("nan")
        assert quantum_barrier_transmission(nan, 0.8, 4.5) == 0.0
        assert quantum_barrier_transmission(10.0, nan, 4.5) == 0.0
        assert quantum_barrier_transmission(10.0, 0.8, nan) == 0.0

        acc = ACCController(mode="pid", setpoint_V=0.0, max_E_ext_V_nm=0.05, max_V_ret_V=50.0)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="current_surface_potential_V"):
                acc.step_phase(time_ns=1.0, current_surface_potential_V=bad)
            with pytest.raises(ValueError, match="time_ns"):
                acc.step_phase(time_ns=bad, current_surface_potential_V=0.0)
        with pytest.raises(ValueError, match="time_ns"):
            acc.step_phase(time_ns=-1.0, current_surface_potential_V=0.0)
        # time_ns == 0.0 must remain valid
        act = acc.step_phase(time_ns=0.0, current_surface_potential_V=2.0)
        assert math.isfinite(act.E_ext_V_nm) and math.isfinite(act.V_ret_V)
