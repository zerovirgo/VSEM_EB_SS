"""M7 Phase 2 — Tier 5 White-Box Adversarial Coverage Hardening Suite.

Covers all 20 empirically reproduced white-box bugs (BUG-1..BUG-12 in Modules 1-3;
B1..B8 in Modules 4-6 & Security) and all 10 adversarial coverage gaps
(GAP-1..GAP-5 in Modules 1-3; G1..G5 in Modules 4-6).

All tests are self-contained, deterministic, and fast (< 45 s total on 2 vCPUs, incl. Numba cold JIT).
Zero literal secrets appear in this file; synthetic tokens for secret-scanner
tests are assembled dynamically at runtime.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.tier5


def _make_hit(
    hit_id: int,
    *,
    detector_id: int = 0,
    segment_id: int = 0,
    entry_energy_eV: float = 20.0,
    deposited_energy_eV: float | None = None,
    tof_ns: float = 1.0,
    ix: int = 0,
    iy: int = 0,
    species: Any = None,
    event_id: int | None = None,
) -> Any:
    from vsem_eb_ss.core.schema import DetectorSimHit, ParticleSpecies

    sp = ParticleSpecies.SE1 if species is None else species
    dep = entry_energy_eV if deposited_energy_eV is None else deposited_energy_eV
    return DetectorSimHit(
        hit_id=hit_id,
        event_id=hit_id if event_id is None else event_id,
        track_id=hit_id + 1,
        detector_id=detector_id,
        segment_id=segment_id,
        entry_pos_nm=np.array([0.0, 0.0, 100.0], dtype=np.float64),
        entry_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        entry_energy_eV=entry_energy_eV,
        deposited_energy_eV=dep,
        tof_ns=tof_ns,
        pixel_ix=ix,
        pixel_iy=iy,
        species=sp,
        origin_volume_id=1,
    )


def _load_check_secrets_module(repo_root: Path) -> Any:
    script_path = repo_root / "scripts" / "check_secrets.py"
    spec = importlib.util.spec_from_file_location("check_secrets_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_secrets_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# PART 1 — Modules 1-3 Bugs (BUG-1 .. BUG-12)
# ===========================================================================


def test_t5_scan_config_replace_preserves_n_frames_and_origin_defaulted() -> None:
    """BUG-1 & RC1-BUG-2: ScanConfig frame_count property/init alias, replace, pickle, deepcopy."""
    from vsem_eb_ss.core.schema import ScanConfig

    sc_def = ScanConfig(nx=8, ny=8, pixel_size_nm=2.0, dwell_time_ns=10.0, n_frames=1)
    sc_zero = ScanConfig(
        nx=8, ny=8, pixel_size_nm=2.0, dwell_time_ns=10.0, n_frames=1, origin_nm=(0.0, 0.0)
    )
    assert sc_def == sc_zero
    assert sc_def._origin_defaulted is True
    assert sc_zero._origin_defaulted is False

    sc_resized = dataclasses.replace(sc_def, nx=16)
    assert sc_resized.nx == 16
    assert sc_resized._origin_defaulted is True

    sc_explicit = dataclasses.replace(sc_def, origin_nm=(0.0, 0.0))
    assert sc_explicit._origin_defaulted is False

    sc_frames = dataclasses.replace(sc_def, n_frames=3)
    assert sc_frames.n_frames == 3
    assert sc_frames.frame_count == 3

    sc_fc = ScanConfig(nx=4, ny=4, pixel_size_nm=2.0, dwell_time_ns=10.0, frame_count=4)
    assert sc_fc.n_frames == 4
    assert sc_fc.frame_count == 4

    # RC1-BUG-2: forwarding other.frame_count, replace(frame_count=...), and live sync on mutation
    sc_4 = ScanConfig(nx=8, ny=8, pixel_size_nm=2.0, dwell_time_ns=10.0, n_frames=4)
    sc_fwd = ScanConfig(
        nx=8, ny=8, pixel_size_nm=2.0, dwell_time_ns=10.0, frame_count=sc_4.frame_count
    )
    assert sc_fwd.n_frames == 4 and sc_fwd.frame_count == 4
    sc_rep_fc = dataclasses.replace(sc_def, frame_count=sc_4.frame_count)
    assert sc_rep_fc.n_frames == 4 and sc_rep_fc.frame_count == 4
    sc_rep_nf = dataclasses.replace(sc_4, n_frames=2)
    assert sc_rep_nf.n_frames == 2 and sc_rep_nf.frame_count == 2

    sc_mut = copy.deepcopy(sc_def)
    sc_mut.n_frames = 5
    assert sc_mut.frame_count == 5
    sc_mut.frame_count = 6
    assert sc_mut.n_frames == 6
    with pytest.raises(ValueError):
        sc_mut.frame_count = 0
    for bad_fc in (0, -2, math.nan, math.inf):
        with pytest.raises(ValueError):
            ScanConfig(nx=4, ny=4, pixel_size_nm=2.0, dwell_time_ns=10.0, frame_count=bad_fc)  # type: ignore[arg-type]

    # Serialization round-trips (asdict, pickle, deepcopy)
    assert json.loads(json.dumps(dataclasses.asdict(sc_4)))["n_frames"] == 4
    sc_unpickled = pickle.loads(pickle.dumps(sc_def))
    assert sc_unpickled == sc_def and sc_unpickled._origin_defaulted is True


def test_t5_custom_geomaterial_without_composition_has_valid_elastic_imfp() -> None:
    """BUG-2 & RC1-LOW-2: Custom GeoMaterial retains Mott elastic & inner-shell cross sections."""
    from vsem_eb_ss.materials import (
        GeoMaterial,
        MaterialCategory,
        MaterialCrossSections,
        get_material,
    )

    ref_si = get_material("Si")
    custom_si = GeoMaterial(
        name="CustomSi",
        category=MaterialCategory.SEMICONDUCTOR,
        Z=14,
        A=28.085,
        density_g_cm3=2.329,
        mean_excitation_eV=173.0,
        inner_shells=ref_si.inner_shells,
    )

    xs_custom = MaterialCrossSections(custom_si)
    xs_ref = MaterialCrossSections(ref_si)

    inv_custom = xs_custom.elastic_inv_mfp_nm_inv(1000.0)
    inv_ref = xs_ref.elastic_inv_mfp_nm_inv(1000.0)
    assert inv_custom > 0.5
    assert abs(inv_custom - inv_ref) / inv_ref < 0.01
    # RC1-LOW-2: custom material with inner_shells gets non-zero inner-shell rate
    assert xs_custom.inner_shell_inv_mfp_nm_inv(5000.0) == pytest.approx(
        xs_ref.inner_shell_inv_mfp_nm_inv(5000.0), rel=1e-4
    )
    assert xs_custom.inner_shell_inv_mfp_nm_inv(5000.0) > 0.0


def test_t5_charge_transport_overrides_applied_in_conductivity_and_negative_e_guarded() -> None:
    """BUG-3 & RC1-BUG-3: overrides apply in compute_conductivity_S_m + strict finite/non-negative checks."""
    from vsem_eb_ss.charging.transport import ChargeTransportModel, ric_conductivity_S_m
    from vsem_eb_ss.materials import get_material

    sio2 = get_material("SiO2")
    tm_def = ChargeTransportModel(material=sio2)
    tm_bd = ChargeTransportModel(material=sio2, breakdown_field_V_nm=0.2)
    tm_trap = ChargeTransportModel(material=sio2, trap_depth_eV=0.5)

    e_grid = np.array([[[0.5]]], dtype=np.float64)
    sig_def = float(tm_def.compute_conductivity_S_m(e_grid, dt_ns=1.0)[0, 0, 0])
    sig_bd = float(tm_bd.compute_conductivity_S_m(e_grid, dt_ns=1.0)[0, 0, 0])
    sig_trap = float(tm_trap.compute_conductivity_S_m(e_grid, dt_ns=1.0)[0, 0, 0])

    assert sig_bd > 1.0 and sig_bd > sig_def * 1e4
    assert sig_trap != sig_def and math.isfinite(sig_trap) and sig_trap > 0.0

    # Negative E-field magnitude is handled via abs without NaN/RuntimeWarning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sig_neg = float(tm_def.compute_conductivity_S_m(-e_grid, dt_ns=1.0)[0, 0, 0])
    assert sig_neg == pytest.approx(sig_def, rel=1e-12)
    assert not any(issubclass(w.category, RuntimeWarning) for w in rec)

    with pytest.raises(ValueError):
        tm_def.compute_conductivity_S_m(np.array([[[math.nan]]]), dt_ns=1.0)
    with pytest.raises(ValueError):
        tm_def.compute_conductivity_S_m(e_grid, dt_ns=1.0, temperature_K=0.0)

    # RC1-BUG-3: ChargeTransportModel rate, deposit_at_index, and ric_conductivity_S_m guards
    for bad_rate in (math.nan, math.inf, -1.0):
        with pytest.raises(ValueError):
            ChargeTransportModel(material=sio2, capture_rate_nm3_ns=bad_rate)
        with pytest.raises(ValueError):
            ChargeTransportModel(material=sio2, recombination_rate_nm3_ns=bad_rate)
    with pytest.raises(ValueError):
        tm_def.deposit_at_index(0, 0, 0, charge_e=math.nan)
    with pytest.raises(ValueError):
        tm_def.deposit_at_index(0, 0, 0, charge_e=-1.0, energy_dep_eV=math.nan)
    with pytest.raises(ValueError):
        ric_conductivity_S_m(math.nan, 1e-12)
    with pytest.raises(ValueError):
        ric_conductivity_S_m(-1.0, 1e-12)
    with pytest.raises(ValueError):
        ric_conductivity_S_m(1e6, -1e-12)


def test_t5_em_fields_reject_nan_empty_grid_and_invalid_set_charging_grid_update() -> None:
    """BUG-4 & RC1-BUG-3: All EM field components & CompositeEMField enforce strict finite validation."""
    from vsem_eb_ss.fields.em_fields import (
        CompositeEMField,
        DetectorEField,
        ExtractorField,
        GridPotentialEField,
        MagneticImmersionLens,
        RetardingField,
    )

    phi = np.zeros((4, 4, 4), dtype=np.float64)
    for cons in (False, True):
        gf = GridPotentialEField(
            origin_nm=(0.0, 0.0, 0.0),
            spacing_nm=(10.0, 10.0, 10.0),
            potential_V=phi,
            conservative_gradient=cons,
        )
        with pytest.raises(ValueError):
            gf.evaluate([math.nan, 0.0, 0.0])
        with pytest.raises(ValueError):
            gf.evaluate_batch([[0.0, math.inf, 0.0]])
        with pytest.raises(ValueError):
            gf.evaluate_potential([math.nan, 0.0, 0.0])

    with pytest.raises(ValueError):
        GridPotentialEField((0, 0, 0), (10, 10, 10), np.zeros((0, 4, 4)))
    with pytest.raises(ValueError):
        GridPotentialEField((0, 0, 0), (math.nan, 10, 10), phi)
    with pytest.raises(ValueError):
        GridPotentialEField((0, 0, 0), (10, 10, 10), np.full((2, 2, 2), math.nan))

    comp = CompositeEMField()
    comp.set_charging_grid((0, 0, 0), (10, 10, 10), phi)
    with pytest.raises(ValueError):
        comp.set_charging_grid((0, 0, 0), (-5.0, 10.0, 10.0), phi)
    with pytest.raises(ValueError):
        comp.set_charging_grid((0, 0, 0), (10.0, 10.0, 10.0), phi, outside_mode="bogus")  # type: ignore[arg-type]

    # RC1-BUG-3: ExtractorField, RetardingField, MagneticImmersionLens, DetectorEField + setters
    with pytest.raises(ValueError):
        ExtractorField(E_ext_V_nm=math.nan)
    with pytest.raises(ValueError):
        ExtractorField(1e-3, z_min_nm=math.nan)
    with pytest.raises(ValueError):
        ExtractorField(1e-3).set_extractor_strength(math.nan)
    with pytest.raises(ValueError):
        RetardingField(0.0, 100.0, V_bottom_V=math.nan)
    with pytest.raises(ValueError):
        RetardingField(0.0, math.nan, -10.0, 0.0)
    with pytest.raises(ValueError):
        RetardingField(0.0, 100.0, 0.0, -10.0).set_retarding_voltage(math.inf)
    with pytest.raises(ValueError):
        MagneticImmersionLens(B0_T=math.nan)
    with pytest.raises(ValueError):
        MagneticImmersionLens(0.5, a_nm=math.nan)
    with pytest.raises(ValueError):
        DetectorEField((0.0, 0.0, 100.0), 10.0, bias_V=math.nan)
    with pytest.raises(ValueError):
        DetectorEField((0.0, 0.0, 100.0), radius_nm=math.nan, bias_V=300.0)


def test_t5_lorentz_pusher_rejects_nan_zero_atol_negative_dt_and_zero_mass() -> None:
    """BUG-5: LorentzPusher & boris_step_arrays reject NaN, zero atol/mass, dt<=0, and RK45 exhaustion."""
    from vsem_eb_ss.fields.em_fields import UniformMagneticField
    from vsem_eb_ss.fields.lorentz import LorentzPusher, boris_step_arrays

    uf = UniformMagneticField(B_T=(0.0, 0.0, 10.0))

    with pytest.raises(ValueError):
        LorentzPusher("rk45", atol_pos_nm=0.0)
    with pytest.raises(ValueError):
        LorentzPusher("rk45", atol_vel_nm_ns=0.0)
    with pytest.raises(ValueError):
        LorentzPusher("rk45", rtol=math.nan)
    with pytest.raises(ValueError):
        boris_step_arrays(
            np.zeros(3), np.array([1e6, 0.0, 0.0]), np.zeros(3), np.zeros(3), dt_ns=1.0, mass_me=0.0
        )

    rk = LorentzPusher("rk45", max_substeps=20)
    with pytest.raises(ValueError):
        rk.step([0.0, 0.0, 0.0], [0.0, 0.0, 1e6], 3.0, uf, dt_ns=math.nan)
    with pytest.raises(ValueError):
        rk.push_trajectory([0.0, 0.0, 0.0], [1e6, 0.0, 0.0], 3.0, uf, t_max_ns=1.0, dt_ns=-0.1)

    rk_tight = LorentzPusher("rk45", max_substeps=2, rtol=1e-10, atol_pos_nm=1e-6, atol_vel_nm_ns=1e-4)
    with pytest.raises(RuntimeError, match="exhausted max_substeps"):
        rk_tight.step([0.0, 0.0, 0.0], [1e7, 0.0, 0.0], 300.0, uf, dt_ns=0.5)


def test_t5_poisson_rejects_pure_neumann_singular_and_nan_or_negative_capacitance() -> None:
    """BUG-6: PoissonSolver3D rejects pure Neumann singular systems, NaN inputs, and C_flt < 0."""
    from vsem_eb_ss.charging.poisson import (
        BoundaryCondition,
        DomainBCs,
        Grid3D,
        PoissonSolver3D,
    )

    with pytest.raises(ValueError):
        Grid3D(origin_nm=(math.nan, 0.0, 0.0), spacing_nm=(10.0, 10.0, 10.0), shape=(4, 4, 4))
    with pytest.raises(ValueError):
        Grid3D(origin_nm=(0.0, 0.0, 0.0), spacing_nm=(math.nan, 10.0, 10.0), shape=(4, 4, 4))

    grid = Grid3D(origin_nm=(0.0, 0.0, 0.0), spacing_nm=(10.0, 10.0, 10.0), shape=(4, 4, 4))
    with pytest.raises(ValueError):
        PoissonSolver3D(grid=grid, eps_r=np.full((4, 4, 4), math.nan))
    with pytest.raises(ValueError):
        PoissonSolver3D(grid=grid, floating_capacitance_F={1: -1e-15})

    neu = BoundaryCondition("neumann", 0.0)
    all_neu = DomainBCs(x_min=neu, x_max=neu, y_min=neu, y_max=neu, z_min=neu, z_max=neu)
    ps_sing = PoissonSolver3D(grid=grid, domain_bcs=all_neu)
    rho = np.zeros((4, 4, 4), dtype=np.float64)
    rho[2, 2, 2] = 1.0e-3
    with pytest.raises(ValueError, match="Pure Neumann"):
        ps_sing.solve(rho)

    ps_ok = PoissonSolver3D(grid=grid)
    with pytest.raises(ValueError):
        ps_ok.solve(np.full((4, 4, 4), math.nan))
    with pytest.raises(ValueError):
        ps_ok.solve(rho, eff_eps_r=np.full((4, 4, 4), math.nan))


def test_t5_acc_pid_negative_gain_anti_windup_monotonic_time_and_config_conflict() -> None:
    """BUG-7: ACCController signed anti-windup, monotonic PID time_ns, and config+kwargs conflict."""
    from vsem_eb_ss.acc.controller import ACCConfig, ACCController, ACCMode

    # 1. Negative gain anti-windup must freeze integral when saturated
    cfg_neg = ACCConfig(
        mode=ACCMode.PID,
        target_surface_potential_V=0.0,
        kp=1.0,
        ki=1.0,
        kd=0.0,
        E_ext_gain_V_nm_per_V=-1.0e-3,
        V_ret_gain_V_per_V=0.0,
        E_ext_min_V_nm=-1.0e-3,
        E_ext_max_V_nm=1.0e-3,
        integral_limit_V_ns=1.0e5,
    )
    acc_neg = ACCController(cfg_neg)
    for k in range(20):
        act = acc_neg.step_phase(time_ns=float(k * 5.0), current_surface_potential_V=100.0)
        assert act.E_ext_V_nm == pytest.approx(1.0e-3)
    assert abs(acc_neg._integral_V_ns) < 1e-9

    # 2. Config + kwargs conflict raises ValueError
    with pytest.raises(ValueError, match="Cannot specify both"):
        ACCController(config=ACCConfig(mode=ACCMode.OFF), mode="pid", setpoint_V=5.0)

    # 3. Backwards PID time_ns raises ValueError without corrupting state
    acc_mono = ACCController(mode="pid", kp=0.0, ki=1.0, kd=0.0)
    acc_mono.step_phase(100.0, -10.0)
    acc_mono.step_phase(110.0, -10.0)
    integral_at_110 = acc_mono._integral_V_ns
    with pytest.raises(ValueError, match="non-decreasing"):
        acc_mono.step_phase(50.0, -10.0)
    assert acc_mono._integral_V_ns == pytest.approx(integral_at_110)
    assert acc_mono._prev_time_ns == pytest.approx(110.0)


def test_t5_material_mixture_medium_reject_negative_frac_zero_atom_nan_and_preserve_add_element() -> None:
    """BUG-8: GeoMaterial/GeoMixture/GeoMedium validation & add_element preservation."""
    from vsem_eb_ss.materials import GeoMaterial, GeoMedium, GeoMixture, get_material

    with pytest.raises(ValueError):
        GeoMaterial.from_dict(
            {
                "name": "NegFrac",
                "density_g_cm3": 2.2,
                "components": [
                    {"symbol": "Si", "weight_fraction": 1.5},
                    {"symbol": "O", "weight_fraction": -0.5},
                ],
            }
        )
    with pytest.raises(ValueError):
        GeoMaterial.from_dict(
            {
                "name": "ZeroAtom",
                "density_g_cm3": 2.2,
                "components": [{"symbol": "Si", "atom_count": 0.0}],
            }
        )

    mix_wf = GeoMixture.from_weight_fractions(
        "SiO2_base", 2.2, {"Si": 0.467, "O": 0.533}, normalize=True
    )
    with pytest.raises(ValueError, match="exceed 1.0"):
        mix_wf.add_element("N", weight_fraction=0.1)
    assert set(mix_wf.weight_fractions.keys()) == {"Si", "O"}
    # RC1-LOW-1: failed weight_fraction overflow must NOT poison subsequent natoms mode
    mix_wf.add_element("N", natoms=1)
    assert set(mix_wf.weight_fractions.keys()) == {"Si", "O", "N"}

    mix_ac = GeoMixture.from_atom_counts("SiO2_ac", 2.2, {"Si": 1, "O": 2})
    mix_ac.add_element("N", natoms=1)
    assert set(mix_ac.weight_fractions.keys()) == {"Si", "O", "N"}

    # RC1-LOW-3: GeoMaterial rejects non-finite or non-positive eps_r_static
    with pytest.raises(ValueError):
        GeoMaterial(name="BadEps", eps_r_static=math.nan)
    with pytest.raises(ValueError):
        GeoMaterial(name="BadEpsInf", eps_r_static=math.inf)

    sio2 = get_material("SiO2")
    with pytest.raises(ValueError):
        sio2.conductivity_S_m(math.nan)
    with pytest.raises(ValueError):
        sio2.arrhenius_detrapping_rate_ns_inv(math.nan)
    with pytest.raises(ValueError):
        GeoMedium(name="Bad", material=get_material("Si"), temperature_K=math.nan)


def test_t5_cross_sections_frohlich_high_energy_precision_and_grid_validation() -> None:
    """BUG-9: Cancellation-free Fröhlich angle at large E/hw, grid order check, NaN guards."""
    from vsem_eb_ss.materials import MaterialCrossSections, get_material

    class _FixedRNG:
        def __init__(self, val: float) -> None:
            self._v = val

        def random(self) -> float:
            return self._v

    # Exact backscattering cos_theta == -1.0 at u=1.0 even for E=30 keV, hw=1e-4 eV
    for hw in (0.075, 1.0e-3, 1.0e-4):
        c_back = MaterialCrossSections._sample_frohlich_cos_theta(
            30000.0, 30000.0 - hw, _FixedRNG(1.0)  # type: ignore[arg-type]
        )
        c_fwd = MaterialCrossSections._sample_frohlich_cos_theta(
            30000.0, 30000.0 - hw, _FixedRNG(0.0)  # type: ignore[arg-type]
        )
        assert c_back == pytest.approx(-1.0, abs=1e-9)
        assert c_fwd == pytest.approx(1.0, abs=1e-12)

    sio2 = get_material("SiO2")
    with pytest.raises(ValueError):
        MaterialCrossSections(sio2, e_min_eV=100.0, e_max_eV=10.0)
    with pytest.raises(ValueError):
        MaterialCrossSections(sio2, n_energy_grid=1)
    with pytest.raises(ValueError):
        MaterialCrossSections(sio2, n_omega_grid=1)

    xs = MaterialCrossSections(sio2)
    with pytest.raises(ValueError):
        xs.polaron_inv_mfp_nm_inv(math.nan)
    with pytest.raises(ValueError):
        xs.acoustic_phonon_inv_mfp_nm_inv(10.0, -50.0)
    with pytest.raises(ValueError):
        xs.lo_phonon_inv_mfp_nm_inv(10.0, -50.0)


def test_t5_charging_surface_straddle_26neighbor_post_avc_tail_and_nan_guards() -> None:
    """BUG-10, RC1-BUG-1, RC1-BUG-3: Leads (a)(b)(c), grounded metal/vacuum leakage, & NaN guards."""
    from vsem_eb_ss.charging.poisson import Grid3D
    from vsem_eb_ss.charging.voltage_contrast import (
        CCVCModel,
        ChargingSolver,
        VoltageContrastModel,
        se_yield_modulation,
    )
    from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, Navigator, Tube, translation_matrix
    from vsem_eb_ss.materials import VACUUM, GeoMedium, get_material

    # 1. NaN guards in VC helpers
    with pytest.raises(ValueError):
        se_yield_modulation(math.nan)
    with pytest.raises(ValueError):
        CCVCModel(dielectric_eps_r=math.nan)
    with pytest.raises(ValueError):
        VoltageContrastModel().ccvc_transient_voltage_V(1e-18, math.nan, 10.0)

    # 2. Construct coarse-grid charging SiO2 with 14 nm floating Cu pad (z in [-14, 0])
    # On grid_shape=(16, 10, 10), domain z in [-124, 36] -> dz = 16 nm:
    #   iz=7 has center z=-4 nm (spans [-12, +4])
    #   iz=6 has center z=-20 nm (spans [-28, -12], dielectric-centered, NOT Dirichlet, NOT straddle)
    # So z=-13 nm inside Flt_Pad genuinely tests _dirichlet_subvoxel_bboxes!
    gm = GeoManager("t5_charging_leads")
    med_vac = GeoMedium("Vac", VACUUM)
    med_sio2 = GeoMedium("SiO2_chg", get_material("SiO2"), charging_enabled=True)
    med_flt = GeoMedium("Cu_flt", get_material("Cu"), is_floating_conductor=True, charging_enabled=False)

    world = GeoVolume("World", Box(400.0, 200.0, 300.0), med_vac)
    ild = GeoVolume("ILD", Box(360.0, 160.0, 100.0), med_sio2)
    flt = GeoVolume("Flt_Pad", Box(40.0, 40.0, 14.0), med_flt)  # x in [20, 60], y in [-20, 20], z in [-14, 0]
    ild.add_node(flt, 1, translation_matrix(40.0, 0.0, 43.0))
    world.add_node(ild, 1, translation_matrix(0.0, 0.0, -50.0))
    gm.set_top_volume(world)
    gm.close_geometry()
    nav = Navigator(gm)

    # Lead (a): solid-centered surface voxel straddling z = 0 (iz center at -4 nm, spans [-12, +4])
    solver_a = ChargingSolver(
        grid_shape=(16, 10, 10),
        domain_min_nm=(-160.0, -50.0, -124.0),
        domain_max_nm=(160.0, 50.0, 36.0),
    )
    solver_a.sync_from_geometry(nav.compiled, nav)
    fid_a = next(iter(solver_a.poisson_solver._floating_id_to_dof))

    # NaN charge_e must raise and leave floating_charges_e finite
    with pytest.raises(ValueError):
        solver_a.deposit_charge(np.array([40.0, 0.0, -2.0]), charge_e=math.nan)
    assert math.isfinite(solver_a.floating_charges_e[fid_a])

    # Direct vacuum point at z=+2.0 inside solid-centered surface voxel must deposit 0.0
    solver_a.deposit_charge(np.array([-100.0, 0.0, 2.0]), charge_e=-40.0)
    q_diel_a = float(
        np.sum(solver_a.transport_model.net_charge_density_e_nm3()) * solver_a.grid.cell_volume_nm3
    )
    assert q_diel_a == pytest.approx(0.0, abs=1e-12)

    # Lead (c): Post-AVC set_conductor_voltage sub-voxel metal tail in non-Dirichlet, non-straddle voxel
    solver_a.set_conductor_voltage(fid_a, 5.0)
    p_tail = np.array([40.0, 0.0, -13.0])
    idx_tail = solver_a.grid.pos_to_index(p_tail, clamp=False)
    assert idx_tail is not None
    assert not solver_a.poisson_solver.dirichlet_mask[idx_tail]
    assert not solver_a._surface_straddle_mask[idx_tail]
    assert nav.locate_point(p_tail)[0] == fid_a
    solver_a.deposit_charge(p_tail, charge_e=-50.0)
    q_diel_after_avc = float(
        np.sum(solver_a.transport_model.net_charge_density_e_nm3()) * solver_a.grid.cell_volume_nm3
    )
    assert q_diel_after_avc == pytest.approx(0.0, abs=1e-12)

    # Lead (b): Corner sliver where all 6 face neighbors are ineligible uses 26-neighbor fallback
    solver_b = ChargingSolver(
        grid_shape=(5, 5, 5),
        domain_min_nm=(-25.0, -25.0, -25.0),
        domain_max_nm=(25.0, 25.0, 25.0),
    )
    solver_b.transport_model._is_vacuum[...] = True
    solver_b.transport_model._is_vacuum[3, 3, 3] = False
    for dx, dy, dz in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
        solver_b.poisson_solver.dirichlet_mask[2 + dx, 2 + dy, 2 + dz] = True
    resolved = solver_b._resolve_solid_index(2, 2, 2, np.array([1.0, 1.0, 1.0]))
    assert resolved == (3, 3, 3)

    # End-to-end geometry-backed corner-sliver deposit_charge check for Lead (b)
    gm_sliver = GeoManager("corner_sliver")
    w_sl = GeoVolume("W", Box(200.0, 200.0, 200.0), GeoMedium("Vac", VACUUM))
    s_sl = GeoVolume("SiO2_corner", Box(40.0, 40.0, 40.0), med_sio2)
    # Corner placed in [18, 58] x [18, 58] x [-40, 0]
    w_sl.add_node(s_sl, 1, translation_matrix(38.0, 38.0, -20.0))
    gm_sliver.set_top_volume(w_sl)
    gm_sliver.close_geometry()
    g_sl = Grid3D(origin_nm=(10.0, 10.0, -30.0), spacing_nm=(20.0, 20.0, 20.0), shape=(4, 4, 4))
    cs_sl = ChargingSolver.from_geometry(gm_sliver, grid=g_sl)
    # Point (19.0, 19.0, -1.0) is strictly inside SiO2_corner while landing in vacuum-centered voxel (0, 0, 1)
    # whose in-bounds face neighbors are all vacuum; only diagonal neighbor (1, 1, 1) is charging SiO2.
    p_sliver = np.array([19.0, 19.0, -1.0])
    idx_sl = cs_sl.grid.pos_to_index(p_sliver, clamp=False)
    assert idx_sl == (0, 0, 1)
    assert bool(cs_sl.transport_model._is_vacuum[0, 0, 1]) is True
    for jx, jy, jz in ((1, 0, 1), (0, 1, 1), (0, 0, 0), (0, 0, 2)):
        assert bool(cs_sl.transport_model._is_vacuum[jx, jy, jz]) is True
    assert bool(cs_sl.transport_model._is_vacuum[1, 1, 1]) is False
    assert Navigator(gm_sliver).locate_point(p_sliver)[0] == 1
    cs_sl.deposit_charge(p_sliver, charge_e=-25.0)
    rho_sl = cs_sl.transport_model.net_charge_density_e_nm3() * cs_sl.grid.cell_volume_nm3
    assert float(rho_sl[1, 1, 1]) == pytest.approx(-25.0, abs=1e-12)
    assert float(np.sum(rho_sl)) == pytest.approx(-25.0, abs=1e-12)

    # RC1-BUG-1: Grounded Cu via in charging SiO2 leaks 0/300 interior deposits
    gm_via = GeoManager("gvia_noleak")
    w_v = GeoVolume("W", Box(400.0, 400.0, 400.0), GeoMedium("Vac", VACUUM))
    ild_v = GeoVolume("ILD", Box(300.0, 300.0, 120.0), med_sio2)
    gvia = GeoVolume(
        "GndVia",
        Tube(r_min=0.0, r_max=20.0, dz=100.0),
        GeoMedium("Cu_gnd", get_material("Cu"), is_floating_conductor=False, charging_enabled=False),
    )
    ild_v.add_node(gvia, 1, translation_matrix(0.0, 0.0, 10.0))
    w_v.add_node(ild_v, 1, translation_matrix(0.0, 0.0, -60.0))
    gm_via.set_top_volume(w_v)
    gm_via.close_geometry()
    nav_via = Navigator(gm_via)
    cs_via = ChargingSolver.from_geometry(gm_via, spacing_nm=20.0)
    rng_via = np.random.default_rng(12345)
    n_inside = 0
    for _ in range(600):
        r = 19.5 * math.sqrt(float(rng_via.random()))
        phi_a = 2.0 * math.pi * float(rng_via.random())
        z_pt = float(rng_via.uniform(-99.0, -1.0))
        pt = np.array([r * math.cos(phi_a), r * math.sin(phi_a), z_pt])
        if nav_via.locate_point(pt)[0] == 2:
            cs_via.deposit_charge(pt, charge_e=-10.0)
            n_inside += 1
            if n_inside == 300:
                break
    assert n_inside == 300
    q_via_leak = float(
        np.sum(cs_via.transport_model.net_charge_density_e_nm3()) * cs_via.grid.cell_volume_nm3
    )
    assert q_via_leak == pytest.approx(0.0, abs=1e-12)

    # RC1-BUG-1: Buried grounded Cu pad on shifted grids leaks 0.0 e
    gm_pad = GeoManager("buried_gnd_pad")
    w_p = GeoVolume("W", Box(400.0, 200.0, 300.0), GeoMedium("Vac", VACUUM))
    ild_p = GeoVolume("ILD", Box(360.0, 160.0, 100.0), med_sio2)
    gpad = GeoVolume(
        "Gnd_Pad",
        Box(40.0, 40.0, 10.0),
        GeoMedium("Cu_gnd", get_material("Cu"), is_floating_conductor=False, charging_enabled=False),
    )
    ild_p.add_node(gpad, 1, translation_matrix(-60.0, 0.0, 0.0))  # z in [-55, -45]
    w_p.add_node(ild_p, 1, translation_matrix(0.0, 0.0, -50.0))
    gm_pad.set_top_volume(w_p)
    gm_pad.close_geometry()
    for z_shift in (9.0, 12.0):
        g_sh = Grid3D(
            origin_nm=(-150.0, -50.0, -120.0 + z_shift),
            spacing_nm=(20.0, 20.0, 20.0),
            shape=(16, 6, 9),
        )
        cs_pad = ChargingSolver.from_geometry(gm_pad, grid=g_sh)
        cs_pad.deposit_charge(np.array([-60.0, 0.0, -50.0]), charge_e=-50.0)
        q_pad_leak = float(
            np.sum(cs_pad.transport_model.net_charge_density_e_nm3()) * cs_pad.grid.cell_volume_nm3
        )
        assert q_pad_leak == pytest.approx(0.0, abs=1e-12)

    # RC1-BUG-1: 8 nm sub-voxel vacuum trench inside charging SiO2 leaks 0.0 e
    gm_tr = GeoManager("subvoxel_vac_trench")
    w_t = GeoVolume("W", Box(400.0, 400.0, 400.0), GeoMedium("Vac", VACUUM))
    ild_t = GeoVolume("ILD", Box(200.0, 200.0, 100.0), med_sio2)
    tvac = GeoVolume("TrenchVac", Box(8.0, 160.0, 60.0), GeoMedium("Vac_child", VACUUM))
    ild_t.add_node(tvac, 1, translation_matrix(0.0, 0.0, 20.0))  # z in [-60, 0]
    w_t.add_node(ild_t, 1, translation_matrix(0.0, 0.0, -50.0))
    gm_tr.set_top_volume(w_t)
    gm_tr.close_geometry()
    g_tr = Grid3D(origin_nm=(-50.0, -50.0, -90.0), spacing_nm=(20.0, 20.0, 20.0), shape=(6, 6, 7))
    cs_tr = ChargingSolver.from_geometry(gm_tr, grid=g_tr)
    cs_tr.deposit_charge(np.array([2.0, 0.0, -40.0]), charge_e=-30.0)
    q_tr_leak = float(
        np.sum(cs_tr.transport_model.net_charge_density_e_nm3()) * cs_tr.grid.cell_volume_nm3
    )
    assert q_tr_leak == pytest.approx(0.0, abs=1e-12)

    # RC1-BUG-1: Top-boundary solid-centered voxel straddling z=0 vacuum (no iz+1 vacuum row) leaks 0.0 e
    gm_top = GeoManager("top_boundary_straddle")
    w_top = GeoVolume("W", Box(400.0, 400.0, 400.0), GeoMedium("Vac", VACUUM))
    slab = GeoVolume("Slab", Box(200.0, 200.0, 100.0), med_sio2)
    w_top.add_node(slab, 1, translation_matrix(0.0, 0.0, -50.0))
    gm_top.set_top_volume(w_top)
    gm_top.close_geometry()
    g_top = Grid3D(origin_nm=(-50.0, -50.0, -69.0), spacing_nm=(20.0, 20.0, 16.0), shape=(6, 6, 5))
    cs_top = ChargingSolver.from_geometry(gm_top, grid=g_top)
    cs_top.deposit_charge(np.array([0.0, 0.0, 2.0]), charge_e=-35.0)
    q_top_leak = float(
        np.sum(cs_top.transport_model.net_charge_density_e_nm3()) * cs_top.grid.cell_volume_nm3
    )
    assert q_top_leak == pytest.approx(0.0, abs=1e-12)

    # RC1-BUG-3: add_floating_conductor validates capacitance_F & ref_V and refreshes _surface_straddle_mask
    flt_mask = np.zeros(cs_top.grid.shape, dtype=bool)
    flt_mask[2, 2, 4] = True
    assert bool(cs_top._surface_straddle_mask[2, 2, 4]) is True
    for bad_c in (math.nan, math.inf, -1e-15):
        with pytest.raises(ValueError):
            cs_top.add_floating_conductor(flt_mask, capacitance_F=bad_c)
    with pytest.raises(ValueError):
        cs_top.add_floating_conductor(flt_mask, ref_V=math.nan)
    cs_top.add_floating_conductor(flt_mask, capacitance_F=1e-15, ref_V=0.0)
    assert bool(cs_top._surface_straddle_mask[2, 2, 4]) is False


def test_t5_constants_schema_and_semiconductor_builders_reject_nonfinite() -> None:
    """BUG-11: constants.py helpers, schema.py dataclasses, and 7 semiconductor builders reject NaN/Inf."""
    from vsem_eb_ss.core import constants as C
    from vsem_eb_ss.core.schema import BeamEvent, ScanConfig, SEMImage
    from vsem_eb_ss.geometry.semiconductor import (
        ChamberBuilder,
        ContactHole,
        DefectParticle,
        MetalLine,
        Trench,
        Via,
        WaferStack,
    )

    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            C.energy_to_gamma(bad)
        with pytest.raises(ValueError):
            C.energy_to_beta(bad)
        with pytest.raises(ValueError):
            C.energy_to_speed_nm_ns(bad)
        with pytest.raises(ValueError):
            C.speed_nm_ns_to_energy_eV(bad)
        with pytest.raises(ValueError):
            C.de_broglie_wavelength_nm(bad)
        with pytest.raises(ValueError):
            C.electrons_per_pixel(bad, 10.0)
        with pytest.raises(ValueError):
            C.scan_rate_MHz_to_dwell_ns(bad)
        with pytest.raises(ValueError):
            C.dwell_ns_to_scan_rate_MHz(bad)
        with pytest.raises(ValueError):
            C.atomic_number_density_nm3(bad, 28.0)

    with pytest.raises(ValueError):
        ScanConfig(nx=4, ny=4, pixel_size_nm=math.nan, dwell_time_ns=10.0)
    with pytest.raises(ValueError):
        ScanConfig(nx=4, ny=4, pixel_size_nm=2.0, dwell_time_ns=math.inf)
    with pytest.raises(ValueError):
        BeamEvent(0, 0, 0, 0.0, np.zeros(3), np.array([0, 0, -1.0]), math.nan, 100.0, 10.0)
    with pytest.raises(ValueError):
        SEMImage({"ETD": np.zeros((2, 2))}, math.nan, 10.0, 100.0, 1)

    with pytest.raises(ValueError):
        WaferStack(layers=[("Si", math.nan)])
    with pytest.raises(ValueError):
        Trench(width_nm=math.nan)
    with pytest.raises(ValueError):
        Via(diameter_nm=math.nan)
    with pytest.raises(ValueError):
        ContactHole(depth_nm=math.nan)
    with pytest.raises(ValueError):
        MetalLine(width_nm=math.nan)
    with pytest.raises(ValueError):
        DefectParticle(diameter_nm=math.nan)
    with pytest.raises(ValueError):
        ChamberBuilder(working_distance_nm=math.nan)


def test_t5_navigator_detects_boundary_at_exact_max_step_nm() -> None:
    """BUG-12: Navigator.find_next_boundary detects sibling interface at exact t == max_step_nm."""
    from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, Navigator, translation_matrix
    from vsem_eb_ss.materials import VACUUM, GeoMedium, get_material

    gm = GeoManager("exact_max_step")
    med_vac = GeoMedium(0, "Vac", VACUUM)
    med_si = GeoMedium(1, "Si", get_material("Si"))
    med_au = GeoMedium(2, "Au", get_material("Au"))
    world = GeoVolume("World", Box(100.0, 100.0, 100.0), med_vac)
    left = GeoVolume("Left", Box(20.0, 20.0, 20.0), med_si)
    right = GeoVolume("Right", Box(20.0, 20.0, 20.0), med_au)
    world.add_node(left, 1, translation_matrix(-10.0, 0.0, 0.0))
    world.add_node(right, 2, translation_matrix(+10.0, 0.0, 0.0))
    gm.set_top_volume(world)
    gm.close_geometry()

    nav = Navigator(gm)
    dist, _normal, _next_node, next_med = nav.find_next_boundary(
        np.array([-5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), max_step_nm=5.0
    )
    assert dist == pytest.approx(5.0, abs=1e-9)
    assert next_med == 2


# ===========================================================================
# PART 2 — Modules 1-3 Coverage Gaps (GAP-1 .. GAP-5)
# ===========================================================================


def test_t5_all_11_materials_temp_77_to_600K_energy_0p1eV_to_30keV_sweep() -> None:
    """GAP-1: All 11 canonical materials x (77, 300, 600 K) x (0.1..30000 eV) sweep."""
    from vsem_eb_ss.materials import CANONICAL_MATERIALS, MaterialCrossSections, get_material

    rng = np.random.default_rng(2026)
    temps = (77.0, 300.0, 600.0)
    energies = (0.1, 0.5, 5.0, 50.0, 1000.0, 30000.0)

    for name in CANONICAL_MATERIALS:
        mat = get_material(name)
        xs = MaterialCrossSections(mat)
        for temp in temps:
            for e_val in energies:
                imfp = xs.total_imfp_nm(e_val, temperature_K=temp)
                assert imfp > 0.0
                proc, dE, cos_th, phi, se_eV = xs.sample_scattering(
                    e_val, temperature_K=temp, rng=rng
                )
                assert math.isfinite(dE)
                assert math.isfinite(se_eV) and se_eV >= 0.0
                assert -1.0 <= cos_th <= 1.0
                assert 0.0 <= phi <= 2.0 * math.pi + 1e-12
                assert proc is not None


def test_t5_csg_coplanar_disjoint_cone_generator_and_safety_lower_bounds() -> None:
    """GAP-2: Coplanar CSG volumes, disjoint intersect, Cone apex/generator, L-poly, safety bounds."""
    from vsem_eb_ss.geometry import (
        Box,
        CompositeShape,
        Cone,
        ExtrudedPolygon,
        GeoManager,
        GeoVolume,
        Navigator,
        Tube,
        translation_matrix,
    )
    from vsem_eb_ss.materials import VACUUM, GeoMedium, get_material

    b1 = Box(20.0, 20.0, 20.0)
    b2 = Box(20.0, 20.0, 20.0)
    t_shift = translation_matrix(10.0, 0.0, 0.0)

    for op, expected_vol in (
        (CompositeShape.union(b1, b2, t_shift), 12000.0),
        (CompositeShape.subtract(b1, b2, t_shift), 4000.0),
        (CompositeShape.intersect(b1, b2, t_shift), 4000.0),
    ):
        mesh = op.to_trimesh()
        assert mesh.is_watertight
        assert float(mesh.volume) == pytest.approx(expected_vol, rel=1e-2)

    # Disjoint CompositeShape.intersect compiles cleanly into Navigator
    disjoint = CompositeShape.intersect(b1, b2, translation_matrix(100.0, 0.0, 0.0))
    gm = GeoManager("disjoint_csg")
    world = GeoVolume("World", Box(300.0, 300.0, 300.0), GeoMedium(0, "Vac", VACUUM))
    vol_d = GeoVolume("Disjoint", disjoint, GeoMedium(1, "Si", get_material("Si")))
    world.add_node(vol_d, 1)
    gm.set_top_volume(world)
    gm.close_geometry()
    nav = Navigator(gm)
    nid, mid = nav.locate_point(np.array([0.0, 0.0, 0.0]))
    assert nid == 0 and mid == 0

    def _first_boundary_dist(shape: Any, pos: np.ndarray, direction: np.ndarray, inside: bool) -> float:
        ivs = shape.ray_intervals(pos, direction)
        if inside:
            exits = [t1 for t0, t1 in ivs if t0 <= 1e-9 and t1 >= 0.0]
            return float(min(exits)) if exits else 0.0
        entries = [t0 for t0, t1 in ivs if t1 > 0.0 and t0 >= 0.0]
        return float(min(entries)) if entries else math.inf

    # Cone generator-parallel & apex rays
    cone = Cone(r_bot=10.0, r_top=0.0, dz=20.0)
    d_apex = _first_boundary_dist(cone, np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, -1.0]), False)
    assert d_apex == pytest.approx(10.0, abs=1e-6)
    gen_dir = np.array([-10.0, 0.0, 20.0])
    gen_dir /= np.linalg.norm(gen_dir)
    d_gen = _first_boundary_dist(cone, np.array([15.0, 0.0, -20.0]), gen_dir, False)
    assert math.isfinite(d_gen) or d_gen == math.inf

    # L-shape ExtrudedPolygon reflex-vertex ray
    l_poly = ExtrudedPolygon(
        np.array([[0, 0], [20, 0], [20, 10], [10, 10], [10, 20], [0, 20]], dtype=np.float64),
        dz=10.0,
    )
    assert l_poly.contains(np.array([5.0, 15.0, 0.0]))
    assert not l_poly.contains(np.array([15.0, 15.0, 0.0]))

    # Safety lower-bound invariant across hollow partial-phi Cone, reflex-phi hollow Tube, CompositeShape
    rng = np.random.default_rng(7)
    shapes = (
        Cone(r_bot=10.0, r_top=5.0, dz=20.0, r_in_bot=4.0, r_in_top=2.0, phi_min_deg=0.0, phi_max_deg=180.0),
        Tube(r_min=4.0, r_max=10.0, dz=20.0, phi_min_deg=0.0, phi_max_deg=270.0),
        CompositeShape.subtract(Box(20.0, 20.0, 20.0), Box(10.0, 10.0, 30.0)),
    )
    for shp in shapes:
        for _ in range(25):
            pt = rng.uniform(-15.0, 15.0, size=3)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            inside = shp.contains(pt)
            s = shp.safety(pt, inside=inside)
            dist = _first_boundary_dist(shp, pt, d, inside)
            assert s <= dist + 1e-6


def test_t5_em_fields_batch_parity_singleton_grid_and_relativistic_wien_balance() -> None:
    """GAP-3: evaluate vs evaluate_batch parity, (1,1,1) grid, and relativistic Wien E x B balance."""
    from vsem_eb_ss.core.constants import energy_to_speed_nm_ns
    from vsem_eb_ss.fields.em_fields import (
        CompositeEMField,
        DetectorEField,
        ExtractorField,
        GridPotentialEField,
        MagneticImmersionLens,
        RetardingField,
        UniformElectricField,
        UniformMagneticField,
    )
    from vsem_eb_ss.fields.lorentz import LorentzPusher

    comps = [
        UniformElectricField(E_V_nm=(1e-4, -2e-4, 3e-4)),
        UniformMagneticField(B_T=(0.0, 0.0, 0.2)),
        ExtractorField(E_ext_V_nm=1e-3, z_min_nm=0.0, z_max_nm=50.0),
        RetardingField(z_min_nm=0.0, z_max_nm=100.0, V_bottom_V=-50.0, V_top_V=0.0),
        MagneticImmersionLens(B0_T=0.5, a_nm=40.0, z0_nm=20.0),
        DetectorEField(center_nm=(200.0, 0.0, 100.0), radius_nm=20.0, bias_V=300.0),
        GridPotentialEField(
            origin_nm=(-10.0, -10.0, -10.0),
            spacing_nm=(10.0, 10.0, 10.0),
            potential_V=np.arange(27, dtype=np.float64).reshape(3, 3, 3),
        ),
    ]
    pts = np.array([[0.0, 0.0, 5.0], [5.0, -3.0, 12.0], [150.0, 10.0, 80.0]], dtype=np.float64)
    for comp in comps:
        eb, bb = comp.evaluate_batch(pts)
        for i, p in enumerate(pts):
            e1, b1 = comp.evaluate(p)
            assert np.allclose(eb[i], e1, atol=1e-12, rtol=1e-12)
            assert np.allclose(bb[i], b1, atol=1e-12, rtol=1e-12)

    # (1, 1, 1) singleton GridPotentialEField works cleanly
    gf1 = GridPotentialEField((0, 0, 0), (10, 10, 10), np.array([[[5.0]]]))
    e1, b1 = gf1.evaluate([0.0, 0.0, 0.0])
    assert np.allclose(e1, 0.0) and np.allclose(b1, 0.0)
    assert gf1.evaluate_potential([0.0, 0.0, 0.0]) == pytest.approx(5.0)

    # Relativistic Wien E x B balance (E_x = v_z * B_y * 1e-9 V/nm) at 10 eV & 20 keV
    b_y = 0.05
    for energy_eV in (10.0, 20000.0):
        vz = energy_to_speed_nm_ns(energy_eV)
        e_x = vz * b_y * 1.0e-9  # 1 V/nm == 1e9 V/m; v [m/s] * B [T] * 1e-9 == V/nm
        wien = CompositeEMField(
            [UniformElectricField(E_V_nm=(e_x, 0.0, 0.0)), UniformMagneticField(B_T=(0.0, b_y, 0.0))]
        )
        for method in ("boris", "rk45"):
            pusher = LorentzPusher(method=method)
            traj = pusher.push_trajectory(
                [0.0, 0.0, 0.0], [0.0, 0.0, vz], energy_eV, wien, t_max_ns=1.0e-3, dt_ns=1.0e-4
            )
            max_lat = float(np.max(np.hypot(traj.pos_nm[:, 0], traj.pos_nm[:, 1])))
            z_span = max(float(abs(traj.pos_nm[-1, 2] - traj.pos_nm[0, 2])), 1.0)
            max_de = float(np.max(np.abs(traj.energy_eV - energy_eV)) / energy_eV)
            assert max_lat / z_span < 1.0e-9
            assert max_de < 1.0e-10


def test_t5_poisson_solver_mode_parity_and_srh_charge_conservation() -> None:
    """GAP-4: Poisson direct vs cg vs bicgstab parity & pure SRH+recombination charge conservation."""
    from vsem_eb_ss.charging.poisson import Grid3D, PoissonSolver3D
    from vsem_eb_ss.charging.transport import ChargeTransportModel
    from vsem_eb_ss.materials import get_material

    grid = Grid3D(origin_nm=(0.0, 0.0, 0.0), spacing_nm=(10.0, 10.0, 10.0), shape=(6, 6, 6))
    eps_r = np.ones((6, 6, 6), dtype=np.float64)
    eps_r[:, :, :3] = 3.9
    flt = np.zeros((6, 6, 6), dtype=np.int32)
    flt[2:4, 2:4, 2:4] = 1
    rho = np.zeros((6, 6, 6), dtype=np.float64)
    rho[1, 1, 1] = -2.0e-4

    phi_direct = PoissonSolver3D(grid=grid, eps_r=eps_r, floating_id_grid=flt, solver="direct").solve(
        rho, floating_charges_e={1: 50.0}
    )
    phi_cg = PoissonSolver3D(
        grid=grid, eps_r=eps_r, floating_id_grid=flt, solver="cg", tol=1e-13
    ).solve(rho, floating_charges_e={1: 50.0})
    phi_bi = PoissonSolver3D(
        grid=grid, eps_r=eps_r, floating_id_grid=flt, solver="bicgstab", tol=1e-13
    ).solve(rho, floating_charges_e={1: 50.0})

    assert float(np.max(np.abs(phi_direct - phi_cg))) < 1e-10
    assert float(np.max(np.abs(phi_direct - phi_bi))) < 1e-10

    # Pure SRH + bimolecular recombination with zero conductivity conserves total net charge
    sio2_ins = dataclasses.replace(get_material("SiO2"), sigma_0_S_m=0.0, ric_k=0.0)
    tm = ChargeTransportModel(
        grid=grid,
        material_id_grid=np.ones((6, 6, 6), dtype=np.int32),
        material_map={1: sio2_ins},
        insulator_drift_mobility_factor=0.0,
    )
    tm.deposit_at_index(2, 2, 2, charge_e=-100.0, energy_dep_eV=500.0)
    tm.deposit_at_index(3, 3, 3, charge_e=+40.0, energy_dep_eV=200.0)
    q_before = float(np.sum(tm.net_charge_density_e_nm3()) * grid.cell_volume_nm3)

    ps_zero = PoissonSolver3D(grid=grid, eps_r=np.full((6, 6, 6), 3.9))
    tm.step_transport(ps_zero, dt_ns=1.0, temperature_K=300.0)
    q_after = float(np.sum(tm.net_charge_density_e_nm3()) * grid.cell_volume_nm3)
    assert abs(q_after - q_before) < 1e-12


def test_t5_acc_interleaved_duty_extremes_and_flood_polarity_switching() -> None:
    """GAP-5: ACC INTERLEAVED_BIAS duty 0.0/1.0, period rollover, and FLOOD_GUN polarity switching."""
    from vsem_eb_ss.acc.controller import ACCConfig, ACCController, ACCMode

    acc_0 = ACCController(
        ACCConfig(mode=ACCMode.INTERLEAVED_BIAS, frame_period_ns=100.0, extractor_duty_cycle=0.0)
    )
    acc_1 = ACCController(
        ACCConfig(mode=ACCMode.INTERLEAVED_BIAS, frame_period_ns=100.0, extractor_duty_cycle=1.0)
    )
    for t in (0.0, 25.0, 99.9, 100.0, 250.0):
        assert acc_0.step_phase(t, 0.0).phase_name == "suppressor"
        assert acc_1.step_phase(t, 0.0).phase_name == "extractor"

    acc_half = ACCController(
        ACCConfig(mode=ACCMode.INTERLEAVED_BIAS, frame_period_ns=100.0, extractor_duty_cycle=0.5)
    )
    assert acc_half.step_phase(0.0, 0.0).phase_name == "extractor"
    assert acc_half.step_phase(50.0, 0.0).phase_name == "suppressor"
    assert acc_half.step_phase(100.0, 0.0).phase_name == "extractor"

    acc_flood = ACCController(
        ACCConfig(mode=ACCMode.FLOOD_GUN, flood_trigger_threshold_V=5.0)
    )
    pos_act = acc_flood.step_phase(10.0, +20.0)
    neg_act = acc_flood.step_phase(20.0, -20.0)
    assert pos_act.flood_on and pos_act.flood_species == "electron"
    assert neg_act.flood_on and neg_act.flood_species == "ion"


# ===========================================================================
# PART 3 — Modules 4-6 & Security Bugs (B1 .. B8)
# ===========================================================================


def test_t5_check_secrets_notebook_attachments_ename_malformed_source_and_encrypted_key(
    repo_root: Path, tmp_path: Path
) -> None:
    """B1: check_secrets scans attachments/ename/custom keys, survives non-str source, detects ENCRYPTED key."""
    cs = _load_check_secrets_module(repo_root)

    # Assemble synthetic test tokens dynamically so ZERO literal secrets exist in source
    tok_att = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    tok_ename = "gh" + "o_" + "Z9y8X7w6V5u4T3s2R1q0P9o8"
    tok_top = "AKI" + "A" + "1234567890ABCDEF"
    tok_src = "AIz" + "a" + "SyDummySyntheticTestKey0123456"
    enc_pem = "-----BEGIN ENCRYPTED " + "PRIVATE KE" + "Y-----\nMII...\n"

    nb_payload = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "custom_top_secret": f"key={tok_top}",
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": ["x = 1\n", 42, f"\ny = '{tok_src}'\n"],
                "attachments": {"note.txt": {"text/plain": f"token={tok_att}"}},
                "outputs": [
                    {
                        "output_type": "error",
                        "ename": f"AuthError({tok_ename})",
                        "evalue": "clean",
                        "traceback": [],
                    }
                ],
            }
        ],
    }
    nb_path = tmp_path / "adversarial.ipynb"
    nb_path.write_text(json.dumps(nb_payload), encoding="utf-8")

    findings = cs.scan_notebook(nb_path)
    locs = [f.location for f in findings]
    assert any("attachments" in loc for loc in locs), f"Missed attachments: {locs}"
    assert any("ename" in loc for loc in locs), f"Missed output ename: {locs}"
    assert any("custom_top_secret" in loc for loc in locs), f"Missed custom top key: {locs}"
    assert any("source" in loc for loc in locs), f"Missed malformed source token: {locs}"
    # Redaction check: raw tokens never appear in Finding snippets or locations
    for f in findings:
        for raw in (tok_att, tok_ename, tok_top, tok_src):
            assert raw not in f.snippet and raw[4:] not in f.snippet
            assert raw not in f.location and raw[4:] not in f.location

    # L1 & RC2-I2-1: non-str before token in source list + all 5 notebook dict-key positions
    # (top_key, meta_key, nested_meta_key, cell_key, out_key) + descendant values under secret keys
    # + overlapping/multiple secrets in one dict key + mixed-list split token in outputs/metadata
    # + nonexistent-path exit-2 stderr with secret in path.
    tok_adj = "gh" + "p_" + "M1n2O3p4Q5r6S7t8U9v0W1x2"
    tok_top_key = "gh" + "p_" + "T1o2P3k4E5y6S7e8C9r0E1t2"
    tok_meta_key = "gh" + "o_" + "M1e2T3a4K5e6Y7s8E9c0R1e2"
    tok_nested_meta_key = "gh" + "u_" + "N1e2S3t4E5d6K7e8Y9s0E1c2"
    tok_desc_val = "gh" + "o_" + "D1e2S3c4V5a6L7u8E9s0E1c2"
    tok_cell_key = "github_" + "pat_" + "C1e2L3l4K5e6Y7s8E9c0R1e2T3"
    tok_out_key = "AKI" + "A" + "OUTKEY0123456789"
    tok_ov_inner = "gh" + "p_" + "O1v2E3r4L5a6P7i8N9n0E1r2"
    tok_ov_auth = "Authorizatio" + "n: Bearer 12345." + tok_ov_inner
    tok_ov_extra = "gh" + "o_" + "E1x2T3r4A5m6U7l8T9i0K1e2"
    tok_ov_key = f"{tok_ov_auth} {tok_ov_extra}"
    tok_split_a = "gh" + "p_"
    tok_split_b = "S1p2L3i4T5m6I7x8E9d0L1i2"
    tok_split_full = tok_split_a + tok_split_b
    tok_missing_path = "gh" + "p_" + "M1i2S3s4I5n6G7p8A9t0H1e2"
    all_l1_tokens = (
        tok_adj,
        tok_top_key,
        tok_meta_key,
        tok_nested_meta_key,
        tok_desc_val,
        tok_cell_key,
        tok_out_key,
        tok_ov_inner,
        tok_ov_auth,
        tok_ov_extra,
        tok_split_full,
        tok_missing_path,
    )

    nb_l1 = {
        "nbformat": 4,
        "nbformat_minor": 5,
        tok_top_key: tok_desc_val,
        "metadata": {
            tok_meta_key: "clean_meta_val",
            tok_ov_key: "clean_overlap_val",
            "deep": {
                tok_nested_meta_key: tok_desc_val,
            },
            "mixed_meta": [7, tok_split_a, tok_split_b],
        },
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": [42, tok_adj],
                tok_cell_key: tok_desc_val,
                "outputs": [
                    {
                        "output_type": "display_data",
                        tok_out_key: [tok_desc_val, 99, tok_split_a, tok_split_b],
                    }
                ],
            }
        ],
    }
    nb_l1_path = tmp_path / "adversarial_l1.ipynb"
    nb_l1_path.write_text(json.dumps(nb_l1), encoding="utf-8")
    l1_findings = cs.scan_notebook(nb_l1_path)

    # Expected findings:
    # 1 source (tok_adj) + 5 single dict keys + 3 overlapping/multi findings in tok_ov_key
    # (GITHUB_CLASSIC_PAT + GITHUB_OAUTH_TOKEN + AUTH_HEADER) + 4 descendant tok_desc_val
    # + 2 mixed-list split tokens (metadata.mixed_meta + outputs[0].<out_key>) = 15 findings
    assert len(l1_findings) == 15
    assert any(
        f.location.startswith("cell[0].source:") and f.rule_id == "GITHUB_CLASSIC_PAT"
        for f in l1_findings
    )
    assert any(
        ".<key>:" in f.location
        and not f.location.startswith(("metadata.", "cell["))
        and f.rule_id == "GITHUB_CLASSIC_PAT"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("metadata.")
        and ".deep." not in f.location
        and ".<key>:" in f.location
        and f.rule_id == "GITHUB_OAUTH_TOKEN"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("metadata.")
        and ".<key>:" in f.location
        and f.rule_id == "AUTH_HEADER"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("metadata.deep.")
        and ".<key>:" in f.location
        and f.rule_id == "GITHUB_USER_SERVER_TOKEN"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("metadata.deep.")
        and ".<key>" not in f.location
        and f.rule_id == "GITHUB_OAUTH_TOKEN"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("metadata.mixed_meta[1:3]:") and f.rule_id == "GITHUB_CLASSIC_PAT"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("cell[0].")
        and ".outputs[" not in f.location
        and ".<key>:" in f.location
        and f.rule_id == "GITHUB_FINE_GRAINED_PAT"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("cell[0].outputs[0].")
        and ".<key>:" in f.location
        and f.rule_id == "AWS_ACCESS_KEY"
        for f in l1_findings
    )
    assert any(
        f.location.startswith("cell[0].outputs[0].")
        and "[2:4]:" in f.location
        and f.rule_id == "GITHUB_CLASSIC_PAT"
        for f in l1_findings
    )
    assert (
        sum(
            1
            for f in l1_findings
            if ".<key>" not in f.location and f.rule_id == "GITHUB_OAUTH_TOKEN"
        )
        == 4
    )

    for f in l1_findings:
        assert "***" in f.snippet
        for raw in all_l1_tokens:
            assert raw not in f.path and raw[4:] not in f.path
            assert raw not in f.snippet and raw[4:] not in f.snippet
            assert raw not in f.location and raw[4:] not in f.location
        assert "12345." not in f.location

    # CLI default stderr AND CLI --json stdout must detect all 15 violations with zero raw leaks
    script_path = repo_root / "scripts" / "check_secrets.py"
    proc_default = subprocess.run(
        [sys.executable, str(script_path), "--mode", "paths", str(nb_l1_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_default.returncode == 1
    assert "FAILED: 15 secret/hygiene violation(s) found" in proc_default.stderr
    assert cs.scan_text(proc_default.stdout + proc_default.stderr, "cli") == []
    for raw in all_l1_tokens:
        assert raw not in proc_default.stderr and raw[4:] not in proc_default.stderr
        assert raw not in proc_default.stdout and raw[4:] not in proc_default.stdout
    assert "12345." not in proc_default.stderr

    proc_json = subprocess.run(
        [sys.executable, str(script_path), "--mode", "paths", "--json", str(nb_l1_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_json.returncode == 1
    parsed_json = json.loads(proc_json.stdout)
    assert parsed_json["scanned_files"] == 1
    assert len(parsed_json["findings"]) == 15
    assert cs.scan_text(proc_json.stdout + proc_json.stderr, "cli") == []
    for raw in all_l1_tokens:
        assert raw not in proc_json.stdout and raw[4:] not in proc_json.stdout
        assert raw not in proc_json.stderr and raw[4:] not in proc_json.stderr
    assert "12345." not in proc_json.stdout

    # CLI nonexistent-path & argparse exit-2 stderr must redact secrets embedded in CLI args/paths
    missing_secret_path = tmp_path / f"missing-{tok_missing_path}.ipynb"
    proc_missing = subprocess.run(
        [sys.executable, str(script_path), "--mode", "paths", str(missing_secret_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 2
    assert cs.scan_text(proc_missing.stdout + proc_missing.stderr, "cli") == []
    assert tok_missing_path not in proc_missing.stderr
    assert tok_missing_path[4:] not in proc_missing.stderr
    assert tok_missing_path not in proc_missing.stdout

    proc_bad_arg = subprocess.run(
        [sys.executable, str(script_path), "--mode", tok_missing_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_arg.returncode == 2
    assert cs.scan_text(proc_bad_arg.stdout + proc_bad_arg.stderr, "cli") == []
    assert tok_missing_path not in proc_bad_arg.stderr
    assert tok_missing_path[4:] not in proc_bad_arg.stderr

    # PKCS#8 ENCRYPTED PRIVATE KEY detection
    pem_findings = cs.scan_text(enc_pem, "key.pem")
    assert any(f.rule_id == "PRIVATE_KEY_HEADER" for f in pem_findings)

    # Binary file with NUL bytes does not crash
    bin_path = tmp_path / "blob.bin"
    bin_path.write_bytes(b"\x00\x01\x02" + tok_att.encode("ascii"))
    assert cs.scan_file(bin_path) == []

    # Malformed JSON .ipynb falls back to scan_text and catches embedded tokens
    bad_nb = tmp_path / "broken.ipynb"
    bad_nb.write_text("{not valid json: " + tok_att, encoding="utf-8")
    assert len(cs.scan_notebook(bad_nb)) >= 1


def test_t5_detectors_reject_nan_inf_negative_energy_and_quantize_no_warning() -> None:
    """B2 & RC2-2: InLens/ETD/BSE-SSD reject NaN/+Inf/negative energies; RC filter rejects NaN/+Inf; ADC 0 warnings."""
    from vsem_eb_ss.core.schema import ParticleSpecies, ScanConfig
    from vsem_eb_ss.detectors.base import (
        apply_dead_time,
        apply_rc_bandwidth_filter,
        quantize_adc_16bit,
    )
    from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
    from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
    from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector

    sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=50.0)
    rng = np.random.default_rng(1)

    # RC2-2: apply_rc_bandwidth_filter rejects NaN, +Inf, and negative tau_rc_ns
    for bad_tau in (math.nan, math.inf, -math.inf, -1.0):
        with pytest.raises(ValueError):
            apply_rc_bandwidth_filter(np.ones((2, 2)), sc, bad_tau)

    inlens = InLensDetector(
        InLensConfig(
            detector_id=1,
            retarding_grid_V=100.0,
            wien_enabled=True,
            wien_center_eV=5.0,
            wien_fwhm_eV=1.0,
            thermal_noise_enabled=False,
        )
    )
    assert inlens.transmission(math.nan, ParticleSpecies.SE1) == 0.0
    assert inlens.transmission(-50.0, ParticleSpecies.SE1) == 0.0
    assert inlens.transmission(math.inf, ParticleSpecies.SE1) == 0.0
    bad_inlens_hits = [
        _make_hit(0, detector_id=1, entry_energy_eV=math.nan),
        _make_hit(1, detector_id=1, entry_energy_eV=-50.0),
        _make_hit(2, detector_id=1, entry_energy_eV=math.inf),
    ]
    d_in = inlens.digitize(bad_inlens_hits, sc, rng=rng)
    assert int(d_in.n_hits.sum()) == 0

    etd = EverhartThornleyDetector(
        ETDConfig(detector_id=0, grid_bias_V=-50.0, thermal_noise_enabled=False)
    )
    assert etd.grid_collection_probability(math.nan, ParticleSpecies.BSE) == 0.0
    assert etd.grid_collection_probability(-5000.0, ParticleSpecies.BSE) == 0.0
    assert etd.grid_collection_probability(math.inf, ParticleSpecies.BSE) == 0.0
    bad_etd_hits = [
        _make_hit(0, detector_id=0, entry_energy_eV=math.nan, species=ParticleSpecies.BSE),
        _make_hit(1, detector_id=0, entry_energy_eV=-5000.0, species=ParticleSpecies.BSE),
        _make_hit(2, detector_id=0, entry_energy_eV=math.inf, species=ParticleSpecies.BSE),
    ]
    d_etd = etd.digitize(bad_etd_hits, sc, rng=rng)
    assert int(d_etd.n_hits.sum()) == 0

    bse = SegmentedBSEDetector(
        BSESSDConfig(
            detector_id=2,
            n_quadrants=1,
            n_rings=1,
            dead_time_ns=40.0,
            dark_current_pA=0.0,
            thermal_noise_enabled=False,
        )
    )
    bse_hits = [
        _make_hit(0, detector_id=2, segment_id=0, entry_energy_eV=math.nan, tof_ns=1.0, species=ParticleSpecies.BSE),
        _make_hit(1, detector_id=2, segment_id=0, entry_energy_eV=10000.0, tof_ns=2.0, species=ParticleSpecies.BSE),
    ]
    d_bse = bse.digitize(bse_hits, sc, rng=rng)
    assert int(d_bse.n_hits.sum()) == 1
    assert d_bse.dead_time_lost_hits == 0

    # apply_dead_time drops NaN tof_ns and OOB pixel keys (when scan_config is passed) cleanly
    acc, lost = apply_dead_time(
        [_make_hit(0, tof_ns=math.nan), _make_hit(1, tof_ns=1.0)], dead_time_ns=20.0
    )
    assert len(acc) == 1 and acc[0].hit_id == 1 and lost == 0
    acc_oob, lost_oob = apply_dead_time(
        [_make_hit(0, ix=99, iy=99, tof_ns=0.1), _make_hit(1, ix=0, iy=0, tof_ns=0.2)],
        dead_time_ns=40.0,
        scan_config=sc,
    )
    assert [h.hit_id for h in acc_oob] == [1] and lost_oob == 0

    # quantize_adc_16bit emits zero RuntimeWarnings on NaN / Inf
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        counts, sat = quantize_adc_16bit(np.array([[math.nan, -math.inf], [5.0, math.inf]]))
    assert not any(issubclass(w.category, RuntimeWarning) for w in rec)
    assert counts[0, 0] == 0 and counts[1, 1] == 65535 and bool(sat[1, 1]) is True


def test_t5_detectors_oob_pixel_hits_do_not_steal_dead_time_including_redigitize(
    tmp_path: Path,
) -> None:
    """B3: OOB pixel hits filtered before apply_dead_time across ETD, InLens, BSE-SSD, and redigitize."""
    from vsem_eb_ss.core.schema import ParticleSpecies, ScanConfig
    from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
    from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
    from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
    from vsem_eb_ss.pipeline.io import SimResult, save_parquet
    from vsem_eb_ss.pipeline.runner import SimulationPipeline

    sc = ScanConfig(nx=4, ny=4, pixel_size_nm=5.0, dwell_time_ns=50.0)
    rng = np.random.default_rng(3)

    etd = EverhartThornleyDetector(ETDConfig(detector_id=0, dead_time_ns=40.0, thermal_noise_enabled=False))
    d_etd = etd.digitize(
        [_make_hit(0, detector_id=0, ix=99, iy=99, tof_ns=0.1), _make_hit(1, detector_id=0, ix=0, iy=0, tof_ns=0.2)],
        sc,
        rng=rng,
    )
    assert int(d_etd.n_hits[0, 0]) == 1 and d_etd.dead_time_lost_hits == 0
    assert d_etd.metadata["accepted_hits"] == int(d_etd.n_hits.sum())

    inlens = InLensDetector(InLensConfig(detector_id=1, dead_time_ns=40.0, thermal_noise_enabled=False))
    d_in = inlens.digitize(
        [_make_hit(0, detector_id=1, ix=-1, iy=0, tof_ns=0.1), _make_hit(1, detector_id=1, ix=0, iy=0, tof_ns=0.2)],
        sc,
        rng=rng,
    )
    assert int(d_in.n_hits[0, 0]) == 1 and d_in.dead_time_lost_hits == 0
    assert d_in.metadata["accepted_hits"] == int(d_in.n_hits.sum())

    bse = SegmentedBSEDetector(
        BSESSDConfig(detector_id=2, n_quadrants=1, n_rings=1, dead_time_ns=40.0, thermal_noise_enabled=False)
    )
    d_bse = bse.digitize(
        [
            _make_hit(0, detector_id=2, ix=99, iy=99, entry_energy_eV=10000.0, tof_ns=0.1, species=ParticleSpecies.BSE),
            _make_hit(1, detector_id=2, ix=0, iy=0, entry_energy_eV=10000.0, tof_ns=0.2, species=ParticleSpecies.BSE),
        ],
        sc,
        rng=rng,
    )
    assert int(d_bse.n_hits[0, 0]) == 1 and d_bse.dead_time_lost_hits == 0
    assert d_bse.metadata["accepted_hits"] == int(d_bse.n_hits.sum())

    # Smaller-ROI redigitize from saved 8x8 hits must not lose pixel (0, 0) to OOB hit (7, 7)
    hits_path = tmp_path / "hits_8x8.parquet"
    save_parquet(
        hits_path,
        sim_result=SimResult(
            detector_hits=[
                _make_hit(0, detector_id=0, ix=7, iy=7, tof_ns=0.1),
                _make_hit(1, detector_id=0, ix=0, iy=0, tof_ns=0.2),
            ]
        ),
    )
    small_sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=50.0)
    img = SimulationPipeline().redigitize(
        hits_path,
        [ETDConfig(detector_id=0, dead_time_ns=40.0, thermal_noise_enabled=False)],
        small_sc,
    )
    assert float(img.channels["ETD"][0, 0]) > 0.0


def test_t5_export_trajectories_vtp_decimation_points_and_pointdata_lockstep(
    tmp_path: Path,
) -> None:
    """B4: export_trajectories_vtp slices Points and PointData (energy_eV, time_ns) identically."""
    from vsem_eb_ss.core.schema import ParticleSpecies, SimTrack
    from vsem_eb_ss.viz.exporters import export_trajectories_vtp

    ks = np.arange(11, dtype=np.float64)
    trk = SimTrack(
        track_id=0,
        parent_track_id=-1,
        event_id=0,
        generation=0,
        species=ParticleSpecies.PE,
        origin_volume_id=1,
        initial_energy_eV=1000.0,
        exit_energy_eV=0.0,
        path_length_nm=10.0,
        traj_pos_nm=np.column_stack([ks, np.zeros_like(ks), np.zeros_like(ks)]),
        traj_energy_eV=100.0 * ks,
        traj_time_ns=0.5 * ks,
    )
    vtp_path = tmp_path / "decimated.vtp"
    export_trajectories_vtp([trk], vtp_path, max_points_per_track=4)

    root = ET.parse(vtp_path).getroot()
    pts_el = root.find(".//Points/DataArray")
    en_el = root.find(".//PointData/DataArray[@Name='energy_eV']")
    tm_el = root.find(".//PointData/DataArray[@Name='time_ns']")
    assert pts_el is not None and en_el is not None and tm_el is not None

    pts_vals = np.fromstring(pts_el.text or "", sep=" ").reshape(-1, 3)
    en_vals = np.fromstring(en_el.text or "", sep=" ")
    tm_vals = np.fromstring(tm_el.text or "", sep=" ")
    xs = pts_vals[:, 0]
    assert np.allclose(en_vals, 100.0 * xs)
    assert np.allclose(tm_vals, 0.5 * xs)

    with pytest.raises(ValueError, match="max_points_per_track"):
        export_trajectories_vtp([trk], tmp_path / "bad.vtp", max_points_per_track=1)


def test_t5_bse_ssd_2_quadrant_split_detector_produces_nonzero_a_minus_b() -> None:
    """B5: 2-quadrant split BSE-SSD yields exact BSE_A_minus_B == BSE_SEG_0 - BSE_SEG_1."""
    from vsem_eb_ss.core.schema import ParticleSpecies, ScanConfig
    from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector

    sc = ScanConfig(nx=3, ny=3, pixel_size_nm=5.0, dwell_time_ns=50.0)
    bse2 = SegmentedBSEDetector(
        BSESSDConfig(
            detector_id=2,
            n_quadrants=2,
            n_rings=1,
            dead_time_ns=0.0,
            dark_current_pA=0.0,
            thermal_noise_enabled=False,
        )
    )
    hits = [
        _make_hit(0, detector_id=2, segment_id=0, ix=1, iy=1, entry_energy_eV=10000.0, species=ParticleSpecies.BSE)
    ]
    seg_digis = bse2.digitize_segments(hits, sc, rng=np.random.default_rng(7))
    chs = bse2.synthesize_channels(seg_digis)
    assert np.allclose(chs["BSE_A_minus_B"], chs["BSE_SEG_0"] - chs["BSE_SEG_1"])
    assert float(chs["BSE_A_minus_B"][1, 1]) > 0.0


def test_t5_beam_schema_transport_pipeline_and_lut_reject_nonfinite_and_invalid_temp(
    flat_si_wafer_geo: Any,
) -> None:
    """B6: BeamConfig, BeamScanner, TransportEngine, compile_materials, PipelineConfig, normalize_lut reject NaN/Inf/T<=0."""
    from vsem_eb_ss.beam.optics import BeamConfig
    from vsem_eb_ss.beam.scanner import BeamScanner
    from vsem_eb_ss.core.schema import ScanConfig
    from vsem_eb_ss.pipeline.imaging import normalize_lut
    from vsem_eb_ss.pipeline.runner import PipelineConfig
    from vsem_eb_ss.transport.engine import TransportEngine
    from vsem_eb_ss.transport.kernels_cpu import compile_materials

    for bad_kw in (
        {"beam_current_pA": math.nan},
        {"convergence_angle_rad": math.nan},
        {"convergence_angle_rad": math.inf},
        {"defocus_nm": math.inf},
        {"probe_diameter_nm": math.nan},
        {"emission_z_nm": math.inf},
    ):
        with pytest.raises(ValueError):
            BeamConfig(**bad_kw)

    sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=20.0)
    with pytest.raises(ValueError):
        BeamScanner(sc, temperature_K=-50.0)
    with pytest.raises(ValueError):
        BeamScanner(sc, temperature_K=math.nan)
    with pytest.raises(ValueError):
        BeamScanner(sc, frame_overhead_ns=math.inf)

    compiled = flat_si_wafer_geo.compile()
    for bad_t in (0.0, -10.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            compile_materials(compiled, temperature_K=bad_t)
        with pytest.raises(ValueError):
            TransportEngine().run(flat_si_wafer_geo, [], temperature_K=bad_t, backend="cpu")

    with pytest.raises(ValueError):
        PipelineConfig(scan_config=sc, beam_energy_eV=math.nan)
    with pytest.raises(ValueError):
        PipelineConfig(scan_config=sc, temperature_K=math.nan)
    with pytest.raises(ValueError):
        PipelineConfig(scan_config=sc, beam_z_nm=math.inf)

    img = np.array([[0.0, 1.0], [2.0, 3.0]])
    for bad_g in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            normalize_lut(img, gamma=bad_g)


def test_t5_cli_strict_json_beam_z_etd_bandwidth_image2d_and_io_consistency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """B7 & RC2-3: CLI strict RFC 8259 JSON, --beam-z nan, --etd-bandwidth 0, image2d & io (None, None) guards."""
    import tifffile

    from vsem_eb_ss import cli
    from vsem_eb_ss.core.schema import SEMImage
    from vsem_eb_ss.pipeline.io import SimResult, save_hdf5, save_parquet, save_root
    from vsem_eb_ss.viz.image2d import (
        plot_multichannel_sem,
        plot_sem_image,
        save_png,
        save_tiff16,
    )

    # 1. CLI 1x1 --json emits valid strict RFC 8259 JSON with no Infinity/NaN
    rc = cli.main(
        [
            "run",
            "--geometry",
            "wafer",
            "--no-chamber",
            "--nx",
            "1",
            "--ny",
            "1",
            "--detectors",
            "etd",
            "--json",
        ]
    )
    out_1x1 = capsys.readouterr().out
    assert rc == 0

    def _reject_const(token: str) -> Any:
        raise ValueError(f"Non-RFC8259 JSON constant: {token}")

    parsed = json.loads(out_1x1, parse_constant=_reject_const)
    assert "snr_by_channel" in parsed

    # 2. CLI --beam-z nan exits 2
    rc_nan = cli.main(["run", "--geometry", "wafer", "--no-chamber", "--beam-z", "nan"])
    capsys.readouterr()
    assert rc_nan == 2

    # 3. CLI redigitize --etd-bandwidth 0 succeeds (exit 0)
    hits_file = tmp_path / "hits.parquet"
    save_parquet(hits_file, sim_result=SimResult(detector_hits=[_make_hit(0, detector_id=0)]))
    rc_bw = cli.main(
        ["redigitize", "--hits", str(hits_file), "--nx", "2", "--ny", "2", "--etd-bandwidth", "0"]
    )
    capsys.readouterr()
    assert rc_bw == 0

    # 4. image2d.py validates percentiles/gamma, empty arrays, pixel_size_nm, & strict TIFF JSON metadata
    with pytest.raises(ValueError):
        plot_sem_image(np.ones((4, 4)), low_percentile=90.0, high_percentile=10.0, gamma=1.0)
    with pytest.raises(ValueError):
        plot_sem_image(np.ones((4, 4)), low_percentile=0.0, high_percentile=100.0, gamma=-1.0)
    with pytest.raises(ValueError):
        plot_sem_image(np.empty((0, 0), dtype=np.float64))
    for bad_px in (math.nan, math.inf, -2.0, 0.0):
        with pytest.raises(ValueError):
            plot_sem_image(np.ones((2, 2), dtype=np.float64), pixel_size_nm=bad_px)
        with pytest.raises(ValueError):
            save_png(np.ones((2, 2), dtype=np.float64), tmp_path / "bad.png", pixel_size_nm=bad_px)
    with pytest.raises(ValueError):
        save_tiff16(np.empty((0, 0), dtype=np.float64), tmp_path / "empty.tif")
    with pytest.raises(ValueError):
        save_tiff16(np.ones((2, 2), dtype=np.float64), tmp_path / "inf.tif", pixel_size_nm=math.inf)

    # RC2-I2-L1: plot_multichannel_sem rejects empty channels and invalid pixel_size_nm upfront
    for empty_shape in ((0, 0), (0, 5), (5, 0)):
        sem_empty = SEMImage(
            channels={"ETD": np.empty(empty_shape, dtype=np.float64)},
            pixel_size_nm=2.0,
            dwell_time_ns=20.0,
            scan_rate_MHz=50.0,
            frame_count=1,
        )
        for show_sb in (False, True):
            with pytest.raises(ValueError):
                plot_multichannel_sem(sem_empty, show_scale_bar=show_sb)
    for bad_px in (math.nan, math.inf, -math.inf, 0.0, -2.0):
        sem_bad_px = SEMImage(
            channels={"ETD": np.ones((2, 2), dtype=np.float64)},
            pixel_size_nm=2.0,
            dwell_time_ns=20.0,
            scan_rate_MHz=50.0,
            frame_count=1,
        )
        sem_bad_px.pixel_size_nm = bad_px
        with pytest.raises(ValueError):
            plot_multichannel_sem(sem_bad_px, show_scale_bar=False)

    # L4: save_tiff16 sanitizes non-finite custom metadata into strict RFC 8259 JSON
    sem_meta_nan = SEMImage(
        channels={"ETD": np.ones((2, 2), dtype=np.float64)},
        pixel_size_nm=2.0,
        dwell_time_ns=20.0,
        scan_rate_MHz=50.0,
        frame_count=1,
        metadata={"custom_nan": math.nan, "custom_inf": math.inf},
    )
    tif_nan = save_tiff16(sem_meta_nan, tmp_path / "meta_sanitized.tif")
    with tifffile.TiffFile(str(tif_nan)) as tf:
        desc_str = tf.pages[0].description
    desc_parsed = json.loads(desc_str, parse_constant=_reject_const)
    assert desc_parsed["pixel_size_nm"] == 2.0

    # 5. io.py save_root / save_hdf5 / save_parquet all reject (None, None)
    with pytest.raises(ValueError):
        save_root(tmp_path / "none.root", None, None)
    with pytest.raises(ValueError):
        save_hdf5(tmp_path / "none.h5", None, None)
    with pytest.raises(ValueError):
        save_parquet(tmp_path / "none.parquet", None, None)


def test_t5_beam_optics_astigmatism_psf_vs_spot_sigma_exact_rms_identity() -> None:
    """B8: Lock exact RMS radius identity between psf_breakdown and spot_sigma_xy_nm(0.0)."""
    from vsem_eb_ss.beam.optics import BeamConfig, BeamOptics

    opt = BeamOptics(BeamConfig(defocus_nm=0.0, astigmatism_nm=500.0, astigmatism_angle_deg=25.0))
    psf = opt.psf_breakdown()
    sx, sy = opt.spot_sigma_xy_nm(0.0)
    assert psf.d_major_nm > psf.d_minor_nm
    assert sx == pytest.approx(sy, rel=1e-12)
    assert math.hypot(psf.sigma_major_nm, psf.sigma_minor_nm) == pytest.approx(
        math.hypot(sx, sy), rel=1e-12
    )


# ===========================================================================
# PART 4 — Modules 4-6 Coverage Gaps (G1 .. G5)
# ===========================================================================


def test_t5_scan_patterns_edge_shapes_parity_and_monotonic_timestamps() -> None:
    """G1: All 6 ScanPatterns x edge shapes x strides: bijection, parity, monotonic timestamps."""
    from vsem_eb_ss.beam.scanner import BeamScanner
    from vsem_eb_ss.beam.scanner import pixel_scan_order as scanner_order
    from vsem_eb_ss.core.schema import ScanConfig, ScanPattern
    from vsem_eb_ss.detectors.base import pixel_scan_order as detector_order

    shapes = ((1, 1), (1, 5), (5, 1), (3, 4), (4, 3))
    for pattern in ScanPattern:
        for nx, ny in shapes:
            for stride in (1, 2, 5):
                sc = ScanConfig(
                    nx=nx,
                    ny=ny,
                    pixel_size_nm=0.1 if (nx == 1) else 10.0,
                    dwell_time_ns=1.25 if (ny == 1) else 100.0,  # 800 MHz vs 10 MHz
                    pattern=pattern,
                    n_frames=2 if pattern == ScanPattern.MULTI_FRAME else 1,
                    flyback_time_ns=5.0,
                    interlace_stride=stride,
                    seed=17,
                )
                ord_s = scanner_order(sc)
                ord_d = detector_order(sc)
                assert np.array_equal(ord_s, ord_d)
                assert ord_s.shape == (nx * ny, 2)
                assert len({(int(x), int(y)) for x, y in ord_s}) == nx * ny

                scanner = BeamScanner(
                    sc, frame_overhead_ns=10.0, fixed_electrons_per_pixel=1
                )
                events = scanner.generate()
                times = [ev.scan_time_ns for ev in events]
                assert len(times) == nx * ny * sc.n_frames
                assert all(times[i] < times[i + 1] for i in range(len(times) - 1))


def test_t5_transport_extreme_energies_grazing_genealogy_and_cudasim_nonconvex_parity(
    flat_si_wafer_geo: Any, repo_root: Path
) -> None:
    """G2 & RC2-1: 5 eV/30 keV/88 deg grazing, max_steps=0, genealogy invariants, and CUDASIM Tube parity."""
    from vsem_eb_ss.core.schema import BeamEvent
    from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, Tube, translation_matrix
    from vsem_eb_ss.materials import VACUUM, GeoMedium, get_material
    from vsem_eb_ss.transport.engine import TransportEngine

    # 1. Extreme energies & 88-deg grazing + genealogy & trajectory invariants
    theta_rad = math.radians(88.0)
    grazing_dir = np.array([math.sin(theta_rad), 0.0, -math.cos(theta_rad)], dtype=np.float64)
    events = [
        BeamEvent(0, 0, 0, 0.0, np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, -1.0]), 5.0, 100.0, 10.0),
        BeamEvent(1, 0, 0, 1.0, np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, -1.0]), 30000.0, 100.0, 10.0),
        BeamEvent(2, 0, 0, 2.0, np.array([-30.0, 0.0, 2.0]), grazing_dir, 1000.0, 100.0, 10.0),
    ]
    res = TransportEngine(seed=123).run(
        flat_si_wafer_geo, events, record_trajectories=True, backend="cpu"
    )
    assert len(res.tracks) >= 3
    id_map = {t.track_id: t for t in res.tracks}
    assert sorted(id_map.keys()) == list(range(len(res.tracks)))
    for t in res.tracks:
        if t.parent_track_id == -1:
            assert t.generation == 0
        else:
            assert t.parent_track_id in id_map
            assert t.generation == id_map[t.parent_track_id].generation + 1
        assert t.traj_pos_nm is not None and t.traj_pos_nm.shape[0] >= 2
        assert np.all(np.isfinite(t.traj_pos_nm))
        assert t.traj_time_ns is not None and np.all(np.diff(t.traj_time_ns) >= -1e-15)

    # 2. max_steps_per_particle=0 forced termination
    res_zero = TransportEngine(max_steps_per_particle=0, seed=123).run(
        flat_si_wafer_geo, events[:1], backend="cpu"
    )
    assert len(res_zero.tracks) == 1

    # 3. Fast 4-PE CPU (in-process warm JIT) vs NUMBA_ENABLE_CUDASIM=1 (subprocess) parity on non-convex Tube
    gm_tube = GeoManager("tube_parity")
    w_t = GeoVolume("World", Box(300.0, 300.0, 300.0), GeoMedium(0, "Vac", VACUUM))
    t_vol = GeoVolume("SiTube", Tube(r_min=10.0, r_max=40.0, dz=40.0), GeoMedium(1, "Si", get_material("Si")))
    d_vol = GeoVolume(
        "Det",
        Box(200.0, 200.0, 10.0),
        GeoMedium(2, "Det", get_material("Au"), is_sensitive_detector=True, detector_id=0),
    )
    w_t.add_node(t_vol, 1, translation_matrix(0.0, 0.0, -20.0))
    w_t.add_node(d_vol, 2, translation_matrix(0.0, 0.0, 80.0))
    gm_tube.set_top_volume(w_t)
    gm_tube.close_geometry()
    th_p = math.radians(82.0)
    evs_tube = [
        BeamEvent(0, 0, 0, 0.0, np.array([25.0, 0.0, 20.0]), np.array([0.0, 0.0, -1.0]), 5.0, 100.0, 10.0),
        BeamEvent(1, 0, 0, 1.0, np.array([25.0, 0.0, 20.0]), np.array([0.0, 0.0, -1.0]), 500.0, 100.0, 10.0),
        BeamEvent(2, 0, 0, 2.0, np.array([25.0, 0.0, 20.0]), np.array([0.0, 0.0, -1.0]), 2000.0, 100.0, 10.0),
        BeamEvent(
            3,
            0,
            0,
            3.0,
            np.array([12.0, 0.0, 2.0]),
            np.array([math.sin(th_p), 0.0, -math.cos(th_p)]),
            1000.0,
            100.0,
            10.0,
        ),
    ]
    r_cpu = TransportEngine(seed=77).run(
        gm_tube, evs_tube, backend="cpu", record_trajectories=True
    )

    probe_code = (
        "import json, math, numpy as np\n"
        "from vsem_eb_ss.core.schema import BeamEvent\n"
        "from vsem_eb_ss.geometry import Box, GeoManager, GeoVolume, Tube, translation_matrix\n"
        "from vsem_eb_ss.materials import VACUUM, GeoMedium, get_material\n"
        "from vsem_eb_ss.transport.engine import TransportEngine\n"
        "gm = GeoManager('tube_parity')\n"
        "w = GeoVolume('World', Box(300, 300, 300), GeoMedium(0, 'Vac', VACUUM))\n"
        "t = GeoVolume('SiTube', Tube(r_min=10.0, r_max=40.0, dz=40.0), GeoMedium(1, 'Si', get_material('Si')))\n"
        "d = GeoVolume('Det', Box(200, 200, 10), GeoMedium(2, 'Det', get_material('Au'), is_sensitive_detector=True, detector_id=0))\n"
        "w.add_node(t, 1, translation_matrix(0, 0, -20))\n"
        "w.add_node(d, 2, translation_matrix(0, 0, 80))\n"
        "gm.set_top_volume(w); gm.close_geometry()\n"
        "th = math.radians(82.0)\n"
        "evs = [\n"
        "  BeamEvent(0,0,0,0.0, np.array([25.,0.,20.]), np.array([0.,0.,-1.]), 5.0, 100., 10.),\n"
        "  BeamEvent(1,0,0,1.0, np.array([25.,0.,20.]), np.array([0.,0.,-1.]), 500.0, 100., 10.),\n"
        "  BeamEvent(2,0,0,2.0, np.array([25.,0.,20.]), np.array([0.,0.,-1.]), 2000.0, 100., 10.),\n"
        "  BeamEvent(3,0,0,3.0, np.array([12.,0.,2.]), np.array([math.sin(th),0.,-math.cos(th)]), 1000.0, 100., 10.),\n"
        "]\n"
        "r_sim = TransportEngine(seed=77).run(gm, evs, backend='cuda', record_trajectories=True)\n"
        "print(json.dumps({'backend': r_sim.metadata.get('active_backend'), 'sim_t': len(r_sim.tracks), "
        "'sim_h': len(r_sim.detector_hits), "
        "'sim_e': [round(t.exit_energy_eV, 8) for t in r_sim.tracks], "
        "'sim_sp': [int(t.species) for t in r_sim.tracks], "
        "'sim_pts': [int(t.traj_pos_nm.shape[0]) if t.traj_pos_nm is not None else 0 for t in r_sim.tracks]}))\n"
    )
    env = dict(os.environ)
    env["NUMBA_ENABLE_CUDASIM"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["backend"] in ("cuda", "cudasim")
    assert len(r_cpu.tracks) == data["sim_t"]
    assert len(r_cpu.detector_hits) == data["sim_h"]
    assert [round(t.exit_energy_eV, 8) for t in r_cpu.tracks] == data["sim_e"]
    assert [int(t.species) for t in r_cpu.tracks] == data["sim_sp"]
    assert [
        int(t.traj_pos_nm.shape[0]) if t.traj_pos_nm is not None else 0 for t in r_cpu.tracks
    ] == data["sim_pts"]


def test_t5_detector_dead_time_exact_boundary_multiring_bse_and_wien_extremes() -> None:
    """G3: Exact t == busy_until dead-time boundary, empty combine_segment_digis, multi-ring BSE, Wien extremes."""
    from vsem_eb_ss.core.schema import ParticleSpecies, ScanConfig
    from vsem_eb_ss.detectors.base import apply_dead_time
    from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
    from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector

    # Exact t == busy_until boundary (dead_time=10: t=0 -> busy=10; t=10 accepted; t=15 lost; t=20 accepted in non_para, lost in para)
    hits_dt = [
        _make_hit(0, tof_ns=0.0),
        _make_hit(1, tof_ns=10.0),
        _make_hit(2, tof_ns=15.0),
        _make_hit(3, tof_ns=20.0),
    ]
    acc_np, lost_np = apply_dead_time(hits_dt, dead_time_ns=10.0, mode="non_paralyzable")
    acc_p, lost_p = apply_dead_time(hits_dt, dead_time_ns=10.0, mode="paralyzable")
    assert [h.hit_id for h in acc_np] == [0, 1, 3] and lost_np == 1
    assert [h.hit_id for h in acc_p] == [0, 1] and lost_p == 2

    # Empty combine_segment_digis({}) returns valid zero DetectorDigi
    sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=20.0)
    bse_mr = SegmentedBSEDetector(
        BSESSDConfig(detector_id=2, n_quadrants=4, n_rings=2, dead_time_ns=0.0, dark_current_pA=0.0, thermal_noise_enabled=False)
    )
    empty_comb = bse_mr.combine_segment_digis({}, sc)
    assert int(empty_comb.n_hits.sum()) == 0

    # Multi-ring (n_rings=2) & n_quadrants in (1, 4, 6)
    for nq, nr in ((1, 1), (4, 2), (6, 1)):
        det = SegmentedBSEDetector(
            BSESSDConfig(detector_id=2, n_quadrants=nq, n_rings=nr, dead_time_ns=0.0, dark_current_pA=0.0, thermal_noise_enabled=False)
        )
        segs = det.digitize_segments(
            [_make_hit(0, detector_id=2, segment_id=0, entry_energy_eV=10000.0, species=ParticleSpecies.BSE)],
            sc,
            rng=np.random.default_rng(5),
        )
        chs = det.synthesize_channels(segs)
        assert "BSE_A_plus_B" in chs and "BSE_RING_0" in chs
        if nr == 2:
            assert "BSE_RING_1" in chs
        if nq >= 2:
            assert "BSE_A_minus_B" in chs

    # Wien extremes & step retarding cutoff (retarding_resolution_eV=0.0)
    in_step = InLensDetector(
        InLensConfig(retarding_grid_V=10.0, retarding_resolution_eV=0.0)
    )
    assert in_step.retarding_transmission(9.99) == 0.0
    assert in_step.retarding_transmission(10.0) == 1.0

    with pytest.raises(ValueError, match="wien_B_T"):
        InLensConfig(wien_enabled=True, wien_B_T=0.0, wien_E_V_nm=1e-4)
    in_wien_off = InLensDetector(InLensConfig(wien_enabled=False))
    assert in_wien_off.effective_wien_center_eV is None
    assert in_wien_off.wien_transmission(5.0) == 1.0
    in_wien_e0 = InLensDetector(InLensConfig(wien_enabled=True, wien_B_T=0.1, wien_E_V_nm=0.0))
    assert in_wien_e0.effective_wien_center_eV == 0.0


def test_t5_io_corrupt_files_partial_trajectories_and_snr_dqe_edge_cases(
    tmp_path: Path,
) -> None:
    """G4: 0-byte/corrupt files, unknown ext/wrong schema, partial trajectories, SNR/DQE edge cases."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from vsem_eb_ss.core.schema import ParticleSpecies, SimTrack
    from vsem_eb_ss.pipeline.imaging import compute_dqe, compute_snr
    from vsem_eb_ss.pipeline.io import (
        SimResult,
        load_hdf5,
        load_hits,
        load_parquet,
        load_root,
        save_hdf5,
        save_parquet,
        save_root,
    )

    corrupt_exc = (OSError, ValueError, RuntimeError, KeyError, pa.ArrowInvalid)
    # 0-byte & corrupt files across all 3 formats
    for ext, loader in ((".root", load_root), (".h5", load_hdf5), (".parquet", load_parquet)):
        zpath = tmp_path / f"zero{ext}"
        zpath.write_bytes(b"")
        with pytest.raises(corrupt_exc):
            loader(zpath)
        cpath = tmp_path / f"corrupt{ext}"
        cpath.write_bytes(b"NOT_A_VALID_FILE_HEADER_12345")
        with pytest.raises(corrupt_exc):
            loader(cpath)

    # Unknown extension & wrong-schema Parquet in load_hits
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hits(csv_path)

    wrong_pq = tmp_path / "wrong.parquet"
    pq.write_table(pa.table({"foo": [1, 2]}), wrong_pq)
    with pytest.raises((KeyError, ValueError)):
        load_hits(wrong_pq)

    # Partial trajectory round-trips across .root, .h5, .parquet
    partial_tracks = [
        SimTrack(0, -1, 0, 0, ParticleSpecies.PE, 1, 1000.0, 0.0, 0.0, traj_pos_nm=np.empty((0, 3))),
        SimTrack(
            1, -1, 1, 0, ParticleSpecies.PE, 1, 1000.0, 500.0, 5.0,
            traj_pos_nm=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -5.0]]),
            traj_energy_eV=np.array([1000.0, 500.0]),
            traj_time_ns=None,
        ),
        SimTrack(
            2, -1, 2, 0, ParticleSpecies.PE, 1, 1000.0, 500.0, 5.0,
            traj_pos_nm=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -5.0]]),
            traj_energy_eV=None,
            traj_time_ns=np.array([0.0, 0.1]),
        ),
    ]
    sim_partial = SimResult(tracks=partial_tracks, detector_hits=[_make_hit(0)])
    for ext, saver, loader in (
        (".root", save_root, load_root),
        (".h5", save_hdf5, load_hdf5),
        (".parquet", save_parquet, load_parquet),
    ):
        fpath = tmp_path / f"partial{ext}"
        saver(fpath, sim_result=sim_partial)
        loaded_sim, _ = loader(fpath)
        assert len(loaded_sim.tracks) == 3

    # compute_snr & compute_dqe edge cases
    assert compute_snr(np.zeros((4, 4))) == 0.0
    assert compute_snr(np.full((4, 4), 5.0)) == math.inf
    assert compute_snr(np.array([[5.0]])) == math.inf
    assert compute_snr(np.empty((0, 0))) == 0.0
    # Rose zero-variance masks
    img_rose = np.array([[10.0, 10.0], [2.0, 2.0]])
    m_sig = np.array([[True, True], [False, False]])
    m_bg = ~m_sig
    assert compute_snr(img_rose, signal_mask=m_sig, background_mask=m_bg) == math.inf
    assert compute_dqe(np.zeros((4, 4)), mean_input_electrons=10.0) == 0.0


def test_t5_viz_1x1_micrograph_empty_3d_exports_and_cli_negative_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """G5: 1x1 SEMImage plotting/exports, empty 3D scene & VTP, and CLI negative checks."""
    from vsem_eb_ss import cli
    from vsem_eb_ss.core.schema import SEMImage
    from vsem_eb_ss.pipeline.io import save_parquet
    from vsem_eb_ss.viz.exporters import export_trajectories_vtp
    from vsem_eb_ss.viz.image2d import plot_multichannel_sem, plot_sem_image, save_png, save_tiff16
    from vsem_eb_ss.viz.scene3d import Scene3DBuilder, render_scene_html

    # 1x1 SEMImage plotting & TIFF/PNG exports
    sem1 = SEMImage(
        channels={"ETD": np.array([[42.0]], dtype=np.float64)},
        pixel_size_nm=2.0,
        dwell_time_ns=20.0,
        scan_rate_MHz=50.0,
        frame_count=1,
    )
    fig1 = plot_sem_image(sem1)
    assert fig1 is not None
    figm = plot_multichannel_sem(sem1)
    assert figm is not None
    assert save_tiff16(sem1, tmp_path / "one.tif").stat().st_size > 0
    assert save_png(sem1, tmp_path / "one16.png", bit_depth=16).stat().st_size > 0
    assert save_png(sem1, tmp_path / "one8.png", bit_depth=8, colormap="viridis").stat().st_size > 0

    # Empty 3D scene HTML & empty VTP XML
    empty_html = render_scene_html(Scene3DBuilder().build(), tmp_path / "empty_scene.html")
    assert empty_html.stat().st_size > 100
    empty_vtp = export_trajectories_vtp([], tmp_path / "empty.vtp")
    vtp_root = ET.parse(empty_vtp).getroot()
    piece = vtp_root.find(".//Piece")
    assert piece is not None and piece.attrib["NumberOfPoints"] == "0"

    # CLI negative checks: missing channel, invalid colormap, invalid YAML root/nested types
    data_pq = tmp_path / "img.parquet"
    save_parquet(data_pq, sem_image=sem1)
    assert cli.main(["export-image", "--input", str(data_pq), "--output", str(tmp_path / "x.png"), "--channel", "MISSING"]) == 2
    assert cli.main(["export-image", "--input", str(data_pq), "--output", str(tmp_path / "y.png"), "--colormap", "nonexistent_cmap_xyz"]) == 2
    capsys.readouterr()

    bad_yaml = tmp_path / "bad_root.yaml"
    bad_yaml.write_text("- not_a_mapping\n- item2\n", encoding="utf-8")
    assert cli.main(["run", "--config", str(bad_yaml)]) == 2
    capsys.readouterr()
