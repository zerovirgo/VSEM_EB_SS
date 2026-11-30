"""Tier 1 E2E tests — 3D EM Fields, Relativistic Lorentz Pusher, Charging, VC & ACC.

Covers PROJECT.md Features #14–#19 (isolated happy-path opaque-box contracts).
"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.tier1


def test_t1_composite_em_field_superposition_and_wien_balance() -> None:
    """Feature #14: 3D EM field superposition equals vector sum and satisfies Wien E/B = v_p."""
    import numpy as np

    from vsem_eb_ss.core.constants import ELECTRON_MASS_EV_C2, SPEED_OF_LIGHT_NM_NS
    from vsem_eb_ss.fields.em_fields import (
        CompositeEMField,
        ImmersionMagneticField,
        UniformElectricField,
        WienFilterField,
    )

    e_ext = UniformElectricField(E_V_nm=np.array([0.0, 0.0, 0.002]))
    b_imm = ImmersionMagneticField(B0_T=0.1, z0_nm=0.0, decay_length_nm=200.0)

    E0_eV = 1000.0
    gamma = 1.0 + E0_eV / ELECTRON_MASS_EV_C2
    beta = math.sqrt(1.0 - 1.0 / (gamma * gamma))
    v_p_nm_ns = beta * SPEED_OF_LIGHT_NM_NS  # nm/ns (1 nm/ns = 1 m/s)

    wien = WienFilterField(E0_pass_eV=E0_eV, B_T=0.05)

    comp = CompositeEMField([e_ext, b_imm])
    pos = np.array([10.0, -5.0, 50.0])
    E_tot, B_tot = comp.evaluate(pos, 0.0)
    E_1, B_1 = e_ext.evaluate(pos, 0.0)
    E_2, B_2 = b_imm.evaluate(pos, 0.0)
    assert np.allclose(E_tot, E_1 + E_2, atol=1e-12)
    assert np.allclose(B_tot, B_1 + B_2, atol=1e-12)

    E_w, B_w = wien.evaluate(np.array([0.0, 0.0, 0.0]), 0.0)
    assert np.linalg.norm(B_w) == pytest.approx(0.05, rel=1e-3)
    # 1 V/nm = 1e9 V/m; v_p in m/s = v_p_nm_ns -> E_w (V/m) / B_w (T) == v_p (m/s)
    ratio_m_s = (np.linalg.norm(E_w) * 1.0e9) / np.linalg.norm(B_w)
    assert ratio_m_s == pytest.approx(v_p_nm_ns, rel=1e-2)


def test_t1_boris_energy_conservation_and_rk45_electrostatic_push() -> None:
    """Feature #15: Relativistic Boris conserves energy in pure B; RK45 obeys work-energy in pure E."""
    import numpy as np

    from vsem_eb_ss.core.constants import ELECTRON_MASS_EV_C2, SPEED_OF_LIGHT_NM_NS
    from vsem_eb_ss.fields.em_fields import UniformElectricField, UniformMagneticField
    from vsem_eb_ss.fields.lorentz import LorentzPusher

    E0_eV = 10000.0
    gamma = 1.0 + E0_eV / ELECTRON_MASS_EV_C2
    beta = math.sqrt(1.0 - 1.0 / (gamma * gamma))
    v0 = beta * SPEED_OF_LIGHT_NM_NS

    # 1) Pure uniform B_z = 0.2 T with Boris pusher
    b_field = UniformMagneticField(B_T=np.array([0.0, 0.0, 0.2]))
    boris = LorentzPusher(method="boris")
    pos = np.array([0.0, 0.0, 0.0])
    vel = np.array([v0, 0.0, 0.0])
    energy = E0_eV
    t = 0.0
    dt = 1.0e-4  # ns
    positions = [pos.copy()]
    for _ in range(200):
        pos, vel, energy = boris.step(pos, vel, energy, b_field, dt, t)
        t += dt
        positions.append(pos.copy())

    assert abs(energy - E0_eV) / E0_eV < 1.0e-5, f"Boris energy drift too large: {energy} vs {E0_eV}"
    assert np.all(np.isfinite(pos))

    # 2) Pure uniform E_z = -0.01 V/nm with RK45 pusher
    Ez = -0.01  # V/nm; electron has q = -e so force F_z = -e E_z > 0 (accelerates in +z)
    e_field = UniformElectricField(E_V_nm=np.array([0.0, 0.0, Ez]))
    rk45 = LorentzPusher(method="rk45")
    pos_e = np.array([0.0, 0.0, 0.0])
    vel_e = np.array([0.0, 0.0, v0])
    en_e = E0_eV
    t_e = 0.0
    for _ in range(50):
        pos_e, vel_e, en_e = rk45.step(pos_e, vel_e, en_e, e_field, 1.0e-4, t_e)
        t_e += 1.0e-4

    expected_dE = -Ez * float(pos_e[2])  # q = -e -> dE (eV) = -E_z (V/nm) * dz (nm)
    assert (en_e - E0_eV) == pytest.approx(expected_dE, rel=5e-3)


def test_t1_poisson_3d_heterogeneous_dirichlet_and_floating_conductor() -> None:
    """Feature #16: 3D heterogeneous Poisson solver enforces Dirichlet & floating conductor BCs."""
    import numpy as np
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.charging.poisson import ChargingSolver

    solver = ChargingSolver(
        grid_shape=(16, 16, 16),
        domain_min_nm=(-80.0, -80.0, -80.0),
        domain_max_nm=(80.0, 80.0, 80.0),
    )
    # Mark lower half as SiO2 (eps_r=3.9) and a small floating conductor block
    eps_r = np.ones((16, 16, 16), dtype=np.float64)
    eps_r[:, :, :8] = 3.9
    solver.set_permittivity(eps_r)

    floating_mask = np.zeros((16, 16, 16), dtype=bool)
    floating_mask[6:10, 6:10, 4:8] = True
    solver.add_floating_conductor(floating_mask)

    # Deposit positive charge inside the floating conductor
    solver.deposit_charge(np.array([0.0, 0.0, -20.0]), charge_e=+50.0, energy_dep_eV=1000.0, dt_ns=1.0)
    phi = solver.update_fields(dt_ns=1.0, temperature_K=300.0)
    assert_finite(phi, "potential_3d_V")

    # Dirichlet bottom/top boundaries at 0 V
    assert np.allclose(phi[:, :, 0], 0.0, atol=1e-3)
    assert np.allclose(phi[:, :, -1], 0.0, atol=1e-3)

    # Positive charge produces positive potential and equipotential floating conductor
    float_vals = phi[floating_mask]
    assert float(np.mean(float_vals)) > 0.0
    assert float(np.std(float_vals)) < 1.0e-2, f"Floating conductor not equipotential: std={np.std(float_vals)}"


def test_t1_charge_transport_ric_poole_frenkel_fn_srh_conductivity() -> None:
    """Feature #17: RIC, Poole-Frenkel, Fowler-Nordheim conductivity and SRH detrapping."""
    from vsem_eb_ss.charging.transport import ChargeTransportModel
    from vsem_eb_ss.materials.library import get_material

    sio2 = get_material("SiO2")
    sig_dark = sio2.conductivity_S_m(300.0, dose_rate_Gy_s=0.0, e_field_V_nm=0.0)
    sig_ric = sio2.conductivity_S_m(300.0, dose_rate_Gy_s=1.0e8, e_field_V_nm=0.0)
    sig_pf = sio2.conductivity_S_m(300.0, dose_rate_Gy_s=0.0, e_field_V_nm=0.2)
    sig_fn = sio2.conductivity_S_m(300.0, dose_rate_Gy_s=0.0, e_field_V_nm=0.8)

    assert sig_ric > sig_dark, "RIC must increase conductivity under irradiation"
    assert sig_pf > sig_dark, "Poole-Frenkel must increase conductivity at 0.2 V/nm"
    assert sig_fn > sig_pf, "Fowler-Nordheim high-field conduction must exceed PF at 0.8 V/nm"

    model = ChargeTransportModel(material=sio2)
    rate_300 = model.srh_detrapping_rate_s(temperature_K=300.0)
    rate_500 = model.srh_detrapping_rate_s(temperature_K=500.0)
    assert rate_500 > rate_300 >= 0.0


def test_t1_voltage_contrast_pvc_avc_and_transient_ccvc() -> None:
    """Feature #18: PVC, AVC, and transient capacitive CCVC physical responses."""
    from vsem_eb_ss.charging.voltage_contrast import VoltageContrastModel

    vc = VoltageContrastModel()

    # PVC: floating via charges positively under sigma > 1 -> lower SE escape than grounded
    se_gnd = vc.se_escape_fraction(surface_potential_V=0.0, extractor_field_V_nm=0.001)
    se_float_pos = vc.se_escape_fraction(surface_potential_V=+5.0, extractor_field_V_nm=0.001)
    assert se_gnd > se_float_pos

    # AVC: external bias shifts effective SE kinetic energy by -e * V_bias
    e_shift_pos = vc.avc_energy_shift_eV(bias_V=+5.0)
    e_shift_neg = vc.avc_energy_shift_eV(bias_V=-5.0)
    assert e_shift_pos == pytest.approx(-5.0, abs=1e-6)
    assert e_shift_neg == pytest.approx(+5.0, abs=1e-6)

    # CCVC: transient voltage delta scales inversely with node capacitance
    dv_small_c = vc.ccvc_transient_voltage_V(injected_charge_C=1.0e-16, capacitance_F=1.0e-15, dwell_ns=50.0, R_leak_ohm=1.0e12)
    dv_large_c = vc.ccvc_transient_voltage_V(injected_charge_C=1.0e-16, capacitance_F=1.0e-14, dwell_ns=50.0, R_leak_ohm=1.0e12)
    assert abs(dv_small_c) > abs(dv_large_c)


def test_t1_acc_controller_flood_interleaved_bias_and_pid() -> None:
    """Feature #19: ACCController pre-scan flood, interleaved extractor/suppressor, and PID modes."""
    from vsem_eb_ss.acc.controller import ACCController

    # 1) Pre-scan flood mode
    acc_flood = ACCController(mode="flood", flood_duration_ns=100.0)
    act_early = acc_flood.step_phase(time_ns=20.0, current_surface_potential_V=5.0)
    act_late = acc_flood.step_phase(time_ns=200.0, current_surface_potential_V=5.0)
    assert act_early.flood_on is True
    assert act_late.flood_on is False

    # 2) Interleaved extractor/suppressor frames
    acc_inter = ACCController(mode="interleaved", period_ns=100.0)
    act_a = acc_inter.step_phase(time_ns=10.0, current_surface_potential_V=2.0)
    act_b = acc_inter.step_phase(time_ns=60.0, current_surface_potential_V=2.0)
    assert act_a.E_ext_V_nm * act_b.E_ext_V_nm < 0.0, "Interleaved mode must alternate extractor/suppressor sign"

    # 3) Closed-loop PID opposing surface potential error
    acc_pid = ACCController(mode="pid", setpoint_V=0.0)
    act_pos_err = acc_pid.step_phase(time_ns=10.0, current_surface_potential_V=+10.0)
    act_neg_err = acc_pid.step_phase(time_ns=20.0, current_surface_potential_V=-10.0)
    assert act_pos_err.E_ext_V_nm != act_neg_err.E_ext_V_nm or act_pos_err.V_ret_V != act_neg_err.V_ret_V
