"""Tier 2 E2E tests — EM Fields, Lorentz Pusher, Charging & ACC Boundary/Stability Cases.

Covers electron mirror reflection, dielectric breakdown clamping, extreme Wien
velocity ratios, zero-B Wien rejection, large charge chunks, and ACC bounds.
"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.tier2


def test_t2_electron_mirror_reflection_vs_leq_minus_e0() -> None:
    """Features #15, #18: 500 eV electron approaching -600 V surface reflects cleanly above z=0."""
    import numpy as np

    from vsem_eb_ss.core.constants import ELECTRON_MASS_EV_C2, SPEED_OF_LIGHT_NM_NS
    from vsem_eb_ss.fields.em_fields import UniformElectricField
    from vsem_eb_ss.fields.lorentz import LorentzPusher

    # Retarding electric field E_z = -6.0 V/nm over 100 nm -> Delta V = -600 V (repels electron upward)
    # Electron has q = -e -> F_z = -e E_z = +6 eV/nm (+z upward force)
    e_mirror = UniformElectricField(E_V_nm=np.array([0.0, 0.0, -6.0]))
    pusher = LorentzPusher(method="rk45")

    E0_eV = 500.0
    gamma = 1.0 + E0_eV / ELECTRON_MASS_EV_C2
    v0 = math.sqrt(1.0 - 1.0 / (gamma * gamma)) * SPEED_OF_LIGHT_NM_NS

    pos = np.array([0.0, 0.0, 100.0])
    vel = np.array([0.0, 0.0, -v0])
    energy = E0_eV
    t = 0.0
    z_min = float(pos[2])

    dt_ns = 5.0e-7  # t_turn ~ 1.256e-5 ns (~25 steps), round-trip ~ 50 steps
    reflected = False
    for _ in range(120):
        pos, vel, energy = pusher.step(pos, vel, energy, e_mirror, dt_ns, t)
        t += dt_ns
        assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and np.isfinite(energy)
        z_min = min(z_min, float(pos[2]))
        if vel[2] > 0.0 and pos[2] > 95.0:
            reflected = True
            break

    assert reflected, "Electron failed to reverse velocity and exit upward in mirror regime"
    assert 0.0 < z_min < 25.0, (
        f"Expected mirror turnaround near 16.67 nm (0 < z_min < 25 nm), got z_min={z_min:.3f} nm"
    )


def test_t2_dielectric_breakdown_clamp_prevents_kv_divergence() -> None:
    """Feature #17: Excessive charge in thin HfO2 triggers breakdown clamp rather than kV/nm divergence."""
    import numpy as np
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.charging.poisson import ChargingSolver
    from vsem_eb_ss.materials.library import get_material

    hfo2 = get_material("HfO2")
    solver = ChargingSolver(
        grid_shape=(12, 12, 12),
        domain_min_nm=(-12.0, -12.0, -12.0),
        domain_max_nm=(12.0, 12.0, 12.0),
        breakdown_field_V_nm=getattr(hfo2, "breakdown_field_V_nm", 0.5),
    )
    solver.deposit_charge(np.array([0.0, 0.0, 0.0]), charge_e=-1.0e6, energy_dep_eV=1.0e8, dt_ns=1.0)
    phi = solver.update_fields(dt_ns=1.0, temperature_K=300.0)
    assert_finite(phi, "breakdown clamped potential_3d_V")

    # Estimate max electric field magnitude on grid (spacing = 2.0 nm)
    gx, gy, gz = np.gradient(phi, 2.0)
    e_mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    assert float(np.max(e_mag)) < 50.0, f"Unphysical un-clamped field divergence: {np.max(e_mag)} V/nm"


def test_t2_wien_filter_extreme_velocity_ratio_adaptive_dt() -> None:
    """Features #14, #15: Wien filter passes 1 keV PE straight while cleanly deflecting 2 eV SE."""
    import numpy as np

    from vsem_eb_ss.core.constants import ELECTRON_MASS_EV_C2, SPEED_OF_LIGHT_NM_NS
    from vsem_eb_ss.fields.em_fields import WienFilterField
    from vsem_eb_ss.fields.lorentz import LorentzPusher

    wien = WienFilterField(E0_pass_eV=1000.0, B_T=0.05)
    pusher = LorentzPusher(method="boris")

    def _speed(e_ev: float) -> float:
        g = 1.0 + e_ev / ELECTRON_MASS_EV_C2
        return math.sqrt(1.0 - 1.0 / (g * g)) * SPEED_OF_LIGHT_NM_NS

    # Track 1 keV PE along +z
    pos_pe = np.array([0.0, 0.0, 0.0])
    vel_pe = np.array([0.0, 0.0, _speed(1000.0)])
    e_pe = 1000.0
    for i in range(100):
        pos_pe, vel_pe, e_pe = pusher.step(pos_pe, vel_pe, e_pe, wien, 1.0e-4, i * 1.0e-4)

    # Track 2 eV SE along +z
    pos_se = np.array([0.0, 0.0, 0.0])
    vel_se = np.array([0.0, 0.0, _speed(2.0)])
    e_se = 2.0
    for i in range(100):
        pos_se, vel_se, e_se = pusher.step(pos_se, vel_se, e_se, wien, 1.0e-4, i * 1.0e-4)

    assert np.all(np.isfinite(pos_pe)) and np.all(np.isfinite(pos_se))
    lat_pe = float(np.hypot(pos_pe[0], pos_pe[1]))
    lat_se = float(np.hypot(pos_se[0], pos_se[1]))
    assert lat_se > 5.0 * max(lat_pe, 1e-6), f"Wien filter did not separate SE ({lat_se}) from PE ({lat_pe})"


def test_t2_zero_magnetic_field_wien_mode_rejected() -> None:
    """Features #14, #25: Wien filter configured with B_T == 0 raises ValueError."""
    from vsem_eb_ss.fields.em_fields import WienFilterField

    with pytest.raises(ValueError):
        WienFilterField(E0_pass_eV=1000.0, B_T=0.0)


def test_t2_charging_solver_stability_under_large_charge_chunk() -> None:
    """Feature #16: Large single-step charge chunk (10^4 e) stays numerically finite."""
    import numpy as np
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.charging.poisson import ChargingSolver

    solver = ChargingSolver(
        grid_shape=(16, 16, 16),
        domain_min_nm=(-80.0, -80.0, -80.0),
        domain_max_nm=(80.0, 80.0, 80.0),
    )
    solver.deposit_charge(np.array([0.0, 0.0, -10.0]), charge_e=1.0e4, energy_dep_eV=1.0e6, dt_ns=5.0)
    phi = solver.update_fields(dt_ns=5.0, temperature_K=300.0)
    assert_finite(phi, "large-chunk potential_3d_V")


def test_t2_acc_controller_overflood_bounds_and_invalid_setpoint() -> None:
    """Feature #19: ACCController clamps extreme surface-potential errors and rejects invalid config."""
    import numpy as np

    from vsem_eb_ss.acc.controller import ACCController

    acc = ACCController(mode="pid", setpoint_V=0.0, max_E_ext_V_nm=0.05, max_V_ret_V=50.0)
    for vs in (+500.0, -500.0):
        act = acc.step_phase(time_ns=10.0, current_surface_potential_V=vs)
        assert np.isfinite(act.E_ext_V_nm) and np.isfinite(act.V_ret_V)
        assert abs(act.E_ext_V_nm) <= 0.05 + 1e-6
        assert abs(act.V_ret_V) <= 50.0 + 1e-6

    with pytest.raises(ValueError):
        ACCController(mode="pid", setpoint_V=float("nan"))
    with pytest.raises(ValueError):
        ACCController(mode="flood", flood_energy_eV=-10.0)
