"""Unit tests for Milestone M3: EM fields, Lorentz pusher, 3D charging, VC, and ACC."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vsem_eb_ss.acc import ACCAction, ACCConfig, ACCController, ACCMode
from vsem_eb_ss.charging import (
    BoundaryCondition,
    CCVCModel,
    ChargeTransportModel,
    ChargingSolver,
    DomainBCs,
    Grid3D,
    PoissonSolver3D,
    compute_dose_rate_Gy_s,
    fowler_nordheim_current_A_m2,
    poole_frenkel_factor,
    ric_conductivity_S_m,
    se_yield_modulation,
    srh_trap_detrap_step,
)
from vsem_eb_ss.core.constants import (
    E_CHARGE_C,
    E_OVER_ME_RAD_NS_PER_T,
    EPSILON_0_E_V_NM,
    EPSILON_0_F_M,
    energy_to_gamma,
    energy_to_speed_nm_ns,
)
from vsem_eb_ss.fields import (
    CompositeEMField,
    DetectorEField,
    ExtractorField,
    LorentzPusher,
    MagneticImmersionLens,
    RetardingField,
    WienFilter,
    boris_step_arrays,
)
from vsem_eb_ss.geometry import Via
from vsem_eb_ss.materials import get_material

# ===========================================================================
# Feature #14: 3D EM Field Components & Superposition
# ===========================================================================


class TestEMFields:
    def test_extractor_field_sign_and_taper(self) -> None:
        ext = ExtractorField.from_bias(V_ext_V=100.0, gap_nm=1000.0, z_min_nm=0.0)
        assert math.isclose(ext.E_ext_V_nm, 0.1, rel_tol=1e-12)
        e_in, b_in = ext.evaluate([0.0, 0.0, 500.0])
        # Positive E_ext -> E_z = -0.1 V/nm so electron force F_z = (-e)E_z > 0 (upward)
        np.testing.assert_allclose(e_in, [0.0, 0.0, -0.1], atol=1e-15)
        np.testing.assert_allclose(b_in, [0.0, 0.0, 0.0], atol=1e-15)

        e_out, _ = ext.evaluate([0.0, 0.0, -10.0])
        np.testing.assert_allclose(e_out, [0.0, 0.0, 0.0], atol=1e-15)

        ext.set_extractor_strength(-0.05)
        e_sup, _ = ext.evaluate([0.0, 0.0, 500.0])
        np.testing.assert_allclose(e_sup, [0.0, 0.0, 0.05], atol=1e-15)

        # Smooth tanh taper at z_min = 0 -> ~0.5 of full value at boundary
        smooth = ExtractorField(E_ext_V_nm=0.2, z_min_nm=0.0, z_max_nm=1000.0, edge_width_nm=10.0)
        e_edge, _ = smooth.evaluate([0.0, 0.0, 0.0])
        assert math.isclose(e_edge[2], -0.1, rel_tol=1e-3)

    def test_retarding_field(self) -> None:
        ret = RetardingField(z_min_nm=100.0, z_max_nm=600.0, V_bottom_V=0.0, V_top_V=-50.0)
        # E_z = -(V_top - V_bottom) / dz = +50 / 500 = +0.1 V/nm
        e_mid, b_mid = ret.evaluate([0.0, 0.0, 350.0])
        np.testing.assert_allclose(e_mid, [0.0, 0.0, 0.1], atol=1e-15)
        np.testing.assert_allclose(b_mid, [0.0, 0.0, 0.0], atol=1e-15)

        ret.set_retarding_voltage(-100.0)
        e_mid2, _ = ret.evaluate([0.0, 0.0, 350.0])
        np.testing.assert_allclose(e_mid2, [0.0, 0.0, 0.2], atol=1e-15)

    @pytest.mark.parametrize("profile", ["glaser", "gaussian", "uniform"])
    def test_magnetic_immersion_lens_div_b_zero(self, profile: str) -> None:
        lens = MagneticImmersionLens(
            B0_T=0.25,
            a_nm=5000.0,
            z0_nm=1000.0,
            x0_nm=100.0,
            y0_nm=-50.0,
            profile=profile,  # type: ignore[arg-type]
        )
        pt = np.array([350.0, -200.0, 2300.0], dtype=np.float64)
        h = 1.0e-3
        div_b = 0.0
        for axis in range(3):
            dp = np.zeros(3)
            dp[axis] = h
            _, b_plus = lens.evaluate(pt + dp)
            _, b_minus = lens.evaluate(pt - dp)
            div_b += (b_plus[axis] - b_minus[axis]) / (2.0 * h)
        assert abs(div_b) < 1.0e-11

    def test_wien_filter_unit_conversion(self) -> None:
        wf = WienFilter.from_pass_energy(pass_energy_eV=100.0, B_T=0.05, z_min_nm=100.0, z_max_nm=500.0)
        v_expected = energy_to_speed_nm_ns(100.0)
        assert math.isclose(wf.pass_velocity_nm_ns, v_expected, rel_tol=1e-12)
        assert math.isclose(wf.pass_energy_eV, 100.0, rel_tol=1e-12)
        # Verify exact 1e9 unit factor: E0[V/nm] * 1e9 / B0[T] == v0[nm/ns]
        assert math.isclose(wf.E0_V_nm * 1.0e9 / wf.B0_T, v_expected, rel_tol=1e-12)

        wf_neg = WienFilter.from_pass_energy(
            pass_energy_eV=250.0, B_T=0.02, z_min_nm=0.0, z_max_nm=200.0, direction_z=-1
        )
        assert wf_neg.pass_velocity_nm_ns < 0.0
        assert math.isclose(wf_neg.pass_energy_eV, 250.0, rel_tol=1e-12)

    def test_detector_efield_and_screening(self) -> None:
        det = DetectorEField(
            center_nm=[100.0, 0.0, 500.0],
            radius_nm=20.0,
            bias_V=300.0,
            screening_length_nm=100.0,
            max_range_nm=300.0,
        )
        # Zero inside radius
        e_in, _ = det.evaluate([110.0, 0.0, 500.0])
        np.testing.assert_allclose(e_in, [0.0, 0.0, 0.0], atol=1e-15)
        # Zero beyond max_range
        e_far, _ = det.evaluate([500.0, 0.0, 500.0])
        np.testing.assert_allclose(e_far, [0.0, 0.0, 0.0], atol=1e-15)
        # Exact Yukawa gradient outside
        r = 60.0
        e_mid, _ = det.evaluate([100.0 + r, 0.0, 500.0])
        expected = 300.0 * (20.0 / (r**2)) * (1.0 + r / 100.0) * math.exp(-(r - 20.0) / 100.0)
        np.testing.assert_allclose(e_mid, [expected, 0.0, 0.0], rtol=1e-12)

    def test_grid_potential_and_composite_batch(self) -> None:
        # Linear potential phi(x, y, z) = 2x - 3y + 4z -> E = (-2, 3, -4)
        nx, ny, nz = 6, 6, 6
        dx, dy, dz = 10.0, 10.0, 10.0
        x = np.arange(nx) * dx
        y = np.arange(ny) * dy
        z = np.arange(nz) * dz
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
        phi = 2.0 * xx - 3.0 * yy + 4.0 * zz

        comp = CompositeEMField([ExtractorField(E_ext_V_nm=0.5, z_min_nm=0.0, z_max_nm=100.0)])
        grid_f = comp.set_charging_grid([0.0, 0.0, 0.0], [dx, dy, dz], phi)
        assert math.isclose(float(grid_f.evaluate_potential([15.0, 25.0, 35.0])), 2 * 15 - 3 * 25 + 4 * 35, rel_tol=1e-12)

        pts = np.array([[15.0, 25.0, 35.0], [20.0, 10.0, 40.0], [200.0, 200.0, 200.0]])
        e_batch, b_batch = comp.evaluate_batch(pts)
        for i in range(len(pts)):
            e_s, b_s = comp.evaluate(pts[i])
            np.testing.assert_allclose(e_batch[i], e_s, atol=1e-14)
            np.testing.assert_allclose(b_batch[i], b_s, atol=1e-14)
        np.testing.assert_allclose(e_batch[0], [-2.0, 3.0, -4.5], atol=1e-12)
        np.testing.assert_allclose(e_batch[2], [0.0, 0.0, 0.0], atol=1e-15)


# ===========================================================================
# Feature #15: Relativistic Boris & Adaptive RK45 Lorentz Pushers
# ===========================================================================


class TestLorentzPusher:
    @pytest.mark.parametrize("method", ["boris", "rk45"])
    @pytest.mark.parametrize("energy_eV", [100.0, 30000.0])
    def test_uniform_b_cyclotron_and_energy_conservation(self, method: str, energy_eV: float) -> None:
        b0 = 0.1  # Tesla
        field = CompositeEMField([MagneticImmersionLens(B0_T=b0, profile="uniform")])
        v0 = energy_to_speed_nm_ns(energy_eV)
        gamma = energy_to_gamma(energy_eV)
        omega_c = E_OVER_ME_RAD_NS_PER_T * b0 / gamma
        t_cyclotron = 2.0 * math.pi / omega_c
        r_larmor = v0 / omega_c

        pusher = LorentzPusher(method=method, rtol=1e-8)  # type: ignore[arg-type]
        dt = t_cyclotron / 200.0 if method == "boris" else t_cyclotron / 20.0
        traj = pusher.push_trajectory(
            pos_nm=[r_larmor, 0.0, 0.0],
            vel_nm_ns=[0.0, v0, 0.0],
            energy_eV=energy_eV,
            em_field=field,
            t_max_ns=t_cyclotron,
            dt_ns=dt,
            max_steps=5000,
        )

        # Energy conservation in pure magnetic field
        rel_e_err = np.max(np.abs(traj.energy_eV - energy_eV)) / energy_eV
        if method == "boris":
            assert rel_e_err < 1.0e-12
        else:
            assert rel_e_err < 1.0e-6

        # Returns near starting point after 1 full cyclotron period
        # (center of orbit is at origin for q=-1, B=+z, x0=+R, vy0=+v0 -> F = q(v x B) = -e(v y_hat x B z_hat) = -e v B x_hat)
        radii = np.linalg.norm(traj.pos_nm[:, :2], axis=1)
        assert np.max(np.abs(radii - r_larmor)) / r_larmor < 2.0e-3
        assert np.linalg.norm(traj.pos_nm[-1] - traj.pos_nm[0]) / r_larmor < 5.0e-3

    def test_retarding_field_mirror_reflection(self) -> None:
        # 20 eV electron enters retarding gap [0, 1000 nm] with V_bottom=0, V_top=-50 V
        # Analytical turnaround height: z_turn = (20 / 50) * 1000 = 400 nm
        ret = RetardingField(z_min_nm=0.0, z_max_nm=1000.0, V_bottom_V=0.0, V_top_V=-50.0)
        field = CompositeEMField([ret])
        e0 = 20.0
        v0 = energy_to_speed_nm_ns(e0)
        pusher = LorentzPusher(method="boris")
        traj = pusher.push_trajectory(
            pos_nm=[0.0, 0.0, 1.0],
            vel_nm_ns=[0.0, 0.0, v0],
            energy_eV=e0,
            em_field=field,
            t_max_ns=1.0,
            max_step_nm=2.0,
            max_steps=5000,
            stop_fn=lambda p, v, _e, _t: p[2] <= 1.0 and v[2] < 0.0,
        )
        assert traj.stopped_reason == "stop_condition"
        z_max = float(np.max(traj.pos_nm[:, 2]))
        assert abs(z_max - 401.0) < 3.0  # started at z=1 nm -> turnaround at 401 nm
        assert traj.vel_nm_ns[-1, 2] < 0.0
        assert math.isclose(traj.energy_eV[-1], e0, rel_tol=2e-2)

    def test_wien_filter_passband_and_deflection(self) -> None:
        e_pass = 200.0
        wf = WienFilter.from_pass_energy(pass_energy_eV=e_pass, B_T=0.05, z_min_nm=0.0, z_max_nm=2000.0)
        field = CompositeEMField([wf])
        pusher = LorentzPusher(method="rk45", rtol=1e-8)

        def shoot(energy_eV: float) -> float:
            v = energy_to_speed_nm_ns(energy_eV)
            res = pusher.push_trajectory(
                pos_nm=[0.0, 0.0, 1.0],
                vel_nm_ns=[0.0, 0.0, v],
                energy_eV=energy_eV,
                em_field=field,
                t_max_ns=2.0,
                max_step_nm=50.0,
                stop_fn=lambda p, _v, _e, _t: p[2] >= 2000.0,
            )
            return float(res.pos_nm[-1, 0])

        x_pass = shoot(e_pass)
        x_low = shoot(100.0)
        x_high = shoot(400.0)

        assert abs(x_pass) < 1.0e-6
        assert x_low * x_high < 0.0  # Opposite deflections for slower vs faster electrons
        assert abs(x_low) > 0.3 and abs(x_high) > 0.3
        # Small-deflection analytical ratio: dx ~ (1 - v_pass/v) / v
        v_pass = energy_to_speed_nm_ns(e_pass)
        v_low = energy_to_speed_nm_ns(100.0)
        v_high = energy_to_speed_nm_ns(400.0)
        expected_ratio = ((1.0 - v_pass / v_high) / v_high) / ((1.0 - v_pass / v_low) / v_low)
        assert math.isclose(x_high / x_low, expected_ratio, rel_tol=2e-2)

    def test_boris_step_arrays_matches_pusher(self) -> None:
        e_vec = np.array([0.01, -0.02, 0.05])
        b_vec = np.array([0.0, 0.0, 0.2])
        pos = np.array([1.0, 2.0, 3.0])
        v = np.array([1.0e6, -0.5e6, 2.0e6])
        gamma = 1.0 / math.sqrt(1.0 - float(np.dot(v, v)) / (299792458.0**2))
        u = gamma * v

        p1, _u1, v1, e1 = boris_step_arrays(pos, u, e_vec, b_vec, dt_ns=1.0e-4)
        # Batch of 2 identical particles
        pb, _ub, vb, eb = boris_step_arrays(
            np.stack([pos, pos]),
            np.stack([u, u]),
            np.stack([e_vec, e_vec]),
            np.stack([b_vec, b_vec]),
            dt_ns=1.0e-4,
        )
        np.testing.assert_allclose(pb[0], p1, atol=1e-14)
        np.testing.assert_allclose(vb[1], v1, atol=1e-14)
        np.testing.assert_allclose(eb[0], float(e1), atol=1e-14)


# ===========================================================================
# Feature #16: 3D Heterogeneous Poisson Solver & Floating Conductors
# ===========================================================================


class TestPoissonSolver3D:
    def test_two_layer_dielectric_analytical_exact(self) -> None:
        # 2-layer capacitor along z: layer 1 (n1=10 cells, eps1=3.9), layer 2 (n2=10 cells, eps2=11.7)
        # Total thickness L = 20 * dz = 200 nm, V_bottom = 0 V, V_top = 10 V
        n1, n2 = 10, 10
        dz = 10.0
        eps1, eps2 = 3.9, 11.7
        v_top = 10.0

        grid = Grid3D(origin_nm=(0.0, 0.0, 0.5 * dz), spacing_nm=(10.0, 10.0, dz), shape=(3, 3, n1 + n2))
        eps_r = np.empty(grid.shape, dtype=np.float64)
        eps_r[:, :, :n1] = eps1
        eps_r[:, :, n1:] = eps2

        bcs = DomainBCs(
            z_min=BoundaryCondition("dirichlet", 0.0),
            z_max=BoundaryCondition("dirichlet", v_top),
        )
        solver = PoissonSolver3D(grid=grid, eps_r=eps_r, domain_bcs=bcs, solver="direct")
        phi = solver.solve(np.zeros(grid.shape))

        l1, l2 = n1 * dz, n2 * dz
        e1_exact = v_top / (l1 + l2 * (eps1 / eps2))
        e2_exact = v_top / (l2 + l1 * (eps2 / eps1))
        v_iface = e1_exact * l1

        _, _, z = grid.cell_centers()
        phi_exact = np.where(z < l1, e1_exact * z, v_iface + e2_exact * (z - l1))
        np.testing.assert_allclose(phi[1, 1, :], phi_exact, rtol=1e-11, atol=1e-11)

        # Verify CG and BiCGSTAB match direct solve
        for mode in ("cg", "bicgstab"):
            s_iter = PoissonSolver3D(grid=grid, eps_r=eps_r, domain_bcs=bcs, solver=mode, tol=1e-11)  # type: ignore[arg-type]
            phi_iter = s_iter.solve(np.zeros(grid.shape))
            np.testing.assert_allclose(phi_iter, phi, rtol=1e-8, atol=1e-8)

    def test_floating_conductor_equipotential_and_gauss_law(self) -> None:
        grid = Grid3D(origin_nm=(-40.0, -40.0, -40.0), spacing_nm=(10.0, 10.0, 10.0), shape=(9, 9, 9))
        flt_grid = np.zeros(grid.shape, dtype=np.int32)
        flt_grid[3:6, 3:6, 3:6] = 1  # 3x3x3 floating metal block

        c_self_F = 1.0e-17
        solver = PoissonSolver3D(
            grid=grid,
            eps_r=np.full(grid.shape, 3.9),
            floating_id_grid=flt_grid,
            floating_capacitance_F={1: c_self_F},
            floating_ref_V={1: 0.0},
            solver="direct",
        )

        # Deposit -50 e on floating conductor
        phi1 = solver.solve(np.zeros(grid.shape), floating_charges_e={1: -50.0})
        flt_vals = phi1[flt_grid == 1]
        # Machine-precision equipotential across all 27 cells
        assert float(np.std(flt_vals)) == 0.0
        v1 = solver.get_floating_potentials()[1]
        assert v1 < 0.0
        assert math.isclose(v1, float(flt_vals[0]), rel_tol=1e-15)

        # Linearity check: doubling charge doubles floating potential identically
        solver.solve(np.zeros(grid.shape), floating_charges_e={1: -100.0})
        v2 = solver.get_floating_potentials()[1]
        assert math.isclose(v2, 2.0 * v1, rel_tol=1e-12)

        # Verify Gauss's law: flux out of conductor + C_self * V == Q_total
        dx, dy, dz = grid.spacing_nm
        g_face = EPSILON_0_E_V_NM * 3.9 * (dx * dy / dz)
        flux = 0.0
        for i in range(3, 6):
            for j in range(3, 6):
                flux += g_face * (phi1[i, j, 3] - phi1[i, j, 2])
                flux += g_face * (phi1[i, j, 5] - phi1[i, j, 6])
                flux += g_face * (phi1[3, i, j] - phi1[2, i, j])
                flux += g_face * (phi1[5, i, j] - phi1[6, i, j])
                flux += g_face * (phi1[i, 3, j] - phi1[i, 2, j])
                flux += g_face * (phi1[i, 5, j] - phi1[i, 6, j])
        total_lhs = flux + (c_self_F / E_CHARGE_C) * v1
        assert math.isclose(total_lhs, -50.0, rel_tol=1e-11)


# ===========================================================================
# Feature #17: Charge Transport (RIC, PF, FN, SRH, Breakdown)
# ===========================================================================


class TestChargeTransport:
    def test_physics_helpers(self) -> None:
        # Dose rate
        d_dot = float(compute_dose_rate_Gy_s(1000.0, density_g_cm3=2.2, volume_nm3=1000.0, dt_ns=1.0))
        expected = (1000.0 * E_CHARGE_C) / (2.2e3 * 1000.0e-27 * 1.0e-9)
        assert math.isclose(d_dot, expected, rel_tol=1e-12)

        # RIC
        s1 = float(ric_conductivity_S_m(1.0e6, ric_k=1.0e-12, ric_delta=0.85))
        s2 = float(ric_conductivity_S_m(1.0e8, ric_k=1.0e-12, ric_delta=0.85))
        assert math.isclose(s2 / s1, 100.0**0.85, rel_tol=1e-12)

        # Poole-Frenkel
        pf0 = float(poole_frenkel_factor(0.0, temperature_K=300.0, eps_r_inf=2.1))
        pf_hi = float(poole_frenkel_factor(0.1, temperature_K=300.0, eps_r_inf=2.1))
        pf_hot = float(poole_frenkel_factor(0.1, temperature_K=500.0, eps_r_inf=2.1))
        assert math.isclose(pf0, 1.0, rel_tol=1e-15)
        assert pf_hi > pf_hot > 1.0

        # Fowler-Nordheim: textbook SiO2 at 1 V/nm (10 MV/cm) ~ few A/m^2
        j_low = float(fowler_nordheim_current_A_m2(0.1, barrier_eV=3.1, effective_mass_ratio=0.5))
        j_10mv = float(fowler_nordheim_current_A_m2(1.0, barrier_eV=3.1, effective_mass_ratio=0.5))
        assert j_low < 1.0e-20
        assert 0.5 < j_10mv < 20.0

    def test_srh_trap_detrap_conservation_and_bounds(self) -> None:
        nf0, nt0, n_cap = 5.0, 2.0, 4.0
        nf1, nt1 = srh_trap_detrap_step(nf0, nt0, n_cap, capture_rate_nm3_ns=0.5, detrapping_rate_ns_inv=0.05, dt_ns=10.0)
        assert math.isclose(float(nf1) + float(nt1), nf0 + nt0, rel_tol=1e-14)
        assert 0.0 <= float(nt1) <= n_cap
        assert float(nt1) > nt0

        # Pure detrapping exponential decay
        nf2, nt2 = srh_trap_detrap_step(0.0, 3.0, 10.0, capture_rate_nm3_ns=0.0, detrapping_rate_ns_inv=0.2, dt_ns=5.0)
        assert math.isclose(float(nt2), 3.0 * math.exp(-1.0), rel_tol=1e-12)
        assert math.isclose(float(nf2) + float(nt2), 3.0, rel_tol=1e-14)

    def test_breakdown_clamping(self) -> None:
        sio2 = get_material("SiO2")
        grid = Grid3D(origin_nm=(0.0, 0.0, 0.0), spacing_nm=(10.0, 10.0, 10.0), shape=(5, 5, 5))
        poisson = PoissonSolver3D(grid=grid, eps_r=np.full(grid.shape, sio2.eps_r_static))
        transport = ChargeTransportModel(
            grid=grid,
            material_id_grid=np.ones(grid.shape, dtype=np.int32),
            material_map={1: sio2},
        )
        # Deposit huge charge to exceed SiO2 breakdown field (~1.0 V/nm)
        transport.deposit_at_index(2, 2, 2, charge_e=-5000.0, energy_dep_eV=0.0)
        phi = transport.step_transport(poisson, dt_ns=1.0, temperature_K=300.0)
        e_after = np.linalg.norm(poisson.compute_electric_field(phi), axis=-1)
        assert float(np.max(e_after)) <= sio2.breakdown_field_V_nm * 1.15


# ===========================================================================
# Feature #18: Voltage Contrast (PVC, AVC, CCVC) & ChargingSolver
# ===========================================================================


class TestVoltageContrastAndChargingSolver:
    def test_se_yield_modulation_pvc_direction(self) -> None:
        m0 = float(se_yield_modulation(0.0, work_function_eV=4.5))
        m_pos = float(se_yield_modulation(+5.0, work_function_eV=4.5))
        m_pos_hi = float(se_yield_modulation(+20.0, work_function_eV=4.5))
        m_neg = float(se_yield_modulation(-5.0, work_function_eV=4.5))

        assert math.isclose(m0, 1.0, rel_tol=1e-15)
        assert 0.0 < m_pos_hi < m_pos < 1.0  # Positive surface -> dark PVC
        assert m_neg > 1.0  # Negative surface -> bright PVC

        # Extraction field partially restores SE yield on positively charged surface
        m_pos_ext = float(se_yield_modulation(+5.0, work_function_eV=4.5, e_field_V_nm=0.1))
        assert m_pos_ext > m_pos

    def test_ccvc_model_rc_decay(self) -> None:
        ccvc = CCVCModel(
            dielectric_eps_r=3.9,
            dielectric_thickness_nm=50.0,
            dielectric_sigma_S_m=1.0e-4,  # fast relaxation for test
            surface_capacitance_F=1.0e-18,
            area_nm2=2500.0,
        )
        expected_tau_ns = 1.0e9 * EPSILON_0_F_M * 3.9 / 1.0e-4
        assert math.isclose(ccvc.tau_rc_ns, expected_tau_ns, rel_tol=1e-12)

        v0 = float(ccvc.surface_voltage_step_response(10.0, 0.0))
        v_tau = float(ccvc.surface_voltage_step_response(10.0, ccvc.tau_rc_ns))
        assert 0.0 < v0 <= 10.0
        assert math.isclose(v_tau, v0 / math.e, rel_tol=1e-12)

        # Stateful advance matches analytical step response
        v_step = ccvc.advance(dt_ns=ccvc.tau_rc_ns, buried_voltage_V=10.0)
        assert math.isclose(v_step, v_tau, rel_tol=1e-12)

    def test_charging_solver_from_geometry_grounded_vs_floating_via(self) -> None:
        mgr_gnd = Via(diameter_nm=60.0, depth_nm=80.0, wafer_width_nm=180.0, grounded=True).build()
        mgr_flt = Via(diameter_nm=60.0, depth_nm=80.0, wafer_width_nm=180.0, grounded=False, bottom_gap_nm=30.0).build()

        grid = Grid3D(origin_nm=(-80.0, -80.0, -140.0), spacing_nm=(20.0, 20.0, 20.0), shape=(9, 9, 10))
        cs_gnd = ChargingSolver.from_geometry(mgr_gnd, grid=grid)
        cs_flt = ChargingSolver.from_geometry(mgr_flt, grid=grid)

        # Deposit -200 e at the top center of each via (0, 0, -20 nm)
        cs_gnd.deposit_charge([0.0, 0.0, -20.0], charge_e=-200.0, energy_dep_eV=1000.0, dt_ns=1.0)
        cs_flt.deposit_charge([0.0, 0.0, -20.0], charge_e=-200.0, energy_dep_eV=1000.0, dt_ns=1.0)

        cs_gnd.update_fields(dt_ns=1.0)
        cs_flt.update_fields(dt_ns=1.0)

        # Grounded via stays at 0 V; floating via charges significantly negative
        v_gnd = float(cs_gnd.get_potential_V([0.0, 0.0, -20.0]))
        v_flt = float(cs_flt.get_potential_V([0.0, 0.0, -20.0]))
        assert abs(v_gnd) < 1.0e-10
        assert v_flt < -1.0
        assert len(cs_flt.get_floating_potentials()) >= 1

        # Surface potential map shows PVC contrast
        surf_flt = cs_flt.surface_potential_map_V(z_surface_nm=0.0)
        assert surf_flt.shape == (9, 9)
        assert float(np.min(surf_flt)) < -0.5

        # Active Voltage Contrast (AVC): bias grounded via to +5 V
        cs_gnd.set_conductor_voltage("Via_Core", 5.0)
        cs_gnd.update_fields(dt_ns=1.0)
        assert math.isclose(float(cs_gnd.get_potential_V([0.0, 0.0, -20.0])), 5.0, abs_tol=1e-6)

        # EM field coupling via CompositeEMField
        em = CompositeEMField([cs_flt.as_charging_field()])
        e_vec, b_vec = em.evaluate([0.0, 0.0, 10.0])
        assert float(np.linalg.norm(e_vec)) > 0.0
        np.testing.assert_allclose(b_vec, [0.0, 0.0, 0.0], atol=1e-15)


# ===========================================================================
# Feature #19: Auto Charge Control (ACC)
# ===========================================================================


class TestACCController:
    def test_off_mode(self) -> None:
        acc = ACCController(ACCConfig(mode=ACCMode.OFF, nominal_E_ext_V_nm=0.002, nominal_V_ret_V=-10.0))
        act = acc.step_phase(time_ns=50.0, current_surface_potential_V=25.0)
        assert isinstance(act, ACCAction)
        assert act.flood_on is False
        assert math.isclose(act.E_ext_V_nm, 0.002)
        assert math.isclose(act.V_ret_V, -10.0)

    def test_flood_gun_mode(self) -> None:
        cfg = ACCConfig(
            mode=ACCMode.FLOOD_GUN,
            pre_scan_flood_duration_ns=100.0,
            flood_trigger_threshold_V=5.0,
        )
        acc = ACCController(cfg)

        # Pre-scan flood
        a_pre = acc.step_phase(50.0, 0.0)
        assert a_pre.flood_on is True
        assert a_pre.phase_name == "pre_scan_flood"

        # Inside deadband -> off
        a_ok = acc.step_phase(200.0, 2.0)
        assert a_ok.flood_on is False

        # Positive charging -> electron flood
        a_pos = acc.step_phase(300.0, +12.0)
        assert a_pos.flood_on is True
        assert a_pos.flood_species == "electron"

        # Negative charging -> ion flood
        a_neg = acc.step_phase(400.0, -12.0)
        assert a_neg.flood_on is True
        assert a_neg.flood_species == "ion"

    def test_interleaved_bias_mode(self) -> None:
        cfg = ACCConfig(
            mode=ACCMode.INTERLEAVED_BIAS,
            frame_period_ns=1000.0,
            extractor_duty_cycle=0.4,
            extractor_E_ext_V_nm=0.002,
            suppressor_E_ext_V_nm=-0.001,
        )
        acc = ACCController(cfg)
        a_ext = acc.step_phase(200.0, 0.0)
        a_sup = acc.step_phase(600.0, 0.0)
        a_ext2 = acc.step_phase(1200.0, 0.0)

        assert a_ext.phase_name == "extractor" and math.isclose(a_ext.E_ext_V_nm, 0.002)
        assert a_sup.phase_name == "suppressor" and math.isclose(a_sup.E_ext_V_nm, -0.001)
        assert a_ext2.phase_name == "extractor"

    def test_pid_convergence_and_anti_windup(self) -> None:
        cfg = ACCConfig(
            mode=ACCMode.PID,
            target_surface_potential_V=0.0,
            kp=2.0,
            ki=0.05,
            kd=0.1,
            E_ext_min_V_nm=-0.005,
            E_ext_max_V_nm=0.005,
            V_ret_min_V=-100.0,
            V_ret_max_V=100.0,
            E_ext_gain_V_nm_per_V=1.0e-4,
            V_ret_gain_V_per_V=1.0,
        )
        acc = ACCController(cfg)

        # Simulate first-order charging plant: dV/dt = +0.5 V/ns (beam charging) + 5000 * E_ext
        v_surf = 15.0
        dt = 1.0
        for step in range(200):
            act = acc.step_phase(time_ns=step * dt, current_surface_potential_V=v_surf)
            v_surf += (0.5 + 5000.0 * act.E_ext_V_nm) * dt

        assert abs(v_surf) < 0.2

        # Anti-windup check under persistent saturation
        acc.reset()
        for step in range(50):
            act = acc.step_phase(time_ns=step * 10.0, current_surface_potential_V=500.0)
            assert cfg.E_ext_min_V_nm <= act.E_ext_V_nm <= cfg.E_ext_max_V_nm
            assert cfg.V_ret_min_V <= act.V_ret_V <= cfg.V_ret_max_V
        # Integrator should not have wound up to huge values while saturated
        assert abs(acc._integral_V_ns) < 100.0

    def test_apply_to_field(self) -> None:
        ext = ExtractorField(E_ext_V_nm=0.0, z_min_nm=0.0, z_max_nm=1000.0)
        ret = RetardingField(z_min_nm=1000.0, z_max_nm=2000.0, V_bottom_V=0.0, V_top_V=0.0)
        em = CompositeEMField([ext, ret])
        act = ACCAction(flood_on=False, E_ext_V_nm=0.003, V_ret_V=-25.0)
        ACCController.apply_to_field(act, em)
        assert math.isclose(ext.E_ext_V_nm, 0.003)
        assert math.isclose(ret.V_top_V, -25.0)
