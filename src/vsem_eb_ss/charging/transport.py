"""Charge deposition, RIC, Poole-Frenkel, Fowler-Nordheim, SRH trap/detrap, and breakdown physics.

Global unit system:
- Length: nm, Time: ns, Energy: eV, Potential: V, Electric field: V/nm
- Carrier densities: nm^-3
- Conductivity: S/m (converted internally to e / (ns * V * nm) via S_M_TO_GLOBAL)
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from vsem_eb_ss.charging.poisson import Grid3D, PoissonSolver3D
from vsem_eb_ss.core.constants import (
    E_CHARGE_C,
    EPSILON_0_E_V_NM,
    HBAR_J_S,
    K_B_EV_K,
    M_E_KG,
    POOLE_FRENKEL_CONST_EV_SQRT_NM_V,
    V_PER_NM_TO_V_M,
)
from vsem_eb_ss.materials import GeoMaterial, MaterialCategory

# 1 S/m = 1 C/(s*V*m) = (1/e) e / (1e9 ns * V * 1e9 nm) = 1e-18 / e  [e / (ns * V * nm)]
SIGMA_S_M_TO_GLOBAL: float = 1.0e-18 / E_CHARGE_C


def compute_dose_rate_Gy_s(
    energy_dep_eV: float | np.ndarray,
    density_g_cm3: float | np.ndarray,
    volume_nm3: float | np.ndarray,
    dt_ns: float,
) -> float | np.ndarray:
    """Compute ionizing radiation dose rate in Gy/s (J/(kg*s)).

    ``D_dot = (E_dep [eV] * e [J/eV]) / (rho [g/cm^3] * 1e3 [kg/m^3] * V [nm^3] * 1e-27 [m^3/nm^3] * dt [ns] * 1e-9 [s/ns])``
    """
    dt_val = float(dt_ns)
    if not math.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt_ns must be finite and > 0, got {dt_ns}")
    is_scalar = (
        np.ndim(energy_dep_eV) == 0
        and np.ndim(density_g_cm3) == 0
        and np.ndim(volume_nm3) == 0
    )
    e_dep_raw = np.asarray(energy_dep_eV, dtype=np.float64)
    rho = np.asarray(density_g_cm3, dtype=np.float64)
    vol = np.asarray(volume_nm3, dtype=np.float64)
    if not (
        np.all(np.isfinite(e_dep_raw))
        and np.all(np.isfinite(rho))
        and np.all(np.isfinite(vol))
    ):
        raise ValueError("energy_dep_eV, density_g_cm3, and volume_nm3 must be finite")
    e_dep = np.maximum(e_dep_raw, 0.0)
    denom = rho * vol * dt_val
    out = np.zeros_like(e_dep + denom, dtype=np.float64)
    valid = denom > 0.0
    # E_J / (m_kg * dt_s) = (e_dep * E_CHARGE_C) / (rho * vol * 1e-24 * dt_ns * 1e-9)
    out[valid] = (e_dep[valid] * E_CHARGE_C * 1.0e33) / denom[valid]
    if is_scalar:
        return float(out)
    return out


def ric_conductivity_S_m(
    dose_rate_Gy_s: float | np.ndarray,
    ric_k: float | np.ndarray,
    ric_delta: float | np.ndarray = 0.85,
) -> float | np.ndarray:
    """Radiation-induced conductivity ``sigma_RIC = k_RIC * (dose_rate)^Delta`` in S/m."""
    is_scalar = (
        np.ndim(dose_rate_Gy_s) == 0
        and np.ndim(ric_k) == 0
        and np.ndim(ric_delta) == 0
    )
    dose_raw = np.asarray(dose_rate_Gy_s, dtype=np.float64)
    k_raw = np.asarray(ric_k, dtype=np.float64)
    delta = np.asarray(ric_delta, dtype=np.float64)
    if not np.all(np.isfinite(dose_raw)) or np.any(dose_raw < 0.0):
        raise ValueError("dose_rate_Gy_s must be finite and >= 0")
    if not np.all(np.isfinite(k_raw)) or np.any(k_raw < 0.0):
        raise ValueError("ric_k must be finite and >= 0")
    if not np.all(np.isfinite(delta)):
        raise ValueError("ric_delta must be finite")
    out = np.where(
        (dose_raw > 0.0) & (k_raw > 0.0),
        k_raw * np.power(np.where(dose_raw > 0.0, dose_raw, 1.0), delta),
        0.0,
    )
    if is_scalar:
        return float(out)
    return out


def poole_frenkel_factor(
    e_field_V_nm: float | np.ndarray,
    temperature_K: float = 300.0,
    eps_r_inf: float | np.ndarray = 2.1,
    max_exponent: float = 40.0,
) -> float | np.ndarray:
    """Poole-Frenkel field-enhanced conductivity factor ``exp(beta_PF * sqrt(|E|) / (k_B * T))``."""
    t_val = float(temperature_K)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
    max_exp_val = float(max_exponent)
    if not math.isfinite(max_exp_val) or max_exp_val < 0.0:
        raise ValueError(f"max_exponent must be finite and >= 0, got {max_exponent}")
    is_scalar = np.ndim(e_field_V_nm) == 0 and np.ndim(eps_r_inf) == 0
    e_arr = np.asarray(e_field_V_nm, dtype=np.float64)
    if not np.all(np.isfinite(e_arr)):
        raise ValueError("e_field_V_nm must be finite")
    e_mag = np.abs(e_arr)
    eps_inf = np.asarray(eps_r_inf, dtype=np.float64)
    if not np.all(np.isfinite(eps_inf)) or np.any(eps_inf <= 0.0):
        raise ValueError("eps_r_inf must be finite and > 0")
    beta_pf = POOLE_FRENKEL_CONST_EV_SQRT_NM_V / np.sqrt(eps_inf)
    exponent = np.clip((beta_pf * np.sqrt(e_mag)) / (K_B_EV_K * t_val), 0.0, max_exp_val)
    out = np.exp(exponent)
    if is_scalar:
        return float(out)
    return out


def fowler_nordheim_current_A_m2(
    e_field_V_nm: float | np.ndarray,
    barrier_eV: float = 3.1,
    effective_mass_ratio: float = 0.5,
) -> float | np.ndarray:
    """Fowler-Nordheim quantum tunneling current density ``J_FN = A E^2 exp(-B / E)`` in A/m^2."""
    b_val = float(barrier_eV)
    m_val = float(effective_mass_ratio)
    if not math.isfinite(b_val) or b_val <= 0.0:
        raise ValueError(f"barrier_eV must be finite and > 0, got {barrier_eV}")
    if not math.isfinite(m_val) or m_val <= 0.0:
        raise ValueError(
            f"effective_mass_ratio must be finite and > 0, got {effective_mass_ratio}"
        )

    is_scalar = np.ndim(e_field_V_nm) == 0
    e_arr = np.asarray(e_field_V_nm, dtype=np.float64)
    if not np.all(np.isfinite(e_arr)):
        raise ValueError("e_field_V_nm must be finite")
    e_si = np.abs(e_arr) * V_PER_NM_TO_V_M

    phi_j = float(barrier_eV) * E_CHARGE_C
    m_star = float(effective_mass_ratio) * M_E_KG
    a_fn = (E_CHARGE_C**3) / (16.0 * (math.pi**2) * HBAR_J_S * phi_j * float(effective_mass_ratio))
    b_fn = (4.0 * math.sqrt(2.0 * m_star) * (phi_j**1.5)) / (3.0 * HBAR_J_S * E_CHARGE_C)

    out = np.zeros_like(e_si, dtype=np.float64)
    pos = e_si > 1.0e-12
    if np.any(pos):
        ratio = b_fn / e_si[pos]
        # Avoid underflow warnings for huge ratio
        safe = ratio < 700.0
        j_pos = np.zeros_like(ratio)
        j_pos[safe] = a_fn * (e_si[pos][safe] ** 2) * np.exp(-ratio[safe])
        out[pos] = j_pos

    if is_scalar:
        return float(out)
    return out


def srh_trap_detrap_step(
    n_free: float | np.ndarray,
    n_trapped: float | np.ndarray,
    trap_density_nm3: float | np.ndarray,
    capture_rate_nm3_ns: float | np.ndarray,
    detrapping_rate_ns_inv: float | np.ndarray,
    dt_ns: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Exact exponential Shockley-Read-Hall trap/detrap update.

    Preserves ``0 <= n_trapped <= trap_density_nm3`` and exact carrier conservation
    ``n_free_new + n_trapped_new == n_free + n_trapped``.
    """
    dt_val = float(dt_ns)
    if not math.isfinite(dt_val) or dt_val < 0.0:
        raise ValueError(f"dt_ns must be finite and >= 0, got {dt_ns}")
    is_scalar = (
        np.ndim(n_free) == 0
        and np.ndim(n_trapped) == 0
        and np.ndim(trap_density_nm3) == 0
        and np.ndim(capture_rate_nm3_ns) == 0
        and np.ndim(detrapping_rate_ns_inv) == 0
    )

    nf_raw = np.asarray(n_free, dtype=np.float64)
    nt_raw = np.asarray(n_trapped, dtype=np.float64)
    n_cap_raw = np.asarray(trap_density_nm3, dtype=np.float64)
    c_n_raw = np.asarray(capture_rate_nm3_ns, dtype=np.float64)
    e_n_raw = np.asarray(detrapping_rate_ns_inv, dtype=np.float64)
    if not (
        np.all(np.isfinite(nf_raw))
        and np.all(np.isfinite(nt_raw))
        and np.all(np.isfinite(n_cap_raw))
        and np.all(np.isfinite(c_n_raw))
        and np.all(np.isfinite(e_n_raw))
    ):
        raise ValueError("SRH carrier densities and rates must be finite")

    nf = np.maximum(nf_raw, 0.0)
    nt = np.maximum(nt_raw, 0.0)
    n_cap = np.maximum(n_cap_raw, 0.0)
    c_n = np.maximum(c_n_raw, 0.0)
    e_n = np.maximum(e_n_raw, 0.0)

    n_tot = nf + nt
    # Broadcast all arrays to common shape
    nf, nt, n_cap, c_n, e_n, n_tot = np.broadcast_arrays(nf, nt, n_cap, c_n, e_n, n_tot)

    if dt_val == 0.0:
        if is_scalar:
            return float(nf), float(nt)
        return nf.copy(), nt.copy()

    avail = np.maximum(n_cap - nt, 0.0)
    k_c = c_n * avail
    k_d = e_n
    k_sum = k_c + k_d

    nt_new = nt.copy()
    active = k_sum > 0.0
    if np.any(active):
        ks = k_sum[active]
        nt_eq = (k_c[active] / ks) * n_tot[active]
        decay = np.exp(-np.minimum(ks * dt_val, 700.0))
        nt_upd = nt_eq + (nt[active] - nt_eq) * decay
        nt_new[active] = np.clip(nt_upd, 0.0, np.minimum(n_cap[active], n_tot[active]))

    # Also enforce capacity if initial nt exceeded n_cap
    nt_new = np.clip(nt_new, 0.0, np.minimum(n_cap, n_tot))
    nf_new = n_tot - nt_new

    if is_scalar:
        return float(nf_new), float(nt_new)
    return nf_new, nt_new


class ChargeTransportModel:
    """Self-consistent 3D charge transport & relaxation model on a ``Grid3D``."""

    def __init__(
        self,
        grid: Grid3D | None = None,
        material_id_grid: ArrayLike | None = None,
        material_map: Mapping[int, GeoMaterial] | None = None,
        capture_rate_nm3_ns: float = 1.0e-2,
        recombination_rate_nm3_ns: float = 1.0e-3,
        fn_barrier_eV: float = 3.1,
        *,
        material: GeoMaterial | None = None,
        trap_depth_eV: float | None = None,
        breakdown_field_V_nm: float | None = None,
        insulator_drift_mobility_factor: float = 5.0e-3,
    ) -> None:
        drift_fac = float(insulator_drift_mobility_factor)
        if not math.isfinite(drift_fac) or drift_fac < 0.0:
            raise ValueError(
                "insulator_drift_mobility_factor must be finite and >= 0, "
                f"got {insulator_drift_mobility_factor}"
            )
        self.insulator_drift_mobility_factor: float = drift_fac
        if trap_depth_eV is not None:
            td = float(trap_depth_eV)
            if not math.isfinite(td) or td < 0.0:
                raise ValueError(f"trap_depth_eV must be finite and >= 0, got {trap_depth_eV}")
            self.trap_depth_eV: float | None = td
        else:
            self.trap_depth_eV = None

        if breakdown_field_V_nm is not None:
            bd = float(breakdown_field_V_nm)
            if not math.isfinite(bd) or bd < 0.0:
                raise ValueError(
                    f"breakdown_field_V_nm must be finite and >= 0, got {breakdown_field_V_nm}"
                )
            self._breakdown_field_override_V_nm: float | None = bd
        else:
            self._breakdown_field_override_V_nm = None

        self.material: GeoMaterial | None = material
        if grid is None:
            if material is None:
                raise TypeError("ChargeTransportModel requires either 'grid' or 'material'")
            grid = Grid3D(
                origin_nm=(0.0, 0.0, 0.0),
                spacing_nm=(1.0, 1.0, 1.0),
                shape=(1, 1, 1),
            )
            material_id_grid = np.zeros((1, 1, 1), dtype=np.int32)
            material_map = {0: material}
        if material_id_grid is None or material_map is None:
            raise TypeError(
                "ChargeTransportModel requires 'material_id_grid' and 'material_map' when 'grid' is given"
            )

        self.grid = grid
        mid_arr = np.asarray(material_id_grid, dtype=np.int32)
        if mid_arr.shape != grid.shape:
            raise ValueError(f"material_id_grid shape {mid_arr.shape} != grid.shape {grid.shape}")
        self.material_id_grid = mid_arr.copy()
        self.material_map: dict[int, GeoMaterial] = {int(k): v for k, v in material_map.items()}
        cap_rate = float(capture_rate_nm3_ns)
        if not math.isfinite(cap_rate) or cap_rate < 0.0:
            raise ValueError(
                f"capture_rate_nm3_ns must be finite and >= 0, got {capture_rate_nm3_ns}"
            )
        rec_rate = float(recombination_rate_nm3_ns)
        if not math.isfinite(rec_rate) or rec_rate < 0.0:
            raise ValueError(
                f"recombination_rate_nm3_ns must be finite and >= 0, got {recombination_rate_nm3_ns}"
            )
        fn_bar = float(fn_barrier_eV)
        if not math.isfinite(fn_bar) or fn_bar <= 0.0:
            raise ValueError(f"fn_barrier_eV must be finite and > 0, got {fn_barrier_eV}")
        self.capture_rate_nm3_ns = cap_rate
        self.recombination_rate_nm3_ns = rec_rate
        self.fn_barrier_eV = fn_bar

        shape = grid.shape
        self.n_free = np.zeros(shape, dtype=np.float64)
        self.p_free = np.zeros(shape, dtype=np.float64)
        self.n_trapped = np.zeros(shape, dtype=np.float64)
        self.p_trapped = np.zeros(shape, dtype=np.float64)
        self.energy_dep_eV_accum = np.zeros(shape, dtype=np.float64)
        self._refresh_material_properties()

    def _refresh_material_properties(self) -> None:
        """Precompute per-cell static material property arrays from ``material_id_grid``."""
        shape = self.grid.shape
        self._density_g_cm3 = np.zeros(shape, dtype=np.float64)
        self._trap_density_nm3 = np.zeros(shape, dtype=np.float64)
        self._eh_pair_energy_eV = np.zeros(shape, dtype=np.float64)
        self._polaron_trap_frac = np.zeros(shape, dtype=np.float64)
        self._breakdown_field_V_nm = np.zeros(shape, dtype=np.float64)
        self._is_insulator = np.zeros(shape, dtype=bool)
        self._is_vacuum = np.zeros(shape, dtype=bool)
        self._unique_mids = [int(m) for m in np.unique(self.material_id_grid)]

        for mid in self._unique_mids:
            mat = self.material_map.get(mid)
            if mat is None:
                continue
            mask = self.material_id_grid == mid
            self._density_g_cm3[mask] = mat.density_g_cm3
            self._trap_density_nm3[mask] = mat.trap_density_cm3 * 1.0e-21  # cm^-3 -> nm^-3
            self._eh_pair_energy_eV[mask] = mat.eh_pair_energy_eV
            self._breakdown_field_V_nm[mask] = mat.breakdown_field_V_nm
            self._is_insulator[mask] = mat.category == MaterialCategory.INSULATOR
            self._is_vacuum[mask] = mat.category == MaterialCategory.VACUUM
            if mat.category == MaterialCategory.INSULATOR and mat.polaron_C_nm_inv > 0.0:
                self._polaron_trap_frac[mask] = min(0.5, 1.0 - math.exp(-mat.polaron_C_nm_inv * 0.5))

        if (
            self._breakdown_field_override_V_nm is not None
            and self._breakdown_field_override_V_nm > 0.0
        ):
            self._breakdown_field_V_nm[...] = self._breakdown_field_override_V_nm

    def srh_detrapping_rate_s(
        self,
        temperature_K: float = 300.0,
        e_field_V_nm: float = 0.0,
    ) -> float:
        """Return Poole-Frenkel-assisted Arrhenius SRH detrapping rate in s^-1."""
        t_val = float(temperature_K)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        e_val = float(e_field_V_nm)
        if not math.isfinite(e_val):
            raise ValueError(f"e_field_V_nm must be finite, got {e_field_V_nm}")
        mat = self.material
        if mat is None:
            for m in self.material_map.values():
                if m.category != MaterialCategory.VACUUM:
                    mat = m
                    break
        if mat is None:
            return 0.0
        if self.trap_depth_eV is not None:
            if mat.attempt_freq_ns_inv <= 0.0:
                return 0.0
            e_trap = self.trap_depth_eV
            if mat.eps_r_inf > 0.0:
                beta_pf = POOLE_FRENKEL_CONST_EV_SQRT_NM_V / math.sqrt(mat.eps_r_inf)
                e_eff = max(0.0, e_trap - beta_pf * math.sqrt(max(abs(e_val), 0.0)))
            else:
                e_eff = max(0.0, e_trap)
            x = e_eff / (K_B_EV_K * t_val)
            if x > 700.0:
                return 0.0
            return 1.0e9 * mat.attempt_freq_ns_inv * math.exp(-x)
        return 1.0e9 * mat.arrhenius_detrapping_rate_ns_inv(
            temperature_K=t_val,
            e_field_V_nm=e_val,
        )

    def net_charge_density_e_nm3(self) -> np.ndarray:
        """Return total volumetric charge density ``(p_free + p_trapped) - (n_free + n_trapped)`` in ``e / nm^3``."""
        return (self.p_free + self.p_trapped) - (self.n_free + self.n_trapped)

    def deposit_at_index(
        self,
        ix: int,
        iy: int,
        iz: int,
        charge_e: float,
        energy_dep_eV: float = 0.0,
    ) -> None:
        """Deposit net charge (in elementary charges ``e``) and ionizing energy (eV) into cell ``(ix, iy, iz)``."""
        q_val = float(charge_e)
        e_val = float(energy_dep_eV)
        if not math.isfinite(q_val):
            raise ValueError(f"charge_e must be finite, got {charge_e}")
        if not math.isfinite(e_val):
            raise ValueError(f"energy_dep_eV must be finite, got {energy_dep_eV}")
        inv_vol = 1.0 / self.grid.cell_volume_nm3
        if q_val < 0.0:
            dn = (-q_val) * inv_vol
            f_pol = self._polaron_trap_frac[ix, iy, iz]
            n_cap = self._trap_density_nm3[ix, iy, iz]
            dn_trap = min(dn * f_pol, max(0.0, n_cap - self.n_trapped[ix, iy, iz]))
            self.n_trapped[ix, iy, iz] += dn_trap
            self.n_free[ix, iy, iz] += dn - dn_trap
        elif q_val > 0.0:
            dp = q_val * inv_vol
            self.p_free[ix, iy, iz] += dp

        if e_val > 0.0:
            self.energy_dep_eV_accum[ix, iy, iz] += e_val
            eh_e = self._eh_pair_energy_eV[ix, iy, iz]
            if eh_e > 0.0:
                n_pairs = (e_val / eh_e) * inv_vol
                self.n_free[ix, iy, iz] += n_pairs
                self.p_free[ix, iy, iz] += n_pairs

    def compute_conductivity_S_m(
        self,
        e_field_mag_V_nm: np.ndarray,
        dt_ns: float,
        temperature_K: float = 300.0,
    ) -> np.ndarray:
        """Compute total 3D electrical conductivity (S/m): dark + PF + RIC + FN + breakdown."""
        t_val = float(temperature_K)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        dt_val = float(dt_ns)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt_ns must be finite and > 0, got {dt_ns}")
        e_mag_arr = np.asarray(e_field_mag_V_nm, dtype=np.float64)
        if e_mag_arr.shape != self.grid.shape:
            raise ValueError(
                f"e_field_mag_V_nm shape {e_mag_arr.shape} != grid.shape {self.grid.shape}"
            )
        if not np.all(np.isfinite(e_mag_arr)):
            raise ValueError("e_field_mag_V_nm must contain only finite values")
        e_abs_arr = np.abs(e_mag_arr)

        sigma = np.zeros(self.grid.shape, dtype=np.float64)
        dose_rate = compute_dose_rate_Gy_s(
            self.energy_dep_eV_accum,
            self._density_g_cm3,
            self.grid.cell_volume_nm3,
            dt_val,
        )
        assert isinstance(dose_rate, np.ndarray)

        for mid in self._unique_mids:
            mat = self.material_map.get(mid)
            if mat is None or mat.category == MaterialCategory.VACUUM:
                continue
            mask = self.material_id_grid == mid
            e_sub = e_abs_arr[mask]
            d_sub = dose_rate[mask]

            if mat.category == MaterialCategory.METAL:
                sigma[mask] = mat.conductivity_S_m(temperature_K=t_val)
                continue

            sigma_ric = ric_conductivity_S_m(d_sub, mat.ric_k, mat.ric_delta)

            if mat.category == MaterialCategory.SEMICONDUCTOR:
                sigma_int = mat.conductivity_S_m(
                    temperature_K=t_val, dose_rate_Gy_s=0.0, e_field_V_nm=0.0
                )
                sigma[mask] = sigma_int + sigma_ric
                continue

            # Insulator: dark * PF + thermally-activated hopping RIC + FN + breakdown
            e_trap = self.trap_depth_eV if self.trap_depth_eV is not None else mat.trap_energy_eV
            if self.trap_depth_eV is not None:
                temp_eff = max(t_val, 1.0)
                dark_exp = e_trap / (2.0 * K_B_EV_K * 300.0) - e_trap / (2.0 * K_B_EV_K * temp_eff)
                dark_exp = max(-700.0, min(700.0, dark_exp))
                sigma_dark = float(mat.sigma_0_S_m * math.exp(dark_exp))
            else:
                sigma_dark = mat.conductivity_S_m(
                    temperature_K=t_val, dose_rate_Gy_s=0.0, e_field_V_nm=0.0
                )
            if mat.eps_r_inf > 0.0:
                beta_pf = POOLE_FRENKEL_CONST_EV_SQRT_NM_V / math.sqrt(mat.eps_r_inf)
                delta_e_pf = np.minimum(e_trap, beta_pf * np.sqrt(e_sub))
                pf_exp = np.clip(delta_e_pf / (2.0 * K_B_EV_K * t_val), 0.0, 40.0)
                f_pf = np.exp(pf_exp)
            else:
                f_pf = np.ones_like(e_sub)

            mu_ref = max(float(mat.mobility_cm2_Vs), 1.0e-30)
            mu_t_cm2_Vs = float(mat.mobility_cm2_Vs_at(t_val))
            mu_ratio = max(0.0, min(1.0e4, mu_t_cm2_Vs / mu_ref))
            sigma_ric_ins = sigma_ric * mu_ratio

            # Delayed RIC / multiple-trapping hopping conduction from persistent beam-generated e-h pairs
            mu_m2_Vs = min(mu_t_cm2_Vs * 1.0e-4, 1.0)
            n_free_m3 = (self.n_free[mask] + self.p_free[mask]) * 1.0e27
            sigma_free = E_CHARGE_C * n_free_m3 * (self.insulator_drift_mobility_factor * mu_m2_Vs)

            # Fowler-Nordheim tunneling conductivity sigma_FN = J_FN / E_SI
            j_fn = fowler_nordheim_current_A_m2(
                e_sub,
                barrier_eV=self.fn_barrier_eV,
                effective_mass_ratio=max(mat.m_eff_ratio, 0.1),
            )
            e_si = e_sub * V_PER_NM_TO_V_M
            sigma_fn = np.where(e_si > 1.0e-12, j_fn / np.where(e_si > 1.0e-12, e_si, 1.0), 0.0)

            sigma_bd = np.zeros_like(e_sub)
            bd_sub = self._breakdown_field_V_nm[mask]
            over = (bd_sub > 0.0) & (e_sub >= bd_sub)
            if np.any(over):
                overdrive = np.minimum(10.0, 10.0 * (e_sub[over] / bd_sub[over] - 1.0))
                sigma_bd[over] = np.minimum(1.0e4, np.exp(overdrive))

            sigma[mask] = sigma_dark * f_pf + sigma_ric_ins + sigma_free + sigma_fn + sigma_bd

        return sigma

    def compute_detrapping_rate_ns_inv(
        self,
        e_field_mag_V_nm: np.ndarray,
        temperature_K: float = 300.0,
    ) -> np.ndarray:
        """Vectorized Poole-Frenkel assisted Arrhenius detrapping rate (ns^-1) across the 3D grid."""
        t_val = float(temperature_K)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        e_mag_arr = np.asarray(e_field_mag_V_nm, dtype=np.float64)
        if not np.all(np.isfinite(e_mag_arr)):
            raise ValueError("e_field_mag_V_nm must be finite")
        e_abs_arr = np.abs(e_mag_arr)
        rates = np.zeros(self.grid.shape, dtype=np.float64)
        for mid in self._unique_mids:
            mat = self.material_map.get(mid)
            if mat is None or mat.category in (MaterialCategory.METAL, MaterialCategory.VACUUM):
                continue
            if mat.attempt_freq_ns_inv <= 0.0:
                continue
            mask = self.material_id_grid == mid
            e_sub = e_abs_arr[mask]
            e_trap = self.trap_depth_eV if self.trap_depth_eV is not None else mat.trap_energy_eV
            if mat.eps_r_inf > 0.0:
                beta_pf = POOLE_FRENKEL_CONST_EV_SQRT_NM_V / math.sqrt(mat.eps_r_inf)
                e_eff = np.maximum(0.0, e_trap - beta_pf * np.sqrt(e_sub))
            else:
                e_eff = np.full_like(e_sub, max(0.0, e_trap))
            x = e_eff / (K_B_EV_K * t_val)
            rates[mask] = np.where(x < 700.0, mat.attempt_freq_ns_inv * np.exp(-np.minimum(x, 700.0)), 0.0)
        return rates

    def step_transport(
        self,
        poisson_solver: PoissonSolver3D,
        dt_ns: float,
        temperature_K: float = 300.0,
        floating_charges_e: Mapping[int, float] | None = None,
    ) -> np.ndarray:
        """Advance trapping, recombination, implicit charge relaxation, and breakdown clamping."""
        dt_val = float(dt_ns)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt_ns must be finite and > 0, got {dt_ns}")
        t_val = float(temperature_K)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        dt_ns = dt_val
        temperature_K = t_val

        # 1. Current electric field magnitude
        e_vec = poisson_solver.compute_electric_field()
        e_mag = np.linalg.norm(e_vec, axis=-1)

        # 2. SRH trapping / detrapping in dielectrics & semiconductors
        detrap = self.compute_detrapping_rate_ns_inv(e_mag, temperature_K=temperature_K)
        nf_new, nt_new = srh_trap_detrap_step(
            self.n_free,
            self.n_trapped,
            self._trap_density_nm3,
            self.capture_rate_nm3_ns,
            detrap,
            dt_ns,
        )
        pf_new, pt_new = srh_trap_detrap_step(
            self.p_free,
            self.p_trapped,
            self._trap_density_nm3,
            self.capture_rate_nm3_ns,
            detrap,
            dt_ns,
        )
        assert isinstance(nf_new, np.ndarray) and isinstance(nt_new, np.ndarray)
        assert isinstance(pf_new, np.ndarray) and isinstance(pt_new, np.ndarray)
        self.n_free = nf_new
        self.n_trapped = nt_new
        self.p_free = pf_new
        self.p_trapped = pt_new

        # 3. Bimolecular free electron-hole recombination (charge-conserving)
        if self.recombination_rate_nm3_ns > 0.0:
            k_r = self.recombination_rate_nm3_ns * dt_ns
            denom = 1.0 + k_r * (self.n_free + self.p_free)
            dn_rec = np.minimum(
                np.minimum(self.n_free, self.p_free),
                (k_r * self.n_free * self.p_free) / denom,
            )
            self.n_free -= dn_rec
            self.p_free -= dn_rec

        # 4. Conductivity & implicit charge relaxation solve:
        #    -div(eps_0 * (eps_r + dt * sigma_global / eps_0) * grad(phi^{n+1})) = rho^n
        sigma_S_m = self.compute_conductivity_S_m(e_mag, dt_ns=dt_ns, temperature_K=temperature_K)
        sigma_global = sigma_S_m * SIGMA_S_M_TO_GLOBAL
        eps_eff = poisson_solver.eps_r + (dt_ns * sigma_global) / EPSILON_0_E_V_NM

        rho_before = self.net_charge_density_e_nm3()
        phi_new = poisson_solver.solve(
            rho_before,
            floating_charges_e=floating_charges_e,
            eff_eps_r=eps_eff,
        )

        # 5. Relax total net space-charge density according to Maxwell relaxation 1 / (1 + dt / tau):
        #    d(rho)/dt = -(sigma / eps) * rho  =>  rho_new = rho_old * relax_factor
        #    Ohmic conduction brings compensating carriers / recombines excess charge without
        #    destroying screening free carriers or flipping sign.
        tau_ratio = (dt_ns * sigma_global) / (EPSILON_0_E_V_NM * poisson_solver.eps_r)
        relax_factor = 1.0 / (1.0 + tau_ratio)
        decay_frac = 1.0 - relax_factor
        active = (~self._is_vacuum) & (~poisson_solver.dirichlet_mask) & (decay_frac > 0.0)
        if np.any(active):
            rho_cur = self.net_charge_density_e_nm3()
            neg_mask = active & (rho_cur < 0.0)
            if np.any(neg_mask):
                n_tot = self.n_free[neg_mask] + self.n_trapped[neg_mask]
                valid_n = n_tot > 1.0e-30
                if np.any(valid_n):
                    q_ex = -rho_cur[neg_mask]
                    scale_n = np.ones_like(n_tot)
                    scale_n[valid_n] = np.clip(
                        1.0 - decay_frac[neg_mask][valid_n] * (q_ex[valid_n] / n_tot[valid_n]),
                        0.0,
                        1.0,
                    )
                    self.n_free[neg_mask] *= scale_n
                    self.n_trapped[neg_mask] *= scale_n

            pos_mask = active & (rho_cur > 0.0)
            if np.any(pos_mask):
                p_tot = self.p_free[pos_mask] + self.p_trapped[pos_mask]
                valid_p = p_tot > 1.0e-30
                if np.any(valid_p):
                    q_ex = rho_cur[pos_mask]
                    scale_p = np.ones_like(p_tot)
                    scale_p[valid_p] = np.clip(
                        1.0 - decay_frac[pos_mask][valid_p] * (q_ex[valid_p] / p_tot[valid_p]),
                        0.0,
                        1.0,
                    )
                    self.p_free[pos_mask] *= scale_p
                    self.p_trapped[pos_mask] *= scale_p

        # 6. Dielectric breakdown clamping: ensure |E| <= E_bd in breakdown-enabled insulators
        eps_bd = eps_eff.copy()
        for _ in range(8):
            e_vec_after = poisson_solver.compute_electric_field(phi_new)
            e_mag_after = np.linalg.norm(e_vec_after, axis=-1)
            bd_mask = (self._breakdown_field_V_nm > 0.0) & (e_mag_after > self._breakdown_field_V_nm)
            if not np.any(bd_mask):
                break
            max_over = float(np.max(e_mag_after[bd_mask] / self._breakdown_field_V_nm[bd_mask]))
            if max_over <= 1.001:
                break
            # Dilate breakdown mask by 1 cell (6-connected) so source charge cells driving |E| > E_bd discharge
            discharge_mask = bd_mask.copy()
            if discharge_mask.shape[0] > 1:
                discharge_mask[1:, :, :] |= bd_mask[:-1, :, :]
                discharge_mask[:-1, :, :] |= bd_mask[1:, :, :]
            if discharge_mask.shape[1] > 1:
                discharge_mask[:, 1:, :] |= bd_mask[:, :-1, :]
                discharge_mask[:, :-1, :] |= bd_mask[:, 1:, :]
            if discharge_mask.shape[2] > 1:
                discharge_mask[:, :, 1:] |= bd_mask[:, :, :-1]
                discharge_mask[:, :, :-1] |= bd_mask[:, :, 1:]
            discharge_mask &= (
                self._is_insulator | (self._breakdown_field_V_nm > 0.0)
            ) & (~poisson_solver.dirichlet_mask)

            scale = 1.0 / max_over
            self.n_free[discharge_mask] *= scale
            self.p_free[discharge_mask] *= scale
            self.n_trapped[discharge_mask] *= scale
            self.p_trapped[discharge_mask] *= scale
            phi_new = poisson_solver.solve(
                self.net_charge_density_e_nm3(),
                floating_charges_e=floating_charges_e,
                eff_eps_r=eps_bd,
            )

        # 7. Clear accumulated ionizing energy for next time step
        self.energy_dep_eV_accum.fill(0.0)
        return phi_new
