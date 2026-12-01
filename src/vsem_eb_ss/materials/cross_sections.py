"""Microscopic electron-matter scattering cross-sections and IMFP tables.

Implements:
- Relativistic Mott (Browning 1994) & Screened-Rutherford elastic scattering
- Dielectric FPA / Mermin-inspired Drude-Lindhard inelastic IMFP & energy-loss CDF
- Gryzinski inner-shell ionization + Auger / characteristic X-ray relaxation branching
- Dynamic temperature (77-600 K) Schreiber-Fitting acoustic phonon scattering
- Dynamic temperature Fröhlich LO phonon emission & absorption with strict threshold & cryo guards
- Polaron trapping in polar insulators
"""

from __future__ import annotations

import math

import numpy as np

from vsem_eb_ss.core.constants import (
    A_0_NM,
    E_CHARGE_C,
    GRYZINSKI_CONST_NM2_EV2,
    HBAR2_OVER_2ME_EV_NM2,
    HBAR_EV_NS,
    HBAR_J_S,
    K_B_EV_K,
    M_E_EV_C2,
    M_E_KG,
    R_E_NM,
)
from vsem_eb_ss.core.schema import ProcessType
from vsem_eb_ss.materials.elements import get_element
from vsem_eb_ss.materials.material import GeoMaterial, InnerShell, MaterialCategory


def bose_einstein(hw_eV: float, temperature_K: float) -> float:
    """Bose-Einstein occupation number n_B(hw, T) with cryo overflow and low-x Taylor guards."""
    if hw_eV <= 0.0 or temperature_K <= 0.0:
        return 0.0
    x = hw_eV / (K_B_EV_K * temperature_K)
    if x > 700.0:
        return 0.0
    if x < 1.0e-8:
        return 1.0 / x - 0.5
    return 1.0 / math.expm1(x)


def screened_rutherford_sigma_nm2(energy_eV: float, Z: float) -> float:
    """Relativistic screened-Rutherford total elastic cross-section in nm^2."""
    if energy_eV <= 1.0e-6 or Z <= 0.0:
        return 0.0
    gamma = 1.0 + energy_eV / M_E_EV_C2
    beta2 = (energy_eV * (energy_eV + 2.0 * M_E_EV_C2)) / ((energy_eV + M_E_EV_C2) ** 2)
    e_rel = energy_eV * (1.0 + energy_eV / (2.0 * M_E_EV_C2))
    eta = 3.4 * (Z ** (2.0 / 3.0)) / e_rel
    denom = (gamma**2) * (beta2**2) * eta * (1.0 + eta)
    if denom <= 0.0:
        return 0.0
    return math.pi * (Z**2) * (R_E_NM**2) / denom


def mott_sigma_nm2(energy_eV: float, Z: float) -> float:
    """Relativistic Mott total elastic cross-section (Browning 1994) in nm^2."""
    if energy_eV <= 1.0e-6 or Z <= 0.0:
        return 0.0
    e_keV = max(energy_eV, 1.0) / 1000.0
    sqrt_e = math.sqrt(e_keV)
    z17 = Z**1.7
    gamma = 1.0 + energy_eV / M_E_EV_C2
    rel_factor = (gamma**2) / ((1.0 + energy_eV / (2.0 * M_E_EV_C2)) ** 2)
    denom = e_keV + 0.005 * z17 * sqrt_e + 0.0007 * (Z**2) / sqrt_e
    return (3.0e-4 * z17 / denom) * rel_factor


def mott_correction_factor(energy_eV: float, Z: float) -> float:
    """Ratio sigma_Mott(E, Z) / sigma_SR(E, Z)."""
    sr = screened_rutherford_sigma_nm2(energy_eV, Z)
    if sr <= 0.0:
        return 1.0
    return mott_sigma_nm2(energy_eV, Z) / sr


def gryzinski_shell_sigma_nm2(energy_eV: float, binding_energy_eV: float, n_electrons: int) -> float:
    """Gryzinski (1965) total inner-shell ionization cross-section in nm^2."""
    if binding_energy_eV <= 0.0 or n_electrons <= 0:
        return 0.0
    u = energy_eV / binding_energy_eV
    if u <= 1.0 + 1.0e-7:
        return 0.0
    g_u = (
        (1.0 / u)
        * (((u - 1.0) / (u + 1.0)) ** 1.5)
        * (1.0 + (2.0 / 3.0) * (1.0 - 1.0 / (2.0 * u)) * math.log(2.7 + math.sqrt(u - 1.0)))
    )
    return float(n_electrons) * (GRYZINSKI_CONST_NM2_EV2 / (binding_energy_eV**2)) * g_u


class MaterialCrossSections:
    """Precomputed and analytic microscopic scattering cross-sections for a GeoMaterial."""

    def __init__(
        self,
        material: GeoMaterial,
        n_energy_grid: int = 160,
        n_omega_grid: int = 64,
        e_min_eV: float = 0.1,
        e_max_eV: float = 50000.0,
    ) -> None:
        self.material = material
        self.n_energy_grid = int(n_energy_grid)
        self.n_omega_grid = int(n_omega_grid)
        self.e_min_eV = float(e_min_eV)
        self.e_max_eV = float(e_max_eV)

        if self.n_energy_grid < 2:
            raise ValueError(f"n_energy_grid must be >= 2, got {self.n_energy_grid}")
        if self.n_omega_grid < 2:
            raise ValueError(f"n_omega_grid must be >= 2, got {self.n_omega_grid}")
        if (
            not math.isfinite(self.e_min_eV)
            or not math.isfinite(self.e_max_eV)
            or self.e_min_eV <= 0.0
            or self.e_min_eV >= self.e_max_eV
        ):
            raise ValueError(
                f"Expected finite 0 < e_min_eV < e_max_eV, got ({self.e_min_eV}, {self.e_max_eV})"
            )

        # Element densities (nm^-3) and atomic numbers for elastic & inner-shell Bragg additivity
        elem_dens = material.element_number_densities_nm3()
        if elem_dens:
            self._elem_symbols: tuple[str, ...] = tuple(elem_dens.keys())
            self._elem_Z: np.ndarray = np.array(
                [float(get_element(sym).Z) for sym in self._elem_symbols], dtype=np.float64
            )
            self._elem_n_nm3: np.ndarray = np.array(
                [elem_dens[sym] for sym in self._elem_symbols], dtype=np.float64
            )
            self._elem_n_map: dict[str, float] = dict(elem_dens)
        elif (
            material.category != MaterialCategory.VACUUM
            and material.Z_eff > 0.0
            and material.number_density_nm3() > 0.0
        ):
            n_at = float(material.number_density_nm3())
            self._elem_symbols = (material.name,)
            self._elem_Z = np.array([float(material.Z_eff)], dtype=np.float64)
            self._elem_n_nm3 = np.array([n_at], dtype=np.float64)
            self._elem_n_map = {material.name: n_at}
            z_round = int(round(material.Z_eff))
            if abs(material.Z_eff - z_round) < 1.0e-6 and z_round >= 1:
                try:
                    self._elem_n_map[get_element(z_round).symbol] = n_at
                except KeyError:
                    pass
        else:
            self._elem_symbols = ()
            self._elem_Z = np.array([], dtype=np.float64)
            self._elem_n_nm3 = np.array([], dtype=np.float64)
            self._elem_n_map = {}

        # Precompute Drude-Lindhard / FPA inelastic IMFP & energy-loss CDF lookup tables
        self.energy_grid_eV: np.ndarray = np.geomspace(
            self.e_min_eV, self.e_max_eV, self.n_energy_grid, dtype=np.float64
        )
        self.log_energy_grid: np.ndarray = np.log(self.energy_grid_eV)
        self.inel_inv_mfp_table: np.ndarray = np.zeros(self.n_energy_grid, dtype=np.float64)
        self.inel_omega_grid_table: np.ndarray = np.zeros(
            (self.n_energy_grid, self.n_omega_grid), dtype=np.float64
        )
        self.inel_cdf_table: np.ndarray = np.zeros(
            (self.n_energy_grid, self.n_omega_grid), dtype=np.float64
        )

        if material.category != MaterialCategory.VACUUM and material.plasmon_energy_eV > 0.0:
            self._build_inelastic_tables()

    def _build_inelastic_tables(self) -> None:
        """Build Drude-Lindhard single-pole ELF inelastic inverse-MFP and energy-loss CDF tables."""
        mat = self.material
        e_p = mat.plasmon_energy_eV
        g_p = max(mat.plasmon_damping_eV, 0.1)
        is_metal = mat.category == MaterialCategory.METAL
        e_f = mat.fermi_energy_eV if is_metal else 0.0
        w_min_base = 0.05 if is_metal else max(mat.band_gap_eV, 0.05)

        # 24-point Gauss-Legendre nodes/weights on [-1, 1]
        gl_x, gl_w = np.polynomial.legendre.leggauss(24)
        gl_t = 0.5 * (gl_x + 1.0)  # mapped to [0, 1]
        gl_wt = 0.5 * gl_w

        for idx, e_val in enumerate(self.energy_grid_eV):
            w_max = float(e_val)
            if w_max <= w_min_base * (1.0 + 1.0e-7):
                continue

            e_int = e_val + e_f
            # Relativistic velocity prefactor T_rel = 0.5 * mc^2 * beta^2(E_int)
            beta2 = (e_int * (e_int + 2.0 * M_E_EV_C2)) / ((e_int + M_E_EV_C2) ** 2)
            t_rel = 0.5 * M_E_EV_C2 * beta2
            if t_rel <= 0.0:
                continue

            omega = np.geomspace(w_min_base, w_max, self.n_omega_grid, dtype=np.float64)
            sqrt_e = math.sqrt(e_int)
            sqrt_e_minus_w = np.sqrt(np.maximum(0.0, e_int - omega))
            q_minus = np.maximum(1.0e-12, (sqrt_e - sqrt_e_minus_w) ** 2)
            q_plus = np.maximum(q_minus * (1.0 + 1.0e-12), (sqrt_e + sqrt_e_minus_w) ** 2)

            ln_q_minus = np.log(q_minus)[:, None]
            ln_q_plus = np.log(q_plus)[:, None]
            span = ln_q_plus - ln_q_minus

            ln_q = ln_q_minus + span * gl_t[None, :]
            q_vals = np.exp(ln_q)
            w_col = omega[:, None]
            e_q = e_p + q_vals

            # Drude-Lindhard / Mermin-broadened single-pole ELF: Im[-1/eps(Q, w)]
            elf = (w_col * g_p * (e_p**2)) / (((e_q**2 - w_col**2) ** 2) + (w_col * g_p) ** 2)
            integral_q = (elf @ gl_wt) * span[:, 0]

            d_inv_mfp_dw = integral_q / (2.0 * math.pi * A_0_NM * t_rel)
            # Trapezoidal cumulative integration over omega
            dw = np.diff(omega)
            trap = 0.5 * (d_inv_mfp_dw[:-1] + d_inv_mfp_dw[1:]) * dw
            cdf = np.zeros(self.n_omega_grid, dtype=np.float64)
            cdf[1:] = np.cumsum(trap)
            total = float(cdf[-1])

            self.inel_omega_grid_table[idx] = omega
            if total > 0.0:
                self.inel_inv_mfp_table[idx] = total
                self.inel_cdf_table[idx] = cdf / total

    # --- Individual Inverse MFPs (nm^-1) ---
    def elastic_inv_mfp_nm_inv(self, energy_eV: float) -> float:
        """Total Mott-corrected elastic inverse MFP in nm^-1."""
        if not math.isfinite(energy_eV):
            raise ValueError(f"energy_eV must be finite, got {energy_eV}")
        if energy_eV <= 1.0e-6 or self._elem_Z.size == 0:
            return 0.0
        total = 0.0
        for z_val, n_val in zip(self._elem_Z, self._elem_n_nm3, strict=True):
            total += float(n_val) * mott_sigma_nm2(energy_eV, float(z_val))
        return total

    def inelastic_inv_mfp_nm_inv(self, energy_eV: float) -> float:
        """Dielectric FPA/Mermin-inspired inelastic inverse MFP in nm^-1."""
        if not math.isfinite(energy_eV):
            raise ValueError(f"energy_eV must be finite, got {energy_eV}")
        mat = self.material
        if mat.category == MaterialCategory.VACUUM or mat.plasmon_energy_eV <= 0.0:
            return 0.0
        w_min = 0.05 if mat.category == MaterialCategory.METAL else max(mat.band_gap_eV, 0.05)
        if energy_eV <= w_min:
            return 0.0

        if energy_eV <= self.e_min_eV:
            return float(self.inel_inv_mfp_table[0])
        if energy_eV >= self.e_max_eV:
            # Asymptotic Bethe scaling ~ ln(E)/E above table max
            e_top = self.e_max_eV
            top_val = float(self.inel_inv_mfp_table[-1])
            if top_val <= 0.0:
                return 0.0
            ratio = (e_top / energy_eV) * (
                math.log(max(2.0, energy_eV / mat.plasmon_energy_eV))
                / math.log(max(2.0, e_top / mat.plasmon_energy_eV))
            )
            return max(0.0, top_val * ratio)

        log_e = math.log(energy_eV)
        val = float(np.interp(log_e, self.log_energy_grid, self.inel_inv_mfp_table))
        return max(0.0, val)

    def inner_shell_inv_mfp_nm_inv(self, energy_eV: float) -> float:
        """Total Gryzinski inner-shell ionization inverse MFP in nm^-1."""
        if not math.isfinite(energy_eV):
            raise ValueError(f"energy_eV must be finite, got {energy_eV}")
        if energy_eV <= 0.0 or not self.material.inner_shells:
            return 0.0
        total = 0.0
        for shell in self.material.inner_shells:
            n_elem = self._elem_n_map.get(shell.element_symbol, 0.0)
            if n_elem > 0.0:
                total += n_elem * gryzinski_shell_sigma_nm2(
                    energy_eV, shell.binding_energy_eV, shell.n_electrons
                )
        return total

    def acoustic_phonon_inv_mfp_nm_inv(
        self, energy_eV: float, temperature_K: float = 300.0
    ) -> float:
        """Schreiber-Fitting deformation-potential acoustic phonon inverse MFP in nm^-1."""
        if not math.isfinite(energy_eV):
            raise ValueError(f"energy_eV must be finite, got {energy_eV}")
        if not math.isfinite(temperature_K) or temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        mat = self.material
        if (
            mat.category == MaterialCategory.VACUUM
            or energy_eV <= 1.0e-6
            or mat.acoustic_deformation_eV <= 0.0
            or mat.density_g_cm3 <= 0.0
            or mat.sound_velocity_m_s <= 0.0
        ):
            return 0.0

        temp = max(float(temperature_K), 1.0)
        k_nm_inv = math.sqrt(mat.m_eff_ratio * energy_eV / HBAR2_OVER_2ME_EV_NM2)
        if k_nm_inv <= 0.0:
            return 0.0
        q_lim = min(2.0 * k_nm_inv, mat.q_max_nm_inv)
        # hbar [eV*ns] * c_s [nm/ns == m/s] * (0.5 * q_lim [nm^-1]) = eV
        hw_ac_eV = HBAR_EV_NS * mat.sound_velocity_m_s * (0.5 * q_lim)
        nb = bose_einstein(hw_ac_eV, temp)
        kbt_eff_eV = hw_ac_eV * (nb + 0.5)

        m_star_kg = mat.m_eff_ratio * M_E_KG
        d_ac_J = mat.acoustic_deformation_eV * E_CHARGE_C
        kbt_eff_J = kbt_eff_eV * E_CHARGE_C
        rho_kg_m3 = mat.density_g_cm3 * 1000.0
        c_s_m_s = mat.sound_velocity_m_s

        inv_mfp_m_inv = (
            (m_star_kg**2)
            * (d_ac_J**2)
            * kbt_eff_J
            / (math.pi * (HBAR_J_S**4) * rho_kg_m3 * (c_s_m_s**2))
        )
        trunc_factor = (q_lim / (2.0 * k_nm_inv)) ** 2
        return float(inv_mfp_m_inv * 1.0e-9 * trunc_factor)

    def lo_phonon_inv_mfp_nm_inv(
        self, energy_eV: float, temperature_K: float = 300.0
    ) -> tuple[float, float]:
        """Fröhlich LO phonon (emission_inv_mfp, absorption_inv_mfp) in nm^-1."""
        if not math.isfinite(energy_eV):
            raise ValueError(f"energy_eV must be finite, got {energy_eV}")
        if not math.isfinite(temperature_K) or temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        mat = self.material
        if (
            mat.category == MaterialCategory.VACUUM
            or mat.category == MaterialCategory.METAL
            or energy_eV <= 1.0e-6
            or mat.lo_phonon_energy_eV <= 0.0
            or mat.eps_r_inf <= 0.0
            or mat.eps_r_static <= mat.eps_r_inf
        ):
            return (0.0, 0.0)

        temp = max(float(temperature_K), 1.0)
        hw = mat.lo_phonon_energy_eV
        delta_inv_eps = (1.0 / mat.eps_r_inf) - (1.0 / mat.eps_r_static)
        if delta_inv_eps <= 0.0:
            return (0.0, 0.0)

        nb = bose_einstein(hw, temp)
        r = hw / energy_eV
        pref = (1.0 / A_0_NM) * delta_inv_eps * (hw / (2.0 * energy_eV))

        # Emission (creation, dE = +hw): strict threshold guard at E -> hw+
        if r >= 1.0 - 1.0e-7:
            lam_em_inv = 0.0
        else:
            s = math.sqrt(max(0.0, 1.0 - r))
            log_term_em = 2.0 * math.log(1.0 + s) - math.log(r)
            lam_em_inv = max(0.0, pref * (nb + 1.0) * log_term_em)

        # Absorption (annihilation, dE = -hw)
        if nb <= 0.0:
            lam_ab_inv = 0.0
        else:
            u = math.sqrt(1.0 + r)
            log_term_ab = 2.0 * math.log(1.0 + u) - math.log(r)
            lam_ab_inv = max(0.0, pref * nb * log_term_ab)

        return (float(lam_em_inv), float(lam_ab_inv))

    def polaron_inv_mfp_nm_inv(self, energy_eV: float) -> float:
        """Polaron self-trapping inverse MFP in nm^-1 (polar insulators only)."""
        if not math.isfinite(energy_eV):
            raise ValueError(f"energy_eV must be finite, got {energy_eV}")
        mat = self.material
        if (
            mat.category != MaterialCategory.INSULATOR
            or mat.polaron_C_nm_inv <= 0.0
            or energy_eV < 0.0
        ):
            return 0.0
        x = mat.polaron_gamma_eV_inv * energy_eV
        if x > 700.0:
            return 0.0
        return float(mat.polaron_C_nm_inv * math.exp(-x))

    # --- Individual IMFPs (nm) ---
    @staticmethod
    def _inv_to_imfp(inv_mfp: float) -> float:
        return math.inf if inv_mfp <= 0.0 else 1.0 / inv_mfp

    def elastic_imfp_nm(self, energy_eV: float) -> float:
        return self._inv_to_imfp(self.elastic_inv_mfp_nm_inv(energy_eV))

    def inelastic_imfp_nm(self, energy_eV: float) -> float:
        return self._inv_to_imfp(self.inelastic_inv_mfp_nm_inv(energy_eV))

    def inner_shell_imfp_nm(self, energy_eV: float) -> float:
        return self._inv_to_imfp(self.inner_shell_inv_mfp_nm_inv(energy_eV))

    def acoustic_phonon_imfp_nm(self, energy_eV: float, temperature_K: float = 300.0) -> float:
        return self._inv_to_imfp(self.acoustic_phonon_inv_mfp_nm_inv(energy_eV, temperature_K))

    def lo_phonon_imfp_nm(
        self, energy_eV: float, temperature_K: float = 300.0
    ) -> tuple[float, float]:
        """Return (lambda_LO_emission_nm, lambda_LO_absorption_nm); math.inf when rate == 0."""
        em_inv, ab_inv = self.lo_phonon_inv_mfp_nm_inv(energy_eV, temperature_K)
        return (self._inv_to_imfp(em_inv), self._inv_to_imfp(ab_inv))

    def polaron_imfp_nm(self, energy_eV: float) -> float:
        return self._inv_to_imfp(self.polaron_inv_mfp_nm_inv(energy_eV))

    def total_imfp_nm(self, energy_eV: float, temperature_K: float = 300.0) -> float:
        """Total mean free path combining all active scattering channels (nm)."""
        if not math.isfinite(energy_eV) or energy_eV <= 0.0:
            raise ValueError(f"energy_eV must be finite and > 0, got {energy_eV}")
        if not math.isfinite(temperature_K) or temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        if self.material.category == MaterialCategory.VACUUM:
            return math.inf
        r_el = self.elastic_inv_mfp_nm_inv(energy_eV)
        r_in = self.inelastic_inv_mfp_nm_inv(energy_eV)
        r_ion = self.inner_shell_inv_mfp_nm_inv(energy_eV)
        r_ac = self.acoustic_phonon_inv_mfp_nm_inv(energy_eV, temperature_K)
        r_lo_em, r_lo_ab = self.lo_phonon_inv_mfp_nm_inv(energy_eV, temperature_K)
        r_pol = self.polaron_inv_mfp_nm_inv(energy_eV)
        total_rate = r_el + r_in + r_ion + r_ac + r_lo_em + r_lo_ab + r_pol
        return self._inv_to_imfp(total_rate)

    # --- Kinematics & Channel Sampling ---
    def _sample_elastic_cos_theta(self, energy_eV: float, rng: np.random.Generator) -> float:
        # Select scattering element proportional to n_i * sigma_Mott(E, Z_i)
        if self._elem_Z.size == 1:
            z_i = float(self._elem_Z[0])
        else:
            rates = np.array(
                [
                    float(n_val) * mott_sigma_nm2(energy_eV, float(z_val))
                    for z_val, n_val in zip(self._elem_Z, self._elem_n_nm3, strict=True)
                ],
                dtype=np.float64,
            )
            tot = float(rates.sum())
            if tot <= 0.0:
                z_i = float(self.material.Z_eff)
            else:
                cdf = np.cumsum(rates) / tot
                idx = int(np.searchsorted(cdf, float(rng.random())))
                idx = min(idx, self._elem_Z.size - 1)
                z_i = float(self._elem_Z[idx])

        e_keV = max(energy_eV, 1.0) / 1000.0
        z15 = z_i**1.5
        f_iso = min(0.5, (0.002 * z15) / (math.sqrt(e_keV) + 0.01 * z15))

        u1 = float(rng.random())
        u2 = float(rng.random())
        if u1 < f_iso:
            cos_th = 1.0 - 2.0 * u2
        else:
            e_rel = energy_eV * (1.0 + energy_eV / (2.0 * M_E_EV_C2))
            eta = 3.4 * (z_i ** (2.0 / 3.0)) / max(e_rel, 1.0e-12)
            cos_th = 1.0 - (2.0 * eta * u2) / (1.0 + eta - u2)
        return max(-1.0, min(1.0, cos_th))

    def _sample_inelastic_dE(self, energy_eV: float, rng: np.random.Generator) -> float:
        # Locate bracketing energy grid index
        log_e = math.log(max(energy_eV, self.e_min_eV))
        idx = int(np.searchsorted(self.log_energy_grid, log_e))
        idx = max(0, min(self.n_energy_grid - 1, idx))
        if self.inel_inv_mfp_table[idx] <= 0.0 and idx + 1 < self.n_energy_grid:
            idx += 1

        cdf = self.inel_cdf_table[idx]
        omega_grid = self.inel_omega_grid_table[idx]
        if cdf[-1] <= 0.0:
            mat = self.material
            w_min = 0.05 if mat.category == MaterialCategory.METAL else max(mat.band_gap_eV, 0.05)
            return min(energy_eV, max(w_min, min(mat.plasmon_energy_eV, energy_eV)))

        u = float(rng.random())
        dE = float(np.interp(u, cdf, omega_grid))
        return max(0.0, min(energy_eV, dE))

    @staticmethod
    def _sample_frohlich_cos_theta(
        energy_eV: float, new_energy_eV: float, rng: np.random.Generator
    ) -> float:
        u = float(rng.random())
        if energy_eV <= 0.0 or new_energy_eV <= 0.0:
            return 1.0 - 2.0 * u
        sq_e = math.sqrt(energy_eV)
        sq_ep = math.sqrt(new_energy_eV)
        diff = abs(sq_e - sq_ep)
        if diff <= 1.0e-12 * (sq_e + sq_ep):
            return 1.0
        ratio = (sq_e + sq_ep) / diff
        b_val = ratio * ratio
        if not math.isfinite(b_val) or b_val > 1.0e100:
            return 1.0 - 2.0 * u
        b_pow_m1 = math.expm1(u * math.log(b_val))
        cos_th = 1.0 - ((diff * diff) / (2.0 * sq_e * sq_ep)) * b_pow_m1
        if not math.isfinite(cos_th):
            return 1.0 - 2.0 * u
        return max(-1.0, min(1.0, cos_th))

    def sample_shell_relaxation(
        self,
        shell: InnerShell,
        rng: np.random.Generator | None = None,
    ) -> tuple[ProcessType, float]:
        """Sample radiative X-ray vs. non-radiative Auger relaxation for an ionized shell."""
        if rng is None:
            rng = np.random.default_rng()
        if float(rng.random()) < shell.fluorescence_yield:
            return (ProcessType.XRAY_EMIT, float(shell.xray_energy_eV))
        return (ProcessType.AUGER_EMIT, float(shell.auger_energy_eV))

    def sample_scattering(
        self,
        energy_eV: float,
        temperature_K: float = 300.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[ProcessType, float, float, float, float]:
        """Stochastically sample a scattering channel and final-state kinematics.

        Returns:
            (process_type, dE_eV, cos_theta, phi, secondary_energy_eV)
            where dE_eV > 0 is energy lost by the primary electron and
            dE_eV < 0 is energy gained (LO phonon absorption).
        """
        if not math.isfinite(energy_eV) or energy_eV <= 0.0:
            raise ValueError(f"energy_eV must be finite and > 0, got {energy_eV}")
        if not math.isfinite(temperature_K) or temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        if rng is None:
            rng = np.random.default_rng()

        if self.material.category == MaterialCategory.VACUUM:
            return (ProcessType.TERMINATED, 0.0, 1.0, 0.0, 0.0)

        r_el = self.elastic_inv_mfp_nm_inv(energy_eV)
        r_in = self.inelastic_inv_mfp_nm_inv(energy_eV)
        r_ion = self.inner_shell_inv_mfp_nm_inv(energy_eV)
        r_ac = self.acoustic_phonon_inv_mfp_nm_inv(energy_eV, temperature_K)
        r_lo_em, r_lo_ab = self.lo_phonon_inv_mfp_nm_inv(energy_eV, temperature_K)
        r_pol = self.polaron_inv_mfp_nm_inv(energy_eV)

        total = r_el + r_in + r_ion + r_ac + r_lo_em + r_lo_ab + r_pol
        if total <= 0.0:
            return (ProcessType.TERMINATED, 0.0, 1.0, 0.0, 0.0)

        pick = float(rng.random()) * total
        phi = 2.0 * math.pi * float(rng.random())

        # 1. Elastic Mott
        acc = r_el
        if pick < acc:
            cos_th = self._sample_elastic_cos_theta(energy_eV, rng)
            return (ProcessType.ELASTIC, 0.0, cos_th, phi, 0.0)

        # 2. Dielectric FPA / Plasmon Inelastic
        acc += r_in
        if pick < acc:
            dE = self._sample_inelastic_dE(energy_eV, rng)
            mat = self.material
            is_metal = mat.category == MaterialCategory.METAL
            e_int = energy_eV + (mat.fermi_energy_eV if is_metal else 0.0)
            cos_th = math.sqrt(max(0.0, 1.0 - dE / max(e_int, 1.0e-12)))
            if is_metal:
                e_prime = mat.fermi_energy_eV * (float(rng.random()) ** (2.0 / 3.0))
                se_eV = max(0.0, dE + e_prime - mat.fermi_energy_eV)
            else:
                eg_t = mat.band_gap_eV_at(temperature_K)
                se_eV = max(0.0, dE - eg_t)
            return (ProcessType.INELASTIC_PLASMON, dE, cos_th, phi, se_eV)

        # 3. Inner-shell Ionization (Gryzinski)
        acc += r_ion
        if pick < acc and self.material.inner_shells:
            shell_rates = [
                self._elem_n_map.get(s.element_symbol, 0.0)
                * gryzinski_shell_sigma_nm2(energy_eV, s.binding_energy_eV, s.n_electrons)
                for s in self.material.inner_shells
            ]
            s_tot = sum(shell_rates)
            chosen = self.material.inner_shells[0]
            if s_tot > 0.0:
                u_s = float(rng.random()) * s_tot
                s_acc = 0.0
                for shell, sr in zip(self.material.inner_shells, shell_rates, strict=True):
                    s_acc += sr
                    if u_s <= s_acc:
                        chosen = shell
                        break
            eb = chosen.binding_energy_eV
            u_e = float(rng.random())
            denom = 1.0 - u_e * (1.0 - eb / energy_eV)
            dE = min(energy_eV, max(eb, eb / max(denom, 1.0e-12)))
            se_eV = max(0.0, dE - eb)
            cos_th = math.sqrt(max(0.0, 1.0 - dE / energy_eV))
            return (ProcessType.INELASTIC_IONIZATION, dE, cos_th, phi, se_eV)

        # 4. Acoustic Phonon (quasi-elastic isotropic)
        acc += r_ac
        if pick < acc:
            cos_th = 1.0 - 2.0 * float(rng.random())
            return (ProcessType.PHONON_ACOUSTIC, 0.0, cos_th, phi, 0.0)

        # 5. Fröhlich LO Phonon Emission
        acc += r_lo_em
        if pick < acc:
            hw = self.material.lo_phonon_energy_eV
            cos_th = self._sample_frohlich_cos_theta(energy_eV, energy_eV - hw, rng)
            return (ProcessType.PHONON_LO, hw, cos_th, phi, 0.0)

        # 6. Fröhlich LO Phonon Absorption (negative dE = energy gain)
        acc += r_lo_ab
        if pick < acc:
            hw = self.material.lo_phonon_energy_eV
            cos_th = self._sample_frohlich_cos_theta(energy_eV, energy_eV + hw, rng)
            return (ProcessType.PHONON_LO, -hw, cos_th, phi, 0.0)

        # 7. Polaron Self-Trapping
        return (ProcessType.POLARON_TRAP, float(energy_eV), 1.0, 0.0, 0.0)
