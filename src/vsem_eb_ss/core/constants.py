"""CODATA 2018/2022 physical constants and unit conversions for VSEM_EB_SS.

Global unit system (PROJECT.md):
- Length: nm (1e-9 m)
- Energy: eV
- Time: ns (1e-9 s)  [note: 1 m/s == 1 nm/ns]
- Potential: V
- Electric field: V/nm  [1 V/nm == 1e9 V/m == 10 MV/cm]
- Magnetic field: T
- Temperature: K
- Current: pA (beam) / nA (detector analog)
"""

from __future__ import annotations

import math

# --- Exact / CODATA SI Constants ---
E_CHARGE_C: float = 1.602176634e-19
M_E_KG: float = 9.1093837015e-31
C_M_S: float = 299792458.0
H_J_S: float = 6.62607015e-34
HBAR_J_S: float = H_J_S / (2.0 * math.pi)
K_B_J_K: float = 1.380649e-23
EPSILON_0_F_M: float = 8.8541878128e-12
MU_0_H_M: float = 1.25663706212e-6
N_A: float = 6.02214076e23
A_0_M: float = 5.29177210903e-11
ALPHA_FS: float = 7.2973525693e-3
R_E_M: float = 2.8179403262e-15

# --- Global VSEM_EB_SS Unit System (nm, eV, ns, V, T, K) ---
C_NM_NS: float = C_M_S
M_E_EV_C2: float = M_E_KG * (C_M_S**2) / E_CHARGE_C  # ~510998.95000 eV/c^2
H_EV_NS: float = (H_J_S / E_CHARGE_C) * 1.0e9
HBAR_EV_NS: float = (HBAR_J_S / E_CHARGE_C) * 1.0e9
HBAR_C_EV_NM: float = (HBAR_J_S * C_M_S / E_CHARGE_C) * 1.0e9  # ~197.3269804 eV*nm
HBAR2_OVER_2ME_EV_NM2: float = (HBAR_C_EV_NM**2) / (2.0 * M_E_EV_C2)  # ~0.0380998212 eV*nm^2
K_B_EV_K: float = K_B_J_K / E_CHARGE_C  # ~8.617333262e-5 eV/K
A_0_NM: float = A_0_M * 1.0e9  # 0.0529177210903 nm
R_E_NM: float = R_E_M * 1.0e9  # 2.8179403262e-6 nm

# Poisson permittivity in e / (V*nm) for div(eps_0 * eps_r * grad(phi)) = -rho [e/nm^3]
EPSILON_0_E_V_NM: float = EPSILON_0_F_M * 1.0e-9 / E_CHARGE_C  # ~0.05526349406

# Lorentz acceleration & cyclotron constants
E_OVER_ME_NM_NS2_PER_V_NM: float = E_CHARGE_C / M_E_KG  # ~1.75882001076e11 (nm/ns^2)/(V/nm)
E_OVER_ME_RAD_NS_PER_T: float = (E_CHARGE_C / M_E_KG) * 1.0e-9  # ~175.882001076 rad/(ns*T)

# Beam / detector current electron-count factors
E_PER_PA_NS: float = 1.0e-21 / E_CHARGE_C  # ~6.24150907446e-3 e/(pA*ns)
E_PER_NA_NS: float = 1.0e-18 / E_CHARGE_C  # ~6.24150907446 e/(nA*ns)

# Electric field conversions
V_PER_NM_TO_V_M: float = 1.0e9
V_PER_NM_TO_MV_CM: float = 10.0

# Scattering / charging physical constants
GRYZINSKI_CONST_NM2_EV2: float = math.pi * (E_CHARGE_C / (4.0 * math.pi * EPSILON_0_F_M) * 1.0e9) ** 2
POOLE_FRENKEL_CONST_EV_SQRT_NM_V: float = math.sqrt(E_CHARGE_C * 1.0e9 / (math.pi * EPSILON_0_F_M))

# SEM conventions
SE_ENERGY_CUTOFF_EV: float = 50.0
ROOM_TEMP_K: float = 300.0

# --- Convenient Physics Aliases ---
ELECTRON_MASS_EV: float = M_E_EV_C2
ELECTRON_MASS_EV_C2: float = M_E_EV_C2
CLASSICAL_ELECTRON_RADIUS_NM: float = R_E_NM
BOHR_RADIUS_NM: float = A_0_NM
K_BOLTZMANN_EV_K: float = K_B_EV_K
SPEED_OF_LIGHT_NM_NS: float = C_NM_NS
ELEMENTARY_CHARGE_C: float = E_CHARGE_C
AVOGADRO: float = N_A


def energy_to_gamma(energy_eV: float) -> float:
    """Return relativistic Lorentz factor gamma = 1 + E / (m_e c^2)."""
    if not math.isfinite(energy_eV) or energy_eV < 0.0:
        raise ValueError(f"Kinetic energy must be finite and non-negative, got {energy_eV}")
    return 1.0 + energy_eV / M_E_EV_C2


def energy_to_beta(energy_eV: float) -> float:
    """Return relativistic velocity ratio beta = v/c = sqrt(1 - 1/gamma^2)."""
    if not math.isfinite(energy_eV) or energy_eV < 0.0:
        raise ValueError(f"Kinetic energy must be finite and non-negative, got {energy_eV}")
    if energy_eV == 0.0:
        return 0.0
    gamma = energy_to_gamma(energy_eV)
    # Algebraically stable form avoiding cancellation for small E:
    # 1 - 1/gamma^2 = (gamma^2 - 1)/gamma^2 = E*(E + 2*mc^2) / (E + mc^2)^2
    return math.sqrt(energy_eV * (energy_eV + 2.0 * M_E_EV_C2)) / (gamma * M_E_EV_C2)


def energy_to_speed_nm_ns(energy_eV: float) -> float:
    """Convert electron kinetic energy (eV) to relativistic speed (nm/ns == m/s)."""
    return energy_to_beta(energy_eV) * C_NM_NS


def speed_nm_ns_to_energy_eV(speed_nm_ns: float) -> float:
    """Convert relativistic speed (nm/ns) to electron kinetic energy (eV)."""
    if not math.isfinite(speed_nm_ns) or speed_nm_ns < 0.0 or speed_nm_ns >= C_NM_NS:
        raise ValueError(f"Speed must be finite and in [0, c), got {speed_nm_ns} nm/ns")
    if speed_nm_ns == 0.0:
        return 0.0
    beta = speed_nm_ns / C_NM_NS
    beta2 = beta * beta
    # Stable form: (gamma - 1) = beta^2 / (sqrt(1 - beta^2) * (1 + sqrt(1 - beta^2)))
    inv_gamma = math.sqrt(1.0 - beta2)
    return M_E_EV_C2 * (beta2 / (inv_gamma * (1.0 + inv_gamma)))


def de_broglie_wavelength_nm(energy_eV: float) -> float:
    """Return relativistic electron de Broglie wavelength in nm."""
    if not math.isfinite(energy_eV) or energy_eV <= 0.0:
        raise ValueError(f"Kinetic energy must be finite and positive, got {energy_eV}")
    hc_eV_nm = 2.0 * math.pi * HBAR_C_EV_NM
    return hc_eV_nm / math.sqrt(energy_eV * (energy_eV + 2.0 * M_E_EV_C2))


def electrons_per_pixel(beam_current_pA: float, dwell_time_ns: float) -> float:
    """Return mean primary electrons per pixel for beam current (pA) and dwell time (ns)."""
    if not math.isfinite(beam_current_pA) or beam_current_pA < 0.0:
        raise ValueError(f"Beam current must be finite and non-negative, got {beam_current_pA}")
    if not math.isfinite(dwell_time_ns) or dwell_time_ns < 0.0:
        raise ValueError(f"Dwell time must be finite and non-negative, got {dwell_time_ns}")
    return beam_current_pA * dwell_time_ns * E_PER_PA_NS


def scan_rate_MHz_to_dwell_ns(scan_rate_MHz: float) -> float:
    """Convert pixel scan rate (MHz) to pixel dwell time (ns)."""
    if not math.isfinite(scan_rate_MHz) or scan_rate_MHz <= 0.0:
        raise ValueError(f"Scan rate must be finite and positive, got {scan_rate_MHz}")
    return 1000.0 / scan_rate_MHz


def dwell_ns_to_scan_rate_MHz(dwell_time_ns: float) -> float:
    """Convert pixel dwell time (ns) to pixel scan rate (MHz)."""
    if not math.isfinite(dwell_time_ns) or dwell_time_ns <= 0.0:
        raise ValueError(f"Dwell time must be finite and positive, got {dwell_time_ns}")
    return 1000.0 / dwell_time_ns


def atomic_number_density_nm3(density_g_cm3: float, molar_mass_g_mol: float) -> float:
    """Return atomic/molecular number density in nm^-3 from density (g/cm^3) and molar mass (g/mol)."""
    if not math.isfinite(density_g_cm3) or density_g_cm3 < 0.0:
        raise ValueError(f"Density must be finite and non-negative, got {density_g_cm3}")
    if not math.isfinite(molar_mass_g_mol) or molar_mass_g_mol <= 0.0:
        raise ValueError(f"Molar mass must be finite and positive, got {molar_mass_g_mol}")
    return (density_g_cm3 * N_A / molar_mass_g_mol) * 1.0e-21
