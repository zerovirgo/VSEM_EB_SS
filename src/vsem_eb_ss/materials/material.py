"""ROOT TGeoMaterial / TGeoMixture / TGeoMedium hierarchy with temperature & charging physics."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from vsem_eb_ss.core.constants import (
    K_B_EV_K,
    N_A,
    POOLE_FRENKEL_CONST_EV_SQRT_NM_V,
    atomic_number_density_nm3,
)
from vsem_eb_ss.materials.elements import GeoElement, get_element


class MaterialCategory(str, Enum):
    """Electrical/physical material class."""

    VACUUM = "vacuum"
    METAL = "metal"
    CONDUCTOR = "metal"  # Alias so MaterialCategory.CONDUCTOR is MaterialCategory.METAL
    SEMICONDUCTOR = "semiconductor"
    INSULATOR = "insulator"


# Alias for callers using MaterialClass terminology
MaterialClass = MaterialCategory


class FieldType(str, Enum):
    """Electromagnetic field model active inside a GeoMedium."""

    NONE = "none"
    UNIFORM = "uniform"
    GRID_3D = "grid_3d"


def _coerce_category(value: MaterialCategory | str) -> MaterialCategory:
    if isinstance(value, MaterialCategory):
        return value
    norm = str(value).strip().lower()
    if norm == "conductor":
        return MaterialCategory.METAL
    return MaterialCategory(norm)


@dataclass(frozen=True)
class InnerShell:
    """Atomic inner-shell ionization and radiative/Auger relaxation descriptor."""

    name: str
    element_symbol: str
    Z: int
    binding_energy_eV: float
    n_electrons: int
    fluorescence_yield: float
    xray_energy_eV: float
    auger_energy_eV: float

    def __post_init__(self) -> None:
        if self.Z < 1:
            raise ValueError(f"InnerShell Z must be >= 1, got {self.Z}")
        if self.binding_energy_eV <= 0.0:
            raise ValueError(
                f"InnerShell binding_energy_eV must be > 0, got {self.binding_energy_eV}"
            )
        if self.n_electrons < 1:
            raise ValueError(f"InnerShell n_electrons must be >= 1, got {self.n_electrons}")
        if not (0.0 <= self.fluorescence_yield <= 1.0):
            raise ValueError(
                f"InnerShell fluorescence_yield must be in [0, 1], got {self.fluorescence_yield}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "element_symbol": self.element_symbol,
            "Z": int(self.Z),
            "binding_energy_eV": float(self.binding_energy_eV),
            "n_electrons": int(self.n_electrons),
            "fluorescence_yield": float(self.fluorescence_yield),
            "xray_energy_eV": float(self.xray_energy_eV),
            "auger_energy_eV": float(self.auger_energy_eV),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InnerShell:
        return cls(
            name=str(data["name"]),
            element_symbol=str(data["element_symbol"]),
            Z=int(data["Z"]),
            binding_energy_eV=float(data["binding_energy_eV"]),
            n_electrons=int(data["n_electrons"]),
            fluorescence_yield=float(data["fluorescence_yield"]),
            xray_energy_eV=float(data["xray_energy_eV"]),
            auger_energy_eV=float(data["auger_energy_eV"]),
        )


def _compute_bragg_mean_excitation(components: tuple[tuple[GeoElement, float], ...]) -> float:
    """Compute ICRU-37 Bragg additivity mean excitation potential I_eff (eV)."""
    if not components:
        return 1.0
    num = 0.0
    den = 0.0
    for el, w in components:
        factor = w * el.Z / el.A
        num += factor * math.log(el.mean_excitation_eV)
        den += factor
    if den <= 0.0:
        return 1.0
    return math.exp(num / den)


@dataclass
class GeoMaterial:
    """Comprehensive SEM/EBI material definition modeled after ROOT's TGeoMaterial."""

    # Identity & composition
    name: str
    category: MaterialCategory = MaterialCategory.INSULATOR
    Z_eff: float = 14.0
    A_eff: float = 28.085
    density_g_cm3: float = 2.329
    mean_excitation_eV: float = 173.0
    formula: str = ""
    molar_mass_g_mol: float = 0.0
    composition: dict[str, float] = field(default_factory=dict)
    components: tuple[tuple[GeoElement, float], ...] = ()

    # Band structure & surface barrier (at 300 K)
    band_gap_eV: float = 0.0
    electron_affinity_eV: float = 0.0
    work_function_eV: float = 4.5
    fermi_energy_eV: float = 0.0
    varshni_alpha_eV_K: float = 0.0
    varshni_beta_K: float = 1.0
    dPhi_dT_eV_K: float = -1.0e-4

    # Dielectric, plasmon & inelastic parameters
    eps_r_static: float = 1.0
    eps_r_inf: float = 1.0
    plasmon_energy_eV: float = 15.0
    plasmon_damping_eV: float = 3.0
    valence_electrons_per_formula: int = 4

    # Electrical transport, charging, RIC & traps
    sigma_0_S_m: float = 0.0
    mobility_cm2_Vs: float = 1.0
    mobility_temp_exp: float = 0.0
    metal_tcr_K_inv: float = 0.0
    hopping_energy_eV: float = 0.35
    trap_density_cm3: float = 0.0
    trap_energy_eV: float = 0.0
    attempt_freq_ns_inv: float = 1000.0
    ric_k: float = 0.0
    ric_delta: float = 0.85
    breakdown_field_V_nm: float = 0.0
    eh_pair_energy_eV: float = 0.0

    # Phonon & polaron parameters
    sound_velocity_m_s: float = 5000.0
    acoustic_deformation_eV: float = 9.0
    q_max_nm_inv: float = 0.0
    m_eff_ratio: float = 1.0
    lo_phonon_energy_eV: float = 0.0
    polaron_C_nm_inv: float = 0.0
    polaron_gamma_eV_inv: float = 0.1

    # Thermal properties
    thermal_conductivity_W_mK: float = 1.0
    specific_heat_J_kgK: float = 500.0

    # Inner-shell ionization & Auger/X-ray relaxation
    inner_shells: tuple[InnerShell, ...] = ()

    # ROOT TGeoMaterial compatibility aliases (InitVar keeps dataclass fields & to_dict unchanged)
    Z: InitVar[float | None] = None
    A: InitVar[float | None] = None

    def __post_init__(self, Z: float | None = None, A: float | None = None) -> None:
        if Z is not None:
            self.Z_eff = float(Z)
        if A is not None:
            self.A_eff = float(A)
        self.category = _coerce_category(self.category)
        self.formula = self.formula or self.name

        if not math.isfinite(self.density_g_cm3):
            raise ValueError(
                f"density_g_cm3 must be finite for {self.name}, got {self.density_g_cm3}"
            )
        if not math.isfinite(self.Z_eff) or self.Z_eff < 0.0:
            raise ValueError(f"Z_eff must be finite and >= 0 for {self.name}, got {self.Z_eff}")
        if not math.isfinite(self.A_eff):
            raise ValueError(f"A_eff must be finite for {self.name}, got {self.A_eff}")
        if not math.isfinite(self.eps_r_static) or self.eps_r_static <= 0.0:
            raise ValueError(
                f"eps_r_static must be finite and > 0 for {self.name}, got {self.eps_r_static}"
            )

        if self.category == MaterialCategory.VACUUM:
            if self.density_g_cm3 < 0.0:
                raise ValueError(f"Vacuum density must be >= 0, got {self.density_g_cm3}")
        else:
            if self.density_g_cm3 <= 0.0:
                raise ValueError(
                    f"Non-vacuum density must be > 0 for {self.name}, got {self.density_g_cm3}"
                )
            if self.A_eff <= 0.0:
                raise ValueError(f"A_eff must be > 0 for {self.name}, got {self.A_eff}")
            if not math.isfinite(self.mean_excitation_eV) or self.mean_excitation_eV <= 0.0:
                raise ValueError(
                    f"mean_excitation_eV must be finite and > 0 for {self.name}, "
                    f"got {self.mean_excitation_eV}"
                )

        # Normalize composition and components so both representations stay synchronized.
        if self.composition and not self.components:
            resolved: list[tuple[GeoElement, float]] = []
            total_mass = 0.0
            for sym, count in self.composition.items():
                el = get_element(sym)
                if not math.isfinite(count) or count <= 0.0:
                    raise ValueError(f"Atom count for {sym} must be finite and > 0, got {count}")
                mass = float(count) * el.A
                resolved.append((el, mass))
                total_mass += mass
            self.components = tuple((el, m / total_mass) for el, m in resolved)
            if self.molar_mass_g_mol <= 0.0:
                self.molar_mass_g_mol = total_mass
        elif self.components:
            for el, w in self.components:
                if not math.isfinite(w) or w <= 0.0:
                    raise ValueError(
                        f"Component weight fraction for {el.symbol} in {self.name} "
                        f"must be finite and > 0, got {w}"
                    )
            total_w = sum(w for _, w in self.components)
            if abs(total_w - 1.0) > 1e-5:
                raise ValueError(
                    f"Component weight fractions for {self.name} must sum to 1.0, got {total_w}"
                )
            if not self.composition:
                # Normalize atom fractions to sum to 1.0
                inv_a = [(el.symbol, w / el.A) for el, w in self.components]
                total_mol = sum(v for _, v in inv_a)
                self.composition = {sym: v / total_mol for sym, v in inv_a}

        if self.molar_mass_g_mol <= 0.0:
            self.molar_mass_g_mol = self.A_eff if self.A_eff > 0.0 else 1.0

        # Auto-compute Brillouin zone radius q_max = (6 * pi^2 * n_at)^(1/3) if not provided
        if self.q_max_nm_inv <= 0.0 and self.category != MaterialCategory.VACUUM:
            n_at = self.number_density_nm3()
            if n_at > 0.0:
                self.q_max_nm_inv = (6.0 * (math.pi**2) * n_at) ** (1.0 / 3.0)

        self.inner_shells = tuple(self.inner_shells)

    # --- Compatibility aliases ---
    @property
    def material_class(self) -> MaterialCategory:
        return self.category

    @property
    def bandgap_eV(self) -> float:
        return self.band_gap_eV

    @property
    def effective_Z(self) -> float:
        return self.Z_eff

    # --- Structural densities ---
    def number_density_nm3(self) -> float:
        """Total atomic number density n_at in nm^-3 (0.0 for vacuum)."""
        if self.category == MaterialCategory.VACUUM or self.density_g_cm3 <= 0.0:
            return 0.0
        return atomic_number_density_nm3(self.density_g_cm3, self.A_eff)

    def element_number_densities_nm3(self) -> dict[str, float]:
        """Per-element atomic number densities n_i in nm^-3."""
        if self.category == MaterialCategory.VACUUM or self.density_g_cm3 <= 0.0:
            return {}
        if self.components:
            return {
                el.symbol: (w * self.density_g_cm3 * N_A / el.A) * 1.0e-21
                for el, w in self.components
            }
        return {}

    # --- Temperature- & field-dependent properties (77–600 K) ---
    def band_gap_eV_at(self, temperature_K: float = 300.0) -> float:
        """Varshni temperature-dependent band gap E_g(T) in eV."""
        if self.category in (MaterialCategory.METAL, MaterialCategory.VACUUM):
            return 0.0
        temp = max(float(temperature_K), 1.0)
        eg_0 = self.band_gap_eV + (self.varshni_alpha_eV_K * (300.0**2)) / (
            300.0 + self.varshni_beta_K
        )
        eg_t = eg_0 - (self.varshni_alpha_eV_K * (temp**2)) / (temp + self.varshni_beta_K)
        return max(0.0, eg_t)

    def bandgap_at_T_eV(self, temperature_K: float = 300.0) -> float:
        """Alias for band_gap_eV_at(temperature_K)."""
        return self.band_gap_eV_at(temperature_K)

    def work_function_eV_at(self, temperature_K: float = 300.0) -> float:
        """Temperature-dependent work function Phi(T) in eV."""
        if self.category == MaterialCategory.VACUUM:
            return 0.0
        temp = max(float(temperature_K), 1.0)
        return max(0.1, self.work_function_eV + self.dPhi_dT_eV_K * (temp - 300.0))

    def work_function_at_T_eV(self, temperature_K: float = 300.0) -> float:
        """Alias for work_function_eV_at(temperature_K)."""
        return self.work_function_eV_at(temperature_K)

    def surface_barrier_eV(self, temperature_K: float = 300.0) -> float:
        """Inner potential / surface escape barrier U_0(T) in eV."""
        if self.category == MaterialCategory.VACUUM:
            return 0.0
        if self.category == MaterialCategory.METAL:
            return self.fermi_energy_eV + self.work_function_eV_at(temperature_K)
        temp = max(float(temperature_K), 1.0)
        return max(0.1, self.electron_affinity_eV + self.dPhi_dT_eV_K * (temp - 300.0))

    def inner_potential_eV(self, temperature_K: float = 300.0) -> float:
        """Alias for surface_barrier_eV(temperature_K)."""
        return self.surface_barrier_eV(temperature_K)

    def mobility_cm2_Vs_at(self, temperature_K: float = 300.0) -> float:
        """Temperature-dependent electron mobility mu(T) in cm^2/(V*s)."""
        if self.category == MaterialCategory.VACUUM:
            return 0.0
        temp = max(float(temperature_K), 1.0)
        if self.category == MaterialCategory.METAL:
            denom = max(0.05, 1.0 + self.metal_tcr_K_inv * (temp - 300.0))
            return self.mobility_cm2_Vs / denom
        if self.category == MaterialCategory.SEMICONDUCTOR:
            factor = min(25.0, (temp / 300.0) ** (-self.mobility_temp_exp))
            return self.mobility_cm2_Vs * factor
        # Insulator hopping mobility
        exponent = -(self.hopping_energy_eV / K_B_EV_K) * (1.0 / temp - 1.0 / 300.0)
        exponent = max(-700.0, min(700.0, exponent))
        return self.mobility_cm2_Vs * math.exp(exponent)

    def conductivity_S_m(
        self,
        temperature_K: float = 300.0,
        dose_rate_Gy_s: float = 0.0,
        e_field_V_nm: float = 0.0,
    ) -> float:
        """Total electrical conductivity sigma(T, dose_rate, |E|) in S/m.

        Includes metallic TCR, semiconductor intrinsic + RIC, and insulator
        dark thermally activated + Poole-Frenkel + RIC + dielectric breakdown.
        """
        if not math.isfinite(temperature_K) or temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        if not math.isfinite(dose_rate_Gy_s) or dose_rate_Gy_s < 0.0:
            raise ValueError(f"dose_rate_Gy_s must be finite and >= 0, got {dose_rate_Gy_s}")
        if not math.isfinite(e_field_V_nm):
            raise ValueError(f"e_field_V_nm must be finite, got {e_field_V_nm}")

        if self.category == MaterialCategory.VACUUM:
            return 0.0

        temp = max(float(temperature_K), 1.0)
        e_mag = abs(float(e_field_V_nm))
        dose = max(float(dose_rate_Gy_s), 0.0)

        if self.category == MaterialCategory.METAL:
            denom = max(0.05, 1.0 + self.metal_tcr_K_inv * (temp - 300.0))
            return float(self.sigma_0_S_m / denom)

        sigma_ric = self.ric_k * (dose**self.ric_delta) if (dose > 0.0 and self.ric_k > 0.0) else 0.0

        if self.category == MaterialCategory.SEMICONDUCTOR:
            eg_t = self.band_gap_eV_at(temp)
            eg_300 = self.band_gap_eV
            exponent = -eg_t / (2.0 * K_B_EV_K * temp) + eg_300 / (2.0 * K_B_EV_K * 300.0)
            exponent = max(-700.0, min(700.0, exponent))
            sigma_int = self.sigma_0_S_m * ((temp / 300.0) ** (1.5 - self.mobility_temp_exp)) * math.exp(
                exponent
            )
            return float(sigma_int + sigma_ric)

        # Insulator: dark thermally activated * Poole-Frenkel + RIC + breakdown
        ref_exp = self.trap_energy_eV / (2.0 * K_B_EV_K * 300.0)
        denom_t = 2.0 * K_B_EV_K * temp
        if e_mag > 0.0 and self.eps_r_inf > 0.0:
            beta_pf = POOLE_FRENKEL_CONST_EV_SQRT_NM_V / math.sqrt(self.eps_r_inf)
            delta_e_pf = min(self.trap_energy_eV, beta_pf * math.sqrt(e_mag))
            pf_raw = delta_e_pf / denom_t
        else:
            delta_e_pf = 0.0
            pf_raw = 0.0

        if pf_raw > 40.0:
            total_exp = ref_exp + (40.0 - self.trap_energy_eV / denom_t)
        else:
            e_eff = self.trap_energy_eV - delta_e_pf
            total_exp = ref_exp - e_eff / denom_t
        total_exp = max(-700.0, min(700.0, total_exp))
        sigma_dark_pf = self.sigma_0_S_m * math.exp(total_exp)

        sigma_bd = 0.0
        if self.breakdown_field_V_nm > 0.0 and e_mag >= self.breakdown_field_V_nm:
            overdrive = min(10.0, 10.0 * (e_mag / self.breakdown_field_V_nm - 1.0))
            sigma_bd = min(1.0e4, math.exp(overdrive))

        return float(sigma_dark_pf + sigma_ric + sigma_bd)

    def arrhenius_detrapping_rate_ns_inv(
        self,
        temperature_K: float = 300.0,
        e_field_V_nm: float = 0.0,
    ) -> float:
        """Poole-Frenkel assisted Arrhenius trap detrapping rate in ns^-1."""
        if not math.isfinite(temperature_K) or temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        if not math.isfinite(e_field_V_nm):
            raise ValueError(f"e_field_V_nm must be finite, got {e_field_V_nm}")
        if (
            self.category in (MaterialCategory.METAL, MaterialCategory.VACUUM)
            or self.attempt_freq_ns_inv <= 0.0
        ):
            return 0.0
        temp = max(float(temperature_K), 1.0)
        e_mag = abs(float(e_field_V_nm))
        if e_mag > 0.0 and self.eps_r_inf > 0.0:
            beta_pf = POOLE_FRENKEL_CONST_EV_SQRT_NM_V / math.sqrt(self.eps_r_inf)
            e_eff = max(0.0, self.trap_energy_eV - beta_pf * math.sqrt(e_mag))
        else:
            e_eff = max(0.0, self.trap_energy_eV)
        x = e_eff / (K_B_EV_K * temp)
        if x > 700.0:
            return 0.0
        return float(self.attempt_freq_ns_inv * math.exp(-x))

    # --- YAML / dict serialization ---
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category.value,
            "Z_eff": float(self.Z_eff),
            "A_eff": float(self.A_eff),
            "density_g_cm3": float(self.density_g_cm3),
            "mean_excitation_eV": float(self.mean_excitation_eV),
            "formula": self.formula,
            "molar_mass_g_mol": float(self.molar_mass_g_mol),
            "composition": {str(k): float(v) for k, v in self.composition.items()},
            "components": [
                {"symbol": el.symbol, "weight_fraction": float(w)} for el, w in self.components
            ],
            "band_gap_eV": float(self.band_gap_eV),
            "electron_affinity_eV": float(self.electron_affinity_eV),
            "work_function_eV": float(self.work_function_eV),
            "fermi_energy_eV": float(self.fermi_energy_eV),
            "varshni_alpha_eV_K": float(self.varshni_alpha_eV_K),
            "varshni_beta_K": float(self.varshni_beta_K),
            "dPhi_dT_eV_K": float(self.dPhi_dT_eV_K),
            "eps_r_static": float(self.eps_r_static),
            "eps_r_inf": float(self.eps_r_inf),
            "plasmon_energy_eV": float(self.plasmon_energy_eV),
            "plasmon_damping_eV": float(self.plasmon_damping_eV),
            "valence_electrons_per_formula": int(self.valence_electrons_per_formula),
            "sigma_0_S_m": float(self.sigma_0_S_m),
            "mobility_cm2_Vs": float(self.mobility_cm2_Vs),
            "mobility_temp_exp": float(self.mobility_temp_exp),
            "metal_tcr_K_inv": float(self.metal_tcr_K_inv),
            "hopping_energy_eV": float(self.hopping_energy_eV),
            "trap_density_cm3": float(self.trap_density_cm3),
            "trap_energy_eV": float(self.trap_energy_eV),
            "attempt_freq_ns_inv": float(self.attempt_freq_ns_inv),
            "ric_k": float(self.ric_k),
            "ric_delta": float(self.ric_delta),
            "breakdown_field_V_nm": float(self.breakdown_field_V_nm),
            "eh_pair_energy_eV": float(self.eh_pair_energy_eV),
            "sound_velocity_m_s": float(self.sound_velocity_m_s),
            "acoustic_deformation_eV": float(self.acoustic_deformation_eV),
            "q_max_nm_inv": float(self.q_max_nm_inv),
            "m_eff_ratio": float(self.m_eff_ratio),
            "lo_phonon_energy_eV": float(self.lo_phonon_energy_eV),
            "polaron_C_nm_inv": float(self.polaron_C_nm_inv),
            "polaron_gamma_eV_inv": float(self.polaron_gamma_eV_inv),
            "thermal_conductivity_W_mK": float(self.thermal_conductivity_W_mK),
            "specific_heat_J_kgK": float(self.specific_heat_J_kgK),
            "inner_shells": [s.to_dict() for s in self.inner_shells],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GeoMaterial:
        raw = dict(data)
        # Support either "category" or "material_class"
        cat_val = raw.pop("category", raw.pop("material_class", "insulator"))
        category = _coerce_category(cat_val)

        # Support "bandgap_eV" and ROOT "Z"/"A" aliases
        if "bandgap_eV" in raw and "band_gap_eV" not in raw:
            raw["band_gap_eV"] = raw.pop("bandgap_eV")
        if "Z" in raw and "Z_eff" not in raw:
            raw["Z_eff"] = raw.pop("Z")
        if "A" in raw and "A_eff" not in raw:
            raw["A_eff"] = raw.pop("A")

        raw_components = raw.pop("components", ())
        components_list: list[tuple[GeoElement, float]] = []
        if raw_components:
            has_atom_count = any("atom_count" in item for item in raw_components)
            if has_atom_count:
                masses: list[tuple[GeoElement, float]] = []
                total_m = 0.0
                for item in raw_components:
                    el = get_element(item["symbol"])
                    cnt = float(item["atom_count"])
                    if not math.isfinite(cnt) or cnt <= 0.0:
                        raise ValueError(
                            f"atom_count for {el.symbol} must be finite and > 0, got {cnt}"
                        )
                    m = cnt * el.A
                    masses.append((el, m))
                    total_m += m
                components_list = [(el, m / total_m) for el, m in masses]
            else:
                for item in raw_components:
                    el = get_element(item["symbol"])
                    components_list.append((el, float(item["weight_fraction"])))

        raw_shells = raw.pop("inner_shells", ())
        shells = tuple(
            s if isinstance(s, InnerShell) else InnerShell.from_dict(s) for s in raw_shells
        )

        composition = {str(k): float(v) for k, v in raw.pop("composition", {}).items()}

        return cls(
            category=category,
            components=tuple(components_list),
            composition=composition,
            inner_shells=shells,
            **raw,
        )

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> GeoMaterial:
        loaded = yaml.safe_load(yaml_str)
        if not isinstance(loaded, Mapping):
            raise ValueError("YAML content must deserialize to a mapping.")
        return cls.from_dict(loaded)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def load_yaml(cls, path: str | Path) -> GeoMaterial:
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"))


class GeoMixture(GeoMaterial):
    """Compound or alloy material with exact Bragg / Castaing effective-property mixing."""

    @classmethod
    def from_weight_fractions(
        cls,
        name: str,
        density_g_cm3: float,
        weight_fractions: Mapping[str | GeoElement, float],
        category: MaterialCategory = MaterialCategory.INSULATOR,
        normalize: bool = False,
        **kwargs: Any,
    ) -> GeoMixture:
        if not weight_fractions:
            raise ValueError("weight_fractions must be non-empty.")
        if not math.isfinite(density_g_cm3) or density_g_cm3 <= 0.0:
            raise ValueError(f"density_g_cm3 must be finite and > 0, got {density_g_cm3}")

        resolved: list[tuple[GeoElement, float]] = []
        total_w = 0.0
        for key, frac in weight_fractions.items():
            w = float(frac)
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"Weight fraction must be finite and > 0, got {w} for {key!r}")
            el = key if isinstance(key, GeoElement) else get_element(key)
            resolved.append((el, w))
            total_w += w

        if not normalize and abs(total_w - 1.0) > 1e-6:
            raise ValueError(
                f"Weight fractions must sum to 1.0 (got {total_w}); pass normalize=True to auto-normalize."
            )
        components = tuple((el, w / total_w) for el, w in resolved)

        z_eff = sum(w * el.Z for el, w in components)
        a_eff = 1.0 / sum(w / el.A for el, w in components)
        i_eff = _compute_bragg_mean_excitation(components)

        return cls(
            name=name,
            category=category,
            Z_eff=z_eff,
            A_eff=a_eff,
            density_g_cm3=density_g_cm3,
            mean_excitation_eV=i_eff,
            components=components,
            **kwargs,
        )

    @classmethod
    def from_atom_counts(
        cls,
        name: str,
        density_g_cm3: float,
        atom_counts: Mapping[str | GeoElement, float],
        category: MaterialCategory = MaterialCategory.INSULATOR,
        **kwargs: Any,
    ) -> GeoMixture:
        if not atom_counts:
            raise ValueError("atom_counts must be non-empty.")
        if not math.isfinite(density_g_cm3) or density_g_cm3 <= 0.0:
            raise ValueError(f"density_g_cm3 must be finite and > 0, got {density_g_cm3}")

        weights: dict[GeoElement, float] = {}
        comp_dict: dict[str, float] = {}
        molar_mass = 0.0
        for key, cnt in atom_counts.items():
            n = float(cnt)
            if not math.isfinite(n) or n <= 0.0:
                raise ValueError(f"Atom count must be finite and > 0, got {n} for {key!r}")
            el = key if isinstance(key, GeoElement) else get_element(key)
            weights[el] = weights.get(el, 0.0) + n * el.A
            comp_dict[el.symbol] = comp_dict.get(el.symbol, 0.0) + n
            molar_mass += n * el.A

        kwargs.setdefault("composition", comp_dict)
        kwargs.setdefault("molar_mass_g_mol", molar_mass)
        return cls.from_weight_fractions(
            name=name,
            density_g_cm3=density_g_cm3,
            weight_fractions=weights,
            category=category,
            normalize=True,
            **kwargs,
        )

    def add_element(
        self,
        element: GeoElement | str,
        natoms: float | None = None,
        *,
        weight_fraction: float | None = None,
    ) -> None:
        """Incrementally add an element by atom count (natoms) or weight fraction."""
        if (natoms is None) == (weight_fraction is None):
            raise ValueError(
                "add_element requires exactly one of 'natoms' or 'weight_fraction'."
            )
        el = element if isinstance(element, GeoElement) else get_element(element)

        if natoms is not None:
            if getattr(self, "_incremental_weights", None):
                raise ValueError(
                    "Cannot mix 'natoms' and 'weight_fraction' modes on the same GeoMixture."
                )
            n = float(natoms)
            if not math.isfinite(n) or n <= 0.0:
                raise ValueError(f"natoms must be finite and > 0, got {natoms}")
            atoms: dict[str, tuple[GeoElement, float]] | None = getattr(
                self, "_incremental_atoms", None
            )
            if atoms is None:
                atoms = {}
                if self.composition:
                    for sym, cnt in self.composition.items():
                        e_existing = get_element(sym)
                        atoms[e_existing.symbol] = (e_existing, float(cnt))
                elif self.components:
                    for e_existing, w_existing in self.components:
                        atoms[e_existing.symbol] = (e_existing, float(w_existing) / e_existing.A)
                self._incremental_atoms = atoms
            if el.symbol in atoms:
                prev_el, prev_n = atoms[el.symbol]
                atoms[el.symbol] = (prev_el, prev_n + n)
            else:
                atoms[el.symbol] = (el, n)

            total_mass = sum(cnt * e.A for e, cnt in atoms.values())
            components = tuple((e, (cnt * e.A) / total_mass) for e, cnt in atoms.values())
            self.components = components
            self.composition = {sym: cnt for sym, (_, cnt) in atoms.items()}
            self.molar_mass_g_mol = float(total_mass)
            self.Z_eff = float(sum(w * e.Z for e, w in components))
            self.A_eff = float(1.0 / sum(w / e.A for e, w in components))
            self.mean_excitation_eV = float(_compute_bragg_mean_excitation(components))
        else:
            assert weight_fraction is not None
            if getattr(self, "_incremental_atoms", None):
                raise ValueError(
                    "Cannot mix 'natoms' and 'weight_fraction' modes on the same GeoMixture."
                )
            wf = float(weight_fraction)
            if not math.isfinite(wf) or wf <= 0.0 or wf > 1.0:
                raise ValueError(f"weight_fraction must be in (0, 1], got {weight_fraction}")
            weights: dict[str, tuple[GeoElement, float]] | None = getattr(
                self, "_incremental_weights", None
            )
            if weights is None:
                weights = {}
                if self.components:
                    for e_existing, w_existing in self.components:
                        weights[e_existing.symbol] = (e_existing, float(w_existing))
            prev_total_w = sum(w for _, w in weights.values())
            total_w = prev_total_w + wf
            if total_w > 1.0 + 1.0e-6:
                raise ValueError(
                    f"Cumulative weight fractions exceed 1.0 (got {total_w:.6f})"
                )
            self._incremental_weights = weights
            if el.symbol in weights:
                prev_el, prev_w = weights[el.symbol]
                weights[el.symbol] = (prev_el, prev_w + wf)
            else:
                weights[el.symbol] = (el, wf)

            components = tuple((e, w / total_w) for e, w in weights.values())
            self.components = components
            mols = [(e.symbol, w / e.A) for e, w in components]
            total_mol = sum(v for _, v in mols)
            self.composition = {sym: v / total_mol for sym, v in mols}
            self.Z_eff = float(sum(w * e.Z for e, w in components))
            self.A_eff = float(1.0 / sum(w / e.A for e, w in components))
            self.molar_mass_g_mol = self.A_eff
            self.mean_excitation_eV = float(_compute_bragg_mean_excitation(components))

        if self.category != MaterialCategory.VACUUM:
            n_at = self.number_density_nm3()
            if n_at > 0.0:
                self.q_max_nm_inv = (6.0 * (math.pi**2) * n_at) ** (1.0 / 3.0)

    @property
    def weight_fractions(self) -> dict[str, float]:
        return {el.symbol: w for el, w in self.components}

    @property
    def atom_fractions(self) -> dict[str, float]:
        if not self.components:
            return {}
        mols = [(el.symbol, w / el.A) for el, w in self.components]
        total = sum(v for _, v in mols)
        return {sym: v / total for sym, v in mols}


_AUTO_MEDIUM_ID_COUNTER = itertools.count(1)


@dataclass(init=False)
class GeoMedium:
    """Tracking, EM, charging, thermal, and sensitive-detector medium (ROOT TGeoMedium)."""

    medium_id: int
    name: str
    material: GeoMaterial
    is_sensitive_detector: bool = False
    detector_id: int = -1
    field_type: FieldType = FieldType.NONE
    bias_voltage_V: float = 0.0
    is_floating_conductor: bool = False
    charging_enabled: bool = True
    temperature_K: float = 300.0
    max_step_nm: float = 1.0e6
    min_energy_eV: float = 1.0
    boundary_epsil_nm: float = 1.0e-4

    def __init__(
        self,
        medium_id: int | str | None = None,
        name: str | GeoMaterial | None = None,
        material: GeoMaterial | None = None,
        is_sensitive_detector: bool = False,
        detector_id: int | None = None,
        field_type: FieldType | str = FieldType.NONE,
        bias_voltage_V: float = 0.0,
        is_floating_conductor: bool = False,
        charging_enabled: bool = True,
        temperature_K: float = 300.0,
        max_step_nm: float = 1.0e6,
        min_energy_eV: float = 1.0,
        boundary_epsil_nm: float = 1.0e-4,
    ) -> None:
        if isinstance(medium_id, str):
            # Calling form: GeoMedium(name, material=...) or GeoMedium(name, mat)
            resolved_name = medium_id
            if isinstance(name, GeoMaterial) and material is None:
                resolved_material: GeoMaterial | None = name
            else:
                resolved_material = material
            resolved_mid: int | None = None
        else:
            resolved_mid = medium_id
            if name is None or isinstance(name, GeoMaterial):
                raise TypeError("GeoMedium requires a string 'name'")
            resolved_name = name
            resolved_material = material

        if resolved_material is None:
            from vsem_eb_ss.materials.library import VACUUM

            resolved_material = VACUUM

        if resolved_mid is None:
            self._auto_medium_id = True
            if resolved_material.category == MaterialCategory.VACUUM:
                resolved_mid = 0
            else:
                resolved_mid = next(_AUTO_MEDIUM_ID_COUNTER)
        else:
            self._auto_medium_id = False
            resolved_mid = int(resolved_mid)

        if detector_id is None:
            resolved_det_id = 0 if is_sensitive_detector else -1
        else:
            resolved_det_id = int(detector_id)

        self.medium_id = resolved_mid
        self.name = resolved_name
        self.material = resolved_material
        self.is_sensitive_detector = bool(is_sensitive_detector)
        self.detector_id = resolved_det_id
        self.field_type = field_type  # type: ignore[assignment]
        self.bias_voltage_V = float(bias_voltage_V)
        self.is_floating_conductor = bool(is_floating_conductor)
        self.charging_enabled = bool(charging_enabled)
        self.temperature_K = float(temperature_K)
        self.max_step_nm = float(max_step_nm)
        self.min_energy_eV = float(min_energy_eV)
        self.boundary_epsil_nm = float(boundary_epsil_nm)
        self.__post_init__()

    def __post_init__(self) -> None:
        self.field_type = FieldType(self.field_type)
        if not math.isfinite(self.bias_voltage_V):
            raise ValueError(f"bias_voltage_V must be finite, got {self.bias_voltage_V}")
        if not math.isfinite(self.temperature_K) or self.temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {self.temperature_K}")
        if not math.isfinite(self.max_step_nm) or self.max_step_nm <= 0.0:
            raise ValueError(f"max_step_nm must be finite and > 0, got {self.max_step_nm}")
        if not math.isfinite(self.min_energy_eV) or self.min_energy_eV < 0.0:
            raise ValueError(f"min_energy_eV must be finite and >= 0, got {self.min_energy_eV}")
        if not math.isfinite(self.boundary_epsil_nm) or self.boundary_epsil_nm <= 0.0:
            raise ValueError(
                f"boundary_epsil_nm must be finite and > 0, got {self.boundary_epsil_nm}"
            )
        if self.is_sensitive_detector and self.detector_id < 0:
            raise ValueError(
                "Sensitive detector medium must have detector_id >= 0, "
                f"got {self.detector_id}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "medium_id": int(self.medium_id),
            "name": self.name,
            "material": self.material.to_dict(),
            "is_sensitive_detector": bool(self.is_sensitive_detector),
            "detector_id": int(self.detector_id),
            "field_type": self.field_type.value,
            "bias_voltage_V": float(self.bias_voltage_V),
            "is_floating_conductor": bool(self.is_floating_conductor),
            "charging_enabled": bool(self.charging_enabled),
            "temperature_K": float(self.temperature_K),
            "max_step_nm": float(self.max_step_nm),
            "min_energy_eV": float(self.min_energy_eV),
            "boundary_epsil_nm": float(self.boundary_epsil_nm),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GeoMedium:
        raw = dict(data)
        mat_data = raw.pop("material")
        material = (
            mat_data if isinstance(mat_data, GeoMaterial) else GeoMaterial.from_dict(mat_data)
        )
        return cls(material=material, **raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> GeoMedium:
        loaded = yaml.safe_load(yaml_str)
        if not isinstance(loaded, Mapping):
            raise ValueError("YAML content must deserialize to a mapping.")
        return cls.from_dict(loaded)
