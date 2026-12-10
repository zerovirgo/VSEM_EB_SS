"""Numba CPU wavefront Monte Carlo kernels and flat compiled material tables.

Implements Feature #22 (CPU backend):
- ``CompiledMaterials`` (aliased as ``MaterialTables``): zero-Python-object flat arrays
  precomputed from M1 ``MaterialCrossSections`` for O(1) log-energy table lookups on both
  Numba ``@njit`` CPU and ``@cuda.jit`` GPU.
- Nebula-inspired 4-phase split-kernel wavefront Monte Carlo:
  - Phase A: Free-flight sampling & BVH boundary intersection
  - Phase B: Boundary crossing, quantum step-barrier transmission & Snell refraction,
    and sensitive detector hit recording
  - Phase C: 8-channel bulk scattering (Mott elastic, FPA/Mermin inelastic + plasmon SE,
    Gryzinski inner-shell + Auger/X-ray, acoustic & Fröhlich LO phonons, polaron trapping,
    bremsstrahlung X-ray) with unambiguous SE1/SE2/SE3/SE4 genealogy
  - Phase D: Host-side stream compaction & fixed-slot secondary queue append
- Shared deterministic ``SplitMix64`` / ``xorshift64*`` RNG ensuring exact parity with
  ``kernels_cuda.py`` under both real CUDA GPUs and ``NUMBA_ENABLE_CUDASIM=1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from vsem_eb_ss.core.constants import (
    ALPHA_FS,
    C_NM_NS,
    E_OVER_ME_NM_NS2_PER_V_NM,
    E_OVER_ME_RAD_NS_PER_T,
    GRYZINSKI_CONST_NM2_EV2,
    M_E_EV_C2,
    SE_ENERGY_CUTOFF_EV,
)
from vsem_eb_ss.core.schema import ParticleSpecies, ProcessType, TrackFlag
from vsem_eb_ss.geometry.navigator import (
    CompiledGeometry,
    bvh_find_next_boundary_single,
    bvh_locate_point_single,
    bvh_safety_distance_single,
)
from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
from vsem_eb_ss.materials.material import MaterialCategory

MAX_ELEMS: int = 6
MAX_SHELLS: int = 8
BREM_MIN_ENERGY_EV: float = 100.0

# Integer constants for Numba @njit / @cuda.jit kernels (matching IntEnum/IntFlag values)
SPECIES_PE: int = int(ParticleSpecies.PE)
SPECIES_BSE: int = int(ParticleSpecies.BSE)
SPECIES_SE1: int = int(ParticleSpecies.SE1)
SPECIES_SE2: int = int(ParticleSpecies.SE2)
SPECIES_SE3: int = int(ParticleSpecies.SE3)
SPECIES_SE4: int = int(ParticleSpecies.SE4)
SPECIES_AUGER: int = int(ParticleSpecies.AUGER)
SPECIES_XRAY_CHAR: int = int(ParticleSpecies.XRAY_CHAR)
SPECIES_XRAY_BREM: int = int(ParticleSpecies.XRAY_BREM)
SPECIES_ABSORBED: int = int(ParticleSpecies.ABSORBED)

PROC_PRIMARY: int = int(ProcessType.PRIMARY)
PROC_ELASTIC: int = int(ProcessType.ELASTIC)
PROC_INELASTIC_PLASMON: int = int(ProcessType.INELASTIC_PLASMON)
PROC_INELASTIC_IONIZATION: int = int(ProcessType.INELASTIC_IONIZATION)
PROC_PHONON_ACOUSTIC: int = int(ProcessType.PHONON_ACOUSTIC)
PROC_PHONON_LO: int = int(ProcessType.PHONON_LO)
PROC_POLARON_TRAP: int = int(ProcessType.POLARON_TRAP)
PROC_BOUNDARY_CROSS: int = int(ProcessType.BOUNDARY_CROSS)
PROC_SURFACE_BARRIER: int = int(ProcessType.SURFACE_BARRIER)
PROC_AUGER_EMIT: int = int(ProcessType.AUGER_EMIT)
PROC_XRAY_EMIT: int = int(ProcessType.XRAY_EMIT)
PROC_DETECTOR_HIT: int = int(ProcessType.DETECTOR_HIT)
PROC_TERMINATED: int = int(ProcessType.TERMINATED)

FLAG_ESCAPED: int = int(TrackFlag.ESCAPED)
FLAG_DETECTED: int = int(TrackFlag.DETECTED)
FLAG_TRAPPED: int = int(TrackFlag.TRAPPED)
FLAG_TERMINATED: int = int(TrackFlag.TERMINATED)
FLAG_REFLECTED: int = int(TrackFlag.REFLECTED)

ROLE_VACUUM: int = int(VolumeRole.VACUUM)
ROLE_SPECIMEN: int = int(VolumeRole.SPECIMEN)
ROLE_STAGE: int = int(VolumeRole.STAGE)
ROLE_CHAMBER_WALL: int = int(VolumeRole.CHAMBER_WALL)
ROLE_POLE_PIECE: int = int(VolumeRole.POLE_PIECE)
ROLE_APERTURE: int = int(VolumeRole.APERTURE)
ROLE_DETECTOR: int = int(VolumeRole.DETECTOR)
ROLE_DETECTOR_HOUSING: int = int(VolumeRole.DETECTOR_HOUSING)

ACTION_NONE: int = 0
ACTION_BOUNDARY: int = 1
ACTION_BULK_SCATTER: int = 2
ACTION_VACUUM_FREE: int = 3


# ---------------------------------------------------------------------------
# Flat Compiled Material Tables
# ---------------------------------------------------------------------------


@dataclass
class CompiledMaterials:
    """Flat, contiguous, zero-Python-object material tables for CPU and CUDA kernels."""

    n_media: int
    n_energy: int
    n_omega: int
    e_min_eV: float
    e_max_eV: float
    log_e_min: float
    inv_dlog_e: float
    temperature_K: float

    # Per-medium scalar arrays [M]
    mat_is_vacuum: np.ndarray  # int32[M]
    mat_is_metal: np.ndarray  # int32[M]
    mat_is_insulator: np.ndarray  # int32[M]
    mat_is_semiconductor: np.ndarray  # int32[M]
    mat_is_detector: np.ndarray  # int32[M]
    mat_detector_id: np.ndarray  # int32[M]
    mat_Z_eff: np.ndarray  # float64[M]
    mat_A_eff: np.ndarray  # float64[M]
    mat_density_g_cm3: np.ndarray  # float64[M]
    mat_n_at_nm3: np.ndarray  # float64[M]
    mat_work_function_eV: np.ndarray  # float64[M]
    mat_fermi_eV: np.ndarray  # float64[M]
    mat_affinity_eV: np.ndarray  # float64[M]
    mat_inner_potential_eV: np.ndarray  # float64[M]
    mat_band_gap_eV: np.ndarray  # float64[M]
    mat_plasmon_eV: np.ndarray  # float64[M]
    mat_lo_phonon_eV: np.ndarray  # float64[M]
    mat_min_energy_eV: np.ndarray  # float64[M]
    mat_max_step_nm: np.ndarray  # float64[M]
    mat_eh_pair_eV: np.ndarray  # float64[M]

    # Scattering rate tables [M, N_E] in nm^-1
    rate_elastic: np.ndarray
    rate_inelastic: np.ndarray
    rate_ionization: np.ndarray
    rate_phonon_ac: np.ndarray
    rate_phonon_lo_em: np.ndarray
    rate_phonon_lo_ab: np.ndarray
    rate_polaron: np.ndarray
    rate_brem: np.ndarray
    rate_total: np.ndarray

    # Inelastic energy-loss CDF tables [M, N_E, N_W]
    inel_omega: np.ndarray
    inel_cdf: np.ndarray

    # Per-medium element tables [M, MAX_ELEMS]
    elem_count: np.ndarray  # int32[M]
    elem_Z: np.ndarray  # float64[M, MAX_ELEMS]
    elem_n_nm3: np.ndarray  # float64[M, MAX_ELEMS]

    # Per-medium inner-shell tables [M, MAX_SHELLS]
    shell_count: np.ndarray  # int32[M]
    shell_binding_eV: np.ndarray  # float64[M, MAX_SHELLS]
    shell_n_elec: np.ndarray  # int32[M, MAX_SHELLS]
    shell_elem_n_nm3: np.ndarray  # float64[M, MAX_SHELLS]
    shell_fluor_yield: np.ndarray  # float64[M, MAX_SHELLS]
    shell_xray_eV: np.ndarray  # float64[M, MAX_SHELLS]
    shell_auger_eV: np.ndarray  # float64[M, MAX_SHELLS]


# Alias for cross-module ergonomics
MaterialTables = CompiledMaterials


def compile_materials(
    geometry: CompiledGeometry,
    temperature_K: float = 300.0,
    *,
    n_energy: int = 160,
    n_omega: int = 64,
    e_min_eV: float = 0.1,
    e_max_eV: float = 50_000.0,
    min_energy_override_eV: float | None = None,
) -> CompiledMaterials:
    """Compile flat lookup tables for all media in ``geometry.medium_map`` at ``temperature_K``."""
    t_val = float(temperature_K)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
    if int(n_energy) < 2 or int(n_omega) < 2:
        raise ValueError(f"n_energy and n_omega must be >= 2, got ({n_energy}, {n_omega})")
    if (
        not (math.isfinite(e_min_eV) and math.isfinite(e_max_eV))
        or e_min_eV <= 0.0
        or e_min_eV >= e_max_eV
    ):
        raise ValueError(
            f"Expected finite 0 < e_min_eV < e_max_eV, got ({e_min_eV}, {e_max_eV})"
        )
    temp = max(t_val, 1.0)
    medium_map = geometry.medium_map
    n_media = (max(medium_map.keys()) + 1) if medium_map else 1

    log_e_min = math.log(e_min_eV)
    inv_dlog_e = (n_energy - 1) / (math.log(e_max_eV) - log_e_min)
    energy_grid = np.geomspace(e_min_eV, e_max_eV, n_energy, dtype=np.float64)

    # Default unused slots to vacuum
    mat_is_vacuum = np.ones(n_media, dtype=np.int32)
    mat_is_metal = np.zeros(n_media, dtype=np.int32)
    mat_is_insulator = np.zeros(n_media, dtype=np.int32)
    mat_is_semiconductor = np.zeros(n_media, dtype=np.int32)
    mat_is_detector = np.zeros(n_media, dtype=np.int32)
    mat_detector_id = np.full(n_media, -1, dtype=np.int32)
    mat_Z_eff = np.zeros(n_media, dtype=np.float64)
    mat_A_eff = np.zeros(n_media, dtype=np.float64)
    mat_density_g_cm3 = np.zeros(n_media, dtype=np.float64)
    mat_n_at_nm3 = np.zeros(n_media, dtype=np.float64)
    mat_work_function_eV = np.zeros(n_media, dtype=np.float64)
    mat_fermi_eV = np.zeros(n_media, dtype=np.float64)
    mat_affinity_eV = np.zeros(n_media, dtype=np.float64)
    mat_inner_potential_eV = np.zeros(n_media, dtype=np.float64)
    mat_band_gap_eV = np.zeros(n_media, dtype=np.float64)
    mat_plasmon_eV = np.zeros(n_media, dtype=np.float64)
    mat_lo_phonon_eV = np.zeros(n_media, dtype=np.float64)
    mat_min_energy_eV = np.full(n_media, 1.0, dtype=np.float64)
    mat_max_step_nm = np.full(n_media, 1.0e6, dtype=np.float64)
    mat_eh_pair_eV = np.full(n_media, 3.6, dtype=np.float64)

    rate_elastic = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_inelastic = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_ionization = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_phonon_ac = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_phonon_lo_em = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_phonon_lo_ab = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_polaron = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_brem = np.zeros((n_media, n_energy), dtype=np.float64)
    rate_total = np.zeros((n_media, n_energy), dtype=np.float64)

    inel_omega = np.zeros((n_media, n_energy, n_omega), dtype=np.float64)
    inel_cdf = np.zeros((n_media, n_energy, n_omega), dtype=np.float64)

    elem_count = np.zeros(n_media, dtype=np.int32)
    elem_Z = np.zeros((n_media, MAX_ELEMS), dtype=np.float64)
    elem_n_nm3 = np.zeros((n_media, MAX_ELEMS), dtype=np.float64)

    shell_count = np.zeros(n_media, dtype=np.int32)
    shell_binding_eV = np.zeros((n_media, MAX_SHELLS), dtype=np.float64)
    shell_n_elec = np.zeros((n_media, MAX_SHELLS), dtype=np.int32)
    shell_elem_n_nm3 = np.zeros((n_media, MAX_SHELLS), dtype=np.float64)
    shell_fluor_yield = np.zeros((n_media, MAX_SHELLS), dtype=np.float64)
    shell_xray_eV = np.zeros((n_media, MAX_SHELLS), dtype=np.float64)
    shell_auger_eV = np.zeros((n_media, MAX_SHELLS), dtype=np.float64)

    # Cache MaterialCrossSections by material name to avoid redundant ELF table integration
    xs_cache: dict[str, MaterialCrossSections] = {}

    for mid, med in medium_map.items():
        mat = med.material
        is_vac = mat.category == MaterialCategory.VACUUM
        mat_is_vacuum[mid] = 1 if is_vac else 0
        mat_is_metal[mid] = 1 if mat.category == MaterialCategory.METAL else 0
        mat_is_insulator[mid] = 1 if mat.category == MaterialCategory.INSULATOR else 0
        mat_is_semiconductor[mid] = 1 if mat.category == MaterialCategory.SEMICONDUCTOR else 0
        mat_is_detector[mid] = 1 if med.is_sensitive_detector else 0
        mat_detector_id[mid] = int(med.detector_id)

        mat_Z_eff[mid] = float(mat.Z_eff)
        mat_A_eff[mid] = float(mat.A_eff)
        mat_density_g_cm3[mid] = float(mat.density_g_cm3)
        mat_n_at_nm3[mid] = float(mat.number_density_nm3())
        mat_work_function_eV[mid] = float(mat.work_function_eV_at(temp))
        mat_fermi_eV[mid] = float(mat.fermi_energy_eV) if mat.category == MaterialCategory.METAL else 0.0
        mat_affinity_eV[mid] = float(mat.electron_affinity_eV)
        mat_inner_potential_eV[mid] = float(mat.surface_barrier_eV(temp))
        mat_band_gap_eV[mid] = float(mat.band_gap_eV_at(temp))
        mat_plasmon_eV[mid] = float(mat.plasmon_energy_eV)
        mat_lo_phonon_eV[mid] = float(mat.lo_phonon_energy_eV)

        cutoff = float(med.min_energy_eV)
        if min_energy_override_eV is not None:
            cutoff = max(cutoff, float(min_energy_override_eV))
        # Physical vacuum-level cutoff (Nebula / Kieft & Bosch): electrons below
        # work function (metal) or electron affinity (semi/ins) cannot escape to vacuum.
        escape_thresh = (
            mat_work_function_eV[mid]
            if mat.category == MaterialCategory.METAL
            else mat_affinity_eV[mid]
        )
        mat_min_energy_eV[mid] = max(cutoff, escape_thresh, 0.5)
        mat_max_step_nm[mid] = max(float(med.max_step_nm), 1.0)
        mat_eh_pair_eV[mid] = max(float(mat.eh_pair_energy_eV), 0.1)

        if is_vac:
            continue

        xs = xs_cache.get(mat.name)
        if xs is None:
            xs = MaterialCrossSections(
                mat,
                n_energy_grid=n_energy,
                n_omega_grid=n_omega,
                e_min_eV=e_min_eV,
                e_max_eV=e_max_eV,
            )
            xs_cache[mat.name] = xs

        # Elements
        n_el = min(int(xs._elem_Z.size), MAX_ELEMS)
        elem_count[mid] = n_el
        for j in range(n_el):
            elem_Z[mid, j] = float(xs._elem_Z[j])
            elem_n_nm3[mid, j] = float(xs._elem_n_nm3[j])

        # Inner shells
        n_sh = min(len(mat.inner_shells), MAX_SHELLS)
        shell_count[mid] = n_sh
        for s_idx in range(n_sh):
            sh = mat.inner_shells[s_idx]
            shell_binding_eV[mid, s_idx] = float(sh.binding_energy_eV)
            shell_n_elec[mid, s_idx] = int(sh.n_electrons)
            shell_elem_n_nm3[mid, s_idx] = float(xs._elem_n_map.get(sh.element_symbol, 0.0))
            shell_fluor_yield[mid, s_idx] = float(sh.fluorescence_yield)
            shell_xray_eV[mid, s_idx] = float(sh.xray_energy_eV)
            shell_auger_eV[mid, s_idx] = float(sh.auger_energy_eV)

        # Inelastic CDF tables
        inel_omega[mid] = xs.inel_omega_grid_table
        inel_cdf[mid] = xs.inel_cdf_table

        # Scattering rates on log-energy grid
        z_scale = min(1.0, float(mat.Z_eff) / 14.0) if mat.Z_eff > 0.0 else 0.0
        for k in range(n_energy):
            e_val = float(energy_grid[k])
            r_el = xs.elastic_inv_mfp_nm_inv(e_val)
            r_in = xs.inelastic_inv_mfp_nm_inv(e_val)
            r_ion = xs.inner_shell_inv_mfp_nm_inv(e_val)
            r_ac = xs.acoustic_phonon_inv_mfp_nm_inv(e_val, temp)
            r_lo_em, r_lo_ab = xs.lo_phonon_inv_mfp_nm_inv(e_val, temp)
            r_pol = xs.polaron_inv_mfp_nm_inv(e_val)
            if e_val > BREM_MIN_ENERGY_EV and z_scale > 0.0 and r_el > 0.0:
                r_br = (
                    r_el
                    * ALPHA_FS
                    * (e_val / M_E_EV_C2)
                    * math.log(e_val / BREM_MIN_ENERGY_EV)
                    * z_scale
                )
            else:
                r_br = 0.0

            rate_elastic[mid, k] = r_el
            rate_inelastic[mid, k] = r_in
            rate_ionization[mid, k] = r_ion
            rate_phonon_ac[mid, k] = r_ac
            rate_phonon_lo_em[mid, k] = r_lo_em
            rate_phonon_lo_ab[mid, k] = r_lo_ab
            rate_polaron[mid, k] = r_pol
            rate_brem[mid, k] = r_br
            rate_total[mid, k] = r_el + r_in + r_ion + r_ac + r_lo_em + r_lo_ab + r_pol + r_br

    return CompiledMaterials(
        n_media=n_media,
        n_energy=n_energy,
        n_omega=n_omega,
        e_min_eV=e_min_eV,
        e_max_eV=e_max_eV,
        log_e_min=log_e_min,
        inv_dlog_e=inv_dlog_e,
        temperature_K=temp,
        mat_is_vacuum=np.ascontiguousarray(mat_is_vacuum),
        mat_is_metal=np.ascontiguousarray(mat_is_metal),
        mat_is_insulator=np.ascontiguousarray(mat_is_insulator),
        mat_is_semiconductor=np.ascontiguousarray(mat_is_semiconductor),
        mat_is_detector=np.ascontiguousarray(mat_is_detector),
        mat_detector_id=np.ascontiguousarray(mat_detector_id),
        mat_Z_eff=np.ascontiguousarray(mat_Z_eff),
        mat_A_eff=np.ascontiguousarray(mat_A_eff),
        mat_density_g_cm3=np.ascontiguousarray(mat_density_g_cm3),
        mat_n_at_nm3=np.ascontiguousarray(mat_n_at_nm3),
        mat_work_function_eV=np.ascontiguousarray(mat_work_function_eV),
        mat_fermi_eV=np.ascontiguousarray(mat_fermi_eV),
        mat_affinity_eV=np.ascontiguousarray(mat_affinity_eV),
        mat_inner_potential_eV=np.ascontiguousarray(mat_inner_potential_eV),
        mat_band_gap_eV=np.ascontiguousarray(mat_band_gap_eV),
        mat_plasmon_eV=np.ascontiguousarray(mat_plasmon_eV),
        mat_lo_phonon_eV=np.ascontiguousarray(mat_lo_phonon_eV),
        mat_min_energy_eV=np.ascontiguousarray(mat_min_energy_eV),
        mat_max_step_nm=np.ascontiguousarray(mat_max_step_nm),
        mat_eh_pair_eV=np.ascontiguousarray(mat_eh_pair_eV),
        rate_elastic=np.ascontiguousarray(rate_elastic),
        rate_inelastic=np.ascontiguousarray(rate_inelastic),
        rate_ionization=np.ascontiguousarray(rate_ionization),
        rate_phonon_ac=np.ascontiguousarray(rate_phonon_ac),
        rate_phonon_lo_em=np.ascontiguousarray(rate_phonon_lo_em),
        rate_phonon_lo_ab=np.ascontiguousarray(rate_phonon_lo_ab),
        rate_polaron=np.ascontiguousarray(rate_polaron),
        rate_brem=np.ascontiguousarray(rate_brem),
        rate_total=np.ascontiguousarray(rate_total),
        inel_omega=np.ascontiguousarray(inel_omega),
        inel_cdf=np.ascontiguousarray(inel_cdf),
        elem_count=np.ascontiguousarray(elem_count),
        elem_Z=np.ascontiguousarray(elem_Z),
        elem_n_nm3=np.ascontiguousarray(elem_n_nm3),
        shell_count=np.ascontiguousarray(shell_count),
        shell_binding_eV=np.ascontiguousarray(shell_binding_eV),
        shell_n_elec=np.ascontiguousarray(shell_n_elec),
        shell_elem_n_nm3=np.ascontiguousarray(shell_elem_n_nm3),
        shell_fluor_yield=np.ascontiguousarray(shell_fluor_yield),
        shell_xray_eV=np.ascontiguousarray(shell_xray_eV),
        shell_auger_eV=np.ascontiguousarray(shell_auger_eV),
    )


build_material_tables = compile_materials


# ---------------------------------------------------------------------------
# Quantum Step-Barrier Helper (Public & @njit)
# ---------------------------------------------------------------------------


@njit
def surface_barrier_transmission(e_perp_eV: float, delta_u_eV: float) -> float:
    """Quantum mechanical step-barrier transmission probability T(E_perp, Delta_U).

    For ``Delta_U > 0`` (exiting into lower inner potential, e.g., solid -> vacuum):
    returns 0 if ``E_perp <= Delta_U``, else ``4 * sqrt(E_perp * (E_perp - Delta_U)) /
    (sqrt(E_perp) + sqrt(E_perp - Delta_U))^2``.
    For ``Delta_U <= 0`` (entering higher inner potential, e.g., vacuum -> solid):
    uses the same exact quantum step formula with ``E_perp - Delta_U > E_perp``.
    """
    if e_perp_eV <= 0.0:
        return 0.0
    e_after = e_perp_eV - delta_u_eV
    if e_after <= 0.0:
        return 0.0
    k1 = math.sqrt(e_perp_eV)
    k2 = math.sqrt(e_after)
    denom = k1 + k2
    if denom <= 0.0:
        return 0.0
    return (4.0 * k1 * k2) / (denom * denom)


@njit
def quantum_barrier_transmission(
    energy_eV: float,
    cos_theta: float,
    barrier_eV: float,
) -> float:
    """Quantum mechanical step-barrier transmission probability ``T(E, cos_theta, U_0)``.

    Computes the surface-normal kinetic energy ``E_perp = E * cos^2(theta)`` for
    outward incidence (``cos_theta > 0``) and delegates to
    :func:`surface_barrier_transmission`.
    """
    if (
        math.isnan(energy_eV)
        or math.isnan(cos_theta)
        or math.isnan(barrier_eV)
        or energy_eV <= 0.0
        or cos_theta <= 0.0
    ):
        return 0.0
    c = cos_theta if cos_theta <= 1.0 else 1.0
    e_perp = energy_eV * c * c
    return surface_barrier_transmission(e_perp, barrier_eV)


# ---------------------------------------------------------------------------
# Shared Deterministic uint64 RNG (SplitMix64 + xorshift64*)
# ---------------------------------------------------------------------------


@njit
def splitmix64(x: np.uint64) -> np.uint64:
    """SplitMix64 hash guaranteeing non-zero uint64 output for xorshift64* seeding."""
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    if z == np.uint64(0):
        z = np.uint64(0x9E3779B97F4A7C15)
    return z


@njit
def _rng_next_f64(rng_state: np.ndarray, idx: int) -> float:
    """Advance xorshift64* state at ``rng_state[idx]`` and return uniform float64 in [0, 1)."""
    x = rng_state[idx]
    x = x ^ (x >> np.uint64(12))
    x = x ^ (x << np.uint64(25))
    x = x ^ (x >> np.uint64(27))
    rng_state[idx] = x
    val = (x * np.uint64(2685821657736338717)) >> np.uint64(11)
    return float(val) * (1.0 / 9007199254740992.0)


# ---------------------------------------------------------------------------
# Wavefront Structure-of-Arrays (SoA) Buffers
# ---------------------------------------------------------------------------


@dataclass
class WavefrontBuffers:
    """SoA active particle state, per-step scratch, and zero-atomic fixed-slot outputs."""

    n_active: int

    # Active particle state [N]
    pos: np.ndarray  # float64[N, 3]
    dir: np.ndarray  # float64[N, 3]
    energy: np.ndarray  # float64[N]
    time_ns: np.ndarray  # float64[N]
    track_id: np.ndarray  # int64[N]
    parent_id: np.ndarray  # int64[N]
    event_id: np.ndarray  # int64[N]
    event_time_ns: np.ndarray  # float64[N]
    pixel_ix: np.ndarray  # int32[N]
    pixel_iy: np.ndarray  # int32[N]
    generation: np.ndarray  # int32[N]
    species_hint: np.ndarray  # int32[N]
    node_id: np.ndarray  # int32[N]
    medium_id: np.ndarray  # int32[N]
    origin_vol_id: np.ndarray  # int32[N]
    initial_energy: np.ndarray  # float64[N]
    path_len: np.ndarray  # float64[N]
    alive: np.ndarray  # int32[N]
    flags: np.ndarray  # int32[N]
    bse_flag: np.ndarray  # int32[N]
    entered_specimen: np.ndarray  # int32[N]
    rng_state: np.ndarray  # uint64[N]

    # Per-step scratch [N]
    step_action: np.ndarray  # int32[N]
    step_dist: np.ndarray  # float64[N]
    step_norm: np.ndarray  # float64[N, 3]
    step_next_node: np.ndarray  # int32[N]
    step_next_med: np.ndarray  # int32[N]

    # Fixed-slot secondary output [2*N]
    sec_valid: np.ndarray  # int32[2*N]
    sec_pos: np.ndarray  # float64[2*N, 3]
    sec_dir: np.ndarray  # float64[2*N, 3]
    sec_energy: np.ndarray  # float64[2*N]
    sec_time_ns: np.ndarray  # float64[2*N]
    sec_parent_id: np.ndarray  # int64[2*N]
    sec_event_id: np.ndarray  # int64[2*N]
    sec_event_time_ns: np.ndarray  # float64[2*N]
    sec_pixel_ix: np.ndarray  # int32[2*N]
    sec_pixel_iy: np.ndarray  # int32[2*N]
    sec_generation: np.ndarray  # int32[2*N]
    sec_species: np.ndarray  # int32[2*N]
    sec_node_id: np.ndarray  # int32[2*N]
    sec_medium_id: np.ndarray  # int32[2*N]
    sec_bse_flag: np.ndarray  # int32[2*N]
    sec_entered_specimen: np.ndarray  # int32[2*N]
    sec_rng_seed: np.ndarray  # uint64[2*N]

    # Fixed-slot vertex output [N]
    vtx_valid: np.ndarray  # int32[N]
    vtx_track_id: np.ndarray  # int64[N]
    vtx_pos: np.ndarray  # float64[N, 3]
    vtx_time_ns: np.ndarray  # float64[N]
    vtx_process: np.ndarray  # int32[N]
    vtx_vol_id: np.ndarray  # int32[N]
    vtx_dE: np.ndarray  # float64[N]

    # Fixed-slot detector hit output [N]
    hit_valid: np.ndarray  # int32[N]
    hit_event_id: np.ndarray  # int64[N]
    hit_track_id: np.ndarray  # int64[N]
    hit_det_id: np.ndarray  # int32[N]
    hit_seg_id: np.ndarray  # int32[N]
    hit_pos: np.ndarray  # float64[N, 3]
    hit_dir: np.ndarray  # float64[N, 3]
    hit_energy: np.ndarray  # float64[N]
    hit_tof_ns: np.ndarray  # float64[N]
    hit_pixel_ix: np.ndarray  # int32[N]
    hit_pixel_iy: np.ndarray  # int32[N]
    hit_species: np.ndarray  # int32[N]
    hit_origin_vol: np.ndarray  # int32[N]

    # Fixed-slot charge/energy deposition output [N]
    edep_valid: np.ndarray  # int32[N]
    edep_pos: np.ndarray  # float64[N, 3]
    edep_charge_e: np.ndarray  # float64[N]
    edep_energy_eV: np.ndarray  # float64[N]


def allocate_wavefront_buffers(n_active: int) -> WavefrontBuffers:
    """Allocate C-contiguous SoA buffers for a wavefront of ``n_active`` particles."""
    n = int(n_active)
    n2 = 2 * n
    return WavefrontBuffers(
        n_active=n,
        pos=np.zeros((n, 3), dtype=np.float64),
        dir=np.zeros((n, 3), dtype=np.float64),
        energy=np.zeros(n, dtype=np.float64),
        time_ns=np.zeros(n, dtype=np.float64),
        track_id=np.zeros(n, dtype=np.int64),
        parent_id=np.full(n, -1, dtype=np.int64),
        event_id=np.zeros(n, dtype=np.int64),
        event_time_ns=np.zeros(n, dtype=np.float64),
        pixel_ix=np.zeros(n, dtype=np.int32),
        pixel_iy=np.zeros(n, dtype=np.int32),
        generation=np.zeros(n, dtype=np.int32),
        species_hint=np.zeros(n, dtype=np.int32),
        node_id=np.zeros(n, dtype=np.int32),
        medium_id=np.zeros(n, dtype=np.int32),
        origin_vol_id=np.zeros(n, dtype=np.int32),
        initial_energy=np.zeros(n, dtype=np.float64),
        path_len=np.zeros(n, dtype=np.float64),
        alive=np.ones(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.int32),
        bse_flag=np.zeros(n, dtype=np.int32),
        entered_specimen=np.zeros(n, dtype=np.int32),
        rng_state=np.ones(n, dtype=np.uint64),
        step_action=np.zeros(n, dtype=np.int32),
        step_dist=np.zeros(n, dtype=np.float64),
        step_norm=np.zeros((n, 3), dtype=np.float64),
        step_next_node=np.full(n, -1, dtype=np.int32),
        step_next_med=np.full(n, -1, dtype=np.int32),
        sec_valid=np.zeros(n2, dtype=np.int32),
        sec_pos=np.zeros((n2, 3), dtype=np.float64),
        sec_dir=np.zeros((n2, 3), dtype=np.float64),
        sec_energy=np.zeros(n2, dtype=np.float64),
        sec_time_ns=np.zeros(n2, dtype=np.float64),
        sec_parent_id=np.full(n2, -1, dtype=np.int64),
        sec_event_id=np.zeros(n2, dtype=np.int64),
        sec_event_time_ns=np.zeros(n2, dtype=np.float64),
        sec_pixel_ix=np.zeros(n2, dtype=np.int32),
        sec_pixel_iy=np.zeros(n2, dtype=np.int32),
        sec_generation=np.zeros(n2, dtype=np.int32),
        sec_species=np.zeros(n2, dtype=np.int32),
        sec_node_id=np.zeros(n2, dtype=np.int32),
        sec_medium_id=np.zeros(n2, dtype=np.int32),
        sec_bse_flag=np.zeros(n2, dtype=np.int32),
        sec_entered_specimen=np.zeros(n2, dtype=np.int32),
        sec_rng_seed=np.ones(n2, dtype=np.uint64),
        vtx_valid=np.zeros(n, dtype=np.int32),
        vtx_track_id=np.zeros(n, dtype=np.int64),
        vtx_pos=np.zeros((n, 3), dtype=np.float64),
        vtx_time_ns=np.zeros(n, dtype=np.float64),
        vtx_process=np.zeros(n, dtype=np.int32),
        vtx_vol_id=np.zeros(n, dtype=np.int32),
        vtx_dE=np.zeros(n, dtype=np.float64),
        hit_valid=np.zeros(n, dtype=np.int32),
        hit_event_id=np.zeros(n, dtype=np.int64),
        hit_track_id=np.zeros(n, dtype=np.int64),
        hit_det_id=np.full(n, -1, dtype=np.int32),
        hit_seg_id=np.zeros(n, dtype=np.int32),
        hit_pos=np.zeros((n, 3), dtype=np.float64),
        hit_dir=np.zeros((n, 3), dtype=np.float64),
        hit_energy=np.zeros(n, dtype=np.float64),
        hit_tof_ns=np.zeros(n, dtype=np.float64),
        hit_pixel_ix=np.zeros(n, dtype=np.int32),
        hit_pixel_iy=np.zeros(n, dtype=np.int32),
        hit_species=np.zeros(n, dtype=np.int32),
        hit_origin_vol=np.zeros(n, dtype=np.int32),
        edep_valid=np.zeros(n, dtype=np.int32),
        edep_pos=np.zeros((n, 3), dtype=np.float64),
        edep_charge_e=np.zeros(n, dtype=np.float64),
        edep_energy_eV=np.zeros(n, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Pure Scalar Physics Device Helpers (@njit)
# ---------------------------------------------------------------------------


@njit
def _lookup_rate(
    table: np.ndarray,
    med: int,
    energy_eV: float,
    e_min_eV: float,
    log_e_min: float,
    inv_dlog_e: float,
    n_energy: int,
) -> float:
    e_clamped = energy_eV if energy_eV > e_min_eV else e_min_eV
    u_e = (math.log(e_clamped) - log_e_min) * inv_dlog_e
    if u_e <= 0.0:
        return table[med, 0]
    max_u = float(n_energy - 1) - 1.0e-9
    if u_e >= max_u:
        return table[med, n_energy - 1]
    i0 = int(u_e)
    frac = u_e - float(i0)
    return (1.0 - frac) * table[med, i0] + frac * table[med, i0 + 1]


@njit
def _electron_speed_nm_ns(energy_eV: float) -> float:
    if energy_eV <= 0.0:
        return 0.0
    denom = energy_eV + M_E_EV_C2
    beta = math.sqrt(energy_eV * (energy_eV + 2.0 * M_E_EV_C2)) / denom
    return beta * C_NM_NS


@njit
def _rotate_direction(
    dx: float, dy: float, dz: float, cos_th: float, phi: float
) -> tuple[float, float, float]:
    """Rotate unit direction ``(dx, dy, dz)`` by polar ``cos_th`` and azimuth ``phi``."""
    sin_th_sq = 1.0 - cos_th * cos_th
    sin_th = math.sqrt(sin_th_sq) if sin_th_sq > 0.0 else 0.0
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    if abs(dz) > 0.999999:
        sgn = 1.0 if dz >= 0.0 else -1.0
        nx = sin_th * cos_p
        ny = sin_th * sin_p
        nz = sgn * cos_th
    else:
        r_xy = math.sqrt(dx * dx + dy * dy)
        inv_r = 1.0 / r_xy
        # Orthonormal basis u = (dx*dz/r, dy*dz/r, -r), v = (-dy/r, dx/r, 0)
        ux = dx * dz * inv_r
        uy = dy * dz * inv_r
        uz = -r_xy
        vx = -dy * inv_r
        vy = dx * inv_r
        nx = cos_th * dx + sin_th * (cos_p * ux + sin_p * vx)
        ny = cos_th * dy + sin_th * (cos_p * uy + sin_p * vy)
        nz = cos_th * dz + sin_th * (cos_p * uz)

    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm > 1.0e-15:
        inv_n = 1.0 / norm
        return nx * inv_n, ny * inv_n, nz * inv_n
    return dx, dy, dz


@njit
def _mott_sigma_nm2_scalar(energy_eV: float, z_val: float) -> float:
    if energy_eV <= 1.0e-6 or z_val <= 0.0:
        return 0.0
    e_keV = energy_eV / 1000.0 if energy_eV > 1.0 else 1.0e-3
    sqrt_e = math.sqrt(e_keV)
    z17 = z_val**1.7
    gamma = 1.0 + energy_eV / M_E_EV_C2
    tmp = 1.0 + energy_eV / (2.0 * M_E_EV_C2)
    rel_factor = (gamma * gamma) / (tmp * tmp)
    denom = e_keV + 0.005 * z17 * sqrt_e + 0.0007 * (z_val * z_val) / sqrt_e
    return (3.0e-4 * z17 / denom) * rel_factor


@njit
def _gryzinski_sigma_scalar(energy_eV: float, eb_eV: float, n_elec: int) -> float:
    if eb_eV <= 0.0 or n_elec <= 0:
        return 0.0
    u = energy_eV / eb_eV
    if u <= 1.0 + 1.0e-7:
        return 0.0
    ratio = (u - 1.0) / (u + 1.0)
    g_u = (
        (1.0 / u)
        * (ratio * math.sqrt(ratio))
        * (1.0 + (2.0 / 3.0) * (1.0 - 1.0 / (2.0 * u)) * math.log(2.7 + math.sqrt(u - 1.0)))
    )
    return float(n_elec) * (GRYZINSKI_CONST_NM2_EV2 / (eb_eV * eb_eV)) * g_u


@njit
def _sample_frohlich_cos_theta_scalar(energy_eV: float, new_energy_eV: float, u: float) -> float:
    if energy_eV <= 0.0 or new_energy_eV <= 0.0:
        return 1.0 - 2.0 * u
    sq_e = math.sqrt(energy_eV)
    sq_ep = math.sqrt(new_energy_eV)
    diff = abs(sq_e - sq_ep)
    if diff <= 1.0e-12 * (sq_e + sq_ep):
        return 1.0
    ratio = (sq_e + sq_ep) / diff
    b_val = ratio * ratio
    if b_val > 1.0e100:
        return 1.0 - 2.0 * u
    b_pow = b_val**u
    cos_th = ((energy_eV + new_energy_eV) / (2.0 * sq_e * sq_ep)) * (1.0 - b_pow) + b_pow
    if cos_th < -1.0:
        return -1.0
    if cos_th > 1.0:
        return 1.0
    return cos_th


@njit
def _classify_secondary_species(
    role: int, parent_gen: int, parent_bse: int, parent_entered_spec: int
) -> int:
    if role == ROLE_SPECIMEN:
        if parent_bse == 1:
            return SPECIES_SE2
        return SPECIES_SE1
    if (role == ROLE_POLE_PIECE or role == ROLE_APERTURE) and parent_gen == 0 and parent_entered_spec == 0:
        return SPECIES_SE4
    if (
        role == ROLE_STAGE
        or role == ROLE_CHAMBER_WALL
        or role == ROLE_POLE_PIECE
        or role == ROLE_APERTURE
        or role == ROLE_DETECTOR_HOUSING
    ):
        return SPECIES_SE3
    return SPECIES_SE1


@njit
def _finalize_escaped_species(
    species_hint: int, generation: int, entered_specimen: int, bse_flag: int, energy_eV: float
) -> int:
    if species_hint == SPECIES_XRAY_CHAR or species_hint == SPECIES_XRAY_BREM or species_hint == SPECIES_AUGER:
        return species_hint
    if generation == 0:
        if entered_specimen == 1 and bse_flag == 1 and energy_eV >= SE_ENERGY_CUTOFF_EV:
            return SPECIES_BSE
        return SPECIES_PE
    return species_hint


# ---------------------------------------------------------------------------
# Phase A: Free-Flight Sampling & BVH Boundary Intersection
# ---------------------------------------------------------------------------


@njit
def kernel_phase_a_step_cpu(
    n_active: int,
    pos: np.ndarray,
    direction: np.ndarray,
    energy: np.ndarray,
    time_ns: np.ndarray,
    species_hint: np.ndarray,
    node_id: np.ndarray,
    medium_id: np.ndarray,
    path_len: np.ndarray,
    alive: np.ndarray,
    flags: np.ndarray,
    rng_state: np.ndarray,
    step_action: np.ndarray,
    step_dist: np.ndarray,
    step_norm: np.ndarray,
    step_next_node: np.ndarray,
    step_next_med: np.ndarray,
    edep_valid: np.ndarray,
    edep_pos: np.ndarray,
    edep_charge_e: np.ndarray,
    edep_energy_eV: np.ndarray,
    # Geometry
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    tri_normal: np.ndarray,
    tri_node_id: np.ndarray,
    bvh_bbox_min: np.ndarray,
    bvh_bbox_max: np.ndarray,
    bvh_left: np.ndarray,
    bvh_right: np.ndarray,
    bvh_tri_start: np.ndarray,
    bvh_tri_count: np.ndarray,
    node_depth: np.ndarray,
    node_medium_id: np.ndarray,
    node_bbox_min: np.ndarray,
    node_bbox_max: np.ndarray,
    world_bbox_min: np.ndarray,
    world_bbox_max: np.ndarray,
    epsil_nm: float,
    # Materials
    mat_is_vacuum: np.ndarray,
    mat_min_energy_eV: np.ndarray,
    mat_max_step_nm: np.ndarray,
    rate_total: np.ndarray,
    e_min_eV: float,
    log_e_min: float,
    inv_dlog_e: float,
    n_energy: int,
    max_vacuum_step_nm: float,
    skip_vacuum_electrons: int,
) -> None:
    """Phase A CPU kernel: free-flight sampling, BVH boundary intersection, kinematics."""
    for i in range(n_active):
        step_action[i] = ACTION_NONE
        edep_valid[i] = 0
        edep_charge_e[i] = 0.0
        edep_energy_eV[i] = 0.0

        if alive[i] == 0:
            continue

        m = medium_id[i]
        sp = species_hint[i]
        is_photon = sp == SPECIES_XRAY_CHAR or sp == SPECIES_XRAY_BREM
        is_vac = mat_is_vacuum[m] == 1

        if is_vac and (not is_photon) and skip_vacuum_electrons == 1:
            # Deferred to Lorentz EM pusher on host
            step_action[i] = ACTION_VACUUM_FREE
            continue

        e_cur = energy[i]
        if is_photon:
            s_free = max_vacuum_step_nm
        elif is_vac:
            s_max = mat_max_step_nm[m]
            s_free = max_vacuum_step_nm if max_vacuum_step_nm < s_max else s_max
        else:
            if e_cur < mat_min_energy_eV[m]:
                alive[i] = 0
                flags[i] = flags[i] | FLAG_TERMINATED
                edep_valid[i] = 1
                edep_pos[i, 0] = pos[i, 0]
                edep_pos[i, 1] = pos[i, 1]
                edep_pos[i, 2] = pos[i, 2]
                edep_charge_e[i] = -1.0
                edep_energy_eV[i] = e_cur
                energy[i] = 0.0
                continue
            r_tot = _lookup_rate(
                rate_total, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy
            )
            if r_tot <= 0.0:
                alive[i] = 0
                flags[i] = flags[i] | FLAG_TERMINATED
                edep_valid[i] = 1
                edep_pos[i, 0] = pos[i, 0]
                edep_pos[i, 1] = pos[i, 1]
                edep_pos[i, 2] = pos[i, 2]
                edep_charge_e[i] = -1.0
                edep_energy_eV[i] = e_cur
                energy[i] = 0.0
                continue
            u = _rng_next_f64(rng_state, i)
            if u < 1.0e-15:
                u = 1.0e-15
            s_free = -math.log(u) / r_tot
            s_max = mat_max_step_nm[m]
            if s_free > s_max:
                s_free = s_max

        dist, nx, ny, nz, next_node, next_med = bvh_find_next_boundary_single(
            pos[i, 0],
            pos[i, 1],
            pos[i, 2],
            direction[i, 0],
            direction[i, 1],
            direction[i, 2],
            s_free,
            epsil_nm,
            tri_v0,
            tri_v1,
            tri_v2,
            tri_normal,
            tri_node_id,
            bvh_bbox_min,
            bvh_bbox_max,
            bvh_left,
            bvh_right,
            bvh_tri_start,
            bvh_tri_count,
            node_depth,
            node_medium_id,
            node_bbox_min,
            node_bbox_max,
            world_bbox_min,
            world_bbox_max,
        )

        # Advance position, path length, and relativistic flight time
        pos[i, 0] += dist * direction[i, 0]
        pos[i, 1] += dist * direction[i, 1]
        pos[i, 2] += dist * direction[i, 2]
        path_len[i] += dist
        speed = C_NM_NS if is_photon else _electron_speed_nm_ns(e_cur)
        if speed < 1.0e-12:
            speed = 1.0e-12
        time_ns[i] += dist / speed

        step_dist[i] = dist
        step_norm[i, 0] = nx
        step_norm[i, 1] = ny
        step_norm[i, 2] = nz
        step_next_node[i] = next_node
        step_next_med[i] = next_med

        if next_node != node_id[i]:
            step_action[i] = ACTION_BOUNDARY
        elif is_vac or is_photon:
            step_action[i] = ACTION_VACUUM_FREE
        else:
            step_action[i] = ACTION_BULK_SCATTER


# ---------------------------------------------------------------------------
# Phase B: Boundary Crossing, Surface Barrier & Detector Hit
# ---------------------------------------------------------------------------


@njit
def kernel_phase_b_boundary_cpu(
    n_active: int,
    pos: np.ndarray,
    direction: np.ndarray,
    energy: np.ndarray,
    time_ns: np.ndarray,
    track_id: np.ndarray,
    event_id: np.ndarray,
    event_time_ns: np.ndarray,
    pixel_ix: np.ndarray,
    pixel_iy: np.ndarray,
    generation: np.ndarray,
    species_hint: np.ndarray,
    node_id: np.ndarray,
    medium_id: np.ndarray,
    origin_vol_id: np.ndarray,
    alive: np.ndarray,
    flags: np.ndarray,
    bse_flag: np.ndarray,
    entered_specimen: np.ndarray,
    rng_state: np.ndarray,
    step_action: np.ndarray,
    step_norm: np.ndarray,
    step_next_node: np.ndarray,
    step_next_med: np.ndarray,
    # Outputs
    vtx_valid: np.ndarray,
    vtx_track_id: np.ndarray,
    vtx_pos: np.ndarray,
    vtx_time_ns: np.ndarray,
    vtx_process: np.ndarray,
    vtx_vol_id: np.ndarray,
    vtx_dE: np.ndarray,
    hit_valid: np.ndarray,
    hit_event_id: np.ndarray,
    hit_track_id: np.ndarray,
    hit_det_id: np.ndarray,
    hit_seg_id: np.ndarray,
    hit_pos: np.ndarray,
    hit_dir: np.ndarray,
    hit_energy: np.ndarray,
    hit_tof_ns: np.ndarray,
    hit_pixel_ix: np.ndarray,
    hit_pixel_iy: np.ndarray,
    hit_species: np.ndarray,
    hit_origin_vol: np.ndarray,
    # Geometry metadata
    node_is_sensitive: np.ndarray,
    node_detector_id: np.ndarray,
    node_segment_id: np.ndarray,
    node_role: np.ndarray,
    epsil_nm: float,
    # Material properties
    mat_is_vacuum: np.ndarray,
    mat_fermi_eV: np.ndarray,
    mat_inner_potential_eV: np.ndarray,
) -> None:
    """Phase B CPU kernel: World exit, detector hit, quantum barrier & Snell refraction."""
    for i in range(n_active):
        vtx_valid[i] = 0
        hit_valid[i] = 0

        if alive[i] == 0 or step_action[i] != ACTION_BOUNDARY:
            continue

        cur_node = node_id[i]
        cur_med = medium_id[i]
        next_node = step_next_node[i]
        next_med = step_next_med[i]
        sp = species_hint[i]
        is_photon = sp == SPECIES_XRAY_CHAR or sp == SPECIES_XRAY_BREM

        # 1. Exited World bounding box
        if next_node < 0:
            final_sp = _finalize_escaped_species(
                sp, generation[i], entered_specimen[i], bse_flag[i], energy[i]
            )
            species_hint[i] = final_sp
            alive[i] = 0
            flags[i] = flags[i] | FLAG_ESCAPED
            node_id[i] = -1
            vtx_valid[i] = 1
            vtx_track_id[i] = track_id[i]
            vtx_pos[i, 0] = pos[i, 0]
            vtx_pos[i, 1] = pos[i, 1]
            vtx_pos[i, 2] = pos[i, 2]
            vtx_time_ns[i] = time_ns[i]
            vtx_process[i] = PROC_BOUNDARY_CROSS
            vtx_vol_id[i] = cur_node
            vtx_dE[i] = 0.0
            continue

        # 2. Entered Sensitive Detector Volume
        if node_is_sensitive[next_node]:
            final_sp = _finalize_escaped_species(
                sp, generation[i], entered_specimen[i], bse_flag[i], energy[i]
            )
            species_hint[i] = final_sp
            hit_valid[i] = 1
            hit_event_id[i] = event_id[i]
            hit_track_id[i] = track_id[i]
            hit_det_id[i] = node_detector_id[next_node]
            hit_seg_id[i] = node_segment_id[next_node]
            hit_pos[i, 0] = pos[i, 0]
            hit_pos[i, 1] = pos[i, 1]
            hit_pos[i, 2] = pos[i, 2]
            hit_dir[i, 0] = direction[i, 0]
            hit_dir[i, 1] = direction[i, 1]
            hit_dir[i, 2] = direction[i, 2]
            hit_energy[i] = energy[i]
            hit_tof_ns[i] = time_ns[i]
            hit_pixel_ix[i] = pixel_ix[i]
            hit_pixel_iy[i] = pixel_iy[i]
            hit_species[i] = final_sp
            hit_origin_vol[i] = origin_vol_id[i]

            alive[i] = 0
            flags[i] = flags[i] | FLAG_DETECTED | FLAG_ESCAPED
            node_id[i] = next_node
            medium_id[i] = next_med

            vtx_valid[i] = 1
            vtx_track_id[i] = track_id[i]
            vtx_pos[i, 0] = pos[i, 0]
            vtx_pos[i, 1] = pos[i, 1]
            vtx_pos[i, 2] = pos[i, 2]
            vtx_time_ns[i] = time_ns[i]
            vtx_process[i] = PROC_DETECTOR_HIT
            vtx_vol_id[i] = next_node
            vtx_dE[i] = energy[i]
            continue

        # 3. Material interface crossing
        dx = direction[i, 0]
        dy = direction[i, 1]
        dz = direction[i, 2]
        nx = step_norm[i, 0]
        ny = step_norm[i, 1]
        nz = step_norm[i, 2]

        # Orient normal along crossing direction so c_i = dot(d, n) > 0
        c_i = dx * nx + dy * ny + dz * nz
        if c_i < 0.0:
            nx = -nx
            ny = -ny
            nz = -nz
            c_i = -c_i

        # Photons cross ballistically with T = 1
        if is_photon or cur_med == next_med:
            pos[i, 0] += epsil_nm * dx
            pos[i, 1] += epsil_nm * dy
            pos[i, 2] += epsil_nm * dz
            node_id[i] = next_node
            medium_id[i] = next_med
            vtx_valid[i] = 1
            vtx_track_id[i] = track_id[i]
            vtx_pos[i, 0] = pos[i, 0]
            vtx_pos[i, 1] = pos[i, 1]
            vtx_pos[i, 2] = pos[i, 2]
            vtx_time_ns[i] = time_ns[i]
            vtx_process[i] = PROC_BOUNDARY_CROSS
            vtx_vol_id[i] = next_node
            vtx_dE[i] = 0.0
            continue

        # Electron quantum step-barrier & Snell refraction
        u0_a = mat_inner_potential_eV[cur_med]
        u0_b = mat_inner_potential_eV[next_med]
        ef_a = mat_fermi_eV[cur_med]
        ef_b = mat_fermi_eV[next_med]
        delta_u = u0_a - u0_b
        e_tot_a = energy[i] + ef_a
        e_perp = e_tot_a * c_i * c_i

        transmitted = False
        if delta_u <= 0.0:
            # Vacuum -> solid or lower U0 -> higher U0: check quantum step transmission
            t_prob = surface_barrier_transmission(e_perp, delta_u)
            # For vacuum->solid high-E electrons T ~ 1; sample quantum reflection
            u_bar = _rng_next_f64(rng_state, i)
            transmitted = u_bar < t_prob
        else:
            if e_perp > delta_u:
                t_prob = surface_barrier_transmission(e_perp, delta_u)
                u_bar = _rng_next_f64(rng_state, i)
                transmitted = u_bar < t_prob

        if not transmitted:
            # Specular reflection back into cur_med
            rx = dx - 2.0 * c_i * nx
            ry = dy - 2.0 * c_i * ny
            rz = dz - 2.0 * c_i * nz
            rnorm = math.sqrt(rx * rx + ry * ry + rz * rz)
            if rnorm > 1.0e-15:
                direction[i, 0] = rx / rnorm
                direction[i, 1] = ry / rnorm
                direction[i, 2] = rz / rnorm
            pos[i, 0] -= epsil_nm * nx
            pos[i, 1] -= epsil_nm * ny
            pos[i, 2] -= epsil_nm * nz
            flags[i] = flags[i] | FLAG_REFLECTED

            vtx_valid[i] = 1
            vtx_track_id[i] = track_id[i]
            vtx_pos[i, 0] = pos[i, 0]
            vtx_pos[i, 1] = pos[i, 1]
            vtx_pos[i, 2] = pos[i, 2]
            vtx_time_ns[i] = time_ns[i]
            vtx_process[i] = PROC_SURFACE_BARRIER
            vtx_vol_id[i] = cur_node
            vtx_dE[i] = 0.0
        else:
            # Transmit & refract (Snell's law)
            e_tot_b = e_tot_a - delta_u
            if e_tot_b < 1.0e-9:
                e_tot_b = 1.0e-9
            e_b = e_tot_b - ef_b
            if e_b < 0.0:
                e_b = 0.0
            energy[i] = e_b

            scale_par = math.sqrt(e_tot_a / e_tot_b)
            e_perp_after = e_perp - delta_u
            if e_perp_after < 0.0:
                e_perp_after = 0.0
            c_t = math.sqrt(e_perp_after / e_tot_b)

            dpx = dx - c_i * nx
            dpy = dy - c_i * ny
            dpz = dz - c_i * nz
            tx = scale_par * dpx + c_t * nx
            ty = scale_par * dpy + c_t * ny
            tz = scale_par * dpz + c_t * nz
            tnorm = math.sqrt(tx * tx + ty * ty + tz * tz)
            if tnorm > 1.0e-15:
                tx /= tnorm
                ty /= tnorm
                tz /= tnorm
            direction[i, 0] = tx
            direction[i, 1] = ty
            direction[i, 2] = tz

            # Push strictly into next_node along normal (robust even at grazing)
            push_x = nx if c_t < 0.1 else tx
            push_y = ny if c_t < 0.1 else ty
            push_z = nz if c_t < 0.1 else tz
            pos[i, 0] += epsil_nm * push_x
            pos[i, 1] += epsil_nm * push_y
            pos[i, 2] += epsil_nm * push_z

            prev_role = node_role[cur_node]
            next_role = node_role[next_node]
            node_id[i] = next_node
            medium_id[i] = next_med

            if next_role == ROLE_SPECIMEN:
                entered_specimen[i] = 1
            if prev_role == ROLE_SPECIMEN and mat_is_vacuum[next_med] == 1:
                if generation[i] == 0:
                    if tz > 0.0:
                        bse_flag[i] = 1
                        if e_b >= SE_ENERGY_CUTOFF_EV:
                            species_hint[i] = SPECIES_BSE
                    else:
                        bse_flag[i] = 0
                elif (
                    species_hint[i] != SPECIES_AUGER
                    and species_hint[i] != SPECIES_XRAY_CHAR
                    and species_hint[i] != SPECIES_XRAY_BREM
                    and e_b >= SE_ENERGY_CUTOFF_EV
                ):
                    species_hint[i] = SPECIES_BSE

            vtx_valid[i] = 1
            vtx_track_id[i] = track_id[i]
            vtx_pos[i, 0] = pos[i, 0]
            vtx_pos[i, 1] = pos[i, 1]
            vtx_pos[i, 2] = pos[i, 2]
            vtx_time_ns[i] = time_ns[i]
            vtx_process[i] = PROC_BOUNDARY_CROSS
            vtx_vol_id[i] = next_node
            vtx_dE[i] = delta_u


# ---------------------------------------------------------------------------
# Phase C: Bulk Scattering, Secondary Cascades & Genealogy
# ---------------------------------------------------------------------------


@njit
def kernel_phase_c_scatter_cpu(
    n_active: int,
    pos: np.ndarray,
    direction: np.ndarray,
    energy: np.ndarray,
    time_ns: np.ndarray,
    track_id: np.ndarray,
    event_id: np.ndarray,
    event_time_ns: np.ndarray,
    pixel_ix: np.ndarray,
    pixel_iy: np.ndarray,
    generation: np.ndarray,
    species_hint: np.ndarray,
    node_id: np.ndarray,
    medium_id: np.ndarray,
    alive: np.ndarray,
    flags: np.ndarray,
    bse_flag: np.ndarray,
    entered_specimen: np.ndarray,
    rng_state: np.ndarray,
    step_action: np.ndarray,
    # Secondary slots [2*N]
    sec_valid: np.ndarray,
    sec_pos: np.ndarray,
    sec_dir: np.ndarray,
    sec_energy: np.ndarray,
    sec_time_ns: np.ndarray,
    sec_parent_id: np.ndarray,
    sec_event_id: np.ndarray,
    sec_event_time_ns: np.ndarray,
    sec_pixel_ix: np.ndarray,
    sec_pixel_iy: np.ndarray,
    sec_generation: np.ndarray,
    sec_species: np.ndarray,
    sec_node_id: np.ndarray,
    sec_medium_id: np.ndarray,
    sec_bse_flag: np.ndarray,
    sec_entered_specimen: np.ndarray,
    sec_rng_seed: np.ndarray,
    # Vertex & edep outputs [N]
    vtx_valid: np.ndarray,
    vtx_track_id: np.ndarray,
    vtx_pos: np.ndarray,
    vtx_time_ns: np.ndarray,
    vtx_process: np.ndarray,
    vtx_vol_id: np.ndarray,
    vtx_dE: np.ndarray,
    edep_valid: np.ndarray,
    edep_pos: np.ndarray,
    edep_charge_e: np.ndarray,
    edep_energy_eV: np.ndarray,
    # Geometry metadata
    node_role: np.ndarray,
    # Material tables
    mat_is_metal: np.ndarray,
    mat_Z_eff: np.ndarray,
    mat_fermi_eV: np.ndarray,
    mat_band_gap_eV: np.ndarray,
    mat_plasmon_eV: np.ndarray,
    mat_lo_phonon_eV: np.ndarray,
    mat_min_energy_eV: np.ndarray,
    rate_elastic: np.ndarray,
    rate_inelastic: np.ndarray,
    rate_ionization: np.ndarray,
    rate_phonon_ac: np.ndarray,
    rate_phonon_lo_em: np.ndarray,
    rate_phonon_lo_ab: np.ndarray,
    rate_polaron: np.ndarray,
    rate_brem: np.ndarray,
    rate_total: np.ndarray,
    inel_omega: np.ndarray,
    inel_cdf: np.ndarray,
    elem_count: np.ndarray,
    elem_Z: np.ndarray,
    elem_n_nm3: np.ndarray,
    shell_count: np.ndarray,
    shell_binding_eV: np.ndarray,
    shell_n_elec: np.ndarray,
    shell_elem_n_nm3: np.ndarray,
    shell_fluor_yield: np.ndarray,
    shell_xray_eV: np.ndarray,
    shell_auger_eV: np.ndarray,
    e_min_eV: float,
    log_e_min: float,
    inv_dlog_e: float,
    n_energy: int,
    n_omega: int,
    max_generation: int,
    enable_auger: int,
    enable_xray: int,
    enable_brem: int,
) -> None:
    """Phase C CPU kernel: 8-channel bulk scattering, cascade emission, and genealogy."""
    for i in range(n_active):
        s0 = 2 * i
        s1 = s0 + 1
        sec_valid[s0] = 0
        sec_valid[s1] = 0

        if alive[i] == 0 or step_action[i] != ACTION_BULK_SCATTER:
            continue

        m = medium_id[i]
        e_cur = energy[i]
        r_el = _lookup_rate(rate_elastic, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_in = _lookup_rate(rate_inelastic, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_ion = _lookup_rate(rate_ionization, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_ac = _lookup_rate(rate_phonon_ac, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_lo_em = _lookup_rate(
            rate_phonon_lo_em, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy
        )
        r_lo_ab = _lookup_rate(
            rate_phonon_lo_ab, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy
        )
        r_pol = _lookup_rate(rate_polaron, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_br = (
            _lookup_rate(rate_brem, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
            if enable_brem == 1
            else 0.0
        )

        r_tot = r_el + r_in + r_ion + r_ac + r_lo_em + r_lo_ab + r_pol + r_br
        if r_tot <= 0.0:
            alive[i] = 0
            flags[i] = flags[i] | FLAG_TERMINATED
            edep_valid[i] = 1
            edep_pos[i, 0] = pos[i, 0]
            edep_pos[i, 1] = pos[i, 1]
            edep_pos[i, 2] = pos[i, 2]
            edep_charge_e[i] = -1.0
            edep_energy_eV[i] = e_cur
            energy[i] = 0.0
            continue

        pick = _rng_next_f64(rng_state, i) * r_tot
        phi = 2.0 * math.pi * _rng_next_f64(rng_state, i)
        cur_node = node_id[i]
        cur_role = node_role[cur_node]
        dx = direction[i, 0]
        dy = direction[i, 1]
        dz = direction[i, 2]

        proc = PROC_ELASTIC
        dE = 0.0
        charge_delta = 0.0
        energy_dep = 0.0

        # --- Channel 1: Elastic Mott ---
        acc = r_el
        if pick < acc:
            proc = PROC_ELASTIC
            n_el = elem_count[m]
            z_i = mat_Z_eff[m]
            if n_el == 1:
                z_i = elem_Z[m, 0]
            elif n_el > 1:
                el_tot = 0.0
                for j in range(n_el):
                    el_tot += elem_n_nm3[m, j] * _mott_sigma_nm2_scalar(e_cur, elem_Z[m, j])
                if el_tot > 0.0:
                    u_el = _rng_next_f64(rng_state, i) * el_tot
                    el_acc = 0.0
                    for j in range(n_el):
                        el_acc += elem_n_nm3[m, j] * _mott_sigma_nm2_scalar(e_cur, elem_Z[m, j])
                        if u_el <= el_acc:
                            z_i = elem_Z[m, j]
                            break

            e_keV = e_cur / 1000.0 if e_cur > 1.0 else 1.0e-3
            z15 = z_i**1.5
            f_iso = (0.002 * z15) / (math.sqrt(e_keV) + 0.01 * z15)
            if f_iso > 0.5:
                f_iso = 0.5
            u1 = _rng_next_f64(rng_state, i)
            u2 = _rng_next_f64(rng_state, i)
            if u1 < f_iso:
                cos_th = 1.0 - 2.0 * u2
            else:
                e_rel = e_cur * (1.0 + e_cur / (2.0 * M_E_EV_C2))
                if e_rel < 1.0e-12:
                    e_rel = 1.0e-12
                eta = 3.4 * (z_i ** (2.0 / 3.0)) / e_rel
                cos_th = 1.0 - (2.0 * eta * u2) / (1.0 + eta - u2)
            if cos_th < -1.0:
                cos_th = -1.0
            elif cos_th > 1.0:
                cos_th = 1.0
            ndx, ndy, ndz = _rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            if generation[i] == 0 and entered_specimen[i] == 1 and ndz > 0.0:
                bse_flag[i] = 1

        # --- Channel 2: Inelastic FPA / Mermin Plasmon ---
        elif pick < acc + r_in:
            proc = PROC_INELASTIC_PLASMON
            # Binary search on inelastic CDF table
            e_cl = e_cur if e_cur > e_min_eV else e_min_eV
            ie = int((math.log(e_cl) - log_e_min) * inv_dlog_e)
            if ie < 0:
                ie = 0
            elif ie >= n_energy:
                ie = n_energy - 1
            if inel_cdf[m, ie, n_omega - 1] <= 0.0 and ie + 1 < n_energy:
                ie += 1

            u_w = _rng_next_f64(rng_state, i)
            if inel_cdf[m, ie, n_omega - 1] <= 0.0:
                w_min = 0.05 if mat_is_metal[m] == 1 else max(mat_band_gap_eV[m], 0.05)
                dE = mat_plasmon_eV[m]
                if dE < w_min:
                    dE = w_min
                if dE > e_cur:
                    dE = e_cur
            else:
                lo = 0
                hi = n_omega - 1
                while lo < hi:
                    mid_idx = (lo + hi) // 2
                    if inel_cdf[m, ie, mid_idx] < u_w:
                        lo = mid_idx + 1
                    else:
                        hi = mid_idx
                if lo == 0:
                    dE = inel_omega[m, ie, 0]
                else:
                    c0 = inel_cdf[m, ie, lo - 1]
                    c1 = inel_cdf[m, ie, lo]
                    w0 = inel_omega[m, ie, lo - 1]
                    w1 = inel_omega[m, ie, lo]
                    frac = (u_w - c0) / (c1 - c0) if c1 > c0 else 0.0
                    dE = w0 + frac * (w1 - w0)
                if dE < 0.0:
                    dE = 0.0
                elif dE > e_cur:
                    dE = e_cur

            ef = mat_fermi_eV[m] if mat_is_metal[m] == 1 else 0.0
            e_int = e_cur + ef
            if e_int < 1.0e-12:
                e_int = 1.0e-12
            ratio_de = dE / e_int
            cos_th = math.sqrt(1.0 - ratio_de) if ratio_de < 1.0 else 0.0
            ndx, ndy, ndz = _rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz

            if mat_is_metal[m] == 1:
                u_f = _rng_next_f64(rng_state, i)
                e_prime = ef * (u_f ** (2.0 / 3.0))
                se_E = dE + e_prime - ef
            else:
                u_v = _rng_next_f64(rng_state, i)
                e_avail = dE - mat_band_gap_eV[m]
                se_E = e_avail * u_v if e_avail > 0.0 else 0.0
            if se_E < 0.0:
                se_E = 0.0

            energy[i] = e_cur - dE if e_cur > dE else 0.0
            energy_dep = dE

            if se_E >= mat_min_energy_eV[m] and generation[i] < max_generation:
                cos_s = math.sqrt(ratio_de) if ratio_de < 1.0 else 1.0
                sdx, sdy, sdz = _rotate_direction(dx, dy, dz, cos_s, phi + math.pi)
                sec_sp = _classify_secondary_species(
                    cur_role, generation[i], bse_flag[i], entered_specimen[i]
                )
                sec_valid[s0] = 1
                sec_pos[s0, 0] = pos[i, 0]
                sec_pos[s0, 1] = pos[i, 1]
                sec_pos[s0, 2] = pos[i, 2]
                sec_dir[s0, 0] = sdx
                sec_dir[s0, 1] = sdy
                sec_dir[s0, 2] = sdz
                sec_energy[s0] = se_E
                sec_time_ns[s0] = time_ns[i]
                sec_parent_id[s0] = track_id[i]
                sec_event_id[s0] = event_id[i]
                sec_event_time_ns[s0] = event_time_ns[i]
                sec_pixel_ix[s0] = pixel_ix[i]
                sec_pixel_iy[s0] = pixel_iy[i]
                sec_generation[s0] = generation[i] + 1
                sec_species[s0] = sec_sp
                sec_node_id[s0] = cur_node
                sec_medium_id[s0] = m
                sec_bse_flag[s0] = 1 if sec_sp == SPECIES_SE2 else 0
                sec_entered_specimen[s0] = entered_specimen[i]
                sec_rng_seed[s0] = splitmix64(rng_state[i] ^ np.uint64(s0 + 1))
                # Hole left behind in solid
                charge_delta += 1.0

        # --- Channel 3: Inner-Shell Ionization + Auger / XRAY_CHAR ---
        elif pick < acc + r_in + r_ion and shell_count[m] > 0:
            n_sh = shell_count[m]
            s_tot = 0.0
            for s_idx in range(n_sh):
                s_tot += shell_elem_n_nm3[m, s_idx] * _gryzinski_sigma_scalar(
                    e_cur, shell_binding_eV[m, s_idx], shell_n_elec[m, s_idx]
                )
            if s_tot <= 0.0:
                # Sub-threshold electron (e_cur <= min(E_b)): interpolated rate_ionization
                # was non-zero across the threshold bin. Treat as clean null scatter.
                continue

            proc = PROC_INELASTIC_IONIZATION
            chosen_s = -1
            u_s = _rng_next_f64(rng_state, i) * s_tot
            s_acc = 0.0
            for s_idx in range(n_sh):
                s_term = shell_elem_n_nm3[m, s_idx] * _gryzinski_sigma_scalar(
                    e_cur, shell_binding_eV[m, s_idx], shell_n_elec[m, s_idx]
                )
                if s_term > 0.0:
                    chosen_s = s_idx
                    s_acc += s_term
                    if u_s <= s_acc:
                        break
            if chosen_s < 0:
                continue

            eb = shell_binding_eV[m, chosen_s]
            u_e = _rng_next_f64(rng_state, i)
            denom = 1.0 - u_e * (1.0 - eb / e_cur)
            if denom < 1.0e-12:
                denom = 1.0e-12
            dE = eb / denom
            if dE < eb:
                dE = eb
            if dE > e_cur:
                dE = e_cur
            se_E = dE - eb
            if se_E < 0.0:
                se_E = 0.0

            ratio_de = dE / e_cur if e_cur > 1.0e-12 else 0.0
            cos_th = math.sqrt(1.0 - ratio_de) if ratio_de < 1.0 else 0.0
            ndx, ndy, ndz = _rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = e_cur - dE if e_cur > dE else 0.0
            energy_dep = dE

            if se_E >= mat_min_energy_eV[m] and generation[i] < max_generation:
                cos_s = math.sqrt(ratio_de) if ratio_de < 1.0 else 1.0
                sdx, sdy, sdz = _rotate_direction(dx, dy, dz, cos_s, phi + math.pi)
                sec_sp = _classify_secondary_species(
                    cur_role, generation[i], bse_flag[i], entered_specimen[i]
                )
                sec_valid[s0] = 1
                sec_pos[s0, 0] = pos[i, 0]
                sec_pos[s0, 1] = pos[i, 1]
                sec_pos[s0, 2] = pos[i, 2]
                sec_dir[s0, 0] = sdx
                sec_dir[s0, 1] = sdy
                sec_dir[s0, 2] = sdz
                sec_energy[s0] = se_E
                sec_time_ns[s0] = time_ns[i]
                sec_parent_id[s0] = track_id[i]
                sec_event_id[s0] = event_id[i]
                sec_event_time_ns[s0] = event_time_ns[i]
                sec_pixel_ix[s0] = pixel_ix[i]
                sec_pixel_iy[s0] = pixel_iy[i]
                sec_generation[s0] = generation[i] + 1
                sec_species[s0] = sec_sp
                sec_node_id[s0] = cur_node
                sec_medium_id[s0] = m
                sec_bse_flag[s0] = 1 if sec_sp == SPECIES_SE2 else 0
                sec_entered_specimen[s0] = entered_specimen[i]
                sec_rng_seed[s0] = splitmix64(rng_state[i] ^ np.uint64(s0 + 1))
                charge_delta += 1.0

            # Shell relaxation: Characteristic X-ray vs. Auger electron
            if generation[i] < max_generation:
                u_rel = _rng_next_f64(rng_state, i)
                u_iso_c = 1.0 - 2.0 * _rng_next_f64(rng_state, i)
                u_iso_p = 2.0 * math.pi * _rng_next_f64(rng_state, i)
                sin_iso = math.sqrt(max(0.0, 1.0 - u_iso_c * u_iso_c))
                rx = sin_iso * math.cos(u_iso_p)
                ry = sin_iso * math.sin(u_iso_p)
                rz = u_iso_c
                if u_rel < shell_fluor_yield[m, chosen_s]:
                    e_xr = shell_xray_eV[m, chosen_s]
                    if enable_xray == 1 and e_xr > 0.0:
                        sec_valid[s1] = 1
                        sec_pos[s1, 0] = pos[i, 0]
                        sec_pos[s1, 1] = pos[i, 1]
                        sec_pos[s1, 2] = pos[i, 2]
                        sec_dir[s1, 0] = rx
                        sec_dir[s1, 1] = ry
                        sec_dir[s1, 2] = rz
                        sec_energy[s1] = e_xr
                        sec_time_ns[s1] = time_ns[i]
                        sec_parent_id[s1] = track_id[i]
                        sec_event_id[s1] = event_id[i]
                        sec_event_time_ns[s1] = event_time_ns[i]
                        sec_pixel_ix[s1] = pixel_ix[i]
                        sec_pixel_iy[s1] = pixel_iy[i]
                        sec_generation[s1] = generation[i] + 1
                        sec_species[s1] = SPECIES_XRAY_CHAR
                        sec_node_id[s1] = cur_node
                        sec_medium_id[s1] = m
                        sec_bse_flag[s1] = 0
                        sec_entered_specimen[s1] = entered_specimen[i]
                        sec_rng_seed[s1] = splitmix64(rng_state[i] ^ np.uint64(s1 + 1))
                else:
                    e_aug = shell_auger_eV[m, chosen_s]
                    if enable_auger == 1 and e_aug >= mat_min_energy_eV[m]:
                        sec_valid[s1] = 1
                        sec_pos[s1, 0] = pos[i, 0]
                        sec_pos[s1, 1] = pos[i, 1]
                        sec_pos[s1, 2] = pos[i, 2]
                        sec_dir[s1, 0] = rx
                        sec_dir[s1, 1] = ry
                        sec_dir[s1, 2] = rz
                        sec_energy[s1] = e_aug
                        sec_time_ns[s1] = time_ns[i]
                        sec_parent_id[s1] = track_id[i]
                        sec_event_id[s1] = event_id[i]
                        sec_event_time_ns[s1] = event_time_ns[i]
                        sec_pixel_ix[s1] = pixel_ix[i]
                        sec_pixel_iy[s1] = pixel_iy[i]
                        sec_generation[s1] = generation[i] + 1
                        sec_species[s1] = SPECIES_AUGER
                        sec_node_id[s1] = cur_node
                        sec_medium_id[s1] = m
                        sec_bse_flag[s1] = 0
                        sec_entered_specimen[s1] = entered_specimen[i]
                        sec_rng_seed[s1] = splitmix64(rng_state[i] ^ np.uint64(s1 + 1))
                        charge_delta += 1.0

        # --- Channel 4: Acoustic Phonon ---
        elif pick < acc + r_in + r_ion + r_ac:
            proc = PROC_PHONON_ACOUSTIC
            cos_th = 1.0 - 2.0 * _rng_next_f64(rng_state, i)
            ndx, ndy, ndz = _rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            # Small lattice thermalization loss (~k_B T acoustic phonon)
            dE = 0.025 if e_cur > 0.025 else e_cur
            energy[i] = e_cur - dE
            energy_dep = dE

        # --- Channel 5: Fröhlich LO Phonon Emission ---
        elif pick < acc + r_in + r_ion + r_ac + r_lo_em:
            proc = PROC_PHONON_LO
            hw = mat_lo_phonon_eV[m]
            dE = hw
            e_new = e_cur - hw if e_cur > hw else 0.0
            u_f = _rng_next_f64(rng_state, i)
            cos_th = _sample_frohlich_cos_theta_scalar(e_cur, e_new, u_f)
            ndx, ndy, ndz = _rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = e_new
            energy_dep = hw

        # --- Channel 6: Fröhlich LO Phonon Absorption ---
        elif pick < acc + r_in + r_ion + r_ac + r_lo_em + r_lo_ab:
            proc = PROC_PHONON_LO
            hw = mat_lo_phonon_eV[m]
            dE = -hw
            e_new = e_cur + hw
            u_f = _rng_next_f64(rng_state, i)
            cos_th = _sample_frohlich_cos_theta_scalar(e_cur, e_new, u_f)
            ndx, ndy, ndz = _rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = e_new

        # --- Channel 7: Polaron Self-Trapping ---
        elif pick < acc + r_in + r_ion + r_ac + r_lo_em + r_lo_ab + r_pol:
            proc = PROC_POLARON_TRAP
            dE = e_cur
            energy_dep = e_cur
            charge_delta -= 1.0
            energy[i] = 0.0
            alive[i] = 0
            flags[i] = flags[i] | FLAG_TRAPPED | FLAG_TERMINATED

        # --- Channel 8: Bremsstrahlung X-Ray Emission ---
        else:
            proc = PROC_XRAY_EMIT
            k_min = BREM_MIN_ENERGY_EV if BREM_MIN_ENERGY_EV < 0.5 * e_cur else 0.5 * e_cur
            if k_min < 1.0:
                k_min = 1.0
            u_k = _rng_next_f64(rng_state, i)
            k_eV = k_min * ((e_cur / k_min) ** u_k) if e_cur > k_min else e_cur
            if k_eV > e_cur:
                k_eV = e_cur
            dE = k_eV
            energy[i] = e_cur - k_eV if e_cur > k_eV else 0.0
            if enable_brem == 1 and generation[i] < max_generation and k_eV > 0.0:
                u_iso_c = 1.0 - 2.0 * _rng_next_f64(rng_state, i)
                u_iso_p = 2.0 * math.pi * _rng_next_f64(rng_state, i)
                sin_iso = math.sqrt(max(0.0, 1.0 - u_iso_c * u_iso_c))
                sec_valid[s1] = 1
                sec_pos[s1, 0] = pos[i, 0]
                sec_pos[s1, 1] = pos[i, 1]
                sec_pos[s1, 2] = pos[i, 2]
                sec_dir[s1, 0] = sin_iso * math.cos(u_iso_p)
                sec_dir[s1, 1] = sin_iso * math.sin(u_iso_p)
                sec_dir[s1, 2] = u_iso_c
                sec_energy[s1] = k_eV
                sec_time_ns[s1] = time_ns[i]
                sec_parent_id[s1] = track_id[i]
                sec_event_id[s1] = event_id[i]
                sec_event_time_ns[s1] = event_time_ns[i]
                sec_pixel_ix[s1] = pixel_ix[i]
                sec_pixel_iy[s1] = pixel_iy[i]
                sec_generation[s1] = generation[i] + 1
                sec_species[s1] = SPECIES_XRAY_BREM
                sec_node_id[s1] = cur_node
                sec_medium_id[s1] = m
                sec_bse_flag[s1] = 0
                sec_entered_specimen[s1] = entered_specimen[i]
                sec_rng_seed[s1] = splitmix64(rng_state[i] ^ np.uint64(s1 + 1))

        # Energy cutoff termination check
        if alive[i] == 1 and energy[i] < mat_min_energy_eV[m]:
            alive[i] = 0
            flags[i] = flags[i] | FLAG_TERMINATED
            charge_delta -= 1.0
            energy_dep += energy[i]
            energy[i] = 0.0

        # Emit scattering vertex
        vtx_valid[i] = 1
        vtx_track_id[i] = track_id[i]
        vtx_pos[i, 0] = pos[i, 0]
        vtx_pos[i, 1] = pos[i, 1]
        vtx_pos[i, 2] = pos[i, 2]
        vtx_time_ns[i] = time_ns[i]
        vtx_process[i] = proc
        vtx_vol_id[i] = cur_node
        vtx_dE[i] = dE

        if charge_delta != 0.0 or energy_dep != 0.0:
            edep_valid[i] = 1
            edep_pos[i, 0] = pos[i, 0]
            edep_pos[i, 1] = pos[i, 1]
            edep_pos[i, 2] = pos[i, 2]
            edep_charge_e[i] = charge_delta
            edep_energy_eV[i] = energy_dep


# ---------------------------------------------------------------------------
# CPU Wavefront Step Wrapper
# ---------------------------------------------------------------------------


def run_wavefront_step_cpu(
    wf: WavefrontBuffers,
    geom: CompiledGeometry,
    mats: CompiledMaterials,
    *,
    max_vacuum_step_nm: float = 1.0e5,
    max_generation: int = 8,
    enable_auger: bool = True,
    enable_xray: bool = True,
    enable_brem: bool = True,
    skip_vacuum_electrons: bool = False,
) -> None:
    """Execute Phases A -> B -> C on the CPU ``@njit`` wavefront backend."""
    if wf.n_active <= 0:
        return

    kernel_phase_a_step_cpu(
        wf.n_active,
        wf.pos,
        wf.dir,
        wf.energy,
        wf.time_ns,
        wf.species_hint,
        wf.node_id,
        wf.medium_id,
        wf.path_len,
        wf.alive,
        wf.flags,
        wf.rng_state,
        wf.step_action,
        wf.step_dist,
        wf.step_norm,
        wf.step_next_node,
        wf.step_next_med,
        wf.edep_valid,
        wf.edep_pos,
        wf.edep_charge_e,
        wf.edep_energy_eV,
        geom.tri_v0,
        geom.tri_v1,
        geom.tri_v2,
        geom.tri_normal,
        geom.tri_node_id,
        geom.bvh_bbox_min,
        geom.bvh_bbox_max,
        geom.bvh_left,
        geom.bvh_right,
        geom.bvh_tri_start,
        geom.bvh_tri_count,
        geom.node_depth,
        geom.node_medium_id,
        geom.node_bbox_min,
        geom.node_bbox_max,
        geom.world_bbox_min,
        geom.world_bbox_max,
        geom.epsil_nm,
        mats.mat_is_vacuum,
        mats.mat_min_energy_eV,
        mats.mat_max_step_nm,
        mats.rate_total,
        mats.e_min_eV,
        mats.log_e_min,
        mats.inv_dlog_e,
        mats.n_energy,
        float(max_vacuum_step_nm),
        1 if skip_vacuum_electrons else 0,
    )

    kernel_phase_b_boundary_cpu(
        wf.n_active,
        wf.pos,
        wf.dir,
        wf.energy,
        wf.time_ns,
        wf.track_id,
        wf.event_id,
        wf.event_time_ns,
        wf.pixel_ix,
        wf.pixel_iy,
        wf.generation,
        wf.species_hint,
        wf.node_id,
        wf.medium_id,
        wf.origin_vol_id,
        wf.alive,
        wf.flags,
        wf.bse_flag,
        wf.entered_specimen,
        wf.rng_state,
        wf.step_action,
        wf.step_norm,
        wf.step_next_node,
        wf.step_next_med,
        wf.vtx_valid,
        wf.vtx_track_id,
        wf.vtx_pos,
        wf.vtx_time_ns,
        wf.vtx_process,
        wf.vtx_vol_id,
        wf.vtx_dE,
        wf.hit_valid,
        wf.hit_event_id,
        wf.hit_track_id,
        wf.hit_det_id,
        wf.hit_seg_id,
        wf.hit_pos,
        wf.hit_dir,
        wf.hit_energy,
        wf.hit_tof_ns,
        wf.hit_pixel_ix,
        wf.hit_pixel_iy,
        wf.hit_species,
        wf.hit_origin_vol,
        geom.node_is_sensitive,
        geom.node_detector_id,
        geom.node_segment_id,
        geom.node_role,
        geom.epsil_nm,
        mats.mat_is_vacuum,
        mats.mat_fermi_eV,
        mats.mat_inner_potential_eV,
    )

    kernel_phase_c_scatter_cpu(
        wf.n_active,
        wf.pos,
        wf.dir,
        wf.energy,
        wf.time_ns,
        wf.track_id,
        wf.event_id,
        wf.event_time_ns,
        wf.pixel_ix,
        wf.pixel_iy,
        wf.generation,
        wf.species_hint,
        wf.node_id,
        wf.medium_id,
        wf.alive,
        wf.flags,
        wf.bse_flag,
        wf.entered_specimen,
        wf.rng_state,
        wf.step_action,
        wf.sec_valid,
        wf.sec_pos,
        wf.sec_dir,
        wf.sec_energy,
        wf.sec_time_ns,
        wf.sec_parent_id,
        wf.sec_event_id,
        wf.sec_event_time_ns,
        wf.sec_pixel_ix,
        wf.sec_pixel_iy,
        wf.sec_generation,
        wf.sec_species,
        wf.sec_node_id,
        wf.sec_medium_id,
        wf.sec_bse_flag,
        wf.sec_entered_specimen,
        wf.sec_rng_seed,
        wf.vtx_valid,
        wf.vtx_track_id,
        wf.vtx_pos,
        wf.vtx_time_ns,
        wf.vtx_process,
        wf.vtx_vol_id,
        wf.vtx_dE,
        wf.edep_valid,
        wf.edep_pos,
        wf.edep_charge_e,
        wf.edep_energy_eV,
        geom.node_role,
        mats.mat_is_metal,
        mats.mat_Z_eff,
        mats.mat_fermi_eV,
        mats.mat_band_gap_eV,
        mats.mat_plasmon_eV,
        mats.mat_lo_phonon_eV,
        mats.mat_min_energy_eV,
        mats.rate_elastic,
        mats.rate_inelastic,
        mats.rate_ionization,
        mats.rate_phonon_ac,
        mats.rate_phonon_lo_em,
        mats.rate_phonon_lo_ab,
        mats.rate_polaron,
        mats.rate_brem,
        mats.rate_total,
        mats.inel_omega,
        mats.inel_cdf,
        mats.elem_count,
        mats.elem_Z,
        mats.elem_n_nm3,
        mats.shell_count,
        mats.shell_binding_eV,
        mats.shell_n_elec,
        mats.shell_elem_n_nm3,
        mats.shell_fluor_yield,
        mats.shell_xray_eV,
        mats.shell_auger_eV,
        mats.e_min_eV,
        mats.log_e_min,
        mats.inv_dlog_e,
        mats.n_energy,
        mats.n_omega,
        int(max_generation),
        1 if enable_auger else 0,
        1 if enable_xray else 0,
        1 if enable_brem else 0,
    )


# Convenience alias
run_wavefront_cpu = run_wavefront_step_cpu


# ---------------------------------------------------------------------------
# Analytical EM Vacuum Lorentz Pusher (@njit CPU)
# ---------------------------------------------------------------------------

EM_TYPE_EXTRACTOR: int = 1
EM_TYPE_RETARDING: int = 2
EM_TYPE_IMMERSION_MAG: int = 3
EM_TYPE_UNIFORM_MAG: int = 4
EM_TYPE_DETECTOR_E: int = 5


@njit
def _smooth_box_mask_scalar(coord: float, c_min: float, c_max: float, ew: float) -> float:
    if ew <= 0.0:
        return 1.0 if (coord >= c_min and coord <= c_max) else 0.0
    inv_w = 1.0 / ew
    low = 0.5 * (1.0 + math.tanh((coord - c_min) * inv_w))
    high = 0.5 * (1.0 + math.tanh((c_max - coord) * inv_w))
    return low * high


@njit
def _smooth_radial_mask_scalar(r: float, r_max: float, ew: float) -> float:
    if r_max >= 1.0e29:
        return 1.0
    if ew <= 0.0:
        return 1.0 if r <= r_max else 0.0
    return 0.5 * (1.0 + math.tanh((r_max - r) / ew))


@njit
def _eval_fast_vacuum_em_cpu(
    px: float,
    py: float,
    pz: float,
    em_params: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    ex = 0.0
    ey = 0.0
    ez = 0.0
    bx = 0.0
    by = 0.0
    bz = 0.0
    n_comp = em_params.shape[0]
    for k in range(n_comp):
        ctype = int(em_params[k, 0])
        if ctype == EM_TYPE_EXTRACTOR:
            dx = px - em_params[k, 7]
            dy = py - em_params[k, 8]
            r = math.sqrt(dx * dx + dy * dy)
            mz = _smooth_box_mask_scalar(pz, em_params[k, 4], em_params[k, 5], em_params[k, 9])
            mr = _smooth_radial_mask_scalar(r, em_params[k, 6], em_params[k, 9])
            w = mz * mr
            ex += em_params[k, 1] * w
            ey += em_params[k, 2] * w
            ez += em_params[k, 3] * w
        elif ctype == EM_TYPE_RETARDING:
            dx = px - em_params[k, 7]
            dy = py - em_params[k, 8]
            r = math.sqrt(dx * dx + dy * dy)
            mz = _smooth_box_mask_scalar(pz, em_params[k, 4], em_params[k, 5], em_params[k, 9])
            mr = _smooth_radial_mask_scalar(r, em_params[k, 6], em_params[k, 9])
            ez += em_params[k, 1] * mz * mr
        elif ctype == EM_TYPE_IMMERSION_MAG:
            prof = int(em_params[k, 1])
            b0 = em_params[k, 2]
            a = em_params[k, 3]
            x0 = em_params[k, 4]
            y0 = em_params[k, 5]
            z0 = em_params[k, 6]
            if prof == 2:
                bz_c = b0
                dbz = 0.0
            elif prof == 0:
                zeta = (pz - z0) / a
                den = 1.0 + zeta * zeta
                bz_c = b0 / den
                dbz = -2.0 * b0 * zeta / (a * den * den)
            else:
                zeta = (pz - z0) / a
                bz_c = b0 * math.exp(-0.5 * zeta * zeta)
                dbz = -(zeta / a) * bz_c
            bx += -0.5 * (px - x0) * dbz
            by += -0.5 * (py - y0) * dbz
            bz += bz_c
        elif ctype == EM_TYPE_UNIFORM_MAG:
            bx += em_params[k, 1]
            by += em_params[k, 2]
            bz += em_params[k, 3]
        elif ctype == EM_TYPE_DETECTOR_E:
            bias = em_params[k, 5]
            if bias != 0.0:
                dx = px - em_params[k, 1]
                dy = py - em_params[k, 2]
                dz = pz - em_params[k, 3]
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                rad = em_params[k, 4]
                rmax = em_params[k, 7]
                if r > rad and r <= rmax:
                    lam = em_params[k, 6]
                    if lam < 1.0e29:
                        mag = bias * (rad / (r * r)) * (1.0 + r / lam) * math.exp(-(r - rad) / lam)
                    else:
                        mag = bias * (rad / (r * r))
                    inv_r = mag / r
                    ex += inv_r * dx
                    ey += inv_r * dy
                    ez += inv_r * dz
    return ex, ey, ez, bx, by, bz


@njit
def kernel_vacuum_lorentz_cpu(
    n_active: int,
    pos: np.ndarray,
    direction: np.ndarray,
    energy: np.ndarray,
    time_ns: np.ndarray,
    track_id: np.ndarray,
    event_id: np.ndarray,
    pixel_ix: np.ndarray,
    pixel_iy: np.ndarray,
    generation: np.ndarray,
    species_hint: np.ndarray,
    node_id: np.ndarray,
    medium_id: np.ndarray,
    origin_vol_id: np.ndarray,
    path_len: np.ndarray,
    alive: np.ndarray,
    flags: np.ndarray,
    bse_flag: np.ndarray,
    entered_specimen: np.ndarray,
    step_action: np.ndarray,
    vtx_valid: np.ndarray,
    vtx_track_id: np.ndarray,
    vtx_pos: np.ndarray,
    vtx_time_ns: np.ndarray,
    vtx_process: np.ndarray,
    vtx_vol_id: np.ndarray,
    vtx_dE: np.ndarray,
    hit_valid: np.ndarray,
    hit_event_id: np.ndarray,
    hit_track_id: np.ndarray,
    hit_det_id: np.ndarray,
    hit_seg_id: np.ndarray,
    hit_pos: np.ndarray,
    hit_dir: np.ndarray,
    hit_energy: np.ndarray,
    hit_tof_ns: np.ndarray,
    hit_pixel_ix: np.ndarray,
    hit_pixel_iy: np.ndarray,
    hit_species: np.ndarray,
    hit_origin_vol: np.ndarray,
    # Geometry
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    tri_normal: np.ndarray,
    tri_node_id: np.ndarray,
    bvh_bbox_min: np.ndarray,
    bvh_bbox_max: np.ndarray,
    bvh_left: np.ndarray,
    bvh_right: np.ndarray,
    bvh_tri_start: np.ndarray,
    bvh_tri_count: np.ndarray,
    node_depth: np.ndarray,
    node_medium_id: np.ndarray,
    node_is_sensitive: np.ndarray,
    node_detector_id: np.ndarray,
    node_segment_id: np.ndarray,
    node_role: np.ndarray,
    node_bbox_min: np.ndarray,
    node_bbox_max: np.ndarray,
    world_bbox_min: np.ndarray,
    world_bbox_max: np.ndarray,
    epsil_nm: float,
    # Materials
    mat_is_vacuum: np.ndarray,
    mat_fermi_eV: np.ndarray,
    mat_inner_potential_eV: np.ndarray,
    # Fast analytical EM params
    em_params: np.ndarray,
    vacuum_max_step_nm: float,
) -> None:
    inv_c2 = 1.0 / (C_NM_NS * C_NM_NS)
    mc2 = M_E_EV_C2
    alpha_E = -E_OVER_ME_NM_NS2_PER_V_NM
    alpha_B = -E_OVER_ME_RAD_NS_PER_T
    dt_min_ns = 1.0e-9
    dt_max_ns = 1.0

    for i in range(n_active):
        if alive[i] == 0 or step_action[i] != ACTION_VACUUM_FREE:
            continue
        sp = species_hint[i]
        if sp == SPECIES_XRAY_CHAR or sp == SPECIES_XRAY_BREM:
            continue
        m = medium_id[i]
        if mat_is_vacuum[m] == 0:
            continue

        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        dx = direction[i, 0]
        dy = direction[i, 1]
        dz = direction[i, 2]
        e_cur = energy[i]
        e_eff = e_cur if e_cur > 1.0e-6 else 1.0e-6
        t_cur = time_ns[i]
        cur_node = node_id[i]

        u_mag = C_NM_NS * math.sqrt(e_eff * (e_eff + 2.0 * mc2)) / mc2
        ux = dx * u_mag
        uy = dy * u_mag
        uz = dz * u_mag
        gamma = math.sqrt(1.0 + (u_mag * u_mag) * inv_c2)
        vx = ux / gamma
        vy = uy / gamma
        vz = uz / gamma
        v_mag = math.sqrt(vx * vx + vy * vy + vz * vz)

        d_safe = bvh_safety_distance_single(
            px,
            py,
            pz,
            tri_v0,
            tri_v1,
            tri_v2,
            bvh_bbox_min,
            bvh_bbox_max,
            bvh_left,
            bvh_right,
            bvh_tri_start,
            bvh_tri_count,
        )
        step_limit = d_safe if d_safe > 0.5 else 0.5
        if vacuum_max_step_nm < step_limit:
            step_limit = vacuum_max_step_nm

        ex, ey, ez, bx, by, bz = _eval_fast_vacuum_em_cpu(px, py, pz, em_params)
        e_mag = math.sqrt(ex * ex + ey * ey + ez * ez)
        b_mag = math.sqrt(bx * bx + by * by + bz * bz)

        dt = dt_max_ns
        if v_mag > 1.0e-12 and step_limit > 0.0:
            dt_sp = step_limit / v_mag
            if dt_sp < dt:
                dt = dt_sp
        if b_mag > 0.0:
            omega_c = abs(alpha_B) * b_mag / gamma
            if omega_c > 0.0:
                dt_b = 0.1 / omega_c
                if dt_b < dt:
                    dt = dt_b
        if e_mag > 0.0:
            a_e = abs(alpha_E) * e_mag / gamma
            if a_e > 0.0:
                if step_limit > 0.0:
                    dt_ea = math.sqrt(2.0 * step_limit / a_e)
                    if dt_ea < dt:
                        dt = dt_ea
                if v_mag > 1.0e-12:
                    dt_ev = 0.05 * v_mag / a_e
                    if dt_ev < dt:
                        dt = dt_ev
        if dt < dt_min_ns:
            dt = dt_min_ns
        elif dt > dt_max_ns:
            dt = dt_max_ns

        if e_cur < 2.0 and e_mag > 1.0e-12:
            a_mag = E_OVER_ME_NM_NS2_PER_V_NM * e_mag
            s_turn = step_limit if step_limit < 0.5 else 0.5
            dt_turn = math.sqrt(2.0 * s_turn / a_mag)
            if dt_turn > dt_max_ns:
                dt_turn = dt_max_ns
            if dt < dt_turn:
                dt = dt_turn

        # Relativistic Boris step
        half_dt = 0.5 * dt
        xh = px + half_dt * vx
        yh = py + half_dt * vy
        zh = pz + half_dt * vz
        ex_h, ey_h, ez_h, bx_h, by_h, bz_h = _eval_fast_vacuum_em_cpu(xh, yh, zh, em_params)

        ekx = (half_dt * alpha_E) * ex_h
        eky = (half_dt * alpha_E) * ey_h
        ekz = (half_dt * alpha_E) * ez_h
        umx = ux + ekx
        umy = uy + eky
        umz = uz + ekz

        gamma_m = math.sqrt(1.0 + (umx * umx + umy * umy + umz * umz) * inv_c2)
        b_fac = half_dt * alpha_B / gamma_m
        tx_b = b_fac * bx_h
        ty_b = b_fac * by_h
        tz_b = b_fac * bz_h
        t2 = tx_b * tx_b + ty_b * ty_b + tz_b * tz_b
        s_fac = 2.0 / (1.0 + t2)
        sx_b = s_fac * tx_b
        sy_b = s_fac * ty_b
        sz_b = s_fac * tz_b

        upx = umx + (umy * tz_b - umz * ty_b)
        upy = umy + (umz * tx_b - umx * tz_b)
        upz = umz + (umx * ty_b - umy * tx_b)

        unx = umx + (upy * sz_b - upz * sy_b) + ekx
        uny = umy + (upz * sx_b - upx * sz_b) + eky
        unz = umz + (upx * sy_b - upy * sx_b) + ekz

        u2_c2 = (unx * unx + uny * uny + unz * unz) * inv_c2
        gamma_n = math.sqrt(1.0 + u2_c2)
        vnx = unx / gamma_n
        vny = uny / gamma_n
        vnz = unz / gamma_n
        nx_p = xh + half_dt * vnx
        ny_p = yh + half_dt * vny
        nz_p = zh + half_dt * vnz
        new_E = (u2_c2 / (1.0 + gamma_n)) * mc2

        chx = nx_p - px
        chy = ny_p - py
        chz = nz_p - pz
        ds = math.sqrt(chx * chx + chy * chy + chz * chz)
        if ds <= 1.0e-12:
            time_ns[i] = t_cur + dt
            continue

        cdx = chx / ds
        cdy = chy / ds
        cdz = chz / ds

        dist, bnx, bny, bnz, next_node, next_med = bvh_find_next_boundary_single(
            px,
            py,
            pz,
            cdx,
            cdy,
            cdz,
            ds,
            epsil_nm,
            tri_v0,
            tri_v1,
            tri_v2,
            tri_normal,
            tri_node_id,
            bvh_bbox_min,
            bvh_bbox_max,
            bvh_left,
            bvh_right,
            bvh_tri_start,
            bvh_tri_count,
            node_depth,
            node_medium_id,
            node_bbox_min,
            node_bbox_max,
            world_bbox_min,
            world_bbox_max,
        )

        if next_node != cur_node and dist < ds:
            frac = dist / ds
            t_hit = t_cur + dt * frac
            hx = px + dist * cdx
            hy = py + dist * cdy
            hz = pz + dist * cdz
            e_hit = e_cur + (new_E - e_cur) * frac
            if e_hit < 0.0:
                e_hit = 0.0
            path_len[i] += dist
            time_ns[i] = t_hit
            pos[i, 0] = hx
            pos[i, 1] = hy
            pos[i, 2] = hz
            direction[i, 0] = cdx
            direction[i, 1] = cdy
            direction[i, 2] = cdz
            energy[i] = e_hit

            if next_node < 0:
                final_sp = _finalize_escaped_species(
                    sp, generation[i], entered_specimen[i], bse_flag[i], e_hit
                )
                species_hint[i] = final_sp
                alive[i] = 0
                flags[i] = flags[i] | FLAG_ESCAPED
                node_id[i] = -1
                vtx_valid[i] = 1
                vtx_track_id[i] = track_id[i]
                vtx_pos[i, 0] = hx
                vtx_pos[i, 1] = hy
                vtx_pos[i, 2] = hz
                vtx_time_ns[i] = t_hit
                vtx_process[i] = PROC_BOUNDARY_CROSS
                vtx_vol_id[i] = cur_node
                vtx_dE[i] = 0.0
            elif node_is_sensitive[next_node]:
                final_sp = _finalize_escaped_species(
                    sp, generation[i], entered_specimen[i], bse_flag[i], e_hit
                )
                species_hint[i] = final_sp
                alive[i] = 0
                flags[i] = flags[i] | FLAG_DETECTED | FLAG_ESCAPED
                node_id[i] = next_node
                medium_id[i] = next_med

                hit_valid[i] = 1
                hit_event_id[i] = event_id[i]
                hit_track_id[i] = track_id[i]
                hit_det_id[i] = node_detector_id[next_node]
                hit_seg_id[i] = node_segment_id[next_node]
                hit_pos[i, 0] = hx
                hit_pos[i, 1] = hy
                hit_pos[i, 2] = hz
                hit_dir[i, 0] = cdx
                hit_dir[i, 1] = cdy
                hit_dir[i, 2] = cdz
                hit_energy[i] = e_hit
                hit_tof_ns[i] = t_hit if t_hit > 0.0 else 0.0
                hit_pixel_ix[i] = pixel_ix[i]
                hit_pixel_iy[i] = pixel_iy[i]
                hit_species[i] = final_sp
                hit_origin_vol[i] = origin_vol_id[i]

                vtx_valid[i] = 1
                vtx_track_id[i] = track_id[i]
                vtx_pos[i, 0] = hx
                vtx_pos[i, 1] = hy
                vtx_pos[i, 2] = hz
                vtx_time_ns[i] = t_hit
                vtx_process[i] = PROC_DETECTOR_HIT
                vtx_vol_id[i] = next_node
                vtx_dE[i] = e_hit
            else:
                # Entered solid or other volume from vacuum: surface barrier + Snell refraction
                c_i = cdx * bnx + cdy * bny + cdz * bnz
                if c_i < 0.0:
                    bnx = -bnx
                    bny = -bny
                    bnz = -bnz
                    c_i = -c_i
                u0_b = mat_inner_potential_eV[next_med]
                ef_b = mat_fermi_eV[next_med]
                e_tot_a = e_hit if e_hit > 1.0e-9 else 1.0e-9
                e_tot_b = e_tot_a + u0_b
                if e_tot_b < 1.0e-9:
                    e_tot_b = 1.0e-9
                e_b = e_tot_b - ef_b
                if e_b < 0.0:
                    e_b = 0.0
                scale_par = math.sqrt(e_tot_a / e_tot_b)
                e_perp_after = e_tot_a * c_i * c_i + u0_b
                if e_perp_after < 0.0:
                    e_perp_after = 0.0
                c_t = math.sqrt(e_perp_after / e_tot_b)
                tx = scale_par * (cdx - c_i * bnx) + c_t * bnx
                ty = scale_par * (cdy - c_i * bny) + c_t * bny
                tz = scale_par * (cdz - c_i * bnz) + c_t * bnz
                tnorm = math.sqrt(tx * tx + ty * ty + tz * tz)
                if tnorm > 1.0e-15:
                    tx /= tnorm
                    ty /= tnorm
                    tz /= tnorm
                px_d = bnx if c_t < 0.1 else tx
                py_d = bny if c_t < 0.1 else ty
                pz_d = bnz if c_t < 0.1 else tz
                pos[i, 0] = hx + epsil_nm * px_d
                pos[i, 1] = hy + epsil_nm * py_d
                pos[i, 2] = hz + epsil_nm * pz_d
                direction[i, 0] = tx
                direction[i, 1] = ty
                direction[i, 2] = tz
                energy[i] = e_b
                node_id[i] = next_node
                medium_id[i] = next_med
                if node_role[next_node] == ROLE_SPECIMEN:
                    entered_specimen[i] = 1
                vtx_valid[i] = 1
                vtx_track_id[i] = track_id[i]
                vtx_pos[i, 0] = pos[i, 0]
                vtx_pos[i, 1] = pos[i, 1]
                vtx_pos[i, 2] = pos[i, 2]
                vtx_time_ns[i] = t_hit
                vtx_process[i] = PROC_BOUNDARY_CROSS
                vtx_vol_id[i] = next_node
                vtx_dE[i] = -(u0_b - ef_b)
        else:
            v_norm = math.sqrt(vnx * vnx + vny * vny + vnz * vnz)
            if v_norm > 1.0e-12:
                ndx = vnx / v_norm
                ndy = vny / v_norm
                ndz = vnz / v_norm
            else:
                ndx = dx
                ndy = dy
                ndz = dz
            if dz * ndz < 0.0:
                flags[i] = flags[i] | FLAG_REFLECTED
            pos[i, 0] = nx_p
            pos[i, 1] = ny_p
            pos[i, 2] = nz_p
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = new_E if new_E > 0.0 else 0.0
            time_ns[i] = t_cur + dt
            path_len[i] += ds

            loc_node, loc_med = bvh_locate_point_single(
                nx_p,
                ny_p,
                nz_p,
                tri_v0,
                tri_v1,
                tri_v2,
                tri_node_id,
                bvh_bbox_min,
                bvh_bbox_max,
                bvh_left,
                bvh_right,
                bvh_tri_start,
                bvh_tri_count,
                node_depth,
                node_medium_id,
                node_bbox_min,
                node_bbox_max,
                world_bbox_min,
                world_bbox_max,
            )
            if loc_node < 0:
                alive[i] = 0
                flags[i] = flags[i] | FLAG_ESCAPED
                node_id[i] = -1
                vtx_valid[i] = 1
                vtx_track_id[i] = track_id[i]
                vtx_pos[i, 0] = nx_p
                vtx_pos[i, 1] = ny_p
                vtx_pos[i, 2] = nz_p
                vtx_time_ns[i] = t_cur + dt
                vtx_process[i] = PROC_BOUNDARY_CROSS
                vtx_vol_id[i] = cur_node
                vtx_dE[i] = 0.0
            elif loc_node != cur_node:
                node_id[i] = loc_node
                medium_id[i] = loc_med


def run_vacuum_lorentz_cpu(
    wf: WavefrontBuffers,
    geom: CompiledGeometry,
    mats: CompiledMaterials,
    em_params: np.ndarray,
    *,
    vacuum_max_step_nm: float = 50.0,
) -> None:
    """Advance active vacuum electrons one Boris Lorentz step on CPU ``@njit`` backend."""
    if wf.n_active <= 0 or em_params.shape[0] == 0:
        return
    kernel_vacuum_lorentz_cpu(
        wf.n_active,
        wf.pos,
        wf.dir,
        wf.energy,
        wf.time_ns,
        wf.track_id,
        wf.event_id,
        wf.pixel_ix,
        wf.pixel_iy,
        wf.generation,
        wf.species_hint,
        wf.node_id,
        wf.medium_id,
        wf.origin_vol_id,
        wf.path_len,
        wf.alive,
        wf.flags,
        wf.bse_flag,
        wf.entered_specimen,
        wf.step_action,
        wf.vtx_valid,
        wf.vtx_track_id,
        wf.vtx_pos,
        wf.vtx_time_ns,
        wf.vtx_process,
        wf.vtx_vol_id,
        wf.vtx_dE,
        wf.hit_valid,
        wf.hit_event_id,
        wf.hit_track_id,
        wf.hit_det_id,
        wf.hit_seg_id,
        wf.hit_pos,
        wf.hit_dir,
        wf.hit_energy,
        wf.hit_tof_ns,
        wf.hit_pixel_ix,
        wf.hit_pixel_iy,
        wf.hit_species,
        wf.hit_origin_vol,
        geom.tri_v0,
        geom.tri_v1,
        geom.tri_v2,
        geom.tri_normal,
        geom.tri_node_id,
        geom.bvh_bbox_min,
        geom.bvh_bbox_max,
        geom.bvh_left,
        geom.bvh_right,
        geom.bvh_tri_start,
        geom.bvh_tri_count,
        geom.node_depth,
        geom.node_medium_id,
        geom.node_is_sensitive,
        geom.node_detector_id,
        geom.node_segment_id,
        geom.node_role,
        geom.node_bbox_min,
        geom.node_bbox_max,
        geom.world_bbox_min,
        geom.world_bbox_max,
        geom.epsil_nm,
        mats.mat_is_vacuum,
        mats.mat_fermi_eV,
        mats.mat_inner_potential_eV,
        em_params,
        float(vacuum_max_step_nm),
    )


# ---------------------------------------------------------------------------
# Phase D: Host Stream Compaction & Secondary Queue Append
# ---------------------------------------------------------------------------


def compact_wavefront_step(
    wf: WavefrontBuffers,
    next_track_id: int,
) -> tuple[
    WavefrontBuffers,
    int,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Phase D compaction: harvest completed tracks/vertices/hits/edeps and build next wavefront.

    Returns:
        ``(next_wf, next_track_id, finished_tracks_dict, new_secondaries_dict,
           step_vertices_dict, step_hits_dict, step_edeps_dict)``
    """
    dead_mask = wf.alive == 0
    alive_mask = ~dead_mask
    sec_mask = wf.sec_valid == 1
    vtx_mask = wf.vtx_valid == 1
    hit_mask = wf.hit_valid == 1
    edep_mask = wf.edep_valid == 1

    # 1. Harvest finished tracks
    finished = {
        "track_id": wf.track_id[dead_mask].copy(),
        "parent_id": wf.parent_id[dead_mask].copy(),
        "event_id": wf.event_id[dead_mask].copy(),
        "generation": wf.generation[dead_mask].copy(),
        "species_hint": wf.species_hint[dead_mask].copy(),
        "origin_vol_id": wf.origin_vol_id[dead_mask].copy(),
        "initial_energy": wf.initial_energy[dead_mask].copy(),
        "exit_energy": wf.energy[dead_mask].copy(),
        "path_len": wf.path_len[dead_mask].copy(),
        "flags": wf.flags[dead_mask].copy(),
        "pos": wf.pos[dead_mask].copy(),
        "time_ns": wf.time_ns[dead_mask].copy(),
        "bse_flag": wf.bse_flag[dead_mask].copy(),
        "entered_specimen": wf.entered_specimen[dead_mask].copy(),
    }

    # 2. Harvest vertices, hits, edeps
    vertices = {
        "track_id": wf.vtx_track_id[vtx_mask].copy(),
        "pos": wf.vtx_pos[vtx_mask].copy(),
        "time_ns": wf.vtx_time_ns[vtx_mask].copy(),
        "process": wf.vtx_process[vtx_mask].copy(),
        "vol_id": wf.vtx_vol_id[vtx_mask].copy(),
        "dE": wf.vtx_dE[vtx_mask].copy(),
    }
    hits = {
        "event_id": wf.hit_event_id[hit_mask].copy(),
        "track_id": wf.hit_track_id[hit_mask].copy(),
        "det_id": wf.hit_det_id[hit_mask].copy(),
        "seg_id": wf.hit_seg_id[hit_mask].copy(),
        "pos": wf.hit_pos[hit_mask].copy(),
        "dir": wf.hit_dir[hit_mask].copy(),
        "energy": wf.hit_energy[hit_mask].copy(),
        "tof_ns": wf.hit_tof_ns[hit_mask].copy(),
        "pixel_ix": wf.hit_pixel_ix[hit_mask].copy(),
        "pixel_iy": wf.hit_pixel_iy[hit_mask].copy(),
        "species": wf.hit_species[hit_mask].copy(),
        "origin_vol": wf.hit_origin_vol[hit_mask].copy(),
    }
    edeps = {
        "pos": wf.edep_pos[edep_mask].copy(),
        "charge_e": wf.edep_charge_e[edep_mask].copy(),
        "energy_eV": wf.edep_energy_eV[edep_mask].copy(),
    }

    # 3. Assign monotonically increasing track IDs to new secondaries
    n_surv = int(np.count_nonzero(alive_mask))
    n_sec = int(np.count_nonzero(sec_mask))
    sec_track_ids = np.arange(next_track_id, next_track_id + n_sec, dtype=np.int64)
    next_track_id += n_sec

    new_secs = {
        "track_id": sec_track_ids,
        "parent_id": wf.sec_parent_id[sec_mask].copy(),
        "pos": wf.sec_pos[sec_mask].copy(),
        "energy": wf.sec_energy[sec_mask].copy(),
        "time_ns": wf.sec_time_ns[sec_mask].copy(),
        "species": wf.sec_species[sec_mask].copy(),
        "node_id": wf.sec_node_id[sec_mask].copy(),
    }

    # 4. Build compacted next wavefront
    n_next = n_surv + n_sec
    next_wf = allocate_wavefront_buffers(n_next)
    if n_surv > 0:
        next_wf.pos[:n_surv] = wf.pos[alive_mask]
        next_wf.dir[:n_surv] = wf.dir[alive_mask]
        next_wf.energy[:n_surv] = wf.energy[alive_mask]
        next_wf.time_ns[:n_surv] = wf.time_ns[alive_mask]
        next_wf.track_id[:n_surv] = wf.track_id[alive_mask]
        next_wf.parent_id[:n_surv] = wf.parent_id[alive_mask]
        next_wf.event_id[:n_surv] = wf.event_id[alive_mask]
        next_wf.event_time_ns[:n_surv] = wf.event_time_ns[alive_mask]
        next_wf.pixel_ix[:n_surv] = wf.pixel_ix[alive_mask]
        next_wf.pixel_iy[:n_surv] = wf.pixel_iy[alive_mask]
        next_wf.generation[:n_surv] = wf.generation[alive_mask]
        next_wf.species_hint[:n_surv] = wf.species_hint[alive_mask]
        next_wf.node_id[:n_surv] = wf.node_id[alive_mask]
        next_wf.medium_id[:n_surv] = wf.medium_id[alive_mask]
        next_wf.origin_vol_id[:n_surv] = wf.origin_vol_id[alive_mask]
        next_wf.initial_energy[:n_surv] = wf.initial_energy[alive_mask]
        next_wf.path_len[:n_surv] = wf.path_len[alive_mask]
        next_wf.alive[:n_surv] = 1
        next_wf.flags[:n_surv] = wf.flags[alive_mask]
        next_wf.bse_flag[:n_surv] = wf.bse_flag[alive_mask]
        next_wf.entered_specimen[:n_surv] = wf.entered_specimen[alive_mask]
        next_wf.rng_state[:n_surv] = wf.rng_state[alive_mask]

    if n_sec > 0:
        next_wf.pos[n_surv:] = wf.sec_pos[sec_mask]
        next_wf.dir[n_surv:] = wf.sec_dir[sec_mask]
        next_wf.energy[n_surv:] = wf.sec_energy[sec_mask]
        next_wf.time_ns[n_surv:] = wf.sec_time_ns[sec_mask]
        next_wf.track_id[n_surv:] = sec_track_ids
        next_wf.parent_id[n_surv:] = wf.sec_parent_id[sec_mask]
        next_wf.event_id[n_surv:] = wf.sec_event_id[sec_mask]
        next_wf.event_time_ns[n_surv:] = wf.sec_event_time_ns[sec_mask]
        next_wf.pixel_ix[n_surv:] = wf.sec_pixel_ix[sec_mask]
        next_wf.pixel_iy[n_surv:] = wf.sec_pixel_iy[sec_mask]
        next_wf.generation[n_surv:] = wf.sec_generation[sec_mask]
        next_wf.species_hint[n_surv:] = wf.sec_species[sec_mask]
        next_wf.node_id[n_surv:] = wf.sec_node_id[sec_mask]
        next_wf.medium_id[n_surv:] = wf.sec_medium_id[sec_mask]
        next_wf.origin_vol_id[n_surv:] = wf.sec_node_id[sec_mask]
        next_wf.initial_energy[n_surv:] = wf.sec_energy[sec_mask]
        next_wf.path_len[n_surv:] = 0.0
        next_wf.alive[n_surv:] = 1
        next_wf.flags[n_surv:] = 0
        next_wf.bse_flag[n_surv:] = wf.sec_bse_flag[sec_mask]
        next_wf.entered_specimen[n_surv:] = wf.sec_entered_specimen[sec_mask]
        next_wf.rng_state[n_surv:] = wf.sec_rng_seed[sec_mask]

    return next_wf, next_track_id, finished, new_secs, vertices, hits, edeps
