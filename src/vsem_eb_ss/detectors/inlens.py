"""In-Lens / Through-The-Lens (TTL) SE detector with energy filtering.

Models:
1. Magnetic immersion-lens extraction up through the objective bore, which
   efficiently collects specimen SE1/SE2 while rejecting chamber/pole-piece SE3.
2. Retarding-field high-pass energy filter (blocks electrons with ``E < V_ret``
   with smooth energy resolution ``retarding_resolution_eV``).
3. Wien ``E x B`` velocity / band-pass energy filter configurable either
   directly via ``(wien_center_eV, wien_fwhm_eV)`` or physically via crossed
   fields ``(wien_E_V_nm, wien_B_T)`` where ``v_0 = E / B`` is mapped
   relativistically to passband center energy ``E_0``.
4. Amplification with excess noise factor, dead time, RC bandwidth filtering,
   Johnson thermal noise, and 16-bit ADC quantization.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vsem_eb_ss.core.constants import (
    C_NM_NS,
    E_CHARGE_C,
    K_B_J_K,
    ROOM_TEMP_K,
    V_PER_NM_TO_V_M,
    speed_nm_ns_to_energy_eV,
)
from vsem_eb_ss.core.schema import (
    DetectorDigi,
    DetectorSimHit,
    ParticleSpecies,
    ScanConfig,
)
from vsem_eb_ss.detectors.base import (
    DetectorBase,
    apply_dead_time,
    apply_rc_bandwidth_filter,
    quantize_adc_16bit,
)


def wien_fields_to_center_energy_eV(wien_E_V_nm: float, wien_B_T: float) -> float:
    """Compute relativistic electron passband energy (eV) for a Wien ``E x B`` filter.

    The zero-deflection Wien velocity condition is ``v_0 = |E| / |B|``.
    Since ``1 V/nm = 1e9 V/m`` and ``1 m/s = 1 nm/ns``,
    ``v_0 [nm/ns] = (|E_V_nm| * 1e9) / |B_T|``.
    """
    e_abs = abs(float(wien_E_V_nm))
    b_abs = abs(float(wien_B_T))
    if not math.isfinite(e_abs):
        raise ValueError(f"wien_E_V_nm must be finite, got {wien_E_V_nm}")
    if not math.isfinite(b_abs) or b_abs <= 0.0:
        raise ValueError(f"wien_B_T must be finite and non-zero, got {wien_B_T}")
    v_nm_ns = (e_abs * V_PER_NM_TO_V_M) / b_abs
    if v_nm_ns >= C_NM_NS:
        raise ValueError(
            f"Wien velocity E/B = {v_nm_ns:.3e} nm/ns >= c ({C_NM_NS:.3e} nm/ns); "
            "no physical electron passband exists"
        )
    return speed_nm_ns_to_energy_eV(v_nm_ns)


@dataclass
class InLensConfig:
    """Configuration for :class:`InLensDetector`."""

    detector_id: int = 1
    name: str = "InLens"
    reject_se3: bool = True
    se1_collection_efficiency: float = 0.92
    se2_collection_efficiency: float = 0.85
    se4_collection_efficiency: float = 0.20
    bse_collection_efficiency: float = 0.15
    retarding_grid_V: float = 0.0
    retarding_resolution_eV: float = 0.25
    wien_enabled: bool = False
    wien_center_eV: float | None = None
    wien_fwhm_eV: float = 2.0
    wien_E_V_nm: float | None = None
    wien_B_T: float | None = None
    gain: float = 1.0e5
    excess_noise_factor: float = 1.25
    load_resistance_ohm: float = 1.0e4
    bandwidth_MHz: float = 20.0
    temperature_K: float = ROOM_TEMP_K
    dead_time_ns: float = 0.0
    dead_time_mode: str = "non_paralyzable"
    adc_v_min_V: float = 0.0
    adc_v_max_V: float = 10.0
    dark_current_nA: float = 0.0
    thermal_noise_enabled: bool = True

    def __post_init__(self) -> None:
        float_fields = (
            "se1_collection_efficiency",
            "se2_collection_efficiency",
            "se4_collection_efficiency",
            "bse_collection_efficiency",
            "retarding_grid_V",
            "retarding_resolution_eV",
            "wien_fwhm_eV",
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
        for fname in float_fields:
            raw_val = getattr(self, fname)
            if not math.isfinite(float(raw_val)):
                raise ValueError(f"{fname} must be finite, got {raw_val}")
        for opt_fname in ("wien_center_eV", "wien_E_V_nm", "wien_B_T"):
            opt_val = getattr(self, opt_fname)
            if opt_val is not None and not math.isfinite(float(opt_val)):
                raise ValueError(f"{opt_fname} must be finite, got {opt_val}")
        for attr in (
            "se1_collection_efficiency",
            "se2_collection_efficiency",
            "se4_collection_efficiency",
            "bse_collection_efficiency",
        ):
            val = getattr(self, attr)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{attr} must be in [0, 1], got {val}")
        if self.retarding_grid_V < 0.0:
            raise ValueError(f"retarding_grid_V must be non-negative, got {self.retarding_grid_V}")
        if self.retarding_resolution_eV < 0.0:
            raise ValueError("retarding_resolution_eV must be non-negative")
        if self.wien_fwhm_eV <= 0.0:
            raise ValueError("wien_fwhm_eV must be positive")
        if self.wien_center_eV is not None and self.wien_center_eV < 0.0:
            raise ValueError("wien_center_eV must be non-negative")
        if self.wien_enabled:
            has_center = self.wien_center_eV is not None
            has_fields = (self.wien_E_V_nm is not None) and (self.wien_B_T is not None)
            if not has_center and not has_fields:
                raise ValueError(
                    "wien_enabled=True requires either wien_center_eV or both "
                    "(wien_E_V_nm, wien_B_T)"
                )
            if not has_center and has_fields:
                # Validate physical E/B < c immediately
                _ = wien_fields_to_center_energy_eV(self.wien_E_V_nm, self.wien_B_T)  # type: ignore[arg-type]
        if self.gain <= 0.0:
            raise ValueError("gain must be positive")
        if self.excess_noise_factor < 1.0:
            raise ValueError("excess_noise_factor must be >= 1.0")
        if self.load_resistance_ohm <= 0.0:
            raise ValueError("load_resistance_ohm must be positive")
        if self.bandwidth_MHz < 0.0:
            raise ValueError("bandwidth_MHz must be non-negative")
        if self.temperature_K < 0.0:
            raise ValueError("temperature_K must be non-negative")
        if self.dead_time_ns < 0.0:
            raise ValueError("dead_time_ns must be non-negative")
        if self.dead_time_mode not in ("non_paralyzable", "paralyzable"):
            raise ValueError(f"Invalid dead_time_mode {self.dead_time_mode!r}")
        if self.adc_v_max_V <= self.adc_v_min_V:
            raise ValueError("adc_v_max_V must exceed adc_v_min_V")
        if self.dark_current_nA < 0.0:
            raise ValueError(
                f"dark_current_nA must be finite and non-negative, got {self.dark_current_nA}"
            )

    @property
    def effective_wien_center_eV(self) -> float | None:
        if not self.wien_enabled:
            return None
        if self.wien_center_eV is not None:
            return float(self.wien_center_eV)
        assert self.wien_E_V_nm is not None and self.wien_B_T is not None
        return wien_fields_to_center_energy_eV(self.wien_E_V_nm, self.wien_B_T)


class InLensDetector(DetectorBase):
    """Physical In-Lens / TTL SE detector with retarding high-pass & Wien band-pass filters."""

    def __init__(self, config: InLensConfig | None = None, **kwargs: Any) -> None:
        if config is None and kwargs:
            cfg_kwargs: dict[str, Any] = dict(kwargs)
            if "V_ret_V" in cfg_kwargs:
                cfg_kwargs.setdefault("retarding_grid_V", cfg_kwargs.pop("V_ret_V"))
            if "E_pass_eV" in cfg_kwargs:
                cfg_kwargs.setdefault("wien_center_eV", cfg_kwargs.pop("E_pass_eV"))
            if "E_width_eV" in cfg_kwargs:
                cfg_kwargs.setdefault("wien_fwhm_eV", cfg_kwargs.pop("E_width_eV"))
            extraction_mode = cfg_kwargs.pop("extraction_mode", None)
            if extraction_mode is not None:
                mode_ext = str(extraction_mode).strip().lower()
                if mode_ext in ("immersion", "ttl"):
                    cfg_kwargs.setdefault("reject_se3", True)
                elif mode_ext in ("none", "field_free"):
                    cfg_kwargs.setdefault("reject_se3", False)
                else:
                    raise ValueError(f"Unknown extraction_mode {extraction_mode!r}")
            filter_mode = cfg_kwargs.pop("filter_mode", None)
            if filter_mode is not None:
                mode_flt = str(filter_mode).strip().lower()
                if mode_flt == "retarding":
                    cfg_kwargs["wien_enabled"] = False
                elif mode_flt == "wien":
                    cfg_kwargs["wien_enabled"] = True
                    cfg_kwargs["retarding_grid_V"] = 0.0
                elif mode_flt == "both":
                    cfg_kwargs["wien_enabled"] = True
                elif mode_flt == "none":
                    cfg_kwargs["wien_enabled"] = False
                    cfg_kwargs["retarding_grid_V"] = 0.0
                else:
                    raise ValueError(f"Unknown filter_mode {filter_mode!r}")
            adc_bits = cfg_kwargs.pop("adc_bits", None)
            if adc_bits is not None and int(adc_bits) <= 0:
                raise ValueError(f"adc_bits must be positive, got {adc_bits}")
            self.config = InLensConfig(**cfg_kwargs)
        else:
            self.config = config if config is not None else InLensConfig()
        super().__init__(detector_id=self.config.detector_id, name=self.config.name)

    @property
    def effective_wien_center_eV(self) -> float | None:
        return self.config.effective_wien_center_eV

    def species_efficiency(self, species: ParticleSpecies) -> float:
        """Immersion-lens extraction efficiency by particle genealogy."""
        cfg = self.config
        if species == ParticleSpecies.SE3 and cfg.reject_se3:
            return 0.0
        if species == ParticleSpecies.SE1:
            return cfg.se1_collection_efficiency
        if species == ParticleSpecies.SE2:
            return cfg.se2_collection_efficiency
        if species == ParticleSpecies.SE4:
            return cfg.se4_collection_efficiency
        if species in (ParticleSpecies.BSE, ParticleSpecies.PE, ParticleSpecies.AUGER):
            return cfg.bse_collection_efficiency
        if species == ParticleSpecies.SE3:
            return cfg.se4_collection_efficiency
        return 0.0

    def retarding_transmission(self, energy_eV: float) -> float:
        """Retarding-field high-pass energy filter transmission in ``[0, 1]``."""
        e_val = float(energy_eV)
        if not math.isfinite(e_val) or e_val < 0.0:
            return 0.0
        v_ret = self.config.retarding_grid_V
        if v_ret <= 0.0:
            return 1.0
        res = self.config.retarding_resolution_eV
        if res <= 0.0:
            return 1.0 if e_val >= v_ret else 0.0
        # Smooth error-function high-pass centered at v_ret with width res
        z = (e_val - v_ret) / (math.sqrt(2.0) * res)
        return 0.5 * (1.0 + math.erf(z))

    def wien_transmission(self, energy_eV: float) -> float:
        """Wien ``E x B`` Gaussian band-pass filter transmission in ``[0, 1]``."""
        e_val = float(energy_eV)
        if not math.isfinite(e_val) or e_val < 0.0:
            return 0.0
        center = self.config.effective_wien_center_eV
        if center is None:
            return 1.0
        fwhm = self.config.wien_fwhm_eV
        arg = (e_val - center) / fwhm
        return math.exp(-4.0 * math.log(2.0) * arg * arg)

    def transmission(self, energy_eV: float, species: ParticleSpecies) -> float:
        """Combined species extraction, retarding high-pass, and Wien band-pass probability."""
        e_val = float(energy_eV)
        if not math.isfinite(e_val) or e_val < 0.0:
            return 0.0
        eta_sp = self.species_efficiency(species)
        if eta_sp <= 0.0:
            return 0.0
        t_ret = self.retarding_transmission(e_val)
        if t_ret <= 0.0:
            return 0.0
        t_wien = self.wien_transmission(e_val)
        return max(0.0, min(1.0, eta_sp * t_ret * t_wien))

    def _sample_amplified_electrons(self, rng: np.random.Generator) -> float:
        """Sample amplified output electrons for a single detected electron."""
        gain = self.config.gain
        f_ex = self.config.excess_noise_factor
        if f_ex <= 1.0:
            return float(gain)
        shape = 1.0 / (f_ex - 1.0)
        scale = (f_ex - 1.0) * gain
        return float(rng.gamma(shape, scale))

    def digitize(
        self,
        hits: Sequence[DetectorSimHit],
        scan_config: ScanConfig,
        rng: np.random.Generator | None = None,
    ) -> DetectorDigi:
        """Digitize In-Lens hits with SE3 rejection and retarding/Wien energy filtering."""
        gen = self._ensure_rng(rng)
        cfg = self.config
        nx, ny = scan_config.nx, scan_config.ny

        det_hits = self.filter_hits(hits)

        collected_hits: list[DetectorSimHit] = []
        rejected_se3 = 0
        rejected_energy = 0

        for hit in det_hits:
            ix, iy = int(hit.pixel_ix), int(hit.pixel_iy)
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            e_ent = float(hit.entry_energy_eV)
            e_dep = float(hit.deposited_energy_eV)
            tof = float(hit.tof_ns)
            if (
                not math.isfinite(e_ent)
                or e_ent < 0.0
                or not math.isfinite(e_dep)
                or not math.isfinite(tof)
            ):
                continue
            if hit.species == ParticleSpecies.SE3 and cfg.reject_se3:
                rejected_se3 += 1
                continue
            p_trans = self.transmission(e_ent, hit.species)
            if p_trans <= 0.0:
                rejected_energy += 1
            elif p_trans >= 1.0 or float(gen.random()) < p_trans:
                collected_hits.append(hit)
            else:
                rejected_energy += 1

        accepted_hits, dead_time_lost = apply_dead_time(
            collected_hits,
            dead_time_ns=cfg.dead_time_ns,
            mode=cfg.dead_time_mode,
            scan_config=scan_config,
        )

        n_hits_arr = np.zeros((ny, nx), dtype=np.int64)
        charge_C = np.zeros((ny, nx), dtype=np.float64)

        for hit in accepted_hits:
            ix, iy = int(hit.pixel_ix), int(hit.pixel_iy)
            n_out = self._sample_amplified_electrons(gen)
            n_hits_arr[iy, ix] += 1
            charge_C[iy, ix] += n_out * E_CHARGE_C

        dwell_s = scan_config.dwell_time_ns * 1.0e-9
        i_dark_A = cfg.dark_current_nA * 1.0e-9
        current_A = charge_C / dwell_s + i_dark_A
        signal_analog_nA = current_A * 1.0e9
        voltage_raw_V = current_A * cfg.load_resistance_ohm

        tau_amp_ns = (
            1000.0 / (2.0 * math.pi * cfg.bandwidth_MHz)
            if cfg.bandwidth_MHz > 0.0
            else 0.0
        )
        filtered_voltage_V = apply_rc_bandwidth_filter(voltage_raw_V, scan_config, tau_amp_ns)

        if cfg.thermal_noise_enabled and cfg.temperature_K > 0.0 and cfg.bandwidth_MHz > 0.0:
            enbw_Hz = 0.5 * math.pi * cfg.bandwidth_MHz * 1.0e6
            johnson_rms_V = math.sqrt(4.0 * K_B_J_K * cfg.temperature_K * cfg.load_resistance_ohm * enbw_Hz)
            filtered_voltage_V = filtered_voltage_V + gen.normal(0.0, johnson_rms_V, size=(ny, nx))
        else:
            johnson_rms_V = 0.0

        gain_V_per_nA = cfg.load_resistance_ohm * 1.0e-9
        electronic_noise_rms_nA = johnson_rms_V / gain_V_per_nA

        adc_counts, saturated = quantize_adc_16bit(
            filtered_voltage_V,
            v_min_V=cfg.adc_v_min_V,
            v_max_V=cfg.adc_v_max_V,
            flag_underflow=(cfg.adc_v_min_V < 0.0),
        )

        return DetectorDigi(
            detector_id=self.detector_id,
            segment_id=0,
            shape_xy=(nx, ny),
            n_hits=n_hits_arr,
            signal_analog=signal_analog_nA,
            filtered_voltage_V=filtered_voltage_V,
            adc_counts=adc_counts,
            saturated=saturated,
            dead_time_lost_hits=dead_time_lost,
            metadata={
                "detector_type": "InLens",
                "name": self.name,
                "reject_se3": cfg.reject_se3,
                "rejected_se3": rejected_se3,
                "rejected_energy": rejected_energy,
                "retarding_grid_V": cfg.retarding_grid_V,
                "wien_enabled": cfg.wien_enabled,
                "wien_center_eV": cfg.effective_wien_center_eV,
                "wien_fwhm_eV": cfg.wien_fwhm_eV,
                "tau_amp_ns": tau_amp_ns,
                "johnson_rms_V": johnson_rms_V,
                "dark_baseline_nA": cfg.dark_current_nA,
                "electronic_noise_rms_nA": electronic_noise_rms_nA,
                "total_input_hits": len(det_hits),
                "accepted_hits": len(accepted_hits),
            },
        )


__all__ = [
    "InLensConfig",
    "InLensDetector",
    "wien_fields_to_center_energy_eV",
]
