"""Everhart-Thornley Detector (ETD) physical response model.

Models the complete physical signal chain of an Everhart-Thornley SE/BSE
detector:
1. Faraday cage grid bias (``-50..+400 V``; negative bias rejects low-energy
   SEs to operate in BSE-only mode, positive bias attracts SEs).
2. Post-acceleration onto the scintillator (``+10..12 kV``).
3. Aluminum metallization dead-layer energy threshold.
4. Scintillator photon yield and exponential decay (``YAG:Ce``: 70 ns,
   ``P47``: 40 ns).
5. Light pipe coupling, photocathode QE, and PMT dynode multiplication with
   excess noise factor ``F_PMT``.
6. Pulse dead time / pileup (non-paralyzable or paralyzable).
7. Combined scintillator + analog preamp RC bandwidth streaking along scan order.
8. Johnson-Nyquist thermal noise and 16-bit ADC quantization with saturation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vsem_eb_ss.core.constants import (
    E_CHARGE_C,
    K_B_J_K,
    ROOM_TEMP_K,
    SE_ENERGY_CUTOFF_EV,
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

# Standard SEM scintillator physical parameters:
# (decay_time_ns, photon_yield_per_eV, peak_wavelength_nm)
SCINTILLATOR_DB: dict[str, tuple[float, float, float]] = {
    "YAG:Ce": (70.0, 0.025, 550.0),
    "P47": (40.0, 0.018, 400.0),
}

_SE_SPECIES = frozenset(
    {
        ParticleSpecies.SE1,
        ParticleSpecies.SE2,
        ParticleSpecies.SE3,
        ParticleSpecies.SE4,
    }
)


def al_dead_layer_threshold_eV(thickness_nm: float) -> float:
    """Estimate electron energy threshold (eV) to penetrate an Al dead layer.

    Uses the Kanaya-Okayama range scaling for aluminum (density 2.70 g/cm^3):
    ``R_KO(E) [nm] ~ 18.0 * (E / 1000 eV)^1.67``, inverted for ``E_th``.
    """
    if thickness_nm <= 0.0:
        return 0.0
    return 1000.0 * ((thickness_nm / 18.0) ** (1.0 / 1.67))


@dataclass
class ETDConfig:
    """Configuration for :class:`EverhartThornleyDetector`."""

    detector_id: int = 0
    name: str = "ETD"
    grid_bias_V: float = 300.0
    post_accel_V: float = 10000.0
    al_dead_layer_nm: float = 50.0
    al_threshold_eV: float | None = None
    scintillator: str = "YAG:Ce"
    light_pipe_efficiency: float = 0.50
    photocathode_qe: float = 0.25
    pmt_gain: float = 1.0e5
    pmt_excess_noise_factor: float = 1.20
    load_resistance_ohm: float = 1.0e4
    bandwidth_MHz: float = 10.0
    temperature_K: float = ROOM_TEMP_K
    dead_time_ns: float = 0.0
    dead_time_mode: str = "non_paralyzable"
    adc_v_min_V: float = 0.0
    adc_v_max_V: float = 10.0
    se_zero_bias_efficiency: float = 0.15
    se_saturation_bias_V: float = 80.0
    dark_current_nA: float = 0.0
    thermal_noise_enabled: bool = True

    def __post_init__(self) -> None:
        if self.scintillator not in SCINTILLATOR_DB:
            raise ValueError(
                f"Unsupported scintillator {self.scintillator!r}; "
                f"expected one of {sorted(SCINTILLATOR_DB)}"
            )
        float_fields = (
            "grid_bias_V",
            "post_accel_V",
            "al_dead_layer_nm",
            "light_pipe_efficiency",
            "photocathode_qe",
            "pmt_gain",
            "pmt_excess_noise_factor",
            "load_resistance_ohm",
            "bandwidth_MHz",
            "temperature_K",
            "dead_time_ns",
            "adc_v_min_V",
            "adc_v_max_V",
            "se_zero_bias_efficiency",
            "se_saturation_bias_V",
            "dark_current_nA",
        )
        for fname in float_fields:
            raw_val = getattr(self, fname)
            if not math.isfinite(float(raw_val)):
                raise ValueError(f"{fname} must be finite, got {raw_val}")
        if self.al_threshold_eV is not None and not math.isfinite(float(self.al_threshold_eV)):
            raise ValueError(f"al_threshold_eV must be finite, got {self.al_threshold_eV}")
        if not (-200.0 <= self.grid_bias_V <= 1000.0):
            raise ValueError(
                f"grid_bias_V must be finite and in [-200.0, 1000.0] V, got {self.grid_bias_V}"
            )
        if self.dark_current_nA < 0.0:
            raise ValueError(
                f"dark_current_nA must be finite and non-negative, got {self.dark_current_nA}"
            )
        if self.post_accel_V < 0.0:
            raise ValueError(f"post_accel_V must be non-negative, got {self.post_accel_V}")
        if self.al_dead_layer_nm < 0.0:
            raise ValueError(f"al_dead_layer_nm must be non-negative, got {self.al_dead_layer_nm}")
        if self.al_threshold_eV is not None and self.al_threshold_eV < 0.0:
            raise ValueError(f"al_threshold_eV must be non-negative, got {self.al_threshold_eV}")
        if not (0.0 < self.light_pipe_efficiency <= 1.0):
            raise ValueError("light_pipe_efficiency must be in (0, 1]")
        if not (0.0 < self.photocathode_qe <= 1.0):
            raise ValueError("photocathode_qe must be in (0, 1]")
        if self.pmt_gain <= 0.0:
            raise ValueError(f"pmt_gain must be positive, got {self.pmt_gain}")
        if self.pmt_excess_noise_factor < 1.0:
            raise ValueError(
                f"pmt_excess_noise_factor must be >= 1.0, got {self.pmt_excess_noise_factor}"
            )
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
        if not (0.0 <= self.se_zero_bias_efficiency <= 1.0):
            raise ValueError("se_zero_bias_efficiency must be in [0, 1]")
        if self.se_saturation_bias_V <= 0.0:
            raise ValueError("se_saturation_bias_V must be positive")

    @property
    def scintillator_decay_ns(self) -> float:
        return SCINTILLATOR_DB[self.scintillator][0]

    @property
    def scintillator_yield_per_eV(self) -> float:
        return SCINTILLATOR_DB[self.scintillator][1]

    @property
    def effective_al_threshold_eV(self) -> float:
        if self.al_threshold_eV is not None:
            return float(self.al_threshold_eV)
        return al_dead_layer_threshold_eV(self.al_dead_layer_nm)


class EverhartThornleyDetector(DetectorBase):
    """Physical Everhart-Thornley SE/BSE detector model."""

    def __init__(self, config: ETDConfig | None = None, **kwargs: Any) -> None:
        if config is None and kwargs:
            cfg_kwargs: dict[str, Any] = dict(kwargs)
            if "V_grid_V" in cfg_kwargs:
                cfg_kwargs.setdefault("grid_bias_V", cfg_kwargs.pop("V_grid_V"))
            if "V_scint_V" in cfg_kwargs:
                cfg_kwargs.setdefault("post_accel_V", cfg_kwargs.pop("V_scint_V"))
            if "E_dead_eV" in cfg_kwargs:
                cfg_kwargs.setdefault("al_threshold_eV", cfg_kwargs.pop("E_dead_eV"))
            adc_bits = cfg_kwargs.pop("adc_bits", None)
            if adc_bits is not None and int(adc_bits) <= 0:
                raise ValueError(f"adc_bits must be positive, got {adc_bits}")
            self.config = ETDConfig(**cfg_kwargs)
        else:
            self.config = config if config is not None else ETDConfig()
        super().__init__(detector_id=self.config.detector_id, name=self.config.name)

    def grid_collection_probability(self, energy_eV: float, species: ParticleSpecies) -> float:
        """Compute Faraday cage grid transmission/collection probability in ``[0, 1]``.

        - For negative grid bias (``grid_bias_V < 0``), electrons with kinetic
          energy ``<= |grid_bias_V|`` are electrostatically repelled (0.0),
          suppressing SEs and isolating high-energy BSEs.
        - For positive grid bias (``grid_bias_V >= 0``), low-energy SEs are
          attracted with efficiency rising monotonically toward 1.0.
        """
        e_val = float(energy_eV)
        if not math.isfinite(e_val) or e_val < 0.0:
            return 0.0
        vg = self.config.grid_bias_V
        is_se = (species in _SE_SPECIES) or (e_val <= SE_ENERGY_CUTOFF_EV)

        if vg < 0.0:
            barrier = abs(vg)
            if e_val <= barrier:
                return 0.0
            base_eff = self.config.se_zero_bias_efficiency if is_se else 1.0
            # Above barrier, transmission rises smoothly toward base_eff as V_g -> 0^-
            return float(base_eff * max(0.0, min(1.0, 1.0 - barrier / e_val)))

        if is_se:
            eta0 = self.config.se_zero_bias_efficiency
            v_sat = self.config.se_saturation_bias_V
            return float(eta0 + (1.0 - eta0) * (1.0 - math.exp(-vg / v_sat)))

        # High-energy BSE/PE hits that already geometrically entered the ETD volume
        return 1.0

    def _sample_pmt_anode_electrons(
        self,
        effective_energy_eV: float,
        rng: np.random.Generator,
    ) -> float:
        """Sample total PMT anode electrons for a single collected electron hit."""
        if not math.isfinite(effective_energy_eV) or effective_energy_eV <= 0.0:
            return 0.0
        cfg = self.config
        mean_pe = (
            effective_energy_eV
            * cfg.scintillator_yield_per_eV
            * cfg.light_pipe_efficiency
            * cfg.photocathode_qe
        )
        if not math.isfinite(mean_pe) or mean_pe <= 0.0:
            return 0.0

        n_pe = int(rng.poisson(mean_pe))
        if n_pe <= 0:
            return 0.0

        gain = cfg.pmt_gain
        f_pmt = cfg.pmt_excess_noise_factor
        mean_anode = n_pe * gain
        if f_pmt <= 1.0:
            return float(mean_anode)

        # Gamma distribution with exact mean = n_pe * G and var = n_pe * (F - 1) * G^2
        # shape k = n_pe / (F - 1), scale theta = (F - 1) * G
        shape = n_pe / (f_pmt - 1.0)
        scale = (f_pmt - 1.0) * gain
        return float(rng.gamma(shape, scale))

    def digitize(
        self,
        hits: Sequence[DetectorSimHit],
        scan_config: ScanConfig,
        rng: np.random.Generator | None = None,
    ) -> DetectorDigi:
        """Digitize ETD hits into analog current, filtered voltage, and 16-bit ADC counts."""
        gen = self._ensure_rng(rng)
        cfg = self.config
        nx, ny = scan_config.nx, scan_config.ny

        det_hits = self.filter_hits(hits)

        al_thresh = cfg.effective_al_threshold_eV
        v_post = cfg.post_accel_V

        # 1. Pixel bounds, finite validation, Faraday cage grid bias & Al dead-layer filtering (before dead time)
        collected_hits: list[DetectorSimHit] = []
        rejected_by_grid = 0
        below_al_threshold = 0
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
            p_coll = self.grid_collection_probability(e_ent, hit.species)
            if p_coll <= 0.0 or (p_coll < 1.0 and float(gen.random()) >= p_coll):
                rejected_by_grid += 1
                continue
            e_acc = max(0.0, e_ent + v_post)
            if e_acc <= al_thresh:
                below_al_threshold += 1
                continue
            collected_hits.append(hit)

        # 2. Dead time / pulse pileup
        accepted_hits, dead_time_lost = apply_dead_time(
            collected_hits,
            dead_time_ns=cfg.dead_time_ns,
            mode=cfg.dead_time_mode,
            scan_config=scan_config,
        )

        # 3. Post-acceleration, Al dead layer, scintillator + PMT cascade
        n_hits_arr = np.zeros((ny, nx), dtype=np.int64)
        anode_charge_C = np.zeros((ny, nx), dtype=np.float64)

        for hit in accepted_hits:
            ix, iy = int(hit.pixel_ix), int(hit.pixel_iy)
            e_acc = max(0.0, float(hit.entry_energy_eV) + v_post)
            e_eff = max(0.0, e_acc - al_thresh)
            n_anode = self._sample_pmt_anode_electrons(e_eff, gen)
            n_hits_arr[iy, ix] += 1
            anode_charge_C[iy, ix] += n_anode * E_CHARGE_C

        # 4. Analog current (nA) & unfiltered voltage (V)
        dwell_s = scan_config.dwell_time_ns * 1.0e-9
        i_dark_A = cfg.dark_current_nA * 1.0e-9
        current_A = anode_charge_C / dwell_s + i_dark_A
        signal_analog_nA = current_A * 1.0e9
        voltage_raw_V = current_A * cfg.load_resistance_ohm

        # 5. Scintillator exponential decay + amplifier RC bandwidth filtering along scan order
        tau_scint_ns = cfg.scintillator_decay_ns
        tau_amp_ns = (
            1000.0 / (2.0 * math.pi * cfg.bandwidth_MHz)
            if cfg.bandwidth_MHz > 0.0
            else 0.0
        )
        voltage_scint_V = apply_rc_bandwidth_filter(voltage_raw_V, scan_config, tau_scint_ns)
        filtered_voltage_V = apply_rc_bandwidth_filter(voltage_scint_V, scan_config, tau_amp_ns)

        # 6. Johnson-Nyquist thermal noise
        if cfg.thermal_noise_enabled and cfg.temperature_K > 0.0 and cfg.bandwidth_MHz > 0.0:
            enbw_Hz = 0.5 * math.pi * cfg.bandwidth_MHz * 1.0e6
            johnson_rms_V = math.sqrt(4.0 * K_B_J_K * cfg.temperature_K * cfg.load_resistance_ohm * enbw_Hz)
            filtered_voltage_V = filtered_voltage_V + gen.normal(0.0, johnson_rms_V, size=(ny, nx))
        else:
            johnson_rms_V = 0.0

        gain_V_per_nA = cfg.load_resistance_ohm * 1.0e-9
        electronic_noise_rms_nA = johnson_rms_V / gain_V_per_nA

        # 7. 16-bit ADC quantization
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
                "detector_type": "ETD",
                "name": self.name,
                "scintillator": cfg.scintillator,
                "grid_bias_V": cfg.grid_bias_V,
                "post_accel_V": cfg.post_accel_V,
                "al_threshold_eV": al_thresh,
                "tau_scint_ns": tau_scint_ns,
                "tau_amp_ns": tau_amp_ns,
                "johnson_rms_V": johnson_rms_V,
                "dark_baseline_nA": cfg.dark_current_nA,
                "electronic_noise_rms_nA": electronic_noise_rms_nA,
                "rejected_by_grid": rejected_by_grid,
                "below_al_threshold_hits": below_al_threshold,
                "total_input_hits": len(det_hits),
                "accepted_hits": len(accepted_hits),
            },
        )


ETDDetector = EverhartThornleyDetector

__all__ = [
    "ETDConfig",
    "ETDDetector",
    "EverhartThornleyDetector",
    "SCINTILLATOR_DB",
    "al_dead_layer_threshold_eV",
]
