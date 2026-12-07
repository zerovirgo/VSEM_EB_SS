"""Segmented Annular Solid-State BSE Detector (Si PIN / Schottky diode).

Models a multi-quadrant / concentric-ring silicon solid-state BSE detector
matching ``ChamberBuilder`` segment indexing (``detector_id=2``,
``segment_id = ring_idx * n_quadrants + quad_idx``):
1. Entrance window dead-layer energy threshold (blocks low-energy SEs and
   sub-threshold electrons).
2. Electron-hole pair creation in Si at ``3.6 eV/pair`` with Fano-limited
   statistical variance (``F = 0.115``).
3. Transimpedance amplifier (TIA) gain, dark current + dark shot noise,
   RC bandwidth filtering along scan order, and Johnson-Nyquist thermal noise.
4. Per-segment digitization (``digitize_segments``), summed digitization
   (``digitize``), and compositional/topographic channel synthesis
   (``A+B`` compositional sum, ``A-B`` topographic difference, per-ring sums).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vsem_eb_ss.core.constants import E_CHARGE_C, K_B_J_K, ROOM_TEMP_K
from vsem_eb_ss.core.schema import DetectorDigi, DetectorSimHit, ScanConfig
from vsem_eb_ss.detectors.base import (
    DetectorBase,
    apply_dead_time,
    apply_rc_bandwidth_filter,
    quantize_adc_16bit,
)

SI_EH_PAIR_ENERGY_EV: float = 3.6
SI_FANO_FACTOR: float = 0.115


def si_dead_layer_threshold_eV(thickness_nm: float) -> float:
    """Estimate electron energy threshold (eV) to penetrate a Si/SiO2 dead layer.

    Uses Kanaya-Okayama range scaling for Si (density 2.33 g/cm^3):
    ``R_KO(E) [nm] ~ 20.0 * (E / 1000 eV)^1.67``, inverted for ``E_th``.
    """
    if thickness_nm <= 0.0:
        return 0.0
    return 1000.0 * ((thickness_nm / 20.0) ** (1.0 / 1.67))


@dataclass
class BSESSDConfig:
    """Configuration for :class:`SegmentedBSEDetector`."""

    detector_id: int = 2
    name: str = "BSE_SSD"
    n_quadrants: int = 4
    n_rings: int = 1
    n_low_angle: int = 0
    dead_layer_nm: float = 30.0
    dead_layer_threshold_eV: float | None = None
    eh_pair_energy_eV: float = SI_EH_PAIR_ENERGY_EV
    fano_factor: float = SI_FANO_FACTOR
    charge_collection_efficiency: float = 0.98
    tia_gain_ohm: float = 1.0e8
    bandwidth_MHz: float = 5.0
    dark_current_pA: float = 50.0
    temperature_K: float = ROOM_TEMP_K
    dead_time_ns: float = 20.0
    dead_time_mode: str = "non_paralyzable"
    adc_v_min_V: float = 0.0
    adc_v_max_V: float = 10.0
    thermal_noise_enabled: bool = True

    def __post_init__(self) -> None:
        if self.n_quadrants < 1 or self.n_rings < 1:
            raise ValueError("n_quadrants and n_rings must be >= 1")
        if self.n_low_angle < 0:
            raise ValueError("n_low_angle must be >= 0")
        float_fields = (
            "dead_layer_nm",
            "eh_pair_energy_eV",
            "fano_factor",
            "charge_collection_efficiency",
            "tia_gain_ohm",
            "bandwidth_MHz",
            "dark_current_pA",
            "temperature_K",
            "dead_time_ns",
            "adc_v_min_V",
            "adc_v_max_V",
        )
        for fname in float_fields:
            raw_val = getattr(self, fname)
            if not math.isfinite(float(raw_val)):
                raise ValueError(f"{fname} must be finite, got {raw_val}")
        if self.dead_layer_threshold_eV is not None and not math.isfinite(
            float(self.dead_layer_threshold_eV)
        ):
            raise ValueError(
                f"dead_layer_threshold_eV must be finite, got {self.dead_layer_threshold_eV}"
            )
        if self.dead_layer_nm < 0.0:
            raise ValueError("dead_layer_nm must be non-negative")
        if self.dead_layer_threshold_eV is not None and self.dead_layer_threshold_eV < 0.0:
            raise ValueError("dead_layer_threshold_eV must be non-negative")
        if self.eh_pair_energy_eV <= 0.0:
            raise ValueError("eh_pair_energy_eV must be positive")
        if self.fano_factor < 0.0:
            raise ValueError("fano_factor must be non-negative")
        if not (0.0 < self.charge_collection_efficiency <= 1.0):
            raise ValueError("charge_collection_efficiency must be in (0, 1]")
        if self.tia_gain_ohm <= 0.0:
            raise ValueError("tia_gain_ohm must be positive")
        if self.bandwidth_MHz < 0.0:
            raise ValueError("bandwidth_MHz must be non-negative")
        if self.dark_current_pA < 0.0:
            raise ValueError("dark_current_pA must be non-negative")
        if self.temperature_K < 0.0:
            raise ValueError("temperature_K must be non-negative")
        if self.dead_time_ns < 0.0:
            raise ValueError("dead_time_ns must be non-negative")
        if self.dead_time_mode not in ("non_paralyzable", "paralyzable"):
            raise ValueError(f"Invalid dead_time_mode {self.dead_time_mode!r}")
        if self.adc_v_max_V <= self.adc_v_min_V:
            raise ValueError("adc_v_max_V must exceed adc_v_min_V")

    @property
    def n_annular_segments(self) -> int:
        return self.n_rings * self.n_quadrants

    @property
    def n_segments(self) -> int:
        return self.n_rings * self.n_quadrants + self.n_low_angle

    @property
    def effective_dead_layer_threshold_eV(self) -> float:
        if self.dead_layer_threshold_eV is not None:
            return float(self.dead_layer_threshold_eV)
        return si_dead_layer_threshold_eV(self.dead_layer_nm)


class SegmentedBSEDetector(DetectorBase):
    """Segmented annular + optional low-angle satellite solid-state Si PIN/Schottky BSE detector."""

    def __init__(self, config: BSESSDConfig | None = None, **kwargs: Any) -> None:
        if config is None and kwargs:
            cfg_kwargs: dict[str, Any] = dict(kwargs)
            if "n_segments" in cfg_kwargs:
                n_seg = int(cfg_kwargs.pop("n_segments"))
                n_rings = int(cfg_kwargs.get("n_rings", 1))
                n_low = int(cfg_kwargs.get("n_low_angle", 0))
                rem = n_seg - n_low
                if n_rings < 1 or rem < 1 or rem % n_rings != 0:
                    raise ValueError(
                        f"n_segments - n_low_angle ({rem}) must be a positive multiple of n_rings ({n_rings})"
                    )
                cfg_kwargs.setdefault("n_quadrants", rem // n_rings)
            if "E_th_eV" in cfg_kwargs:
                cfg_kwargs.setdefault("dead_layer_threshold_eV", cfg_kwargs.pop("E_th_eV"))
            if "eh_energy_eV" in cfg_kwargs:
                cfg_kwargs.setdefault("eh_pair_energy_eV", cfg_kwargs.pop("eh_energy_eV"))
            if "dark_current_nA" in cfg_kwargs:
                dark_nA = float(cfg_kwargs.pop("dark_current_nA"))
                if not math.isfinite(dark_nA) or dark_nA < 0.0:
                    raise ValueError(
                        f"dark_current_nA must be finite and non-negative, got {dark_nA}"
                    )
                cfg_kwargs["dark_current_pA"] = dark_nA * 1000.0
            adc_bits = cfg_kwargs.pop("adc_bits", None)
            if adc_bits is not None and int(adc_bits) <= 0:
                raise ValueError(f"adc_bits must be positive, got {adc_bits}")
            self.config = BSESSDConfig(**cfg_kwargs)
        else:
            self.config = config if config is not None else BSESSDConfig()
        super().__init__(detector_id=self.config.detector_id, name=self.config.name)

    @property
    def n_segments(self) -> int:
        return self.config.n_segments

    @property
    def dead_layer_threshold_eV(self) -> float:
        return self.config.effective_dead_layer_threshold_eV

    def sample_eh_pairs(self, energy_eV: float, rng: np.random.Generator) -> float:
        """Sample Fano-limited electron-hole pairs created in the active Si depletion region.

        An electron entering with ``energy_eV`` loses ``E_dead`` in the entrance
        dead layer. The remaining energy ``E_eff = max(0, energy_eV - E_dead)``
        generates a mean of ``mu = (E_eff / W_Si) * CCE`` collected e-h pairs
        with Fano variance ``sigma^2 = F * mu`` (``W_Si = 3.6 eV``, ``F = 0.115``).
        """
        e_val = float(energy_eV)
        if not math.isfinite(e_val) or e_val < 0.0:
            return 0.0
        e_eff = max(0.0, e_val - self.dead_layer_threshold_eV)
        if e_eff <= 0.0:
            return 0.0
        cfg = self.config
        mean_pairs = (e_eff / cfg.eh_pair_energy_eV) * cfg.charge_collection_efficiency
        if mean_pairs <= 0.0:
            return 0.0
        if cfg.fano_factor == 0.0:
            return float(mean_pairs)
        sigma = math.sqrt(cfg.fano_factor * mean_pairs)
        return float(max(0.0, rng.normal(mean_pairs, sigma)))

    def _digitize_single_segment(
        self,
        seg_id: int,
        seg_hits: Sequence[DetectorSimHit],
        scan_config: ScanConfig,
        rng: np.random.Generator,
    ) -> DetectorDigi:
        cfg = self.config
        nx, ny = scan_config.nx, scan_config.ny

        # Filter OOB pixels, non-finite hits, and sub-threshold electrons stopped in the Si dead layer
        # BEFORE dead-time so invalid or zero-signal hits do not trigger the pulse dead-time window.
        dead_thresh = self.dead_layer_threshold_eV
        above_thresh_hits: list[DetectorSimHit] = []
        below_dead_layer = 0
        for hit in seg_hits:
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
            e_in = e_dep if e_dep > 0.0 else e_ent
            if e_in <= dead_thresh:
                below_dead_layer += 1
                continue
            above_thresh_hits.append(hit)

        accepted_hits, dead_time_lost = apply_dead_time(
            above_thresh_hits,
            dead_time_ns=cfg.dead_time_ns,
            mode=cfg.dead_time_mode,
            scan_config=scan_config,
        )

        n_hits_arr = np.zeros((ny, nx), dtype=np.int64)
        charge_C = np.zeros((ny, nx), dtype=np.float64)

        for hit in accepted_hits:
            ix, iy = int(hit.pixel_ix), int(hit.pixel_iy)
            # Use deposited_energy_eV if positive, else entry_energy_eV
            e_in = (
                float(hit.deposited_energy_eV)
                if hit.deposited_energy_eV > 0.0
                else float(hit.entry_energy_eV)
            )
            n_pairs = self.sample_eh_pairs(e_in, rng)
            if n_pairs <= 0.0:
                below_dead_layer += 1
                continue
            n_hits_arr[iy, ix] += 1
            charge_C[iy, ix] += n_pairs * E_CHARGE_C

        dwell_s = scan_config.dwell_time_ns * 1.0e-9
        # Diode signal current + DC dark current (pre-RC, pre-electronic-noise)
        i_dark_A = cfg.dark_current_pA * 1.0e-12
        current_A = charge_C / dwell_s + i_dark_A
        signal_analog_nA = current_A * 1.0e9
        voltage_raw_V = current_A * cfg.tia_gain_ohm

        tau_tia_ns = (
            1000.0 / (2.0 * math.pi * cfg.bandwidth_MHz)
            if cfg.bandwidth_MHz > 0.0
            else 0.0
        )
        filtered_voltage_V = apply_rc_bandwidth_filter(voltage_raw_V, scan_config, tau_tia_ns)

        enbw_Hz = 0.5 * math.pi * cfg.bandwidth_MHz * 1.0e6 if cfg.bandwidth_MHz > 0.0 else 0.0

        # Add dark current shot noise and Johnson thermal noise AFTER RC filtering
        # since both RMS expressions already integrate over the TIA ENBW.
        if i_dark_A > 0.0 and enbw_Hz > 0.0:
            i_dark_shot_rms_A = math.sqrt(2.0 * E_CHARGE_C * i_dark_A * enbw_Hz)
            dark_shot_rms_V = i_dark_shot_rms_A * cfg.tia_gain_ohm
            filtered_voltage_V = filtered_voltage_V + rng.normal(0.0, dark_shot_rms_V, size=(ny, nx))
        else:
            i_dark_shot_rms_A = 0.0
            dark_shot_rms_V = 0.0

        if cfg.thermal_noise_enabled and cfg.temperature_K > 0.0 and enbw_Hz > 0.0:
            johnson_rms_V = math.sqrt(4.0 * K_B_J_K * cfg.temperature_K * cfg.tia_gain_ohm * enbw_Hz)
            filtered_voltage_V = filtered_voltage_V + rng.normal(0.0, johnson_rms_V, size=(ny, nx))
        else:
            johnson_rms_V = 0.0

        gain_V_per_nA = cfg.tia_gain_ohm * 1.0e-9
        electronic_noise_rms_nA = math.hypot(johnson_rms_V, dark_shot_rms_V) / gain_V_per_nA
        dark_baseline_nA = cfg.dark_current_pA * 1.0e-3

        adc_counts, saturated = quantize_adc_16bit(
            filtered_voltage_V,
            v_min_V=cfg.adc_v_min_V,
            v_max_V=cfg.adc_v_max_V,
            flag_underflow=(cfg.adc_v_min_V < 0.0),
        )

        n_ann = cfg.n_annular_segments
        if seg_id < n_ann:
            ring_idx = seg_id // cfg.n_quadrants
            quad_idx = seg_id % cfg.n_quadrants
            seg_name = f"{self.name}_R{ring_idx}_Q{quad_idx}"
        else:
            low_idx = seg_id - n_ann
            ring_idx = -1
            quad_idx = low_idx
            low_tag = ("FRONT", "REAR")[low_idx] if low_idx < 2 else f"S{low_idx}"
            seg_name = f"{self.name}_LOW_{low_tag}"

        return DetectorDigi(
            detector_id=self.detector_id,
            segment_id=seg_id,
            shape_xy=(nx, ny),
            n_hits=n_hits_arr,
            signal_analog=signal_analog_nA,
            filtered_voltage_V=filtered_voltage_V,
            adc_counts=adc_counts,
            saturated=saturated,
            dead_time_lost_hits=dead_time_lost,
            metadata={
                "detector_type": "BSE_SSD",
                "name": seg_name,
                "ring_idx": ring_idx,
                "quad_idx": quad_idx,
                "dead_layer_threshold_eV": self.dead_layer_threshold_eV,
                "eh_pair_energy_eV": cfg.eh_pair_energy_eV,
                "fano_factor": cfg.fano_factor,
                "tau_tia_ns": tau_tia_ns,
                "johnson_rms_V": johnson_rms_V,
                "dark_shot_rms_A": i_dark_shot_rms_A,
                "dark_baseline_nA": dark_baseline_nA,
                "electronic_noise_rms_nA": electronic_noise_rms_nA,
                "below_dead_layer_hits": below_dead_layer,
                "total_input_hits": len(seg_hits),
                "accepted_hits": len(accepted_hits),
            },
        )

    def digitize_segments(
        self,
        hits: Sequence[DetectorSimHit],
        scan_config: ScanConfig,
        rng: np.random.Generator | None = None,
    ) -> dict[int, DetectorDigi]:
        """Digitize each annular/quadrant segment independently."""
        gen = self._ensure_rng(rng)
        det_hits = self.filter_hits(hits)
        by_seg: dict[int, list[DetectorSimHit]] = {seg: [] for seg in range(self.n_segments)}
        for hit in det_hits:
            if hit.segment_id in by_seg:
                by_seg[hit.segment_id].append(hit)

        return {
            seg_id: self._digitize_single_segment(seg_id, by_seg[seg_id], scan_config, gen)
            for seg_id in range(self.n_segments)
        }

    def combine_segment_digis(
        self,
        segment_digis: Mapping[int, DetectorDigi],
        scan_config: ScanConfig,
    ) -> DetectorDigi:
        """Combine per-segment ``DetectorDigi`` objects into a summed compositional ``DetectorDigi``."""
        nx, ny = scan_config.nx, scan_config.ny
        total_hits = np.zeros((ny, nx), dtype=np.int64)
        total_analog = np.zeros((ny, nx), dtype=np.float64)
        total_voltage = np.zeros((ny, nx), dtype=np.float64)
        total_lost = 0
        total_dark_baseline_nA = 0.0
        total_elec_noise_var_nA2 = 0.0
        total_input_hits = 0
        total_accepted_hits = 0
        total_below_dead_layer = 0

        for digi in segment_digis.values():
            total_hits += digi.n_hits
            total_analog += digi.signal_analog
            total_voltage += digi.filtered_voltage_V
            total_lost += digi.dead_time_lost_hits
            total_dark_baseline_nA += float(digi.metadata.get("dark_baseline_nA", 0.0))
            elec_rms = float(digi.metadata.get("electronic_noise_rms_nA", 0.0))
            total_elec_noise_var_nA2 += elec_rms * elec_rms
            total_input_hits += int(digi.metadata.get("total_input_hits", 0))
            total_accepted_hits += int(digi.metadata.get("accepted_hits", 0))
            total_below_dead_layer += int(digi.metadata.get("below_dead_layer_hits", 0))

        adc_counts, saturated = quantize_adc_16bit(
            total_voltage,
            v_min_V=self.config.adc_v_min_V,
            v_max_V=self.config.adc_v_max_V,
            flag_underflow=(self.config.adc_v_min_V < 0.0),
        )

        synth = self.synthesize_channels(segment_digis) if segment_digis else {}
        comp_arr = synth.get("BSE_A_plus_B", total_voltage)
        topo_arr = synth.get("BSE_A_minus_B", np.zeros((ny, nx), dtype=np.float64))

        return DetectorDigi(
            detector_id=self.detector_id,
            segment_id=-1,
            shape_xy=(nx, ny),
            n_hits=total_hits,
            signal_analog=total_analog,
            filtered_voltage_V=total_voltage,
            adc_counts=adc_counts,
            saturated=saturated,
            dead_time_lost_hits=total_lost,
            metadata={
                "detector_type": "BSE_SSD",
                "name": self.name,
                "n_rings": self.config.n_rings,
                "n_quadrants": self.config.n_quadrants,
                "n_low_angle": self.config.n_low_angle,
                "n_segments": self.n_segments,
                "dead_layer_threshold_eV": self.dead_layer_threshold_eV,
                "eh_pair_energy_eV": self.config.eh_pair_energy_eV,
                "fano_factor": self.config.fano_factor,
                "dark_baseline_nA": total_dark_baseline_nA,
                "electronic_noise_rms_nA": math.sqrt(total_elec_noise_var_nA2),
                "below_dead_layer_hits": total_below_dead_layer,
                "total_input_hits": total_input_hits,
                "accepted_hits": total_accepted_hits,
                "comp_A_plus_B": np.asarray(comp_arr, dtype=np.float64).tolist(),
                "topo_A_minus_B": np.asarray(topo_arr, dtype=np.float64).tolist(),
            },
        )

    def digitize(
        self,
        hits: Sequence[DetectorSimHit],
        scan_config: ScanConfig,
        rng: np.random.Generator | None = None,
    ) -> DetectorDigi:
        """Digitize all segments and return the summed compositional ``DetectorDigi``."""
        seg_digis = self.digitize_segments(hits, scan_config, rng=rng)
        return self.combine_segment_digis(seg_digis, scan_config)

    def synthesize_channels(
        self,
        segment_digis: Mapping[int, DetectorDigi],
    ) -> dict[str, np.ndarray]:
        """Synthesize compositional (``A+B``), topographic (``A-B``), ring, and low-angle channels.

        Segment indexing follows ``ChamberBuilder`` / ``SEMVisionG10ChamberBuilder``:
        - ``seg_id = ring_idx * n_quadrants + quad_idx`` for annular segments.
        - ``seg_id = n_rings * n_quadrants + low_idx`` for optional grazing low-angle
          satellite diodes (``low_idx=0`` -> Front ``+Y``, ``low_idx=1`` -> Rear ``-Y``).
        """
        if not segment_digis:
            raise ValueError("segment_digis must be non-empty")
        first = next(iter(segment_digis.values()))
        shape = first.filtered_voltage_V.shape
        n_q = self.config.n_quadrants
        n_r = self.config.n_rings
        n_low = self.config.n_low_angle
        n_ann = n_r * n_q

        channels: dict[str, np.ndarray] = {}
        total_sum = np.zeros(shape, dtype=np.float64)
        topo_x = np.zeros(shape, dtype=np.float64)
        topo_y = np.zeros(shape, dtype=np.float64)

        for r in range(n_r):
            ring_sum = np.zeros(shape, dtype=np.float64)
            for q in range(n_q):
                seg_id = r * n_q + q
                if seg_id not in segment_digis:
                    continue
                v = np.asarray(segment_digis[seg_id].filtered_voltage_V, dtype=np.float64)
                channels[f"BSE_SEG_{seg_id}"] = v.copy()
                ring_sum += v
                total_sum += v

                if n_q == 4:
                    # +X hemisphere: Q0, Q3; -X hemisphere: Q1, Q2
                    topo_x += v if q in (0, 3) else -v
                    # +Y hemisphere: Q0, Q1; -Y hemisphere: Q2, Q3
                    topo_y += v if q in (0, 1) else -v
                elif n_q == 2:
                    # 2-segment split detector: A-B = Q0 - Q1
                    topo_x += v if q == 0 else -v
                elif n_q > 2:
                    # General azimuthally weighted topographic projection
                    phi_mid = (q + 0.5) * (2.0 * math.pi / n_q)
                    topo_x += math.cos(phi_mid) * v
                    topo_y += math.sin(phi_mid) * v

            channels[f"BSE_RING_{r}"] = ring_sum

        channels["BSE_A_plus_B"] = total_sum
        channels["BSE_SUM"] = total_sum.copy()
        channels["BSE_COMP"] = total_sum.copy()
        if n_q >= 2:
            channels["BSE_A_minus_B"] = topo_x
            channels["BSE_TOPO_X"] = topo_x.copy()
            channels["BSE_TOPO_Y"] = topo_y

        if n_low > 0:
            low_sum = np.zeros(shape, dtype=np.float64)
            for low_idx in range(n_low):
                seg_id = n_ann + low_idx
                if seg_id not in segment_digis:
                    continue
                v_low = np.asarray(segment_digis[seg_id].filtered_voltage_V, dtype=np.float64)
                channels[f"BSE_SEG_{seg_id}"] = v_low.copy()
                low_sum += v_low
                if low_idx == 0:
                    channels["BSE_LOW_FRONT"] = v_low.copy()
                elif low_idx == 1:
                    channels["BSE_LOW_REAR"] = v_low.copy()
                else:
                    channels[f"BSE_LOW_{low_idx}"] = v_low.copy()
            channels["BSE_LOW_SUM"] = low_sum
            channels["BSE_ALL_SUM"] = total_sum + low_sum
            if "BSE_LOW_FRONT" in channels and "BSE_LOW_REAR" in channels:
                channels["BSE_LOW_DIFF"] = channels["BSE_LOW_FRONT"] - channels["BSE_LOW_REAR"]

        return channels


SSDBSEDetector = SegmentedBSEDetector

__all__ = [
    "BSESSDConfig",
    "SI_EH_PAIR_ENERGY_EV",
    "SI_FANO_FACTOR",
    "SSDBSEDetector",
    "SegmentedBSEDetector",
    "si_dead_layer_threshold_eV",
]
