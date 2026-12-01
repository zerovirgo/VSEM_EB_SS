"""Auto Charge Control (ACC): flood gun, interleaved extractor/suppressor bias, and PID control."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from vsem_eb_ss.fields.em_fields import CompositeEMField, ExtractorField, RetardingField


class ACCMode(str, Enum):
    """Operating mode of the Auto Charge Control subsystem."""

    OFF = "off"
    FLOOD_GUN = "flood_gun"
    INTERLEAVED_BIAS = "interleaved_bias"
    PID = "pid"
    HYBRID = "hybrid"

    @classmethod
    def _missing_(cls, value: object) -> ACCMode | None:
        if isinstance(value, str):
            norm = value.strip().lower()
            aliases = {
                "flood": cls.FLOOD_GUN,
                "flood_gun": cls.FLOOD_GUN,
                "interleaved": cls.INTERLEAVED_BIAS,
                "interleaved_bias": cls.INTERLEAVED_BIAS,
                "pid": cls.PID,
                "off": cls.OFF,
                "hybrid": cls.HYBRID,
            }
            if norm in aliases:
                return aliases[norm]
        return None


@dataclass
class ACCAction:
    """Control command emitted by ``ACCController.step_phase``."""

    flood_on: bool
    E_ext_V_nm: float
    V_ret_V: float
    flood_species: str = "none"  # "none" | "electron" | "ion"
    flood_current_pA: float = 0.0
    flood_energy_eV: float = 0.0
    phase_name: str = "imaging"
    pid_output_V: float = 0.0
    error_V: float = 0.0


@dataclass
class ACCConfig:
    """Configuration for Auto Charge Control."""

    mode: ACCMode = ACCMode.OFF
    target_surface_potential_V: float = 0.0

    # Nominal imaging bias
    nominal_E_ext_V_nm: float = 0.0
    nominal_V_ret_V: float = 0.0

    # Flood gun parameters
    pre_scan_flood_duration_ns: float = 0.0
    flood_trigger_threshold_V: float = 5.0
    flood_current_pA: float = 500.0
    electron_flood_energy_eV: float = 50.0
    ion_flood_energy_eV: float = 20.0
    flood_suppress_E_ext_V_nm: float = 0.0

    # Interleaved extractor / suppressor frame parameters
    frame_period_ns: float = 1000.0
    extractor_duty_cycle: float = 0.5
    extractor_E_ext_V_nm: float = 1.0e-3
    suppressor_E_ext_V_nm: float = -5.0e-4
    extractor_V_ret_V: float = 0.0
    suppressor_V_ret_V: float = -20.0

    # Closed-loop PID parameters with anti-windup
    kp: float = 1.0
    ki: float = 0.01
    kd: float = 0.0
    integral_limit_V_ns: float = 1.0e4
    E_ext_min_V_nm: float = -5.0e-3
    E_ext_max_V_nm: float = 5.0e-3
    V_ret_min_V: float = -500.0
    V_ret_max_V: float = 500.0
    E_ext_gain_V_nm_per_V: float = 1.0e-4
    V_ret_gain_V_per_V: float = 1.0

    def __post_init__(self) -> None:
        self.mode = ACCMode(self.mode)
        float_fields = (
            "target_surface_potential_V",
            "nominal_E_ext_V_nm",
            "nominal_V_ret_V",
            "pre_scan_flood_duration_ns",
            "flood_trigger_threshold_V",
            "flood_current_pA",
            "electron_flood_energy_eV",
            "ion_flood_energy_eV",
            "flood_suppress_E_ext_V_nm",
            "frame_period_ns",
            "extractor_duty_cycle",
            "extractor_E_ext_V_nm",
            "suppressor_E_ext_V_nm",
            "extractor_V_ret_V",
            "suppressor_V_ret_V",
            "kp",
            "ki",
            "kd",
            "integral_limit_V_ns",
            "E_ext_min_V_nm",
            "E_ext_max_V_nm",
            "V_ret_min_V",
            "V_ret_max_V",
            "E_ext_gain_V_nm_per_V",
            "V_ret_gain_V_per_V",
        )
        for fname in float_fields:
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ValueError(f"{fname} must be finite, got {getattr(self, fname)}")
        if self.pre_scan_flood_duration_ns < 0.0:
            raise ValueError("pre_scan_flood_duration_ns must be >= 0")
        if self.flood_trigger_threshold_V < 0.0:
            raise ValueError("flood_trigger_threshold_V must be >= 0")
        if self.flood_current_pA < 0.0:
            raise ValueError("flood_current_pA must be >= 0")
        if self.electron_flood_energy_eV <= 0.0:
            raise ValueError("electron_flood_energy_eV must be > 0")
        if self.ion_flood_energy_eV <= 0.0:
            raise ValueError("ion_flood_energy_eV must be > 0")
        if self.frame_period_ns <= 0.0:
            raise ValueError("frame_period_ns must be > 0")
        if not (0.0 <= self.extractor_duty_cycle <= 1.0):
            raise ValueError("extractor_duty_cycle must be in [0, 1]")
        if self.E_ext_min_V_nm > self.E_ext_max_V_nm:
            raise ValueError("E_ext_min_V_nm must be <= E_ext_max_V_nm")
        if self.V_ret_min_V > self.V_ret_max_V:
            raise ValueError("V_ret_min_V must be <= V_ret_max_V")
        if self.integral_limit_V_ns < 0.0:
            raise ValueError("integral_limit_V_ns must be >= 0")


class ACCController:
    """Stateful Auto Charge Control (ACC) controller for SEM/EBI stabilization."""

    def __init__(
        self,
        config: ACCConfig | None = None,
        *,
        mode: ACCMode | str | None = None,
        flood_duration_ns: float | None = None,
        period_ns: float | None = None,
        setpoint_V: float | None = None,
        **kwargs: Any,
    ) -> None:
        has_overrides = (
            mode is not None
            or flood_duration_ns is not None
            or period_ns is not None
            or setpoint_V is not None
            or bool(kwargs)
        )
        if config is not None and has_overrides:
            raise ValueError(
                "Cannot specify both 'config' and override keyword arguments in ACCController"
            )
        if config is None and has_overrides:
            cfg_kwargs: dict[str, Any] = dict(kwargs)
            if mode is not None:
                cfg_kwargs["mode"] = ACCMode(mode)
            if flood_duration_ns is not None:
                cfg_kwargs["pre_scan_flood_duration_ns"] = float(flood_duration_ns)
            if period_ns is not None:
                cfg_kwargs["frame_period_ns"] = float(period_ns)
            if setpoint_V is not None:
                cfg_kwargs["target_surface_potential_V"] = float(setpoint_V)
            if "max_E_ext_V_nm" in cfg_kwargs:
                max_e = float(cfg_kwargs.pop("max_E_ext_V_nm"))
                if not math.isfinite(max_e) or max_e < 0.0:
                    raise ValueError(f"max_E_ext_V_nm must be finite and >= 0, got {max_e}")
                cfg_kwargs["E_ext_max_V_nm"] = max_e
                cfg_kwargs.setdefault("E_ext_min_V_nm", -max_e)
            if "max_V_ret_V" in cfg_kwargs:
                max_v = float(cfg_kwargs.pop("max_V_ret_V"))
                if not math.isfinite(max_v) or max_v < 0.0:
                    raise ValueError(f"max_V_ret_V must be finite and >= 0, got {max_v}")
                cfg_kwargs["V_ret_max_V"] = max_v
                cfg_kwargs.setdefault("V_ret_min_V", -max_v)
            if "flood_energy_eV" in cfg_kwargs:
                f_e = float(cfg_kwargs.pop("flood_energy_eV"))
                cfg_kwargs["electron_flood_energy_eV"] = f_e
                cfg_kwargs["ion_flood_energy_eV"] = f_e
            self.config = ACCConfig(**cfg_kwargs)
        else:
            self.config = config if config is not None else ACCConfig()
        self._integral_V_ns: float = 0.0
        self._prev_error_V: float | None = None
        self._prev_time_ns: float | None = None

    def reset(self) -> None:
        """Reset PID integrator and time history."""
        self._integral_V_ns = 0.0
        self._prev_error_V = None
        self._prev_time_ns = None

    def _compute_pid(self, time_ns: float, error_V: float) -> tuple[float, float, float]:
        """Compute PID control output (V), clamped E_ext (V/nm), and clamped V_ret (V) with anti-windup."""
        cfg = self.config
        t = float(time_ns)
        if self._prev_time_ns is not None and t < self._prev_time_ns:
            raise ValueError(
                f"PID time_ns must be non-decreasing: got {t} < previous {self._prev_time_ns}"
            )
        dt = 0.0 if self._prev_time_ns is None else (t - self._prev_time_ns)
        if self._prev_error_V is None or dt <= 0.0:
            deriv = 0.0
        else:
            deriv = (error_V - self._prev_error_V) / dt

        # Provisional integral update
        delta_i = error_V * dt
        tentative_integral = self._integral_V_ns + delta_i
        tentative_integral = max(-cfg.integral_limit_V_ns, min(cfg.integral_limit_V_ns, tentative_integral))

        u_tentative = cfg.kp * error_V + cfg.ki * tentative_integral + cfg.kd * deriv
        e_unsat = cfg.nominal_E_ext_V_nm + cfg.E_ext_gain_V_nm_per_V * u_tentative
        v_unsat = cfg.nominal_V_ret_V + cfg.V_ret_gain_V_per_V * u_tentative

        e_sat_high = e_unsat > cfg.E_ext_max_V_nm
        e_sat_low = e_unsat < cfg.E_ext_min_V_nm
        v_sat_high = v_unsat > cfg.V_ret_max_V
        v_sat_low = v_unsat < cfg.V_ret_min_V

        # Anti-windup freeze: account for signed gain * ki * error_V polarity on each channel
        e_push = cfg.E_ext_gain_V_nm_per_V * cfg.ki * delta_i
        v_push = cfg.V_ret_gain_V_per_V * cfg.ki * delta_i
        windup_e = (e_sat_high and e_push > 0.0) or (e_sat_low and e_push < 0.0)
        windup_v = (v_sat_high and v_push > 0.0) or (v_sat_low and v_push < 0.0)
        if not (windup_e or windup_v):
            self._integral_V_ns = tentative_integral

        u_out = cfg.kp * error_V + cfg.ki * self._integral_V_ns + cfg.kd * deriv
        e_clamped = max(cfg.E_ext_min_V_nm, min(cfg.E_ext_max_V_nm, cfg.nominal_E_ext_V_nm + cfg.E_ext_gain_V_nm_per_V * u_out))
        v_clamped = max(cfg.V_ret_min_V, min(cfg.V_ret_max_V, cfg.nominal_V_ret_V + cfg.V_ret_gain_V_per_V * u_out))

        self._prev_error_V = error_V
        self._prev_time_ns = t
        return float(u_out), float(e_clamped), float(v_clamped)

    def _evaluate_flood(
        self,
        time_ns: float,
        current_surface_potential_V: float,
    ) -> tuple[bool, str, float, float, str]:
        """Return (flood_on, species, current_pA, energy_eV, phase_name)."""
        cfg = self.config
        delta_v = float(current_surface_potential_V) - cfg.target_surface_potential_V

        # Pre-scan flood phase
        if time_ns < cfg.pre_scan_flood_duration_ns:
            species = "ion" if delta_v < -cfg.flood_trigger_threshold_V else "electron"
            energy = cfg.ion_flood_energy_eV if species == "ion" else cfg.electron_flood_energy_eV
            return True, species, cfg.flood_current_pA, energy, "pre_scan_flood"

        # Threshold-triggered flood neutralization
        if delta_v > cfg.flood_trigger_threshold_V:
            return True, "electron", cfg.flood_current_pA, cfg.electron_flood_energy_eV, "flood_electron"
        if delta_v < -cfg.flood_trigger_threshold_V:
            return True, "ion", cfg.flood_current_pA, cfg.ion_flood_energy_eV, "flood_ion"
        return False, "none", 0.0, 0.0, "imaging"

    def step_phase(
        self,
        time_ns: float,
        current_surface_potential_V: float,
    ) -> ACCAction:
        """Compute the ACC control action at ``time_ns`` for measured ``current_surface_potential_V``."""
        cfg = self.config
        t = float(time_ns)
        v_surf = float(current_surface_potential_V)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"time_ns must be finite and >= 0, got {time_ns}")
        if not math.isfinite(v_surf):
            raise ValueError(
                f"current_surface_potential_V must be finite, got {current_surface_potential_V}"
            )
        error_V = cfg.target_surface_potential_V - v_surf

        if cfg.mode == ACCMode.OFF:
            return ACCAction(
                flood_on=False,
                E_ext_V_nm=cfg.nominal_E_ext_V_nm,
                V_ret_V=cfg.nominal_V_ret_V,
                phase_name="off",
                error_V=error_V,
            )

        if cfg.mode == ACCMode.FLOOD_GUN:
            flood_on, species, cur_pA, energy_eV, phase = self._evaluate_flood(t, v_surf)
            e_ext = cfg.flood_suppress_E_ext_V_nm if flood_on else cfg.nominal_E_ext_V_nm
            return ACCAction(
                flood_on=flood_on,
                E_ext_V_nm=e_ext,
                V_ret_V=cfg.nominal_V_ret_V,
                flood_species=species,
                flood_current_pA=cur_pA,
                flood_energy_eV=energy_eV,
                phase_name=phase,
                error_V=error_V,
            )

        if cfg.mode == ACCMode.INTERLEAVED_BIAS:
            phase_frac = (t % cfg.frame_period_ns) / cfg.frame_period_ns
            if phase_frac < cfg.extractor_duty_cycle:
                return ACCAction(
                    flood_on=False,
                    E_ext_V_nm=cfg.extractor_E_ext_V_nm,
                    V_ret_V=cfg.extractor_V_ret_V,
                    phase_name="extractor",
                    error_V=error_V,
                )
            return ACCAction(
                flood_on=False,
                E_ext_V_nm=cfg.suppressor_E_ext_V_nm,
                V_ret_V=cfg.suppressor_V_ret_V,
                phase_name="suppressor",
                error_V=error_V,
            )

        if cfg.mode == ACCMode.PID:
            pid_u, e_ext, v_ret = self._compute_pid(t, error_V)
            return ACCAction(
                flood_on=False,
                E_ext_V_nm=e_ext,
                V_ret_V=v_ret,
                phase_name="pid_control",
                pid_output_V=pid_u,
                error_V=error_V,
            )

        # HYBRID: pre-scan / threshold flood gun + closed-loop PID bias
        flood_on, species, cur_pA, energy_eV, flood_phase = self._evaluate_flood(t, v_surf)
        pid_u, e_ext, v_ret = self._compute_pid(t, error_V)
        if flood_on:
            e_ext = cfg.flood_suppress_E_ext_V_nm
        return ACCAction(
            flood_on=flood_on,
            E_ext_V_nm=e_ext,
            V_ret_V=v_ret,
            flood_species=species,
            flood_current_pA=cur_pA,
            flood_energy_eV=energy_eV,
            phase_name=f"hybrid_{flood_phase}",
            pid_output_V=pid_u,
            error_V=error_V,
        )

    @staticmethod
    def apply_to_field(action: ACCAction, em_field: CompositeEMField) -> None:
        """Apply ACCAction extractor and retarding settings to matching components in ``em_field``."""
        for comp in em_field.components:
            if isinstance(comp, ExtractorField):
                comp.set_extractor_strength(action.E_ext_V_nm)
            elif isinstance(comp, RetardingField) and getattr(comp, "name", "") != "specimen_bias":
                comp.set_retarding_voltage(action.V_ret_V)
