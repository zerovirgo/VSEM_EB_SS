"""Relativistic Lorentz equation pushers (Symplectic Boris & Adaptive RK45 Dormand-Prince).

Global unit system:
- Position: nm
- Velocity: nm/ns (== m/s)
- Relativistic proper velocity u = gamma * v: nm/ns
- Energy: eV
- Time: ns
- Electric field E: V/nm
- Magnetic field B: T
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike

from vsem_eb_ss.core.constants import (
    C_NM_NS,
    E_OVER_ME_NM_NS2_PER_V_NM,
    E_OVER_ME_RAD_NS_PER_T,
    M_E_EV_C2,
)

_INV_C2: float = 1.0 / (C_NM_NS * C_NM_NS)

# Dormand-Prince 5(4) Butcher tableau coefficients
_DP_C2 = 1.0 / 5.0
_DP_C3 = 3.0 / 10.0
_DP_C4 = 4.0 / 5.0
_DP_C5 = 8.0 / 9.0

_DP_A21 = 1.0 / 5.0
_DP_A31 = 3.0 / 40.0
_DP_A32 = 9.0 / 40.0
_DP_A41 = 44.0 / 45.0
_DP_A42 = -56.0 / 15.0
_DP_A43 = 32.0 / 9.0
_DP_A51 = 19372.0 / 6561.0
_DP_A52 = -25360.0 / 2187.0
_DP_A53 = 64448.0 / 6561.0
_DP_A54 = -212.0 / 729.0
_DP_A61 = 9017.0 / 3168.0
_DP_A62 = -355.0 / 33.0
_DP_A63 = 46732.0 / 5247.0
_DP_A64 = 49.0 / 176.0
_DP_A65 = -5103.0 / 18656.0

# 5th-order solution weights
_DP_B1 = 35.0 / 384.0
_DP_B3 = 500.0 / 1113.0
_DP_B4 = 125.0 / 192.0
_DP_B5 = -2187.0 / 6784.0
_DP_B6 = 11.0 / 84.0

# 5th - 4th order error weights
_DP_E1 = 71.0 / 57600.0
_DP_E3 = -71.0 / 16695.0
_DP_E4 = 71.0 / 1920.0
_DP_E5 = -17253.0 / 339200.0
_DP_E6 = 22.0 / 525.0
_DP_E7 = -1.0 / 40.0


class EMFieldEvaluator(Protocol):
    """Protocol for any 3D EM field evaluator compatible with LorentzPusher."""

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class TrajectoryResult:
    """Recorded charged-particle trajectory from ``LorentzPusher.push_trajectory``."""

    pos_nm: np.ndarray  # float64[N, 3]
    vel_nm_ns: np.ndarray  # float64[N, 3]
    energy_eV: np.ndarray  # float64[N]
    time_ns: np.ndarray  # float64[N]
    stopped_reason: str


def _u_to_gamma(u: np.ndarray) -> float:
    return math.sqrt(1.0 + float(np.dot(u, u)) * _INV_C2)


def _u_to_energy_eV(u: np.ndarray, mass_me: float = 1.0) -> float:
    """Cancellation-free relativistic kinetic energy E_k = (u^2 / c^2) / (1 + gamma) * m c^2."""
    u2_c2 = float(np.dot(u, u)) * _INV_C2
    gamma = math.sqrt(1.0 + u2_c2)
    return (u2_c2 / (1.0 + gamma)) * (mass_me * M_E_EV_C2)


def _vel_energy_to_u(
    vel_nm_ns: np.ndarray,
    energy_eV: float,
    mass_me: float = 1.0,
) -> np.ndarray:
    """Convert (vel_nm_ns, energy_eV) to self-consistent proper velocity u = gamma * v."""
    v2 = float(np.dot(vel_nm_ns, vel_nm_ns))
    if v2 == 0.0:
        return np.zeros(3, dtype=np.float64)
    beta2 = v2 * _INV_C2
    if beta2 < 1.0:
        gamma_v = 1.0 / math.sqrt(1.0 - beta2)
        return gamma_v * vel_nm_ns
    # Fallback if caller supplied an unphysical |v| >= c: scale unit direction using energy_eV
    e_k = max(float(energy_eV), 0.0)
    mc2 = mass_me * M_E_EV_C2
    u_mag = C_NM_NS * math.sqrt(e_k * (e_k + 2.0 * mc2)) / mc2
    return (u_mag / math.sqrt(v2)) * vel_nm_ns


def boris_step_arrays(
    pos_nm: np.ndarray,
    u_nm_ns: np.ndarray,
    E_V_nm: np.ndarray,
    B_T: np.ndarray,
    dt_ns: float,
    charge_e: float = -1.0,
    mass_me: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure vectorized relativistic Boris step (Drift-Kick-Drift) for arrays of shape (N, 3) or (3,).

    Parameters
    ----------
    pos_nm:
        Initial positions, shape ``(3,)`` or ``(N, 3)``.
    u_nm_ns:
        Initial relativistic proper velocities ``u = gamma * v`` in ``nm/ns``, matching ``pos_nm``.
    E_V_nm:
        Electric field at midpoint in ``V/nm``, matching ``pos_nm``.
    B_T:
        Magnetic field at midpoint in ``T``, matching ``pos_nm``.
    dt_ns:
        Time step in ``ns``.
    charge_e:
        Particle charge in units of elementary charge ``e`` (``-1.0`` for electron).
    mass_me:
        Particle mass in units of electron rest mass ``m_e`` (``1.0`` for electron).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(new_pos_nm, new_u_nm_ns, new_vel_nm_ns, new_energy_eV)``.
    """
    pos_arr = np.asarray(pos_nm, dtype=np.float64)
    u_arr = np.asarray(u_nm_ns, dtype=np.float64)
    e_arr = np.asarray(E_V_nm, dtype=np.float64)
    b_arr = np.asarray(B_T, dtype=np.float64)

    if not math.isfinite(mass_me) or mass_me <= 0.0:
        raise ValueError(f"mass_me must be finite and > 0, got {mass_me}")
    if not math.isfinite(charge_e):
        raise ValueError(f"charge_e must be finite, got {charge_e}")
    if not math.isfinite(dt_ns):
        raise ValueError(f"dt_ns must be finite, got {dt_ns}")
    if not (
        np.all(np.isfinite(pos_arr))
        and np.all(np.isfinite(u_arr))
        and np.all(np.isfinite(e_arr))
        and np.all(np.isfinite(b_arr))
    ):
        raise ValueError("pos_nm, u_nm_ns, E_V_nm, and B_T must contain only finite values")

    is_single = pos_arr.ndim == 1
    if is_single:
        pos_arr = pos_arr[np.newaxis, :]
        u_arr = u_arr[np.newaxis, :]
        e_arr = e_arr[np.newaxis, :]
        b_arr = b_arr[np.newaxis, :]

    q_over_m = float(charge_e) / float(mass_me)
    half_dt = 0.5 * float(dt_ns)

    # First half drift using initial velocity v_n = u_n / gamma_n
    u2_n = np.sum(u_arr * u_arr, axis=1, keepdims=True)
    gamma_n = np.sqrt(1.0 + u2_n * _INV_C2)
    v_n = u_arr / gamma_n
    x_half = pos_arr + half_dt * v_n

    # Half electric kick
    e_kick = (q_over_m * half_dt * E_OVER_ME_NM_NS2_PER_V_NM) * e_arr
    u_minus = u_arr + e_kick

    # Relativistic magnetic rotation (preserves |u| to machine precision)
    u2_minus = np.sum(u_minus * u_minus, axis=1, keepdims=True)
    gamma_minus = np.sqrt(1.0 + u2_minus * _INV_C2)
    t_vec = (q_over_m * half_dt * E_OVER_ME_RAD_NS_PER_T / gamma_minus) * b_arr
    t2 = np.sum(t_vec * t_vec, axis=1, keepdims=True)
    s_vec = (2.0 / (1.0 + t2)) * t_vec

    u_prime = u_minus + np.cross(u_minus, t_vec)
    u_plus = u_minus + np.cross(u_prime, s_vec)

    # Second half electric kick
    u_new = u_plus + e_kick

    # Updated gamma, velocity, energy, and second half drift
    u2_c2_new = np.sum(u_new * u_new, axis=1, keepdims=True) * _INV_C2
    gamma_new = np.sqrt(1.0 + u2_c2_new)
    v_new = u_new / gamma_new
    x_new = x_half + half_dt * v_new
    energy_new = (u2_c2_new[:, 0] / (1.0 + gamma_new[:, 0])) * (float(mass_me) * M_E_EV_C2)

    if is_single:
        return x_new[0], u_new[0], v_new[0], np.asarray(energy_new[0], dtype=np.float64)
    return x_new, u_new, v_new, energy_new


class LorentzPusher:
    """Relativistic charged-particle pusher supporting Boris and adaptive RK45 methods."""

    def __init__(
        self,
        method: Literal["boris", "rk45"] = "boris",
        charge_e: float = -1.0,
        mass_me: float = 1.0,
        rtol: float = 1.0e-6,
        atol_pos_nm: float = 1.0e-4,
        atol_vel_nm_ns: float = 1.0e-2,
        dt_min_ns: float = 1.0e-9,
        dt_max_ns: float = 1.0,
        max_substeps: int = 10000,
    ) -> None:
        if method not in ("boris", "rk45"):
            raise ValueError(f"method must be 'boris' or 'rk45', got {method!r}")
        if not math.isfinite(charge_e):
            raise ValueError(f"charge_e must be finite, got {charge_e}")
        if not math.isfinite(mass_me) or mass_me <= 0.0:
            raise ValueError(f"mass_me must be finite and > 0, got {mass_me}")
        if not math.isfinite(rtol) or rtol <= 0.0:
            raise ValueError(f"rtol must be finite and > 0, got {rtol}")
        if not math.isfinite(atol_pos_nm) or atol_pos_nm <= 0.0:
            raise ValueError(f"atol_pos_nm must be finite and > 0, got {atol_pos_nm}")
        if not math.isfinite(atol_vel_nm_ns) or atol_vel_nm_ns <= 0.0:
            raise ValueError(f"atol_vel_nm_ns must be finite and > 0, got {atol_vel_nm_ns}")
        if (
            not math.isfinite(dt_min_ns)
            or not math.isfinite(dt_max_ns)
            or dt_min_ns <= 0.0
            or dt_max_ns < dt_min_ns
        ):
            raise ValueError(f"Invalid dt bounds: dt_min_ns={dt_min_ns}, dt_max_ns={dt_max_ns}")
        if max_substeps < 1:
            raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")

        self.method: Literal["boris", "rk45"] = method
        self.charge_e = float(charge_e)
        self.mass_me = float(mass_me)
        self.rtol = float(rtol)
        self.atol_pos_nm = float(atol_pos_nm)
        self.atol_vel_nm_ns = float(atol_vel_nm_ns)
        self.dt_min_ns = float(dt_min_ns)
        self.dt_max_ns = float(dt_max_ns)
        self.max_substeps = int(max_substeps)

        self._q_over_m = self.charge_e / self.mass_me
        self._alpha_E = self._q_over_m * E_OVER_ME_NM_NS2_PER_V_NM
        self._alpha_B = self._q_over_m * E_OVER_ME_RAD_NS_PER_T

    def estimate_dt_ns(
        self,
        pos_nm: ArrayLike,
        vel_nm_ns: ArrayLike,
        energy_eV: float,
        em_field: EMFieldEvaluator,
        time_ns: float = 0.0,
        max_step_nm: float = 10.0,
    ) -> float:
        """Compute particle-adaptive time step resolving cyclotron motion, E-field turnaround, and step size."""
        p = np.asarray(pos_nm, dtype=np.float64)
        v = np.asarray(vel_nm_ns, dtype=np.float64)
        e_vec, b_vec = em_field.evaluate(p, time_ns=time_ns)
        e_mag = float(np.linalg.norm(e_vec))
        b_mag = float(np.linalg.norm(b_vec))
        v_mag = float(np.linalg.norm(v))
        gamma = 1.0 + max(float(energy_eV), 0.0) / (self.mass_me * M_E_EV_C2)

        dt = self.dt_max_ns

        # 1. Spatial step constraint
        if v_mag > 1.0e-12 and max_step_nm > 0.0:
            dt = min(dt, max_step_nm / v_mag)

        # 2. Cyclotron gyration constraint (~63 steps per gyro-period: omega_c * dt <= 0.1 rad)
        if b_mag > 0.0:
            omega_c = abs(self._alpha_B) * b_mag / gamma
            if omega_c > 0.0:
                dt = min(dt, 0.1 / omega_c)

        # 3. Electric acceleration / retarding turnaround constraint
        if e_mag > 0.0:
            a_e = abs(self._alpha_E) * e_mag / gamma
            if a_e > 0.0:
                if max_step_nm > 0.0:
                    dt = min(dt, math.sqrt(2.0 * max_step_nm / a_e))
                if v_mag > 1.0e-12:
                    dt = min(dt, 0.05 * v_mag / a_e)

        return float(max(self.dt_min_ns, min(self.dt_max_ns, dt)))

    def _boris_single_step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        em_field: EMFieldEvaluator,
        dt_ns: float,
        time_ns: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        half_dt = 0.5 * dt_ns
        gamma_n = _u_to_gamma(u)
        x_half = x + half_dt * (u / gamma_n)
        e_vec, b_vec = em_field.evaluate(x_half, time_ns=time_ns + half_dt)

        e_kick = (half_dt * self._alpha_E) * e_vec
        u_minus = u + e_kick

        gamma_minus = _u_to_gamma(u_minus)
        t_vec = (half_dt * self._alpha_B / gamma_minus) * b_vec
        t2 = float(np.dot(t_vec, t_vec))
        s_vec = (2.0 / (1.0 + t2)) * t_vec

        u_prime = u_minus + np.cross(u_minus, t_vec)
        u_plus = u_minus + np.cross(u_prime, s_vec)

        u_new = u_plus + e_kick
        gamma_new = _u_to_gamma(u_new)
        x_new = x_half + half_dt * (u_new / gamma_new)
        return x_new, u_new

    def _rhs_xu(
        self,
        x: np.ndarray,
        u: np.ndarray,
        em_field: EMFieldEvaluator,
        t_ns: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        gamma = _u_to_gamma(u)
        v = u / gamma
        e_vec, b_vec = em_field.evaluate(x, time_ns=t_ns)
        du_dt = self._alpha_E * e_vec + self._alpha_B * np.cross(v, b_vec)
        return v, du_dt

    def _rk45_advance(
        self,
        x0: np.ndarray,
        u0: np.ndarray,
        em_field: EMFieldEvaluator,
        dt_total_ns: float,
        time_ns: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate from time_ns to time_ns + dt_total_ns using adaptive Dormand-Prince 5(4)."""
        t = float(time_ns)
        t_end = t + float(dt_total_ns)
        if dt_total_ns == 0.0:
            return x0.copy(), u0.copy()

        sign = 1.0 if dt_total_ns > 0.0 else -1.0
        h = sign * min(abs(dt_total_ns), self.dt_max_ns)
        x = x0.copy()
        u = u0.copy()

        k1_x, k1_u = self._rhs_xu(x, u, em_field, t)

        for _ in range(self.max_substeps):
            rem = t_end - t
            if sign * rem <= 0.0:
                break
            if abs(h) > abs(rem):
                h = rem

            x2 = x + h * _DP_A21 * k1_x
            u2 = u + h * _DP_A21 * k1_u
            k2_x, k2_u = self._rhs_xu(x2, u2, em_field, t + _DP_C2 * h)

            x3 = x + h * (_DP_A31 * k1_x + _DP_A32 * k2_x)
            u3 = u + h * (_DP_A31 * k1_u + _DP_A32 * k2_u)
            k3_x, k3_u = self._rhs_xu(x3, u3, em_field, t + _DP_C3 * h)

            x4 = x + h * (_DP_A41 * k1_x + _DP_A42 * k2_x + _DP_A43 * k3_x)
            u4 = u + h * (_DP_A41 * k1_u + _DP_A42 * k2_u + _DP_A43 * k3_u)
            k4_x, k4_u = self._rhs_xu(x4, u4, em_field, t + _DP_C4 * h)

            x5 = x + h * (_DP_A51 * k1_x + _DP_A52 * k2_x + _DP_A53 * k3_x + _DP_A54 * k4_x)
            u5 = u + h * (_DP_A51 * k1_u + _DP_A52 * k2_u + _DP_A53 * k3_u + _DP_A54 * k4_u)
            k5_x, k5_u = self._rhs_xu(x5, u5, em_field, t + _DP_C5 * h)

            x6 = x + h * (
                _DP_A61 * k1_x + _DP_A62 * k2_x + _DP_A63 * k3_x + _DP_A64 * k4_x + _DP_A65 * k5_x
            )
            u6 = u + h * (
                _DP_A61 * k1_u + _DP_A62 * k2_u + _DP_A63 * k3_u + _DP_A64 * k4_u + _DP_A65 * k5_u
            )
            k6_x, k6_u = self._rhs_xu(x6, u6, em_field, t + h)

            x_new = x + h * (_DP_B1 * k1_x + _DP_B3 * k3_x + _DP_B4 * k4_x + _DP_B5 * k5_x + _DP_B6 * k6_x)
            u_new = u + h * (_DP_B1 * k1_u + _DP_B3 * k3_u + _DP_B4 * k4_u + _DP_B5 * k5_u + _DP_B6 * k6_u)
            k7_x, k7_u = self._rhs_xu(x_new, u_new, em_field, t + h)

            err_x = h * (
                _DP_E1 * k1_x + _DP_E3 * k3_x + _DP_E4 * k4_x + _DP_E5 * k5_x + _DP_E6 * k6_x + _DP_E7 * k7_x
            )
            err_u = h * (
                _DP_E1 * k1_u + _DP_E3 * k3_u + _DP_E4 * k4_u + _DP_E5 * k5_u + _DP_E6 * k6_u + _DP_E7 * k7_u
            )

            scale_x = self.atol_pos_nm + self.rtol * np.maximum(np.abs(x), np.abs(x_new))
            scale_u = self.atol_vel_nm_ns + self.rtol * np.maximum(np.abs(u), np.abs(u_new))
            err_norm = math.sqrt(
                (float(np.sum((err_x / scale_x) ** 2)) + float(np.sum((err_u / scale_u) ** 2))) / 6.0
            )

            if err_norm <= 1.0 or abs(h) <= self.dt_min_ns:
                t += h
                x = x_new
                u = u_new
                k1_x, k1_u = k7_x, k7_u
                if err_norm == 0.0:
                    factor = 5.0
                else:
                    factor = min(5.0, max(0.2, 0.9 * (err_norm ** -0.2)))
                h = sign * min(self.dt_max_ns, max(self.dt_min_ns, abs(h) * factor))
            else:
                factor = max(0.1, 0.9 * (err_norm ** -0.25))
                h = sign * max(self.dt_min_ns, abs(h) * factor)

        rem = t_end - t
        if sign * rem > max(self.dt_min_ns, 1.0e-12 * abs(dt_total_ns)):
            raise RuntimeError(
                f"RK45 exhausted max_substeps={self.max_substeps} with {rem:.6g} ns remaining"
            )
        return x, u

    def step(
        self,
        pos_nm: ArrayLike,
        vel_nm_ns: ArrayLike,
        energy_eV: float,
        em_field: EMFieldEvaluator,
        dt_ns: float,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Advance particle state by ``dt_ns`` and return ``(new_pos_nm, new_vel_nm_ns, new_energy_eV)``."""
        x = np.asarray(pos_nm, dtype=np.float64)
        v = np.asarray(vel_nm_ns, dtype=np.float64)
        if x.shape != (3,) or v.shape != (3,):
            raise ValueError(f"pos_nm and vel_nm_ns must have shape (3,), got {x.shape}, {v.shape}")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(v))):
            raise ValueError("pos_nm and vel_nm_ns must contain only finite values")

        e_in = float(energy_eV)
        dt = float(dt_ns)
        t0 = float(time_ns)
        if not math.isfinite(e_in) or e_in < 0.0:
            raise ValueError(f"energy_eV must be finite and >= 0, got {energy_eV}")
        if not math.isfinite(dt):
            raise ValueError(f"dt_ns must be finite, got {dt_ns}")
        if not math.isfinite(t0):
            raise ValueError(f"time_ns must be finite, got {time_ns}")

        u = _vel_energy_to_u(v, energy_eV=e_in, mass_me=self.mass_me)

        if self.method == "boris":
            x_new, u_new = self._boris_single_step(x, u, em_field, dt, t0)
        else:
            x_new, u_new = self._rk45_advance(x, u, em_field, dt, t0)

        gamma_new = _u_to_gamma(u_new)
        v_new = u_new / gamma_new
        e_new = _u_to_energy_eV(u_new, mass_me=self.mass_me)
        return x_new, v_new, float(e_new)

    def push_trajectory(
        self,
        pos_nm: ArrayLike,
        vel_nm_ns: ArrayLike,
        energy_eV: float,
        em_field: EMFieldEvaluator,
        t_max_ns: float,
        dt_ns: float | None = None,
        time_ns: float = 0.0,
        max_steps: int = 10000,
        max_step_nm: float = 10.0,
        stop_fn: Callable[[np.ndarray, np.ndarray, float, float], bool] | None = None,
    ) -> TrajectoryResult:
        """Integrate a particle trajectory up to ``t_max_ns`` or until ``stop_fn`` returns True."""
        if not math.isfinite(t_max_ns) or t_max_ns < 0.0:
            raise ValueError(f"t_max_ns must be finite and >= 0, got {t_max_ns}")
        if not math.isfinite(time_ns):
            raise ValueError(f"time_ns must be finite, got {time_ns}")
        if not math.isfinite(energy_eV) or energy_eV < 0.0:
            raise ValueError(f"energy_eV must be finite and >= 0, got {energy_eV}")
        if not math.isfinite(max_step_nm) or max_step_nm <= 0.0:
            raise ValueError(f"max_step_nm must be finite and > 0, got {max_step_nm}")
        if dt_ns is not None and (not math.isfinite(dt_ns) or dt_ns <= 0.0):
            raise ValueError(f"dt_ns must be finite and > 0 when specified, got {dt_ns}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        x = np.asarray(pos_nm, dtype=np.float64).copy()
        v = np.asarray(vel_nm_ns, dtype=np.float64).copy()
        if x.shape != (3,) or v.shape != (3,):
            raise ValueError(f"pos_nm and vel_nm_ns must have shape (3,), got {x.shape}, {v.shape}")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(v))):
            raise ValueError("pos_nm and vel_nm_ns must contain only finite values")

        u0 = _vel_energy_to_u(v, energy_eV=float(energy_eV), mass_me=self.mass_me)
        e = _u_to_energy_eV(u0, mass_me=self.mass_me)
        v = u0 / _u_to_gamma(u0)
        t = float(time_ns)
        t_end = t + float(t_max_ns)

        pos_hist = [x.copy()]
        vel_hist = [v.copy()]
        e_hist = [float(e)]
        t_hist = [t]
        reason = "t_max_reached"

        for _ in range(max_steps):
            if t >= t_end - 1.0e-15:
                reason = "t_max_reached"
                break
            if stop_fn is not None and stop_fn(x, v, e, t):
                reason = "stop_condition"
                break
            step_dt = (
                float(dt_ns)
                if dt_ns is not None
                else self.estimate_dt_ns(x, v, e, em_field, time_ns=t, max_step_nm=max_step_nm)
            )
            step_dt = min(step_dt, t_end - t)
            if step_dt <= 0.0:
                reason = "t_max_reached"
                break
            x, v, e = self.step(x, v, e, em_field, dt_ns=step_dt, time_ns=t)
            t += step_dt
            pos_hist.append(x.copy())
            vel_hist.append(v.copy())
            e_hist.append(float(e))
            t_hist.append(t)
            if stop_fn is not None and stop_fn(x, v, e, t):
                reason = "stop_condition"
                break
        else:
            if t < t_end - 1.0e-15:
                reason = "max_steps_reached"

        return TrajectoryResult(
            pos_nm=np.asarray(pos_hist, dtype=np.float64),
            vel_nm_ns=np.asarray(vel_hist, dtype=np.float64),
            energy_eV=np.asarray(e_hist, dtype=np.float64),
            time_ns=np.asarray(t_hist, dtype=np.float64),
            stopped_reason=reason,
        )
