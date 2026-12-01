"""3D electromagnetic field components and superposition for SEM/EBI column & chamber.

Global unit system:
- Position: nm
- Time: ns
- Electric field E: V/nm  (1 V/nm == 1e9 V/m)
- Magnetic field B: T
- Potential: V
- Coordinate convention: z = 0.0 nm is nominal wafer top surface; +z is upward into vacuum.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from vsem_eb_ss.core.constants import (
    V_PER_NM_TO_V_M,
    energy_to_speed_nm_ns,
    speed_nm_ns_to_energy_eV,
)


def _as_pos3(pos_nm: ArrayLike) -> np.ndarray:
    arr = np.asarray(pos_nm, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"pos_nm must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"pos_nm must contain only finite values, got {arr}")
    return arr


def _as_pos_batch(pos_nm: ArrayLike) -> np.ndarray:
    arr = np.asarray(pos_nm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"pos_nm batch must have shape (N, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("pos_nm batch must contain only finite values")
    return arr


def _smooth_box_mask_1d(
    coord: np.ndarray,
    c_min: float,
    c_max: float,
    edge_width_nm: float,
) -> np.ndarray:
    """Return smooth [0, 1] mask for coord in [c_min, c_max] using optional tanh taper."""
    if edge_width_nm <= 0.0:
        return ((coord >= c_min) & (coord <= c_max)).astype(np.float64)
    inv_w = 1.0 / edge_width_nm
    low = 0.5 * (1.0 + np.tanh((coord - c_min) * inv_w))
    high = 0.5 * (1.0 + np.tanh((c_max - coord) * inv_w))
    return low * high


def _smooth_radial_mask(
    r: np.ndarray,
    r_max: float,
    edge_width_nm: float,
) -> np.ndarray:
    """Return smooth [0, 1] mask for radius r <= r_max."""
    if not math.isfinite(r_max):
        return np.ones_like(r, dtype=np.float64)
    if edge_width_nm <= 0.0:
        return (r <= r_max).astype(np.float64)
    return 0.5 * (1.0 + np.tanh((r_max - r) / edge_width_nm))


class EMFieldComponent(ABC):
    """Abstract base class for an individual 3D electromagnetic field component."""

    def __init__(self, name: str, enabled: bool = True) -> None:
        self.name = str(name)
        self.enabled = bool(enabled)

    @abstractmethod
    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate (E_V_nm[3], B_T[3]) at a single 3D point."""

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized evaluation returning (E_V_nm[N, 3], B_T[N, 3])."""
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e_out = np.zeros((n, 3), dtype=np.float64)
        b_out = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return e_out, b_out
        for i in range(n):
            e_i, b_i = self.evaluate(pts[i], time_ns=time_ns)
            e_out[i] = e_i
            b_out[i] = b_i
        return e_out, b_out


class ExtractorField(EMFieldComponent):
    """Uniform extraction electric field in a cylindrical/slab region.

    Sign convention:
        ``E_ext_V_nm > 0`` produces ``E_z = -E_ext_V_nm`` so that an electron
        (charge ``-e``) feels an upward extraction force ``F_z = (-e) E_z = +e E_ext_V_nm > 0``.
    """

    def __init__(
        self,
        E_ext_V_nm: float = 0.0,
        z_min_nm: float = 0.0,
        z_max_nm: float = 1.0e6,
        r_max_nm: float = math.inf,
        center_xy_nm: tuple[float, float] = (0.0, 0.0),
        edge_width_nm: float = 0.0,
        E_vec_V_nm: ArrayLike | None = None,
        name: str = "extractor",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        zmin = float(z_min_nm)
        zmax = float(z_max_nm)
        rmax = float(r_max_nm)
        ew = float(edge_width_nm)
        cx, cy = float(center_xy_nm[0]), float(center_xy_nm[1])
        if not (math.isfinite(zmin) and math.isfinite(zmax)) or zmax < zmin:
            raise ValueError(f"z_min_nm ({z_min_nm}) and z_max_nm ({z_max_nm}) must be finite with z_max_nm >= z_min_nm")
        if math.isnan(rmax) or rmax <= 0.0:
            raise ValueError(f"r_max_nm must be > 0 and not NaN, got {r_max_nm}")
        if not math.isfinite(ew) or ew < 0.0:
            raise ValueError(f"edge_width_nm must be finite and >= 0, got {edge_width_nm}")
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"center_xy_nm entries must be finite, got {center_xy_nm!r}")

        self.z_min_nm = zmin
        self.z_max_nm = zmax
        self.r_max_nm = rmax
        self.center_xy_nm = (cx, cy)
        self.edge_width_nm = ew

        if E_vec_V_nm is not None:
            vec = _as_pos3(E_vec_V_nm)
            self._E_vec = vec.copy()
            self.E_ext_V_nm = float(-vec[2])
        else:
            e_ext = float(E_ext_V_nm)
            if not math.isfinite(e_ext):
                raise ValueError(f"E_ext_V_nm must be finite, got {E_ext_V_nm}")
            self.E_ext_V_nm = e_ext
            self._E_vec = np.array([0.0, 0.0, -self.E_ext_V_nm], dtype=np.float64)

    @classmethod
    def from_bias(
        cls,
        V_ext_V: float,
        gap_nm: float,
        z_min_nm: float = 0.0,
        r_max_nm: float = math.inf,
        edge_width_nm: float = 0.0,
        name: str = "extractor",
    ) -> ExtractorField:
        """Create an ExtractorField from positive extractor voltage V_ext_V across gap_nm."""
        v_ext = float(V_ext_V)
        gap = float(gap_nm)
        if not math.isfinite(v_ext):
            raise ValueError(f"V_ext_V must be finite, got {V_ext_V}")
        if not math.isfinite(gap) or gap <= 0.0:
            raise ValueError(f"gap_nm must be finite and > 0, got {gap_nm}")
        e_ext = v_ext / gap
        return cls(
            E_ext_V_nm=e_ext,
            z_min_nm=z_min_nm,
            z_max_nm=float(z_min_nm) + gap,
            r_max_nm=r_max_nm,
            edge_width_nm=edge_width_nm,
            name=name,
        )

    def set_extractor_strength(self, E_ext_V_nm: float) -> None:
        """Update extraction field strength (positive = upward electron extraction)."""
        e_ext = float(E_ext_V_nm)
        if not math.isfinite(e_ext):
            raise ValueError(f"E_ext_V_nm must be finite, got {E_ext_V_nm}")
        self.E_ext_V_nm = e_ext
        self._E_vec = np.array([0.0, 0.0, -self.E_ext_V_nm], dtype=np.float64)

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        p = _as_pos3(pos_nm)
        b = np.zeros(3, dtype=np.float64)
        if not self.enabled:
            return np.zeros(3, dtype=np.float64), b
        dx = p[0] - self.center_xy_nm[0]
        dy = p[1] - self.center_xy_nm[1]
        r = math.hypot(dx, dy)
        mz = float(_smooth_box_mask_1d(np.array([p[2]]), self.z_min_nm, self.z_max_nm, self.edge_width_nm)[0])
        mr = float(_smooth_radial_mask(np.array([r]), self.r_max_nm, self.edge_width_nm)[0])
        return self._E_vec * (mz * mr), b

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        b = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return np.zeros((n, 3), dtype=np.float64), b
        dx = pts[:, 0] - self.center_xy_nm[0]
        dy = pts[:, 1] - self.center_xy_nm[1]
        r = np.hypot(dx, dy)
        mz = _smooth_box_mask_1d(pts[:, 2], self.z_min_nm, self.z_max_nm, self.edge_width_nm)
        mr = _smooth_radial_mask(r, self.r_max_nm, self.edge_width_nm)
        mask = (mz * mr)[:, np.newaxis]
        return mask * self._E_vec[np.newaxis, :], b


class RetardingField(EMFieldComponent):
    """Planar retarding-field / deceleration stage between z_min_nm and z_max_nm.

    Potential varies linearly from ``V_bottom_V`` at ``z_min_nm`` to ``V_top_V`` at ``z_max_nm``,
    giving ``E_z = -(V_top_V - V_bottom_V) / (z_max_nm - z_min_nm)``.
    For electron deceleration/mirroring when moving along +z, set ``V_top_V < V_bottom_V``
    (e.g., ``V_bottom_V = 0``, ``V_top_V = -50 V`` -> ``E_z > 0`` -> ``F_z = -e E_z < 0``).
    """

    def __init__(
        self,
        z_min_nm: float,
        z_max_nm: float,
        V_bottom_V: float = 0.0,
        V_top_V: float = 0.0,
        r_max_nm: float = math.inf,
        center_xy_nm: tuple[float, float] = (0.0, 0.0),
        edge_width_nm: float = 0.0,
        name: str = "retarding",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        zmin = float(z_min_nm)
        zmax = float(z_max_nm)
        v_bot = float(V_bottom_V)
        v_top = float(V_top_V)
        rmax = float(r_max_nm)
        ew = float(edge_width_nm)
        cx, cy = float(center_xy_nm[0]), float(center_xy_nm[1])
        if not (math.isfinite(zmin) and math.isfinite(zmax)) or zmax <= zmin:
            raise ValueError(f"z_min_nm ({z_min_nm}) and z_max_nm ({z_max_nm}) must be finite with z_max_nm > z_min_nm")
        if not math.isfinite(v_bot):
            raise ValueError(f"V_bottom_V must be finite, got {V_bottom_V}")
        if not math.isfinite(v_top):
            raise ValueError(f"V_top_V must be finite, got {V_top_V}")
        if math.isnan(rmax) or rmax <= 0.0:
            raise ValueError(f"r_max_nm must be > 0 and not NaN, got {r_max_nm}")
        if not math.isfinite(ew) or ew < 0.0:
            raise ValueError(f"edge_width_nm must be finite and >= 0, got {edge_width_nm}")
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"center_xy_nm entries must be finite, got {center_xy_nm!r}")

        self.z_min_nm = zmin
        self.z_max_nm = zmax
        self.V_bottom_V = v_bot
        self.V_top_V = v_top
        self.r_max_nm = rmax
        self.center_xy_nm = (cx, cy)
        self.edge_width_nm = ew

    @property
    def E_z_V_nm(self) -> float:
        return -(self.V_top_V - self.V_bottom_V) / (self.z_max_nm - self.z_min_nm)

    def set_retarding_voltage(self, V_ret_V: float) -> None:
        """Set the top-plane retarding potential (V_top_V = V_ret_V)."""
        v_ret = float(V_ret_V)
        if not math.isfinite(v_ret):
            raise ValueError(f"V_ret_V must be finite, got {V_ret_V}")
        self.V_top_V = v_ret

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        p = _as_pos3(pos_nm)
        b = np.zeros(3, dtype=np.float64)
        if not self.enabled:
            return np.zeros(3, dtype=np.float64), b
        dx = p[0] - self.center_xy_nm[0]
        dy = p[1] - self.center_xy_nm[1]
        r = math.hypot(dx, dy)
        mz = float(_smooth_box_mask_1d(np.array([p[2]]), self.z_min_nm, self.z_max_nm, self.edge_width_nm)[0])
        mr = float(_smooth_radial_mask(np.array([r]), self.r_max_nm, self.edge_width_nm)[0])
        return np.array([0.0, 0.0, self.E_z_V_nm * mz * mr], dtype=np.float64), b

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        b = np.zeros((n, 3), dtype=np.float64)
        e = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return e, b
        dx = pts[:, 0] - self.center_xy_nm[0]
        dy = pts[:, 1] - self.center_xy_nm[1]
        r = np.hypot(dx, dy)
        mz = _smooth_box_mask_1d(pts[:, 2], self.z_min_nm, self.z_max_nm, self.edge_width_nm)
        mr = _smooth_radial_mask(r, self.r_max_nm, self.edge_width_nm)
        e[:, 2] = self.E_z_V_nm * mz * mr
        return e, b


class MagneticImmersionLens(EMFieldComponent):
    """Axisymmetric magnetic immersion lens with paraxial divergence-free radial field.

    Profiles along z (with ``zeta = (z - z0_nm) / a_nm``):
    - ``"glaser"``:   ``B_z = B0 / (1 + zeta^2)``
    - ``"gaussian"``: ``B_z = B0 * exp(-0.5 * zeta^2)``
    - ``"uniform"``:  ``B_z = B0``

    Off-axis radial field ``B_x = -0.5 * (x - x0) * dBz/dz``, ``B_y = -0.5 * (y - y0) * dBz/dz``
    satisfies ``div(B) = dBx/dx + dBy/dy + dBz/dz = 0`` identically everywhere.
    """

    def __init__(
        self,
        B0_T: float = 0.1,
        a_nm: float = 1.0e5,
        z0_nm: float = 0.0,
        x0_nm: float = 0.0,
        y0_nm: float = 0.0,
        profile: Literal["glaser", "gaussian", "uniform"] = "glaser",
        name: str = "immersion_lens",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        if profile not in ("glaser", "gaussian", "uniform"):
            raise ValueError(f"Unknown lens profile: {profile!r}")
        b0 = float(B0_T)
        a_val = float(a_nm)
        z0 = float(z0_nm)
        x0 = float(x0_nm)
        y0 = float(y0_nm)
        if not math.isfinite(b0):
            raise ValueError(f"B0_T must be finite, got {B0_T}")
        if not math.isfinite(a_val) or (profile != "uniform" and a_val <= 0.0):
            raise ValueError(f"a_nm must be finite and > 0 for profile={profile!r}, got {a_nm}")
        if not (math.isfinite(z0) and math.isfinite(x0) and math.isfinite(y0)):
            raise ValueError(f"Lens center (x0_nm, y0_nm, z0_nm) must be finite, got ({x0_nm}, {y0_nm}, {z0_nm})")

        self.B0_T = b0
        self.a_nm = a_val
        self.z0_nm = z0
        self.x0_nm = x0
        self.y0_nm = y0
        self.profile: Literal["glaser", "gaussian", "uniform"] = profile

    def _bz_and_deriv(self, z_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.profile == "uniform":
            bz = np.full_like(z_nm, self.B0_T, dtype=np.float64)
            dbz = np.zeros_like(z_nm, dtype=np.float64)
            return bz, dbz
        zeta = (z_nm - self.z0_nm) / self.a_nm
        if self.profile == "glaser":
            denom = 1.0 + zeta * zeta
            bz = self.B0_T / denom
            dbz = -2.0 * self.B0_T * zeta / (self.a_nm * denom * denom)
            return bz, dbz
        # gaussian
        bz = self.B0_T * np.exp(-0.5 * zeta * zeta)
        dbz = -(zeta / self.a_nm) * bz
        return bz, dbz

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        p = _as_pos3(pos_nm)
        e = np.zeros(3, dtype=np.float64)
        if not self.enabled:
            return e, np.zeros(3, dtype=np.float64)
        bz_arr, dbz_arr = self._bz_and_deriv(np.array([p[2]], dtype=np.float64))
        bz = float(bz_arr[0])
        dbz = float(dbz_arr[0])
        bx = -0.5 * (p[0] - self.x0_nm) * dbz
        by = -0.5 * (p[1] - self.y0_nm) * dbz
        return e, np.array([bx, by, bz], dtype=np.float64)

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e = np.zeros((n, 3), dtype=np.float64)
        b = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return e, b
        bz, dbz = self._bz_and_deriv(pts[:, 2])
        b[:, 0] = -0.5 * (pts[:, 0] - self.x0_nm) * dbz
        b[:, 1] = -0.5 * (pts[:, 1] - self.y0_nm) * dbz
        b[:, 2] = bz
        return e, b


class WienFilter(EMFieldComponent):
    """Orthogonal E x B Wien velocity / energy filter in z in [z_min_nm, z_max_nm], r <= r_max_nm.

    Fields: ``E = (E0_V_nm, 0, 0)``, ``B = (0, B0_T, 0)``.
    For a particle moving along z with velocity ``v = (0, 0, v_z)``:
        ``E_SI + v x B = (E0_V_nm * 1e9 - v_z * B0_T, 0, 0)``
    Zero net Lorentz force occurs at:
        ``v_0 [nm/ns] = E0_V_nm * 1e9 / B0_T``.
    """

    def __init__(
        self,
        E0_V_nm: float,
        B0_T: float,
        z_min_nm: float,
        z_max_nm: float,
        r_max_nm: float = math.inf,
        center_xy_nm: tuple[float, float] = (0.0, 0.0),
        edge_width_nm: float = 0.0,
        name: str = "wien_filter",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        e0 = float(E0_V_nm)
        b0 = float(B0_T)
        zmin = float(z_min_nm)
        zmax = float(z_max_nm)
        rmax = float(r_max_nm)
        ew = float(edge_width_nm)
        cx, cy = float(center_xy_nm[0]), float(center_xy_nm[1])
        if not math.isfinite(e0):
            raise ValueError(f"E0_V_nm must be finite, got {E0_V_nm}")
        if not math.isfinite(b0):
            raise ValueError(f"B0_T must be finite, got {B0_T}")
        if math.isnan(zmin) or math.isnan(zmax) or zmax <= zmin:
            raise ValueError(f"z_max_nm ({z_max_nm}) must be > z_min_nm ({z_min_nm}) and not NaN")
        if math.isnan(rmax) or rmax <= 0.0:
            raise ValueError(f"r_max_nm must be > 0 and not NaN, got {r_max_nm}")
        if not math.isfinite(ew) or ew < 0.0:
            raise ValueError(f"edge_width_nm must be finite and >= 0, got {edge_width_nm}")
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"center_xy_nm entries must be finite, got {center_xy_nm!r}")

        self.E0_V_nm = e0
        self.B0_T = b0
        self.z_min_nm = zmin
        self.z_max_nm = zmax
        self.r_max_nm = rmax
        self.center_xy_nm = (cx, cy)
        self.edge_width_nm = ew

    @classmethod
    def from_pass_energy(
        cls,
        pass_energy_eV: float,
        B_T: float,
        z_min_nm: float,
        z_max_nm: float,
        direction_z: int = +1,
        r_max_nm: float = math.inf,
        edge_width_nm: float = 0.0,
        name: str = "wien_filter",
    ) -> WienFilter:
        """Construct a Wien filter tuned to transmit electrons of kinetic energy ``pass_energy_eV``."""
        e_pass = float(pass_energy_eV)
        b_val = float(B_T)
        if not math.isfinite(e_pass) or e_pass <= 0.0:
            raise ValueError(f"pass_energy_eV must be finite and > 0, got {pass_energy_eV}")
        if not math.isfinite(b_val) or b_val == 0.0:
            raise ValueError("B_T must be finite and non-zero for WienFilter.from_pass_energy")
        if direction_z not in (-1, +1):
            raise ValueError(f"direction_z must be +1 or -1, got {direction_z}")
        v0 = energy_to_speed_nm_ns(e_pass)
        e0 = (direction_z * v0 * b_val) / V_PER_NM_TO_V_M
        return cls(
            E0_V_nm=e0,
            B0_T=b_val,
            z_min_nm=z_min_nm,
            z_max_nm=z_max_nm,
            r_max_nm=r_max_nm,
            edge_width_nm=edge_width_nm,
            name=name,
        )

    @property
    def pass_velocity_nm_ns(self) -> float:
        """Signed z-velocity (nm/ns) experiencing zero net Lorentz force."""
        if self.B0_T == 0.0:
            return math.inf
        return (self.E0_V_nm * V_PER_NM_TO_V_M) / self.B0_T

    @property
    def pass_energy_eV(self) -> float:
        """Relativistic kinetic energy (eV) corresponding to ``|pass_velocity_nm_ns|``."""
        return speed_nm_ns_to_energy_eV(abs(self.pass_velocity_nm_ns))

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        p = _as_pos3(pos_nm)
        if not self.enabled:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        dx = p[0] - self.center_xy_nm[0]
        dy = p[1] - self.center_xy_nm[1]
        r = math.hypot(dx, dy)
        mz = float(_smooth_box_mask_1d(np.array([p[2]]), self.z_min_nm, self.z_max_nm, self.edge_width_nm)[0])
        mr = float(_smooth_radial_mask(np.array([r]), self.r_max_nm, self.edge_width_nm)[0])
        w = mz * mr
        return (
            np.array([self.E0_V_nm * w, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, self.B0_T * w, 0.0], dtype=np.float64),
        )

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e = np.zeros((n, 3), dtype=np.float64)
        b = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return e, b
        dx = pts[:, 0] - self.center_xy_nm[0]
        dy = pts[:, 1] - self.center_xy_nm[1]
        r = np.hypot(dx, dy)
        mz = _smooth_box_mask_1d(pts[:, 2], self.z_min_nm, self.z_max_nm, self.edge_width_nm)
        mr = _smooth_radial_mask(r, self.r_max_nm, self.edge_width_nm)
        w = mz * mr
        e[:, 0] = self.E0_V_nm * w
        b[:, 1] = self.B0_T * w
        return e, b


class UniformElectricField(EMFieldComponent):
    """Spatially uniform 3D electric field ``E_V_nm`` (V/nm) throughout space."""

    def __init__(
        self,
        E_V_nm: ArrayLike,
        name: str = "uniform_electric",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        self.E_V_nm = _as_pos3(E_V_nm).copy()

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        _as_pos3(pos_nm)
        b = np.zeros(3, dtype=np.float64)
        if not self.enabled:
            return np.zeros(3, dtype=np.float64), b
        return self.E_V_nm.copy(), b

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        b = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return np.zeros((n, 3), dtype=np.float64), b
        return np.broadcast_to(self.E_V_nm[np.newaxis, :], (n, 3)).copy(), b


class UniformMagneticField(EMFieldComponent):
    """Spatially uniform 3D magnetic field ``B_T`` (Tesla) throughout space."""

    def __init__(
        self,
        B_T: ArrayLike,
        name: str = "uniform_magnetic",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        self.B_T = _as_pos3(B_T).copy()

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        _as_pos3(pos_nm)
        e = np.zeros(3, dtype=np.float64)
        if not self.enabled:
            return e, np.zeros(3, dtype=np.float64)
        return e, self.B_T.copy()

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return e, np.zeros((n, 3), dtype=np.float64)
        return e, np.broadcast_to(self.B_T[np.newaxis, :], (n, 3)).copy()


class ImmersionMagneticField(MagneticImmersionLens):
    """Axisymmetric immersion magnetic lens accepting ``decay_length_nm`` alias for ``a_nm``."""

    def __init__(
        self,
        B0_T: float = 0.1,
        z0_nm: float = 0.0,
        decay_length_nm: float = 200.0,
        *,
        x0_nm: float = 0.0,
        y0_nm: float = 0.0,
        profile: Literal["glaser", "gaussian", "uniform"] = "glaser",
        name: str = "immersion_magnetic",
        enabled: bool = True,
    ) -> None:
        super().__init__(
            B0_T=B0_T,
            a_nm=decay_length_nm,
            z0_nm=z0_nm,
            x0_nm=x0_nm,
            y0_nm=y0_nm,
            profile=profile,
            name=name,
            enabled=enabled,
        )
        self.decay_length_nm = float(decay_length_nm)


class WienFilterField(WienFilter):
    """Wien E x B velocity/energy filter constructed directly from ``E0_pass_eV`` and ``B_T``."""

    def __init__(
        self,
        E0_pass_eV: float,
        B_T: float,
        z_min_nm: float = -math.inf,
        z_max_nm: float = math.inf,
        direction_z: int = +1,
        r_max_nm: float = math.inf,
        edge_width_nm: float = 0.0,
        name: str = "wien_filter",
        enabled: bool = True,
    ) -> None:
        e_pass = float(E0_pass_eV)
        b_val = float(B_T)
        if not math.isfinite(e_pass) or e_pass <= 0.0:
            raise ValueError(f"E0_pass_eV must be positive and finite, got {E0_pass_eV}")
        if not math.isfinite(b_val) or b_val == 0.0:
            raise ValueError(f"B_T must be non-zero and finite for WienFilterField, got {B_T}")
        if direction_z not in (-1, +1):
            raise ValueError(f"direction_z must be +1 or -1, got {direction_z}")
        v0 = energy_to_speed_nm_ns(e_pass)
        e0 = (direction_z * v0 * b_val) / V_PER_NM_TO_V_M
        super().__init__(
            E0_V_nm=e0,
            B0_T=b_val,
            z_min_nm=z_min_nm,
            z_max_nm=z_max_nm,
            r_max_nm=r_max_nm,
            edge_width_nm=edge_width_nm,
            name=name,
            enabled=enabled,
        )


class DetectorEField(EMFieldComponent):
    """Localized biased detector collector / Faraday cage field.

    For ``r > radius_nm`` (and ``r <= max_range_nm``):
        ``E(r) = bias_V * (R / r^2) * (1 + r / lambda_s) * exp(-(r - R) / lambda_s) * r_hat``
    which is the exact negative gradient of the Yukawa-screened spherical potential
    ``phi(r) = bias_V * (R / r) * exp(-(r - R) / lambda_s)``.
    For ``r <= radius_nm`` (inside the biased collector), ``E = 0``.
    """

    def __init__(
        self,
        center_nm: ArrayLike,
        radius_nm: float,
        bias_V: float,
        screening_length_nm: float = math.inf,
        max_range_nm: float = math.inf,
        name: str = "detector_efield",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        self.center_nm = _as_pos3(center_nm).copy()
        rad = float(radius_nm)
        bias = float(bias_V)
        lam = float(screening_length_nm)
        rmax = float(max_range_nm)
        if not math.isfinite(rad) or rad <= 0.0:
            raise ValueError(f"radius_nm must be finite and > 0, got {radius_nm}")
        if not math.isfinite(bias):
            raise ValueError(f"bias_V must be finite, got {bias_V}")
        if math.isnan(lam) or lam <= 0.0:
            raise ValueError(f"screening_length_nm must be > 0 and not NaN, got {screening_length_nm}")
        if math.isnan(rmax) or rmax <= 0.0:
            raise ValueError(f"max_range_nm must be > 0 and not NaN, got {max_range_nm}")
        self.radius_nm = rad
        self.bias_V = bias
        self.screening_length_nm = lam
        self.max_range_nm = rmax

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        p = _as_pos3(pos_nm)
        b = np.zeros(3, dtype=np.float64)
        if not self.enabled or self.bias_V == 0.0:
            return np.zeros(3, dtype=np.float64), b
        delta = p - self.center_nm
        r = float(np.linalg.norm(delta))
        if r <= self.radius_nm or r > self.max_range_nm:
            return np.zeros(3, dtype=np.float64), b
        if math.isfinite(self.screening_length_nm):
            lam = self.screening_length_nm
            mag = (
                self.bias_V
                * (self.radius_nm / (r * r))
                * (1.0 + r / lam)
                * math.exp(-(r - self.radius_nm) / lam)
            )
        else:
            mag = self.bias_V * (self.radius_nm / (r * r))
        return (mag / r) * delta, b

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e = np.zeros((n, 3), dtype=np.float64)
        b = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or self.bias_V == 0.0 or n == 0:
            return e, b
        delta = pts - self.center_nm[np.newaxis, :]
        r = np.linalg.norm(delta, axis=1)
        active = (r > self.radius_nm) & (r <= self.max_range_nm)
        if not np.any(active):
            return e, b
        ra = r[active]
        if math.isfinite(self.screening_length_nm):
            lam = self.screening_length_nm
            mag = (
                self.bias_V
                * (self.radius_nm / (ra * ra))
                * (1.0 + ra / lam)
                * np.exp(-(ra - self.radius_nm) / lam)
            )
        else:
            mag = self.bias_V * (self.radius_nm / (ra * ra))
        e[active] = (mag / ra)[:, np.newaxis] * delta[active]
        return e, b


class GridPotentialEField(EMFieldComponent):
    """3D uniform-grid electrostatic field E = -grad(phi) with trilinear interpolation."""

    def __init__(
        self,
        origin_nm: ArrayLike,
        spacing_nm: ArrayLike,
        potential_V: ArrayLike,
        outside_mode: Literal["zero", "clamp"] = "zero",
        name: str = "charging_grid",
        enabled: bool = True,
        conservative_gradient: bool = False,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        self.origin_nm = _as_pos3(origin_nm).copy()
        sp = np.asarray(spacing_nm, dtype=np.float64)
        if sp.ndim == 0:
            sp = np.full(3, float(sp), dtype=np.float64)
        if sp.shape != (3,) or not np.all(np.isfinite(sp)) or np.any(sp <= 0.0):
            raise ValueError(
                f"spacing_nm must be finite positive scalar or shape (3,), got {spacing_nm}"
            )
        self.spacing_nm = sp.copy()
        if outside_mode not in ("zero", "clamp"):
            raise ValueError(f"outside_mode must be 'zero' or 'clamp', got {outside_mode!r}")
        self.outside_mode: Literal["zero", "clamp"] = outside_mode
        self.conservative_gradient: bool = bool(conservative_gradient)
        self._potential_V = np.empty((0, 0, 0), dtype=np.float64)
        self._E_grid = np.empty((0, 0, 0, 3), dtype=np.float64)
        self.update_potential(potential_V)

    @property
    def potential_V(self) -> np.ndarray:
        return self._potential_V

    @property
    def E_grid_V_nm(self) -> np.ndarray:
        return self._E_grid

    def update_potential(self, potential_V: ArrayLike) -> None:
        """Replace 3D potential array and recompute E = -grad(potential_V)."""
        phi = np.asarray(potential_V, dtype=np.float64)
        if phi.ndim != 3 or any(dim < 1 for dim in phi.shape):
            raise ValueError(
                f"potential_V must be a non-empty 3D array with all dims >= 1, got shape {phi.shape}"
            )
        if not np.all(np.isfinite(phi)):
            raise ValueError("potential_V must contain only finite values")
        self._potential_V = phi.copy()
        nx, ny, nz = phi.shape
        dx, dy, dz = self.spacing_nm
        ex = -np.gradient(phi, dx, axis=0) if nx > 1 else np.zeros_like(phi)
        ey = -np.gradient(phi, dy, axis=1) if ny > 1 else np.zeros_like(phi)
        ez = -np.gradient(phi, dz, axis=2) if nz > 1 else np.zeros_like(phi)
        self._E_grid = np.stack([ex, ey, ez], axis=-1)

    def _trilinear_scalar_batch(self, grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
        nx, ny, nz = grid.shape
        u = (pts[:, 0] - self.origin_nm[0]) / self.spacing_nm[0]
        v = (pts[:, 1] - self.origin_nm[1]) / self.spacing_nm[1]
        w = (pts[:, 2] - self.origin_nm[2]) / self.spacing_nm[2]

        in_bounds = (
            (u >= 0.0)
            & (u <= max(nx - 1, 0))
            & (v >= 0.0)
            & (v <= max(ny - 1, 0))
            & (w >= 0.0)
            & (w <= max(nz - 1, 0))
        )

        uc = np.clip(u, 0.0, max(nx - 1, 0))
        vc = np.clip(v, 0.0, max(ny - 1, 0))
        wc = np.clip(w, 0.0, max(nz - 1, 0))

        i0 = np.floor(uc).astype(np.intp)
        j0 = np.floor(vc).astype(np.intp)
        k0 = np.floor(wc).astype(np.intp)
        i1 = np.minimum(i0 + 1, nx - 1)
        j1 = np.minimum(j0 + 1, ny - 1)
        k1 = np.minimum(k0 + 1, nz - 1)

        tx = uc - i0
        ty = vc - j0
        tz = wc - k0

        c000 = grid[i0, j0, k0]
        c100 = grid[i1, j0, k0]
        c010 = grid[i0, j1, k0]
        c110 = grid[i1, j1, k0]
        c001 = grid[i0, j0, k1]
        c101 = grid[i1, j0, k1]
        c011 = grid[i0, j1, k1]
        c111 = grid[i1, j1, k1]

        c00 = c000 * (1.0 - tx) + c100 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx

        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        val = c0 * (1.0 - tz) + c1 * tz

        if self.outside_mode == "zero":
            val = np.where(in_bounds, val, 0.0)
        return val

    def evaluate_potential(self, pos_nm: ArrayLike) -> float | np.ndarray:
        """Evaluate trilinearly interpolated potential (V) at (3,) or (N, 3) positions."""
        arr = np.asarray(pos_nm, dtype=np.float64)
        if arr.ndim == 1:
            p = _as_pos3(arr)
            if not self.enabled:
                return 0.0
            return float(self._trilinear_scalar_batch(self._potential_V, p[np.newaxis, :])[0])
        pts = _as_pos_batch(arr)
        if not self.enabled or pts.shape[0] == 0:
            return np.zeros(pts.shape[0], dtype=np.float64)
        return self._trilinear_scalar_batch(self._potential_V, pts)

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        p = _as_pos3(pos_nm)
        e_batch, b_batch = self.evaluate_batch(p[np.newaxis, :], time_ns=time_ns)
        return e_batch[0], b_batch[0]

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del time_ns
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e = np.zeros((n, 3), dtype=np.float64)
        b = np.zeros((n, 3), dtype=np.float64)
        if not self.enabled or n == 0:
            return e, b
        if not self.conservative_gradient:
            e[:, 0] = self._trilinear_scalar_batch(self._E_grid[:, :, :, 0], pts)
            e[:, 1] = self._trilinear_scalar_batch(self._E_grid[:, :, :, 1], pts)
            e[:, 2] = self._trilinear_scalar_batch(self._E_grid[:, :, :, 2], pts)
            return e, b

        phi = self._potential_V
        nx, ny, nz = phi.shape
        dx, dy, dz = self.spacing_nm

        u = (pts[:, 0] - self.origin_nm[0]) / dx
        v = (pts[:, 1] - self.origin_nm[1]) / dy
        w = (pts[:, 2] - self.origin_nm[2]) / dz

        in_bounds = (
            (u >= 0.0)
            & (u <= max(nx - 1, 0))
            & (v >= 0.0)
            & (v <= max(ny - 1, 0))
            & (w >= 0.0)
            & (w <= max(nz - 1, 0))
        )

        uc = np.clip(u, 0.0, max(nx - 1, 0))
        vc = np.clip(v, 0.0, max(ny - 1, 0))
        wc = np.clip(w, 0.0, max(nz - 1, 0))

        if nx > 1:
            i0 = np.minimum(np.floor(uc).astype(np.intp), nx - 2)
            i1 = i0 + 1
            tx = uc - i0
        else:
            i0 = np.zeros(n, dtype=np.intp)
            i1 = i0
            tx = np.zeros(n, dtype=np.float64)

        if ny > 1:
            j0 = np.minimum(np.floor(vc).astype(np.intp), ny - 2)
            j1 = j0 + 1
            ty = vc - j0
        else:
            j0 = np.zeros(n, dtype=np.intp)
            j1 = j0
            ty = np.zeros(n, dtype=np.float64)

        if nz > 1:
            k0 = np.minimum(np.floor(wc).astype(np.intp), nz - 2)
            k1 = k0 + 1
            tz = wc - k0
        else:
            k0 = np.zeros(n, dtype=np.intp)
            k1 = k0
            tz = np.zeros(n, dtype=np.float64)

        p000 = phi[i0, j0, k0]
        p100 = phi[i1, j0, k0]
        p010 = phi[i0, j1, k0]
        p110 = phi[i1, j1, k0]
        p001 = phi[i0, j0, k1]
        p101 = phi[i1, j0, k1]
        p011 = phi[i0, j1, k1]
        p111 = phi[i1, j1, k1]

        omx = 1.0 - tx
        omy = 1.0 - ty
        omz = 1.0 - tz

        if nx > 1:
            e[:, 0] = -(
                omy * omz * (p100 - p000)
                + ty * omz * (p110 - p010)
                + omy * tz * (p101 - p001)
                + ty * tz * (p111 - p011)
            ) / dx
        if ny > 1:
            e[:, 1] = -(
                omx * omz * (p010 - p000)
                + tx * omz * (p110 - p100)
                + omx * tz * (p011 - p001)
                + tx * tz * (p111 - p101)
            ) / dy
        if nz > 1:
            e[:, 2] = -(
                omx * omy * (p001 - p000)
                + tx * omy * (p101 - p100)
                + omx * ty * (p011 - p010)
                + tx * ty * (p111 - p110)
            ) / dz

        if self.outside_mode == "zero":
            e = np.where(in_bounds[:, np.newaxis], e, 0.0)
        return e, b


class CompositeEMField:
    """Linear superposition of arbitrary 3D electromagnetic field components."""

    def __init__(
        self,
        components: list[EMFieldComponent] | None = None,
        specimen_bias_V: float = 0.0,
        specimen_bias_gap_nm: float = 100.0,
    ) -> None:
        bias_v = float(specimen_bias_V)
        gap_nm = float(specimen_bias_gap_nm)
        if not math.isfinite(bias_v):
            raise ValueError(f"specimen_bias_V must be finite, got {specimen_bias_V}")
        if not math.isfinite(gap_nm) or gap_nm <= 0.0:
            raise ValueError(
                f"specimen_bias_gap_nm must be finite and > 0, got {specimen_bias_gap_nm}"
            )
        self.specimen_bias_V: float = bias_v
        self.specimen_bias_gap_nm: float = gap_nm
        self._components: list[EMFieldComponent] = []
        if components:
            for comp in components:
                self.add_component(comp)
        if self.specimen_bias_V != 0.0 and self.get_component("specimen_bias") is None:
            self.add_component(
                RetardingField(
                    z_min_nm=0.0,
                    z_max_nm=self.specimen_bias_gap_nm,
                    V_bottom_V=self.specimen_bias_V,
                    V_top_V=0.0,
                    name="specimen_bias",
                )
            )

    @property
    def components(self) -> tuple[EMFieldComponent, ...]:
        return tuple(self._components)

    def add_component(self, component: EMFieldComponent) -> None:
        """Add or replace a field component (replacing if a component with the same name exists)."""
        for idx, existing in enumerate(self._components):
            if existing.name == component.name:
                self._components[idx] = component
                return
        self._components.append(component)

    def remove_component(self, name: str) -> bool:
        """Remove component by name; return True if found and removed."""
        for idx, existing in enumerate(self._components):
            if existing.name == name:
                del self._components[idx]
                return True
        return False

    def get_component(self, name: str) -> EMFieldComponent | None:
        """Return component by name, or None if not present."""
        for comp in self._components:
            if comp.name == name:
                return comp
        return None

    def set_charging_grid(
        self,
        origin_nm: ArrayLike,
        spacing_nm: ArrayLike,
        potential_V: ArrayLike,
        name: str = "charging_grid",
        outside_mode: Literal["zero", "clamp"] = "zero",
    ) -> GridPotentialEField:
        """Install or update the dynamic 3D charging electric field component."""
        validated = GridPotentialEField(
            origin_nm=origin_nm,
            spacing_nm=spacing_nm,
            potential_V=potential_V,
            outside_mode=outside_mode,
            name=name,
        )
        existing = self.get_component(name)
        if isinstance(existing, GridPotentialEField):
            existing.origin_nm = validated.origin_nm
            existing.spacing_nm = validated.spacing_nm
            existing.outside_mode = validated.outside_mode
            existing._potential_V = validated._potential_V
            existing._E_grid = validated._E_grid
            return existing
        self.add_component(validated)
        return validated

    def evaluate(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate total superposed (E_V_nm[3], B_T[3]) at a single 3D point."""
        p = _as_pos3(pos_nm)
        e_tot = np.zeros(3, dtype=np.float64)
        b_tot = np.zeros(3, dtype=np.float64)
        for comp in self._components:
            if not comp.enabled:
                continue
            e_c, b_c = comp.evaluate(p, time_ns=time_ns)
            e_tot += e_c
            b_tot += b_c
        return e_tot, b_tot

    def evaluate_batch(
        self,
        pos_nm: ArrayLike,
        time_ns: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized evaluation of total superposed (E_V_nm[N, 3], B_T[N, 3])."""
        pts = _as_pos_batch(pos_nm)
        n = pts.shape[0]
        e_tot = np.zeros((n, 3), dtype=np.float64)
        b_tot = np.zeros((n, 3), dtype=np.float64)
        if n == 0:
            return e_tot, b_tot
        for comp in self._components:
            if not comp.enabled:
                continue
            e_c, b_c = comp.evaluate_batch(pts, time_ns=time_ns)
            e_tot += e_c
            b_tot += b_c
        return e_tot, b_tot
