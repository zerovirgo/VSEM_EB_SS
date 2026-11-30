"""ROOT TGeo-inspired 3D CSG primitives, Boolean composites, and tessellated meshes.

All spatial dimensions are in nanometers (``nm``) and angles in degrees (``_deg``).
All analytic primitives are centered at the local origin ``(0, 0, 0)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

INF_DIST: float = math.inf
SURFACE_TOL_NM: float = 1.0e-7
AREA_TOL_NM2: float = 1.0e-12


# ---------------------------------------------------------------------------
# Vector & transform validation helpers
# ---------------------------------------------------------------------------


def _as_vec3(v: ArrayLike, name: str = "vector") -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values, got {arr}")
    return arr


def _as_unit_dir(d: ArrayLike, name: str = "direction") -> np.ndarray:
    vec = _as_vec3(d, name=name)
    norm = float(np.linalg.norm(vec))
    if norm <= 1.0e-15:
        raise ValueError(f"{name} must be non-zero, got norm={norm}")
    return vec / norm


def _as_transform4x4(mat: ArrayLike | None) -> np.ndarray:
    if mat is None:
        return np.eye(4, dtype=np.float64)
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"transform_4x4 must have shape (4, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("transform_4x4 must contain finite values")
    if not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], atol=1.0e-12):
        raise ValueError(f"transform_4x4 bottom row must be [0, 0, 0, 1], got {arr[3, :]}")
    det = float(np.linalg.det(arr[:3, :3]))
    if abs(det) <= 1.0e-12:
        raise ValueError(f"transform_4x4 linear part must be invertible, got det={det}")
    return arr.copy()


# ---------------------------------------------------------------------------
# 1D interval algebra helpers for exact CSG ray intersection
# ---------------------------------------------------------------------------


def _merge_intervals(
    intervals: list[tuple[float, float]],
    tol: float = SURFACE_TOL_NM,
) -> list[tuple[float, float]]:
    valid = [(float(a), float(b)) for a, b in intervals if b >= a - tol]
    if not valid:
        return []
    valid.sort(key=lambda iv: (iv[0], iv[1]))
    merged: list[tuple[float, float]] = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb + tol:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _intervals_union(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    tol: float = SURFACE_TOL_NM,
) -> list[tuple[float, float]]:
    return _merge_intervals(a + b, tol=tol)


def _intervals_intersection(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    tol: float = SURFACE_TOL_NM,
) -> list[tuple[float, float]]:
    if not a or not b:
        return []
    out: list[tuple[float, float]] = []
    i = 0
    j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi >= lo - tol:
            out.append((lo, max(lo, hi)))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return _merge_intervals(out, tol=tol)


def _intervals_difference(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    tol: float = SURFACE_TOL_NM,
) -> list[tuple[float, float]]:
    if not a:
        return []
    if not b:
        return list(a)
    out: list[tuple[float, float]] = []
    for a0, a1 in a:
        cur0 = a0
        for b0, b1 in b:
            if b1 <= cur0 + tol:
                continue
            if b0 >= a1 - tol:
                break
            if b0 > cur0 + tol:
                out.append((cur0, b0))
            cur0 = max(cur0, b1)
            if cur0 >= a1 - tol:
                break
        if cur0 < a1 - tol:
            out.append((cur0, a1))
    return _merge_intervals(out, tol=tol)


def _clip_intervals_positive(
    intervals: list[tuple[float, float]],
    tol: float = SURFACE_TOL_NM,
) -> list[tuple[float, float]]:
    return [(a, b) for a, b in intervals if b >= -tol]


def _dist_from_inside_intervals(intervals: list[tuple[float, float]]) -> float:
    for a, b in intervals:
        if a <= SURFACE_TOL_NM and b >= -SURFACE_TOL_NM:
            return max(0.0, float(b))
    return 0.0


def _dist_from_outside_intervals(intervals: list[tuple[float, float]]) -> float:
    for a, b in intervals:
        if b > SURFACE_TOL_NM:
            return max(0.0, float(a))
    return INF_DIST


def _slab_1d(p: float, d: float, lo: float, hi: float) -> list[tuple[float, float]]:
    if abs(d) < 1.0e-30:
        if lo - SURFACE_TOL_NM <= p <= hi + SURFACE_TOL_NM:
            return [(-INF_DIST, INF_DIST)]
        return []
    t0 = (lo - p) / d
    t1 = (hi - p) / d
    if t0 > t1:
        t0, t1 = t1, t0
    return [(t0, t1)]


def _halfspace_1d(val0: float, slope: float) -> list[tuple[float, float]]:
    """Return t-interval where val0 + slope * t >= 0."""
    if abs(slope) < 1.0e-30:
        return [(-INF_DIST, INF_DIST)] if val0 >= -SURFACE_TOL_NM else []
    t_cross = -val0 / slope
    if slope > 0.0:
        return [(t_cross, INF_DIST)]
    return [(-INF_DIST, t_cross)]


def _phi_wedge_intervals(
    px: float,
    py: float,
    dx: float,
    dy: float,
    phi_min_rad: float,
    phi_max_rad: float,
) -> list[tuple[float, float]]:
    dphi = phi_max_rad - phi_min_rad
    if dphi >= 2.0 * math.pi - 1.0e-9:
        return [(-INF_DIST, INF_DIST)]
    # Half-plane 1 (CCW side of phi_min): (-sin(phi_min))*x + cos(phi_min)*y >= 0
    n1x = -math.sin(phi_min_rad)
    n1y = math.cos(phi_min_rad)
    h1 = _halfspace_1d(n1x * px + n1y * py, n1x * dx + n1y * dy)
    # Half-plane 2 (CW side of phi_max): sin(phi_max)*x - cos(phi_max)*y >= 0
    n2x = math.sin(phi_max_rad)
    n2y = -math.cos(phi_max_rad)
    h2 = _halfspace_1d(n2x * px + n2y * py, n2x * dx + n2y * dy)
    if dphi <= math.pi + 1.0e-12:
        return _intervals_intersection(h1, h2)
    return _intervals_union(h1, h2)


def _point_in_phi_sector(
    px: float,
    py: float,
    phi_min_rad: float,
    phi_max_rad: float,
    tol_rad: float = 1.0e-9,
) -> bool:
    dphi = phi_max_rad - phi_min_rad
    if dphi >= 2.0 * math.pi - 1.0e-9:
        return True
    if px * px + py * py <= SURFACE_TOL_NM * SURFACE_TOL_NM:
        return True
    ang = math.atan2(py, px)
    rel = (ang - phi_min_rad) % (2.0 * math.pi)
    return rel <= dphi + tol_rad or rel >= 2.0 * math.pi - tol_rad


def _quadratic_leq_zero(a: float, b: float, c: float) -> list[tuple[float, float]]:
    """Return sorted intervals of t where a*t^2 + b*t + c <= 0."""
    if abs(a) < 1.0e-24:
        if abs(b) < 1.0e-24:
            return [(-INF_DIST, INF_DIST)] if c <= 1.0e-12 else []
        t = -c / b
        return [(t, INF_DIST)] if b < 0.0 else [(-INF_DIST, t)]
    disc = b * b - 4.0 * a * c
    if a > 0.0:
        if disc < -1.0e-14:
            return []
        s = math.sqrt(max(0.0, disc))
        t0 = (-b - s) / (2.0 * a)
        t1 = (-b + s) / (2.0 * a)
        return [(t0, t1)]
    # a < 0: parabola opens downward
    if disc <= 1.0e-14:
        return [(-INF_DIST, INF_DIST)]
    s = math.sqrt(disc)
    # Note: 2*a < 0, so (-b + s)/(2a) < (-b - s)/(2a)
    t0 = (-b + s) / (2.0 * a)
    t1 = (-b - s) / (2.0 * a)
    return [(-INF_DIST, t0), (t1, INF_DIST)]


# ---------------------------------------------------------------------------
# 2D polygon geometry & pure-NumPy ear-clipping triangulation
# ---------------------------------------------------------------------------


def _polygon_signed_area_2d(verts: np.ndarray) -> float:
    x = verts[:, 0]
    y = verts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _segments_intersect_proper_2d(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1.0e-12 <= q[0] <= max(p[0], r[0]) + 1.0e-12
            and min(p[1], r[1]) - 1.0e-12 <= q[1] <= max(p[1], r[1]) + 1.0e-12
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)

    if (o1 > 1.0e-12 and o2 < -1.0e-12 or o1 < -1.0e-12 and o2 > 1.0e-12) and (
        o3 > 1.0e-12 and o4 < -1.0e-12 or o3 < -1.0e-12 and o4 > 1.0e-12
    ):
        return True
    if abs(o1) <= 1.0e-12 and on_seg(a, c, b):
        return True
    if abs(o2) <= 1.0e-12 and on_seg(a, d, b):
        return True
    if abs(o3) <= 1.0e-12 and on_seg(c, a, d):
        return True
    if abs(o4) <= 1.0e-12 and on_seg(c, b, d):
        return True
    return False


def _point_in_triangle_2d(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float = 1.0e-12
) -> bool:
    def cross(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))

    c1 = cross(a, b, p)
    c2 = cross(b, c, p)
    c3 = cross(c, a, p)
    return c1 >= -tol and c2 >= -tol and c3 >= -tol


def _triangulate_polygon_2d(verts_ccw: np.ndarray) -> np.ndarray:
    """Pure-NumPy ear-clipping triangulation for a simple CCW 2D polygon."""
    n = len(verts_ccw)
    if n < 3:
        raise ValueError("Polygon must have at least 3 vertices")
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int64)

    indices = list(range(n))
    triangles: list[list[int]] = []
    max_iters = n * n * 2
    iters = 0

    while len(indices) > 3 and iters < max_iters:
        iters += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]

            a = verts_ccw[i_prev]
            b = verts_ccw[i_curr]
            c = verts_ccw[i_next]

            cross = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1.0e-14:
                continue

            contains_other = False
            for j in range(m):
                idx = indices[j]
                if idx == i_prev or idx == i_curr or idx == i_next:
                    continue
                if _point_in_triangle_2d(verts_ccw[idx], a, b, c):
                    contains_other = True
                    break

            if not contains_other:
                triangles.append([i_prev, i_curr, i_next])
                indices.pop(i)
                ear_found = True
                break

        if not ear_found:
            # Collinear vertex fallback: drop the flattest vertex
            best_i = 0
            best_abs = math.inf
            for i in range(m):
                a = verts_ccw[indices[(i - 1) % m]]
                b = verts_ccw[indices[i]]
                c = verts_ccw[indices[(i + 1) % m]]
                cross = abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
                if cross < best_abs:
                    best_abs = cross
                    best_i = i
            i_prev = indices[(best_i - 1) % m]
            i_curr = indices[best_i]
            i_next = indices[(best_i + 1) % m]
            if best_abs > AREA_TOL_NM2:
                triangles.append([i_prev, i_curr, i_next])
            indices.pop(best_i)

    if len(indices) == 3:
        a = verts_ccw[indices[0]]
        b = verts_ccw[indices[1]]
        c = verts_ccw[indices[2]]
        area = 0.5 * abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
        if area > AREA_TOL_NM2:
            triangles.append([indices[0], indices[1], indices[2]])

    if not triangles:
        raise ValueError("Failed to triangulate degenerate polygon")
    return np.asarray(triangles, dtype=np.int64)


def _point_to_segment_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab[0] * ab[0] + ab[1] * ab[1])
    if denom <= 1.0e-30:
        return float(np.hypot(p[0] - a[0], p[1] - a[1]))
    t = float(((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / denom)
    t = max(0.0, min(1.0, t))
    proj_x = a[0] + t * ab[0]
    proj_y = a[1] + t * ab[1]
    return float(math.hypot(p[0] - proj_x, p[1] - proj_y))


def _point_in_polygon_2d(px: float, py: float, verts: np.ndarray, tol: float = SURFACE_TOL_NM) -> bool:
    n = len(verts)
    p = np.array([px, py], dtype=np.float64)
    for i in range(n):
        if _point_to_segment_dist_2d(p, verts[i], verts[(i + 1) % n]) <= tol:
            return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(verts[i, 0]), float(verts[i, 1])
        xj, yj = float(verts[j, 0]), float(verts[j, 1])
        if (yi > py) != (yj > py):
            x_int = xj + (py - yj) * (xi - xj) / (yi - yj)
            if px < x_int:
                inside = not inside
        j = i
    return inside


# ---------------------------------------------------------------------------
# Vectorized point-to-triangle distance (Ericson 7-region Voronoi)
# ---------------------------------------------------------------------------


def _point_to_triangles_dist_sq(
    p: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact squared distance from point p(3,) to F triangles."""
    ab = v1 - v0
    ac = v2 - v0
    ap = p - v0

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - v1
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - v2
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: interior region
    denom_face = va + vb + vc
    safe_denom = np.where(np.abs(denom_face) > 1.0e-30, denom_face, 1.0)
    v_face = vb / safe_denom
    w_face = vc / safe_denom
    closest = v0 + ab * v_face[:, None] + ac * w_face[:, None]

    # Region 6: edge BC
    mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom_bc = (d4 - d3) + (d5 - d6)
    w_bc = np.where(denom_bc > 1.0e-30, (d4 - d3) / np.where(denom_bc > 1.0e-30, denom_bc, 1.0), 0.0)
    closest = np.where(mask_bc[:, None], v1 + (v2 - v1) * w_bc[:, None], closest)

    # Region 5: edge AC
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom_ac = d2 - d6
    w_ac = np.where(denom_ac > 1.0e-30, d2 / np.where(denom_ac > 1.0e-30, denom_ac, 1.0), 0.0)
    closest = np.where(mask_ac[:, None], v0 + ac * w_ac[:, None], closest)

    # Region 4: edge AB
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom_ab = d1 - d3
    v_ab = np.where(denom_ab > 1.0e-30, d1 / np.where(denom_ab > 1.0e-30, denom_ab, 1.0), 0.0)
    closest = np.where(mask_ab[:, None], v0 + ab * v_ab[:, None], closest)

    # Region 3: vertex C
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(mask_c[:, None], v2, closest)

    # Region 2: vertex B
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(mask_b[:, None], v1, closest)

    # Region 1: vertex A
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(mask_a[:, None], v0, closest)

    diff = p - closest
    return np.einsum("ij,ij->i", diff, diff)


# ---------------------------------------------------------------------------
# Pure-NumPy watertight cylindrical/conical mesh builder
# ---------------------------------------------------------------------------


def _build_conical_frustum_mesh(
    r_bot: float,
    r_top: float,
    dz: float,
    r_in_bot: float = 0.0,
    r_in_top: float = 0.0,
    phi_min_deg: float = 0.0,
    phi_max_deg: float = 360.0,
    resolution: int = 32,
) -> trimesh.Trimesh:
    """Build a watertight outward-normal mesh for solid/hollow Tube or Cone (with optional phi sector)."""
    hz = 0.5 * dz
    dphi_deg = phi_max_deg - phi_min_deg
    is_full = dphi_deg >= 360.0 - 1.0e-9
    n_seg = max(8 if is_full else 4, int(round(resolution * dphi_deg / 360.0)))

    phi_min = math.radians(phi_min_deg)
    phi_max = math.radians(phi_max_deg)
    if is_full:
        phis = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    else:
        phis = np.linspace(phi_min, phi_max, n_seg + 1, endpoint=True)

    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    n_ring = len(phis)

    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_vert(x: float, y: float, z: float) -> int:
        idx = len(verts)
        verts.append([float(x), float(y), float(z)])
        return idx

    def add_ring(r: float, z: float) -> list[int]:
        if r <= 1.0e-15:
            pole = add_vert(0.0, 0.0, z)
            return [pole] * n_ring
        return [add_vert(r * float(cos_p[i]), r * float(sin_p[i]), z) for i in range(n_ring)]

    def add_quad_or_tri(i0: int, i1: int, i2: int, i3: int) -> None:
        # CCW quad (i0, i1, i2, i3) -> triangles (i0, i1, i2) and (i0, i2, i3)
        if i0 != i1 and i1 != i2 and i2 != i0:
            faces.append([i0, i1, i2])
        if i0 != i2 and i2 != i3 and i3 != i0:
            faces.append([i0, i2, i3])

    out_bot = add_ring(r_bot, -hz)
    out_top = add_ring(r_top, +hz)

    has_inner = (r_in_bot > 1.0e-15) or (r_in_top > 1.0e-15)
    if has_inner:
        in_bot = add_ring(r_in_bot, -hz)
        in_top = add_ring(r_in_top, +hz)
    else:
        center_bot = add_vert(0.0, 0.0, -hz)
        center_top = add_vert(0.0, 0.0, +hz)
        in_bot = [center_bot] * n_ring
        in_top = [center_top] * n_ring

    for i in range(n_seg):
        j = (i + 1) % n_ring if is_full else i + 1

        # Outer lateral wall (outward radial)
        add_quad_or_tri(out_bot[i], out_bot[j], out_top[j], out_top[i])

        # Inner lateral wall (inward radial -> reversed winding)
        if has_inner:
            add_quad_or_tri(in_bot[j], in_bot[i], in_top[i], in_top[j])

        # Top cap (normal +z)
        if r_top > r_in_top + 1.0e-15:
            add_quad_or_tri(in_top[i], out_top[i], out_top[j], in_top[j])

        # Bottom cap (normal -z)
        if r_bot > r_in_bot + 1.0e-15:
            add_quad_or_tri(out_bot[i], in_bot[i], in_bot[j], out_bot[j])

    # Sector radial end-caps if partial phi
    if not is_full:
        # At phi_min (i = 0), outward normal is (sin(phi_min), -cos(phi_min), 0)
        add_quad_or_tri(in_bot[0], out_bot[0], out_top[0], in_top[0])
        # At phi_max (i = n_ring - 1), outward normal is (-sin(phi_max), cos(phi_max), 0)
        last = n_ring - 1
        add_quad_or_tri(out_bot[last], in_bot[last], in_top[last], out_top[last])

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    # Filter any zero-area triangles (defensive)
    e1 = v_arr[f_arr[:, 1]] - v_arr[f_arr[:, 0]]
    e2 = v_arr[f_arr[:, 2]] - v_arr[f_arr[:, 0]]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    f_arr = f_arr[areas > AREA_TOL_NM2]
    return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=False)


# ---------------------------------------------------------------------------
# Abstract Base Class: GeoShape
# ---------------------------------------------------------------------------


class GeoShape(ABC):
    """Abstract base class for ROOT TGeo-inspired 3D shapes (dimensions in nm)."""

    @abstractmethod
    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(min_xyz, max_xyz)`` in local frame, each float64 shape ``(3,)``."""

    @abstractmethod
    def contains(self, point: ArrayLike) -> bool:
        """Return True if local-frame ``point`` is inside or on boundary."""

    @abstractmethod
    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        """Return sorted disjoint closed t-intervals where ``pos + t*dir`` is inside."""

    def dist_from_inside(self, pos: ArrayLike, direction: ArrayLike) -> float:
        """Distance (>= 0) along ``direction`` from interior/surface point to exit boundary."""
        ivs = self.ray_intervals(pos, direction)
        return _dist_from_inside_intervals(ivs)

    def dist_from_outside(self, pos: ArrayLike, direction: ArrayLike) -> float:
        """Distance (>= 0) along ``direction`` from exterior/surface point to enter, or ``inf``."""
        ivs = self.ray_intervals(pos, direction)
        return _dist_from_outside_intervals(ivs)

    @abstractmethod
    def safety(self, pos: ArrayLike, inside: bool) -> float:
        """Conservative lower-bound isotropic distance (>= 0) to nearest boundary."""

    @abstractmethod
    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        """Unit OUTWARD normal vector float64(3,) at surface point ``pos``."""

    @abstractmethod
    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        """Return triangulated 3D surface mesh with outward-facing CCW normals."""

    def __or__(self, other: GeoShape) -> CompositeShape:
        return CompositeShape(self, other, BoolOp.UNION)

    def __sub__(self, other: GeoShape) -> CompositeShape:
        return CompositeShape(self, other, BoolOp.SUBTRACTION)

    def __and__(self, other: GeoShape) -> CompositeShape:
        return CompositeShape(self, other, BoolOp.INTERSECTION)


# ---------------------------------------------------------------------------
# Primitive 1: Box
# ---------------------------------------------------------------------------


class Box(GeoShape):
    """Axis-aligned box centered at origin with full extents ``(lx, ly, lz)`` in nm."""

    def __init__(self, lx: float, ly: float, lz: float) -> None:
        lx_f, ly_f, lz_f = float(lx), float(ly), float(lz)
        if not (math.isfinite(lx_f) and math.isfinite(ly_f) and math.isfinite(lz_f)):
            raise ValueError("Box dimensions must be finite")
        if lx_f <= 0.0 or ly_f <= 0.0 or lz_f <= 0.0:
            raise ValueError(f"Box dimensions must be positive, got ({lx_f}, {ly_f}, {lz_f})")
        self.lx = lx_f
        self.ly = ly_f
        self.lz = lz_f
        self.half = np.array([0.5 * lx_f, 0.5 * ly_f, 0.5 * lz_f], dtype=np.float64)

    @classmethod
    def from_half_extents(cls, hx: float, hy: float, hz: float) -> Box:
        return cls(2.0 * float(hx), 2.0 * float(hy), 2.0 * float(hz))

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        return (-self.half.copy(), self.half.copy())

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        return bool(np.all(np.abs(p) <= self.half + SURFACE_TOL_NM))

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        t_enter = -INF_DIST
        t_exit = INF_DIST
        for i in range(3):
            hi = float(self.half[i])
            if abs(float(d[i])) < 1.0e-30:
                if abs(float(p[i])) > hi + SURFACE_TOL_NM:
                    return []
            else:
                t0 = (-hi - float(p[i])) / float(d[i])
                t1 = (hi - float(p[i])) / float(d[i])
                if t0 > t1:
                    t0, t1 = t1, t0
                if t0 > t_enter:
                    t_enter = t0
                if t1 < t_exit:
                    t_exit = t1
                if t_exit < t_enter - SURFACE_TOL_NM:
                    return []
        if t_exit < -SURFACE_TOL_NM:
            return []
        return [(t_enter, max(t_enter, t_exit))]

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        if inside:
            return max(0.0, float(np.min(self.half - np.abs(p))))
        excess = np.maximum(np.abs(p) - self.half, 0.0)
        return float(np.linalg.norm(excess))

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        diffs = np.abs(np.abs(p) - self.half)
        min_diff = float(np.min(diffs))
        candidates = [i for i in range(3) if diffs[i] <= min_diff + 1.0e-6]
        best_n = np.zeros(3, dtype=np.float64)
        best_score = -INF_DIST
        for i in candidates:
            sgn = 1.0 if p[i] >= 0.0 else -1.0
            if abs(p[i]) < 1.0e-12:
                sgn = 1.0 if (d[i] >= 0.0 if inside else d[i] < 0.0) else -1.0
            cand = np.zeros(3, dtype=np.float64)
            cand[i] = sgn
            score = float(np.dot(cand, d)) if inside else -float(np.dot(cand, d))
            if score > best_score:
                best_score = score
                best_n = cand
        return best_n

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        return trimesh.creation.box(extents=[self.lx, self.ly, self.lz])


# ---------------------------------------------------------------------------
# Primitive 2: Sphere
# ---------------------------------------------------------------------------


class Sphere(GeoShape):
    """Solid or hollow sphere centered at origin with ``0 <= r_min < r_max`` in nm."""

    def __init__(self, r_max: float, r_min: float = 0.0) -> None:
        rmax = float(r_max)
        rmin = float(r_min)
        if not (math.isfinite(rmax) and math.isfinite(rmin)):
            raise ValueError("Sphere radii must be finite")
        if rmax <= 0.0 or rmin < 0.0 or rmin >= rmax:
            raise ValueError(f"Sphere requires 0 <= r_min < r_max, got r_min={rmin}, r_max={rmax}")
        self.r_max = rmax
        self.r_min = rmin

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        b = np.array([self.r_max, self.r_max, self.r_max], dtype=np.float64)
        return (-b, b.copy())

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        r = float(np.linalg.norm(p))
        return (self.r_min - SURFACE_TOL_NM) <= r <= (self.r_max + SURFACE_TOL_NM)

    @staticmethod
    def _sphere_intervals(p: np.ndarray, d: np.ndarray, radius: float) -> list[tuple[float, float]]:
        b = float(np.dot(p, d))
        c = float(np.dot(p, p)) - radius * radius
        disc = b * b - c
        if disc < -1.0e-14:
            return []
        s = math.sqrt(max(0.0, disc))
        return [(-b - s, -b + s)]

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        ivs = self._sphere_intervals(p, d, self.r_max)
        if self.r_min > 0.0 and ivs:
            inner = self._sphere_intervals(p, d, self.r_min)
            ivs = _intervals_difference(ivs, inner)
        return _clip_intervals_positive(ivs)

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        r = float(np.linalg.norm(p))
        if inside:
            d_out = self.r_max - r
            if self.r_min > 0.0:
                return max(0.0, min(d_out, r - self.r_min))
            return max(0.0, d_out)
        if r > self.r_max:
            return max(0.0, r - self.r_max)
        if self.r_min > 0.0 and r < self.r_min:
            return max(0.0, self.r_min - r)
        return 0.0

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        r = float(np.linalg.norm(p))
        if r < 1.0e-15:
            return d.copy()
        unit = p / r
        if self.r_min > 0.0 and abs(r - self.r_min) < abs(r - self.r_max):
            return -unit
        return unit

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        subdiv = max(2, min(4, int(round(math.log2(max(resolution, 8)))) - 1))
        outer = trimesh.creation.icosphere(subdivisions=subdiv, radius=self.r_max)
        if self.r_min <= 0.0:
            return outer
        inner = trimesh.creation.icosphere(subdivisions=subdiv, radius=self.r_min)
        v_out = np.asarray(outer.vertices, dtype=np.float64)
        f_out = np.asarray(outer.faces, dtype=np.int64)
        v_in = np.asarray(inner.vertices, dtype=np.float64)
        f_in = np.asarray(inner.faces, dtype=np.int64)[:, ::-1] + len(v_out)
        return trimesh.Trimesh(
            vertices=np.vstack([v_out, v_in]),
            faces=np.vstack([f_out, f_in]),
            process=False,
        )


# ---------------------------------------------------------------------------
# Primitive 3: Tube (Cylinder / Hollow Tube / Azimuthal Sector)
# ---------------------------------------------------------------------------


class Tube(GeoShape):
    """Cylinder or hollow tube centered at origin along Z (full height ``dz`` in nm)."""

    def __init__(
        self,
        r_max: float,
        dz: float | None = None,
        r_min: float = 0.0,
        phi_min_deg: float = 0.0,
        phi_max_deg: float = 360.0,
        *,
        hz: float | None = None,
    ) -> None:
        if dz is None:
            if hz is None:
                raise TypeError("Tube requires either 'dz' or 'hz'")
            dz = 2.0 * float(hz)
        rmax, rmin, dz_f = float(r_max), float(r_min), float(dz)
        pmin, pmax = float(phi_min_deg), float(phi_max_deg)
        if not all(math.isfinite(x) for x in (rmax, rmin, dz_f, pmin, pmax)):
            raise ValueError("Tube parameters must be finite")
        if rmax <= 0.0 or rmin < 0.0 or rmin >= rmax:
            raise ValueError(f"Tube requires 0 <= r_min < r_max, got r_min={rmin}, r_max={rmax}")
        if dz_f <= 0.0:
            raise ValueError(f"Tube dz must be positive, got {dz_f}")
        dphi = pmax - pmin
        if dphi <= 0.0 or dphi > 360.0 + 1.0e-9:
            raise ValueError(f"Tube requires 0 < phi_max_deg - phi_min_deg <= 360, got {dphi}")

        self.r_max = rmax
        self.r_min = rmin
        self.dz = dz_f
        self.hz = 0.5 * dz_f
        self.phi_min_deg = pmin
        self.phi_max_deg = pmax
        self.phi_min_rad = math.radians(pmin)
        self.phi_max_rad = math.radians(pmax)
        self.is_full_phi = dphi >= 360.0 - 1.0e-9

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        if self.is_full_phi:
            return (
                np.array([-self.r_max, -self.r_max, -self.hz], dtype=np.float64),
                np.array([self.r_max, self.r_max, self.hz], dtype=np.float64),
            )
        # Compute exact XY bbox for phi sector
        angles = [self.phi_min_rad, self.phi_max_rad]
        k_start = math.floor(self.phi_min_rad / (0.5 * math.pi)) + 1
        k_end = math.ceil(self.phi_max_rad / (0.5 * math.pi))
        for k in range(k_start, k_end):
            cand = 0.5 * math.pi * k
            if self.phi_min_rad < cand < self.phi_max_rad:
                angles.append(cand)
        xs = [0.0] if self.r_min == 0.0 else []
        ys = [0.0] if self.r_min == 0.0 else []
        for a in angles:
            ca, sa = math.cos(a), math.sin(a)
            xs.append(self.r_max * ca)
            ys.append(self.r_max * sa)
            if self.r_min > 0.0:
                xs.append(self.r_min * ca)
                ys.append(self.r_min * sa)
        return (
            np.array([min(xs), min(ys), -self.hz], dtype=np.float64),
            np.array([max(xs), max(ys), self.hz], dtype=np.float64),
        )

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        if abs(float(p[2])) > self.hz + SURFACE_TOL_NM:
            return False
        r = math.hypot(float(p[0]), float(p[1]))
        if r < self.r_min - SURFACE_TOL_NM or r > self.r_max + SURFACE_TOL_NM:
            return False
        if not self.is_full_phi:
            return _point_in_phi_sector(
                float(p[0]), float(p[1]), self.phi_min_rad, self.phi_max_rad
            )
        return True

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        ivs = _slab_1d(float(p[2]), float(d[2]), -self.hz, self.hz)
        if not ivs:
            return []

        a = float(d[0] * d[0] + d[1] * d[1])
        b = 2.0 * float(p[0] * d[0] + p[1] * d[1])
        c_out = float(p[0] * p[0] + p[1] * p[1]) - self.r_max * self.r_max
        outer_ivs = _quadratic_leq_zero(a, b, c_out)
        ivs = _intervals_intersection(ivs, outer_ivs)
        if not ivs:
            return []

        if self.r_min > 0.0:
            c_in = float(p[0] * p[0] + p[1] * p[1]) - self.r_min * self.r_min
            inner_ivs = _quadratic_leq_zero(a, b, c_in)
            ivs = _intervals_difference(ivs, inner_ivs)
            if not ivs:
                return []

        if not self.is_full_phi:
            phi_ivs = _phi_wedge_intervals(
                float(p[0]), float(p[1]), float(d[0]), float(d[1]), self.phi_min_rad, self.phi_max_rad
            )
            ivs = _intervals_intersection(ivs, phi_ivs)

        return _clip_intervals_positive(ivs)

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        r = math.hypot(float(p[0]), float(p[1]))
        dz_dist = self.hz - abs(float(p[2]))
        if inside:
            d_rad = self.r_max - r
            if self.r_min > 0.0:
                d_rad = min(d_rad, r - self.r_min)
            s = min(dz_dist, d_rad)
            if not self.is_full_phi:
                n1x, n1y = -math.sin(self.phi_min_rad), math.cos(self.phi_min_rad)
                n2x, n2y = math.sin(self.phi_max_rad), -math.cos(self.phi_max_rad)
                d1 = abs(n1x * float(p[0]) + n1y * float(p[1]))
                d2 = abs(n2x * float(p[0]) + n2y * float(p[1]))
                s = min(s, d1, d2)
            return max(0.0, float(s))

        ez = max(0.0, abs(float(p[2])) - self.hz)
        er = 0.0
        if r > self.r_max:
            er = r - self.r_max
        elif self.r_min > 0.0 and r < self.r_min:
            er = self.r_min - r
        if self.is_full_phi:
            return float(math.hypot(er, ez))
        if _point_in_phi_sector(float(p[0]), float(p[1]), self.phi_min_rad, self.phi_max_rad):
            return float(math.hypot(er, ez))
        # Outside phi sector: conservative lower bound using radial plane distances
        n1x, n1y = -math.sin(self.phi_min_rad), math.cos(self.phi_min_rad)
        n2x, n2y = math.sin(self.phi_max_rad), -math.cos(self.phi_max_rad)
        d1 = max(0.0, -(n1x * float(p[0]) + n1y * float(p[1])))
        d2 = max(0.0, -(n2x * float(p[0]) + n2y * float(p[1])))
        ephi = min(d1, d2) if (self.phi_max_rad - self.phi_min_rad) > math.pi else max(d1, d2)
        return float(math.hypot(max(er, ephi), ez))

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        r = math.hypot(float(p[0]), float(p[1]))

        candidates: list[tuple[float, np.ndarray]] = []
        candidates.append((abs(float(p[2]) - self.hz), np.array([0.0, 0.0, 1.0])))
        candidates.append((abs(float(p[2]) + self.hz), np.array([0.0, 0.0, -1.0])))
        if r > 1.0e-15:
            ur = np.array([float(p[0]) / r, float(p[1]) / r, 0.0], dtype=np.float64)
            candidates.append((abs(r - self.r_max), ur))
            if self.r_min > 0.0:
                candidates.append((abs(r - self.r_min), -ur))
        if not self.is_full_phi:
            n_min = np.array([math.sin(self.phi_min_rad), -math.cos(self.phi_min_rad), 0.0])
            n_max = np.array([-math.sin(self.phi_max_rad), math.cos(self.phi_max_rad), 0.0])
            candidates.append((abs(float(np.dot(p, n_min))), n_min))
            candidates.append((abs(float(np.dot(p, n_max))), n_max))

        min_dist = min(c[0] for c in candidates)
        best_n = candidates[0][1]
        best_score = -INF_DIST
        for dist, cand in candidates:
            if dist <= min_dist + 1.0e-6:
                score = float(np.dot(cand, d)) if inside else -float(np.dot(cand, d))
                if score > best_score:
                    best_score = score
                    best_n = cand
        return best_n / float(np.linalg.norm(best_n))

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        return _build_conical_frustum_mesh(
            r_bot=self.r_max,
            r_top=self.r_max,
            dz=self.dz,
            r_in_bot=self.r_min,
            r_in_top=self.r_min,
            phi_min_deg=self.phi_min_deg,
            phi_max_deg=self.phi_max_deg,
            resolution=resolution,
        )


# ---------------------------------------------------------------------------
# Primitive 4: Cone (Solid or Hollow Frustum / Tapered Cone)
# ---------------------------------------------------------------------------


class Cone(GeoShape):
    """Conical frustum or tapered cone centered at origin along Z (full height ``dz`` in nm)."""

    def __init__(
        self,
        r_bot: float | None = None,
        r_top: float | None = None,
        dz: float | None = None,
        r_in_bot: float = 0.0,
        r_in_top: float = 0.0,
        phi_min_deg: float = 0.0,
        phi_max_deg: float = 360.0,
        *,
        r_min1: float | None = None,
        r_max1: float | None = None,
        r_min2: float | None = None,
        r_max2: float | None = None,
        hz: float | None = None,
    ) -> None:
        if r_bot is None and r_max1 is not None:
            r_bot = r_max1
        if r_top is None and r_max2 is not None:
            r_top = r_max2
        if r_min1 is not None:
            r_in_bot = r_min1
        if r_min2 is not None:
            r_in_top = r_min2
        if dz is None and hz is not None:
            dz = 2.0 * float(hz)
        if r_bot is None or r_top is None or dz is None:
            raise TypeError("Cone requires r_bot/r_max1, r_top/r_max2, and dz/hz")
        rb, rt, dz_f = float(r_bot), float(r_top), float(dz)
        rib, rit = float(r_in_bot), float(r_in_top)
        pmin, pmax = float(phi_min_deg), float(phi_max_deg)
        if not all(math.isfinite(x) for x in (rb, rt, dz_f, rib, rit, pmin, pmax)):
            raise ValueError("Cone parameters must be finite")
        if dz_f <= 0.0:
            raise ValueError(f"Cone dz must be positive, got {dz_f}")
        if rb < 0.0 or rt < 0.0 or (rb + rt) <= 0.0:
            raise ValueError(f"Cone requires r_bot >= 0, r_top >= 0, r_bot + r_top > 0, got ({rb}, {rt})")
        if rib < 0.0 or rit < 0.0 or rib > rb or rit > rt:
            raise ValueError(
                f"Cone inner radii must satisfy 0 <= r_in <= r_out, got in=({rib}, {rit}), out=({rb}, {rt})"
            )
        if (rb - rib) + (rt - rit) <= 0.0:
            raise ValueError("Cone must have positive wall thickness")
        dphi = pmax - pmin
        if dphi <= 0.0 or dphi > 360.0 + 1.0e-9:
            raise ValueError(f"Cone requires 0 < phi_max_deg - phi_min_deg <= 360, got {dphi}")

        self.r_bot = rb
        self.r_top = rt
        self.r_in_bot = rib
        self.r_in_top = rit
        self.dz = dz_f
        self.hz = 0.5 * dz_f
        self.phi_min_deg = pmin
        self.phi_max_deg = pmax
        self.phi_min_rad = math.radians(pmin)
        self.phi_max_rad = math.radians(pmax)
        self.is_full_phi = dphi >= 360.0 - 1.0e-9

        self._r0_out = 0.5 * (rb + rt)
        self._k_out = (rt - rb) / dz_f
        self._inv_norm_out = 1.0 / math.hypot(1.0, self._k_out)
        self._has_inner = (rib > 0.0) or (rit > 0.0)
        self._r0_in = 0.5 * (rib + rit)
        self._k_in = (rit - rib) / dz_f
        self._inv_norm_in = 1.0 / math.hypot(1.0, self._k_in)

    def _r_out_at(self, z: float) -> float:
        return self._r0_out + self._k_out * z

    def _r_in_at(self, z: float) -> float:
        return self._r0_in + self._k_in * z

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        rmax = max(self.r_bot, self.r_top)
        return (
            np.array([-rmax, -rmax, -self.hz], dtype=np.float64),
            np.array([rmax, rmax, self.hz], dtype=np.float64),
        )

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        z = float(p[2])
        if abs(z) > self.hz + SURFACE_TOL_NM:
            return False
        z_clamped = max(-self.hz, min(self.hz, z))
        r = math.hypot(float(p[0]), float(p[1]))
        r_out = self._r_out_at(z_clamped)
        r_in = self._r_in_at(z_clamped) if self._has_inner else 0.0
        tol_r = SURFACE_TOL_NM / self._inv_norm_out
        if r > r_out + tol_r:
            return False
        if self._has_inner and r < r_in - SURFACE_TOL_NM / self._inv_norm_in:
            return False
        if not self.is_full_phi:
            return _point_in_phi_sector(
                float(p[0]), float(p[1]), self.phi_min_rad, self.phi_max_rad
            )
        return True

    @staticmethod
    def _cone_quad_intervals(
        p: np.ndarray, d: np.ndarray, r0: float, k: float
    ) -> list[tuple[float, float]]:
        rz0 = r0 + k * float(p[2])
        kdz = k * float(d[2])
        a = float(d[0] * d[0] + d[1] * d[1]) - kdz * kdz
        b = 2.0 * (float(p[0] * d[0] + p[1] * d[1]) - rz0 * kdz)
        c = float(p[0] * p[0] + p[1] * p[1]) - rz0 * rz0
        return _quadratic_leq_zero(a, b, c)

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        z_ivs = _slab_1d(float(p[2]), float(d[2]), -self.hz, self.hz)
        if not z_ivs:
            return []

        out_ivs = self._cone_quad_intervals(p, d, self._r0_out, self._k_out)
        ivs = _intervals_intersection(z_ivs, out_ivs)
        if not ivs:
            return []

        if self._has_inner:
            in_ivs = self._cone_quad_intervals(p, d, self._r0_in, self._k_in)
            ivs = _intervals_difference(ivs, in_ivs)
            if not ivs:
                return []

        if not self.is_full_phi:
            phi_ivs = _phi_wedge_intervals(
                float(p[0]), float(p[1]), float(d[0]), float(d[1]), self.phi_min_rad, self.phi_max_rad
            )
            ivs = _intervals_intersection(ivs, phi_ivs)

        return _clip_intervals_positive(ivs)

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        z = float(p[2])
        r = math.hypot(float(p[0]), float(p[1]))
        r_out = self._r_out_at(z)
        if inside:
            dz_dist = self.hz - abs(z)
            d_out = (r_out - r) * self._inv_norm_out
            s = min(dz_dist, d_out)
            if self._has_inner:
                d_in = (r - self._r_in_at(z)) * self._inv_norm_in
                s = min(s, d_in)
            if not self.is_full_phi:
                n1x, n1y = -math.sin(self.phi_min_rad), math.cos(self.phi_min_rad)
                n2x, n2y = math.sin(self.phi_max_rad), -math.cos(self.phi_max_rad)
                s = min(
                    s,
                    abs(n1x * float(p[0]) + n1y * float(p[1])),
                    abs(n2x * float(p[0]) + n2y * float(p[1])),
                )
            return max(0.0, float(s))

        ez = max(0.0, abs(z) - self.hz)
        er = max(0.0, (r - r_out) * self._inv_norm_out)
        if self._has_inner and abs(z) <= self.hz:
            d_in_out = max(0.0, (self._r_in_at(z) - r) * self._inv_norm_in)
            er = max(er, d_in_out)
        return float(max(ez, er))

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        z = float(p[2])
        r = math.hypot(float(p[0]), float(p[1]))

        candidates: list[tuple[float, np.ndarray]] = [
            (abs(z - self.hz), np.array([0.0, 0.0, 1.0])),
            (abs(z + self.hz), np.array([0.0, 0.0, -1.0])),
        ]
        if r > 1.0e-15:
            ux, uy = float(p[0]) / r, float(p[1]) / r
            n_out = np.array([ux, uy, -self._k_out], dtype=np.float64) * self._inv_norm_out
            candidates.append((abs(r - self._r_out_at(z)) * self._inv_norm_out, n_out))
            if self._has_inner:
                n_in = np.array([-ux, -uy, self._k_in], dtype=np.float64) * self._inv_norm_in
                candidates.append((abs(r - self._r_in_at(z)) * self._inv_norm_in, n_in))
        if not self.is_full_phi:
            n_min = np.array([math.sin(self.phi_min_rad), -math.cos(self.phi_min_rad), 0.0])
            n_max = np.array([-math.sin(self.phi_max_rad), math.cos(self.phi_max_rad), 0.0])
            candidates.append((abs(float(np.dot(p, n_min))), n_min))
            candidates.append((abs(float(np.dot(p, n_max))), n_max))

        min_dist = min(c[0] for c in candidates)
        best_n = candidates[0][1]
        best_score = -INF_DIST
        for dist, cand in candidates:
            if dist <= min_dist + 1.0e-6:
                score = float(np.dot(cand, d)) if inside else -float(np.dot(cand, d))
                if score > best_score:
                    best_score = score
                    best_n = cand
        return best_n / float(np.linalg.norm(best_n))

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        return _build_conical_frustum_mesh(
            r_bot=self.r_bot,
            r_top=self.r_top,
            dz=self.dz,
            r_in_bot=self.r_in_bot,
            r_in_top=self.r_in_top,
            phi_min_deg=self.phi_min_deg,
            phi_max_deg=self.phi_max_deg,
            resolution=resolution,
        )


# ---------------------------------------------------------------------------
# Primitive 5: ExtrudedPolygon (2D Simple Polygon Extruded Along Z)
# ---------------------------------------------------------------------------


class ExtrudedPolygon(GeoShape):
    """Simple 2D polygon (convex or non-convex) extruded symmetrically along Z (``[-dz/2, +dz/2]``)."""

    def __init__(
        self,
        vertices_2d: ArrayLike | None = None,
        dz: float | None = None,
        *,
        vertices_xy: ArrayLike | None = None,
        hz: float | None = None,
    ) -> None:
        if vertices_2d is None and vertices_xy is not None:
            vertices_2d = vertices_xy
        if dz is None and hz is not None:
            dz = 2.0 * float(hz)
        if vertices_2d is None or dz is None:
            raise TypeError("ExtrudedPolygon requires vertices_2d/vertices_xy and dz/hz")
        dz_f = float(dz)
        if not math.isfinite(dz_f) or dz_f <= 0.0:
            raise ValueError(f"ExtrudedPolygon dz must be positive and finite, got {dz_f}")
        verts = np.asarray(vertices_2d, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
            raise ValueError(f"vertices_2d must have shape (N >= 3, 2), got {verts.shape}")
        if not np.all(np.isfinite(verts)):
            raise ValueError("vertices_2d must contain finite values")

        area = _polygon_signed_area_2d(verts)
        if abs(area) <= AREA_TOL_NM2:
            raise ValueError(f"ExtrudedPolygon has zero/degenerate area: {area}")

        # Auto-orient to CCW
        if area < 0.0:
            verts = verts[::-1].copy()
            area = -area
        else:
            verts = verts.copy()

        # Check non-zero edge lengths and non-self-intersection
        n = len(verts)
        for i in range(n):
            a = verts[i]
            b = verts[(i + 1) % n]
            if float(np.hypot(b[0] - a[0], b[1] - a[1])) <= 1.0e-12:
                raise ValueError(f"ExtrudedPolygon has zero-length edge at vertex {i}")

        for i in range(n):
            a = verts[i]
            b = verts[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = verts[j]
                d = verts[(j + 1) % n]
                if _segments_intersect_proper_2d(a, b, c, d):
                    raise ValueError(f"ExtrudedPolygon is self-intersecting between edges {i} and {j}")

        self.vertices_2d = verts
        self.area_2d = float(area)
        self.dz = dz_f
        self.hz = 0.5 * dz_f

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        xy_min = np.min(self.vertices_2d, axis=0)
        xy_max = np.max(self.vertices_2d, axis=0)
        return (
            np.array([xy_min[0], xy_min[1], -self.hz], dtype=np.float64),
            np.array([xy_max[0], xy_max[1], self.hz], dtype=np.float64),
        )

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        if abs(float(p[2])) > self.hz + SURFACE_TOL_NM:
            return False
        return _point_in_polygon_2d(float(p[0]), float(p[1]), self.vertices_2d)

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        z_ivs = _slab_1d(float(p[2]), float(d[2]), -self.hz, self.hz)
        if not z_ivs:
            return []
        zt0, zt1 = z_ivs[0]

        dxy_sq = float(d[0] * d[0] + d[1] * d[1])
        if dxy_sq < 1.0e-28:
            if _point_in_polygon_2d(float(p[0]), float(p[1]), self.vertices_2d):
                return _clip_intervals_positive([(zt0, zt1)])
            return []

        # Collect all line-edge crossings along 2D line p_xy + t * d_xy
        px, py = float(p[0]), float(p[1])
        dx, dy = float(d[0]), float(d[1])
        n = len(self.vertices_2d)
        crossings: list[float] = []
        for i in range(n):
            ax, ay = float(self.vertices_2d[i, 0]), float(self.vertices_2d[i, 1])
            bx, by = float(self.vertices_2d[(i + 1) % n, 0]), float(self.vertices_2d[(i + 1) % n, 1])
            ex, ey = bx - ax, by - ay
            denom = dx * ey - dy * ex
            if abs(denom) < 1.0e-18:
                continue
            qpx, qpy = ax - px, ay - py
            t = (qpx * ey - qpy * ex) / denom
            u = (qpx * dy - qpy * dx) / denom
            if -1.0e-9 <= u <= 1.0 + 1.0e-9:
                crossings.append(t)

        if not crossings:
            # Ray misses all edges (either completely outside or parallel-coincident)
            if math.isfinite(zt0) and math.isfinite(zt1):
                tm = 0.5 * (zt0 + zt1)
                if _point_in_polygon_2d(px + tm * dx, py + tm * dy, self.vertices_2d):
                    return _clip_intervals_positive([(zt0, zt1)])
            return []

        crossings.sort()
        # Deduplicate close crossings
        uniq: list[float] = [crossings[0]]
        for t in crossings[1:]:
            if abs(t - uniq[-1]) > 1.0e-8:
                uniq.append(t)

        poly_ivs: list[tuple[float, float]] = []
        for i in range(len(uniq) - 1):
            t0, t1 = uniq[i], uniq[i + 1]
            tm = 0.5 * (t0 + t1)
            if _point_in_polygon_2d(px + tm * dx, py + tm * dy, self.vertices_2d, tol=0.0):
                poly_ivs.append((t0, t1))

        poly_ivs = _merge_intervals(poly_ivs)
        ivs = _intervals_intersection(z_ivs, poly_ivs)
        return _clip_intervals_positive(ivs)

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        pxy = p[:2]
        n = len(self.vertices_2d)
        min_edge_d = INF_DIST
        for i in range(n):
            d_e = _point_to_segment_dist_2d(pxy, self.vertices_2d[i], self.vertices_2d[(i + 1) % n])
            if d_e < min_edge_d:
                min_edge_d = d_e
        if inside:
            return max(0.0, min(self.hz - abs(float(p[2])), min_edge_d))
        ez = max(0.0, abs(float(p[2])) - self.hz)
        exy = 0.0 if _point_in_polygon_2d(float(p[0]), float(p[1]), self.vertices_2d) else min_edge_d
        return float(math.hypot(exy, ez))

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        pxy = p[:2]
        candidates: list[tuple[float, np.ndarray]] = [
            (abs(float(p[2]) - self.hz), np.array([0.0, 0.0, 1.0])),
            (abs(float(p[2]) + self.hz), np.array([0.0, 0.0, -1.0])),
        ]
        n = len(self.vertices_2d)
        for i in range(n):
            a = self.vertices_2d[i]
            b = self.vertices_2d[(i + 1) % n]
            dist = _point_to_segment_dist_2d(pxy, a, b)
            ex, ey = float(b[0] - a[0]), float(b[1] - a[1])
            elen = math.hypot(ex, ey)
            # CCW polygon -> outward edge normal is (+ey, -ex, 0) / elen
            cand = np.array([ey / elen, -ex / elen, 0.0], dtype=np.float64)
            candidates.append((dist, cand))

        min_dist = min(c[0] for c in candidates)
        best_n = candidates[0][1]
        best_score = -INF_DIST
        for dist, cand in candidates:
            if dist <= min_dist + 1.0e-6:
                score = float(np.dot(cand, d)) if inside else -float(np.dot(cand, d))
                if score > best_score:
                    best_score = score
                    best_n = cand
        return best_n / float(np.linalg.norm(best_n))

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        n = len(self.vertices_2d)
        cap_tris = _triangulate_polygon_2d(self.vertices_2d)

        # Bottom ring: indices 0..n-1 at z = -hz; Top ring: indices n..2n-1 at z = +hz
        bot_v = np.column_stack([self.vertices_2d, np.full(n, -self.hz, dtype=np.float64)])
        top_v = np.column_stack([self.vertices_2d, np.full(n, +self.hz, dtype=np.float64)])
        vertices = np.vstack([bot_v, top_v])

        faces: list[np.ndarray] = []
        # Bottom cap (normal -z -> reverse CCW cap_tris)
        faces.append(cap_tris[:, ::-1])
        # Top cap (normal +z -> CCW shifted by +n)
        faces.append(cap_tris + n)
        # Sidewall quads (outward normal)
        side = np.empty((2 * n, 3), dtype=np.int64)
        for i in range(n):
            j = (i + 1) % n
            side[2 * i] = [i, j, n + j]
            side[2 * i + 1] = [i, n + j, n + i]
        faces.append(side)

        return trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), process=False)


# ---------------------------------------------------------------------------
# Boolean CSG: BoolOp & CompositeShape
# ---------------------------------------------------------------------------


class BoolOp(str, Enum):
    UNION = "union"
    SUBTRACTION = "subtraction"
    INTERSECTION = "intersection"


_CSG_OUTSIDE = 0
_CSG_INSIDE = 1
_CSG_COPLANAR_SAME = 2
_CSG_COPLANAR_OPP = 3

_CSG_PROBE_DIRS: tuple[np.ndarray, ...] = (
    np.array([0.3713906763541037, 0.5570860145311556, 0.7427813527082074], dtype=np.float64),
    np.array([-0.7071067811865475, 0.5773502691896258, -0.408248290463863], dtype=np.float64),
    np.array([0.2672612419124244, -0.8017837257372732, -0.5345224838248488], dtype=np.float64),
    np.array([-0.5345224838248488, -0.2672612419124244, 0.8017837257372732], dtype=np.float64),
)


def _csg_empty_mesh() -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=np.zeros((0, 3), dtype=np.float64),
        faces=np.zeros((0, 3), dtype=np.int64),
        process=False,
    )


def _csg_tri_geometry(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(v0, v1, v2, normals, plane_w, tri_min, tri_max)`` for non-degenerate faces."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    valid = norms > 1.0e-15
    if not np.all(valid):
        v0, v1, v2 = v0[valid], v1[valid], v2[valid]
        cross, norms = cross[valid], norms[valid]
    normals = cross / norms[:, None]
    plane_w = np.einsum("ij,ij->i", normals, v0)
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    return v0, v1, v2, normals, plane_w, tri_min, tri_max


def _csg_split_polygon_by_plane(
    poly: np.ndarray,
    normal: np.ndarray,
    w: float,
    eps: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Split a convex 3D polygon by plane ``normal . x = w`` into ``(front, back)``."""
    dists = poly @ normal - w
    n = len(poly)
    f_pts: list[np.ndarray] = []
    b_pts: list[np.ndarray] = []
    # Vertex types: 0 = coplanar, 1 = front, 2 = back
    vtypes = np.zeros(n, dtype=np.int8)
    vtypes[dists > eps] = 1
    vtypes[dists < -eps] = 2

    for i in range(n):
        j = (i + 1) % n
        ti = int(vtypes[i])
        tj = int(vtypes[j])
        vi = poly[i]
        vj = poly[j]
        if ti != 2:
            f_pts.append(vi)
        if ti != 1:
            b_pts.append(vi)
        if (ti | tj) == 3:
            denom = float(dists[j] - dists[i])
            t = -float(dists[i]) / denom if abs(denom) > 1.0e-30 else 0.5
            t = max(0.0, min(1.0, t))
            mid = vi + t * (vj - vi)
            f_pts.append(mid)
            b_pts.append(mid)

    def _clean_ring(pts: list[np.ndarray]) -> np.ndarray | None:
        if len(pts) < 3:
            return None
        dedup: list[np.ndarray] = [pts[0]]
        tol_sq = (1.0e-11 * max(1.0, abs(w))) ** 2
        for p in pts[1:]:
            diff = p - dedup[-1]
            if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) > tol_sq:
                dedup.append(p)
        if len(dedup) >= 2:
            diff = dedup[-1] - dedup[0]
            if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) <= tol_sq:
                dedup.pop()
        if len(dedup) < 3:
            return None
        arr = np.asarray(dedup, dtype=np.float64)
        # Verify non-degenerate area
        e1 = arr[1:-1] - arr[0]
        e2 = arr[2:] - arr[0]
        area2 = float(np.sum(np.linalg.norm(np.cross(e1, e2), axis=1)))
        if area2 <= 2.0 * AREA_TOL_NM2:
            return None
        return arr

    return _clean_ring(f_pts), _clean_ring(b_pts)


def _csg_find_aabb_overlap_pairs(
    min_a: np.ndarray,
    max_a: np.ndarray,
    min_b: np.ndarray,
    max_b: np.ndarray,
    pad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays ``(idx_a, idx_b)`` of overlapping AABB pairs within ``pad``."""
    na = len(min_a)
    nb = len(min_b)
    if na == 0 or nb == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Pre-filter to triangles overlapping the global bbox of the other mesh
    gb_min = np.min(min_b, axis=0) - pad
    gb_max = np.max(max_b, axis=0) + pad
    ga_min = np.min(min_a, axis=0) - pad
    ga_max = np.max(max_a, axis=0) + pad

    cand_a = np.nonzero(np.all((max_a >= gb_min) & (min_a <= gb_max), axis=1))[0]
    cand_b = np.nonzero(np.all((max_b >= ga_min) & (min_b <= ga_max), axis=1))[0]
    if len(cand_a) == 0 or len(cand_b) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    ma = min_a[cand_a] - pad
    xa = max_a[cand_a] + pad
    mb = min_b[cand_b]
    xb = max_b[cand_b]

    out_a: list[np.ndarray] = []
    out_b: list[np.ndarray] = []
    chunk = max(1, 200_000 // max(1, len(cand_b)))
    for start in range(0, len(cand_a), chunk):
        end = min(start + chunk, len(cand_a))
        ov = (
            (xa[start:end, None, 0] >= mb[None, :, 0])
            & (ma[start:end, None, 0] <= xb[None, :, 0])
            & (xa[start:end, None, 1] >= mb[None, :, 1])
            & (ma[start:end, None, 1] <= xb[None, :, 1])
            & (xa[start:end, None, 2] >= mb[None, :, 2])
            & (ma[start:end, None, 2] <= xb[None, :, 2])
        )
        la, lb = np.nonzero(ov)
        if len(la) > 0:
            out_a.append(cand_a[start + la])
            out_b.append(cand_b[lb])

    if not out_a:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(out_a), np.concatenate(out_b)


def _csg_split_mesh_by_other(
    v0_a: np.ndarray,
    v1_a: np.ndarray,
    v2_a: np.ndarray,
    norm_a: np.ndarray,
    w_a: np.ndarray,
    min_a: np.ndarray,
    max_a: np.ndarray,
    v0_b: np.ndarray,
    v1_b: np.ndarray,
    v2_b: np.ndarray,
    norm_b: np.ndarray,
    w_b: np.ndarray,
    min_b: np.ndarray,
    max_b: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    eps: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split each triangle of A along the planes of overlapping B triangles.

    Returns ``(polygons, polygon_normals)`` where every sub-polygon lies strictly
    inside, outside, or coplanar with B.
    """
    n_a = len(v0_a)
    adj: dict[int, list[int]] = {}
    for ia, ib in zip(pair_a.tolist(), pair_b.tolist(), strict=True):
        adj.setdefault(ia, []).append(ib)

    out_polys: list[np.ndarray] = []
    out_norms: list[np.ndarray] = []

    for i in range(n_a):
        tri = np.array([v0_a[i], v1_a[i], v2_a[i]], dtype=np.float64)
        na = norm_a[i]
        cand_js = adj.get(i)
        if not cand_js:
            out_polys.append(tri)
            out_norms.append(na)
            continue

        wa = float(w_a[i])
        polys: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(tri, min_a[i], max_a[i])]

        for j in cand_js:
            nb = norm_b[j]
            # Parallel/coplanar faces do not define a transverse cut line
            if abs(float(np.dot(na, nb))) > 1.0 - 1.0e-10:
                continue
            # B[j] must touch or cross plane(A[i])
            d0 = float(np.dot(na, v0_b[j])) - wa
            d1 = float(np.dot(na, v1_b[j])) - wa
            d2 = float(np.dot(na, v2_b[j])) - wa
            if min(d0, d1, d2) > eps or max(d0, d1, d2) < -eps:
                continue

            wb = float(w_b[j])
            bmin_j = min_b[j] - eps
            bmax_j = max_b[j] + eps

            next_polys: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for poly, pmin, pmax in polys:
                if (
                    pmax[0] < bmin_j[0]
                    or pmin[0] > bmax_j[0]
                    or pmax[1] < bmin_j[1]
                    or pmin[1] > bmax_j[1]
                    or pmax[2] < bmin_j[2]
                    or pmin[2] > bmax_j[2]
                ):
                    next_polys.append((poly, pmin, pmax))
                    continue

                dists = poly @ nb - wb
                if float(np.max(dists)) <= eps or float(np.min(dists)) >= -eps:
                    next_polys.append((poly, pmin, pmax))
                    continue

                fp, bp = _csg_split_polygon_by_plane(poly, nb, wb, eps)
                if fp is not None:
                    next_polys.append((fp, np.min(fp, axis=0), np.max(fp, axis=0)))
                if bp is not None:
                    next_polys.append((bp, np.min(bp, axis=0), np.max(bp, axis=0)))
            polys = next_polys
            if not polys:
                break

        for poly, _, _ in polys:
            out_polys.append(poly)
            out_norms.append(na)

    return out_polys, out_norms


def _csg_point_in_triangle_3d(
    p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, tol: float = 1.0e-5
) -> bool:
    """Barycentric containment test for a point lying on the triangle plane."""
    e0 = v1 - v0
    e1 = v2 - v0
    ep = p - v0
    d00 = float(np.dot(e0, e0))
    d01 = float(np.dot(e0, e1))
    d11 = float(np.dot(e1, e1))
    d20 = float(np.dot(ep, e0))
    d21 = float(np.dot(ep, e1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) <= 1.0e-30:
        return False
    inv = 1.0 / denom
    v = (d11 * d20 - d01 * d21) * inv
    w = (d00 * d21 - d01 * d20) * inv
    u = 1.0 - v - w
    return (u >= -tol) and (v >= -tol) and (w >= -tol)


def _csg_ortho_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, ref)
    u /= float(np.linalg.norm(u))
    v = np.cross(d, u)
    return u, v


def _csg_classify_polygons(
    polys: list[np.ndarray],
    poly_norms: list[np.ndarray],
    v0_t: np.ndarray,
    v1_t: np.ndarray,
    v2_t: np.ndarray,
    norm_t: np.ndarray,
    w_t: np.ndarray,
    min_t: np.ndarray,
    max_t: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Classify each sub-polygon as OUTSIDE / INSIDE / COPLANAR_SAME / COPLANAR_OPP w.r.t. target mesh."""
    m = len(polys)
    states = np.full(m, _CSG_OUTSIDE, dtype=np.int8)
    if m == 0 or len(v0_t) == 0:
        return states

    centroids = np.array([np.mean(p, axis=0) for p in polys], dtype=np.float64)
    pnorms = np.asarray(poly_norms, dtype=np.float64)

    gt_min = np.min(min_t, axis=0) - eps
    gt_max = np.max(max_t, axis=0) + eps
    in_bbox = np.nonzero(np.all((centroids >= gt_min) & (centroids <= gt_max), axis=1))[0]
    if len(in_bbox) == 0:
        return states

    # 1. Coplanar check against target triangles whose AABB contains the centroid
    remaining_list: list[int] = []
    min_t_pad = min_t - eps
    max_t_pad = max_t + eps
    for idx in in_bbox.tolist():
        c = centroids[idx]
        hit_t = np.nonzero(
            (c[0] >= min_t_pad[:, 0])
            & (c[0] <= max_t_pad[:, 0])
            & (c[1] >= min_t_pad[:, 1])
            & (c[1] <= max_t_pad[:, 1])
            & (c[2] >= min_t_pad[:, 2])
            & (c[2] <= max_t_pad[:, 2])
        )[0]
        is_cop = False
        if len(hit_t) > 0:
            dists = np.abs(norm_t[hit_t] @ c - w_t[hit_t])
            close_t = hit_t[dists <= eps]
            for j in close_t.tolist():
                dot_n = float(np.dot(pnorms[idx], norm_t[j]))
                if abs(dot_n) > 1.0 - 1.0e-5 and _csg_point_in_triangle_3d(c, v0_t[j], v1_t[j], v2_t[j]):
                    states[idx] = _CSG_COPLANAR_SAME if dot_n > 0.0 else _CSG_COPLANAR_OPP
                    is_cop = True
                    break
        if not is_cop:
            remaining_list.append(idx)

    if not remaining_list:
        return states

    # 2. Exact ray-parity point-in-mesh with 2D-projected AABB culling and multi-ray edge-graze retry
    e1_t = v1_t - v0_t
    e2_t = v2_t - v0_t
    pending = remaining_list

    for d_idx, d in enumerate(_CSG_PROBE_DIRS):
        if not pending:
            break
        strict = d_idx < len(_CSG_PROBE_DIRS) - 1
        u_ax, v_ax = _csg_ortho_basis(d)

        # Project target triangle vertices onto (u_ax, v_ax)
        u0 = v0_t @ u_ax
        u1 = v1_t @ u_ax
        u2 = v2_t @ u_ax
        vv0 = v0_t @ v_ax
        vv1 = v1_t @ v_ax
        vv2 = v2_t @ v_ax
        tri_umin = np.minimum(np.minimum(u0, u1), u2) - 1.0e-9
        tri_umax = np.maximum(np.maximum(u0, u1), u2) + 1.0e-9
        tri_vmin = np.minimum(np.minimum(vv0, vv1), vv2) - 1.0e-9
        tri_vmax = np.maximum(np.maximum(vv0, vv1), vv2) + 1.0e-9

        h = np.cross(d, e2_t)
        a_det = np.einsum("ij,ij->i", e1_t, h)
        non_par = np.abs(a_det) > 1.0e-14

        next_pending: list[int] = []
        for idx in pending:
            c = centroids[idx]
            cu = float(np.dot(c, u_ax))
            cv = float(np.dot(c, v_ax))
            cand = np.nonzero(
                non_par
                & (cu >= tri_umin)
                & (cu <= tri_umax)
                & (cv >= tri_vmin)
                & (cv <= tri_vmax)
            )[0]
            if len(cand) == 0:
                states[idx] = _CSG_OUTSIDE
                continue

            f_inv = 1.0 / a_det[cand]
            s = c - v0_t[cand]
            u_b = f_inv * np.einsum("ij,ij->i", s, h[cand])
            mask = (u_b >= -1.0e-9) & (u_b <= 1.0 + 1.0e-9)
            if not np.any(mask):
                states[idx] = _CSG_OUTSIDE
                continue

            cand = cand[mask]
            f_inv = f_inv[mask]
            s = s[mask]
            u_b = u_b[mask]

            q = np.cross(s, e1_t[cand])
            v_b = f_inv * (q @ d)
            mask2 = (v_b >= -1.0e-9) & ((u_b + v_b) <= 1.0 + 1.0e-9)
            if not np.any(mask2):
                states[idx] = _CSG_OUTSIDE
                continue

            cand = cand[mask2]
            f_inv = f_inv[mask2]
            q = q[mask2]
            u_b = u_b[mask2]
            v_b = v_b[mask2]

            t = f_inv * np.einsum("ij,ij->i", e2_t[cand], q)
            fwd = t > 0.0
            if not np.any(fwd):
                states[idx] = _CSG_OUTSIDE
                continue

            u_f = u_b[fwd]
            v_f = v_b[fwd]
            if strict and np.any((u_f < 1.0e-6) | (v_f < 1.0e-6) | ((u_f + v_f) > 1.0 - 1.0e-6)):
                next_pending.append(idx)
                continue

            states[idx] = _CSG_INSIDE if (int(np.count_nonzero(fwd)) & 1) == 1 else _CSG_OUTSIDE

        pending = next_pending

    return states


def _csg_weld_and_resolve_tjunctions(
    verts: np.ndarray, faces: np.ndarray, weld_eps: float, tj_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Weld close vertices via cKDTree, drop degenerate/duplicate faces, and split T-junctions."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    n_v = len(verts)
    parent = np.arange(n_v, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    tree = cKDTree(verts)
    for i, j in tree.query_pairs(r=weld_eps):
        ri, rj = _find(i), _find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    roots = np.array([_find(i) for i in range(n_v)], dtype=np.int64)
    uniq_roots, inv = np.unique(roots, return_inverse=True)
    # Average welded vertex positions for numerical symmetry
    new_v = np.zeros((len(uniq_roots), 3), dtype=np.float64)
    counts = np.zeros(len(uniq_roots), dtype=np.int64)
    np.add.at(new_v, inv, verts)
    np.add.at(counts, inv, 1)
    new_v /= counts[:, None]

    new_f = inv[faces]
    # Remove degenerate faces
    non_deg = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 0] != new_f[:, 2])
    new_f = new_f[non_deg]
    if len(new_f) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    # Filter near-zero area faces
    e1 = new_v[new_f[:, 1]] - new_v[new_f[:, 0]]
    e2 = new_v[new_f[:, 2]] - new_v[new_f[:, 0]]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    new_f = new_f[areas > AREA_TOL_NM2]
    if len(new_f) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    # Deduplicate faces with identical vertex set
    seen_tris: set[tuple[int, int, int]] = set()
    dedup_faces: list[tuple[int, int, int]] = []
    for f in new_f.tolist():
        key = tuple(sorted(f))
        if key not in seen_tris:
            seen_tris.add(key)
            dedup_faces.append((f[0], f[1], f[2]))
    faces_list = dedup_faces

    # T-junction resolution: split any unmatched directed edge that passes through a boundary vertex
    for _ in range(5):
        edge_counts: dict[tuple[int, int], int] = {}
        for a, b, c in faces_list:
            for u, v in ((a, b), (b, c), (c, a)):
                edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1

        unmatched: set[tuple[int, int]] = set()
        bverts: set[int] = set()
        for (u, v), cnt in edge_counts.items():
            if edge_counts.get((v, u), 0) != cnt:
                unmatched.add((u, v))
                bverts.add(u)
                bverts.add(v)
        if not unmatched:
            break

        bvert_arr = np.array(sorted(bverts), dtype=np.int64)
        bvert_pts = new_v[bvert_arr]
        tj_tol_sq = tj_tol * tj_tol

        did_split = False
        next_faces: list[tuple[int, int, int]] = []
        for a, b, c in faces_list:
            split_done = False
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                if (u, v) not in unmatched:
                    continue
                pu = new_v[u]
                pv = new_v[v]
                ab = pv - pu
                len_sq = float(np.dot(ab, ab))
                if len_sq <= 1.0e-24:
                    continue
                # Vectorized segment-point check against boundary vertices
                diff = bvert_pts - pu
                t = (diff @ ab) / len_sq
                cand_mask = (t > 1.0e-7) & (t < 1.0 - 1.0e-7) & (bvert_arr != u) & (bvert_arr != v) & (bvert_arr != opp)
                if not np.any(cand_mask):
                    continue
                c_idx = np.nonzero(cand_mask)[0]
                t_c = t[c_idx]
                proj = pu + t_c[:, None] * ab[None, :]
                dist_sq = np.sum((bvert_pts[c_idx] - proj) ** 2, axis=1)
                on_edge = c_idx[dist_sq <= tj_tol_sq]
                if len(on_edge) == 0:
                    continue

                order = np.argsort(t[on_edge])
                mid_verts = bvert_arr[on_edge[order]].tolist()
                chain = [u, *mid_verts, v]
                for k in range(len(chain) - 1):
                    next_faces.append((chain[k], chain[k + 1], opp))
                did_split = True
                split_done = True
                break
            if not split_done:
                next_faces.append((a, b, c))

        faces_list = next_faces
        if not did_split:
            break

    out_f = np.asarray(faces_list, dtype=np.int64)
    if len(out_f) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    # Compact unused vertices
    used_v, inv_u = np.unique(out_f.ravel(), return_inverse=True)
    return new_v[used_v], inv_u.reshape(-1, 3)


def _mesh_boolean_csg(
    mesh_a: trimesh.Trimesh, mesh_b: trimesh.Trimesh, op: BoolOp
) -> trimesh.Trimesh:
    """Exact pure-NumPy/SciPy 3D plane-splitting + T-junction-resolved CSG mesh boolean."""
    va = np.asarray(mesh_a.vertices, dtype=np.float64)
    fa = np.asarray(mesh_a.faces, dtype=np.int64)
    vb = np.asarray(mesh_b.vertices, dtype=np.float64)
    fb = np.asarray(mesh_b.faces, dtype=np.int64)

    if len(fa) == 0 and len(fb) == 0:
        return _csg_empty_mesh()
    if len(fa) == 0:
        return mesh_b.copy() if op == BoolOp.UNION else _csg_empty_mesh()
    if len(fb) == 0:
        return mesh_a.copy() if op in (BoolOp.UNION, BoolOp.SUBTRACTION) else _csg_empty_mesh()

    v0_a, v1_a, v2_a, norm_a, w_a, min_a, max_a = _csg_tri_geometry(va, fa)
    v0_b, v1_b, v2_b, norm_b, w_b, min_b, max_b = _csg_tri_geometry(vb, fb)

    if len(v0_a) == 0:
        return mesh_b.copy() if op == BoolOp.UNION else _csg_empty_mesh()
    if len(v0_b) == 0:
        return mesh_a.copy() if op in (BoolOp.UNION, BoolOp.SUBTRACTION) else _csg_empty_mesh()

    ga_min, ga_max = np.min(min_a, axis=0), np.max(max_a, axis=0)
    gb_min, gb_max = np.min(min_b, axis=0), np.max(max_b, axis=0)
    diag = max(float(np.linalg.norm(ga_max - ga_min)), float(np.linalg.norm(gb_max - gb_min)), 1.0)
    plane_eps = 1.0e-7 * diag

    # Fast path for disjoint bounding boxes
    if bool(np.any(ga_max < gb_min - plane_eps) or np.any(gb_max < ga_min - plane_eps)):
        if op == BoolOp.UNION:
            return trimesh.Trimesh(
                vertices=np.vstack([va, vb]),
                faces=np.vstack([fa, fb + len(va)]),
                process=False,
            )
        if op == BoolOp.SUBTRACTION:
            return mesh_a.copy()
        return _csg_empty_mesh()

    pair_a, pair_b = _csg_find_aabb_overlap_pairs(min_a, max_a, min_b, max_b, plane_eps)

    polys_a, norms_a = _csg_split_mesh_by_other(
        v0_a, v1_a, v2_a, norm_a, w_a, min_a, max_a,
        v0_b, v1_b, v2_b, norm_b, w_b, min_b, max_b,
        pair_a, pair_b, plane_eps,
    )
    polys_b, norms_b = _csg_split_mesh_by_other(
        v0_b, v1_b, v2_b, norm_b, w_b, min_b, max_b,
        v0_a, v1_a, v2_a, norm_a, w_a, min_a, max_a,
        pair_b, pair_a, plane_eps,
    )

    states_a = _csg_classify_polygons(
        polys_a, norms_a, v0_b, v1_b, v2_b, norm_b, w_b, min_b, max_b, plane_eps
    )
    states_b = _csg_classify_polygons(
        polys_b, norms_b, v0_a, v1_a, v2_a, norm_a, w_a, min_a, max_a, plane_eps
    )

    kept_polys: list[np.ndarray] = []
    if op == BoolOp.UNION:
        for p, st in zip(polys_a, states_a.tolist(), strict=True):
            if st in (_CSG_OUTSIDE, _CSG_COPLANAR_SAME):
                kept_polys.append(p)
        for p, st in zip(polys_b, states_b.tolist(), strict=True):
            if st == _CSG_OUTSIDE:
                kept_polys.append(p)
    elif op == BoolOp.SUBTRACTION:
        for p, st in zip(polys_a, states_a.tolist(), strict=True):
            if st in (_CSG_OUTSIDE, _CSG_COPLANAR_OPP):
                kept_polys.append(p)
        for p, st in zip(polys_b, states_b.tolist(), strict=True):
            if st == _CSG_INSIDE:
                kept_polys.append(p[::-1])
    else:  # INTERSECTION
        for p, st in zip(polys_a, states_a.tolist(), strict=True):
            if st in (_CSG_INSIDE, _CSG_COPLANAR_SAME):
                kept_polys.append(p)
        for p, st in zip(polys_b, states_b.tolist(), strict=True):
            if st == _CSG_INSIDE:
                kept_polys.append(p)

    if not kept_polys:
        return _csg_empty_mesh()

    # Fan-triangulate all kept convex polygons
    all_verts: list[np.ndarray] = []
    all_faces: list[list[int]] = []
    offset = 0
    for poly in kept_polys:
        k = len(poly)
        if k < 3:
            continue
        all_verts.append(poly)
        for idx in range(1, k - 1):
            all_faces.append([offset, offset + idx, offset + idx + 1])
        offset += k

    if not all_faces:
        return _csg_empty_mesh()

    verts_raw = np.vstack(all_verts)
    faces_raw = np.asarray(all_faces, dtype=np.int64)

    # Adaptive weld & T-junction tolerances
    e_lens = np.concatenate(
        [
            np.linalg.norm(v1_a - v0_a, axis=1),
            np.linalg.norm(v1_b - v0_b, axis=1),
        ]
    )
    pos_e = e_lens[e_lens > 1.0e-12]
    min_edge = float(np.min(pos_e)) if len(pos_e) > 0 else diag
    weld_eps = min(1.0e-6 * diag, 0.01 * min_edge)
    weld_eps = max(weld_eps, 1.0e-9)
    tj_tol = max(5.0 * weld_eps, 1.0e-5 * diag)

    verts_clean, faces_clean = _csg_weld_and_resolve_tjunctions(verts_raw, faces_raw, weld_eps, tj_tol)
    if len(faces_clean) == 0:
        return _csg_empty_mesh()
    return trimesh.Trimesh(vertices=verts_clean, faces=faces_clean, process=False)


class CompositeShape(GeoShape):
    """Boolean CSG combination of two ``GeoShape`` operands with optional right transform."""

    def __init__(
        self,
        left: GeoShape,
        right: GeoShape,
        op: BoolOp | str,
        right_transform: ArrayLike | None = None,
    ) -> None:
        if not isinstance(left, GeoShape) or not isinstance(right, GeoShape):
            raise TypeError("CompositeShape operands must be GeoShape instances")
        self.left = left
        self.right = right
        self.op = BoolOp(op) if isinstance(op, str) else op
        self.right_transform = _as_transform4x4(right_transform)
        self.inv_right_transform = np.linalg.inv(self.right_transform)
        self._rot_r = self.right_transform[:3, :3]
        self._trans_r = self.right_transform[:3, 3]
        self._inv_rot_r = self.inv_right_transform[:3, :3]
        self._normal_mat_r = self._inv_rot_r.T
        svals = np.linalg.svd(self._rot_r, compute_uv=False)
        self._min_sv = float(np.min(svals))

    @classmethod
    def union(
        cls,
        left: GeoShape,
        right: GeoShape,
        right_transform: ArrayLike | None = None,
    ) -> CompositeShape:
        return cls(left, right, BoolOp.UNION, right_transform=right_transform)

    @classmethod
    def subtract(
        cls,
        left: GeoShape,
        right: GeoShape,
        right_transform: ArrayLike | None = None,
    ) -> CompositeShape:
        return cls(left, right, BoolOp.SUBTRACTION, right_transform=right_transform)

    @classmethod
    def intersect(
        cls,
        left: GeoShape,
        right: GeoShape,
        right_transform: ArrayLike | None = None,
    ) -> CompositeShape:
        return cls(left, right, BoolOp.INTERSECTION, right_transform=right_transform)

    def _to_right_point(self, p: np.ndarray) -> np.ndarray:
        return self._inv_rot_r @ (p - self._trans_r)

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        a_min, a_max = self.left.bounding_box()
        if self.op == BoolOp.SUBTRACTION:
            return (a_min.copy(), a_max.copy())

        b_min, b_max = self.right.bounding_box()
        corners = np.array(
            [
                [x, y, z]
                for x in (b_min[0], b_max[0])
                for y in (b_min[1], b_max[1])
                for z in (b_min[2], b_max[2])
            ],
            dtype=np.float64,
        )
        t_corners = (corners @ self._rot_r.T) + self._trans_r
        rb_min = np.min(t_corners, axis=0)
        rb_max = np.max(t_corners, axis=0)

        if self.op == BoolOp.UNION:
            return (np.minimum(a_min, rb_min), np.maximum(a_max, rb_max))
        # INTERSECTION
        i_min = np.maximum(a_min, rb_min)
        i_max = np.minimum(a_max, rb_max)
        i_max = np.maximum(i_min, i_max)
        return (i_min, i_max)

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        in_a = self.left.contains(p)
        in_b = self.right.contains(self._to_right_point(p))
        if self.op == BoolOp.UNION:
            return in_a or in_b
        if self.op == BoolOp.SUBTRACTION:
            return in_a and not in_b
        return in_a and in_b

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")

        iv_a = self.left.ray_intervals(p, d)
        p_b = self._to_right_point(p)
        d_b_raw = self._inv_rot_r @ d
        scale = float(np.linalg.norm(d_b_raw))
        d_b = d_b_raw / scale
        iv_b_local = self.right.ray_intervals(p_b, d_b)
        iv_b = [(a / scale, b / scale) for a, b in iv_b_local]

        if self.op == BoolOp.UNION:
            res = _intervals_union(iv_a, iv_b)
        elif self.op == BoolOp.SUBTRACTION:
            res = _intervals_difference(iv_a, iv_b)
        else:
            res = _intervals_intersection(iv_a, iv_b)
        return _clip_intervals_positive(res)

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        p_b = self._to_right_point(p)
        in_a = self.left.contains(p)
        in_b = self.right.contains(p_b)
        sa = self.left.safety(p, in_a)
        sb = self.right.safety(p_b, in_b) * self._min_sv

        if self.op == BoolOp.UNION:
            if inside:
                if in_a and not in_b:
                    return sa
                if in_b and not in_a:
                    return sb
                return max(sa, sb)
            return min(sa, sb)

        if self.op == BoolOp.SUBTRACTION:
            if inside:
                return min(sa, sb)
            if not in_a:
                return sa
            return min(sa, sb)

        # INTERSECTION
        if inside:
            return min(sa, sb)
        if not in_a and in_b:
            return sa
        if in_a and not in_b:
            return sb
        return max(sa, sb)

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        p_b = self._to_right_point(p)
        d_b_raw = self._inv_rot_r @ d
        d_b = d_b_raw / float(np.linalg.norm(d_b_raw))

        in_a = self.left.contains(p)
        in_b = self.right.contains(p_b)
        sa = self.left.safety(p, in_a)
        sb = self.right.safety(p_b, in_b) * self._min_sv

        if sa <= sb:
            return self.left.normal(p, d, in_a)

        n_b_local = self.right.normal(p_b, d_b, in_b)
        n_b = self._normal_mat_r @ n_b_local
        n_b = n_b / float(np.linalg.norm(n_b))
        if self.op == BoolOp.SUBTRACTION:
            return -n_b
        return n_b

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        mesh_a = self.left.to_trimesh(resolution=resolution)
        mesh_b = self.right.to_trimesh(resolution=resolution).copy()
        if not np.allclose(self.right_transform, np.eye(4)):
            mesh_b.apply_transform(self.right_transform)

        # Optional fast path when manifold3d is installed
        try:
            import manifold3d  # noqa: F401

            if self.op == BoolOp.UNION:
                res = trimesh.boolean.union([mesh_a, mesh_b], engine="manifold")
            elif self.op == BoolOp.SUBTRACTION:
                res = trimesh.boolean.difference([mesh_a, mesh_b], engine="manifold")
            else:
                res = trimesh.boolean.intersection([mesh_a, mesh_b], engine="manifold")
            if isinstance(res, trimesh.Trimesh):
                return res
        except Exception:
            pass

        # Exact pure-NumPy/SciPy 3D plane-splitting CSG mesh boolean fallback
        return _mesh_boolean_csg(mesh_a, mesh_b, self.op)


# ---------------------------------------------------------------------------
# TessellatedMesh (STL / OBJ / Arbitrary Triangle Mesh)
# ---------------------------------------------------------------------------


class TessellatedMesh(GeoShape):
    """Arbitrary triangulated 3D surface mesh with vectorized pure-NumPy ray & safety queries."""

    def __init__(
        self,
        vertices: ArrayLike,
        faces: ArrayLike,
        validate: bool = True,
    ) -> None:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)

        if validate:
            if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 3:
                raise ValueError(f"vertices must have shape (V >= 3, 3), got {v.shape}")
            if not np.all(np.isfinite(v)):
                raise ValueError("vertices must contain only finite values")
            if f.ndim != 2 or f.shape[1] != 3 or f.shape[0] < 1:
                raise ValueError(f"faces must have shape (F >= 1, 3), got {f.shape}")
            if int(np.min(f)) < 0 or int(np.max(f)) >= len(v):
                raise ValueError("face indices out of range for vertices array")
            if np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])):
                raise ValueError("faces contain duplicate vertex indices")

        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        norms = np.linalg.norm(cross, axis=1)
        areas = 0.5 * norms
        if validate and np.any(areas <= AREA_TOL_NM2):
            n_bad = int(np.sum(areas <= AREA_TOL_NM2))
            raise ValueError(f"TessellatedMesh contains {n_bad} degenerate/zero-area triangle(s)")

        safe_norms = np.where(norms > 1.0e-30, norms, 1.0)
        face_normals = cross / safe_norms[:, None]

        self.vertices = v.copy()
        self.faces = f.copy()
        self._v0 = v0.copy()
        self._v1 = v1.copy()
        self._v2 = v2.copy()
        self._e1 = e1.copy()
        self._e2 = e2.copy()
        self.face_normals = face_normals
        self._bbox_min = np.min(v, axis=0)
        self._bbox_max = np.max(v, axis=0)

    @classmethod
    def from_trimesh(cls, mesh: trimesh.Trimesh, validate: bool = True) -> TessellatedMesh:
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected trimesh.Trimesh, got {type(mesh).__name__}")
        return cls(mesh.vertices, mesh.faces, validate=validate)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        file_type: str | None = None,
        validate: bool = True,
    ) -> TessellatedMesh:
        loaded = trimesh.load(str(path), file_type=file_type, force="mesh")
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise ValueError(f"No triangle meshes found in {path}")
            loaded = trimesh.util.concatenate(geoms)
        return cls.from_trimesh(loaded, validate=validate)

    def export(self, path: str | Path, file_type: str | None = None) -> None:
        mesh = self.to_trimesh()
        mesh.export(str(path), file_type=file_type)

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        return (self._bbox_min.copy(), self._bbox_max.copy())

    def _ray_intersect_faces(
        self, pos: np.ndarray, direction: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized Möller-Trumbore returning sorted (t_hits, face_indices) for all t."""
        h = np.cross(direction, self._e2)
        a = np.einsum("ij,ij->i", self._e1, h)
        valid = np.abs(a) > 1.0e-14
        if not np.any(valid):
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

        idx = np.nonzero(valid)[0]
        inv_a = 1.0 / a[idx]
        s = pos - self._v0[idx]
        u = inv_a * np.einsum("ij,ij->i", s, h[idx])
        ok = (u >= -1.0e-9) & (u <= 1.0 + 1.0e-9)
        idx = idx[ok]
        if len(idx) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

        inv_a = inv_a[ok]
        s = s[ok]
        u = u[ok]
        q = np.cross(s, self._e1[idx])
        v = inv_a * np.einsum("ij,j->i", q, direction)
        ok2 = (v >= -1.0e-9) & ((u + v) <= 1.0 + 1.0e-9)
        idx = idx[ok2]
        if len(idx) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

        t = inv_a[ok2] * np.einsum("ij,ij->i", self._e2[idx], q[ok2])
        order = np.argsort(t)
        return t[order], idx[order]

    def contains(self, point: ArrayLike) -> bool:
        p = _as_vec3(point, "point")
        if np.any(p < self._bbox_min - SURFACE_TOL_NM) or np.any(p > self._bbox_max + SURFACE_TOL_NM):
            return False

        # On-surface check
        d2 = _point_to_triangles_dist_sq(p, self._v0, self._v1, self._v2)
        if float(np.min(d2)) <= SURFACE_TOL_NM * SURFACE_TOL_NM:
            return True

        # Odd-parity ray cast along deterministic irrational direction
        probe = np.array([0.3713906763541037, 0.5570860145311556, 0.7427813527082074])
        t_hits, _ = self._ray_intersect_faces(p, probe)
        pos_hits = t_hits[t_hits > 1.0e-9]
        if len(pos_hits) == 0:
            return False
        # Deduplicate hits landing on shared triangle edges
        dedup = [float(pos_hits[0])]
        for tv in pos_hits[1:]:
            if abs(float(tv) - dedup[-1]) > 1.0e-7:
                dedup.append(float(tv))
        return (len(dedup) % 2) == 1

    def ray_intervals(self, pos: ArrayLike, direction: ArrayLike) -> list[tuple[float, float]]:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        t_hits, _ = self._ray_intersect_faces(p, d)
        if len(t_hits) == 0:
            return []

        dedup = [float(t_hits[0])]
        for tv in t_hits[1:]:
            if abs(float(tv) - dedup[-1]) > 1.0e-7:
                dedup.append(float(tv))

        ivs: list[tuple[float, float]] = []
        for i in range(len(dedup) - 1):
            t0, t1 = dedup[i], dedup[i + 1]
            tm = 0.5 * (t0 + t1)
            if self.contains(p + tm * d):
                ivs.append((t0, t1))
        return _clip_intervals_positive(_merge_intervals(ivs))

    def safety(self, pos: ArrayLike, inside: bool) -> float:
        p = _as_vec3(pos, "pos")
        d2 = _point_to_triangles_dist_sq(p, self._v0, self._v1, self._v2)
        return float(math.sqrt(max(0.0, float(np.min(d2)))))

    def normal(self, pos: ArrayLike, direction: ArrayLike, inside: bool) -> np.ndarray:
        p = _as_vec3(pos, "pos")
        d = _as_unit_dir(direction, "direction")
        d2 = _point_to_triangles_dist_sq(p, self._v0, self._v1, self._v2)
        min_d2 = float(np.min(d2))
        tol_d2 = (math.sqrt(max(0.0, min_d2)) + 1.0e-6) ** 2
        candidates = np.nonzero(d2 <= tol_d2)[0]
        best_n = self.face_normals[int(candidates[0])]
        best_score = -INF_DIST
        for idx in candidates:
            cand = self.face_normals[int(idx)]
            score = float(np.dot(cand, d)) if inside else -float(np.dot(cand, d))
            if score > best_score:
                best_score = score
                best_n = cand
        return best_n.copy()

    def to_trimesh(self, resolution: int = 32) -> trimesh.Trimesh:
        return trimesh.Trimesh(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            process=False,
        )


__all__ = [
    "AREA_TOL_NM2",
    "BoolOp",
    "Box",
    "CompositeShape",
    "Cone",
    "ExtrudedPolygon",
    "GeoShape",
    "INF_DIST",
    "SURFACE_TOL_NM",
    "Sphere",
    "TessellatedMesh",
    "Tube",
]
