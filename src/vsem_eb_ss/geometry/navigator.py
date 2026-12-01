"""Flat triangle-buffer geometry compiler and Numba BVH ray/boundary navigator.

All hot traversal buffers in ``CompiledGeometry`` are contiguous NumPy numeric arrays
with zero Python objects, enabling both local Numba ``@njit`` CPU execution and
direct ``numba.cuda.to_device()`` transfer for M4 GPU wavefront transport.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.materials import GeoMedium

# ---------------------------------------------------------------------------
# CompiledGeometry (Flat, Contiguous, GPU/CPU-Ready)
# ---------------------------------------------------------------------------


@dataclass
class CompiledGeometry:
    """Flat BVH-indexed triangle geometry suitable for Numba ``@njit`` and ``@cuda.jit``."""

    # Triangle buffers (reordered into BVH leaf-contiguous order)
    tri_v0: np.ndarray  # float64[N_tri, 3]
    tri_v1: np.ndarray  # float64[N_tri, 3]
    tri_v2: np.ndarray  # float64[N_tri, 3]
    tri_normal: np.ndarray  # float64[N_tri, 3]
    tri_node_id: np.ndarray  # int32[N_tri]
    tri_medium_in: np.ndarray  # int32[N_tri]
    tri_medium_out: np.ndarray  # int32[N_tri]

    # Flattened BVH AABB tree
    bvh_bbox_min: np.ndarray  # float64[N_bvh, 3]
    bvh_bbox_max: np.ndarray  # float64[N_bvh, 3]
    bvh_left: np.ndarray  # int32[N_bvh]
    bvh_right: np.ndarray  # int32[N_bvh]
    bvh_tri_start: np.ndarray  # int32[N_bvh]
    bvh_tri_count: np.ndarray  # int32[N_bvh]

    # Per-GeoNode metadata arrays
    node_parent_id: np.ndarray  # int32[N_nodes]
    node_depth: np.ndarray  # int32[N_nodes]
    node_medium_id: np.ndarray  # int32[N_nodes]
    node_is_sensitive: np.ndarray  # bool_[N_nodes]
    node_detector_id: np.ndarray  # int32[N_nodes]
    node_segment_id: np.ndarray  # int32[N_nodes]
    node_bias_voltage_V: np.ndarray  # float64[N_nodes]
    node_is_floating: np.ndarray  # bool_[N_nodes]
    node_role: np.ndarray  # int32[N_nodes]
    node_bbox_min: np.ndarray  # float64[N_nodes, 3]
    node_bbox_max: np.ndarray  # float64[N_nodes, 3]

    # Global bounds and push tolerance
    world_bbox_min: np.ndarray  # float64[3]
    world_bbox_max: np.ndarray  # float64[3]
    epsil_nm: float

    # Cold Python metadata (never passed into @njit / @cuda.jit kernels)
    node_paths: tuple[str, ...]
    medium_map: dict[int, GeoMedium]

    @property
    def n_triangles(self) -> int:
        return int(self.tri_v0.shape[0])

    @property
    def n_bvh_nodes(self) -> int:
        return int(self.bvh_left.shape[0])

    @property
    def n_geo_nodes(self) -> int:
        return int(self.node_medium_id.shape[0])


# ---------------------------------------------------------------------------
# BVH Construction (Median Split on Longest Centroid Axis)
# ---------------------------------------------------------------------------


def _build_bvh(
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    max_leaf_tris: int = 4,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build a flat binary BVH and return ``(perm, bmin, bmax, left, right, start, count)``."""
    n_tri = int(tri_v0.shape[0])
    if n_tri == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.array([-1], dtype=np.int32),
            np.array([-1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )

    tri_min = np.minimum(np.minimum(tri_v0, tri_v1), tri_v2)
    tri_max = np.maximum(np.maximum(tri_v0, tri_v1), tri_v2)
    centroids = (tri_v0 + tri_v1 + tri_v2) / 3.0
    perm = np.arange(n_tri, dtype=np.int64)

    bmin_list: list[np.ndarray] = []
    bmax_list: list[np.ndarray] = []
    left_list: list[int] = []
    right_list: list[int] = []
    start_list: list[int] = []
    count_list: list[int] = []

    def build_node(start: int, end: int, depth: int) -> int:
        node_idx = len(bmin_list)
        sub = perm[start:end]
        nmin = np.min(tri_min[sub], axis=0)
        nmax = np.max(tri_max[sub], axis=0)
        bmin_list.append(nmin)
        bmax_list.append(nmax)
        left_list.append(-1)
        right_list.append(-1)
        start_list.append(0)
        count_list.append(0)

        cnt = end - start
        if cnt <= max_leaf_tris or depth >= 56:
            start_list[node_idx] = start
            count_list[node_idx] = cnt
            return node_idx

        c_sub = centroids[sub]
        c_min = np.min(c_sub, axis=0)
        c_max = np.max(c_sub, axis=0)
        ext = c_max - c_min
        axis = int(np.argmax(ext))

        mid = start + cnt // 2
        if ext[axis] > 1.0e-15:
            order = np.argpartition(c_sub[:, axis], cnt // 2)
            perm[start:end] = sub[order]

        l_idx = build_node(start, mid, depth + 1)
        r_idx = build_node(mid, end, depth + 1)
        left_list[node_idx] = l_idx
        right_list[node_idx] = r_idx
        return node_idx

    build_node(0, n_tri, 0)

    return (
        perm,
        np.ascontiguousarray(bmin_list, dtype=np.float64),
        np.ascontiguousarray(bmax_list, dtype=np.float64),
        np.ascontiguousarray(left_list, dtype=np.int32),
        np.ascontiguousarray(right_list, dtype=np.int32),
        np.ascontiguousarray(start_list, dtype=np.int32),
        np.ascontiguousarray(count_list, dtype=np.int32),
    )


def compile_geometry(
    manager: GeoManager,
    resolution: int = 32,
    epsil_nm: float = 1.0e-4,
) -> CompiledGeometry:
    """Compile a ``GeoManager`` volume hierarchy into a flat BVH-indexed ``CompiledGeometry``."""
    if manager.top_volume is None:
        raise ValueError("GeoManager has no top_volume set")
    if not math.isfinite(epsil_nm) or epsil_nm <= 0.0:
        raise ValueError(f"epsil_nm must be a finite positive float, got {epsil_nm}")

    nodes = manager.get_all_nodes()
    n_nodes = len(nodes)

    node_parent_id = np.full(n_nodes, -1, dtype=np.int32)
    node_depth = np.zeros(n_nodes, dtype=np.int32)
    node_medium_id = np.zeros(n_nodes, dtype=np.int32)
    node_is_sensitive = np.zeros(n_nodes, dtype=np.bool_)
    node_detector_id = np.full(n_nodes, -1, dtype=np.int32)
    node_segment_id = np.zeros(n_nodes, dtype=np.int32)
    node_bias_voltage_V = np.zeros(n_nodes, dtype=np.float64)
    node_is_floating = np.zeros(n_nodes, dtype=np.bool_)
    node_role = np.zeros(n_nodes, dtype=np.int32)
    node_bbox_min = np.zeros((n_nodes, 3), dtype=np.float64)
    node_bbox_max = np.zeros((n_nodes, 3), dtype=np.float64)
    node_paths: list[str] = []

    v0_chunks: list[np.ndarray] = []
    v1_chunks: list[np.ndarray] = []
    v2_chunks: list[np.ndarray] = []
    n_chunks: list[np.ndarray] = []
    nid_chunks: list[np.ndarray] = []
    min_chunks: list[np.ndarray] = []
    mout_chunks: list[np.ndarray] = []

    for node in nodes:
        nid = node.node_id
        med = node.volume.medium
        node_paths.append(node.physical_path)
        node_medium_id[nid] = med.medium_id
        node_is_sensitive[nid] = bool(med.is_sensitive_detector)
        node_detector_id[nid] = int(med.detector_id)
        node_segment_id[nid] = int(node.metadata.get("segment_id", 0))
        node_bias_voltage_V[nid] = float(med.bias_voltage_V)
        node_is_floating[nid] = bool(med.is_floating_conductor)
        default_role = 0 if med.material.name.lower() == "vacuum" else 1
        node_role[nid] = int(node.metadata.get("role", default_role))

        if node.parent is not None:
            node_parent_id[nid] = node.parent.node_id
            node_depth[nid] = node_depth[node.parent.node_id] + 1
            parent_med_id = node.parent.volume.medium.medium_id
        else:
            node_parent_id[nid] = -1
            node_depth[nid] = 0
            parent_med_id = -1

        mesh = node.volume.shape.to_trimesh(resolution=resolution)
        v_local = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(faces) == 0:
            bmin, bmax = node.world_bounding_box()
            node_bbox_min[nid] = bmin
            node_bbox_max[nid] = bmax
            continue

        t_mat = node.local_to_world
        v_world = (v_local @ t_mat[:3, :3].T) + t_mat[:3, 3]
        if float(np.linalg.det(t_mat[:3, :3])) < 0.0:
            faces = faces[:, ::-1]

        node_bbox_min[nid] = np.min(v_world, axis=0)
        node_bbox_max[nid] = np.max(v_world, axis=0)

        fv0 = v_world[faces[:, 0]]
        fv1 = v_world[faces[:, 1]]
        fv2 = v_world[faces[:, 2]]
        cross = np.cross(fv1 - fv0, fv2 - fv0)
        lens = np.linalg.norm(cross, axis=1)
        valid = lens > 1.0e-18
        if not np.any(valid):
            continue

        fv0 = fv0[valid]
        fv1 = fv1[valid]
        fv2 = fv2[valid]
        fnorm = cross[valid] / lens[valid, None]
        k = len(fv0)

        v0_chunks.append(fv0)
        v1_chunks.append(fv1)
        v2_chunks.append(fv2)
        n_chunks.append(fnorm)
        nid_chunks.append(np.full(k, nid, dtype=np.int32))
        min_chunks.append(np.full(k, med.medium_id, dtype=np.int32))
        mout_chunks.append(np.full(k, parent_med_id, dtype=np.int32))

    if v0_chunks:
        tri_v0 = np.vstack(v0_chunks)
        tri_v1 = np.vstack(v1_chunks)
        tri_v2 = np.vstack(v2_chunks)
        tri_normal = np.vstack(n_chunks)
        tri_node_id = np.concatenate(nid_chunks)
        tri_medium_in = np.concatenate(min_chunks)
        tri_medium_out = np.concatenate(mout_chunks)
    else:
        tri_v0 = np.zeros((0, 3), dtype=np.float64)
        tri_v1 = np.zeros((0, 3), dtype=np.float64)
        tri_v2 = np.zeros((0, 3), dtype=np.float64)
        tri_normal = np.zeros((0, 3), dtype=np.float64)
        tri_node_id = np.zeros(0, dtype=np.int32)
        tri_medium_in = np.zeros(0, dtype=np.int32)
        tri_medium_out = np.zeros(0, dtype=np.int32)

    perm, bvh_bmin, bvh_bmax, bvh_left, bvh_right, bvh_start, bvh_count = _build_bvh(
        tri_v0, tri_v1, tri_v2, max_leaf_tris=4
    )

    if len(perm) > 0:
        tri_v0 = np.ascontiguousarray(tri_v0[perm], dtype=np.float64)
        tri_v1 = np.ascontiguousarray(tri_v1[perm], dtype=np.float64)
        tri_v2 = np.ascontiguousarray(tri_v2[perm], dtype=np.float64)
        tri_normal = np.ascontiguousarray(tri_normal[perm], dtype=np.float64)
        tri_node_id = np.ascontiguousarray(tri_node_id[perm], dtype=np.int32)
        tri_medium_in = np.ascontiguousarray(tri_medium_in[perm], dtype=np.int32)
        tri_medium_out = np.ascontiguousarray(tri_medium_out[perm], dtype=np.int32)

    world_bmin = np.ascontiguousarray(node_bbox_min[0], dtype=np.float64)
    world_bmax = np.ascontiguousarray(node_bbox_max[0], dtype=np.float64)

    return CompiledGeometry(
        tri_v0=tri_v0,
        tri_v1=tri_v1,
        tri_v2=tri_v2,
        tri_normal=tri_normal,
        tri_node_id=tri_node_id,
        tri_medium_in=tri_medium_in,
        tri_medium_out=tri_medium_out,
        bvh_bbox_min=bvh_bmin,
        bvh_bbox_max=bvh_bmax,
        bvh_left=bvh_left,
        bvh_right=bvh_right,
        bvh_tri_start=bvh_start,
        bvh_tri_count=bvh_count,
        node_parent_id=np.ascontiguousarray(node_parent_id, dtype=np.int32),
        node_depth=np.ascontiguousarray(node_depth, dtype=np.int32),
        node_medium_id=np.ascontiguousarray(node_medium_id, dtype=np.int32),
        node_is_sensitive=np.ascontiguousarray(node_is_sensitive, dtype=np.bool_),
        node_detector_id=np.ascontiguousarray(node_detector_id, dtype=np.int32),
        node_segment_id=np.ascontiguousarray(node_segment_id, dtype=np.int32),
        node_bias_voltage_V=np.ascontiguousarray(node_bias_voltage_V, dtype=np.float64),
        node_is_floating=np.ascontiguousarray(node_is_floating, dtype=np.bool_),
        node_role=np.ascontiguousarray(node_role, dtype=np.int32),
        node_bbox_min=np.ascontiguousarray(node_bbox_min, dtype=np.float64),
        node_bbox_max=np.ascontiguousarray(node_bbox_max, dtype=np.float64),
        world_bbox_min=world_bmin,
        world_bbox_max=world_bmax,
        epsil_nm=float(epsil_nm),
        node_paths=tuple(node_paths),
        medium_map=dict(manager.media.items()),
    )


# ---------------------------------------------------------------------------
# Numba @njit Core Kernels (Exported for M4 Transport Reuse)
# ---------------------------------------------------------------------------


@njit
def _ray_aabb_intersect(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    bmin: np.ndarray,
    bmax: np.ndarray,
    t_min: float,
    t_max: float,
) -> bool:
    """Slab-method ray-AABB intersection with zero-direction guard."""
    tmin = t_min
    tmax = t_max

    # X slab
    if abs(dx) < 1.0e-30:
        if ox < bmin[0] or ox > bmax[0]:
            return False
    else:
        inv = 1.0 / dx
        t0 = (bmin[0] - ox) * inv
        t1 = (bmax[0] - ox) * inv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False

    # Y slab
    if abs(dy) < 1.0e-30:
        if oy < bmin[1] or oy > bmax[1]:
            return False
    else:
        inv = 1.0 / dy
        t0 = (bmin[1] - oy) * inv
        t1 = (bmax[1] - oy) * inv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False

    # Z slab
    if abs(dz) < 1.0e-30:
        if oz < bmin[2] or oz > bmax[2]:
            return False
    else:
        inv = 1.0 / dz
        t0 = (bmin[2] - oz) * inv
        t1 = (bmax[2] - oz) * inv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False

    return True


@njit
def _ray_triangle_intersect(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    t_min: float,
    t_max: float,
) -> float:
    """Möller-Trumbore ray-triangle intersection returning ``t`` or ``-1.0`` on miss."""
    e1x = v1[0] - v0[0]
    e1y = v1[1] - v0[1]
    e1z = v1[2] - v0[2]

    e2x = v2[0] - v0[0]
    e2y = v2[1] - v0[1]
    e2z = v2[2] - v0[2]

    hx = dy * e2z - dz * e2y
    hy = dz * e2x - dx * e2z
    hz = dx * e2y - dy * e2x

    a = e1x * hx + e1y * hy + e1z * hz
    if abs(a) < 1.0e-14:
        return -1.0

    f = 1.0 / a
    sx = ox - v0[0]
    sy = oy - v0[1]
    sz = oz - v0[2]

    u = f * (sx * hx + sy * hy + sz * hz)
    if u < -1.0e-9 or u > 1.0 + 1.0e-9:
        return -1.0

    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x

    v = f * (dx * qx + dy * qy + dz * qz)
    if v < -1.0e-9 or (u + v) > 1.0 + 1.0e-9:
        return -1.0

    t = f * (e2x * qx + e2y * qy + e2z * qz)
    if t >= t_min and t <= t_max:
        return t
    return -1.0


@njit
def _ray_triangle_intersect_uv(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    t_min: float,
    t_max: float,
) -> tuple[float, float, float]:
    """Möller-Trumbore returning ``(t, u, v)`` or ``(-1.0, 0.0, 0.0)`` on miss."""
    e1x = v1[0] - v0[0]
    e1y = v1[1] - v0[1]
    e1z = v1[2] - v0[2]

    e2x = v2[0] - v0[0]
    e2y = v2[1] - v0[1]
    e2z = v2[2] - v0[2]

    hx = dy * e2z - dz * e2y
    hy = dz * e2x - dx * e2z
    hz = dx * e2y - dy * e2x

    a = e1x * hx + e1y * hy + e1z * hz
    if abs(a) < 1.0e-14:
        return -1.0, 0.0, 0.0

    f = 1.0 / a
    sx = ox - v0[0]
    sy = oy - v0[1]
    sz = oz - v0[2]

    u = f * (sx * hx + sy * hy + sz * hz)
    if u < -1.0e-9 or u > 1.0 + 1.0e-9:
        return -1.0, 0.0, 0.0

    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x

    v = f * (dx * qx + dy * qy + dz * qz)
    if v < -1.0e-9 or (u + v) > 1.0 + 1.0e-9:
        return -1.0, 0.0, 0.0

    t = f * (e2x * qx + e2y * qy + e2z * qz)
    if t >= t_min and t <= t_max:
        return t, u, v
    return -1.0, 0.0, 0.0


@njit
def _point_aabb_dist_sq(
    px: float,
    py: float,
    pz: float,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> float:
    d2 = 0.0
    if px < bmin[0]:
        t = bmin[0] - px
        d2 += t * t
    elif px > bmax[0]:
        t = px - bmax[0]
        d2 += t * t

    if py < bmin[1]:
        t = bmin[1] - py
        d2 += t * t
    elif py > bmax[1]:
        t = py - bmax[1]
        d2 += t * t

    if pz < bmin[2]:
        t = bmin[2] - pz
        d2 += t * t
    elif pz > bmax[2]:
        t = pz - bmax[2]
        d2 += t * t
    return d2


@njit
def _point_triangle_dist_sq(
    px: float,
    py: float,
    pz: float,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> float:
    """Ericson 7-region Voronoi exact squared distance from point to triangle."""
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    abz = b[2] - a[2]

    acx = c[0] - a[0]
    acy = c[1] - a[1]
    acz = c[2] - a[2]

    apx = px - a[0]
    apy = py - a[1]
    apz = pz - a[2]

    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz

    bpx = px - b[0]
    bpy = py - b[1]
    bpz = pz - b[2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 1.0e-30 else 0.0
        qx = a[0] + v * abx - px
        qy = a[1] + v * aby - py
        qz = a[2] + v * abz - pz
        return qx * qx + qy * qy + qz * qz

    cpx = px - c[0]
    cpy = py - c[1]
    cpz = pz - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 1.0e-30 else 0.0
        qx = a[0] + w * acx - px
        qy = a[1] + w * acy - py
        qz = a[2] + w * acz - pz
        return qx * qx + qy * qy + qz * qz

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 1.0e-30 else 0.0
        qx = b[0] + w * (c[0] - b[0]) - px
        qy = b[1] + w * (c[1] - b[1]) - py
        qz = b[2] + w * (c[2] - b[2]) - pz
        return qx * qx + qy * qy + qz * qz

    denom = va + vb + vc
    if abs(denom) <= 1.0e-30:
        return apx * apx + apy * apy + apz * apz
    inv_d = 1.0 / denom
    v = vb * inv_d
    w = vc * inv_d
    qx = a[0] + abx * v + acx * w - px
    qy = a[1] + aby * v + acy * w - py
    qz = a[2] + abz * v + acz * w - pz
    return qx * qx + qy * qy + qz * qz


@njit
def bvh_ray_intersect_single(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    t_min: float,
    t_max: float,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    bvh_bbox_min: np.ndarray,
    bvh_bbox_max: np.ndarray,
    bvh_left: np.ndarray,
    bvh_right: np.ndarray,
    bvh_tri_start: np.ndarray,
    bvh_tri_count: np.ndarray,
) -> tuple[float, int]:
    """Iterative stack-64 BVH ray traversal returning ``(best_t, best_tri_idx)``."""
    best_t = t_max
    best_tri = -1
    if bvh_left.shape[0] == 0:
        return best_t, best_tri

    stack = np.empty(64, dtype=np.int32)
    sp = 0
    stack[0] = 0
    sp = 1

    while sp > 0:
        sp -= 1
        node = stack[sp]
        if not _ray_aabb_intersect(
            ox, oy, oz, dx, dy, dz, bvh_bbox_min[node], bvh_bbox_max[node], t_min, best_t
        ):
            continue

        cnt = bvh_tri_count[node]
        if cnt > 0:
            start = bvh_tri_start[node]
            for i in range(start, start + cnt):
                t = _ray_triangle_intersect(
                    ox, oy, oz, dx, dy, dz, tri_v0[i], tri_v1[i], tri_v2[i], t_min, best_t
                )
                if t >= 0.0 and (t < best_t or (best_tri < 0 and t == best_t)):
                    best_t = t
                    best_tri = i
        else:
            l_idx = bvh_left[node]
            r_idx = bvh_right[node]
            if r_idx >= 0 and sp < 64:
                stack[sp] = r_idx
                sp += 1
            if l_idx >= 0 and sp < 64:
                stack[sp] = l_idx
                sp += 1

    return best_t, best_tri


@njit
def _bvh_probe_parity(
    px: float,
    py: float,
    pz: float,
    dx: float,
    dy: float,
    dz: float,
    cand_mask: np.ndarray,
    hit_counts: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    tri_node_id: np.ndarray,
    bvh_bbox_min: np.ndarray,
    bvh_bbox_max: np.ndarray,
    bvh_left: np.ndarray,
    bvh_right: np.ndarray,
    bvh_tri_start: np.ndarray,
    bvh_tri_count: np.ndarray,
    strict_edge_reject: bool,
) -> bool:
    """Count forward intersections per candidate node; return False if an edge/vertex graze occurs."""
    hit_counts[:] = 0
    stack = np.empty(64, dtype=np.int32)
    stack[0] = 0
    sp = 1
    t_inf = 1.0e30

    while sp > 0:
        sp -= 1
        node = stack[sp]
        if not _ray_aabb_intersect(
            px, py, pz, dx, dy, dz, bvh_bbox_min[node], bvh_bbox_max[node], 0.0, t_inf
        ):
            continue

        cnt = bvh_tri_count[node]
        if cnt > 0:
            start = bvh_tri_start[node]
            for i in range(start, start + cnt):
                nid = tri_node_id[i]
                if nid > 0 and cand_mask[nid]:
                    t, u, v = _ray_triangle_intersect_uv(
                        px, py, pz, dx, dy, dz, tri_v0[i], tri_v1[i], tri_v2[i], 0.0, t_inf
                    )
                    if t > 0.0:
                        if strict_edge_reject and (
                            u < 1.0e-6 or v < 1.0e-6 or (u + v) > 1.0 - 1.0e-6
                        ):
                            return False
                        hit_counts[nid] += 1
        else:
            l_idx = bvh_left[node]
            r_idx = bvh_right[node]
            if r_idx >= 0 and sp < 64:
                stack[sp] = r_idx
                sp += 1
            if l_idx >= 0 and sp < 64:
                stack[sp] = l_idx
                sp += 1

    return True


@njit
def bvh_locate_point_single(
    px: float,
    py: float,
    pz: float,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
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
) -> tuple[int, int]:
    """Locate deepest containing ``(node_id, medium_id)`` or ``(-1, -1)`` if outside World."""
    if (
        px < world_bbox_min[0]
        or px > world_bbox_max[0]
        or py < world_bbox_min[1]
        or py > world_bbox_max[1]
        or pz < world_bbox_min[2]
        or pz > world_bbox_max[2]
    ):
        return -1, -1

    n_nodes = node_medium_id.shape[0]
    cand_mask = np.zeros(n_nodes, dtype=np.bool_)
    n_cand = 0
    for k in range(1, n_nodes):
        if (
            px >= node_bbox_min[k, 0] - 1.0e-9
            and px <= node_bbox_max[k, 0] + 1.0e-9
            and py >= node_bbox_min[k, 1] - 1.0e-9
            and py <= node_bbox_max[k, 1] + 1.0e-9
            and pz >= node_bbox_min[k, 2] - 1.0e-9
            and pz <= node_bbox_max[k, 2] + 1.0e-9
        ):
            cand_mask[k] = True
            n_cand += 1

    if n_cand == 0:
        return 0, int(node_medium_id[0])

    hit_counts = np.zeros(n_nodes, dtype=np.int32)
    # 4 mutually independent irrational unit probe rays spanning both +z and -z hemispheres
    ok = _bvh_probe_parity(
        px,
        py,
        pz,
        0.3713906763541037,
        0.5570860145311556,
        0.7427813527082074,
        cand_mask,
        hit_counts,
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
        True,
    )
    if not ok:
        ok = _bvh_probe_parity(
            px,
            py,
            pz,
            -0.7071067811865475,
            0.5773502691896258,
            -0.408248290463863,
            cand_mask,
            hit_counts,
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
            True,
        )
    if not ok:
        ok = _bvh_probe_parity(
            px,
            py,
            pz,
            0.2672612419124244,
            -0.8017837257372732,
            -0.5345224838248488,
            cand_mask,
            hit_counts,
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
            True,
        )
    if not ok:
        _bvh_probe_parity(
            px,
            py,
            pz,
            -0.5345224838248488,
            -0.2672612419124244,
            0.8017837257372732,
            cand_mask,
            hit_counts,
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
            False,
        )

    best_node = 0
    best_depth = 0
    for k in range(1, n_nodes):
        if cand_mask[k] and (hit_counts[k] & 1) == 1:
            d_k = int(node_depth[k])
            if d_k > best_depth:
                best_depth = d_k
                best_node = k

    return best_node, int(node_medium_id[best_node])


@njit
def bvh_find_next_boundary_single(
    px: float,
    py: float,
    pz: float,
    dx: float,
    dy: float,
    dz: float,
    max_step_nm: float,
    epsil_nm: float,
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
) -> tuple[float, float, float, float, int, int]:
    """Find next volume boundary along ``(dx, dy, dz)`` up to ``max_step_nm`` with grazing guard."""
    dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
    ux = dx / dlen
    uy = dy / dlen
    uz = dz / dlen

    cur_node, cur_med = bvh_locate_point_single(
        px,
        py,
        pz,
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

    cur_x, cur_y, cur_z = px, py, pz
    accum_t = 0.0
    remaining = max_step_nm

    for _ in range(64):
        if remaining <= 0.0:
            break
        best_t, best_tri = bvh_ray_intersect_single(
            cur_x,
            cur_y,
            cur_z,
            ux,
            uy,
            uz,
            0.0,
            remaining,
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
        if best_tri < 0:
            return max_step_nm, 0.0, 0.0, 0.0, cur_node, cur_med

        nx = tri_normal[best_tri, 0]
        ny = tri_normal[best_tri, 1]
        nz = tri_normal[best_tri, 2]

        push = best_t + epsil_nm
        ax = cur_x + push * ux
        ay = cur_y + push * uy
        az = cur_z + push * uz

        next_node, next_med = bvh_locate_point_single(
            ax,
            ay,
            az,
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
        if next_node != cur_node:
            return accum_t + best_t, nx, ny, nz, next_node, next_med

        # Grazing / coplanar touch without leaving current volume: advance strictly monotonically
        accum_t += push
        cur_x, cur_y, cur_z = ax, ay, az
        remaining = max_step_nm - accum_t

    if accum_t > 0.0 and accum_t < max_step_nm:
        return accum_t, 0.0, 0.0, 0.0, cur_node, cur_med
    return max_step_nm, 0.0, 0.0, 0.0, cur_node, cur_med


@njit
def bvh_safety_distance_single(
    px: float,
    py: float,
    pz: float,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    bvh_bbox_min: np.ndarray,
    bvh_bbox_max: np.ndarray,
    bvh_left: np.ndarray,
    bvh_right: np.ndarray,
    bvh_tri_start: np.ndarray,
    bvh_tri_count: np.ndarray,
) -> float:
    """Exact branch-and-bound closest-point-to-triangle distance over the BVH."""
    if bvh_left.shape[0] == 0:
        return 0.0

    best_d2 = 1.0e60
    stack_node = np.empty(64, dtype=np.int32)
    stack_d2 = np.empty(64, dtype=np.float64)
    stack_node[0] = 0
    stack_d2[0] = _point_aabb_dist_sq(px, py, pz, bvh_bbox_min[0], bvh_bbox_max[0])
    sp = 1

    while sp > 0:
        sp -= 1
        node = stack_node[sp]
        nd2 = stack_d2[sp]
        if nd2 >= best_d2:
            continue

        cnt = bvh_tri_count[node]
        if cnt > 0:
            start = bvh_tri_start[node]
            for i in range(start, start + cnt):
                d2 = _point_triangle_dist_sq(px, py, pz, tri_v0[i], tri_v1[i], tri_v2[i])
                if d2 < best_d2:
                    best_d2 = d2
        else:
            l_idx = bvh_left[node]
            r_idx = bvh_right[node]
            dl = (
                _point_aabb_dist_sq(px, py, pz, bvh_bbox_min[l_idx], bvh_bbox_max[l_idx])
                if l_idx >= 0
                else 1.0e60
            )
            dr = (
                _point_aabb_dist_sq(px, py, pz, bvh_bbox_min[r_idx], bvh_bbox_max[r_idx])
                if r_idx >= 0
                else 1.0e60
            )
            # Push farther child first so closer child is popped first
            if dl < dr:
                if r_idx >= 0 and dr < best_d2 and sp < 64:
                    stack_node[sp] = r_idx
                    stack_d2[sp] = dr
                    sp += 1
                if l_idx >= 0 and dl < best_d2 and sp < 64:
                    stack_node[sp] = l_idx
                    stack_d2[sp] = dl
                    sp += 1
            else:
                if l_idx >= 0 and dl < best_d2 and sp < 64:
                    stack_node[sp] = l_idx
                    stack_d2[sp] = dl
                    sp += 1
                if r_idx >= 0 and dr < best_d2 and sp < 64:
                    stack_node[sp] = r_idx
                    stack_d2[sp] = dr
                    sp += 1

    return math.sqrt(best_d2) if best_d2 < 1.0e59 else 0.0


# ---------------------------------------------------------------------------
# Batch Numba @njit Kernels
# ---------------------------------------------------------------------------


@njit
def bvh_locate_points_batch(
    positions: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray]:
    n = positions.shape[0]
    out_nodes = np.empty(n, dtype=np.int32)
    out_meds = np.empty(n, dtype=np.int32)
    for i in range(n):
        nid, mid = bvh_locate_point_single(
            positions[i, 0],
            positions[i, 1],
            positions[i, 2],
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
        out_nodes[i] = nid
        out_meds[i] = mid
    return out_nodes, out_meds


@njit
def bvh_find_next_boundaries_batch(
    positions: np.ndarray,
    directions: np.ndarray,
    max_steps: np.ndarray,
    epsil_nm: float,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = positions.shape[0]
    out_dist = np.empty(n, dtype=np.float64)
    out_norm = np.empty((n, 3), dtype=np.float64)
    out_next_node = np.empty(n, dtype=np.int32)
    out_next_med = np.empty(n, dtype=np.int32)
    for i in range(n):
        dist, nx, ny, nz, nn, nm = bvh_find_next_boundary_single(
            positions[i, 0],
            positions[i, 1],
            positions[i, 2],
            directions[i, 0],
            directions[i, 1],
            directions[i, 2],
            max_steps[i],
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
        out_dist[i] = dist
        out_norm[i, 0] = nx
        out_norm[i, 1] = ny
        out_norm[i, 2] = nz
        out_next_node[i] = nn
        out_next_med[i] = nm
    return out_dist, out_norm, out_next_node, out_next_med


@njit
def bvh_safety_distances_batch(
    positions: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    bvh_bbox_min: np.ndarray,
    bvh_bbox_max: np.ndarray,
    bvh_left: np.ndarray,
    bvh_right: np.ndarray,
    bvh_tri_start: np.ndarray,
    bvh_tri_count: np.ndarray,
) -> np.ndarray:
    n = positions.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = bvh_safety_distance_single(
            positions[i, 0],
            positions[i, 1],
            positions[i, 2],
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
    return out


# ---------------------------------------------------------------------------
# Navigator Python Wrapper
# ---------------------------------------------------------------------------


class Navigator:
    """High-level geometry navigator accepting either ``GeoManager`` or ``CompiledGeometry``."""

    def __init__(
        self,
        geometry: GeoManager | CompiledGeometry,
        resolution: int = 32,
        epsil_nm: float = 1.0e-4,
    ) -> None:
        if isinstance(geometry, CompiledGeometry):
            self.compiled = geometry
        elif isinstance(geometry, GeoManager):
            self.compiled = compile_geometry(geometry, resolution=resolution, epsil_nm=epsil_nm)
        else:
            raise TypeError(
                f"Navigator expects GeoManager or CompiledGeometry, got {type(geometry).__name__}"
            )

    def locate_point(self, pos_nm: ArrayLike) -> tuple[int, int]:
        """Return ``(node_id, medium_id)`` of the deepest containing volume, or ``(-1, -1)`` outside World."""
        p = np.asarray(pos_nm, dtype=np.float64)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"pos_nm must be finite shape (3,), got {p}")
        g = self.compiled
        nid, mid = bvh_locate_point_single(
            float(p[0]),
            float(p[1]),
            float(p[2]),
            g.tri_v0,
            g.tri_v1,
            g.tri_v2,
            g.tri_node_id,
            g.bvh_bbox_min,
            g.bvh_bbox_max,
            g.bvh_left,
            g.bvh_right,
            g.bvh_tri_start,
            g.bvh_tri_count,
            g.node_depth,
            g.node_medium_id,
            g.node_bbox_min,
            g.node_bbox_max,
            g.world_bbox_min,
            g.world_bbox_max,
        )
        return int(nid), int(mid)

    def find_next_boundary(
        self,
        pos_nm: ArrayLike,
        direction: ArrayLike,
        max_step_nm: float = 1.0e9,
    ) -> tuple[float, np.ndarray, int, int]:
        """Return ``(dist_nm, normal_3, next_node_id, next_medium_id)`` along ``direction``."""
        p = np.asarray(pos_nm, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"pos_nm must be finite shape (3,), got {p}")
        if d.shape != (3,) or not np.all(np.isfinite(d)):
            raise ValueError(f"direction must be finite shape (3,), got {d}")
        if float(np.linalg.norm(d)) <= 1.0e-15:
            raise ValueError("direction must be non-zero")
        mstep = float(max_step_nm)
        if not math.isfinite(mstep) or mstep < 0.0:
            raise ValueError(f"max_step_nm must be finite and >= 0, got {max_step_nm}")

        g = self.compiled
        dist, nx, ny, nz, nn, nm = bvh_find_next_boundary_single(
            float(p[0]),
            float(p[1]),
            float(p[2]),
            float(d[0]),
            float(d[1]),
            float(d[2]),
            mstep,
            g.epsil_nm,
            g.tri_v0,
            g.tri_v1,
            g.tri_v2,
            g.tri_normal,
            g.tri_node_id,
            g.bvh_bbox_min,
            g.bvh_bbox_max,
            g.bvh_left,
            g.bvh_right,
            g.bvh_tri_start,
            g.bvh_tri_count,
            g.node_depth,
            g.node_medium_id,
            g.node_bbox_min,
            g.node_bbox_max,
            g.world_bbox_min,
            g.world_bbox_max,
        )
        return float(dist), np.array([nx, ny, nz], dtype=np.float64), int(nn), int(nm)

    def safety_distance(self, pos_nm: ArrayLike) -> float:
        """Return exact isotropic distance ``>= 0`` (nm) to the nearest geometry surface."""
        p = np.asarray(pos_nm, dtype=np.float64)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"pos_nm must be finite shape (3,), got {p}")
        g = self.compiled
        return float(
            bvh_safety_distance_single(
                float(p[0]),
                float(p[1]),
                float(p[2]),
                g.tri_v0,
                g.tri_v1,
                g.tri_v2,
                g.bvh_bbox_min,
                g.bvh_bbox_max,
                g.bvh_left,
                g.bvh_right,
                g.bvh_tri_start,
                g.bvh_tri_count,
            )
        )

    def locate_points_batch(self, positions_nm: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        pts = np.ascontiguousarray(positions_nm, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"positions_nm must have shape (N, 3), got {pts.shape}")
        if not np.all(np.isfinite(pts)):
            raise ValueError("positions_nm must contain only finite values")
        g = self.compiled
        return bvh_locate_points_batch(
            pts,
            g.tri_v0,
            g.tri_v1,
            g.tri_v2,
            g.tri_node_id,
            g.bvh_bbox_min,
            g.bvh_bbox_max,
            g.bvh_left,
            g.bvh_right,
            g.bvh_tri_start,
            g.bvh_tri_count,
            g.node_depth,
            g.node_medium_id,
            g.node_bbox_min,
            g.node_bbox_max,
            g.world_bbox_min,
            g.world_bbox_max,
        )

    def find_next_boundaries_batch(
        self,
        positions_nm: ArrayLike,
        directions: ArrayLike,
        max_steps_nm: ArrayLike,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = np.ascontiguousarray(positions_nm, dtype=np.float64)
        dirs = np.ascontiguousarray(directions, dtype=np.float64)
        steps = np.ascontiguousarray(max_steps_nm, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or dirs.shape != pts.shape or steps.shape != (len(pts),):
            raise ValueError("Batch shapes must be positions(N,3), directions(N,3), max_steps(N,)")
        if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(dirs)) and np.all(np.isfinite(steps))):
            raise ValueError("positions_nm, directions, and max_steps_nm must contain only finite values")
        if np.any(steps < 0.0):
            raise ValueError("max_steps_nm must be non-negative")
        if np.any(np.linalg.norm(dirs, axis=1) <= 1.0e-15):
            raise ValueError("All direction vectors must be non-zero")
        g = self.compiled
        return bvh_find_next_boundaries_batch(
            pts,
            dirs,
            steps,
            g.epsil_nm,
            g.tri_v0,
            g.tri_v1,
            g.tri_v2,
            g.tri_normal,
            g.tri_node_id,
            g.bvh_bbox_min,
            g.bvh_bbox_max,
            g.bvh_left,
            g.bvh_right,
            g.bvh_tri_start,
            g.bvh_tri_count,
            g.node_depth,
            g.node_medium_id,
            g.node_bbox_min,
            g.node_bbox_max,
            g.world_bbox_min,
            g.world_bbox_max,
        )

    def safety_distances_batch(self, positions_nm: ArrayLike) -> np.ndarray:
        pts = np.ascontiguousarray(positions_nm, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"positions_nm must have shape (N, 3), got {pts.shape}")
        if not np.all(np.isfinite(pts)):
            raise ValueError("positions_nm must contain only finite values")
        g = self.compiled
        return bvh_safety_distances_batch(
            pts,
            g.tri_v0,
            g.tri_v1,
            g.tri_v2,
            g.bvh_bbox_min,
            g.bvh_bbox_max,
            g.bvh_left,
            g.bvh_right,
            g.bvh_tri_start,
            g.bvh_tri_count,
        )


__all__ = [
    "CompiledGeometry",
    "Navigator",
    "bvh_find_next_boundaries_batch",
    "bvh_find_next_boundary_single",
    "bvh_locate_point_single",
    "bvh_locate_points_batch",
    "bvh_ray_intersect_single",
    "bvh_safety_distance_single",
    "bvh_safety_distances_batch",
    "compile_geometry",
]
