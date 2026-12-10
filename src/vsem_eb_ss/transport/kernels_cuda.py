"""Numba CUDA GPU wavefront Monte Carlo kernels (CUDA + CUDASIM compatible).

Implements Feature #22 (GPU backend):
- ``DeviceGeometry`` / ``DeviceMaterials`` wrappers uploading ``CompiledGeometry`` and
  ``CompiledMaterials`` to GPU device memory once per ``TransportEngine.run()``.
- Zero-allocation ``@cuda.jit(device=True)`` BVH ray intersection, point location,
  and next-boundary traversal mirroring M2 ``navigator.py`` with ``cuda.local.array(64, int32)``.
- 3-phase GPU split kernels (Phase A free-flight/BVH, Phase B boundary/barrier/detector,
  Phase C 8-channel scattering/cascades) with zero-atomic fixed-slot outputs and shared
  ``SplitMix64`` / ``xorshift64*`` RNG for exact parity with ``kernels_cpu.py``.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import cuda, float64, int32

from vsem_eb_ss.core.backend import is_cudasim_enabled
from vsem_eb_ss.core.constants import (
    C_NM_NS,
    E_OVER_ME_NM_NS2_PER_V_NM,
    E_OVER_ME_RAD_NS_PER_T,
    GRYZINSKI_CONST_NM2_EV2,
    M_E_EV_C2,
    SE_ENERGY_CUTOFF_EV,
)
from vsem_eb_ss.geometry.navigator import CompiledGeometry
from vsem_eb_ss.transport.kernels_cpu import (
    ACTION_BOUNDARY,
    ACTION_BULK_SCATTER,
    ACTION_NONE,
    ACTION_VACUUM_FREE,
    BREM_MIN_ENERGY_EV,
    EM_TYPE_DETECTOR_E,
    EM_TYPE_EXTRACTOR,
    EM_TYPE_IMMERSION_MAG,
    EM_TYPE_RETARDING,
    EM_TYPE_UNIFORM_MAG,
    FLAG_DETECTED,
    FLAG_ESCAPED,
    FLAG_REFLECTED,
    FLAG_TERMINATED,
    FLAG_TRAPPED,
    PROC_BOUNDARY_CROSS,
    PROC_DETECTOR_HIT,
    PROC_ELASTIC,
    PROC_INELASTIC_IONIZATION,
    PROC_INELASTIC_PLASMON,
    PROC_PHONON_ACOUSTIC,
    PROC_PHONON_LO,
    PROC_POLARON_TRAP,
    PROC_SURFACE_BARRIER,
    PROC_XRAY_EMIT,
    ROLE_APERTURE,
    ROLE_CHAMBER_WALL,
    ROLE_DETECTOR_HOUSING,
    ROLE_POLE_PIECE,
    ROLE_SPECIMEN,
    ROLE_STAGE,
    SPECIES_AUGER,
    SPECIES_BSE,
    SPECIES_PE,
    SPECIES_SE1,
    SPECIES_SE2,
    SPECIES_SE3,
    SPECIES_SE4,
    SPECIES_XRAY_BREM,
    SPECIES_XRAY_CHAR,
    CompiledMaterials,
    WavefrontBuffers,
)

# ---------------------------------------------------------------------------
# Device Memory Wrappers (Uploaded Once per Run)
# ---------------------------------------------------------------------------


@dataclass
class DeviceGeometry:
    """Device-resident mirror of ``CompiledGeometry``."""

    tri_v0: Any
    tri_v1: Any
    tri_v2: Any
    tri_normal: Any
    tri_node_id: Any
    bvh_bbox_min: Any
    bvh_bbox_max: Any
    bvh_left: Any
    bvh_right: Any
    bvh_tri_start: Any
    bvh_tri_count: Any
    node_depth: Any
    node_medium_id: Any
    node_is_sensitive: Any
    node_detector_id: Any
    node_segment_id: Any
    node_role: Any
    node_bbox_min: Any
    node_bbox_max: Any
    node_interior_clear: Any
    world_bbox_min: Any
    world_bbox_max: Any
    epsil_nm: float


@dataclass
class DeviceMaterials:
    """Device-resident mirror of ``CompiledMaterials``."""

    n_energy: int
    n_omega: int
    e_min_eV: float
    log_e_min: float
    inv_dlog_e: float

    mat_is_vacuum: Any
    mat_is_metal: Any
    mat_Z_eff: Any
    mat_fermi_eV: Any
    mat_inner_potential_eV: Any
    mat_band_gap_eV: Any
    mat_plasmon_eV: Any
    mat_lo_phonon_eV: Any
    mat_min_energy_eV: Any
    mat_max_step_nm: Any

    rate_elastic: Any
    rate_inelastic: Any
    rate_ionization: Any
    rate_phonon_ac: Any
    rate_phonon_lo_em: Any
    rate_phonon_lo_ab: Any
    rate_polaron: Any
    rate_brem: Any
    rate_total: Any

    inel_omega: Any
    inel_cdf: Any

    elem_count: Any
    elem_Z: Any
    elem_n_nm3: Any

    shell_count: Any
    shell_binding_eV: Any
    shell_n_elec: Any
    shell_elem_n_nm3: Any
    shell_fluor_yield: Any
    shell_xray_eV: Any
    shell_auger_eV: Any


def upload_geometry_to_device(geom: CompiledGeometry) -> DeviceGeometry:
    """Transfer ``CompiledGeometry`` numeric buffers to CUDA/CUDASIM device memory."""
    # Exact geometric precomputation: mark nodes whose open AABB interior contains ZERO
    # triangles from any volume in the scene (so distance to the 6 AABB faces is a 100%
    # exact lower bound on distance to any scene boundary).
    n_nodes = int(geom.node_medium_id.shape[0])
    node_interior_clear = np.zeros(n_nodes, dtype=np.int8)
    n_tris = int(geom.tri_v0.shape[0])
    if n_tris > 0 and n_nodes > 1:
        tri_min = np.minimum(np.minimum(geom.tri_v0, geom.tri_v1), geom.tri_v2)
        tri_max = np.maximum(np.maximum(geom.tri_v0, geom.tri_v1), geom.tri_v2)
        tol = max(float(geom.epsil_nm) * 10.0, 1.0e-6)
        for k in range(1, n_nodes):
            bmin = geom.node_bbox_min[k]
            bmax = geom.node_bbox_max[k]
            if np.any(bmax - bmin <= 4.0 * tol):
                continue
            # A triangle intersects the open interior (bmin+tol, bmax-tol) only if it
            # overlaps strictly on ALL three axes simultaneously.
            overlaps_interior = (
                (tri_max[:, 0] > bmin[0] + tol)
                & (tri_min[:, 0] < bmax[0] - tol)
                & (tri_max[:, 1] > bmin[1] + tol)
                & (tri_min[:, 1] < bmax[1] - tol)
                & (tri_max[:, 2] > bmin[2] + tol)
                & (tri_min[:, 2] < bmax[2] - tol)
            )
            if not np.any(overlaps_interior):
                node_interior_clear[k] = 1

    return DeviceGeometry(
        tri_v0=cuda.to_device(geom.tri_v0),
        tri_v1=cuda.to_device(geom.tri_v1),
        tri_v2=cuda.to_device(geom.tri_v2),
        tri_normal=cuda.to_device(geom.tri_normal),
        tri_node_id=cuda.to_device(geom.tri_node_id),
        bvh_bbox_min=cuda.to_device(geom.bvh_bbox_min),
        bvh_bbox_max=cuda.to_device(geom.bvh_bbox_max),
        bvh_left=cuda.to_device(geom.bvh_left),
        bvh_right=cuda.to_device(geom.bvh_right),
        bvh_tri_start=cuda.to_device(geom.bvh_tri_start),
        bvh_tri_count=cuda.to_device(geom.bvh_tri_count),
        node_depth=cuda.to_device(geom.node_depth),
        node_medium_id=cuda.to_device(geom.node_medium_id),
        node_is_sensitive=cuda.to_device(geom.node_is_sensitive),
        node_detector_id=cuda.to_device(geom.node_detector_id),
        node_segment_id=cuda.to_device(geom.node_segment_id),
        node_role=cuda.to_device(geom.node_role),
        node_bbox_min=cuda.to_device(geom.node_bbox_min),
        node_bbox_max=cuda.to_device(geom.node_bbox_max),
        node_interior_clear=cuda.to_device(node_interior_clear),
        world_bbox_min=cuda.to_device(geom.world_bbox_min),
        world_bbox_max=cuda.to_device(geom.world_bbox_max),
        epsil_nm=float(geom.epsil_nm),
    )


def upload_materials_to_device(mats: CompiledMaterials) -> DeviceMaterials:
    """Transfer ``CompiledMaterials`` lookup tables to CUDA/CUDASIM device memory."""
    return DeviceMaterials(
        n_energy=int(mats.n_energy),
        n_omega=int(mats.n_omega),
        e_min_eV=float(mats.e_min_eV),
        log_e_min=float(mats.log_e_min),
        inv_dlog_e=float(mats.inv_dlog_e),
        mat_is_vacuum=cuda.to_device(mats.mat_is_vacuum),
        mat_is_metal=cuda.to_device(mats.mat_is_metal),
        mat_Z_eff=cuda.to_device(mats.mat_Z_eff),
        mat_fermi_eV=cuda.to_device(mats.mat_fermi_eV),
        mat_inner_potential_eV=cuda.to_device(mats.mat_inner_potential_eV),
        mat_band_gap_eV=cuda.to_device(mats.mat_band_gap_eV),
        mat_plasmon_eV=cuda.to_device(mats.mat_plasmon_eV),
        mat_lo_phonon_eV=cuda.to_device(mats.mat_lo_phonon_eV),
        mat_min_energy_eV=cuda.to_device(mats.mat_min_energy_eV),
        mat_max_step_nm=cuda.to_device(mats.mat_max_step_nm),
        rate_elastic=cuda.to_device(mats.rate_elastic),
        rate_inelastic=cuda.to_device(mats.rate_inelastic),
        rate_ionization=cuda.to_device(mats.rate_ionization),
        rate_phonon_ac=cuda.to_device(mats.rate_phonon_ac),
        rate_phonon_lo_em=cuda.to_device(mats.rate_phonon_lo_em),
        rate_phonon_lo_ab=cuda.to_device(mats.rate_phonon_lo_ab),
        rate_polaron=cuda.to_device(mats.rate_polaron),
        rate_brem=cuda.to_device(mats.rate_brem),
        rate_total=cuda.to_device(mats.rate_total),
        inel_omega=cuda.to_device(mats.inel_omega),
        inel_cdf=cuda.to_device(mats.inel_cdf),
        elem_count=cuda.to_device(mats.elem_count),
        elem_Z=cuda.to_device(mats.elem_Z),
        elem_n_nm3=cuda.to_device(mats.elem_n_nm3),
        shell_count=cuda.to_device(mats.shell_count),
        shell_binding_eV=cuda.to_device(mats.shell_binding_eV),
        shell_n_elec=cuda.to_device(mats.shell_n_elec),
        shell_elem_n_nm3=cuda.to_device(mats.shell_elem_n_nm3),
        shell_fluor_yield=cuda.to_device(mats.shell_fluor_yield),
        shell_xray_eV=cuda.to_device(mats.shell_xray_eV),
        shell_auger_eV=cuda.to_device(mats.shell_auger_eV),
    )


# ---------------------------------------------------------------------------
# CUDA Device Helpers (Zero-Allocation BVH + Shared RNG + Physics)
# ---------------------------------------------------------------------------


@cuda.jit(device=True)
def _cuda_splitmix64(x):
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    if z == np.uint64(0):
        z = np.uint64(0x9E3779B97F4A7C15)
    return z


@cuda.jit(device=True)
def _cuda_rng_next_f64(rng_state, idx):
    x = rng_state[idx]
    x = x ^ (x >> np.uint64(12))
    x = x ^ (x << np.uint64(25))
    x = x ^ (x >> np.uint64(27))
    rng_state[idx] = x
    val = (x * np.uint64(2685821657736338717)) >> np.uint64(11)
    return float(val) * (1.0 / 9007199254740992.0)


@cuda.jit(device=True)
def _cuda_ray_aabb(ox, oy, oz, dx, dy, dz, bvh_bmin, bvh_bmax, node, t_min, t_max):
    tmin = t_min
    tmax = t_max

    bx0 = bvh_bmin[node, 0]
    bx1 = bvh_bmax[node, 0]
    if abs(dx) < 1.0e-15:
        if ox < bx0 or ox > bx1:
            return False
    else:
        inv_d = 1.0 / dx
        t0 = (bx0 - ox) * inv_d
        t1 = (bx1 - ox) * inv_d
        if inv_d < 0.0:
            tmp = t0
            t0 = t1
            t1 = tmp
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False

    by0 = bvh_bmin[node, 1]
    by1 = bvh_bmax[node, 1]
    if abs(dy) < 1.0e-15:
        if oy < by0 or oy > by1:
            return False
    else:
        inv_d = 1.0 / dy
        t0 = (by0 - oy) * inv_d
        t1 = (by1 - oy) * inv_d
        if inv_d < 0.0:
            tmp = t0
            t0 = t1
            t1 = tmp
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False

    bz0 = bvh_bmin[node, 2]
    bz1 = bvh_bmax[node, 2]
    if abs(dz) < 1.0e-15:
        if oz < bz0 or oz > bz1:
            return False
    else:
        inv_d = 1.0 / dz
        t0 = (bz0 - oz) * inv_d
        t1 = (bz1 - oz) * inv_d
        if inv_d < 0.0:
            tmp = t0
            t0 = t1
            t1 = tmp
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False

    return True


@cuda.jit(device=True)
def _cuda_ray_tri_uv(ox, oy, oz, dx, dy, dz, tri_v0, tri_v1, tri_v2, j, t_min, t_max):
    v0x = tri_v0[j, 0]
    v0y = tri_v0[j, 1]
    v0z = tri_v0[j, 2]
    e1x = tri_v1[j, 0] - v0x
    e1y = tri_v1[j, 1] - v0y
    e1z = tri_v1[j, 2] - v0z
    e2x = tri_v2[j, 0] - v0x
    e2y = tri_v2[j, 1] - v0y
    e2z = tri_v2[j, 2] - v0z

    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    if abs(det) < 1.0e-15:
        return -1.0, 0.0, 0.0
    inv_det = 1.0 / det

    tx = ox - v0x
    ty = oy - v0y
    tz = oz - v0z
    u = (tx * px + ty * py + tz * pz) * inv_det
    if u < -1.0e-9 or u > 1.0 + 1.0e-9:
        return -1.0, 0.0, 0.0

    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv_det
    if v < -1.0e-9 or (u + v) > 1.0 + 1.0e-9:
        return -1.0, 0.0, 0.0

    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
    if t < t_min or t > t_max:
        return -1.0, 0.0, 0.0
    return t, u, v


@cuda.jit(device=True)
def _cuda_bvh_ray_intersect(
    ox,
    oy,
    oz,
    dx,
    dy,
    dz,
    t_min,
    t_max,
    tri_v0,
    tri_v1,
    tri_v2,
    bvh_bbox_min,
    bvh_bbox_max,
    bvh_left,
    bvh_right,
    bvh_tri_start,
    bvh_tri_count,
):
    best_t = t_max
    best_tri = -1
    if bvh_left.shape[0] == 0:
        return best_t, best_tri

    stack = cuda.local.array(64, int32)
    stack[0] = 0
    sp = 1

    while sp > 0:
        sp -= 1
        node = stack[sp]
        if not _cuda_ray_aabb(
            ox, oy, oz, dx, dy, dz, bvh_bbox_min, bvh_bbox_max, node, t_min, best_t
        ):
            continue

        cnt = bvh_tri_count[node]
        if cnt > 0:
            start = bvh_tri_start[node]
            for j in range(start, start + cnt):
                t, _, _ = _cuda_ray_tri_uv(
                    ox, oy, oz, dx, dy, dz, tri_v0, tri_v1, tri_v2, j, t_min, best_t
                )
                if t >= 0.0 and t < best_t:
                    best_t = t
                    best_tri = j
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


@cuda.jit(device=True)
def _cuda_probe_node_parity(
    px,
    py,
    pz,
    dx,
    dy,
    dz,
    target_nid,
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
    strict_edge_reject,
):
    """Return ``(ok, count)`` for a single candidate node with zero dynamic allocation."""
    stack = cuda.local.array(64, int32)
    stack[0] = 0
    sp = 1
    count = 0
    t_inf = 1.0e30

    while sp > 0:
        sp -= 1
        node = stack[sp]
        if not _cuda_ray_aabb(
            px, py, pz, dx, dy, dz, bvh_bbox_min, bvh_bbox_max, node, 0.0, t_inf
        ):
            continue

        cnt = bvh_tri_count[node]
        if cnt > 0:
            start = bvh_tri_start[node]
            for j in range(start, start + cnt):
                if tri_node_id[j] == target_nid:
                    t, u, v = _cuda_ray_tri_uv(
                        px, py, pz, dx, dy, dz, tri_v0, tri_v1, tri_v2, j, 0.0, t_inf
                    )
                    if t > 0.0:
                        if strict_edge_reject and (
                            u < 1.0e-6 or v < 1.0e-6 or (u + v) > 1.0 - 1.0e-6
                        ):
                            return False, 0
                        count += 1
        else:
            l_idx = bvh_left[node]
            r_idx = bvh_right[node]
            if r_idx >= 0 and sp < 64:
                stack[sp] = r_idx
                sp += 1
            if l_idx >= 0 and sp < 64:
                stack[sp] = l_idx
                sp += 1

    return True, count


@cuda.jit(device=True)
def _cuda_node_contains_point(
    px,
    py,
    pz,
    target_nid,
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
):
    ok, cnt = _cuda_probe_node_parity(
        px,
        py,
        pz,
        0.3713906763541037,
        0.5570860145311556,
        0.7427813527082074,
        target_nid,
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
        ok, cnt = _cuda_probe_node_parity(
            px,
            py,
            pz,
            -0.7071067811865475,
            0.5773502691896258,
            -0.408248290463863,
            target_nid,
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
        ok, cnt = _cuda_probe_node_parity(
            px,
            py,
            pz,
            0.2672612419124244,
            -0.8017837257372732,
            0.5345224838248488,
            target_nid,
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
        _, cnt = _cuda_probe_node_parity(
            px,
            py,
            pz,
            -0.5345224838248488,
            -0.2672612419124244,
            -0.8017837257372732,
            target_nid,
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
    return (cnt & 1) == 1


@cuda.jit(device=True)
def _cuda_locate_point(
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
):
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
    best_node = 0
    best_depth = node_depth[0]
    for k in range(1, n_nodes):
        if node_depth[k] <= best_depth:
            continue
        if (
            px >= node_bbox_min[k, 0] - 1.0e-9
            and px <= node_bbox_max[k, 0] + 1.0e-9
            and py >= node_bbox_min[k, 1] - 1.0e-9
            and py <= node_bbox_max[k, 1] + 1.0e-9
            and pz >= node_bbox_min[k, 2] - 1.0e-9
            and pz <= node_bbox_max[k, 2] + 1.0e-9
        ):
            if _cuda_node_contains_point(
                px,
                py,
                pz,
                k,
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
            ):
                best_depth = node_depth[k]
                best_node = k

    return best_node, int(node_medium_id[best_node])


@cuda.jit(device=True)
def _cuda_find_next_boundary(
    px,
    py,
    pz,
    dx,
    dy,
    dz,
    cur_node,
    cur_med,
    max_step_nm,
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
):
    dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
    ux = dx / dlen
    uy = dy / dlen
    uz = dz / dlen

    if cur_node < 0:
        cur_node, cur_med = _cuda_locate_point(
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

    cur_x = px
    cur_y = py
    cur_z = pz
    accum_t = 0.0
    remaining = max_step_nm

    for _ in range(64):
        if remaining <= 0.0:
            break
        best_t, best_tri = _cuda_bvh_ray_intersect(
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

        next_node, next_med = _cuda_locate_point(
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

        accum_t += push
        cur_x = ax
        cur_y = ay
        cur_z = az
        remaining = max_step_nm - accum_t

    if accum_t > 0.0 and accum_t < max_step_nm:
        return accum_t, 0.0, 0.0, 0.0, cur_node, cur_med
    return max_step_nm, 0.0, 0.0, 0.0, cur_node, cur_med


@cuda.jit(device=True)
def _cuda_lookup_rate(table, med, energy_eV, e_min_eV, log_e_min, inv_dlog_e, n_energy):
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


@cuda.jit(device=True)
def _cuda_electron_speed(energy_eV):
    if energy_eV <= 0.0:
        return 0.0
    denom = energy_eV + M_E_EV_C2
    beta = math.sqrt(energy_eV * (energy_eV + 2.0 * M_E_EV_C2)) / denom
    return beta * C_NM_NS


@cuda.jit(device=True)
def _cuda_surface_barrier_transmission(e_perp_eV, delta_u_eV):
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


@cuda.jit(device=True)
def _cuda_quantum_barrier_transmission(energy_eV, cos_theta, barrier_eV):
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
    return _cuda_surface_barrier_transmission(e_perp, barrier_eV)


@cuda.jit(device=True)
def _cuda_rotate_direction(dx, dy, dz, cos_th, phi):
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


@cuda.jit(device=True)
def _cuda_mott_sigma(energy_eV, z_val):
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


@cuda.jit(device=True)
def _cuda_gryzinski_sigma(energy_eV, eb_eV, n_elec):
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


@cuda.jit(device=True)
def _cuda_sample_frohlich(energy_eV, new_energy_eV, u):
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


@cuda.jit(device=True)
def _cuda_classify_secondary(role, parent_gen, parent_bse, parent_entered_spec):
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


@cuda.jit(device=True)
def _cuda_finalize_escaped(species_hint, generation, entered_specimen, bse_flag, energy_eV):
    if species_hint == SPECIES_XRAY_CHAR or species_hint == SPECIES_XRAY_BREM or species_hint == SPECIES_AUGER:
        return species_hint
    if generation == 0:
        if entered_specimen == 1 and bse_flag == 1 and energy_eV >= SE_ENERGY_CUTOFF_EV:
            return SPECIES_BSE
        return SPECIES_PE
    return species_hint


# ---------------------------------------------------------------------------
# Phase A, B, C @cuda.jit Global Kernels
# ---------------------------------------------------------------------------


@cuda.jit
def kernel_phase_a_step_cuda(
    n_active,
    pos,
    direction,
    energy,
    time_ns,
    species_hint,
    node_id,
    medium_id,
    path_len,
    alive,
    flags,
    rng_state,
    step_action,
    step_dist,
    step_norm,
    step_next_node,
    step_next_med,
    edep_valid,
    edep_pos,
    edep_charge_e,
    edep_energy_eV,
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
    node_interior_clear,
    world_bbox_min,
    world_bbox_max,
    epsil_nm,
    mat_is_vacuum,
    mat_min_energy_eV,
    mat_max_step_nm,
    rate_total,
    e_min_eV,
    log_e_min,
    inv_dlog_e,
    n_energy,
    max_vacuum_step_nm,
    skip_vacuum_electrons,
):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n_active, stride):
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
            r_tot = _cuda_lookup_rate(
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
            u = _cuda_rng_next_f64(rng_state, i)
            if u < 1.0e-15:
                u = 1.0e-15
            s_free = -math.log(u) / r_tot
            s_max = mat_max_step_nm[m]
            if s_free > s_max:
                s_free = s_max

        cur_node = node_id[i]
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        fast_interior = False
        if cur_node > 0 and node_interior_clear[cur_node] == 1:
            d0 = px - node_bbox_min[cur_node, 0]
            d1 = node_bbox_max[cur_node, 0] - px
            d2 = py - node_bbox_min[cur_node, 1]
            d3 = node_bbox_max[cur_node, 1] - py
            d4 = pz - node_bbox_min[cur_node, 2]
            d5 = node_bbox_max[cur_node, 2] - pz
            d_safe = d0
            if d1 < d_safe:
                d_safe = d1
            if d2 < d_safe:
                d_safe = d2
            if d3 < d_safe:
                d_safe = d3
            if d4 < d_safe:
                d_safe = d4
            if d5 < d_safe:
                d_safe = d5
            interior_tol = epsil_nm * 10.0
            if interior_tol < 1.0e-6:
                interior_tol = 1.0e-6
            if s_free < d_safe - interior_tol - 2.0 * epsil_nm:
                fast_interior = True

        if fast_interior:
            dist = s_free
            nx = 0.0
            ny = 0.0
            nz = 0.0
            next_node = cur_node
            next_med = m
        else:
            dist, nx, ny, nz, next_node, next_med = _cuda_find_next_boundary(
                px,
                py,
                pz,
                direction[i, 0],
                direction[i, 1],
                direction[i, 2],
                cur_node,
                m,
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

        pos[i, 0] += dist * direction[i, 0]
        pos[i, 1] += dist * direction[i, 1]
        pos[i, 2] += dist * direction[i, 2]
        path_len[i] += dist
        speed = C_NM_NS if is_photon else _cuda_electron_speed(e_cur)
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


@cuda.jit
def kernel_phase_b_boundary_cuda(
    n_active,
    pos,
    direction,
    energy,
    time_ns,
    track_id,
    event_id,
    event_time_ns,
    pixel_ix,
    pixel_iy,
    generation,
    species_hint,
    node_id,
    medium_id,
    origin_vol_id,
    alive,
    flags,
    bse_flag,
    entered_specimen,
    rng_state,
    step_action,
    step_norm,
    step_next_node,
    step_next_med,
    vtx_valid,
    vtx_track_id,
    vtx_pos,
    vtx_time_ns,
    vtx_process,
    vtx_vol_id,
    vtx_dE,
    hit_valid,
    hit_event_id,
    hit_track_id,
    hit_det_id,
    hit_seg_id,
    hit_pos,
    hit_dir,
    hit_energy,
    hit_tof_ns,
    hit_pixel_ix,
    hit_pixel_iy,
    hit_species,
    hit_origin_vol,
    node_is_sensitive,
    node_detector_id,
    node_segment_id,
    node_role,
    epsil_nm,
    mat_is_vacuum,
    mat_fermi_eV,
    mat_inner_potential_eV,
):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n_active, stride):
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

        if next_node < 0:
            final_sp = _cuda_finalize_escaped(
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

        if node_is_sensitive[next_node]:
            final_sp = _cuda_finalize_escaped(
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

        dx = direction[i, 0]
        dy = direction[i, 1]
        dz = direction[i, 2]
        nx = step_norm[i, 0]
        ny = step_norm[i, 1]
        nz = step_norm[i, 2]

        c_i = dx * nx + dy * ny + dz * nz
        if c_i < 0.0:
            nx = -nx
            ny = -ny
            nz = -nz
            c_i = -c_i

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

        u0_a = mat_inner_potential_eV[cur_med]
        u0_b = mat_inner_potential_eV[next_med]
        ef_a = mat_fermi_eV[cur_med]
        ef_b = mat_fermi_eV[next_med]
        delta_u = u0_a - u0_b
        e_tot_a = energy[i] + ef_a
        e_perp = e_tot_a * c_i * c_i

        transmitted = False
        if delta_u <= 0.0:
            t_prob = _cuda_surface_barrier_transmission(e_perp, delta_u)
            u_bar = _cuda_rng_next_f64(rng_state, i)
            transmitted = u_bar < t_prob
        else:
            if e_perp > delta_u:
                t_prob = _cuda_surface_barrier_transmission(e_perp, delta_u)
                u_bar = _cuda_rng_next_f64(rng_state, i)
                transmitted = u_bar < t_prob

        if not transmitted:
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


@cuda.jit
def kernel_phase_c_scatter_cuda(
    n_active,
    pos,
    direction,
    energy,
    time_ns,
    track_id,
    event_id,
    event_time_ns,
    pixel_ix,
    pixel_iy,
    generation,
    species_hint,
    node_id,
    medium_id,
    alive,
    flags,
    bse_flag,
    entered_specimen,
    rng_state,
    step_action,
    sec_valid,
    sec_pos,
    sec_dir,
    sec_energy,
    sec_time_ns,
    sec_parent_id,
    sec_event_id,
    sec_event_time_ns,
    sec_pixel_ix,
    sec_pixel_iy,
    sec_generation,
    sec_species,
    sec_node_id,
    sec_medium_id,
    sec_bse_flag,
    sec_entered_specimen,
    sec_rng_seed,
    vtx_valid,
    vtx_track_id,
    vtx_pos,
    vtx_time_ns,
    vtx_process,
    vtx_vol_id,
    vtx_dE,
    edep_valid,
    edep_pos,
    edep_charge_e,
    edep_energy_eV,
    node_role,
    mat_is_metal,
    mat_Z_eff,
    mat_fermi_eV,
    mat_band_gap_eV,
    mat_plasmon_eV,
    mat_lo_phonon_eV,
    mat_min_energy_eV,
    rate_elastic,
    rate_inelastic,
    rate_ionization,
    rate_phonon_ac,
    rate_phonon_lo_em,
    rate_phonon_lo_ab,
    rate_polaron,
    rate_brem,
    rate_total,
    inel_omega,
    inel_cdf,
    elem_count,
    elem_Z,
    elem_n_nm3,
    shell_count,
    shell_binding_eV,
    shell_n_elec,
    shell_elem_n_nm3,
    shell_fluor_yield,
    shell_xray_eV,
    shell_auger_eV,
    e_min_eV,
    log_e_min,
    inv_dlog_e,
    n_energy,
    n_omega,
    max_generation,
    enable_auger,
    enable_xray,
    enable_brem,
):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n_active, stride):
        s0 = 2 * i
        s1 = s0 + 1
        sec_valid[s0] = 0
        sec_valid[s1] = 0

        if alive[i] == 0 or step_action[i] != ACTION_BULK_SCATTER:
            continue

        m = medium_id[i]
        e_cur = energy[i]
        r_el = _cuda_lookup_rate(rate_elastic, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_in = _cuda_lookup_rate(rate_inelastic, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_ion = _cuda_lookup_rate(rate_ionization, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_ac = _cuda_lookup_rate(rate_phonon_ac, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_lo_em = _cuda_lookup_rate(
            rate_phonon_lo_em, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy
        )
        r_lo_ab = _cuda_lookup_rate(
            rate_phonon_lo_ab, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy
        )
        r_pol = _cuda_lookup_rate(rate_polaron, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
        r_br = (
            _cuda_lookup_rate(rate_brem, m, e_cur, e_min_eV, log_e_min, inv_dlog_e, n_energy)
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

        pick = _cuda_rng_next_f64(rng_state, i) * r_tot
        phi = 2.0 * math.pi * _cuda_rng_next_f64(rng_state, i)
        cur_node = node_id[i]
        cur_role = node_role[cur_node]
        dx = direction[i, 0]
        dy = direction[i, 1]
        dz = direction[i, 2]

        proc = PROC_ELASTIC
        dE = 0.0
        charge_delta = 0.0
        energy_dep = 0.0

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
                    el_tot += elem_n_nm3[m, j] * _cuda_mott_sigma(e_cur, elem_Z[m, j])
                if el_tot > 0.0:
                    u_el = _cuda_rng_next_f64(rng_state, i) * el_tot
                    el_acc = 0.0
                    for j in range(n_el):
                        el_acc += elem_n_nm3[m, j] * _cuda_mott_sigma(e_cur, elem_Z[m, j])
                        if u_el <= el_acc:
                            z_i = elem_Z[m, j]
                            break

            e_keV = e_cur / 1000.0 if e_cur > 1.0 else 1.0e-3
            z15 = z_i**1.5
            f_iso = (0.002 * z15) / (math.sqrt(e_keV) + 0.01 * z15)
            if f_iso > 0.5:
                f_iso = 0.5
            u1 = _cuda_rng_next_f64(rng_state, i)
            u2 = _cuda_rng_next_f64(rng_state, i)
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
            ndx, ndy, ndz = _cuda_rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            if generation[i] == 0 and entered_specimen[i] == 1 and ndz > 0.0:
                bse_flag[i] = 1

        elif pick < acc + r_in:
            proc = PROC_INELASTIC_PLASMON
            e_cl = e_cur if e_cur > e_min_eV else e_min_eV
            ie = int((math.log(e_cl) - log_e_min) * inv_dlog_e)
            if ie < 0:
                ie = 0
            elif ie >= n_energy:
                ie = n_energy - 1
            if inel_cdf[m, ie, n_omega - 1] <= 0.0 and ie + 1 < n_energy:
                ie += 1

            u_w = _cuda_rng_next_f64(rng_state, i)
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
            ndx, ndy, ndz = _cuda_rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz

            if mat_is_metal[m] == 1:
                u_f = _cuda_rng_next_f64(rng_state, i)
                e_prime = ef * (u_f ** (2.0 / 3.0))
                se_E = dE + e_prime - ef
            else:
                u_v = _cuda_rng_next_f64(rng_state, i)
                e_avail = dE - mat_band_gap_eV[m]
                se_E = e_avail * u_v if e_avail > 0.0 else 0.0
            if se_E < 0.0:
                se_E = 0.0

            energy[i] = e_cur - dE if e_cur > dE else 0.0
            energy_dep = dE

            if se_E >= mat_min_energy_eV[m] and generation[i] < max_generation:
                cos_s = math.sqrt(ratio_de) if ratio_de < 1.0 else 1.0
                sdx, sdy, sdz = _cuda_rotate_direction(dx, dy, dz, cos_s, phi + math.pi)
                sec_sp = _cuda_classify_secondary(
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
                sec_rng_seed[s0] = _cuda_splitmix64(rng_state[i] ^ np.uint64(s0 + 1))
                charge_delta += 1.0

        elif pick < acc + r_in + r_ion and shell_count[m] > 0:
            n_sh = shell_count[m]
            s_tot = 0.0
            for s_idx in range(n_sh):
                s_tot += shell_elem_n_nm3[m, s_idx] * _cuda_gryzinski_sigma(
                    e_cur, shell_binding_eV[m, s_idx], shell_n_elec[m, s_idx]
                )
            if s_tot <= 0.0:
                # Sub-threshold electron (e_cur <= min(E_b)): interpolated rate_ionization
                # was non-zero across the threshold bin. Treat as clean null scatter.
                continue

            proc = PROC_INELASTIC_IONIZATION
            chosen_s = -1
            u_s = _cuda_rng_next_f64(rng_state, i) * s_tot
            s_acc = 0.0
            for s_idx in range(n_sh):
                s_term = shell_elem_n_nm3[m, s_idx] * _cuda_gryzinski_sigma(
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
            u_e = _cuda_rng_next_f64(rng_state, i)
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
            ndx, ndy, ndz = _cuda_rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = e_cur - dE if e_cur > dE else 0.0
            energy_dep = dE

            if se_E >= mat_min_energy_eV[m] and generation[i] < max_generation:
                cos_s = math.sqrt(ratio_de) if ratio_de < 1.0 else 1.0
                sdx, sdy, sdz = _cuda_rotate_direction(dx, dy, dz, cos_s, phi + math.pi)
                sec_sp = _cuda_classify_secondary(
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
                sec_rng_seed[s0] = _cuda_splitmix64(rng_state[i] ^ np.uint64(s0 + 1))
                charge_delta += 1.0

            if generation[i] < max_generation:
                u_rel = _cuda_rng_next_f64(rng_state, i)
                u_iso_c = 1.0 - 2.0 * _cuda_rng_next_f64(rng_state, i)
                u_iso_p = 2.0 * math.pi * _cuda_rng_next_f64(rng_state, i)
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
                        sec_rng_seed[s1] = _cuda_splitmix64(rng_state[i] ^ np.uint64(s1 + 1))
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
                        sec_rng_seed[s1] = _cuda_splitmix64(rng_state[i] ^ np.uint64(s1 + 1))
                        charge_delta += 1.0

        elif pick < acc + r_in + r_ion + r_ac:
            proc = PROC_PHONON_ACOUSTIC
            cos_th = 1.0 - 2.0 * _cuda_rng_next_f64(rng_state, i)
            ndx, ndy, ndz = _cuda_rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            dE = 0.025 if e_cur > 0.025 else e_cur
            energy[i] = e_cur - dE
            energy_dep = dE

        elif pick < acc + r_in + r_ion + r_ac + r_lo_em:
            proc = PROC_PHONON_LO
            hw = mat_lo_phonon_eV[m]
            dE = hw
            e_new = e_cur - hw if e_cur > hw else 0.0
            u_f = _cuda_rng_next_f64(rng_state, i)
            cos_th = _cuda_sample_frohlich(e_cur, e_new, u_f)
            ndx, ndy, ndz = _cuda_rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = e_new
            energy_dep = hw

        elif pick < acc + r_in + r_ion + r_ac + r_lo_em + r_lo_ab:
            proc = PROC_PHONON_LO
            hw = mat_lo_phonon_eV[m]
            dE = -hw
            e_new = e_cur + hw
            u_f = _cuda_rng_next_f64(rng_state, i)
            cos_th = _cuda_sample_frohlich(e_cur, e_new, u_f)
            ndx, ndy, ndz = _cuda_rotate_direction(dx, dy, dz, cos_th, phi)
            direction[i, 0] = ndx
            direction[i, 1] = ndy
            direction[i, 2] = ndz
            energy[i] = e_new

        elif pick < acc + r_in + r_ion + r_ac + r_lo_em + r_lo_ab + r_pol:
            proc = PROC_POLARON_TRAP
            dE = e_cur
            energy_dep = e_cur
            charge_delta -= 1.0
            energy[i] = 0.0
            alive[i] = 0
            flags[i] = flags[i] | FLAG_TRAPPED | FLAG_TERMINATED

        else:
            proc = PROC_XRAY_EMIT
            k_min = BREM_MIN_ENERGY_EV if BREM_MIN_ENERGY_EV < 0.5 * e_cur else 0.5 * e_cur
            if k_min < 1.0:
                k_min = 1.0
            u_k = _cuda_rng_next_f64(rng_state, i)
            k_eV = k_min * ((e_cur / k_min) ** u_k) if e_cur > k_min else e_cur
            if k_eV > e_cur:
                k_eV = e_cur
            dE = k_eV
            energy[i] = e_cur - k_eV if e_cur > k_eV else 0.0
            if enable_brem == 1 and generation[i] < max_generation and k_eV > 0.0:
                u_iso_c = 1.0 - 2.0 * _cuda_rng_next_f64(rng_state, i)
                u_iso_p = 2.0 * math.pi * _cuda_rng_next_f64(rng_state, i)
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
                sec_rng_seed[s1] = _cuda_splitmix64(rng_state[i] ^ np.uint64(s1 + 1))

        if alive[i] == 1 and energy[i] < mat_min_energy_eV[m]:
            alive[i] = 0
            flags[i] = flags[i] | FLAG_TERMINATED
            charge_delta -= 1.0
            energy_dep += energy[i]
            energy[i] = 0.0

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


@cuda.jit(device=True)
def _cuda_point_aabb_dist_sq(px, py, pz, bmin, bmax, node):
    d2 = 0.0
    bx0 = bmin[node, 0]
    bx1 = bmax[node, 0]
    if px < bx0:
        t = bx0 - px
        d2 += t * t
    elif px > bx1:
        t = px - bx1
        d2 += t * t

    by0 = bmin[node, 1]
    by1 = bmax[node, 1]
    if py < by0:
        t = by0 - py
        d2 += t * t
    elif py > by1:
        t = py - by1
        d2 += t * t

    bz0 = bmin[node, 2]
    bz1 = bmax[node, 2]
    if pz < bz0:
        t = bz0 - pz
        d2 += t * t
    elif pz > bz1:
        t = pz - bz1
        d2 += t * t
    return d2


@cuda.jit(device=True)
def _cuda_point_tri_dist_sq(px, py, pz, tri_v0, tri_v1, tri_v2, j):
    ax = tri_v0[j, 0]
    ay = tri_v0[j, 1]
    az = tri_v0[j, 2]
    bx = tri_v1[j, 0]
    by = tri_v1[j, 1]
    bz = tri_v1[j, 2]
    cx = tri_v2[j, 0]
    cy = tri_v2[j, 1]
    cz = tri_v2[j, 2]

    abx = bx - ax
    aby = by - ay
    abz = bz - az
    acx = cx - ax
    acy = cy - ay
    acz = cz - az

    apx = px - ax
    apy = py - ay
    apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz

    bpx = px - bx
    bpy = py - by
    bpz = pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 1.0e-30 else 0.0
        qx = ax + v * abx - px
        qy = ay + v * aby - py
        qz = az + v * abz - pz
        return qx * qx + qy * qy + qz * qz

    cpx = px - cx
    cpy = py - cy
    cpz = pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 1.0e-30 else 0.0
        qx = ax + w * acx - px
        qy = ay + w * acy - py
        qz = az + w * acz - pz
        return qx * qx + qy * qy + qz * qz

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 1.0e-30 else 0.0
        qx = bx + w * (cx - bx) - px
        qy = by + w * (cy - by) - py
        qz = bz + w * (cz - bz) - pz
        return qx * qx + qy * qy + qz * qz

    denom = va + vb + vc
    if denom <= 1.0e-30:
        return apx * apx + apy * apy + apz * apz
    inv_d = 1.0 / denom
    v = vb * inv_d
    w = vc * inv_d
    qx = ax + abx * v + acx * w - px
    qy = ay + aby * v + acy * w - py
    qz = az + abz * v + acz * w - pz
    return qx * qx + qy * qy + qz * qz


@cuda.jit(device=True)
def _cuda_bvh_safety_distance(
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
):
    if bvh_left.shape[0] == 0:
        return 0.0
    best_d2 = 1.0e60
    stack_node = cuda.local.array(64, int32)
    stack_d2 = cuda.local.array(64, float64)
    stack_node[0] = 0
    stack_d2[0] = _cuda_point_aabb_dist_sq(px, py, pz, bvh_bbox_min, bvh_bbox_max, 0)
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
            for j in range(start, start + cnt):
                d2 = _cuda_point_tri_dist_sq(px, py, pz, tri_v0, tri_v1, tri_v2, j)
                if d2 < best_d2:
                    best_d2 = d2
        else:
            l_idx = bvh_left[node]
            r_idx = bvh_right[node]
            dl = _cuda_point_aabb_dist_sq(px, py, pz, bvh_bbox_min, bvh_bbox_max, l_idx) if l_idx >= 0 else 1.0e60
            dr = _cuda_point_aabb_dist_sq(px, py, pz, bvh_bbox_min, bvh_bbox_max, r_idx) if r_idx >= 0 else 1.0e60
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


@cuda.jit(device=True)
def _cuda_smooth_box_mask(coord, c_min, c_max, ew):
    if ew <= 0.0:
        return 1.0 if (coord >= c_min and coord <= c_max) else 0.0
    inv_w = 1.0 / ew
    low = 0.5 * (1.0 + math.tanh((coord - c_min) * inv_w))
    high = 0.5 * (1.0 + math.tanh((c_max - coord) * inv_w))
    return low * high


@cuda.jit(device=True)
def _cuda_smooth_radial_mask(r, r_max, ew):
    if r_max >= 1.0e29:
        return 1.0
    if ew <= 0.0:
        return 1.0 if r <= r_max else 0.0
    return 0.5 * (1.0 + math.tanh((r_max - r) / ew))


@cuda.jit(device=True)
def _cuda_eval_fast_vacuum_em(px, py, pz, em_params):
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
            mz = _cuda_smooth_box_mask(pz, em_params[k, 4], em_params[k, 5], em_params[k, 9])
            mr = _cuda_smooth_radial_mask(r, em_params[k, 6], em_params[k, 9])
            w = mz * mr
            ex += em_params[k, 1] * w
            ey += em_params[k, 2] * w
            ez += em_params[k, 3] * w
        elif ctype == EM_TYPE_RETARDING:
            dx = px - em_params[k, 7]
            dy = py - em_params[k, 8]
            r = math.sqrt(dx * dx + dy * dy)
            mz = _cuda_smooth_box_mask(pz, em_params[k, 4], em_params[k, 5], em_params[k, 9])
            mr = _cuda_smooth_radial_mask(r, em_params[k, 6], em_params[k, 9])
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


@cuda.jit
def kernel_vacuum_lorentz_cuda(
    n_active,
    pos,
    direction,
    energy,
    time_ns,
    track_id,
    event_id,
    pixel_ix,
    pixel_iy,
    generation,
    species_hint,
    node_id,
    medium_id,
    origin_vol_id,
    path_len,
    alive,
    flags,
    bse_flag,
    entered_specimen,
    step_action,
    vtx_valid,
    vtx_track_id,
    vtx_pos,
    vtx_time_ns,
    vtx_process,
    vtx_vol_id,
    vtx_dE,
    hit_valid,
    hit_event_id,
    hit_track_id,
    hit_det_id,
    hit_seg_id,
    hit_pos,
    hit_dir,
    hit_energy,
    hit_tof_ns,
    hit_pixel_ix,
    hit_pixel_iy,
    hit_species,
    hit_origin_vol,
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
    node_is_sensitive,
    node_detector_id,
    node_segment_id,
    node_role,
    node_bbox_min,
    node_bbox_max,
    world_bbox_min,
    world_bbox_max,
    epsil_nm,
    mat_is_vacuum,
    mat_fermi_eV,
    mat_inner_potential_eV,
    em_params,
    vacuum_max_step_nm,
):
    inv_c2 = 1.0 / (C_NM_NS * C_NM_NS)
    mc2 = M_E_EV_C2
    alpha_E = -E_OVER_ME_NM_NS2_PER_V_NM
    alpha_B = -E_OVER_ME_RAD_NS_PER_T
    dt_min_ns = 1.0e-9
    dt_max_ns = 1.0

    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n_active, stride):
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

        d_safe = _cuda_bvh_safety_distance(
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

        ex, ey, ez, bx, by, bz = _cuda_eval_fast_vacuum_em(px, py, pz, em_params)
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

        half_dt = 0.5 * dt
        xh = px + half_dt * vx
        yh = py + half_dt * vy
        zh = pz + half_dt * vz
        ex_h, ey_h, ez_h, bx_h, by_h, bz_h = _cuda_eval_fast_vacuum_em(xh, yh, zh, em_params)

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

        dist, bnx, bny, bnz, next_node, next_med = _cuda_find_next_boundary(
            px,
            py,
            pz,
            cdx,
            cdy,
            cdz,
            cur_node,
            m,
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
                final_sp = _cuda_finalize_escaped(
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
                final_sp = _cuda_finalize_escaped(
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

            loc_node, loc_med = _cuda_locate_point(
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


# ---------------------------------------------------------------------------
# CUDA / CUDASIM Wavefront Step Launcher
# ---------------------------------------------------------------------------


def run_wavefront_step_cuda(
    wf: WavefrontBuffers,
    dev_geom: DeviceGeometry,
    dev_mats: DeviceMaterials,
    *,
    max_vacuum_step_nm: float = 1.0e5,
    max_generation: int = 8,
    enable_auger: bool = True,
    enable_xray: bool = True,
    enable_brem: bool = True,
    skip_vacuum_electrons: bool = False,
    threads_per_block: int = 128,
    d_em_params: Any | None = None,
    vacuum_lorentz_max_step_nm: float = 50.0,
) -> None:
    """Launch Phases A -> B -> C (and optional analytical Vacuum Lorentz) on CUDA/CUDASIM."""
    n = wf.n_active
    if n <= 0:
        return

    cudasim = is_cudasim_enabled()
    if cudasim:
        launch_blocks = 1
        launch_tpb = 1
    else:
        launch_blocks = (n + threads_per_block - 1) // threads_per_block
        launch_tpb = threads_per_block

    # Upload active wavefront buffers
    d_pos = cuda.to_device(wf.pos)
    d_dir = cuda.to_device(wf.dir)
    d_energy = cuda.to_device(wf.energy)
    d_time_ns = cuda.to_device(wf.time_ns)
    d_track_id = cuda.to_device(wf.track_id)
    d_event_id = cuda.to_device(wf.event_id)
    d_event_time_ns = cuda.to_device(wf.event_time_ns)
    d_pixel_ix = cuda.to_device(wf.pixel_ix)
    d_pixel_iy = cuda.to_device(wf.pixel_iy)
    d_generation = cuda.to_device(wf.generation)
    d_species_hint = cuda.to_device(wf.species_hint)
    d_node_id = cuda.to_device(wf.node_id)
    d_medium_id = cuda.to_device(wf.medium_id)
    d_origin_vol_id = cuda.to_device(wf.origin_vol_id)
    d_path_len = cuda.to_device(wf.path_len)
    d_alive = cuda.to_device(wf.alive)
    d_flags = cuda.to_device(wf.flags)
    d_bse_flag = cuda.to_device(wf.bse_flag)
    d_entered_specimen = cuda.to_device(wf.entered_specimen)
    d_rng_state = cuda.to_device(wf.rng_state)

    d_step_action = cuda.to_device(wf.step_action)
    d_step_dist = cuda.to_device(wf.step_dist)
    d_step_norm = cuda.to_device(wf.step_norm)
    d_step_next_node = cuda.to_device(wf.step_next_node)
    d_step_next_med = cuda.to_device(wf.step_next_med)

    d_sec_valid = cuda.to_device(wf.sec_valid)
    d_sec_pos = cuda.to_device(wf.sec_pos)
    d_sec_dir = cuda.to_device(wf.sec_dir)
    d_sec_energy = cuda.to_device(wf.sec_energy)
    d_sec_time_ns = cuda.to_device(wf.sec_time_ns)
    d_sec_parent_id = cuda.to_device(wf.sec_parent_id)
    d_sec_event_id = cuda.to_device(wf.sec_event_id)
    d_sec_event_time_ns = cuda.to_device(wf.sec_event_time_ns)
    d_sec_pixel_ix = cuda.to_device(wf.sec_pixel_ix)
    d_sec_pixel_iy = cuda.to_device(wf.sec_pixel_iy)
    d_sec_generation = cuda.to_device(wf.sec_generation)
    d_sec_species = cuda.to_device(wf.sec_species)
    d_sec_node_id = cuda.to_device(wf.sec_node_id)
    d_sec_medium_id = cuda.to_device(wf.sec_medium_id)
    d_sec_bse_flag = cuda.to_device(wf.sec_bse_flag)
    d_sec_entered_specimen = cuda.to_device(wf.sec_entered_specimen)
    d_sec_rng_seed = cuda.to_device(wf.sec_rng_seed)

    d_vtx_valid = cuda.to_device(wf.vtx_valid)
    d_vtx_track_id = cuda.to_device(wf.vtx_track_id)
    d_vtx_pos = cuda.to_device(wf.vtx_pos)
    d_vtx_time_ns = cuda.to_device(wf.vtx_time_ns)
    d_vtx_process = cuda.to_device(wf.vtx_process)
    d_vtx_vol_id = cuda.to_device(wf.vtx_vol_id)
    d_vtx_dE = cuda.to_device(wf.vtx_dE)

    d_hit_valid = cuda.to_device(wf.hit_valid)
    d_hit_event_id = cuda.to_device(wf.hit_event_id)
    d_hit_track_id = cuda.to_device(wf.hit_track_id)
    d_hit_det_id = cuda.to_device(wf.hit_det_id)
    d_hit_seg_id = cuda.to_device(wf.hit_seg_id)
    d_hit_pos = cuda.to_device(wf.hit_pos)
    d_hit_dir = cuda.to_device(wf.hit_dir)
    d_hit_energy = cuda.to_device(wf.hit_energy)
    d_hit_tof_ns = cuda.to_device(wf.hit_tof_ns)
    d_hit_pixel_ix = cuda.to_device(wf.hit_pixel_ix)
    d_hit_pixel_iy = cuda.to_device(wf.hit_pixel_iy)
    d_hit_species = cuda.to_device(wf.hit_species)
    d_hit_origin_vol = cuda.to_device(wf.hit_origin_vol)

    d_edep_valid = cuda.to_device(wf.edep_valid)
    d_edep_pos = cuda.to_device(wf.edep_pos)
    d_edep_charge_e = cuda.to_device(wf.edep_charge_e)
    d_edep_energy_eV = cuda.to_device(wf.edep_energy_eV)

    with contextlib.ExitStack() as stack:
        if cudasim:
            stack.enter_context(np.errstate(over="ignore"))
            stack.enter_context(warnings.catch_warnings())
            warnings.filterwarnings(
                "ignore",
                message="overflow encountered in scalar",
                category=RuntimeWarning,
            )
        kernel_phase_a_step_cuda[launch_blocks, launch_tpb](
            n,
            d_pos,
            d_dir,
            d_energy,
            d_time_ns,
            d_species_hint,
            d_node_id,
            d_medium_id,
            d_path_len,
            d_alive,
            d_flags,
            d_rng_state,
            d_step_action,
            d_step_dist,
            d_step_norm,
            d_step_next_node,
            d_step_next_med,
            d_edep_valid,
            d_edep_pos,
            d_edep_charge_e,
            d_edep_energy_eV,
            dev_geom.tri_v0,
            dev_geom.tri_v1,
            dev_geom.tri_v2,
            dev_geom.tri_normal,
            dev_geom.tri_node_id,
            dev_geom.bvh_bbox_min,
            dev_geom.bvh_bbox_max,
            dev_geom.bvh_left,
            dev_geom.bvh_right,
            dev_geom.bvh_tri_start,
            dev_geom.bvh_tri_count,
            dev_geom.node_depth,
            dev_geom.node_medium_id,
            dev_geom.node_bbox_min,
            dev_geom.node_bbox_max,
            dev_geom.node_interior_clear,
            dev_geom.world_bbox_min,
            dev_geom.world_bbox_max,
            dev_geom.epsil_nm,
            dev_mats.mat_is_vacuum,
            dev_mats.mat_min_energy_eV,
            dev_mats.mat_max_step_nm,
            dev_mats.rate_total,
            dev_mats.e_min_eV,
            dev_mats.log_e_min,
            dev_mats.inv_dlog_e,
            dev_mats.n_energy,
            float(max_vacuum_step_nm),
            1 if skip_vacuum_electrons else 0,
        )

        kernel_phase_b_boundary_cuda[launch_blocks, launch_tpb](
            n,
            d_pos,
            d_dir,
            d_energy,
            d_time_ns,
            d_track_id,
            d_event_id,
            d_event_time_ns,
            d_pixel_ix,
            d_pixel_iy,
            d_generation,
            d_species_hint,
            d_node_id,
            d_medium_id,
            d_origin_vol_id,
            d_alive,
            d_flags,
            d_bse_flag,
            d_entered_specimen,
            d_rng_state,
            d_step_action,
            d_step_norm,
            d_step_next_node,
            d_step_next_med,
            d_vtx_valid,
            d_vtx_track_id,
            d_vtx_pos,
            d_vtx_time_ns,
            d_vtx_process,
            d_vtx_vol_id,
            d_vtx_dE,
            d_hit_valid,
            d_hit_event_id,
            d_hit_track_id,
            d_hit_det_id,
            d_hit_seg_id,
            d_hit_pos,
            d_hit_dir,
            d_hit_energy,
            d_hit_tof_ns,
            d_hit_pixel_ix,
            d_hit_pixel_iy,
            d_hit_species,
            d_hit_origin_vol,
            dev_geom.node_is_sensitive,
            dev_geom.node_detector_id,
            dev_geom.node_segment_id,
            dev_geom.node_role,
            dev_geom.epsil_nm,
            dev_mats.mat_is_vacuum,
            dev_mats.mat_fermi_eV,
            dev_mats.mat_inner_potential_eV,
        )

        kernel_phase_c_scatter_cuda[launch_blocks, launch_tpb](
            n,
            d_pos,
            d_dir,
            d_energy,
            d_time_ns,
            d_track_id,
            d_event_id,
            d_event_time_ns,
            d_pixel_ix,
            d_pixel_iy,
            d_generation,
            d_species_hint,
            d_node_id,
            d_medium_id,
            d_alive,
            d_flags,
            d_bse_flag,
            d_entered_specimen,
            d_rng_state,
            d_step_action,
            d_sec_valid,
            d_sec_pos,
            d_sec_dir,
            d_sec_energy,
            d_sec_time_ns,
            d_sec_parent_id,
            d_sec_event_id,
            d_sec_event_time_ns,
            d_sec_pixel_ix,
            d_sec_pixel_iy,
            d_sec_generation,
            d_sec_species,
            d_sec_node_id,
            d_sec_medium_id,
            d_sec_bse_flag,
            d_sec_entered_specimen,
            d_sec_rng_seed,
            d_vtx_valid,
            d_vtx_track_id,
            d_vtx_pos,
            d_vtx_time_ns,
            d_vtx_process,
            d_vtx_vol_id,
            d_vtx_dE,
            d_edep_valid,
            d_edep_pos,
            d_edep_charge_e,
            d_edep_energy_eV,
            dev_geom.node_role,
            dev_mats.mat_is_metal,
            dev_mats.mat_Z_eff,
            dev_mats.mat_fermi_eV,
            dev_mats.mat_band_gap_eV,
            dev_mats.mat_plasmon_eV,
            dev_mats.mat_lo_phonon_eV,
            dev_mats.mat_min_energy_eV,
            dev_mats.rate_elastic,
            dev_mats.rate_inelastic,
            dev_mats.rate_ionization,
            dev_mats.rate_phonon_ac,
            dev_mats.rate_phonon_lo_em,
            dev_mats.rate_phonon_lo_ab,
            dev_mats.rate_polaron,
            dev_mats.rate_brem,
            dev_mats.rate_total,
            dev_mats.inel_omega,
            dev_mats.inel_cdf,
            dev_mats.elem_count,
            dev_mats.elem_Z,
            dev_mats.elem_n_nm3,
            dev_mats.shell_count,
            dev_mats.shell_binding_eV,
            dev_mats.shell_n_elec,
            dev_mats.shell_elem_n_nm3,
            dev_mats.shell_fluor_yield,
            dev_mats.shell_xray_eV,
            dev_mats.shell_auger_eV,
            dev_mats.e_min_eV,
            dev_mats.log_e_min,
            dev_mats.inv_dlog_e,
            dev_mats.n_energy,
            dev_mats.n_omega,
            int(max_generation),
            1 if enable_auger else 0,
            1 if enable_xray else 0,
            1 if enable_brem else 0,
        )

        if skip_vacuum_electrons and d_em_params is not None:
            kernel_vacuum_lorentz_cuda[launch_blocks, launch_tpb](
                n,
                d_pos,
                d_dir,
                d_energy,
                d_time_ns,
                d_track_id,
                d_event_id,
                d_pixel_ix,
                d_pixel_iy,
                d_generation,
                d_species_hint,
                d_node_id,
                d_medium_id,
                d_origin_vol_id,
                d_path_len,
                d_alive,
                d_flags,
                d_bse_flag,
                d_entered_specimen,
                d_step_action,
                d_vtx_valid,
                d_vtx_track_id,
                d_vtx_pos,
                d_vtx_time_ns,
                d_vtx_process,
                d_vtx_vol_id,
                d_vtx_dE,
                d_hit_valid,
                d_hit_event_id,
                d_hit_track_id,
                d_hit_det_id,
                d_hit_seg_id,
                d_hit_pos,
                d_hit_dir,
                d_hit_energy,
                d_hit_tof_ns,
                d_hit_pixel_ix,
                d_hit_pixel_iy,
                d_hit_species,
                d_hit_origin_vol,
                dev_geom.tri_v0,
                dev_geom.tri_v1,
                dev_geom.tri_v2,
                dev_geom.tri_normal,
                dev_geom.tri_node_id,
                dev_geom.bvh_bbox_min,
                dev_geom.bvh_bbox_max,
                dev_geom.bvh_left,
                dev_geom.bvh_right,
                dev_geom.bvh_tri_start,
                dev_geom.bvh_tri_count,
                dev_geom.node_depth,
                dev_geom.node_medium_id,
                dev_geom.node_is_sensitive,
                dev_geom.node_detector_id,
                dev_geom.node_segment_id,
                dev_geom.node_role,
                dev_geom.node_bbox_min,
                dev_geom.node_bbox_max,
                dev_geom.world_bbox_min,
                dev_geom.world_bbox_max,
                dev_geom.epsil_nm,
                dev_mats.mat_is_vacuum,
                dev_mats.mat_fermi_eV,
                dev_mats.mat_inner_potential_eV,
                d_em_params,
                float(vacuum_lorentz_max_step_nm),
            )

    # Copy updated state & outputs back to host
    wf.pos[:] = d_pos.copy_to_host()
    wf.dir[:] = d_dir.copy_to_host()
    wf.energy[:] = d_energy.copy_to_host()
    wf.time_ns[:] = d_time_ns.copy_to_host()
    wf.species_hint[:] = d_species_hint.copy_to_host()
    wf.node_id[:] = d_node_id.copy_to_host()
    wf.medium_id[:] = d_medium_id.copy_to_host()
    wf.path_len[:] = d_path_len.copy_to_host()
    wf.alive[:] = d_alive.copy_to_host()
    wf.flags[:] = d_flags.copy_to_host()
    wf.bse_flag[:] = d_bse_flag.copy_to_host()
    wf.entered_specimen[:] = d_entered_specimen.copy_to_host()
    wf.rng_state[:] = d_rng_state.copy_to_host()
    wf.step_action[:] = d_step_action.copy_to_host()

    wf.sec_valid[:] = d_sec_valid.copy_to_host()
    wf.sec_pos[:] = d_sec_pos.copy_to_host()
    wf.sec_dir[:] = d_sec_dir.copy_to_host()
    wf.sec_energy[:] = d_sec_energy.copy_to_host()
    wf.sec_time_ns[:] = d_sec_time_ns.copy_to_host()
    wf.sec_parent_id[:] = d_sec_parent_id.copy_to_host()
    wf.sec_event_id[:] = d_sec_event_id.copy_to_host()
    wf.sec_event_time_ns[:] = d_sec_event_time_ns.copy_to_host()
    wf.sec_pixel_ix[:] = d_sec_pixel_ix.copy_to_host()
    wf.sec_pixel_iy[:] = d_sec_pixel_iy.copy_to_host()
    wf.sec_generation[:] = d_sec_generation.copy_to_host()
    wf.sec_species[:] = d_sec_species.copy_to_host()
    wf.sec_node_id[:] = d_sec_node_id.copy_to_host()
    wf.sec_medium_id[:] = d_sec_medium_id.copy_to_host()
    wf.sec_bse_flag[:] = d_sec_bse_flag.copy_to_host()
    wf.sec_entered_specimen[:] = d_sec_entered_specimen.copy_to_host()
    wf.sec_rng_seed[:] = d_sec_rng_seed.copy_to_host()

    wf.vtx_valid[:] = d_vtx_valid.copy_to_host()
    wf.vtx_track_id[:] = d_vtx_track_id.copy_to_host()
    wf.vtx_pos[:] = d_vtx_pos.copy_to_host()
    wf.vtx_time_ns[:] = d_vtx_time_ns.copy_to_host()
    wf.vtx_process[:] = d_vtx_process.copy_to_host()
    wf.vtx_vol_id[:] = d_vtx_vol_id.copy_to_host()
    wf.vtx_dE[:] = d_vtx_dE.copy_to_host()

    wf.hit_valid[:] = d_hit_valid.copy_to_host()
    wf.hit_event_id[:] = d_hit_event_id.copy_to_host()
    wf.hit_track_id[:] = d_hit_track_id.copy_to_host()
    wf.hit_det_id[:] = d_hit_det_id.copy_to_host()
    wf.hit_seg_id[:] = d_hit_seg_id.copy_to_host()
    wf.hit_pos[:] = d_hit_pos.copy_to_host()
    wf.hit_dir[:] = d_hit_dir.copy_to_host()
    wf.hit_energy[:] = d_hit_energy.copy_to_host()
    wf.hit_tof_ns[:] = d_hit_tof_ns.copy_to_host()
    wf.hit_pixel_ix[:] = d_hit_pixel_ix.copy_to_host()
    wf.hit_pixel_iy[:] = d_hit_pixel_iy.copy_to_host()
    wf.hit_species[:] = d_hit_species.copy_to_host()
    wf.hit_origin_vol[:] = d_hit_origin_vol.copy_to_host()

    wf.edep_valid[:] = d_edep_valid.copy_to_host()
    wf.edep_pos[:] = d_edep_pos.copy_to_host()
    wf.edep_charge_e[:] = d_edep_charge_e.copy_to_host()
    wf.edep_energy_eV[:] = d_edep_energy_eV.copy_to_host()


# Convenience alias
run_wavefront_cuda = run_wavefront_step_cuda
