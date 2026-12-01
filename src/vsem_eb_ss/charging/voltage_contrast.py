"""Voltage contrast physics (PVC, AVC, transient CCVC) and unified ChargingSolver."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from vsem_eb_ss.charging.poisson import DomainBCs, Grid3D, PoissonSolver3D
from vsem_eb_ss.charging.transport import ChargeTransportModel
from vsem_eb_ss.core.constants import (
    EPSILON_0_F_M,
    POOLE_FRENKEL_CONST_EV_SQRT_NM_V,
)
from vsem_eb_ss.fields.em_fields import GridPotentialEField
from vsem_eb_ss.geometry.navigator import CompiledGeometry, Navigator
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.materials import VACUUM, GeoMaterial, MaterialCategory, get_material


def se_yield_modulation(
    surface_potential_V: float | np.ndarray,
    work_function_eV: float = 4.5,
    e_field_V_nm: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Secondary-electron yield modulation factor from local surface potential (PVC/AVC).

    Uses the analytical cumulative integral of the Chung-Everhart SE energy distribution
    ``N(E) ~ E / (E + Phi)^4``:
        ``f_CE(E_min; Phi) = (1 + 3 * E_min / Phi) / (1 + E_min / Phi)^3``
    - Positive ``surface_potential_V > 0`` creates a retarding potential barrier -> suppresses SE
      escape (``< 1.0``, dark PVC).
    - Negative ``surface_potential_V < 0`` accelerates SEs away from the surface -> enhances SE
      collection (``> 1.0``, bright PVC).
    - Extraction field ``e_field_V_nm > 0`` reduces the barrier via Schottky lowering.
    """
    if not math.isfinite(work_function_eV) or work_function_eV <= 0.0:
        raise ValueError(f"work_function_eV must be finite and > 0, got {work_function_eV}")

    is_scalar = np.ndim(surface_potential_V) == 0 and np.ndim(e_field_V_nm) == 0
    phi_s = np.asarray(surface_potential_V, dtype=np.float64)
    e_ext = np.asarray(e_field_V_nm, dtype=np.float64)
    if not np.all(np.isfinite(phi_s)):
        raise ValueError("surface_potential_V must contain only finite values")
    if not np.all(np.isfinite(e_ext)):
        raise ValueError("e_field_V_nm must contain only finite values")
    phi_s, e_ext = np.broadcast_arrays(phi_s, e_ext)

    # Schottky barrier lowering in vacuum: delta_Phi = 0.5 * beta_PF(eps=1) * sqrt(max(E_ext, 0))
    schottky_eV = 0.5 * POOLE_FRENKEL_CONST_EV_SQRT_NM_V * np.sqrt(np.maximum(e_ext, 0.0))
    phi_wf = float(work_function_eV)

    out = np.ones_like(phi_s, dtype=np.float64)

    # Positive surface potential -> Chung-Everhart suppression (< 1.0)
    pos = phi_s > 0.0
    if np.any(pos):
        e_barrier = np.maximum(0.0, phi_s[pos] - schottky_eV[pos])
        u = e_barrier / phi_wf
        out[pos] = (1.0 + 3.0 * u) / ((1.0 + u) ** 3)

    # Negative surface potential -> smooth SE collection enhancement (> 1.0)
    neg = phi_s < 0.0
    if np.any(neg):
        u_neg = (-phi_s[neg] + schottky_eV[neg]) / phi_wf
        f_ce_mirror = (1.0 + 3.0 * u_neg) / ((1.0 + u_neg) ** 3)
        out[neg] = 1.0 + 0.5 * (1.0 - f_ce_mirror)

    if is_scalar:
        return float(out)
    return out


class CCVCModel:
    """Transient Capacitive Coupling Voltage Contrast (CCVC) model for buried conductors.

    Models a buried conductor separated from the scanned dielectric surface by an insulating
    layer of thickness ``dielectric_thickness_nm``, permittivity ``dielectric_eps_r``, and
    conductivity ``dielectric_sigma_S_m``.
    """

    def __init__(
        self,
        dielectric_eps_r: float = 3.9,
        dielectric_thickness_nm: float = 50.0,
        dielectric_sigma_S_m: float = 1.0e-14,
        surface_capacitance_F: float = 1.0e-16,
        area_nm2: float = 2500.0,
        initial_buried_V: float = 0.0,
        initial_surface_V: float = 0.0,
    ) -> None:
        if not math.isfinite(dielectric_eps_r) or dielectric_eps_r <= 0.0:
            raise ValueError(f"dielectric_eps_r must be finite and > 0, got {dielectric_eps_r}")
        if not math.isfinite(dielectric_thickness_nm) or dielectric_thickness_nm <= 0.0:
            raise ValueError(
                f"dielectric_thickness_nm must be finite and > 0, got {dielectric_thickness_nm}"
            )
        if not math.isfinite(dielectric_sigma_S_m) or dielectric_sigma_S_m < 0.0:
            raise ValueError(
                f"dielectric_sigma_S_m must be finite and >= 0, got {dielectric_sigma_S_m}"
            )
        if not math.isfinite(surface_capacitance_F) or surface_capacitance_F < 0.0:
            raise ValueError(
                f"surface_capacitance_F must be finite and >= 0, got {surface_capacitance_F}"
            )
        if not math.isfinite(area_nm2) or area_nm2 <= 0.0:
            raise ValueError(f"area_nm2 must be finite and > 0, got {area_nm2}")
        if not math.isfinite(initial_buried_V):
            raise ValueError(f"initial_buried_V must be finite, got {initial_buried_V}")
        if not math.isfinite(initial_surface_V):
            raise ValueError(f"initial_surface_V must be finite, got {initial_surface_V}")

        self.dielectric_eps_r = float(dielectric_eps_r)
        self.dielectric_thickness_nm = float(dielectric_thickness_nm)
        self.dielectric_sigma_S_m = float(dielectric_sigma_S_m)
        self.surface_capacitance_F = float(surface_capacitance_F)
        self.area_nm2 = float(area_nm2)
        self.buried_voltage_V = float(initial_buried_V)
        self.surface_potential_V = float(initial_surface_V)

    @property
    def tau_rc_ns(self) -> float:
        """Dielectric RC relaxation time ``tau = eps_0 * eps_r / sigma`` in ns."""
        if self.dielectric_sigma_S_m <= 0.0:
            return math.inf
        return 1.0e9 * (EPSILON_0_F_M * self.dielectric_eps_r / self.dielectric_sigma_S_m)

    @property
    def dielectric_capacitance_F(self) -> float:
        """Parallel-plate coupling capacitance ``C_ox = eps_0 * eps_r * A / d`` in Farads."""
        area_m2 = self.area_nm2 * 1.0e-18
        thick_m = self.dielectric_thickness_nm * 1.0e-9
        return EPSILON_0_F_M * self.dielectric_eps_r * area_m2 / thick_m

    @property
    def coupling_ratio(self) -> float:
        """Capacitive voltage divider ratio ``C_ox / (C_ox + C_surface)``."""
        c_ox = self.dielectric_capacitance_F
        denom = c_ox + self.surface_capacitance_F
        return c_ox / denom if denom > 0.0 else 0.0

    def surface_voltage_step_response(
        self,
        delta_V_buried_V: float,
        time_ns: float | np.ndarray,
    ) -> float | np.ndarray:
        """Analytical transient surface potential induced by a step ``delta_V_buried_V`` at ``t = 0``."""
        if not math.isfinite(delta_V_buried_V):
            raise ValueError(f"delta_V_buried_V must be finite, got {delta_V_buried_V}")
        is_scalar = np.ndim(time_ns) == 0
        t_raw = np.asarray(time_ns, dtype=np.float64)
        if not np.all(np.isfinite(t_raw)):
            raise ValueError("time_ns must contain only finite values")
        t = np.maximum(t_raw, 0.0)
        v0 = self.coupling_ratio * float(delta_V_buried_V)
        tau = self.tau_rc_ns
        if math.isfinite(tau) and tau > 0.0:
            val = v0 * np.exp(-np.minimum(t / tau, 700.0))
        else:
            val = np.full_like(t, v0, dtype=np.float64)
        if is_scalar:
            return float(val)
        return val

    def advance(self, dt_ns: float, buried_voltage_V: float) -> float:
        """Advance CCVC state by ``dt_ns`` under new buried conductor voltage ``buried_voltage_V``."""
        if not math.isfinite(dt_ns) or dt_ns < 0.0:
            raise ValueError(f"dt_ns must be finite and >= 0, got {dt_ns}")
        if not math.isfinite(buried_voltage_V):
            raise ValueError(f"buried_voltage_V must be finite, got {buried_voltage_V}")
        dv_buried = float(buried_voltage_V) - self.buried_voltage_V
        self.buried_voltage_V = float(buried_voltage_V)
        self.surface_potential_V += self.coupling_ratio * dv_buried
        tau = self.tau_rc_ns
        if dt_ns > 0.0 and math.isfinite(tau) and tau > 0.0:
            self.surface_potential_V *= math.exp(-min(dt_ns / tau, 700.0))
        return self.surface_potential_V


class VoltageContrastModel:
    """Analytical PVC, AVC, and transient CCVC voltage-contrast helper model."""

    def __init__(self, work_function_eV: float = 4.5) -> None:
        if not math.isfinite(work_function_eV) or work_function_eV <= 0.0:
            raise ValueError(f"work_function_eV must be finite and > 0, got {work_function_eV}")
        self.work_function_eV = float(work_function_eV)

    def se_escape_fraction(
        self,
        surface_potential_V: float | np.ndarray,
        extractor_field_V_nm: float | np.ndarray = 0.0,
    ) -> float | np.ndarray:
        """Passive Voltage Contrast (PVC) Chung-Everhart SE escape modulation factor."""
        return se_yield_modulation(
            surface_potential_V=surface_potential_V,
            work_function_eV=self.work_function_eV,
            e_field_V_nm=extractor_field_V_nm,
        )

    def avc_energy_shift_eV(self, bias_V: float) -> float:
        """Active Voltage Contrast (AVC) SE kinetic energy shift (``-e * V_bias`` in eV)."""
        b_val = float(bias_V)
        if not math.isfinite(b_val):
            raise ValueError(f"bias_V must be finite, got {bias_V}")
        return -b_val

    def ccvc_transient_voltage_V(
        self,
        injected_charge_C: float,
        capacitance_F: float,
        dwell_ns: float,
        R_leak_ohm: float = math.inf,
    ) -> float:
        """Transient Capacitive Coupling Voltage Contrast (CCVC) node voltage change (V)."""
        q_val = float(injected_charge_C)
        c_val = float(capacitance_F)
        d_val = float(dwell_ns)
        r_val = float(R_leak_ohm)
        if not math.isfinite(q_val):
            raise ValueError(f"injected_charge_C must be finite, got {injected_charge_C}")
        if not math.isfinite(c_val) or c_val <= 0.0:
            raise ValueError(f"capacitance_F must be finite and > 0, got {capacitance_F}")
        if not math.isfinite(d_val) or d_val < 0.0:
            raise ValueError(f"dwell_ns must be finite and >= 0, got {dwell_ns}")
        if math.isnan(r_val) or r_val < 0.0:
            raise ValueError(f"R_leak_ohm must be non-negative (or +inf), got {R_leak_ohm}")
        t_s = d_val * 1.0e-9
        dv0 = q_val / c_val
        if not math.isfinite(r_val) or r_val == 0.0 or t_s == 0.0:
            return dv0
        tau_s = r_val * c_val
        x = t_s / tau_s
        if x < 1.0e-6:
            return dv0 * (1.0 - 0.5 * x)
        if x > 700.0:
            return dv0 / x
        return dv0 * (1.0 - math.exp(-x)) / x


def _register_conductor_names(
    conductor_id_by_name: dict[str, int],
    compiled: CompiledGeometry,
    nid: int,
) -> None:
    """Register full path, leaf name, and base name aliases for a conductor node."""
    path = compiled.node_paths[nid]
    conductor_id_by_name[path] = nid
    leaf = path.rsplit("/", 1)[-1]
    conductor_id_by_name.setdefault(leaf, nid)
    base = leaf.rsplit("_", 1)[0]
    conductor_id_by_name.setdefault(base, nid)


def _apply_floating_subvoxel_fallback(
    *,
    grid: Grid3D,
    compiled: CompiledGeometry,
    navigator: Navigator,
    node_ids: np.ndarray,
    med_ids: np.ndarray,
    eps_r: np.ndarray,
    dirichlet_mask: np.ndarray,
    floating_id_grid: np.ndarray,
    non_charging_mask: np.ndarray,
    material_map: dict[int, GeoMaterial],
    conductor_masks: dict[int, np.ndarray],
    conductor_id_by_name: dict[str, int],
    floating_charges_e: dict[int, float] | None = None,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Ensure thin floating conductors overlapping the grid are never missed by cell-center sampling.

    For any floating non-vacuum node with zero cell-center hits in ``node_ids`` whose
    world AABB strictly overlaps ``grid.bounds_nm``, verifies geometry intersection via
    batched ``navigator.locate_points_batch`` queries inside each overlapping voxel's
    clipped intersection box. Along straddled sub-voxel axes (where no cell center lies
    within the node's extent), selects the single maximum-overlap voxel plane to preserve
    physical conductor thickness/capacitance rather than bloating across adjacent layers.
    Returns ``[(nid, bmin, bmax), ...]`` for all nodes resolved by this fallback so
    ``deposit_charge`` can route points inside the exact floating volume without loss.
    """
    dom_min, dom_max = grid.bounds_nm
    sp = np.asarray(grid.spacing_nm, dtype=np.float64)
    shape = grid.shape
    centers = grid.cell_centers()
    sub_fracs = np.array([0.15, 0.5, 0.85], dtype=np.float64)
    fx, fy, fz = np.meshgrid(sub_fracs, sub_fracs, sub_fracs, indexing="ij")
    sub_offsets = np.stack([fx.ravel(), fy.ravel(), fz.ravel()], axis=-1)
    fallback_nodes: list[tuple[int, np.ndarray, np.ndarray]] = []

    def _query_candidates(
        ax_ranges: tuple[np.ndarray, np.ndarray, np.ndarray],
        target_nid: int,
        box_min: np.ndarray,
        box_max: np.ndarray,
        axis_resolved: list[bool],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gix, giy, giz = np.meshgrid(ax_ranges[0], ax_ranges[1], ax_ranges[2], indexing="ij")
        cand_ix = gix.ravel()
        cand_iy = giy.ravel()
        cand_iz = giz.ravel()
        eligible = (~dirichlet_mask[cand_ix, cand_iy, cand_iz]) & (
            (floating_id_grid[cand_ix, cand_iy, cand_iz] == 0)
            | (floating_id_grid[cand_ix, cand_iy, cand_iz] == target_nid)
        )
        if not np.any(eligible):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        cand_ix = cand_ix[eligible]
        cand_iy = cand_iy[eligible]
        cand_iz = cand_iz[eligible]
        cand_ijk = np.stack([cand_ix, cand_iy, cand_iz], axis=-1)

        vox_lo = dom_min + cand_ijk * sp
        vox_hi = vox_lo + sp
        c_lo = np.maximum(vox_lo, box_min)
        c_hi = np.minimum(vox_hi, box_max)
        valid_ov = np.all(c_hi > c_lo, axis=1)
        if not np.any(valid_ov):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        cand_ix = cand_ix[valid_ov]
        cand_iy = cand_iy[valid_ov]
        cand_iz = cand_iz[valid_ov]
        c_lo = c_lo[valid_ov]
        c_hi = c_hi[valid_ov]

        stage1_pts = np.empty((cand_ix.shape[0], 3), dtype=np.float64)
        for axis, idx_arr in enumerate((cand_ix, cand_iy, cand_iz)):
            if axis_resolved[axis]:
                stage1_pts[:, axis] = centers[axis][idx_arr]
            else:
                stage1_pts[:, axis] = 0.5 * (c_lo[:, axis] + c_hi[:, axis])

        loc_nids, _ = navigator.locate_points_batch(stage1_pts)
        hit = loc_nids == target_nid

        if not np.any(hit):
            span = c_hi - c_lo
            sub_pts = (
                c_lo[:, np.newaxis, :] + sub_offsets[np.newaxis, :, :] * span[:, np.newaxis, :]
            )
            sub_nids, _ = navigator.locate_points_batch(sub_pts.reshape(-1, 3))
            hit = np.any(sub_nids.reshape(cand_ix.shape[0], 27) == target_nid, axis=1)

        return cand_ix[hit], cand_iy[hit], cand_iz[hit]

    for nid in range(compiled.n_geo_nodes):
        if not bool(compiled.node_is_floating[nid]):
            continue
        mid = int(compiled.node_medium_id[nid])
        med = compiled.medium_map.get(mid)
        if med is None or med.material.category == MaterialCategory.VACUUM:
            continue
        if np.any(node_ids == nid):
            continue

        bmin = np.asarray(compiled.node_bbox_min[nid], dtype=np.float64)
        bmax = np.asarray(compiled.node_bbox_max[nid], dtype=np.float64)
        if not (np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax))):
            continue
        if np.any(bmax <= bmin):
            continue

        ov_min = np.maximum(bmin, dom_min)
        ov_max = np.minimum(bmax, dom_max)
        if np.any(ov_max <= ov_min):
            continue

        lo_idx: list[int] = []
        hi_idx: list[int] = []
        has_center: list[bool] = []
        best_plane: list[int | None] = []
        for axis in range(3):
            i_lo = max(0, int(math.floor((ov_min[axis] - dom_min[axis]) / sp[axis] + 1.0e-12)))
            i_hi = min(
                shape[axis] - 1,
                int(math.ceil((ov_max[axis] - dom_min[axis]) / sp[axis] - 1.0e-12)) - 1,
            )
            if i_hi < i_lo:
                mid_coord = 0.5 * (ov_min[axis] + ov_max[axis])
                i_mid = max(
                    0,
                    min(
                        shape[axis] - 1,
                        int(math.floor((mid_coord - dom_min[axis]) / sp[axis])),
                    ),
                )
                i_lo = i_mid
                i_hi = i_mid
            lo_idx.append(i_lo)
            hi_idx.append(i_hi)
            c_ax = centers[axis]
            axis_has_center = bool(np.any((c_ax >= ov_min[axis]) & (c_ax <= ov_max[axis])))
            has_center.append(axis_has_center)
            if not axis_has_center and i_hi > i_lo:
                # Pick the single voxel plane with maximum overlap along this straddled axis
                best_i = i_lo
                best_ov = -1.0
                for idx_cand in range(i_lo, i_hi + 1):
                    v_lo_a = dom_min[axis] + idx_cand * sp[axis]
                    v_hi_a = v_lo_a + sp[axis]
                    ov_a = min(v_hi_a, ov_max[axis]) - max(v_lo_a, ov_min[axis])
                    if ov_a > best_ov:
                        best_ov = ov_a
                        best_i = idx_cand
                best_plane.append(best_i)
            else:
                best_plane.append(None)

        # First try maximum-overlap single plane on straddled axes to preserve thickness/capacitance
        primary_ranges = tuple(
            np.array([best_plane[a]], dtype=np.int64)
            if best_plane[a] is not None
            else np.arange(lo_idx[a], hi_idx[a] + 1, dtype=np.int64)
            for a in range(3)
        )
        hit_ix, hit_iy, hit_iz = _query_candidates(
            primary_ranges, nid, ov_min, ov_max, has_center
        )

        # Fallback to full overlapping range if primary plane was blocked (e.g. Dirichlet face)
        if hit_ix.size == 0 and any(bp is not None for bp in best_plane):
            full_ranges = tuple(
                np.arange(lo_idx[a], hi_idx[a] + 1, dtype=np.int64) for a in range(3)
            )
            hit_ix, hit_iy, hit_iz = _query_candidates(
                full_ranges, nid, ov_min, ov_max, has_center
            )

        if hit_ix.size == 0:
            continue

        fallback_mask = np.zeros(shape, dtype=bool)
        fallback_mask[hit_ix, hit_iy, hit_iz] = True

        floating_id_grid[fallback_mask] = nid
        non_charging_mask[fallback_mask] = False
        eps_r[fallback_mask] = max(float(med.material.eps_r_static), 1.0)
        med_ids[fallback_mask] = mid
        material_map[mid] = med.material
        conductor_masks[nid] = fallback_mask
        _register_conductor_names(conductor_id_by_name, compiled, nid)
        if floating_charges_e is not None:
            floating_charges_e.setdefault(nid, 0.0)
        fallback_nodes.append((nid, bmin.copy(), bmax.copy()))

    return fallback_nodes


def _collect_floating_node_bboxes(
    compiled: CompiledGeometry,
    floating_dofs: Mapping[int, int],
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Collect world AABBs ``[(nid, bmin, bmax), ...]`` for all registered geometry floating DOFs."""
    bboxes: list[tuple[int, np.ndarray, np.ndarray]] = []
    for fid in floating_dofs:
        if 0 <= fid < compiled.n_geo_nodes and bool(compiled.node_is_floating[fid]):
            bmin = np.asarray(compiled.node_bbox_min[fid], dtype=np.float64)
            bmax = np.asarray(compiled.node_bbox_max[fid], dtype=np.float64)
            if np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)) and np.all(bmax > bmin):
                bboxes.append((int(fid), bmin.copy(), bmax.copy()))
    return bboxes


def _collect_non_charging_node_bboxes(
    compiled: CompiledGeometry,
    floating_dofs: Mapping[int, int],
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Collect world AABBs for non-world nodes that are not charging solids or registered floating DOFs.

    Covers grounded conductors, non-charging insulators, and vacuum child volumes (e.g. trenches,
    vias, holes) so ``deposit_charge`` triggers authoritative ``locate_point(p)`` whenever a stop
    lies inside their AABB, preventing sub-voxel leakage into adjacent charging dielectrics.
    """
    bboxes: list[tuple[int, np.ndarray, np.ndarray]] = []
    for nid in range(1, compiled.n_geo_nodes):
        if nid in floating_dofs:
            continue
        mid = int(compiled.node_medium_id[nid])
        med = compiled.medium_map.get(mid)
        is_charging_solid = (
            med is not None
            and med.material.category != MaterialCategory.VACUUM
            and med.material.category != MaterialCategory.METAL
            and bool(med.charging_enabled)
            and not bool(compiled.node_is_floating[nid])
        )
        if is_charging_solid:
            continue
        bmin = np.asarray(compiled.node_bbox_min[nid], dtype=np.float64)
        bmax = np.asarray(compiled.node_bbox_max[nid], dtype=np.float64)
        if np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)) and np.all(bmax > bmin):
            bboxes.append((int(nid), bmin.copy(), bmax.copy()))
    return bboxes


class ChargingSolver:
    """Unified 3D dynamic charging, PVC/AVC, and EM-field coupling solver."""

    def __init__(
        self,
        grid: Grid3D | None = None,
        poisson_solver: PoissonSolver3D | None = None,
        transport_model: ChargeTransportModel | None = None,
        conductor_masks: Mapping[int, np.ndarray] | None = None,
        conductor_id_by_name: Mapping[str, int] | None = None,
        *,
        grid_shape: tuple[int, int, int] | None = None,
        domain_min_nm: tuple[float, float, float] | None = None,
        domain_max_nm: tuple[float, float, float] | None = None,
        domain_bcs: DomainBCs | None = None,
        dielectric_material: GeoMaterial | str = "SiO2",
        breakdown_field_V_nm: float | None = None,
    ) -> None:
        if breakdown_field_V_nm is not None:
            bd = float(breakdown_field_V_nm)
            if not math.isfinite(bd) or bd < 0.0:
                raise ValueError(
                    f"breakdown_field_V_nm must be finite and >= 0, got {breakdown_field_V_nm}"
                )
        self._standalone_mode = False
        if grid is None:
            if grid_shape is None or domain_min_nm is None or domain_max_nm is None:
                raise TypeError(
                    "ChargingSolver requires either (grid, poisson_solver, transport_model) "
                    "or (grid_shape, domain_min_nm, domain_max_nm)."
                )
            shp = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
            dmin = np.asarray(domain_min_nm, dtype=np.float64)
            dmax = np.asarray(domain_max_nm, dtype=np.float64)
            if dmin.shape != (3,) or dmax.shape != (3,):
                raise ValueError("domain_min_nm and domain_max_nm must have length 3")
            if np.any(dmax <= dmin):
                raise ValueError("domain_max_nm must exceed domain_min_nm along all axes")
            sp = tuple(float((dmax[i] - dmin[i]) / shp[i]) for i in range(3))
            orig = tuple(float(dmin[i] + 0.5 * sp[i]) for i in range(3))
            grid = Grid3D(origin_nm=orig, spacing_nm=sp, shape=shp)

            dir_mask = np.zeros(shp, dtype=bool)
            dir_mask[:, :, 0] = True
            dir_mask[:, :, -1] = True
            dir_vals = np.zeros(shp, dtype=np.float64)

            poisson_solver = PoissonSolver3D(
                grid=grid,
                eps_r=np.ones(shp, dtype=np.float64),
                domain_bcs=domain_bcs,
                dirichlet_mask=dir_mask,
                dirichlet_values_V=dir_vals,
            )
            diel_mat = (
                dielectric_material
                if isinstance(dielectric_material, GeoMaterial)
                else get_material(dielectric_material)
            )
            transport_model = ChargeTransportModel(
                grid=grid,
                material_id_grid=np.zeros(shp, dtype=np.int32),
                material_map={0: VACUUM, 1: diel_mat},
                breakdown_field_V_nm=breakdown_field_V_nm,
            )
            self._standalone_mode = True
        elif poisson_solver is None or transport_model is None:
            raise TypeError(
                "ChargingSolver requires poisson_solver and transport_model when grid is provided."
            )
        elif breakdown_field_V_nm is not None:
            transport_model._breakdown_field_override_V_nm = float(breakdown_field_V_nm)
            transport_model._refresh_material_properties()

        self.grid = grid
        self.poisson_solver = poisson_solver
        self.transport_model = transport_model
        self.floating_charges_e: dict[int, float] = {
            fid: 0.0 for fid in poisson_solver._floating_id_to_dof
        }
        self._conductor_masks: dict[int, np.ndarray] = (
            {int(k): np.asarray(v, dtype=bool).copy() for k, v in conductor_masks.items()}
            if conductor_masks is not None
            else {}
        )
        self._conductor_id_by_name: dict[str, int] = (
            {str(k): int(v) for k, v in conductor_id_by_name.items()}
            if conductor_id_by_name is not None
            else {}
        )
        self._charging_field: GridPotentialEField | None = None
        self._non_charging_mask: np.ndarray = np.zeros(grid.shape, dtype=bool)
        self._subvoxel_floating_nodes: list[tuple[int, np.ndarray, np.ndarray]] = []
        self._floating_node_bboxes: list[tuple[int, np.ndarray, np.ndarray]] = []
        self._dirichlet_subvoxel_bboxes: list[tuple[int, np.ndarray, np.ndarray]] = []
        self._surface_straddle_mask: np.ndarray = np.zeros(grid.shape, dtype=bool)
        self._navigator: Navigator | None = None

    @staticmethod
    def _compute_surface_straddle_mask(
        is_vacuum: np.ndarray,
        dirichlet_mask: np.ndarray,
        non_charging_mask: np.ndarray,
        floating_id_grid: np.ndarray,
    ) -> np.ndarray:
        """Identify charging-solid voxels adjacent to vacuum or on outer domain boundaries."""
        vac_adj = np.zeros_like(is_vacuum, dtype=bool)
        if is_vacuum.shape[0] > 1:
            vac_adj[1:, :, :] |= is_vacuum[:-1, :, :]
            vac_adj[:-1, :, :] |= is_vacuum[1:, :, :]
        if is_vacuum.shape[1] > 1:
            vac_adj[:, 1:, :] |= is_vacuum[:, :-1, :]
            vac_adj[:, :-1, :] |= is_vacuum[:, 1:, :]
        if is_vacuum.shape[2] > 1:
            vac_adj[:, :, 1:] |= is_vacuum[:, :, :-1]
            vac_adj[:, :, :-1] |= is_vacuum[:, :, 1:]
        if is_vacuum.size > 0:
            vac_adj[0, :, :] = True
            vac_adj[-1, :, :] = True
            vac_adj[:, 0, :] = True
            vac_adj[:, -1, :] = True
            vac_adj[:, :, 0] = True
            vac_adj[:, :, -1] = True
        return (
            (~is_vacuum)
            & (~dirichlet_mask)
            & (~non_charging_mask)
            & (floating_id_grid == 0)
            & vac_adj
        )

    def _refresh_surface_straddle_mask(self) -> None:
        self._surface_straddle_mask = self._compute_surface_straddle_mask(
            self.transport_model._is_vacuum,
            self.poisson_solver.dirichlet_mask,
            self._non_charging_mask,
            self.poisson_solver.floating_id_grid,
        )

    def set_permittivity(self, eps_r: ArrayLike) -> None:
        """Update the 3D relative permittivity grid and refresh dielectric cell flags."""
        arr = np.asarray(eps_r, dtype=np.float64)
        if arr.shape != self.grid.shape:
            raise ValueError(f"eps_r shape {arr.shape} != grid.shape {self.grid.shape}")
        if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
            raise ValueError("eps_r must be strictly positive and finite everywhere")
        self.poisson_solver.eps_r = arr.copy()
        self.poisson_solver.invalidate_cache()
        if self._standalone_mode:
            mid_grid = np.where(arr > 1.0, 1, 0).astype(np.int32)
            self.transport_model.material_id_grid = mid_grid
            self.transport_model._refresh_material_properties()
            self._refresh_surface_straddle_mask()

    def add_floating_conductor(
        self,
        mask: ArrayLike,
        conductor_id: int | None = None,
        capacitance_F: float | None = 0.0,
        ref_V: float = 0.0,
    ) -> int:
        """Register a boolean mask as an equipotential floating conductor DOF."""
        mask_b = np.asarray(mask, dtype=bool)
        if mask_b.shape != self.grid.shape:
            raise ValueError(f"mask shape {mask_b.shape} != grid.shape {self.grid.shape}")
        if not np.any(mask_b):
            raise ValueError("Floating conductor mask must contain at least one True cell")
        c_val = 0.0
        if capacitance_F is not None:
            c_val = float(capacitance_F)
            if not math.isfinite(c_val) or c_val < 0.0:
                raise ValueError(
                    f"capacitance_F must be finite and >= 0, got {capacitance_F}"
                )
        ref_val = float(ref_V)
        if not math.isfinite(ref_val):
            raise ValueError(f"ref_V must be finite, got {ref_V}")
        if conductor_id is None:
            existing_ids = [
                0,
                *self.poisson_solver._floating_id_to_dof.keys(),
                *self.floating_charges_e.keys(),
            ]
            fid = max(existing_ids) + 1
        else:
            fid = int(conductor_id)
            if fid <= 0:
                raise ValueError(f"Floating conductor_id must be > 0, got {fid}")

        self.poisson_solver.floating_id_grid[mask_b] = fid
        if c_val > 0.0:
            self.poisson_solver.floating_capacitance_F[fid] = c_val
        if ref_val != 0.0:
            self.poisson_solver.floating_ref_V[fid] = ref_val
        self.poisson_solver._build_dof_map()
        self.floating_charges_e.setdefault(fid, 0.0)
        self._conductor_masks[fid] = mask_b.copy()
        self._refresh_surface_straddle_mask()
        return fid

    def sync_from_geometry(
        self,
        compiled: CompiledGeometry,
        nav: Navigator | None = None,
    ) -> None:
        """Populate permittivity, materials, and conductor BCs from compiled geometry.

        Preserves existing outer Dirichlet boundary faces, user-configured floating
        conductors, and any custom ``breakdown_field_V_nm`` override.
        """
        navigator = nav if nav is not None else Navigator(compiled)
        nx, ny, nz = self.grid.shape
        x, y, z = self.grid.cell_centers()
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)

        node_ids_flat, med_ids_flat = navigator.locate_points_batch(pts)
        node_ids = node_ids_flat.reshape((nx, ny, nz))
        med_ids = med_ids_flat.reshape((nx, ny, nz))

        eps_r = np.ones((nx, ny, nz), dtype=np.float64)
        material_map: dict[int, GeoMaterial] = {}
        for mid, med in compiled.medium_map.items():
            material_map[int(mid)] = med.material
            mask_m = med_ids == int(mid)
            if np.any(mask_m):
                eps_r[mask_m] = max(float(med.material.eps_r_static), 1.0)
        if np.any(node_ids < 0):
            material_map.setdefault(-1, VACUUM)
            med_ids = np.where(node_ids < 0, -1, med_ids)

        dirichlet_mask = self.poisson_solver.dirichlet_mask.copy()
        dirichlet_values_V = self.poisson_solver.dirichlet_values_V.copy()
        floating_id_grid = self.poisson_solver.floating_id_grid.copy()
        conductor_masks: dict[int, np.ndarray] = dict(self._conductor_masks)
        conductor_id_by_name: dict[str, int] = dict(self._conductor_id_by_name)
        non_charging_mask = np.zeros((nx, ny, nz), dtype=bool)

        unique_nids = np.unique(node_ids)
        for nid_np in unique_nids:
            nid = int(nid_np)
            if nid < 0 or nid >= compiled.n_geo_nodes:
                continue
            mid = int(compiled.node_medium_id[nid])
            med = compiled.medium_map.get(mid)
            if med is None or med.material.category == MaterialCategory.VACUUM:
                continue

            mask_n = node_ids == nid
            is_floating = bool(compiled.node_is_floating[nid])
            is_non_charging_insulator = (
                not med.charging_enabled and med.material.category == MaterialCategory.INSULATOR
            )
            is_conductor = (
                med.material.category == MaterialCategory.METAL
                or (
                    not med.charging_enabled
                    and med.material.category not in (MaterialCategory.VACUUM, MaterialCategory.INSULATOR)
                )
            )

            if is_floating:
                floating_id_grid[mask_n] = nid
                conductor_masks[nid] = mask_n
                self.floating_charges_e.setdefault(nid, 0.0)
            elif is_conductor:
                dirichlet_mask[mask_n] = True
                dirichlet_values_V[mask_n] = float(compiled.node_bias_voltage_V[nid])
                conductor_masks[nid] = mask_n
            elif is_non_charging_insulator:
                non_charging_mask[mask_n] = True

            if is_floating or is_conductor:
                _register_conductor_names(conductor_id_by_name, compiled, nid)

        fallback_nodes = _apply_floating_subvoxel_fallback(
            grid=self.grid,
            compiled=compiled,
            navigator=navigator,
            node_ids=node_ids,
            med_ids=med_ids,
            eps_r=eps_r,
            dirichlet_mask=dirichlet_mask,
            floating_id_grid=floating_id_grid,
            non_charging_mask=non_charging_mask,
            material_map=material_map,
            conductor_masks=conductor_masks,
            conductor_id_by_name=conductor_id_by_name,
            floating_charges_e=self.floating_charges_e,
        )
        non_charging_mask[floating_id_grid > 0] = False

        self.poisson_solver.eps_r = eps_r
        self.poisson_solver.dirichlet_mask = dirichlet_mask
        self.poisson_solver.dirichlet_values_V = dirichlet_values_V
        self.poisson_solver.floating_id_grid = floating_id_grid
        self.poisson_solver._build_dof_map()

        self.transport_model.material_id_grid = med_ids.astype(np.int32)
        self.transport_model.material_map = material_map
        self.transport_model._refresh_material_properties()

        self._conductor_masks = conductor_masks
        self._conductor_id_by_name = conductor_id_by_name
        self._non_charging_mask = non_charging_mask
        self._subvoxel_floating_nodes = fallback_nodes
        self._floating_node_bboxes = _collect_floating_node_bboxes(
            compiled, self.poisson_solver._floating_id_to_dof
        )
        self._dirichlet_subvoxel_bboxes = _collect_non_charging_node_bboxes(
            compiled, self.poisson_solver._floating_id_to_dof
        )
        self._refresh_surface_straddle_mask()
        self._navigator = navigator
        self._standalone_mode = False

    @classmethod
    def from_geometry(
        cls,
        manager: GeoManager,
        grid: Grid3D | None = None,
        spacing_nm: float | tuple[float, float, float] = 10.0,
        domain_bcs: DomainBCs | None = None,
        floating_capacitance_F: Mapping[int, float] | None = None,
        z_vacuum_pad_nm: float = 40.0,
    ) -> ChargingSolver:
        """Construct a ``ChargingSolver`` directly from a ROOT-style ``GeoManager``."""
        compiled = manager.compile()
        nav = Navigator(compiled)

        if grid is None:
            if isinstance(spacing_nm, (int, float)):
                sp = (float(spacing_nm), float(spacing_nm), float(spacing_nm))
            else:
                sp = (float(spacing_nm[0]), float(spacing_nm[1]), float(spacing_nm[2]))

            # Use non-world nodes to bound the specimen tightly if available
            if compiled.n_geo_nodes > 1:
                bmin = np.min(compiled.node_bbox_min[1:], axis=0)
                bmax = np.max(compiled.node_bbox_max[1:], axis=0)
            else:
                bmin = compiled.world_bbox_min.copy()
                bmax = compiled.world_bbox_max.copy()

            bmax = bmax.copy()
            bmax[2] = max(bmax[2], 0.0) + float(z_vacuum_pad_nm)

            ext = np.maximum(bmax - bmin, np.asarray(sp, dtype=np.float64))
            shape = tuple(max(2, int(math.ceil(ext[i] / sp[i]))) for i in range(3))
            origin = tuple(float(bmin[i] + 0.5 * sp[i]) for i in range(3))
            grid = Grid3D(origin_nm=origin, spacing_nm=sp, shape=shape)

        nx, ny, nz = grid.shape
        x, y, z = grid.cell_centers()
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)

        node_ids_flat, med_ids_flat = nav.locate_points_batch(pts)
        node_ids = node_ids_flat.reshape((nx, ny, nz))
        med_ids = med_ids_flat.reshape((nx, ny, nz))

        eps_r = np.ones((nx, ny, nz), dtype=np.float64)
        dirichlet_mask = np.zeros((nx, ny, nz), dtype=bool)
        dirichlet_values_V = np.zeros((nx, ny, nz), dtype=np.float64)
        floating_id_grid = np.zeros((nx, ny, nz), dtype=np.int32)
        non_charging_mask = np.zeros((nx, ny, nz), dtype=bool)
        material_map: dict[int, GeoMaterial] = {}
        conductor_masks: dict[int, np.ndarray] = {}
        conductor_id_by_name: dict[str, int] = {}

        for mid, med in compiled.medium_map.items():
            material_map[int(mid)] = med.material
            mask_m = med_ids == int(mid)
            if np.any(mask_m):
                eps_r[mask_m] = max(float(med.material.eps_r_static), 1.0)
        if np.any(node_ids < 0):
            material_map.setdefault(-1, VACUUM)
            med_ids = np.where(node_ids < 0, -1, med_ids)

        unique_nids = np.unique(node_ids)
        for nid_np in unique_nids:
            nid = int(nid_np)
            if nid < 0 or nid >= compiled.n_geo_nodes:
                continue
            mid = int(compiled.node_medium_id[nid])
            med = compiled.medium_map.get(mid)
            if med is None or med.material.category == MaterialCategory.VACUUM:
                continue

            mask_n = node_ids == nid
            is_floating = bool(compiled.node_is_floating[nid])
            is_non_charging_insulator = (
                not med.charging_enabled and med.material.category == MaterialCategory.INSULATOR
            )
            is_conductor = (
                med.material.category == MaterialCategory.METAL
                or (
                    not med.charging_enabled
                    and med.material.category not in (MaterialCategory.VACUUM, MaterialCategory.INSULATOR)
                )
            )

            if is_floating:
                floating_id_grid[mask_n] = nid
                conductor_masks[nid] = mask_n
            elif is_conductor:
                dirichlet_mask[mask_n] = True
                dirichlet_values_V[mask_n] = float(compiled.node_bias_voltage_V[nid])
                conductor_masks[nid] = mask_n
            elif is_non_charging_insulator:
                non_charging_mask[mask_n] = True

            if is_floating or is_conductor:
                _register_conductor_names(conductor_id_by_name, compiled, nid)

        fallback_nodes = _apply_floating_subvoxel_fallback(
            grid=grid,
            compiled=compiled,
            navigator=nav,
            node_ids=node_ids,
            med_ids=med_ids,
            eps_r=eps_r,
            dirichlet_mask=dirichlet_mask,
            floating_id_grid=floating_id_grid,
            non_charging_mask=non_charging_mask,
            material_map=material_map,
            conductor_masks=conductor_masks,
            conductor_id_by_name=conductor_id_by_name,
        )
        non_charging_mask[floating_id_grid > 0] = False

        poisson = PoissonSolver3D(
            grid=grid,
            eps_r=eps_r,
            domain_bcs=domain_bcs,
            dirichlet_mask=dirichlet_mask,
            dirichlet_values_V=dirichlet_values_V,
            floating_id_grid=floating_id_grid,
            floating_capacitance_F=floating_capacitance_F,
        )
        transport = ChargeTransportModel(
            grid=grid,
            material_id_grid=med_ids.astype(np.int32),
            material_map=material_map,
        )
        solver = cls(
            grid=grid,
            poisson_solver=poisson,
            transport_model=transport,
            conductor_masks=conductor_masks,
            conductor_id_by_name=conductor_id_by_name,
        )
        solver._non_charging_mask = non_charging_mask
        solver._subvoxel_floating_nodes = fallback_nodes
        solver._floating_node_bboxes = _collect_floating_node_bboxes(
            compiled, poisson._floating_id_to_dof
        )
        solver._dirichlet_subvoxel_bboxes = _collect_non_charging_node_bboxes(
            compiled, poisson._floating_id_to_dof
        )
        solver._refresh_surface_straddle_mask()
        solver._navigator = nav
        return solver

    def _resolve_solid_index(
        self,
        ix: int,
        iy: int,
        iz: int,
        pos: np.ndarray,
    ) -> tuple[int, int, int] | None:
        """Map a boundary-straddling voxel to the nearest eligible charging-solid neighbor (6-face, then 20-edge/corner)."""
        is_vac = self.transport_model._is_vacuum
        dirichlet_mask = self.poisson_solver.dirichlet_mask
        non_charging_mask = self._non_charging_mask
        floating_id_grid = self.poisson_solver.floating_id_grid
        nx, ny, nz = self.grid.shape
        orig = self.grid.origin_nm
        sp = self.grid.spacing_nm

        def _search(offsets: tuple[tuple[int, int, int], ...]) -> tuple[int, int, int] | None:
            best_idx: tuple[int, int, int] | None = None
            best_d2 = math.inf
            for dix, diy, diz in offsets:
                jx, jy, jz = ix + dix, iy + diy, iz + diz
                if (
                    0 <= jx < nx
                    and 0 <= jy < ny
                    and 0 <= jz < nz
                    and not is_vac[jx, jy, jz]
                    and not dirichlet_mask[jx, jy, jz]
                    and not non_charging_mask[jx, jy, jz]
                    and int(floating_id_grid[jx, jy, jz]) == 0
                ):
                    dx = pos[0] - (orig[0] + jx * sp[0])
                    dy = pos[1] - (orig[1] + jy * sp[1])
                    dz = pos[2] - (orig[2] + jz * sp[2])
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < best_d2:
                        best_d2 = d2
                        best_idx = (jx, jy, jz)
            return best_idx

        face_offsets = (
            (0, 0, -1),
            (0, 0, 1),
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
        )
        found = _search(face_offsets)
        if found is not None:
            return found

        diag_offsets = tuple(
            (dix, diy, diz)
            for dix in (-1, 0, 1)
            for diy in (-1, 0, 1)
            for diz in (-1, 0, 1)
            if abs(dix) + abs(diy) + abs(diz) >= 2
        )
        return _search(diag_offsets)

    def deposit_charge(
        self,
        pos_nm: ArrayLike,
        charge_e: float | ArrayLike,
        energy_dep_eV: float | ArrayLike = 0.0,
        dt_ns: float = 1.0,
    ) -> None:
        """Deposit charge (e) and ionizing energy (eV) at a single ``(3,)`` or batch ``(N, 3)`` position."""
        del dt_ns
        pts = np.asarray(pos_nm, dtype=np.float64)
        if pts.ndim == 1:
            if pts.shape != (3,):
                raise ValueError(f"pos_nm must have shape (3,) or (N, 3), got {pts.shape}")
            pts_b = pts[np.newaxis, :]
            q_b = np.array([float(charge_e)], dtype=np.float64)
            e_b = np.array([float(energy_dep_eV)], dtype=np.float64)
        elif pts.ndim == 2 and pts.shape[1] == 3:
            pts_b = pts
            n = pts_b.shape[0]
            q_b = np.broadcast_to(np.asarray(charge_e, dtype=np.float64), (n,))
            e_b = np.broadcast_to(np.asarray(energy_dep_eV, dtype=np.float64), (n,))
        else:
            raise ValueError(f"pos_nm must have shape (3,) or (N, 3), got {pts.shape}")

        if not np.all(np.isfinite(pts_b)):
            raise ValueError("pos_nm must contain only finite values")
        if not np.all(np.isfinite(q_b)):
            raise ValueError("charge_e must contain only finite values")
        if not np.all(np.isfinite(e_b)):
            raise ValueError("energy_dep_eV must contain only finite values")

        navigator = self._navigator
        floating_bboxes = self._floating_node_bboxes
        dirichlet_bboxes = self._dirichlet_subvoxel_bboxes
        surface_straddle_mask = self._surface_straddle_mask
        floating_dofs = self.poisson_solver._floating_id_to_dof
        dirichlet_mask = self.poisson_solver.dirichlet_mask
        non_charging_mask = self._non_charging_mask
        floating_id_grid = self.poisson_solver.floating_id_grid
        is_vacuum = self.transport_model._is_vacuum
        energy_accum = self.transport_model.energy_dep_eV_accum
        compiled = navigator.compiled if navigator is not None else None

        for i in range(pts_b.shape[0]):
            p = pts_b[i]
            idx = self.grid.pos_to_index(p, clamp=False)
            if idx is None:
                continue
            ix, iy, iz = idx
            q_val = float(q_b[i])
            e_val = float(e_b[i])

            if navigator is not None and compiled is not None:
                in_subvoxel_bbox = False
                for _, fbmin, fbmax in floating_bboxes:
                    if (
                        fbmin[0] <= p[0] <= fbmax[0]
                        and fbmin[1] <= p[1] <= fbmax[1]
                        and fbmin[2] <= p[2] <= fbmax[2]
                    ):
                        in_subvoxel_bbox = True
                        break
                if not in_subvoxel_bbox and dirichlet_bboxes:
                    for _, dbmin, dbmax in dirichlet_bboxes:
                        if (
                            dbmin[0] <= p[0] <= dbmax[0]
                            and dbmin[1] <= p[1] <= dbmax[1]
                            and dbmin[2] <= p[2] <= dbmax[2]
                        ):
                            in_subvoxel_bbox = True
                            break

                is_dir = bool(dirichlet_mask[ix, iy, iz])
                fid = int(floating_id_grid[ix, iy, iz])
                fid_is_geo_floating = (
                    fid > 0
                    and 0 <= fid < compiled.n_geo_nodes
                    and bool(compiled.node_is_floating[fid])
                )
                is_vac_non_dir = bool(is_vacuum[ix, iy, iz]) and not is_dir
                is_surface_straddle = bool(surface_straddle_mask[ix, iy, iz])

                if (
                    in_subvoxel_bbox
                    or (fid_is_geo_floating and not is_dir)
                    or is_vac_non_dir
                    or is_surface_straddle
                ):
                    loc_nid, loc_mid = navigator.locate_point(p)
                    if loc_nid < 0 or loc_nid >= compiled.n_geo_nodes:
                        continue
                    med = compiled.medium_map.get(int(loc_mid))
                    if med is None or med.material.category == MaterialCategory.VACUUM:
                        continue
                    if bool(compiled.node_is_floating[loc_nid]):
                        if loc_nid in floating_dofs:
                            self.floating_charges_e[loc_nid] = (
                                self.floating_charges_e.get(loc_nid, 0.0) + q_val
                            )
                            if e_val > 0.0:
                                energy_accum[ix, iy, iz] += e_val
                        continue
                    is_charging_solid = (
                        med.material.category != MaterialCategory.METAL
                        and bool(med.charging_enabled)
                    )
                    if not is_charging_solid:
                        continue
                    if (
                        is_vacuum[ix, iy, iz]
                        or dirichlet_mask[ix, iy, iz]
                        or non_charging_mask[ix, iy, iz]
                        or int(floating_id_grid[ix, iy, iz]) != 0
                    ):
                        solid_idx = self._resolve_solid_index(ix, iy, iz, p)
                        if solid_idx is None:
                            continue
                        ix, iy, iz = solid_idx
                    self.transport_model.deposit_at_index(
                        ix,
                        iy,
                        iz,
                        charge_e=q_val,
                        energy_dep_eV=e_val,
                    )
                    continue

            if dirichlet_mask[ix, iy, iz]:
                continue
            if non_charging_mask[ix, iy, iz]:
                continue
            fid = int(floating_id_grid[ix, iy, iz])
            if fid > 0:
                if fid in floating_dofs:
                    self.floating_charges_e[fid] = self.floating_charges_e.get(fid, 0.0) + q_val
                    if e_val > 0.0:
                        energy_accum[ix, iy, iz] += e_val
                continue
            self.transport_model.deposit_at_index(
                ix,
                iy,
                iz,
                charge_e=q_val,
                energy_dep_eV=e_val,
            )

    def update_fields(
        self,
        dt_ns: float,
        temperature_K: float = 300.0,
    ) -> np.ndarray:
        """Advance charge transport by ``dt_ns`` and solve self-consistent 3D Poisson potential (V)."""
        phi = self.transport_model.step_transport(
            self.poisson_solver,
            dt_ns=float(dt_ns),
            temperature_K=float(temperature_K),
            floating_charges_e=self.floating_charges_e,
        )
        if self._charging_field is not None:
            self._charging_field.update_potential(phi)
        return phi

    def set_conductor_voltage(
        self,
        conductor_id: int | str,
        voltage_V: float,
    ) -> None:
        """Active Voltage Contrast (AVC): set fixed Dirichlet bias on a conductor by ID or name."""
        v_val = float(voltage_V)
        if not math.isfinite(v_val):
            raise ValueError(f"voltage_V must be finite, got {voltage_V}")
        if isinstance(conductor_id, str):
            if conductor_id not in self._conductor_id_by_name:
                raise KeyError(
                    f"Unknown conductor name {conductor_id!r}. "
                    f"Known: {sorted(self._conductor_id_by_name.keys())}"
                )
            cid = self._conductor_id_by_name[conductor_id]
        else:
            cid = int(conductor_id)
        if cid not in self._conductor_masks:
            raise KeyError(f"Unknown conductor ID {cid}. Known: {sorted(self._conductor_masks.keys())}")
        mask = self._conductor_masks[cid]
        self.poisson_solver.set_dirichlet_values(mask, v_val)
        if self._floating_node_bboxes:
            kept: list[tuple[int, np.ndarray, np.ndarray]] = []
            existing_dir_cids = {entry[0] for entry in self._dirichlet_subvoxel_bboxes}
            for entry in self._floating_node_bboxes:
                if entry[0] == cid:
                    if cid not in existing_dir_cids:
                        self._dirichlet_subvoxel_bboxes.append(entry)
                        existing_dir_cids.add(cid)
                else:
                    kept.append(entry)
            self._floating_node_bboxes = kept
        if self._subvoxel_floating_nodes:
            self._subvoxel_floating_nodes = [
                entry for entry in self._subvoxel_floating_nodes if entry[0] != cid
            ]
        self._refresh_surface_straddle_mask()

    def surface_potential_map_V(self, z_surface_nm: float = 0.0) -> np.ndarray:
        """Return 2D ``[nx, ny]`` surface potential map (V) at ``z = z_surface_nm``."""
        _, _, z_centers = self.grid.cell_centers()
        iz = int(np.argmin(np.abs(z_centers - float(z_surface_nm))))
        return self.poisson_solver.potential_V[:, :, iz].copy()

    def get_floating_potentials(self) -> dict[int, float]:
        """Return ``{floating_id: potential_V}`` from the most recent Poisson solve."""
        return self.poisson_solver.get_floating_potentials()

    def get_potential_V(self, pos_nm: ArrayLike) -> float | np.ndarray:
        """Interpolate electrostatic potential (V) at ``(3,)`` or ``(N, 3)``."""
        return self.poisson_solver.interpolate_potential(pos_nm)

    def get_electric_field_V_nm(self, pos_nm: ArrayLike) -> np.ndarray:
        """Interpolate charging electric field (V/nm) at ``(3,)`` or ``(N, 3)``."""
        return self.poisson_solver.interpolate_electric_field(pos_nm)

    def as_charging_field(self, name: str = "charging_grid") -> GridPotentialEField:
        """Return an ``EMFieldComponent`` backed by this solver's 3D potential for ``CompositeEMField``."""
        has_floating = bool(self.poisson_solver._floating_id_to_dof)
        if self._charging_field is None:
            self._charging_field = GridPotentialEField(
                origin_nm=self.grid.origin_nm,
                spacing_nm=self.grid.spacing_nm,
                potential_V=self.poisson_solver.potential_V,
                outside_mode="zero",
                name=name,
                conservative_gradient=has_floating,
            )
        else:
            self._charging_field.name = name
            self._charging_field.conservative_gradient = has_floating
            self._charging_field.update_potential(self.poisson_solver.potential_V)
        return self._charging_field
