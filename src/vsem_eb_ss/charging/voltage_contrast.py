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
    if work_function_eV <= 0.0:
        raise ValueError(f"work_function_eV must be > 0, got {work_function_eV}")

    is_scalar = np.ndim(surface_potential_V) == 0 and np.ndim(e_field_V_nm) == 0
    phi_s = np.asarray(surface_potential_V, dtype=np.float64)
    e_ext = np.asarray(e_field_V_nm, dtype=np.float64)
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
        if dielectric_eps_r <= 0.0:
            raise ValueError(f"dielectric_eps_r must be > 0, got {dielectric_eps_r}")
        if dielectric_thickness_nm <= 0.0:
            raise ValueError(f"dielectric_thickness_nm must be > 0, got {dielectric_thickness_nm}")
        if dielectric_sigma_S_m < 0.0:
            raise ValueError(f"dielectric_sigma_S_m must be >= 0, got {dielectric_sigma_S_m}")
        if surface_capacitance_F < 0.0:
            raise ValueError(f"surface_capacitance_F must be >= 0, got {surface_capacitance_F}")
        if area_nm2 <= 0.0:
            raise ValueError(f"area_nm2 must be > 0, got {area_nm2}")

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
        is_scalar = np.ndim(time_ns) == 0
        t = np.maximum(np.asarray(time_ns, dtype=np.float64), 0.0)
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
        if dt_ns < 0.0:
            raise ValueError(f"dt_ns must be >= 0, got {dt_ns}")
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
        if work_function_eV <= 0.0:
            raise ValueError(f"work_function_eV must be > 0, got {work_function_eV}")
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
        return -float(bias_V)

    def ccvc_transient_voltage_V(
        self,
        injected_charge_C: float,
        capacitance_F: float,
        dwell_ns: float,
        R_leak_ohm: float = math.inf,
    ) -> float:
        """Transient Capacitive Coupling Voltage Contrast (CCVC) node voltage change (V)."""
        c_val = float(capacitance_F)
        if c_val <= 0.0:
            raise ValueError(f"capacitance_F must be > 0, got {capacitance_F}")
        t_s = max(float(dwell_ns), 0.0) * 1.0e-9
        dv0 = float(injected_charge_C) / c_val
        r_val = float(R_leak_ohm)
        if not math.isfinite(r_val) or r_val <= 0.0 or t_s == 0.0:
            return dv0
        tau_s = r_val * c_val
        x = t_s / tau_s
        if x < 1.0e-6:
            return dv0 * (1.0 - 0.5 * x)
        if x > 700.0:
            return dv0 / x
        return dv0 * (1.0 - math.exp(-x)) / x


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

    def add_floating_conductor(
        self,
        mask: ArrayLike,
        conductor_id: int | None = None,
        capacitance_F: float = 0.0,
        ref_V: float = 0.0,
    ) -> int:
        """Register a boolean mask as an equipotential floating conductor DOF."""
        mask_b = np.asarray(mask, dtype=bool)
        if mask_b.shape != self.grid.shape:
            raise ValueError(f"mask shape {mask_b.shape} != grid.shape {self.grid.shape}")
        if not np.any(mask_b):
            raise ValueError("Floating conductor mask must contain at least one True cell")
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
        if capacitance_F > 0.0:
            self.poisson_solver.floating_capacitance_F[fid] = float(capacitance_F)
        if ref_V != 0.0:
            self.poisson_solver.floating_ref_V[fid] = float(ref_V)
        self.poisson_solver._build_dof_map()
        self.floating_charges_e.setdefault(fid, 0.0)
        self._conductor_masks[fid] = mask_b.copy()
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
            is_conductor = (
                med.material.category == MaterialCategory.METAL
                or (not med.charging_enabled and med.material.category != MaterialCategory.VACUUM)
            )

            if is_floating:
                floating_id_grid[mask_n] = nid
                conductor_masks[nid] = mask_n
                self.floating_charges_e.setdefault(nid, 0.0)
            elif is_conductor:
                dirichlet_mask[mask_n] = True
                dirichlet_values_V[mask_n] = float(compiled.node_bias_voltage_V[nid])
                conductor_masks[nid] = mask_n

            if is_floating or is_conductor:
                path = compiled.node_paths[nid]
                conductor_id_by_name[path] = nid
                leaf = path.rsplit("/", 1)[-1]
                conductor_id_by_name.setdefault(leaf, nid)
                base = leaf.rsplit("_", 1)[0]
                conductor_id_by_name.setdefault(base, nid)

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
        material_map: dict[int, GeoMaterial] = {}
        conductor_masks: dict[int, np.ndarray] = {}
        conductor_id_by_name: dict[str, int] = {}

        for mid, med in compiled.medium_map.items():
            material_map[int(mid)] = med.material
            mask_m = med_ids == int(mid)
            if np.any(mask_m):
                eps_r[mask_m] = max(float(med.material.eps_r_static), 1.0)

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
            is_conductor = (
                med.material.category == MaterialCategory.METAL
                or (not med.charging_enabled and med.material.category != MaterialCategory.VACUUM)
            )

            if is_floating:
                floating_id_grid[mask_n] = nid
                conductor_masks[nid] = mask_n
            elif is_conductor:
                dirichlet_mask[mask_n] = True
                dirichlet_values_V[mask_n] = float(compiled.node_bias_voltage_V[nid])
                conductor_masks[nid] = mask_n

            if is_floating or is_conductor:
                path = compiled.node_paths[nid]
                conductor_id_by_name[path] = nid
                leaf = path.rsplit("/", 1)[-1]
                conductor_id_by_name.setdefault(leaf, nid)
                base = leaf.rsplit("_", 1)[0]
                conductor_id_by_name.setdefault(base, nid)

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
            material_id_grid=med_ids,
            material_map=material_map,
        )
        return cls(
            grid=grid,
            poisson_solver=poisson,
            transport_model=transport,
            conductor_masks=conductor_masks,
            conductor_id_by_name=conductor_id_by_name,
        )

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

        for i in range(pts_b.shape[0]):
            idx = self.grid.pos_to_index(pts_b[i], clamp=False)
            if idx is None:
                continue
            ix, iy, iz = idx
            if self.poisson_solver.dirichlet_mask[ix, iy, iz]:
                continue
            fid = int(self.poisson_solver.floating_id_grid[ix, iy, iz])
            if fid > 0:
                self.floating_charges_e[fid] = self.floating_charges_e.get(fid, 0.0) + float(q_b[i])
                if float(e_b[i]) > 0.0:
                    self.transport_model.energy_dep_eV_accum[ix, iy, iz] += float(e_b[i])
                continue
            self.transport_model.deposit_at_index(
                ix,
                iy,
                iz,
                charge_e=float(q_b[i]),
                energy_dep_eV=float(e_b[i]),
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
        self.poisson_solver.set_dirichlet_values(mask, float(voltage_V))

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
        if self._charging_field is None:
            self._charging_field = GridPotentialEField(
                origin_nm=self.grid.origin_nm,
                spacing_nm=self.grid.spacing_nm,
                potential_V=self.poisson_solver.potential_V,
                outside_mode="zero",
                name=name,
            )
        else:
            self._charging_field.name = name
            self._charging_field.update_potential(self.poisson_solver.potential_V)
        return self._charging_field
