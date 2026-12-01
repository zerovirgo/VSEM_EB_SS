"""3D heterogeneous finite-volume Poisson solver with Dirichlet, Neumann & floating conductors.

Solves in VSEM_EB_SS global units (nm, V, e):
    -div( EPSILON_0_E_V_NM * eps_r(r) * grad(phi(r)) ) = rho(r)  [e / nm^3]

Features:
- Cell-centered finite-volume discretization with harmonic face averaging of eps_r.
- Exact condensed-DOF formulation for floating conductors (SPD matrix, machine-precision
  equipotential, exact Gauss's law with optional self-capacitance to reference potential).
- Vectorized sparse matrix assembly (SciPy CSR) supporting direct, Jacobi-PCG, BiCGSTAB,
  and optional CuPy GPU iterative solve when available.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, bicgstab, cg, spsolve

from vsem_eb_ss.core.backend import is_cupy_available
from vsem_eb_ss.core.constants import E_CHARGE_C, EPSILON_0_E_V_NM
from vsem_eb_ss.fields.em_fields import GridPotentialEField


@dataclass(frozen=True)
class Grid3D:
    """Uniform 3D cell-centered Cartesian grid in nm.

    ``origin_nm`` is the coordinate of cell center ``(0, 0, 0)``.
    Cell ``(i, j, k)`` has center ``origin_nm + (i*dx, j*dy, k*dz)`` and spans
    ``[center - spacing/2, center + spacing/2]``.
    """

    origin_nm: tuple[float, float, float]
    spacing_nm: tuple[float, float, float]
    shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.origin_nm) != 3 or len(self.spacing_nm) != 3 or len(self.shape) != 3:
            raise ValueError("origin_nm, spacing_nm, and shape must all have length 3")
        if any(not math.isfinite(float(o)) for o in self.origin_nm):
            raise ValueError(f"origin_nm must be finite, got {self.origin_nm}")
        if any(not math.isfinite(float(s)) or float(s) <= 0.0 for s in self.spacing_nm):
            raise ValueError(f"spacing_nm must be finite and positive, got {self.spacing_nm}")
        if any(n < 1 for n in self.shape):
            raise ValueError(f"shape entries must be >= 1, got {self.shape}")

    @property
    def cell_volume_nm3(self) -> float:
        return float(self.spacing_nm[0] * self.spacing_nm[1] * self.spacing_nm[2])

    @property
    def bounds_nm(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(min_nm[3], max_nm[3])`` of the outer cell faces."""
        orig = np.asarray(self.origin_nm, dtype=np.float64)
        sp = np.asarray(self.spacing_nm, dtype=np.float64)
        shp = np.asarray(self.shape, dtype=np.float64)
        return orig - 0.5 * sp, orig + (shp - 0.5) * sp

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 1D coordinate arrays ``(x_nm, y_nm, z_nm)`` of cell centers."""
        nx, ny, nz = self.shape
        x = self.origin_nm[0] + np.arange(nx, dtype=np.float64) * self.spacing_nm[0]
        y = self.origin_nm[1] + np.arange(ny, dtype=np.float64) * self.spacing_nm[1]
        z = self.origin_nm[2] + np.arange(nz, dtype=np.float64) * self.spacing_nm[2]
        return x, y, z

    def pos_to_index(
        self,
        pos_nm: ArrayLike,
        clamp: bool = False,
    ) -> tuple[int, int, int] | None:
        """Map a 3D position in nm to cell index ``(i, j, k)``, or ``None`` if outside (when ``clamp=False``)."""
        p = np.asarray(pos_nm, dtype=np.float64)
        if p.shape != (3,):
            raise ValueError(f"pos_nm must have shape (3,), got {p.shape}")
        if not np.all(np.isfinite(p)):
            raise ValueError(f"pos_nm must contain only finite values, got {p}")
        idx_f = np.floor((p - np.asarray(self.origin_nm, dtype=np.float64)) / np.asarray(self.spacing_nm, dtype=np.float64) + 0.5)
        ix, iy, iz = int(idx_f[0]), int(idx_f[1]), int(idx_f[2])
        nx, ny, nz = self.shape
        if clamp:
            return (
                max(0, min(nx - 1, ix)),
                max(0, min(ny - 1, iy)),
                max(0, min(nz - 1, iz)),
            )
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            return ix, iy, iz
        return None


@dataclass(frozen=True)
class BoundaryCondition:
    """Outer face boundary condition (Dirichlet fixed potential or zero-flux Neumann)."""

    kind: Literal["neumann", "dirichlet"] = "neumann"
    value_V: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("neumann", "dirichlet"):
            raise ValueError(f"BoundaryCondition.kind must be 'neumann' or 'dirichlet', got {self.kind!r}")
        if not math.isfinite(float(self.value_V)):
            raise ValueError(f"BoundaryCondition.value_V must be finite, got {self.value_V}")


@dataclass(frozen=True)
class DomainBCs:
    """Boundary conditions on the 6 outer faces of the 3D domain."""

    x_min: BoundaryCondition = BoundaryCondition("neumann", 0.0)
    x_max: BoundaryCondition = BoundaryCondition("neumann", 0.0)
    y_min: BoundaryCondition = BoundaryCondition("neumann", 0.0)
    y_max: BoundaryCondition = BoundaryCondition("neumann", 0.0)
    z_min: BoundaryCondition = BoundaryCondition("dirichlet", 0.0)
    z_max: BoundaryCondition = BoundaryCondition("dirichlet", 0.0)


def _harmonic_avg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    out = np.zeros_like(denom, dtype=np.float64)
    mask = denom > 0.0
    out[mask] = (2.0 * a[mask] * b[mask]) / denom[mask]
    return out


class PoissonSolver3D:
    """3D heterogeneous finite-volume Poisson solver with floating-conductor condensation."""

    def __init__(
        self,
        grid: Grid3D,
        eps_r: ArrayLike | None = None,
        domain_bcs: DomainBCs | None = None,
        dirichlet_mask: ArrayLike | None = None,
        dirichlet_values_V: ArrayLike | None = None,
        floating_id_grid: ArrayLike | None = None,
        floating_capacitance_F: Mapping[int, float] | None = None,
        floating_ref_V: Mapping[int, float] | None = None,
        solver: Literal["auto", "direct", "cg", "bicgstab"] = "auto",
        tol: float = 1.0e-10,
        maxiter: int = 2000,
    ) -> None:
        self.grid = grid
        nx, ny, nz = grid.shape
        self.domain_bcs = domain_bcs if domain_bcs is not None else DomainBCs()
        if solver not in ("auto", "direct", "cg", "bicgstab"):
            raise ValueError(f"Unknown solver mode: {solver!r}")
        self.solver_mode: Literal["auto", "direct", "cg", "bicgstab"] = solver
        self.tol = float(tol)
        if not math.isfinite(self.tol) or self.tol <= 0.0:
            raise ValueError(f"tol must be finite and > 0, got {tol}")
        self.maxiter = int(maxiter)
        if self.maxiter < 1:
            raise ValueError(f"maxiter must be >= 1, got {maxiter}")

        if eps_r is None:
            self.eps_r = np.ones((nx, ny, nz), dtype=np.float64)
        else:
            arr = np.asarray(eps_r, dtype=np.float64)
            if arr.shape != (nx, ny, nz):
                raise ValueError(f"eps_r shape {arr.shape} != grid.shape {(nx, ny, nz)}")
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
                raise ValueError("eps_r must be finite and strictly positive everywhere")
            self.eps_r = arr.copy()

        if dirichlet_mask is None:
            self.dirichlet_mask = np.zeros((nx, ny, nz), dtype=bool)
        else:
            dm = np.asarray(dirichlet_mask, dtype=bool)
            if dm.shape != (nx, ny, nz):
                raise ValueError(f"dirichlet_mask shape {dm.shape} != grid.shape {(nx, ny, nz)}")
            self.dirichlet_mask = dm.copy()

        if dirichlet_values_V is None:
            self.dirichlet_values_V = np.zeros((nx, ny, nz), dtype=np.float64)
        else:
            dv = np.asarray(dirichlet_values_V, dtype=np.float64)
            if dv.shape != (nx, ny, nz):
                raise ValueError(f"dirichlet_values_V shape {dv.shape} != grid.shape {(nx, ny, nz)}")
            if not np.all(np.isfinite(dv)):
                raise ValueError("dirichlet_values_V must contain only finite values")
            self.dirichlet_values_V = dv.copy()

        if floating_id_grid is None:
            self.floating_id_grid = np.zeros((nx, ny, nz), dtype=np.int32)
        else:
            fg = np.asarray(floating_id_grid, dtype=np.int32)
            if fg.shape != (nx, ny, nz):
                raise ValueError(f"floating_id_grid shape {fg.shape} != grid.shape {(nx, ny, nz)}")
            self.floating_id_grid = fg.copy()

        self.floating_capacitance_F: dict[int, float] = {}
        if floating_capacitance_F is not None:
            for k, v in floating_capacitance_F.items():
                cf = float(v)
                if not math.isfinite(cf) or cf < 0.0:
                    raise ValueError(
                        f"floating_capacitance_F[{k}] must be finite and >= 0, got {v}"
                    )
                self.floating_capacitance_F[int(k)] = cf
        self.floating_ref_V: dict[int, float] = {}
        if floating_ref_V is not None:
            for k, v in floating_ref_V.items():
                rv = float(v)
                if not math.isfinite(rv):
                    raise ValueError(f"floating_ref_V[{k}] must be finite, got {v}")
                self.floating_ref_V[int(k)] = rv

        self.potential_V = np.zeros((nx, ny, nz), dtype=np.float64)
        self._floating_potentials: dict[int, float] = {}
        self._dof_map: np.ndarray = np.empty((nx, ny, nz), dtype=np.int32)
        self._floating_id_to_dof: dict[int, int] = {}
        self._n_dofs: int = 0
        self._cached_matrix: sparse.csr_matrix | None = None
        self._cached_bc_rhs: np.ndarray | None = None
        self._cached_eps_key: int | None = None
        self._interpolator: GridPotentialEField | None = None

        self._build_dof_map()

    def _build_dof_map(self) -> None:
        """Assign condensed DOF indices: -1 for Dirichlet, 0..N_reg-1 for free cells, N_reg.. for floating."""
        nx, ny, nz = self.grid.shape
        dof = np.full((nx, ny, nz), -1, dtype=np.int32)

        is_dir = self.dirichlet_mask
        is_flt = (self.floating_id_grid > 0) & (~is_dir)
        is_reg = (~is_dir) & (~is_flt)

        n_reg = int(np.count_nonzero(is_reg))
        dof[is_reg] = np.arange(n_reg, dtype=np.int32)

        flt_ids = np.unique(self.floating_id_grid[is_flt])
        self._floating_id_to_dof = {}
        next_dof = n_reg
        for fid_np in flt_ids:
            fid = int(fid_np)
            self._floating_id_to_dof[fid] = next_dof
            dof[is_flt & (self.floating_id_grid == fid)] = next_dof
            next_dof += 1

        self._dof_map = dof
        self._n_dofs = next_dof
        self.invalidate_cache()

    def invalidate_cache(self) -> None:
        """Clear cached assembled operator (call after modifying BCs, masks, or eps_r)."""
        self._cached_matrix = None
        self._cached_bc_rhs = None
        self._cached_eps_key = None

    def set_dirichlet_values(
        self,
        mask: np.ndarray,
        values_V: float | np.ndarray,
    ) -> None:
        """Update interior Dirichlet values (and mask if new cells are added)."""
        mask_b = np.asarray(mask, dtype=bool)
        if mask_b.shape != self.grid.shape:
            raise ValueError(f"mask shape {mask_b.shape} != grid.shape {self.grid.shape}")
        if np.ndim(values_V) == 0:
            v_scalar = float(values_V)
            if not math.isfinite(v_scalar):
                raise ValueError(f"values_V must be finite, got {values_V}")
            mask_changed = not np.array_equal(self.dirichlet_mask | mask_b, self.dirichlet_mask)
            self.dirichlet_mask |= mask_b
            self.dirichlet_values_V[mask_b] = v_scalar
        else:
            val_arr = np.asarray(values_V, dtype=np.float64)
            if val_arr.shape != self.grid.shape:
                raise ValueError(f"values_V shape {val_arr.shape} != grid.shape {self.grid.shape}")
            if not np.all(np.isfinite(val_arr[mask_b])):
                raise ValueError("values_V must contain only finite values on mask")
            mask_changed = not np.array_equal(self.dirichlet_mask | mask_b, self.dirichlet_mask)
            self.dirichlet_mask |= mask_b
            self.dirichlet_values_V[mask_b] = val_arr[mask_b]
        if mask_changed:
            self._build_dof_map()
        else:
            self.invalidate_cache()

    def _assemble_system(
        self,
        eps_array: np.ndarray,
    ) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Vectorized assembly of SPD operator A and boundary RHS contribution b_bc."""
        nx, ny, nz = self.grid.shape
        dx, dy, dz = self.grid.spacing_nm
        n_dofs = self._n_dofs
        dof = self._dof_map
        dir_val = self.dirichlet_values_V

        if n_dofs == 0:
            return sparse.csr_matrix((0, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        rhs_bc = np.zeros(n_dofs, dtype=np.float64)
        has_pinning = False

        def add_face_couplings(
            u1: np.ndarray,
            u2: np.ndarray,
            g: np.ndarray,
            v1_dir: np.ndarray,
            v2_dir: np.ndarray,
        ) -> None:
            nonlocal has_pinning
            diff = u1 != u2
            if not np.any(diff):
                return
            u1_d = u1[diff]
            u2_d = u2[diff]
            g_d = g[diff]
            v1_d = v1_dir[diff]
            v2_d = v2_dir[diff]

            both = (u1_d >= 0) & (u2_d >= 0)
            if np.any(both):
                a = u1_d[both]
                b = u2_d[both]
                gb = g_d[both]
                rows_list.extend([a, b, a, b])
                cols_list.extend([a, b, b, a])
                vals_list.extend([gb, gb, -gb, -gb])

            only1 = (u1_d >= 0) & (u2_d < 0)
            if np.any(only1):
                has_pinning = True
                a = u1_d[only1]
                gb = g_d[only1]
                rows_list.append(a)
                cols_list.append(a)
                vals_list.append(gb)
                np.add.at(rhs_bc, a, gb * v2_d[only1])

            only2 = (u2_d >= 0) & (u1_d < 0)
            if np.any(only2):
                has_pinning = True
                b = u2_d[only2]
                gb = g_d[only2]
                rows_list.append(b)
                cols_list.append(b)
                vals_list.append(gb)
                np.add.at(rhs_bc, b, gb * v1_d[only2])

        # Interior X-faces
        if nx > 1:
            g_x = EPSILON_0_E_V_NM * _harmonic_avg(eps_array[:-1, :, :], eps_array[1:, :, :]) * (dy * dz / dx)
            add_face_couplings(
                dof[:-1, :, :].ravel(),
                dof[1:, :, :].ravel(),
                g_x.ravel(),
                dir_val[:-1, :, :].ravel(),
                dir_val[1:, :, :].ravel(),
            )

        # Interior Y-faces
        if ny > 1:
            g_y = EPSILON_0_E_V_NM * _harmonic_avg(eps_array[:, :-1, :], eps_array[:, 1:, :]) * (dx * dz / dy)
            add_face_couplings(
                dof[:, :-1, :].ravel(),
                dof[:, 1:, :].ravel(),
                g_y.ravel(),
                dir_val[:, :-1, :].ravel(),
                dir_val[:, 1:, :].ravel(),
            )

        # Interior Z-faces
        if nz > 1:
            g_z = EPSILON_0_E_V_NM * _harmonic_avg(eps_array[:, :, :-1], eps_array[:, :, 1:]) * (dx * dy / dz)
            add_face_couplings(
                dof[:, :, :-1].ravel(),
                dof[:, :, 1:].ravel(),
                g_z.ravel(),
                dir_val[:, :, :-1].ravel(),
                dir_val[:, :, 1:].ravel(),
            )

        # Outer domain Dirichlet faces (cell-center to face distance = h / 2)
        outer_faces = [
            (self.domain_bcs.x_min, dof[0, :, :], eps_array[0, :, :], dy * dz / (0.5 * dx)),
            (self.domain_bcs.x_max, dof[-1, :, :], eps_array[-1, :, :], dy * dz / (0.5 * dx)),
            (self.domain_bcs.y_min, dof[:, 0, :], eps_array[:, 0, :], dx * dz / (0.5 * dy)),
            (self.domain_bcs.y_max, dof[:, -1, :], eps_array[:, -1, :], dx * dz / (0.5 * dy)),
            (self.domain_bcs.z_min, dof[:, :, 0], eps_array[:, :, 0], dx * dy / (0.5 * dz)),
            (self.domain_bcs.z_max, dof[:, :, -1], eps_array[:, :, -1], dx * dy / (0.5 * dz)),
        ]
        for bc, u_slice, eps_slice, geom_factor in outer_faces:
            if bc.kind == "dirichlet":
                u_flat = u_slice.ravel()
                active = u_flat >= 0
                if np.any(active):
                    has_pinning = True
                    u_a = u_flat[active]
                    g_a = EPSILON_0_E_V_NM * eps_slice.ravel()[active] * geom_factor
                    rows_list.append(u_a)
                    cols_list.append(u_a)
                    vals_list.append(g_a)
                    if bc.value_V != 0.0:
                        np.add.at(rhs_bc, u_a, g_a * bc.value_V)

        # Floating conductor self-capacitance to reference potential
        for fid, u_k in self._floating_id_to_dof.items():
            c_f = self.floating_capacitance_F.get(fid, 0.0)
            if c_f > 0.0:
                has_pinning = True
                c_e_per_V = c_f / E_CHARGE_C
                rows_list.append(np.array([u_k], dtype=np.int32))
                cols_list.append(np.array([u_k], dtype=np.int32))
                vals_list.append(np.array([c_e_per_V], dtype=np.float64))
                v_ref = self.floating_ref_V.get(fid, 0.0)
                if v_ref != 0.0:
                    rhs_bc[u_k] += c_e_per_V * v_ref

        if not has_pinning:
            raise ValueError(
                "Pure Neumann Poisson system is singular: specify at least one Dirichlet "
                "boundary/cell or positive floating_capacitance_F"
            )

        if rows_list:
            rows = np.concatenate(rows_list)
            cols = np.concatenate(cols_list)
            vals = np.concatenate(vals_list)
            mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs), dtype=np.float64).tocsr()
        else:
            mat = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.float64)

        return mat, rhs_bc

    def _solve_linear(self, mat: sparse.csr_matrix, rhs: np.ndarray) -> np.ndarray:
        n = mat.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        mode = self.solver_mode
        if mode == "auto":
            mode = "direct" if n <= 12000 else "cg"

        if mode == "direct":
            return np.asarray(spsolve(mat, rhs), dtype=np.float64)

        # Optional CuPy GPU CG path when available
        if mode == "cg" and is_cupy_available() and n > 20000:
            try:
                import cupy as cp  # type: ignore[import-not-found]
                import cupyx.scipy.sparse as cpx_sp  # type: ignore[import-not-found]
                import cupyx.scipy.sparse.linalg as cpx_la  # type: ignore[import-not-found]

                mat_gpu = cpx_sp.csr_matrix(mat)
                rhs_gpu = cp.asarray(rhs)
                x_gpu, info = cpx_la.cg(mat_gpu, rhs_gpu, tol=self.tol, maxiter=self.maxiter)
                if info == 0:
                    return np.asarray(cp.asnumpy(x_gpu), dtype=np.float64)
            except Exception:
                pass

        diag = mat.diagonal()
        inv_diag = np.where(np.abs(diag) > 1.0e-30, 1.0 / diag, 1.0)
        precond = LinearOperator(mat.shape, matvec=lambda v: inv_diag * v, dtype=np.float64)

        if mode == "cg":
            sol, info = cg(mat, rhs, rtol=self.tol, atol=0.0, maxiter=self.maxiter, M=precond)
            if info != 0:
                sol = spsolve(mat, rhs)
            return np.asarray(sol, dtype=np.float64)

        sol, info = bicgstab(mat, rhs, rtol=self.tol, atol=0.0, maxiter=self.maxiter, M=precond)
        if info != 0:
            sol = spsolve(mat, rhs)
        return np.asarray(sol, dtype=np.float64)

    def solve(
        self,
        rho_e_nm3: ArrayLike,
        floating_charges_e: Mapping[int, float] | None = None,
        eff_eps_r: ArrayLike | None = None,
    ) -> np.ndarray:
        """Solve 3D Poisson equation for potential ``phi(x, y, z)`` in Volts.

        Parameters
        ----------
        rho_e_nm3:
            Volumetric charge density in ``e / nm^3``, shape ``grid.shape``.
        floating_charges_e:
            Optional extra net charge (in elementary charges ``e``) placed directly on each
            floating conductor ID (added to any volumetric charge inside the conductor cells).
        eff_eps_r:
            Optional effective relative permittivity override (e.g., for implicit conduction
            coupling ``eps_eff = eps_r + dt * sigma / eps_0``).
        """
        rho = np.asarray(rho_e_nm3, dtype=np.float64)
        if rho.shape != self.grid.shape:
            raise ValueError(f"rho_e_nm3 shape {rho.shape} != grid.shape {self.grid.shape}")
        if not np.all(np.isfinite(rho)):
            raise ValueError("rho_e_nm3 must contain only finite values")

        if eff_eps_r is None:
            if self._cached_matrix is None or self._cached_bc_rhs is None:
                mat, rhs_bc = self._assemble_system(self.eps_r)
                self._cached_matrix = mat
                self._cached_bc_rhs = rhs_bc
            else:
                mat = self._cached_matrix
                rhs_bc = self._cached_bc_rhs
        else:
            eps_eff = np.asarray(eff_eps_r, dtype=np.float64)
            if eps_eff.shape != self.grid.shape:
                raise ValueError(f"eff_eps_r shape {eps_eff.shape} != grid.shape {self.grid.shape}")
            if not np.all(np.isfinite(eps_eff)) or np.any(eps_eff <= 0.0):
                raise ValueError("eff_eps_r must be finite and strictly positive everywhere")
            mat, rhs_bc = self._assemble_system(eps_eff)

        rhs = rhs_bc.copy()
        v_cell = self.grid.cell_volume_nm3

        dof_flat = self._dof_map.ravel()
        rho_flat = rho.ravel()
        active = dof_flat >= 0
        if np.any(active):
            np.add.at(rhs, dof_flat[active], rho_flat[active] * v_cell)

        if floating_charges_e:
            for fid, q_e in floating_charges_e.items():
                qf = float(q_e)
                if not math.isfinite(qf):
                    raise ValueError(f"floating_charges_e[{fid}] must be finite, got {q_e}")
                u_k = self._floating_id_to_dof.get(int(fid))
                if u_k is not None:
                    rhs[u_k] += qf

        x = self._solve_linear(mat, rhs)

        phi = np.zeros(self.grid.shape, dtype=np.float64)
        phi[self.dirichlet_mask] = self.dirichlet_values_V[self.dirichlet_mask]
        if self._n_dofs > 0:
            active_3d = self._dof_map >= 0
            phi[active_3d] = x[self._dof_map[active_3d]]

        self.potential_V = phi
        self._floating_potentials = {
            fid: float(x[u_k]) for fid, u_k in self._floating_id_to_dof.items()
        }
        self._interpolator = GridPotentialEField(
            origin_nm=self.grid.origin_nm,
            spacing_nm=self.grid.spacing_nm,
            potential_V=self.potential_V,
            outside_mode="zero",
            name="poisson_charging",
        )
        return self.potential_V.copy()

    def compute_electric_field(
        self,
        potential_3d_V: ArrayLike | None = None,
    ) -> np.ndarray:
        """Compute electric field ``E = -grad(phi)`` in ``V/nm``, shape ``[nx, ny, nz, 3]``."""
        phi = self.potential_V if potential_3d_V is None else np.asarray(potential_3d_V, dtype=np.float64)
        if phi.shape != self.grid.shape:
            raise ValueError(f"potential_3d_V shape {phi.shape} != grid.shape {self.grid.shape}")
        nx, ny, nz = phi.shape
        dx, dy, dz = self.grid.spacing_nm
        ex = -np.gradient(phi, dx, axis=0) if nx > 1 else np.zeros_like(phi)
        ey = -np.gradient(phi, dy, axis=1) if ny > 1 else np.zeros_like(phi)
        ez = -np.gradient(phi, dz, axis=2) if nz > 1 else np.zeros_like(phi)
        return np.stack([ex, ey, ez], axis=-1)

    def get_floating_potentials(self) -> dict[int, float]:
        """Return mapping ``{floating_id: potential_V}`` from the most recent solve."""
        return dict(self._floating_potentials)

    def _ensure_interpolator(self) -> GridPotentialEField:
        if self._interpolator is None:
            self._interpolator = GridPotentialEField(
                origin_nm=self.grid.origin_nm,
                spacing_nm=self.grid.spacing_nm,
                potential_V=self.potential_V,
                outside_mode="zero",
                name="poisson_charging",
            )
        return self._interpolator

    def interpolate_potential(self, pos_nm: ArrayLike) -> float | np.ndarray:
        """Trilinearly interpolate potential (V) at a point ``(3,)`` or batch ``(N, 3)``."""
        return self._ensure_interpolator().evaluate_potential(pos_nm)

    def interpolate_electric_field(self, pos_nm: ArrayLike) -> np.ndarray:
        """Trilinearly interpolate electric field (V/nm) at a point ``(3,)`` or batch ``(N, 3)``."""
        arr = np.asarray(pos_nm, dtype=np.float64)
        interp = self._ensure_interpolator()
        if arr.ndim == 1:
            e_vec, _ = interp.evaluate(arr)
            return e_vec
        e_batch, _ = interp.evaluate_batch(arr)
        return e_batch


def __getattr__(name: str) -> object:
    if name == "ChargingSolver":
        from vsem_eb_ss.charging.voltage_contrast import ChargingSolver

        return ChargingSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
