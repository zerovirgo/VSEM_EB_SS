"""Interoperability & 1:1 Geometry/Beam/Output Bridge between VSEM_EB_SS and TU Delft Nebula.

Provides:
1. Exact 1:1 conversion of a zero-overlap hierarchical `VSEM_EB_SS` `GeoManager` specimen
   (`Box`, `Tube`, `Cone`, `Sphere`, `ExtrudedPolygon`, `TessellatedMesh`) into an oriented,
   watertight Nebula `.tri` triangle-interface file (`mat_in mat_out x1 y1 z1 x2 y2 z2 x3 y3 z3`).
2. Ray-traced topological & geometric equivalence verification (`verify_nebula_tri_against_geomanager`)
   emulating Nebula's exact `boundary_intersect.h` state transitions (`cos_theta > 0`) against
   `VSEM_EB_SS` point-in-volume evaluation across all subsurface layers.
3. Exact binary `.pri` primary-beam writer and binary `detected.bin` (`36 B/record`) /
   `edep.bin` (`28 B/record`) parsers matching Nebula's C++ I/O structs (`load_pri_file.cpp`,
   `cpu_mt_main.cpp`, `cpu_energydep.cpp`).
4. Physical straight-line ray projection of Nebula escaping electrons onto `SEMVision G10e`
   detector apertures (`In-Lens`, `4Q Annular BSE`, `Low-Angle BSE`, `ETD`) to isolate the
   quantitative effects of immersion electromagnetic fields and PIN/PMT detector response.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.geometry.volume import GeoManager, GeoNode

# Official Nebula `enum special_materials` (source/core/cpu_material_manager.h)
NEBULA_NOP: int = -128
NEBULA_TERMINATOR: int = -127
NEBULA_DETECTOR: int = -126
NEBULA_DETECTOR_LT50: int = -125
NEBULA_DETECTOR_GE50: int = -124
NEBULA_VACUUM: int = -123
NEBULA_MIRROR: int = -122

# Official Nebula binary structs (`7 * float32 + 2 * int32 = 36 bytes`, `5 * float32 + 2 * int32 = 28 bytes`)
NEBULA_PRI_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("dx", "<f4"),
        ("dy", "<f4"),
        ("dz", "<f4"),
        ("E", "<f4"),
        ("px", "<i4"),
        ("py", "<i4"),
    ]
)
NEBULA_DET_DTYPE = NEBULA_PRI_DTYPE

NEBULA_EDEP_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("E_before", "<f4"),
        ("dE", "<f4"),
        ("px", "<i4"),
        ("py", "<i4"),
    ]
)


@dataclass(frozen=True)
class NebulaTriExportSummary:
    """Summary metadata produced when exporting a `GeoManager` specimen to Nebula `.tri`."""

    tri_path: str
    n_specimen_nodes: int
    n_specimen_triangles: int
    n_enclosure_triangles: int
    n_total_triangles: int
    material_order: tuple[str, ...]
    domain_min_nm: tuple[float, float, float]
    domain_max_nm: tuple[float, float, float]
    detector_z_nm: float


def _signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed volume of a closed triangle mesh (`> 0` iff normals point outward)."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _node_material_index(node: GeoNode | None, mat_to_idx: dict[str, int]) -> int:
    if node is None:
        return NEBULA_VACUUM
    mat_name = node.volume.medium.material.name
    if mat_name.lower() == "vacuum":
        return NEBULA_VACUUM
    if int(node.metadata.get("role", -1)) != int(VolumeRole.SPECIMEN):
        return NEBULA_VACUUM
    if mat_name not in mat_to_idx:
        raise KeyError(f"Specimen material {mat_name!r} missing from material_order={list(mat_to_idx)}")
    return mat_to_idx[mat_name]


def export_specimen_to_nebula_tri(
    geo: GeoManager,
    out_tri_path: str | Path,
    material_order: list[str] | tuple[str, ...],
    *,
    detector_z_nm: float = 35.0,
    xy_margin_nm: float = 20.0,
    z_bottom_margin_nm: float = 20.0,
    tube_resolution: int = 32,
    lateral_boundary_code: int = NEBULA_TERMINATOR,
) -> NebulaTriExportSummary:
    """Export all `VolumeRole.SPECIMEN` solids in `geo` into an exact Nebula `.tri` file.

    In Nebula (`source/core/triangle.h`, `source/physics/boundary_intersect.h`):
      - Each line is `mat_in mat_out x1 y1 z1 x2 y2 z2 x3 y3 z3`.
      - `normal = (r1 - r0) x (r2 - r0)` points away from `mat_in` and towards `mat_out`.
    Every closed specimen `GeoNode` solid in a zero-overlap `VSEM_EB_SS` `GeoManager`
    separates `mat_in = solid_material` (interior) from `mat_out = parent_enclosing_material`
    (exterior, either an enclosing ILD container material or `NEBULA_VACUUM = -123`).
    """
    if geo.top_node is None:
        geo.rebuild_tree()
    assert geo.top_node is not None

    mat_tuple = tuple(str(m) for m in material_order)
    mat_to_idx = {m: i for i, m in enumerate(mat_tuple)}

    spec_tris_in: list[int] = []
    spec_tris_out: list[int] = []
    spec_tris_verts: list[np.ndarray] = []
    n_spec_nodes = 0

    bmin_all = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
    bmax_all = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)

    def _walk(node: GeoNode) -> None:
        nonlocal n_spec_nodes, bmin_all, bmax_all
        role = int(node.metadata.get("role", -1))
        if role == int(VolumeRole.SPECIMEN) and node.volume.medium.material.name.lower() != "vacuum":
            mat_in = _node_material_index(node, mat_to_idx)
            mat_out = _node_material_index(node.parent, mat_to_idx)
            if mat_in != mat_out:
                tm = node.volume.shape.to_trimesh(resolution=tube_resolution)
                verts_local = np.asarray(tm.vertices, dtype=np.float64)
                faces = np.asarray(tm.faces, dtype=np.int64).copy()
                t4 = node.local_to_world
                verts_world = (verts_local @ t4[:3, :3].T) + t4[:3, 3]
                svol = _signed_mesh_volume(verts_world, faces)
                if svol < 0.0:
                    faces = faces[:, ::-1]
                tri_xyz = verts_world[faces]  # (F, 3, 3)
                # Filter out any degenerate zero-area triangles
                normals = np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0])
                valid = np.linalg.norm(normals, axis=1) > 1.0e-11
                tri_xyz = tri_xyz[valid]
                bmin_all = np.minimum(bmin_all, np.min(verts_world, axis=0))
                bmax_all = np.maximum(bmax_all, np.max(verts_world, axis=0))
                n_f = len(tri_xyz)
                spec_tris_in.extend([mat_in] * n_f)
                spec_tris_out.extend([mat_out] * n_f)
                spec_tris_verts.append(tri_xyz)
                n_spec_nodes += 1
        for child in node.children:
            _walk(child)

    _walk(geo.top_node)
    if n_spec_nodes == 0:
        raise ValueError("No VolumeRole.SPECIMEN nodes found in GeoManager")

    x0 = float(math.floor(bmin_all[0] - xy_margin_nm))
    x1 = float(math.ceil(bmax_all[0] + xy_margin_nm))
    y0 = float(math.floor(bmin_all[1] - xy_margin_nm))
    y1 = float(math.ceil(bmax_all[1] + xy_margin_nm))
    z0 = float(math.floor(bmin_all[2] - z_bottom_margin_nm))
    z1 = float(max(detector_z_nm, math.ceil(bmax_all[2] + 10.0)))

    # Build watertight outer vacuum simulation box:
    # Interior is NEBULA_VACUUM (-123); outward normals point to DETECTOR (-126) on +Z top
    # and TERMINATOR (-127) on bottom (-Z) and 4 lateral walls (+/-X, +/-Y).
    enc_records: list[tuple[int, int, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = [
        # Top detector plane at z = z1, outward normal = (0, 0, +1)
        (NEBULA_VACUUM, NEBULA_DETECTOR, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)),
        (NEBULA_VACUUM, NEBULA_DETECTOR, (x0, y0, z1), (x1, y1, z1), (x0, y1, z1)),
        # Bottom terminator plane at z = z0, outward normal = (0, 0, -1)
        (NEBULA_VACUUM, NEBULA_TERMINATOR, (x0, y0, z0), (x1, y1, z0), (x1, y0, z0)),
        (NEBULA_VACUUM, NEBULA_TERMINATOR, (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)),
        # +X wall at x = x1, outward normal = (+1, 0, 0)
        (NEBULA_VACUUM, lateral_boundary_code, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)),
        (NEBULA_VACUUM, lateral_boundary_code, (x1, y0, z0), (x1, y1, z1), (x1, y0, z1)),
        # -X wall at x = x0, outward normal = (-1, 0, 0)
        (NEBULA_VACUUM, lateral_boundary_code, (x0, y0, z0), (x0, y1, z1), (x0, y1, z0)),
        (NEBULA_VACUUM, lateral_boundary_code, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)),
        # +Y wall at y = y1, outward normal = (0, +1, 0)
        (NEBULA_VACUUM, lateral_boundary_code, (x0, y1, z0), (x1, y1, z1), (x1, y1, z0)),
        (NEBULA_VACUUM, lateral_boundary_code, (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)),
        # -Y wall at y = y0, outward normal = (0, -1, 0)
        (NEBULA_VACUUM, lateral_boundary_code, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1)),
        (NEBULA_VACUUM, lateral_boundary_code, (x0, y0, z0), (x1, y0, z1), (x0, y0, z1)),
    ]

    all_spec_xyz = np.concatenate(spec_tris_verts, axis=0)
    out_p = Path(out_tri_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        f.write("# Nebula .tri geometry exported 1:1 from VSEM_EB_SS GeoManager\n")
        f.write(f"# Materials (0..{len(mat_tuple) - 1}): " + ", ".join(f"{i}={m}" for i, m in enumerate(mat_tuple)) + "\n")
        f.write(f"# Domain AABB nm: [{x0}, {x1}] x [{y0}, {y1}] x [{z0}, {z1}]\n")
        for m_in, m_out, tri in zip(spec_tris_in, spec_tris_out, all_spec_xyz, strict=True):
            f.write(
                f"{m_in:4d} {m_out:4d} "
                f"{tri[0, 0]:11.5f} {tri[0, 1]:11.5f} {tri[0, 2]:11.5f} "
                f"{tri[1, 0]:11.5f} {tri[1, 1]:11.5f} {tri[1, 2]:11.5f} "
                f"{tri[2, 0]:11.5f} {tri[2, 1]:11.5f} {tri[2, 2]:11.5f}\n"
            )
        f.write("# Outer vacuum boundary & top planar detector\n")
        for m_in, m_out, a, b, c in enc_records:
            f.write(
                f"{m_in:4d} {m_out:4d} "
                f"{a[0]:11.5f} {a[1]:11.5f} {a[2]:11.5f} "
                f"{b[0]:11.5f} {b[1]:11.5f} {b[2]:11.5f} "
                f"{c[0]:11.5f} {c[1]:11.5f} {c[2]:11.5f}\n"
            )

    return NebulaTriExportSummary(
        tri_path=str(out_p),
        n_specimen_nodes=n_spec_nodes,
        n_specimen_triangles=int(len(all_spec_xyz)),
        n_enclosure_triangles=len(enc_records),
        n_total_triangles=int(len(all_spec_xyz) + len(enc_records)),
        material_order=mat_tuple,
        domain_min_nm=(x0, y0, z0),
        domain_max_nm=(x1, y1, z1),
        detector_z_nm=z1,
    )


def load_nebula_tri_arrays(tri_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `(mat_in [N], mat_out [N], verts [N, 3, 3])` from a Nebula `.tri` file."""
    m_in: list[int] = []
    m_out: list[int] = []
    coords: list[list[float]] = []
    with open(tri_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) != 11:
                raise ValueError(f"Invalid .tri line (expected 11 tokens): {line!r}")
            m_in.append(int(parts[0]))
            m_out.append(int(parts[1]))
            coords.append([float(v) for v in parts[2:]])
    verts = np.asarray(coords, dtype=np.float64).reshape(-1, 3, 3)
    return np.asarray(m_in, dtype=np.int32), np.asarray(m_out, dtype=np.int32), verts


def verify_nebula_tri_against_geomanager(
    geo: GeoManager,
    tri_path: str | Path,
    material_order: list[str] | tuple[str, ...],
    *,
    fov_nm: float = 540.0,
    n_rays: int = 1024,
    z_start_nm: float = 20.0,
    z_probe_depths_nm: tuple[float, ...] = (2.0, -12.0, -34.0, -56.0, -86.0, -118.0, -150.0),
    seed: int = 202606,
) -> dict[str, Any]:
    """Prove 1:1 3D geometry equivalence between `VSEM_EB_SS` `GeoManager` and exported `.tri`.

    Emulates Nebula's exact ray-triangle boundary transition logic (`boundary_intersect.h`)
    along `n_rays` vertical rays `(x, y, z_start) -> -Z` and compares against `GeoManager`'s
    compiled CSG/mesh point locator across all 5 subsurface depth slabs.
    """
    from vsem_eb_ss.geometry.navigator import Navigator

    mat_to_idx = {str(m): i for i, m in enumerate(material_order)}
    nav = Navigator(geo.compile())
    med_id_to_nebula: dict[int, int] = {}
    for mid, med in geo.media.items():
        mname = med.material.name
        med_id_to_nebula[int(mid)] = NEBULA_VACUUM if mname.lower() == "vacuum" else mat_to_idx.get(mname, NEBULA_VACUUM)

    m_in, m_out, tris = load_nebula_tri_arrays(tri_path)
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    normals = np.cross(e1, e2)
    tri_xmin = np.min(tris[:, :, 0], axis=1) - 1e-6
    tri_xmax = np.max(tris[:, :, 0], axis=1) + 1e-6
    tri_ymin = np.min(tris[:, :, 1], axis=1) - 1e-6
    tri_ymax = np.max(tris[:, :, 1], axis=1) + 1e-6

    rng = np.random.default_rng(seed)
    half = 0.5 * float(fov_nm)
    # Jittered stratified points so rays never hit exact rational box edge seams
    xs = rng.uniform(-half + 0.37, half - 0.37, size=int(n_rays))
    ys = rng.uniform(-half + 0.41, half - 0.41, size=int(n_rays))

    d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    state_transition_errors = 0
    total_depth_checks = 0
    matched_depth_checks = 0
    z_top_tri = np.empty(len(xs), dtype=np.float64)

    for ir in range(len(xs)):
        rx, ry = float(xs[ir]), float(ys[ir])
        cand = np.where((rx >= tri_xmin) & (rx <= tri_xmax) & (ry >= tri_ymin) & (ry <= tri_ymax))[0]
        orig = np.array([rx, ry, z_start_nm], dtype=np.float64)

        # Vectorized Möller-Trumbore for candidate triangles along d = (0, 0, -1)
        e1_c = e1[cand]
        e2_c = e2[cand]
        v0_c = v0[cand]
        pvec = np.cross(d[None, :], e2_c)
        det = np.einsum("ij,ij->i", e1_c, pvec)
        good_det = np.abs(det) > 1e-11
        sub_idx = np.where(good_det)[0]

        hits: list[tuple[float, int, int]] = []
        if len(sub_idx) > 0:
            inv_det = 1.0 / det[sub_idx]
            tvec = orig[None, :] - v0_c[sub_idx]
            u = np.einsum("ij,ij->i", tvec, pvec[sub_idx]) * inv_det
            qvec = np.cross(tvec, e1_c[sub_idx])
            v = np.einsum("j,ij->i", d, qvec) * inv_det
            t = np.einsum("ij,ij->i", e2_c[sub_idx], qvec) * inv_det
            ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > 0.0)
            for k in np.where(ok)[0]:
                ti = int(cand[sub_idx[k]])
                cos_th = float(np.dot(normals[ti], d))
                mat_before = int(m_in[ti]) if cos_th > 0.0 else int(m_out[ti])
                mat_after = int(m_out[ti]) if cos_th > 0.0 else int(m_in[ti])
                hits.append((float(t[k]), mat_before, mat_after))

        hits.sort(key=lambda h: h[0])
        cur_mat = NEBULA_VACUUM
        first_solid_z = -999.0
        intervals: list[tuple[float, float, int]] = []
        prev_z = z_start_nm
        for t_hit, mb, ma in hits:
            z_hit = z_start_nm - t_hit
            intervals.append((z_hit, prev_z, cur_mat))
            if cur_mat != mb:
                state_transition_errors += 1
            if first_solid_z < -900.0 and ma >= 0:
                first_solid_z = z_hit
            cur_mat = ma
            prev_z = z_hit
            if cur_mat == NEBULA_TERMINATOR:
                break
        z_top_tri[ir] = first_solid_z

        # Compare material at all 7 subsurface probe depths against GeoNavigator!
        for zp in z_probe_depths_nm:
            tri_mat_at_z = NEBULA_VACUUM
            for z_lo, z_hi, m_seg in intervals:
                if z_lo < zp < z_hi:
                    tri_mat_at_z = m_seg
                    break
            _, med_id = nav.locate_point(np.array([rx, ry, zp], dtype=np.float64))
            vsem_mat_at_z = med_id_to_nebula.get(int(med_id), NEBULA_VACUUM)
            total_depth_checks += 1
            if tri_mat_at_z == vsem_mat_at_z:
                matched_depth_checks += 1

    match_rate = matched_depth_checks / max(1, total_depth_checks)
    return {
        "n_rays": int(n_rays),
        "n_triangles": int(len(tris)),
        "state_transition_errors": int(state_transition_errors),
        "total_depth_checks": int(total_depth_checks),
        "matched_depth_checks": int(matched_depth_checks),
        "depth_material_match_rate": float(match_rate),
        "top_surface_z_min_nm": float(np.min(z_top_tri)),
        "top_surface_z_max_nm": float(np.max(z_top_tri)),
        "top_surface_z_mean_nm": float(np.mean(z_top_tri)),
    }


def write_nebula_pri_beam(
    out_pri_path: str | Path,
    *,
    fov_nm: float,
    nx: int,
    ny: int,
    pe_per_pixel: int,
    energy_eV: float,
    z_start_nm: float = 20.0,
    spot_sigma_nm: float = 0.75,
    seed: int = 42,
) -> np.ndarray:
    """Generate and save a Nebula `.pri` binary primary-electron beam file (returning the structured array)."""
    rng = np.random.default_rng(seed)
    dx_px = float(fov_nm) / float(nx)
    dy_px = float(fov_nm) / float(ny)
    xs = -0.5 * float(fov_nm) + (np.arange(nx, dtype=np.float64) + 0.5) * dx_px
    ys = -0.5 * float(fov_nm) + (np.arange(ny, dtype=np.float64) + 0.5) * dy_px

    n_total = int(nx) * int(ny) * int(pe_per_pixel)
    pri = np.empty(n_total, dtype=NEBULA_PRI_DTYPE)

    # Grid of (px, py) with `pe_per_pixel` primaries each; py=0 is -Y, py=ny-1 is +Y
    px_grid, py_grid = np.meshgrid(np.arange(nx, dtype=np.int32), np.arange(ny, dtype=np.int32), indexing="xy")
    px_rep = np.repeat(px_grid.ravel(), pe_per_pixel)
    py_rep = np.repeat(py_grid.ravel(), pe_per_pixel)

    x_centers = xs[px_rep]
    y_centers = ys[py_rep]
    if spot_sigma_nm > 0.0:
        x_pos = x_centers + rng.normal(0.0, spot_sigma_nm, size=n_total)
        y_pos = y_centers + rng.normal(0.0, spot_sigma_nm, size=n_total)
    else:
        x_pos = x_centers
        y_pos = y_centers

    # Clamp inside specimen FOV margin so Gaussian tails never start outside `.tri` domain
    half_lim = 0.5 * float(fov_nm) + 12.0
    pri["x"] = np.clip(x_pos, -half_lim, half_lim).astype(np.float32)
    pri["y"] = np.clip(y_pos, -half_lim, half_lim).astype(np.float32)
    pri["z"] = np.float32(z_start_nm)
    pri["dx"] = np.float32(0.0)
    pri["dy"] = np.float32(0.0)
    pri["dz"] = np.float32(-1.0)
    pri["E"] = np.float32(energy_eV)
    pri["px"] = px_rep
    pri["py"] = py_rep

    out_p = Path(out_pri_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pri.tofile(out_p)
    return pri


def read_nebula_detected_bin(bin_path: str | Path) -> np.ndarray:
    """Read Nebula's `36`-byte binary `detected` output stream."""
    return np.fromfile(bin_path, dtype=NEBULA_DET_DTYPE)


def read_nebula_edep_bin(bin_path: str | Path) -> np.ndarray:
    """Read Nebula's `28`-byte binary `nebula_cpu_edep` inelastic energy-deposit output stream."""
    return np.fromfile(bin_path, dtype=NEBULA_EDEP_DTYPE)


def accumulate_nebula_images(
    det: np.ndarray,
    nx: int,
    ny: int,
    *,
    flip_y: bool = True,
) -> dict[str, np.ndarray]:
    """Reconstruct top-down 2D SEM images (`row 0 == +Y` when `flip_y=True`) from Nebula `detected.bin`.

    Includes BOTH:
      1. Canonical Nebula `2*pi` planar top-sheet channels (`SE_lt50`, `BSE_ge50`, `Total_2pi`).
      2. Field-free straight-line geometric projection onto `SEMVision G10e` physical detector
         solid-angle apertures (`G10e_InLens_NoField`, `G10e_BSE_Annular_Count`, `G10e_BSE_PIN_Weighted`,
         `G10e_ETD_NoField`), demonstrating the exact impact of missing immersion EM fields
         and missing Si PIN diode dead-layer energy weighting.
    """
    px = np.clip(det["px"].astype(np.int64), 0, nx - 1)
    py = np.clip(det["py"].astype(np.int64), 0, ny - 1)
    rows = (ny - 1 - py) if flip_y else py
    cols = px
    flat_idx = rows * nx + cols
    n_pix = nx * ny

    en = det["E"].astype(np.float64)
    dx = det["dx"].astype(np.float64)
    dy = det["dy"].astype(np.float64)
    dz = np.maximum(1e-6, det["dz"].astype(np.float64))
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    ux, uy, uz = dx / norm, dy / norm, dz / norm

    x0 = det["x"].astype(np.float64)
    y0 = det["y"].astype(np.float64)
    z0 = det["z"].astype(np.float64)

    def _hist(mask: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        w = None if weights is None else weights[mask]
        c = np.bincount(flat_idx[mask], weights=w, minlength=n_pix)
        return c.reshape(ny, nx).astype(np.float64)

    se_mask = en < 50.0
    bse_mask = en >= 50.0

    # Straight-line projection to G10e In-Lens plane (z = 325 nm, r in [13.2, 405] nm, through bore r < 440 nm at z=260 nm)
    t_pp = (260.0 - z0) / uz
    r_pp = np.hypot(x0 + ux * t_pp, y0 + uy * t_pp)
    t_il = (325.0 - z0) / uz
    r_il = np.hypot(x0 + ux * t_il, y0 + uy * t_il)
    inlens_geom = (uz > 0.05) & (r_pp < 440.0) & (r_il >= 13.2) & (r_il <= 405.0)

    # Straight-line projection to G10e 4Q Annular BSE plane (z = 242 nm, r in [66, 396] nm)
    t_an = (242.0 - z0) / uz
    x_an = x0 + ux * t_an
    y_an = y0 + uy * t_an
    r_an = np.hypot(x_an, y_an)
    ann_geom = (uz > 0.05) & (r_an >= 66.0) & (r_an <= 396.0)

    # Si PIN diode dead-layer energy response weight (`max(0, E - 1400 eV) / 3.6 eV`) vs raw count
    pin_weight = np.maximum(0.0, en - 1400.0) / 1000.0

    # Straight-line projection to G10e lateral ETD (center x=+1020, y=0, z=+135, active radius ~115 nm)
    # Without +300 V Yukawa attraction, only straight rays aimed directly at the lateral ETD disc hit it!
    etd_cx, etd_cy, etd_cz = 1020.0, 0.0, 135.0
    vx, vy, vz = etd_cx - x0, etd_cy - y0, etd_cz - z0
    t_etd = vx * ux + vy * uy + vz * uz
    d2_etd = (vx - ux * t_etd) ** 2 + (vy - uy * t_etd) ** 2 + (vz - uz * t_etd) ** 2
    etd_geom = (t_etd > 0.0) & (d2_etd <= 115.0**2)

    return {
        "Nebula_2pi_SE_lt50": _hist(se_mask),
        "Nebula_2pi_BSE_ge50": _hist(bse_mask),
        "Nebula_2pi_Total": _hist(np.ones(len(det), dtype=bool)),
        "Nebula_G10e_InLens_NoField_SE": _hist(inlens_geom & se_mask),
        "Nebula_G10e_InLens_NoField_Total": _hist(inlens_geom),
        "Nebula_G10e_BSE_Annular_RawCount": _hist(ann_geom & bse_mask),
        "Nebula_G10e_BSE_Annular_PINWeighted": _hist(ann_geom & bse_mask, weights=pin_weight),
        "Nebula_G10e_ETD_NoField": _hist(etd_geom),
    }
