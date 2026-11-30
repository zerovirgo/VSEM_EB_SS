"""Interactive Plotly WebGL 3D visualization for VSEM_EB_SS.

Renders:
- ROOT ``TGeo``-inspired 3D semiconductor & chamber geometries color-coded by
  material, :class:`MaterialCategory`, and :class:`VolumeRole` (hiding vacuum
  and ``/World`` bounding boxes by default).
- Multi-species 3D particle trajectories color-coded across all 10
  :class:`ParticleSpecies` with deterministic level-of-detail (LOD) track and
  point decimation.
- Optional 2D slices and vector cones of 3D electromagnetic fields, electrostatic
  charging potentials, and charge density distributions.
- Self-contained interactive HTML export suitable for browsers and Google Colab.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
import trimesh

from vsem_eb_ss.charging.poisson import Grid3D
from vsem_eb_ss.charging.voltage_contrast import ChargingSolver
from vsem_eb_ss.core.schema import ParticleSpecies, SimTrack, SimVertex
from vsem_eb_ss.fields.em_fields import (
    CompositeEMField,
    EMFieldComponent,
    GridPotentialEField,
)
from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.geometry.volume import GeoManager, GeoNode, GeoVolume
from vsem_eb_ss.materials.material import MaterialCategory

# Distinct scientific hex palette covering all 11 canonical semiconductor materials + Vacuum
MATERIAL_COLORS: dict[str, str] = {
    "Si": "#5B6E82",
    "SiO2": "#8CC5E3",
    "Si3N4": "#52A87A",
    "HfO2": "#8A6BB8",
    "PMMA": "#E6A9C5",
    "Cu": "#D47A3A",
    "W": "#4A4E54",
    "Al": "#B8C2CC",
    "TiN": "#C5A13E",
    "Au": "#F2C94C",
    "C": "#2F3136",
    "Vacuum": "#DCE6F2",
}

# Fallback colors for custom / YAML-defined materials by MaterialCategory
CATEGORY_COLORS: dict[MaterialCategory, str] = {
    MaterialCategory.VACUUM: "#DCE6F2",
    MaterialCategory.METAL: "#B0BEC5",
    MaterialCategory.SEMICONDUCTOR: "#607D8B",
    MaterialCategory.INSULATOR: "#80CBC4",
}

# Role styling: (optional hex color override, default opacity)
ROLE_STYLE: dict[VolumeRole, tuple[str | None, float]] = {
    VolumeRole.VACUUM: ("#DCE6F2", 0.05),
    VolumeRole.SPECIMEN: (None, 0.88),
    VolumeRole.STAGE: ("#9AA4B0", 0.45),
    VolumeRole.CHAMBER_WALL: ("#8C96A0", 0.12),
    VolumeRole.POLE_PIECE: ("#4A4E54", 0.55),
    VolumeRole.APERTURE: ("#6C757D", 0.60),
    VolumeRole.DETECTOR: ("#17BECF", 0.78),
    VolumeRole.DETECTOR_HOUSING: ("#7A8694", 0.35),
}

# Color map for all 10 ParticleSpecies
SPECIES_COLORS: dict[ParticleSpecies, str] = {
    ParticleSpecies.PE: "#1F77B4",
    ParticleSpecies.BSE: "#D62728",
    ParticleSpecies.SE1: "#2CA02C",
    ParticleSpecies.SE2: "#FF7F0E",
    ParticleSpecies.SE3: "#9467BD",
    ParticleSpecies.SE4: "#E377C2",
    ParticleSpecies.AUGER: "#BCBD22",
    ParticleSpecies.XRAY_CHAR: "#17BECF",
    ParticleSpecies.XRAY_BREM: "#008B8B",
    ParticleSpecies.ABSORBED: "#7F7F7F",
}

_FALLBACK_MESH_PALETTE: tuple[str, ...] = (
    "#5B6E82",
    "#8CC5E3",
    "#D47A3A",
    "#52A87A",
    "#8A6BB8",
    "#C5A13E",
    "#E6A9C5",
    "#4A4E54",
)

_QUANTITY_META: dict[str, tuple[str, str]] = {
    "potential_V": ("Potential (V)", "RdBu_r"),
    "E_mag_V_nm": ("|E| (V/nm)", "Viridis"),
    "E_z_V_nm": ("Ez (V/nm)", "RdBu_r"),
    "charge_density_e_nm3": ("Charge Density (e/nm^3)", "RdBu_r"),
    "B_mag_T": ("|B| (T)", "Viridis"),
}

FieldPlane = Literal["xy", "xz", "yz"]
FieldQuantity = Literal[
    "potential_V",
    "E_mag_V_nm",
    "E_z_V_nm",
    "charge_density_e_nm3",
    "B_mag_T",
]


def _resolve_node_role(node_or_volume: GeoNode | GeoVolume) -> VolumeRole:
    """Infer :class:`VolumeRole` from node/volume metadata, detector flag, or material."""
    if isinstance(node_or_volume, GeoNode):
        volume = node_or_volume.volume
        raw_role = node_or_volume.metadata.get("role", volume.metadata.get("role"))
    else:
        volume = node_or_volume
        raw_role = volume.metadata.get("role")

    if raw_role is not None:
        try:
            return VolumeRole(int(raw_role))
        except (ValueError, TypeError):
            pass

    medium = volume.medium
    if medium.material.category == MaterialCategory.VACUUM or medium.material.name.lower() == "vacuum":
        return VolumeRole.VACUUM
    if medium.is_sensitive_detector:
        return VolumeRole.DETECTOR
    return VolumeRole.SPECIMEN


def resolve_volume_style(node_or_volume: GeoNode | GeoVolume) -> tuple[str, float]:
    """Resolve ``(hex_color, opacity)`` for a :class:`GeoNode` or :class:`GeoVolume`."""
    volume = node_or_volume.volume if isinstance(node_or_volume, GeoNode) else node_or_volume
    mat = volume.medium.material
    role = _resolve_node_role(node_or_volume)

    # Case-insensitive lookup into MATERIAL_COLORS, then CATEGORY_COLORS
    color = MATERIAL_COLORS.get(mat.name)
    if color is None:
        lower_name = mat.name.lower()
        for k, v in MATERIAL_COLORS.items():
            if k.lower() == lower_name:
                color = v
                break
    if color is None:
        color = CATEGORY_COLORS.get(mat.category, "#7F8C8D")

    role_override, opacity = ROLE_STYLE.get(role, (None, 0.85))
    if role_override is not None:
        color = role_override
    return color, float(opacity)


def decimate_trajectory(points_nm: np.ndarray, max_points: int = 200) -> np.ndarray:
    """Deterministically decimate an ``(N, 3)`` trajectory to at most ``max_points`` vertices.

    Always preserves the start (index ``0``) and end (index ``N - 1``) points.
    """
    pts = np.asarray(points_nm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) trajectory array, got shape {pts.shape}")
    if max_points < 2:
        raise ValueError(f"max_points must be >= 2, got {max_points}")
    n_pts = pts.shape[0]
    if n_pts <= max_points:
        return pts.copy()

    raw_idx = np.round(np.linspace(0, n_pts - 1, max_points)).astype(np.int64)
    raw_idx[0] = 0
    raw_idx[-1] = n_pts - 1
    unique_idx = np.unique(raw_idx)
    return pts[unique_idx].copy()


def _infer_mesh_color(name: str, idx: int, color_map: Mapping[str, str] | None) -> str:
    if color_map is not None and name in color_map:
        return color_map[name]
    lower = name.lower()
    if "detector" in lower or "etd_scint" in lower or "inlens" in lower or "bse_seg" in lower:
        return ROLE_STYLE[VolumeRole.DETECTOR][0] or "#17BECF"
    if "pole" in lower:
        return ROLE_STYLE[VolumeRole.POLE_PIECE][0] or "#4A4E54"
    if "chamber" in lower:
        return ROLE_STYLE[VolumeRole.CHAMBER_WALL][0] or "#8C96A0"
    if "stage" in lower:
        return ROLE_STYLE[VolumeRole.STAGE][0] or "#9AA4B0"
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", lower) if tok}
    for mat_name, hex_color in sorted(
        MATERIAL_COLORS.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        mat_low = mat_name.lower()
        if len(mat_name) >= 2:
            if mat_low in lower:
                return hex_color
        elif mat_low in tokens:
            return hex_color
    return _FALLBACK_MESH_PALETTE[idx % len(_FALLBACK_MESH_PALETTE)]


def _is_vacuum_like_name(path: str) -> bool:
    leaf = path.rstrip("/").split("/")[-1].lower()
    return leaf == "world" or "vacuum" in leaf or "void" in leaf


def _extract_grid_field_data(
    field_source: Any,
    quantity: FieldQuantity,
) -> tuple[Grid3D, np.ndarray, np.ndarray | None] | None:
    """Return ``(grid, scalar_3d, vector_E_3d_or_None)`` for grid-backed field sources."""
    if isinstance(field_source, ChargingSolver):
        grid = field_source.grid
        phi = np.asarray(field_source.poisson_solver.potential_V, dtype=np.float64)
        e_vec: np.ndarray | None = None
        if quantity in ("E_mag_V_nm", "E_z_V_nm"):
            e_vec = np.asarray(field_source.poisson_solver.compute_electric_field(), dtype=np.float64)
        if quantity == "potential_V":
            return grid, phi, field_source.poisson_solver.compute_electric_field()
        if quantity == "E_mag_V_nm":
            assert e_vec is not None
            return grid, np.linalg.norm(e_vec, axis=-1), e_vec
        if quantity == "E_z_V_nm":
            assert e_vec is not None
            return grid, e_vec[..., 2], e_vec
        if quantity == "charge_density_e_nm3":
            rho = np.asarray(
                field_source.transport_model.net_charge_density_e_nm3(),
                dtype=np.float64,
            )
            return grid, rho, None
        raise ValueError(f"Quantity {quantity!r} is not supported for ChargingSolver")

    if isinstance(field_source, GridPotentialEField):
        phi = np.asarray(field_source.potential_V, dtype=np.float64)
        e_vec = np.asarray(field_source.E_grid_V_nm, dtype=np.float64)
        grid = Grid3D(
            origin_nm=tuple(float(v) for v in field_source.origin_nm),
            spacing_nm=tuple(float(v) for v in field_source.spacing_nm),
            shape=(int(phi.shape[0]), int(phi.shape[1]), int(phi.shape[2])),
        )
        if quantity == "potential_V":
            return grid, phi, e_vec
        if quantity == "E_mag_V_nm":
            return grid, np.linalg.norm(e_vec, axis=-1), e_vec
        if quantity == "E_z_V_nm":
            return grid, e_vec[..., 2], e_vec
        raise ValueError(f"Quantity {quantity!r} is not supported for GridPotentialEField")

    if isinstance(field_source, Mapping):
        if "potential_3d_V" not in field_source:
            raise ValueError(
                "charging_state mapping must contain 'potential_3d_V', "
                "'grid_origin_nm', and 'grid_spacing_nm'"
            )
        phi = np.asarray(field_source["potential_3d_V"], dtype=np.float64)
        origin = tuple(float(v) for v in field_source["grid_origin_nm"])
        spacing = tuple(float(v) for v in field_source["grid_spacing_nm"])
        grid = Grid3D(
            origin_nm=origin,
            spacing_nm=spacing,
            shape=(int(phi.shape[0]), int(phi.shape[1]), int(phi.shape[2])),
        )

        def _grad_e(arr: np.ndarray) -> np.ndarray:
            grads = []
            for axis, h in enumerate(spacing):
                if arr.shape[axis] > 1:
                    grads.append(-np.gradient(arr, float(h), axis=axis))
                else:
                    grads.append(np.zeros_like(arr))
            return np.stack(grads, axis=-1)

        if quantity == "potential_V":
            return grid, phi, _grad_e(phi)
        if quantity == "E_mag_V_nm":
            e_vec = _grad_e(phi)
            return grid, np.linalg.norm(e_vec, axis=-1), e_vec
        if quantity == "E_z_V_nm":
            e_vec = _grad_e(phi)
            return grid, e_vec[..., 2], e_vec
        if quantity == "charge_density_e_nm3":
            if "net_charge_density_e_nm3" not in field_source:
                raise ValueError("charging_state mapping has no 'net_charge_density_e_nm3'")
            rho = np.asarray(field_source["net_charge_density_e_nm3"], dtype=np.float64)
            return grid, rho, None
        raise ValueError(f"Quantity {quantity!r} is not supported for charging_state dict")

    if isinstance(field_source, tuple) and len(field_source) == 2 and isinstance(field_source[0], Grid3D):
        grid = field_source[0]
        arr = np.asarray(field_source[1], dtype=np.float64)
        if arr.ndim == 3 and arr.shape == grid.shape:
            return grid, arr, None
        if arr.ndim == 4 and arr.shape[:3] == grid.shape and arr.shape[3] == 3:
            if quantity == "E_z_V_nm":
                return grid, arr[..., 2], arr
            return grid, np.linalg.norm(arr, axis=-1), arr
        raise ValueError(
            f"Array shape {arr.shape} does not match Grid3D shape {grid.shape} (or {grid.shape + (3,)})"
        )

    return None


class Scene3DBuilder:
    """Fluent builder for interactive Plotly WebGL 3D SEM/EBI scenes."""

    def __init__(
        self,
        title: str = "VSEM_EB_SS 3D Scene",
        *,
        width: int | None = None,
        height: int = 650,
    ) -> None:
        self.title = title
        self.width = width
        self.height = height
        self._traces: list[Any] = []
        self._camera: dict[str, Any] = {
            "eye": {"x": 1.6, "y": 1.6, "z": 1.1},
            "up": {"x": 0.0, "y": 0.0, "z": 1.0},
        }
        self._bbox_min: np.ndarray | None = None
        self._bbox_max: np.ndarray | None = None

    def _update_bounds(self, points: np.ndarray) -> None:
        if points.size == 0:
            return
        finite = points[np.all(np.isfinite(points), axis=1)]
        if finite.size == 0:
            return
        pmin = finite.min(axis=0)
        pmax = finite.max(axis=0)
        if self._bbox_min is None or self._bbox_max is None:
            self._bbox_min = pmin.astype(np.float64)
            self._bbox_max = pmax.astype(np.float64)
        else:
            self._bbox_min = np.minimum(self._bbox_min, pmin)
            self._bbox_max = np.maximum(self._bbox_max, pmax)

    def add_geometry(
        self,
        manager: GeoManager,
        *,
        resolution: int = 24,
        show_vacuum: bool = False,
        show_world: bool = False,
        exclude_roles: Sequence[VolumeRole] = (),
        opacity_scale: float = 1.0,
    ) -> Scene3DBuilder:
        """Add all visible volumes from a :class:`GeoManager` to the 3D scene.

        Pairs ``manager.export_meshes(resolution=resolution)`` with
        ``manager.get_all_nodes()`` to resolve material, category, role, and
        sensitive-detector styling while hiding ``VACUUM`` and ``/World`` by default.
        """
        excluded = {VolumeRole(int(r)) for r in exclude_roles}
        meshes = manager.export_meshes(resolution=resolution)
        node_map = {n.physical_path: n for n in manager.get_all_nodes()}

        for path, mesh in meshes.items():
            node = node_map.get(path)
            if node is None:
                continue
            if node.parent is None and not show_world:
                continue

            mat = node.volume.medium.material
            role = _resolve_node_role(node)
            is_vac = mat.category == MaterialCategory.VACUUM or role == VolumeRole.VACUUM
            if is_vac and not show_vacuum:
                continue
            if role in excluded:
                continue

            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if verts.size == 0 or faces.size == 0:
                continue

            self._update_bounds(verts)
            color, base_opacity = resolve_volume_style(node)
            opacity = float(np.clip(base_opacity * opacity_scale, 0.02, 1.0))
            display_name = path.lstrip("/") or "World"
            det_tag = (
                f"<br>Detector ID: {node.volume.medium.detector_id}"
                if node.volume.medium.is_sensitive_detector
                else ""
            )

            self._traces.append(
                go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    name=display_name,
                    color=color,
                    opacity=opacity,
                    flatshading=True,
                    showlegend=True,
                    lighting={"ambient": 0.65, "diffuse": 0.75, "specular": 0.25},
                    hovertemplate=(
                        f"<b>{display_name}</b>"
                        f"<br>Material: {mat.name} ({mat.category.value})"
                        f"<br>Role: {role.name}{det_tag}"
                        "<br>x=%{x:.1f} nm, y=%{y:.1f} nm, z=%{z:.1f} nm<extra></extra>"
                    ),
                )
            )
        return self

    def add_meshes(
        self,
        meshes: Mapping[str, trimesh.Trimesh],
        *,
        hide_vacuum_names: bool = True,
        opacity: float = 0.85,
        color_map: Mapping[str, str] | None = None,
    ) -> Scene3DBuilder:
        """Add pre-exported ``{name: trimesh.Trimesh}`` meshes directly to the 3D scene."""
        for idx, (path, mesh) in enumerate(meshes.items()):
            if hide_vacuum_names and _is_vacuum_like_name(path):
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if verts.size == 0 or faces.size == 0:
                continue

            self._update_bounds(verts)
            color = _infer_mesh_color(path, idx, color_map)
            display_name = path.lstrip("/") or f"mesh_{idx}"
            self._traces.append(
                go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    name=display_name,
                    color=color,
                    opacity=float(np.clip(opacity, 0.02, 1.0)),
                    flatshading=True,
                    showlegend=True,
                    lighting={"ambient": 0.65, "diffuse": 0.75, "specular": 0.25},
                    hovertemplate=(
                        f"<b>{display_name}</b>"
                        "<br>x=%{x:.1f} nm, y=%{y:.1f} nm, z=%{z:.1f} nm<extra></extra>"
                    ),
                )
            )
        return self

    def add_tracks(
        self,
        tracks: Sequence[SimTrack],
        *,
        max_tracks: int = 200,
        max_points_per_track: int = 200,
        species_filter: Sequence[ParticleSpecies] | None = None,
        line_width: float = 2.5,
        show_endpoints: bool = False,
    ) -> Scene3DBuilder:
        """Add color-coded 3D particle trajectories grouped by :class:`ParticleSpecies`.

        Applies deterministic stratified LOD selection when ``len(valid_tracks) > max_tracks``
        so minority particle species (e.g., BSE, SE1, Auger) remain visible, and decimates
        each polyline via :func:`decimate_trajectory`.
        """
        if max_tracks <= 0:
            return self

        allowed_species = set(species_filter) if species_filter is not None else None
        grouped: dict[ParticleSpecies, list[SimTrack]] = defaultdict(list)
        for trk in tracks:
            if allowed_species is not None and trk.species not in allowed_species:
                continue
            if trk.traj_pos_nm is None:
                continue
            pts = np.asarray(trk.traj_pos_nm, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
                continue
            grouped[ParticleSpecies(int(trk.species))].append(trk)

        if not grouped:
            return self

        total_valid = sum(len(v) for v in grouped.values())
        selected_by_species: dict[ParticleSpecies, list[SimTrack]] = {}

        if total_valid <= max_tracks:
            selected_by_species = dict(grouped)
        else:
            # Stratified proportional allocation guaranteeing >=1 track per species if budget allows
            species_order = sorted(grouped.keys(), key=lambda s: int(s))
            quotas: dict[ParticleSpecies, int] = {}
            if max_tracks >= len(species_order):
                for sp in species_order:
                    quotas[sp] = 1
                remaining = max_tracks - len(species_order)
                surplus_total = sum(max(0, len(grouped[sp]) - 1) for sp in species_order)
                if remaining > 0 and surplus_total > 0:
                    for sp in species_order:
                        avail = max(0, len(grouped[sp]) - 1)
                        add = min(avail, int(np.floor(remaining * (avail / surplus_total))))
                        quotas[sp] += add
                    leftover = max_tracks - sum(quotas.values())
                    for sp in sorted(species_order, key=lambda s: len(grouped[s]) - quotas[s], reverse=True):
                        if leftover <= 0:
                            break
                        if quotas[sp] < len(grouped[sp]):
                            quotas[sp] += 1
                            leftover -= 1
            else:
                for sp in species_order[:max_tracks]:
                    quotas[sp] = 1

            for sp, quota in quotas.items():
                sp_tracks = grouped[sp]
                if quota >= len(sp_tracks):
                    selected_by_species[sp] = sp_tracks
                else:
                    idx = np.linspace(0, len(sp_tracks) - 1, quota, dtype=np.int64)
                    selected_by_species[sp] = [sp_tracks[int(i)] for i in np.unique(idx)]

        for sp in sorted(selected_by_species.keys(), key=lambda s: int(s)):
            sp_tracks = selected_by_species[sp]
            if not sp_tracks:
                continue
            xs: list[float] = []
            ys: list[float] = []
            zs: list[float] = []
            end_pts: list[np.ndarray] = []

            for trk in sp_tracks:
                assert trk.traj_pos_nm is not None
                pts = decimate_trajectory(trk.traj_pos_nm, max_points=max_points_per_track)
                self._update_bounds(pts)
                xs.extend(pts[:, 0].tolist())
                ys.extend(pts[:, 1].tolist())
                zs.extend(pts[:, 2].tolist())
                xs.append(float("nan"))
                ys.append(float("nan"))
                zs.append(float("nan"))
                if show_endpoints:
                    end_pts.append(pts[-1])

            color = SPECIES_COLORS.get(sp, "#333333")
            label = f"{sp.name} ({len(sp_tracks)}/{len(grouped[sp])})"
            self._traces.append(
                go.Scatter3d(
                    x=xs,
                    y=ys,
                    z=zs,
                    mode="lines",
                    name=label,
                    line={"color": color, "width": float(line_width)},
                    legendgroup=f"species_{sp.name}",
                    hovertemplate=(
                        f"<b>{sp.name}</b>"
                        "<br>x=%{x:.1f} nm, y=%{y:.1f} nm, z=%{z:.1f} nm<extra></extra>"
                    ),
                )
            )
            if show_endpoints and end_pts:
                ep = np.vstack(end_pts)
                self._traces.append(
                    go.Scatter3d(
                        x=ep[:, 0],
                        y=ep[:, 1],
                        z=ep[:, 2],
                        mode="markers",
                        name=f"{sp.name} endpoints",
                        marker={"color": color, "size": 3.5, "symbol": "circle"},
                        legendgroup=f"species_{sp.name}",
                        showlegend=False,
                    )
                )

        return self

    def add_vertices(
        self,
        vertices: Sequence[SimVertex],
        *,
        max_vertices: int = 1000,
        marker_size: float = 3.0,
    ) -> Scene3DBuilder:
        """Add scattering/interaction vertices as a 3D scatter overlay with LOD downsampling."""
        if not vertices or max_vertices <= 0:
            return self
        n = len(vertices)
        if n > max_vertices:
            idx = np.unique(np.linspace(0, n - 1, max_vertices, dtype=np.int64))
            sampled = [vertices[int(i)] for i in idx]
        else:
            sampled = list(vertices)

        pts = np.vstack([np.asarray(v.pos_nm, dtype=np.float64) for v in sampled])
        self._update_bounds(pts)
        labels = [f"{v.process_type.name} (dE={v.energy_loss_eV:.1f} eV)" for v in sampled]
        self._traces.append(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                name=f"Vertices ({len(sampled)}/{n})",
                text=labels,
                marker={"size": float(marker_size), "color": "#2C3E50", "opacity": 0.6},
                hovertemplate="%{text}<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f} nm<extra></extra>",
            )
        )
        return self

    def add_field_slice(
        self,
        field_source: (
            ChargingSolver
            | GridPotentialEField
            | CompositeEMField
            | EMFieldComponent
            | Mapping[str, Any]
            | tuple[Grid3D, np.ndarray]
        ),
        *,
        plane: FieldPlane = "xz",
        position_nm: float | None = None,
        quantity: FieldQuantity = "potential_V",
        bounds_nm: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        grid_resolution: int = 24,
        opacity: float = 0.65,
        colorscale: str | None = None,
        show_vectors: bool = False,
        vector_stride: int = 3,
    ) -> Scene3DBuilder:
        """Add a 2D slice surface (and optional vector cone overlay) of an EM/charging field."""
        if plane not in ("xy", "xz", "yz"):
            raise ValueError(f"Unsupported slice plane {plane!r}; expected 'xy', 'xz', or 'yz'")
        if quantity not in _QUANTITY_META:
            raise ValueError(
                f"Unsupported field quantity {quantity!r}; expected one of {tuple(_QUANTITY_META)}"
            )

        cbar_title, default_cmap = _QUANTITY_META[quantity]
        cmap = colorscale or default_cmap

        grid_data = _extract_grid_field_data(field_source, quantity)
        vec_slice: np.ndarray | None = None

        if grid_data is not None:
            grid, scalar_3d, vec_3d = grid_data
            cx, cy, cz = grid.cell_centers()
            if plane == "xy":
                z_target = float(0.5 * (cz[0] + cz[-1])) if position_nm is None else float(position_nm)
                iz = int(np.argmin(np.abs(cz - z_target)))
                X, Y = np.meshgrid(cx, cy, indexing="ij")
                Z = np.full_like(X, cz[iz])
                C = scalar_3d[:, :, iz]
                if vec_3d is not None:
                    vec_slice = vec_3d[:, :, iz, :]
                slice_label = f"{quantity} (z={cz[iz]:.1f} nm)"
            elif plane == "xz":
                y_target = float(0.5 * (cy[0] + cy[-1])) if position_nm is None else float(position_nm)
                iy = int(np.argmin(np.abs(cy - y_target)))
                X, Z = np.meshgrid(cx, cz, indexing="ij")
                Y = np.full_like(X, cy[iy])
                C = scalar_3d[:, iy, :]
                if vec_3d is not None:
                    vec_slice = vec_3d[:, iy, :, :]
                slice_label = f"{quantity} (y={cy[iy]:.1f} nm)"
            else:  # "yz"
                x_target = float(0.5 * (cx[0] + cx[-1])) if position_nm is None else float(position_nm)
                ix = int(np.argmin(np.abs(cx - x_target)))
                Y, Z = np.meshgrid(cy, cz, indexing="ij")
                X = np.full_like(Y, cx[ix])
                C = scalar_3d[ix, :, :]
                if vec_3d is not None:
                    vec_slice = vec_3d[ix, :, :, :]
                slice_label = f"{quantity} (x={cx[ix]:.1f} nm)"
        elif isinstance(field_source, (CompositeEMField, EMFieldComponent)):
            if bounds_nm is None:
                if self._bbox_min is not None and self._bbox_max is not None:
                    b = (
                        (float(self._bbox_min[0]), float(self._bbox_max[0])),
                        (float(self._bbox_min[1]), float(self._bbox_max[1])),
                        (float(self._bbox_min[2]), float(self._bbox_max[2])),
                    )
                else:
                    b = ((-100.0, 100.0), (-100.0, 100.0), (-100.0, 100.0))
            else:
                b = bounds_nm

            n_res = max(2, int(grid_resolution))
            xs = np.linspace(b[0][0], b[0][1], n_res)
            ys = np.linspace(b[1][0], b[1][1], n_res)
            zs = np.linspace(b[2][0], b[2][1], n_res)

            if plane == "xy":
                z0 = 0.5 * (b[2][0] + b[2][1]) if position_nm is None else float(position_nm)
                X, Y = np.meshgrid(xs, ys, indexing="ij")
                Z = np.full_like(X, z0)
                slice_label = f"{quantity} (z={z0:.1f} nm)"
            elif plane == "xz":
                y0 = 0.5 * (b[1][0] + b[1][1]) if position_nm is None else float(position_nm)
                X, Z = np.meshgrid(xs, zs, indexing="ij")
                Y = np.full_like(X, y0)
                slice_label = f"{quantity} (y={y0:.1f} nm)"
            else:
                x0 = 0.5 * (b[0][0] + b[0][1]) if position_nm is None else float(position_nm)
                Y, Z = np.meshgrid(ys, zs, indexing="ij")
                X = np.full_like(Y, x0)
                slice_label = f"{quantity} (x={x0:.1f} nm)"

            pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
            E_arr, B_arr = field_source.evaluate_batch(pts, 0.0)
            E_grid = E_arr.reshape(X.shape + (3,))
            B_grid = B_arr.reshape(X.shape + (3,))
            if quantity == "E_mag_V_nm":
                C = np.linalg.norm(E_grid, axis=-1)
                vec_slice = E_grid
            elif quantity == "E_z_V_nm":
                C = E_grid[..., 2]
                vec_slice = E_grid
            elif quantity == "B_mag_T":
                C = np.linalg.norm(B_grid, axis=-1)
                vec_slice = B_grid
            elif quantity == "potential_V":
                # Check if CompositeEMField wraps a GridPotentialEField
                grid_comp = (
                    next(
                        (c for c in field_source.components if isinstance(c, GridPotentialEField)),
                        None,
                    )
                    if isinstance(field_source, CompositeEMField)
                    else None
                )
                if grid_comp is not None:
                    C = np.array(
                        [grid_comp.evaluate_potential(p) for p in pts],
                        dtype=np.float64,
                    ).reshape(X.shape)
                    vec_slice = E_grid
                else:
                    raise ValueError(
                        "Analytic EMField does not expose a scalar potential_V directly; "
                        "use quantity='E_mag_V_nm', 'E_z_V_nm', or 'B_mag_T'"
                    )
            else:
                raise ValueError(
                    f"Quantity {quantity!r} is not supported for {type(field_source).__name__}"
                )
        else:
            raise TypeError(
                f"Unsupported field_source type {type(field_source).__name__}; expected "
                "ChargingSolver, GridPotentialEField, CompositeEMField, EMFieldComponent, "
                "charging_state dict, or (Grid3D, ndarray)"
            )

        self._traces.append(
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                surfacecolor=C,
                colorscale=cmap,
                opacity=float(np.clip(opacity, 0.05, 1.0)),
                name=slice_label,
                showlegend=True,
                colorbar={"title": cbar_title, "len": 0.65},
                hovertemplate=(
                    f"<b>{slice_label}</b>"
                    "<br>x=%{x:.1f} nm, y=%{y:.1f} nm, z=%{z:.1f} nm"
                    "<br>val=%{surfacecolor:.4g}<extra></extra>"
                ),
            )
        )

        if show_vectors and vec_slice is not None:
            stride = max(1, int(vector_stride))
            sx = X[::stride, ::stride].ravel()
            sy = Y[::stride, ::stride].ravel()
            sz = Z[::stride, ::stride].ravel()
            su = vec_slice[::stride, ::stride, 0].ravel()
            sv = vec_slice[::stride, ::stride, 1].ravel()
            sw = vec_slice[::stride, ::stride, 2].ravel()
            mags = np.sqrt(su * su + sv * sv + sw * sw)
            if np.any(mags > 0.0):
                self._traces.append(
                    go.Cone(
                        x=sx,
                        y=sy,
                        z=sz,
                        u=su,
                        v=sv,
                        w=sw,
                        sizemode="scaled",
                        sizeref=0.4,
                        anchor="tail",
                        colorscale="Viridis",
                        showscale=False,
                        name=f"Field Vectors ({plane})",
                    )
                )

        return self

    def set_camera(
        self,
        eye: tuple[float, float, float] = (1.6, 1.6, 1.1),
        up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> Scene3DBuilder:
        """Configure the 3D scene camera viewpoint."""
        self._camera = {
            "eye": {"x": float(eye[0]), "y": float(eye[1]), "z": float(eye[2])},
            "up": {"x": float(up[0]), "y": float(up[1]), "z": float(up[2])},
        }
        return self

    def build(self) -> go.Figure:
        """Assemble and return the interactive Plotly :class:`go.Figure`."""
        layout_kwargs: dict[str, Any] = {
            "title": {"text": self.title},
            "height": int(self.height),
            "scene": {
                "xaxis_title": "X (nm)",
                "yaxis_title": "Y (nm)",
                "zaxis_title": "Z (nm)",
                "aspectmode": "data",
                "camera": self._camera,
            },
            "legend": {"itemsizing": "constant", "traceorder": "normal"},
            "margin": {"l": 10, "r": 10, "t": 45, "b": 10},
        }
        if self.width is not None:
            layout_kwargs["width"] = int(self.width)
        return go.Figure(data=list(self._traces), layout=layout_kwargs)

    def to_html(
        self,
        output_path: str | Path,
        *,
        include_plotlyjs: str | bool = "cdn",
        full_html: bool = True,
    ) -> Path:
        """Build and write the interactive 3D scene to an HTML file."""
        return render_scene_html(
            self.build(),
            output_path,
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
        )


def build_scene3d(
    geometry: GeoManager | Mapping[str, trimesh.Trimesh] | None = None,
    *,
    tracks: Sequence[SimTrack] | None = None,
    vertices: Sequence[SimVertex] | None = None,
    field_source: Any = None,
    potential_3d_V: np.ndarray | None = None,
    field_plane: FieldPlane = "xz",
    field_position_nm: float | None = None,
    field_quantity: FieldQuantity = "potential_V",
    show_vacuum: bool = False,
    show_world: bool = False,
    exclude_roles: Sequence[VolumeRole] = (),
    max_tracks: int = 200,
    max_points_per_track: int = 200,
    resolution: int = 24,
    title: str = "VSEM_EB_SS 3D Scene",
) -> go.Figure:
    """Convenience one-shot builder for a 3D Plotly SEM/EBI scene."""
    builder = Scene3DBuilder(title=title)
    if isinstance(geometry, GeoManager):
        builder.add_geometry(
            geometry,
            resolution=resolution,
            show_vacuum=show_vacuum,
            show_world=show_world,
            exclude_roles=exclude_roles,
        )
    elif isinstance(geometry, Mapping):
        builder.add_meshes(geometry, hide_vacuum_names=not show_vacuum)
    elif geometry is not None:
        raise TypeError(
            f"geometry must be GeoManager, Mapping[str, Trimesh], or None; got {type(geometry).__name__}"
        )

    if tracks is not None:
        builder.add_tracks(
            tracks,
            max_tracks=max_tracks,
            max_points_per_track=max_points_per_track,
        )
    if vertices is not None:
        builder.add_vertices(vertices)
    if field_source is not None:
        builder.add_field_slice(
            field_source,
            plane=field_plane,
            position_nm=field_position_nm,
            quantity=field_quantity,
        )
    elif potential_3d_V is not None:
        arr = np.asarray(potential_3d_V, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"potential_3d_V must be a 3D array, got shape {arr.shape}")
        bmin = (
            builder._bbox_min
            if builder._bbox_min is not None
            else np.array([-100.0, -100.0, -100.0], dtype=np.float64)
        )
        bmax = (
            builder._bbox_max
            if builder._bbox_max is not None
            else np.array([100.0, 100.0, 100.0], dtype=np.float64)
        )
        span = np.maximum(bmax - bmin, 1.0)
        shp = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        sp = tuple(float(span[i] / max(shp[i], 1)) for i in range(3))
        orig = tuple(float(bmin[i] + 0.5 * sp[i]) for i in range(3))
        grid = Grid3D(origin_nm=orig, spacing_nm=sp, shape=shp)
        builder.add_field_slice(
            (grid, arr),
            plane=field_plane,
            position_nm=field_position_nm,
            quantity="potential_V",
        )
    return builder.build()


def render_scene_html(
    scene: go.Figure | Scene3DBuilder,
    output_path: str | Path,
    *,
    include_plotlyjs: str | bool = "cdn",
    full_html: bool = True,
) -> Path:
    """Write a Plotly 3D scene (:class:`go.Figure` or :class:`Scene3DBuilder`) to HTML."""
    fig = scene.build() if isinstance(scene, Scene3DBuilder) else scene
    if not isinstance(fig, go.Figure):
        raise TypeError(f"Expected go.Figure or Scene3DBuilder, got {type(scene).__name__}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs=include_plotlyjs, full_html=full_html)
    return out


build_3d_scene = build_scene3d
export_scene_html = render_scene_html


__all__ = [
    "CATEGORY_COLORS",
    "MATERIAL_COLORS",
    "ROLE_STYLE",
    "SPECIES_COLORS",
    "Scene3DBuilder",
    "build_3d_scene",
    "build_scene3d",
    "decimate_trajectory",
    "export_scene_html",
    "render_scene_html",
    "resolve_volume_style",
]
