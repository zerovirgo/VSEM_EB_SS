"""ROOT TGeo-inspired hierarchical volume tree, 4x4 placements, and geometry manager."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh
from numpy.typing import ArrayLike

from vsem_eb_ss.geometry.shapes import (
    Box,
    Cone,
    GeoShape,
    Tube,
    _as_transform4x4,
    _as_vec3,
)
from vsem_eb_ss.materials import (
    GeoMaterial,
    GeoMedium,
)
from vsem_eb_ss.materials import (
    get_material as _global_get_material,
)

if TYPE_CHECKING:
    from vsem_eb_ss.geometry.navigator import CompiledGeometry


# ---------------------------------------------------------------------------
# 4x4 Rigid / Affine Transform Helpers (column-vector convention: p' = T @ p)
# ---------------------------------------------------------------------------


def identity_matrix() -> np.ndarray:
    """Return a 4x4 float64 identity transform."""
    return np.eye(4, dtype=np.float64)


def translation_matrix(tx: float, ty: float, tz: float) -> np.ndarray:
    """Return a 4x4 translation matrix in nm."""
    mat = np.eye(4, dtype=np.float64)
    mat[0, 3] = float(tx)
    mat[1, 3] = float(ty)
    mat[2, 3] = float(tz)
    return mat


def rotation_x_matrix(angle_deg: float) -> np.ndarray:
    """Return a 4x4 rotation matrix about the X-axis by ``angle_deg`` degrees."""
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    mat = np.eye(4, dtype=np.float64)
    mat[1, 1] = c
    mat[1, 2] = -s
    mat[2, 1] = s
    mat[2, 2] = c
    return mat


def rotation_y_matrix(angle_deg: float) -> np.ndarray:
    """Return a 4x4 rotation matrix about the Y-axis by ``angle_deg`` degrees."""
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = c
    mat[0, 2] = s
    mat[2, 0] = -s
    mat[2, 2] = c
    return mat


def rotation_z_matrix(angle_deg: float) -> np.ndarray:
    """Return a 4x4 rotation matrix about the Z-axis by ``angle_deg`` degrees."""
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = c
    mat[0, 1] = -s
    mat[1, 0] = s
    mat[1, 1] = c
    return mat


def compose_transform(
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Compose a 4x4 rigid transform ``T(translation) @ Rz(rz) @ Ry(ry) @ Rx(rx)``."""
    rx, ry, rz = rotation_deg
    tx, ty, tz = translation
    rot = rotation_z_matrix(rz) @ rotation_y_matrix(ry) @ rotation_x_matrix(rx)
    return translation_matrix(tx, ty, tz) @ rot


# ---------------------------------------------------------------------------
# Overlap Diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OverlapRecord:
    """Diagnostic record describing a sibling overlap or daughter extrusion."""

    overlap_type: str  # "sibling_overlap" | "daughter_extrusion"
    node_a_path: str
    node_b_path: str
    max_penetration_nm: float
    sample_point_nm: np.ndarray
    message: str


class OverlapError(ValueError):
    """Raised when ``GeoManager.check_overlaps(raise_on_overlap=True)`` finds overlaps."""

    def __init__(self, overlaps: list[OverlapRecord]) -> None:
        self.overlaps = list(overlaps)
        summary = "; ".join(o.message for o in self.overlaps[:5])
        if len(self.overlaps) > 5:
            summary += f" (+{len(self.overlaps) - 5} more)"
        super().__init__(f"Detected {len(self.overlaps)} geometry overlap(s): {summary}")


# ---------------------------------------------------------------------------
# GeoNode & GeoVolume
# ---------------------------------------------------------------------------


class GeoNode:
    """Positioned instance of a logical ``GeoVolume`` in the physical hierarchy."""

    def __init__(
        self,
        volume: GeoVolume,
        copy_id: int = 0,
        transform_4x4: ArrayLike | None = None,
        parent: GeoNode | None = None,
        name: str | None = None,
        node_id: int = -1,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.volume = volume
        self.copy_id = int(copy_id)
        self.transform_4x4 = _as_transform4x4(transform_4x4)
        self.parent = parent
        self.name = name if name is not None else f"{volume.name}_{self.copy_id}"
        self.node_id = int(node_id)
        self.children: list[GeoNode] = []
        self.metadata: dict[str, Any] = dict(volume.metadata)
        if metadata:
            self.metadata.update(metadata)

        if parent is None:
            self.physical_path = f"/{volume.name}"
            self.local_to_world = self.transform_4x4.copy()
        else:
            self.physical_path = f"{parent.physical_path}/{self.name}"
            self.local_to_world = parent.local_to_world @ self.transform_4x4

        self.world_to_local = np.linalg.inv(self.local_to_world)
        self.normal_to_world = self.world_to_local[:3, :3].T.copy()

    def local_to_world_point(self, point_local: ArrayLike) -> np.ndarray:
        p = _as_vec3(point_local, "point_local")
        return self.local_to_world[:3, :3] @ p + self.local_to_world[:3, 3]

    def world_to_local_point(self, point_world: ArrayLike) -> np.ndarray:
        p = _as_vec3(point_world, "point_world")
        return self.world_to_local[:3, :3] @ p + self.world_to_local[:3, 3]

    def local_to_world_dir(self, dir_local: ArrayLike) -> np.ndarray:
        d = _as_vec3(dir_local, "dir_local")
        out = self.local_to_world[:3, :3] @ d
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1.0e-15 else out

    def world_to_local_dir(self, dir_world: ArrayLike) -> np.ndarray:
        d = _as_vec3(dir_world, "dir_world")
        out = self.world_to_local[:3, :3] @ d
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1.0e-15 else out

    def local_to_world_normal(self, normal_local: ArrayLike) -> np.ndarray:
        n = _as_vec3(normal_local, "normal_local")
        out = self.normal_to_world @ n
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1.0e-15 else out

    def world_bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        bmin, bmax = self.volume.shape.bounding_box()
        corners = np.array(
            [
                [x, y, z]
                for x in (bmin[0], bmax[0])
                for y in (bmin[1], bmax[1])
                for z in (bmin[2], bmax[2])
            ],
            dtype=np.float64,
        )
        world_corners = (corners @ self.local_to_world[:3, :3].T) + self.local_to_world[:3, 3]
        return (np.min(world_corners, axis=0), np.max(world_corners, axis=0))

    def contains_world(self, point_world: ArrayLike) -> bool:
        return self.volume.shape.contains(self.world_to_local_point(point_world))

    def iter_nodes(self) -> Iterator[GeoNode]:
        yield self
        for child in self.children:
            yield from child.iter_nodes()

    def __repr__(self) -> str:
        return f"GeoNode(id={self.node_id}, path={self.physical_path!r}, medium={self.volume.medium.name!r})"


class GeoVolume:
    """Logical ROOT TGeo-inspired volume combining a ``GeoShape`` and ``GeoMedium``."""

    def __init__(
        self,
        name: str,
        shape: GeoShape,
        medium: GeoMedium,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("GeoVolume name must be a non-empty string")
        if not isinstance(shape, GeoShape):
            raise TypeError(f"shape must be a GeoShape, got {type(shape).__name__}")
        if not isinstance(medium, GeoMedium):
            raise TypeError(f"medium must be a GeoMedium, got {type(medium).__name__}")

        self.name = name
        self.shape = shape
        self.medium = medium
        self.daughters: list[GeoNode] = []
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

    def _contains_volume_in_subtree(self, target: GeoVolume) -> bool:
        if self is target:
            return True
        stack = [d.volume for d in self.daughters]
        visited: set[int] = set()
        while stack:
            vol = stack.pop()
            if vol is target:
                return True
            vid = id(vol)
            if vid in visited:
                continue
            visited.add(vid)
            for d in vol.daughters:
                stack.append(d.volume)
        return False

    def add_node(
        self,
        daughter_volume: GeoVolume,
        copy_id: int = 0,
        transform_4x4: ArrayLike | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        copy_number: int | None = None,
        translation: tuple[float, float, float] | None = None,
        rotation_deg: tuple[float, float, float] | None = None,
    ) -> GeoNode:
        """Attach ``daughter_volume`` inside ``self`` with immediate cycle protection."""
        if not isinstance(daughter_volume, GeoVolume):
            raise TypeError(
                f"daughter_volume must be a GeoVolume, got {type(daughter_volume).__name__}"
            )
        if daughter_volume is self or daughter_volume._contains_volume_in_subtree(self):
            raise ValueError(
                f"Cyclic volume hierarchy detected: cannot add '{daughter_volume.name}' "
                f"as daughter of '{self.name}'"
            )

        cid = int(copy_number) if copy_number is not None else int(copy_id)
        for existing in self.daughters:
            if existing.volume.name == daughter_volume.name and existing.copy_id == cid:
                raise ValueError(
                    f"Duplicate daughter placement ({daughter_volume.name!r}, copy_id={cid}) "
                    f"in volume {self.name!r}"
                )

        if transform_4x4 is None and (translation is not None or rotation_deg is not None):
            transform_4x4 = compose_transform(
                translation=translation if translation is not None else (0.0, 0.0, 0.0),
                rotation_deg=rotation_deg if rotation_deg is not None else (0.0, 0.0, 0.0),
            )

        node = GeoNode(
            volume=daughter_volume,
            copy_id=cid,
            transform_4x4=transform_4x4,
            parent=None,
            name=name,
            node_id=-1,
            metadata=metadata,
        )
        self.daughters.append(node)
        return node

    def divide(
        self,
        axis_or_name: str | int | None = None,
        n_divisions: int | None = None,
        name_prefix: str | None = None,
        medium: GeoMedium | None = None,
        *,
        axis: str | int | None = None,
    ) -> list[GeoNode]:
        """Subdivide ``self`` along ``axis`` into ``n_divisions`` contiguous daughter nodes.

        Supports both ``divide(axis, n_divisions, name_prefix=..., medium=...)`` and
        ROOT-style ``divide(name_prefix, axis=..., n_divisions=...)``.
        """
        axis_map: dict[str | int, str] = {
            0: "x",
            1: "y",
            2: "z",
            "x": "x",
            "y": "y",
            "z": "z",
            "X": "x",
            "Y": "y",
            "Z": "z",
            "phi": "phi",
            "PHI": "phi",
        }
        resolved_name_prefix = name_prefix
        resolved_axis: str | int | None
        resolved_n = n_divisions

        if axis is not None:
            resolved_axis = axis
            if isinstance(axis_or_name, str) and resolved_name_prefix is None:
                resolved_name_prefix = axis_or_name
        elif (
            isinstance(axis_or_name, str)
            and axis_or_name not in axis_map
            and n_divisions in axis_map
            and isinstance(name_prefix, int)
        ):
            resolved_name_prefix = axis_or_name
            resolved_axis = n_divisions
            resolved_n = name_prefix
        else:
            resolved_axis = axis_or_name

        if resolved_n is None:
            raise TypeError("divide() requires 'n_divisions'")
        n = int(resolved_n)
        if n < 1:
            raise ValueError(f"n_divisions must be >= 1, got {n}")

        if resolved_axis not in axis_map:
            raise ValueError(
                f"Unsupported divide axis {resolved_axis!r}; expected x/y/z/0/1/2/phi"
            )
        ax = axis_map[resolved_axis]
        med = medium if medium is not None else self.medium
        prefix = resolved_name_prefix if resolved_name_prefix is not None else f"{self.name}_{ax}"

        nodes: list[GeoNode] = []
        if isinstance(self.shape, Box) and ax in ("x", "y", "z"):
            lx, ly, lz = self.shape.lx, self.shape.ly, self.shape.lz
            if ax == "x":
                step = lx / n
                for i in range(n):
                    cx = -0.5 * lx + (i + 0.5) * step
                    vol = GeoVolume(f"{prefix}_{i}", Box(step, ly, lz), med, dict(self.metadata))
                    nodes.append(self.add_node(vol, copy_id=i, transform_4x4=translation_matrix(cx, 0.0, 0.0)))
            elif ax == "y":
                step = ly / n
                for i in range(n):
                    cy = -0.5 * ly + (i + 0.5) * step
                    vol = GeoVolume(f"{prefix}_{i}", Box(lx, step, lz), med, dict(self.metadata))
                    nodes.append(self.add_node(vol, copy_id=i, transform_4x4=translation_matrix(0.0, cy, 0.0)))
            else:
                step = lz / n
                for i in range(n):
                    cz = -0.5 * lz + (i + 0.5) * step
                    vol = GeoVolume(f"{prefix}_{i}", Box(lx, ly, step), med, dict(self.metadata))
                    nodes.append(self.add_node(vol, copy_id=i, transform_4x4=translation_matrix(0.0, 0.0, cz)))
            return nodes

        if isinstance(self.shape, Tube) and ax == "z":
            step = self.shape.dz / n
            for i in range(n):
                cz = -self.shape.hz + (i + 0.5) * step
                sub = Tube(
                    r_max=self.shape.r_max,
                    dz=step,
                    r_min=self.shape.r_min,
                    phi_min_deg=self.shape.phi_min_deg,
                    phi_max_deg=self.shape.phi_max_deg,
                )
                vol = GeoVolume(f"{prefix}_{i}", sub, med, dict(self.metadata))
                nodes.append(self.add_node(vol, copy_id=i, transform_4x4=translation_matrix(0.0, 0.0, cz)))
            return nodes

        if isinstance(self.shape, Tube) and ax == "phi":
            dphi = (self.shape.phi_max_deg - self.shape.phi_min_deg) / n
            for i in range(n):
                p0 = self.shape.phi_min_deg + i * dphi
                p1 = p0 + dphi
                sub = Tube(
                    r_max=self.shape.r_max,
                    dz=self.shape.dz,
                    r_min=self.shape.r_min,
                    phi_min_deg=p0,
                    phi_max_deg=p1,
                )
                meta = dict(self.metadata)
                meta["segment_id"] = i
                vol = GeoVolume(f"{prefix}_{i}", sub, med, meta)
                nodes.append(self.add_node(vol, copy_id=i, transform_4x4=identity_matrix(), metadata={"segment_id": i}))
            return nodes

        if isinstance(self.shape, Cone) and ax == "z":
            step = self.shape.dz / n
            for i in range(n):
                f0 = i / n
                f1 = (i + 1) / n
                cz = -self.shape.hz + (i + 0.5) * step
                sub = Cone(
                    r_bot=self.shape.r_bot + f0 * (self.shape.r_top - self.shape.r_bot),
                    r_top=self.shape.r_bot + f1 * (self.shape.r_top - self.shape.r_bot),
                    dz=step,
                    r_in_bot=self.shape.r_in_bot + f0 * (self.shape.r_in_top - self.shape.r_in_bot),
                    r_in_top=self.shape.r_in_bot + f1 * (self.shape.r_in_top - self.shape.r_in_bot),
                    phi_min_deg=self.shape.phi_min_deg,
                    phi_max_deg=self.shape.phi_max_deg,
                )
                vol = GeoVolume(f"{prefix}_{i}", sub, med, dict(self.metadata))
                nodes.append(self.add_node(vol, copy_id=i, transform_4x4=translation_matrix(0.0, 0.0, cz)))
            return nodes

        raise ValueError(
            f"divide() is not supported for shape {type(self.shape).__name__} along axis {ax!r}"
        )

    def __repr__(self) -> str:
        return (
            f"GeoVolume(name={self.name!r}, shape={type(self.shape).__name__}, "
            f"medium={self.medium.name!r}, daughters={len(self.daughters)})"
        )


# ---------------------------------------------------------------------------
# Overlap Sampling Helpers
# ---------------------------------------------------------------------------


def _sample_shape_points_local(
    shape: GeoShape,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return representative boundary + interior sample points in ``shape``'s local frame."""
    mesh = shape.to_trimesh(resolution=24)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    pts_list: list[np.ndarray] = []

    if len(verts) > 0:
        cand_v = verts if len(verts) <= 128 else verts[:: max(1, len(verts) // 128)]
        valid_v = [p for p in cand_v if shape.contains(p)]
        if valid_v:
            pts_list.append(np.asarray(valid_v, dtype=np.float64))

    if len(faces) > 0:
        centroids = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
        cand_c = centroids if len(centroids) <= 128 else centroids[:: max(1, len(centroids) // 128)]
        valid_c = [p for p in cand_c if shape.contains(p)]
        if valid_c:
            pts_list.append(np.asarray(valid_c, dtype=np.float64))

    bmin, bmax = shape.bounding_box()
    center = 0.5 * (bmin + bmax)
    if shape.contains(center):
        pts_list.append(center[None, :])

    # Deterministic interior jitter samples inside bounding box
    if n_samples > 0:
        cand = rng.uniform(bmin, bmax, size=(n_samples, 3))
        inside = [p for p in cand if shape.contains(p)]
        if inside:
            pts_list.append(np.asarray(inside, dtype=np.float64))

    if not pts_list:
        return center[None, :]
    return np.vstack(pts_list)


def _node_bbox_in_parent(child: GeoNode) -> tuple[np.ndarray, np.ndarray]:
    bmin, bmax = child.volume.shape.bounding_box()
    corners = np.array(
        [
            [x, y, z]
            for x in (bmin[0], bmax[0])
            for y in (bmin[1], bmax[1])
            for z in (bmin[2], bmax[2])
        ],
        dtype=np.float64,
    )
    t = child.transform_4x4
    p_corners = (corners @ t[:3, :3].T) + t[:3, 3]
    return np.min(p_corners, axis=0), np.max(p_corners, axis=0)


# ---------------------------------------------------------------------------
# GeoManager
# ---------------------------------------------------------------------------


class _MediumRegistry(dict[int, GeoMedium]):
    """Dict mapping ``medium_id -> GeoMedium`` whose ``__iter__`` yields ``GeoMedium`` values."""

    def __iter__(self) -> Iterator[GeoMedium]:  # type: ignore[override]
        return iter(self.values())


class GeoManager:
    """ROOT ``TGeoManager``-inspired scene manager owning materials, media, and volume tree."""

    def __init__(self, name: str = "VSEMGeometry") -> None:
        self.name = str(name)
        self.top_volume: GeoVolume | None = None
        self.top_node: GeoNode | None = None
        self.materials: dict[str, GeoMaterial] = {}
        self.media: dict[int, GeoMedium] = _MediumRegistry()
        self._next_medium_id: int = 1

    def register_material(self, material: GeoMaterial) -> GeoMaterial:
        self.materials[material.name] = material
        return material

    def get_material(self, name: str) -> GeoMaterial:
        if name in self.materials:
            return self.materials[name]
        mat = _global_get_material(name)
        self.materials[mat.name] = mat
        return mat

    def register_medium(self, medium: GeoMedium) -> GeoMedium:
        self.register_material(medium.material)
        existing = self.media.get(medium.medium_id)
        if existing is not None and existing is not medium and getattr(medium, "_auto_medium_id", False):
            mid = self._next_medium_id
            while mid in self.media:
                mid += 1
            medium.medium_id = mid
        self.media[medium.medium_id] = medium
        if medium.medium_id >= self._next_medium_id:
            self._next_medium_id = medium.medium_id + 1
        return medium

    def create_medium(
        self,
        name: str,
        material: GeoMaterial | str,
        medium_id: int | None = None,
        **kwargs: Any,
    ) -> GeoMedium:
        mat = self.get_material(material) if isinstance(material, str) else material
        self.register_material(mat)
        if medium_id is None:
            if mat.name.lower() == "vacuum" and 0 not in self.media:
                mid = 0
            else:
                mid = self._next_medium_id
                while mid in self.media:
                    mid += 1
        else:
            mid = int(medium_id)
        medium = GeoMedium(medium_id=mid, name=name, material=mat, **kwargs)
        return self.register_medium(medium)

    def _validate_acyclic(self, root: GeoVolume) -> None:
        visiting: set[int] = set()
        visited: set[int] = set()

        def dfs(vol: GeoVolume) -> None:
            vid = id(vol)
            if vid in visiting:
                raise ValueError(f"Cyclic volume hierarchy detected involving volume {vol.name!r}")
            if vid in visited:
                return
            visiting.add(vid)
            for d in vol.daughters:
                dfs(d.volume)
            visiting.remove(vid)
            visited.add(vid)

        dfs(root)

    def set_top_volume(self, volume: GeoVolume) -> GeoNode:
        if not isinstance(volume, GeoVolume):
            raise TypeError(f"top_volume must be a GeoVolume, got {type(volume).__name__}")
        self._validate_acyclic(volume)
        self.top_volume = volume
        return self.rebuild_tree()

    def rebuild_tree(self) -> GeoNode:
        """Materialize the physical ``GeoNode`` tree from ``self.top_volume``."""
        if self.top_volume is None:
            raise ValueError("GeoManager has no top_volume set")
        self._validate_acyclic(self.top_volume)

        counter = 0

        def build_node(
            vol: GeoVolume,
            copy_id: int,
            transform_4x4: np.ndarray,
            parent: GeoNode | None,
            node_name: str | None,
            extra_meta: dict[str, Any] | None,
        ) -> GeoNode:
            nonlocal counter
            self.register_medium(vol.medium)
            nid = counter
            counter += 1
            node = GeoNode(
                volume=vol,
                copy_id=copy_id,
                transform_4x4=transform_4x4,
                parent=parent,
                name=node_name,
                node_id=nid,
                metadata=extra_meta,
            )
            for d in vol.daughters:
                child = build_node(
                    vol=d.volume,
                    copy_id=d.copy_id,
                    transform_4x4=d.transform_4x4,
                    parent=node,
                    node_name=d.name,
                    extra_meta=d.metadata,
                )
                node.children.append(child)
            return node

        self.top_node = build_node(
            vol=self.top_volume,
            copy_id=0,
            transform_4x4=identity_matrix(),
            parent=None,
            node_name=self.top_volume.name,
            extra_meta=None,
        )
        return self.top_node

    def close_geometry(self) -> GeoNode:
        """ROOT TGeoManager::CloseGeometry equivalent: rebuild tree and register all media."""
        return self.rebuild_tree()

    def get_all_nodes(self) -> list[GeoNode]:
        if self.top_volume is None:
            return []
        root = self.rebuild_tree()
        return list(root.iter_nodes())

    def find_node(self, physical_path: str) -> GeoNode | None:
        for node in self.get_all_nodes():
            if node.physical_path == physical_path:
                return node
        return None

    def check_overlaps(
        self,
        tolerance_nm: float = 1.0e-3,
        n_samples: int = 256,
        raise_on_overlap: bool = False,
        seed: int = 0,
    ) -> list[OverlapRecord]:
        """Check all physical nodes for daughter extrusions and sibling-sibling overlaps."""
        tol = float(tolerance_nm)
        if tol < 0.0:
            raise ValueError(f"tolerance_nm must be >= 0, got {tol}")
        if self.top_volume is None:
            raise ValueError("GeoManager has no top_volume set")

        nodes = self.get_all_nodes()
        rng = np.random.default_rng(seed)
        overlaps: list[OverlapRecord] = []

        # Cache local sample points per node_id
        local_samples: dict[int, np.ndarray] = {}

        def get_samples(node: GeoNode) -> np.ndarray:
            if node.node_id not in local_samples:
                local_samples[node.node_id] = _sample_shape_points_local(
                    node.volume.shape, n_samples=n_samples, rng=rng
                )
            return local_samples[node.node_id]

        for parent in nodes:
            if not parent.children:
                continue
            parent_shape = parent.volume.shape

            # 1. Daughter extrusion check
            for child in parent.children:
                pts_child = get_samples(child)
                t = child.transform_4x4
                pts_parent = (pts_child @ t[:3, :3].T) + t[:3, 3]

                max_ext = 0.0
                worst_pt_parent: np.ndarray | None = None
                for p in pts_parent:
                    if not parent_shape.contains(p):
                        ext = parent_shape.safety(p, inside=False)
                        if ext > max_ext:
                            max_ext = ext
                            worst_pt_parent = p
                if max_ext > tol and worst_pt_parent is not None:
                    pt_world = parent.local_to_world_point(worst_pt_parent)
                    overlaps.append(
                        OverlapRecord(
                            overlap_type="daughter_extrusion",
                            node_a_path=child.physical_path,
                            node_b_path=parent.physical_path,
                            max_penetration_nm=float(max_ext),
                            sample_point_nm=pt_world,
                            message=(
                                f"Daughter '{child.physical_path}' extrudes outside mother "
                                f"'{parent.physical_path}' by {max_ext:.4g} nm"
                            ),
                        )
                    )

            # 2. Sibling-sibling overlap check
            n_ch = len(parent.children)
            if n_ch < 2:
                continue
            child_bboxes = [_node_bbox_in_parent(c) for c in parent.children]
            child_inv_t = [np.linalg.inv(c.transform_4x4) for c in parent.children]

            for i in range(n_ch):
                ci = parent.children[i]
                bmin_i, bmax_i = child_bboxes[i]
                for j in range(i + 1, n_ch):
                    cj = parent.children[j]
                    bmin_j, bmax_j = child_bboxes[j]

                    # Broad-phase AABB overlap with -tol margin (allows flush touching faces)
                    if np.any(bmax_i <= bmin_j + tol) or np.any(bmax_j <= bmin_i + tol):
                        continue

                    max_pen = 0.0
                    worst_pt_world: np.ndarray | None = None

                    # Test samples of ci inside cj
                    pts_i_local = get_samples(ci)
                    pts_i_parent = (pts_i_local @ ci.transform_4x4[:3, :3].T) + ci.transform_4x4[:3, 3]
                    inv_j = child_inv_t[j]
                    pts_i_in_j = (pts_i_parent @ inv_j[:3, :3].T) + inv_j[:3, 3]
                    shape_j = cj.volume.shape
                    for idx_p, p_in_j in enumerate(pts_i_in_j):
                        if shape_j.contains(p_in_j):
                            pen = shape_j.safety(p_in_j, inside=True)
                            if pen > max_pen:
                                max_pen = pen
                                worst_pt_world = parent.local_to_world_point(pts_i_parent[idx_p])

                    # Symmetric: test samples of cj inside ci
                    pts_j_local = get_samples(cj)
                    pts_j_parent = (pts_j_local @ cj.transform_4x4[:3, :3].T) + cj.transform_4x4[:3, 3]
                    inv_i = child_inv_t[i]
                    pts_j_in_i = (pts_j_parent @ inv_i[:3, :3].T) + inv_i[:3, 3]
                    shape_i = ci.volume.shape
                    for idx_p, p_in_i in enumerate(pts_j_in_i):
                        if shape_i.contains(p_in_i):
                            pen = shape_i.safety(p_in_i, inside=True)
                            if pen > max_pen:
                                max_pen = pen
                                worst_pt_world = parent.local_to_world_point(pts_j_parent[idx_p])

                    # Overlap AABB center probe (catches interlocking boxes whose vertices lie outside)
                    ov_min = np.maximum(bmin_i, bmin_j)
                    ov_max = np.minimum(bmax_i, bmax_j)
                    ov_center = 0.5 * (ov_min + ov_max)
                    p_ci = inv_i[:3, :3] @ ov_center + inv_i[:3, 3]
                    p_cj = inv_j[:3, :3] @ ov_center + inv_j[:3, 3]
                    if shape_i.contains(p_ci) and shape_j.contains(p_cj):
                        pen = min(
                            shape_i.safety(p_ci, inside=True),
                            shape_j.safety(p_cj, inside=True),
                        )
                        if pen > max_pen:
                            max_pen = pen
                            worst_pt_world = parent.local_to_world_point(ov_center)

                    if max_pen > tol and worst_pt_world is not None:
                        overlaps.append(
                            OverlapRecord(
                                overlap_type="sibling_overlap",
                                node_a_path=ci.physical_path,
                                node_b_path=cj.physical_path,
                                max_penetration_nm=float(max_pen),
                                sample_point_nm=worst_pt_world,
                                message=(
                                    f"Siblings '{ci.physical_path}' and '{cj.physical_path}' "
                                    f"overlap by {max_pen:.4g} nm"
                                ),
                            )
                        )

        if raise_on_overlap and overlaps:
            raise OverlapError(overlaps)
        return overlaps

    def export_meshes(self, resolution: int = 32) -> dict[str, trimesh.Trimesh]:
        """Return ``{physical_path: world_transformed_trimesh}`` for every physical node."""
        if self.top_volume is None:
            raise ValueError("GeoManager has no top_volume set")
        meshes: dict[str, trimesh.Trimesh] = {}
        for node in self.get_all_nodes():
            mesh = node.volume.shape.to_trimesh(resolution=resolution).copy()
            if len(mesh.vertices) > 0:
                mesh.apply_transform(node.local_to_world)
            meshes[node.physical_path] = mesh
        return meshes

    def compile(
        self,
        resolution: int = 32,
        check_overlaps: bool = False,
        tolerance_nm: float = 1.0e-3,
        epsil_nm: float = 1.0e-4,
    ) -> CompiledGeometry:
        """Compile this geometry tree into a flat BVH-indexed ``CompiledGeometry``."""
        if self.top_volume is None:
            raise ValueError("GeoManager has no top_volume set")
        if check_overlaps:
            self.check_overlaps(tolerance_nm=tolerance_nm, raise_on_overlap=True)
        from vsem_eb_ss.geometry.navigator import compile_geometry

        return compile_geometry(self, resolution=resolution, epsil_nm=epsil_nm)


__all__ = [
    "GeoManager",
    "GeoNode",
    "GeoVolume",
    "OverlapError",
    "OverlapRecord",
    "compose_transform",
    "identity_matrix",
    "rotation_x_matrix",
    "rotation_y_matrix",
    "rotation_z_matrix",
    "translation_matrix",
]
