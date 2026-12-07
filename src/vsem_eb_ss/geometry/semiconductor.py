"""Parametric zero-overlap semiconductor structure & physical SEM/EBI chamber builders.

Global coordinate convention (shared with M3/M4/M5/M6):
- Length in ``nm``, angles in ``deg``, voltage in ``V``.
- ``z = 0.0 nm`` is the nominal wafer top surface.
- ``+z`` points upward into the vacuum chamber toward the pole piece and primary column.
- Planar wafer layers and recessed features occupy ``z <= 0``; protruding structures sit on ``z >= 0``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import InitVar, dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import trimesh

from vsem_eb_ss.geometry.shapes import (
    Box,
    Cone,
    ExtrudedPolygon,
    Sphere,
    TessellatedMesh,
    Tube,
)
from vsem_eb_ss.geometry.volume import (
    GeoManager,
    GeoVolume,
    identity_matrix,
    rotation_x_matrix,
    rotation_y_matrix,
    translation_matrix,
)
from vsem_eb_ss.materials import VACUUM, GeoMaterial, GeoMedium, get_material


class VolumeRole(IntEnum):
    """Semantic role tag compiled into ``CompiledGeometry.node_role`` for M4/M5."""

    VACUUM = 0
    SPECIMEN = 1
    STAGE = 2
    CHAMBER_WALL = 3
    POLE_PIECE = 4
    APERTURE = 5
    DETECTOR = 6
    DETECTOR_HOUSING = 7


def _resolve_material(mat: str | GeoMaterial) -> GeoMaterial:
    if isinstance(mat, GeoMaterial):
        return mat
    if isinstance(mat, str):
        return get_material(mat)
    raise TypeError(f"Expected material name (str) or GeoMaterial, got {type(mat).__name__}")


def _ensure_vacuum_medium(manager: GeoManager) -> GeoMedium:
    if 0 in manager.media and manager.media[0].material.name.lower() == "vacuum":
        return manager.media[0]
    return manager.create_medium(
        name="Vacuum",
        material=VACUUM,
        medium_id=0,
        charging_enabled=False,
    )


def _create_world_if_needed(
    manager: GeoManager | None,
    parent: GeoVolume | None,
    world_lx: float,
    world_ly: float,
    world_z_min: float,
    world_z_max: float,
    manager_name: str,
) -> tuple[GeoManager, GeoVolume, bool]:
    if manager is not None and parent is not None:
        return manager, parent, False
    mgr = manager if manager is not None else GeoManager(name=manager_name)
    vac_med = _ensure_vacuum_medium(mgr)
    lz = max(world_z_max - world_z_min, 10.0)
    z_mid = 0.5 * (world_z_min + world_z_max)
    # World Box is centered at (0, 0, 0) in local frame; make it symmetric enough to enclose [z_min, z_max]
    half_z = max(abs(world_z_min), abs(world_z_max), 0.5 * lz)
    if mgr.top_volume is None:
        world = GeoVolume(
            name="World",
            shape=Box(world_lx, world_ly, 2.0 * half_z),
            medium=vac_med,
            metadata={"role": int(VolumeRole.VACUUM), "z_center_hint": z_mid},
        )
        mgr.set_top_volume(world)
    assert mgr.top_volume is not None
    target_parent = parent if parent is not None else mgr.top_volume
    return mgr, target_parent, True


def _make_medium(
    manager: GeoManager,
    name: str,
    material: str | GeoMaterial,
    **kwargs: Any,
) -> GeoMedium:
    mat = _resolve_material(material)
    return manager.create_medium(name=name, material=mat, **kwargs)


# ---------------------------------------------------------------------------
# 1. WaferStack
# ---------------------------------------------------------------------------


@dataclass
class WaferStack:
    """Planar multi-layer wafer stack ordered top-to-bottom from ``top_z_nm``."""

    layers: Sequence[tuple[Any, ...]]
    width_x_nm: float = 1000.0
    width_y_nm: float = 1000.0
    grounded_substrate: bool = True
    substrate_bias_V: float = 0.0
    top_z_nm: float = 0.0
    world_margin_nm: float = 500.0
    width_nm: InitVar[float | None] = None

    def __post_init__(self, width_nm: float | None = None) -> None:
        if width_nm is not None:
            self.width_x_nm = float(width_nm)
            self.width_y_nm = float(width_nm)
        if not self.layers:
            raise ValueError("WaferStack requires at least one layer")
        if (
            not math.isfinite(self.width_x_nm)
            or not math.isfinite(self.width_y_nm)
            or self.width_x_nm <= 0.0
            or self.width_y_nm <= 0.0
        ):
            raise ValueError("WaferStack width_x_nm and width_y_nm must be finite and positive")
        if not math.isfinite(self.world_margin_nm) or self.world_margin_nm <= 0.0:
            raise ValueError("WaferStack world_margin_nm must be finite and positive")
        if not math.isfinite(self.substrate_bias_V) or not math.isfinite(self.top_z_nm):
            raise ValueError("WaferStack substrate_bias_V and top_z_nm must be finite")
        normalized: list[tuple[str, str | GeoMaterial, float]] = []
        for idx, entry in enumerate(self.layers):
            if len(entry) == 2:
                mat, thick = entry
                mat_label = mat.name if isinstance(mat, GeoMaterial) else str(mat)
                lname = f"Layer_{idx}_{mat_label}"
            elif len(entry) == 3:
                lname, mat, thick = entry
            else:
                raise ValueError(
                    f"Layer {idx} must be (name, material, thickness_nm) or (material, thickness_nm)"
                )
            if not lname or not isinstance(lname, str):
                raise ValueError(f"Layer {idx} name must be a non-empty string")
            _resolve_material(mat)
            t_val = float(thick)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"Layer {lname!r} thickness must be finite and positive, got {thick}")
            normalized.append((lname, mat, t_val))
        self.layers = tuple(normalized)

    @property
    def total_thickness_nm(self) -> float:
        return float(sum(float(t) for _, _, t in self.layers))

    @property
    def bottom_z_nm(self) -> float:
        return float(self.top_z_nm) - self.total_thickness_nm

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.width_x_nm + 2.0 * self.world_margin_nm,
            world_ly=self.width_y_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=self.top_z_nm + self.world_margin_nm,
            manager_name="WaferStack",
        )
        z_cursor = float(self.top_z_nm)
        n_layers = len(self.layers)
        for i, (lname, mat, thick) in enumerate(self.layers):
            t = float(thick)
            is_sub = i == n_layers - 1
            med_kwargs: dict[str, Any] = {}
            if is_sub and self.grounded_substrate:
                med_kwargs["is_floating_conductor"] = False
                med_kwargs["bias_voltage_V"] = float(self.substrate_bias_V)
                med_kwargs["charging_enabled"] = False
            med = _make_medium(mgr, f"Med_{lname}_{i}", mat, **med_kwargs)
            vol = GeoVolume(
                name=lname,
                shape=Box(self.width_x_nm, self.width_y_nm, t),
                medium=med,
                metadata={"role": int(VolumeRole.SPECIMEN), "layer_index": i},
            )
            z_center = z_cursor - 0.5 * t
            target.add_node(vol, copy_id=i, transform_4x4=translation_matrix(0.0, 0.0, z_center))
            z_cursor -= t

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 2. Trench (Straight & Tapered Sidewall)
# ---------------------------------------------------------------------------


@dataclass
class Trench:
    """Line trench (straight or tapered sidewall) etched into a dielectric on substrate."""

    width_nm: float = 50.0
    depth_nm: float = 100.0
    length_nm: float = 400.0
    sidewall_angle_deg: float = 90.0
    dielectric_material: str | GeoMaterial = "SiO2"
    substrate_material: str | GeoMaterial = "Si"
    dielectric_thickness_nm: float | None = None
    substrate_thickness_nm: float = 300.0
    wafer_width_x_nm: float = 400.0
    fill_material: str | GeoMaterial | None = None
    grounded_substrate: bool = True
    world_margin_nm: float = 300.0
    material: InitVar[str | GeoMaterial | None] = None

    def __post_init__(self, material: str | GeoMaterial | None = None) -> None:
        if material is not None:
            self.dielectric_material = material
        if any(
            not math.isfinite(float(v))
            for v in (
                self.width_nm,
                self.depth_nm,
                self.length_nm,
                self.sidewall_angle_deg,
                self.substrate_thickness_nm,
                self.wafer_width_x_nm,
                self.world_margin_nm,
            )
        ):
            raise ValueError("All Trench numeric dimensions must be finite")
        if self.width_nm <= 0.0 or self.depth_nm <= 0.0 or self.length_nm <= 0.0:
            raise ValueError("Trench width_nm, depth_nm, length_nm must be positive")
        if self.substrate_thickness_nm <= 0.0 or self.world_margin_nm <= 0.0:
            raise ValueError("Trench substrate_thickness_nm and world_margin_nm must be positive")
        if self.wafer_width_x_nm <= self.width_nm:
            raise ValueError("wafer_width_x_nm must exceed trench width_nm")
        if not (45.0 < self.sidewall_angle_deg <= 90.0):
            raise ValueError("sidewall_angle_deg must be in (45.0, 90.0]")
        h_diel = self.depth_nm if self.dielectric_thickness_nm is None else float(self.dielectric_thickness_nm)
        if not math.isfinite(h_diel) or h_diel < self.depth_nm:
            raise ValueError("dielectric_thickness_nm must be finite and >= depth_nm")
        self._h_diel = h_diel
        if self.bottom_width_nm <= 0.0:
            raise ValueError(
                f"Tapered trench pinches off: bottom_width_nm={self.bottom_width_nm:.3f} <= 0"
            )
        _resolve_material(self.dielectric_material)
        _resolve_material(self.substrate_material)
        if self.fill_material is not None:
            _resolve_material(self.fill_material)

    @property
    def bottom_width_nm(self) -> float:
        if abs(self.sidewall_angle_deg - 90.0) < 1.0e-6:
            return float(self.width_nm)
        dx = self.depth_nm / math.tan(math.radians(self.sidewall_angle_deg))
        return float(self.width_nm - 2.0 * dx)

    @property
    def bottom_z_nm(self) -> float:
        return -(self._h_diel + self.substrate_thickness_nm)

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.wafer_width_x_nm + 2.0 * self.world_margin_nm,
            world_ly=self.length_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=self.world_margin_nm,
            manager_name="Trench",
        )
        lx = self.wafer_width_x_nm
        ly = self.length_nm
        depth = self.depth_nm
        h_diel = self._h_diel
        h_sub = self.substrate_thickness_nm

        sub_med = _make_medium(
            mgr,
            "Med_TrenchSubstrate",
            self.substrate_material,
            is_floating_conductor=False,
            charging_enabled=not self.grounded_substrate,
        )
        diel_med = _make_medium(mgr, "Med_TrenchDielectric", self.dielectric_material)

        # Substrate
        sub_vol = GeoVolume(
            "Trench_Substrate",
            Box(lx, ly, h_sub),
            sub_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )
        target.add_node(sub_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -h_diel - 0.5 * h_sub))

        # Optional dielectric floor below trench bottom
        if h_diel > depth + 1.0e-9:
            floor_h = h_diel - depth
            floor_vol = GeoVolume(
                "Trench_DielectricFloor",
                Box(lx, ly, floor_h),
                diel_med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            target.add_node(
                floor_vol,
                copy_id=0,
                transform_4x4=translation_matrix(0.0, 0.0, -depth - 0.5 * floor_h),
            )

        is_straight = abs(self.sidewall_angle_deg - 90.0) < 1.0e-6
        if is_straight:
            wall_w = 0.5 * (lx - self.width_nm)
            cx_wall = 0.5 * (self.width_nm + wall_w)
            left_vol = GeoVolume(
                "Trench_WallLeft",
                Box(wall_w, ly, depth),
                diel_med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            right_vol = GeoVolume(
                "Trench_WallRight",
                Box(wall_w, ly, depth),
                diel_med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            target.add_node(left_vol, copy_id=0, transform_4x4=translation_matrix(-cx_wall, 0.0, -0.5 * depth))
            target.add_node(right_vol, copy_id=0, transform_4x4=translation_matrix(+cx_wall, 0.0, -0.5 * depth))

            if self.fill_material is not None:
                fill_med = _make_medium(mgr, "Med_TrenchFill", self.fill_material)
                fill_vol = GeoVolume(
                    "Trench_Fill",
                    Box(self.width_nm, ly, depth),
                    fill_med,
                    metadata={"role": int(VolumeRole.SPECIMEN)},
                )
                target.add_node(fill_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -0.5 * depth))
        else:
            # Tapered trapezoidal walls in XZ plane via ExtrudedPolygon + Rx(+90 deg)
            # Under Rx(+90): (x_loc, y_loc, z_loc) -> (x_loc, -z_loc, y_loc)
            w_top = self.width_nm
            w_bot = self.bottom_width_nm
            rot_xz = rotation_x_matrix(90.0)

            left_poly = np.array(
                [
                    [-0.5 * lx, -depth],
                    [-0.5 * w_bot, -depth],
                    [-0.5 * w_top, 0.0],
                    [-0.5 * lx, 0.0],
                ],
                dtype=np.float64,
            )
            right_poly = np.array(
                [
                    [0.5 * w_bot, -depth],
                    [0.5 * lx, -depth],
                    [0.5 * lx, 0.0],
                    [0.5 * w_top, 0.0],
                ],
                dtype=np.float64,
            )
            left_vol = GeoVolume(
                "Trench_WallLeft",
                ExtrudedPolygon(left_poly, dz=ly),
                diel_med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            right_vol = GeoVolume(
                "Trench_WallRight",
                ExtrudedPolygon(right_poly, dz=ly),
                diel_med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            target.add_node(left_vol, copy_id=0, transform_4x4=rot_xz)
            target.add_node(right_vol, copy_id=0, transform_4x4=rot_xz)

            if self.fill_material is not None:
                fill_poly = np.array(
                    [
                        [-0.5 * w_bot, -depth],
                        [0.5 * w_bot, -depth],
                        [0.5 * w_top, 0.0],
                        [-0.5 * w_top, 0.0],
                    ],
                    dtype=np.float64,
                )
                fill_med = _make_medium(mgr, "Med_TrenchFill", self.fill_material)
                fill_vol = GeoVolume(
                    "Trench_Fill",
                    ExtrudedPolygon(fill_poly, dz=ly),
                    fill_med,
                    metadata={"role": int(VolumeRole.SPECIMEN)},
                )
                target.add_node(fill_vol, copy_id=0, transform_4x4=rot_xz)

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 3. Via (Grounded or Floating for Passive Voltage Contrast)
# ---------------------------------------------------------------------------


@dataclass
class Via:
    """Cylindrical or tapered metal via embedded in dielectric (grounded or floating PVC)."""

    diameter_nm: float = 50.0
    depth_nm: float = 120.0
    bottom_diameter_nm: float | None = None
    via_material: str | GeoMaterial = "Cu"
    dielectric_material: str | GeoMaterial = "SiO2"
    substrate_material: str | GeoMaterial = "Si"
    grounded: bool = True
    bottom_gap_nm: float | None = None
    bias_voltage_V: float = 0.0
    dielectric_thickness_nm: float | None = None
    substrate_thickness_nm: float = 300.0
    wafer_width_nm: float = 400.0
    world_margin_nm: float = 300.0
    height_nm: InitVar[float | None] = None
    material: InitVar[str | GeoMaterial | None] = None
    floating: InitVar[bool | None] = None

    def __post_init__(
        self,
        height_nm: float | None = None,
        material: str | GeoMaterial | None = None,
        floating: bool | None = None,
    ) -> None:
        if height_nm is not None:
            self.depth_nm = float(height_nm)
        if material is not None:
            self.via_material = material
        if floating is not None:
            self.grounded = not bool(floating)
        if any(
            not math.isfinite(float(v))
            for v in (
                self.diameter_nm,
                self.depth_nm,
                self.bias_voltage_V,
                self.substrate_thickness_nm,
                self.wafer_width_nm,
                self.world_margin_nm,
            )
        ):
            raise ValueError("All Via numeric dimensions must be finite")
        if self.diameter_nm <= 0.0 or self.depth_nm <= 0.0:
            raise ValueError("Via diameter_nm and depth_nm must be positive")
        d_bot = self.diameter_nm if self.bottom_diameter_nm is None else float(self.bottom_diameter_nm)
        if not math.isfinite(d_bot) or d_bot <= 0.0:
            raise ValueError("Via bottom_diameter_nm must be finite and positive")
        self._d_bot = d_bot
        if self.wafer_width_nm <= max(self.diameter_nm, d_bot):
            raise ValueError("wafer_width_nm must exceed via diameter")
        if self.substrate_thickness_nm <= 0.0 or self.world_margin_nm <= 0.0:
            raise ValueError("substrate_thickness_nm and world_margin_nm must be positive")

        if self.grounded:
            self._eff_gap = 0.0
        else:
            gap = 20.0 if self.bottom_gap_nm is None else float(self.bottom_gap_nm)
            if not math.isfinite(gap) or gap <= 0.0:
                raise ValueError("Floating Via requires finite positive bottom_gap_nm")
            self._eff_gap = gap

        min_diel = self.depth_nm + self._eff_gap
        h_diel = min_diel if self.dielectric_thickness_nm is None else float(self.dielectric_thickness_nm)
        if not math.isfinite(h_diel) or h_diel < min_diel - 1.0e-9:
            raise ValueError(
                f"dielectric_thickness_nm ({h_diel}) must be finite and >= depth_nm + bottom_gap_nm ({min_diel})"
            )
        self._h_diel = h_diel
        _resolve_material(self.via_material)
        _resolve_material(self.dielectric_material)
        _resolve_material(self.substrate_material)

    @property
    def effective_bottom_gap_nm(self) -> float:
        return self._eff_gap

    @property
    def bottom_z_nm(self) -> float:
        return -(self._h_diel + self.substrate_thickness_nm)

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.wafer_width_nm + 2.0 * self.world_margin_nm,
            world_ly=self.wafer_width_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=self.world_margin_nm,
            manager_name="Via",
        )
        w = self.wafer_width_nm
        h_diel = self._h_diel
        h_sub = self.substrate_thickness_nm

        sub_med = _make_medium(
            mgr,
            "Med_ViaSubstrate",
            self.substrate_material,
            is_floating_conductor=False,
            charging_enabled=False,
        )
        diel_med = _make_medium(mgr, "Med_ViaDielectric", self.dielectric_material)
        via_med = _make_medium(
            mgr,
            "Med_ViaCore",
            self.via_material,
            is_floating_conductor=not self.grounded,
            bias_voltage_V=float(self.bias_voltage_V) if self.grounded else 0.0,
            charging_enabled=not self.grounded,
        )

        sub_vol = GeoVolume(
            "Via_Substrate",
            Box(w, w, h_sub),
            sub_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )
        diel_vol = GeoVolume(
            "Via_Dielectric",
            Box(w, w, h_diel),
            diel_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )

        r_top = 0.5 * self.diameter_nm
        r_bot = 0.5 * self._d_bot
        via_shape: Tube | Cone = (
            Tube(r_max=r_top, dz=self.depth_nm)
            if abs(r_top - r_bot) < 1.0e-9
            else Cone(r_bot=r_bot, r_top=r_top, dz=self.depth_nm)
        )
        via_vol = GeoVolume(
            "Via_Core",
            via_shape,
            via_med,
            metadata={"role": int(VolumeRole.SPECIMEN), "grounded": self.grounded},
        )
        # Dielectric local z spans [-h_diel/2, +h_diel/2] corresponding to world [-h_diel, 0]
        # Via spans world [-depth_nm, 0] -> local z center = +h_diel/2 - depth_nm/2
        via_z_local = 0.5 * (h_diel - self.depth_nm)
        diel_vol.add_node(via_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, via_z_local))

        target.add_node(sub_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -h_diel - 0.5 * h_sub))
        target.add_node(diel_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -0.5 * h_diel))

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 4. ContactHole (High-Aspect-Ratio)
# ---------------------------------------------------------------------------


@dataclass
class ContactHole:
    """High-aspect-ratio contact hole etched through dielectric to substrate, with optional liner."""

    diameter_nm: float = 40.0
    depth_nm: float = 400.0
    bottom_diameter_nm: float | None = None
    dielectric_material: str | GeoMaterial = "SiO2"
    substrate_material: str | GeoMaterial = "Si"
    substrate_thickness_nm: float = 300.0
    wafer_width_nm: float = 400.0
    liner_thickness_nm: float = 0.0
    liner_material: str | GeoMaterial = "Si3N4"
    world_margin_nm: float = 300.0

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(float(v))
            for v in (
                self.diameter_nm,
                self.depth_nm,
                self.substrate_thickness_nm,
                self.wafer_width_nm,
                self.liner_thickness_nm,
                self.world_margin_nm,
            )
        ):
            raise ValueError("All ContactHole numeric dimensions must be finite")
        if self.diameter_nm <= 0.0 or self.depth_nm <= 0.0:
            raise ValueError("ContactHole diameter_nm and depth_nm must be positive")
        d_bot = self.diameter_nm if self.bottom_diameter_nm is None else float(self.bottom_diameter_nm)
        if not math.isfinite(d_bot) or d_bot <= 0.0:
            raise ValueError("ContactHole bottom_diameter_nm must be finite and positive")
        self._d_bot = d_bot
        if self.liner_thickness_nm < 0.0:
            raise ValueError("liner_thickness_nm must be >= 0")
        outer_d = max(self.diameter_nm, d_bot) + 2.0 * self.liner_thickness_nm
        if self.wafer_width_nm <= outer_d:
            raise ValueError("wafer_width_nm must exceed hole outer diameter")
        if self.substrate_thickness_nm <= 0.0 or self.world_margin_nm <= 0.0:
            raise ValueError("substrate_thickness_nm and world_margin_nm must be positive")
        _resolve_material(self.dielectric_material)
        _resolve_material(self.substrate_material)
        if self.liner_thickness_nm > 0.0:
            _resolve_material(self.liner_material)

    @property
    def aspect_ratio(self) -> float:
        return float(self.depth_nm / self.diameter_nm)

    @property
    def bottom_z_nm(self) -> float:
        return -(self.depth_nm + self.substrate_thickness_nm)

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.wafer_width_nm + 2.0 * self.world_margin_nm,
            world_ly=self.wafer_width_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=self.world_margin_nm,
            manager_name="ContactHole",
        )
        w = self.wafer_width_nm
        depth = self.depth_nm
        h_sub = self.substrate_thickness_nm

        vac_med = _ensure_vacuum_medium(mgr)
        sub_med = _make_medium(
            mgr,
            "Med_ContactSubstrate",
            self.substrate_material,
            is_floating_conductor=False,
            charging_enabled=False,
        )
        diel_med = _make_medium(mgr, "Med_ContactDielectric", self.dielectric_material)

        sub_vol = GeoVolume(
            "ContactHole_Substrate",
            Box(w, w, h_sub),
            sub_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )
        diel_vol = GeoVolume(
            "ContactHole_Dielectric",
            Box(w, w, depth),
            diel_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )

        r_top = 0.5 * self.diameter_nm
        r_bot = 0.5 * self._d_bot
        void_shape: Tube | Cone = (
            Tube(r_max=r_top, dz=depth)
            if abs(r_top - r_bot) < 1.0e-9
            else Cone(r_bot=r_bot, r_top=r_top, dz=depth)
        )
        void_vol = GeoVolume(
            "ContactHole_Void",
            void_shape,
            vac_med,
            metadata={"role": int(VolumeRole.VACUUM)},
        )

        if self.liner_thickness_nm > 0.0:
            liner_med = _make_medium(mgr, "Med_ContactLiner", self.liner_material)
            lt = self.liner_thickness_nm
            liner_shape: Tube | Cone = (
                Tube(r_max=r_top + lt, dz=depth)
                if abs(r_top - r_bot) < 1.0e-9
                else Cone(r_bot=r_bot + lt, r_top=r_top + lt, dz=depth)
            )
            liner_vol = GeoVolume(
                "ContactHole_Liner",
                liner_shape,
                liner_med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            liner_vol.add_node(void_vol, copy_id=0, transform_4x4=identity_matrix())
            diel_vol.add_node(liner_vol, copy_id=0, transform_4x4=identity_matrix())
        else:
            diel_vol.add_node(void_vol, copy_id=0, transform_4x4=identity_matrix())

        target.add_node(sub_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -depth - 0.5 * h_sub))
        target.add_node(diel_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -0.5 * depth))

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 5. FinFET (3D Fin + Conformal Gate Oxide + Metal Gate + Spacer)
# ---------------------------------------------------------------------------


@dataclass
class FinFET:
    """3D FinFET structure constructed via exact zero-overlap disjoint box decomposition."""

    fin_width_nm: float = 8.0
    fin_height_nm: float = 40.0
    fin_length_nm: float = 120.0
    gate_length_nm: float = 20.0
    gate_oxide_thickness_nm: float = 2.0
    gate_height_nm: float = 25.0
    gate_width_x_nm: float = 80.0
    spacer_thickness_nm: float = 6.0
    fin_material: str | GeoMaterial = "Si"
    gate_oxide_material: str | GeoMaterial = "HfO2"
    gate_material: str | GeoMaterial = "TiN"
    spacer_material: str | GeoMaterial = "Si3N4"
    sti_material: str | GeoMaterial = "SiO2"
    substrate_material: str | GeoMaterial = "Si"
    sti_thickness_nm: float = 60.0
    substrate_thickness_nm: float = 200.0
    wafer_width_x_nm: float = 200.0
    wafer_width_y_nm: float = 200.0
    world_margin_nm: float = 200.0
    fin_pitch_nm: float | None = None
    include_chamber: bool = False

    def __post_init__(self) -> None:
        dims = (
            self.fin_width_nm,
            self.fin_height_nm,
            self.fin_length_nm,
            self.gate_length_nm,
            self.gate_oxide_thickness_nm,
            self.gate_height_nm,
            self.gate_width_x_nm,
            self.spacer_thickness_nm,
            self.sti_thickness_nm,
            self.substrate_thickness_nm,
            self.wafer_width_x_nm,
            self.wafer_width_y_nm,
            self.world_margin_nm,
        )
        if any(not math.isfinite(float(d)) or float(d) <= 0.0 for d in dims):
            raise ValueError("All FinFET dimensions must be finite and positive")
        if self.fin_pitch_nm is not None:
            pitch = float(self.fin_pitch_nm)
            if not math.isfinite(pitch) or pitch <= 0.0:
                raise ValueError(f"fin_pitch_nm must be finite and positive, got {self.fin_pitch_nm}")
            if float(self.fin_width_nm) >= pitch:
                raise ValueError(
                    f"fin_width_nm ({self.fin_width_nm}) must be < fin_pitch_nm ({self.fin_pitch_nm})"
                )
        if self.gate_width_x_nm <= self.fin_width_nm + 2.0 * self.gate_oxide_thickness_nm:
            raise ValueError("gate_width_x_nm must exceed fin_width_nm + 2*gate_oxide_thickness_nm")
        if self.fin_length_nm <= self.gate_length_nm + 2.0 * self.spacer_thickness_nm:
            raise ValueError("fin_length_nm must exceed gate_length_nm + 2*spacer_thickness_nm")
        if self.wafer_width_x_nm < self.gate_width_x_nm or self.wafer_width_y_nm < self.fin_length_nm:
            raise ValueError("Wafer footprint must enclose FinFET gate and fin")
        for m in (
            self.fin_material,
            self.gate_oxide_material,
            self.gate_material,
            self.spacer_material,
            self.sti_material,
            self.substrate_material,
        ):
            _resolve_material(m)

    @property
    def bottom_z_nm(self) -> float:
        return -(self.sti_thickness_nm + self.substrate_thickness_nm)

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        top_z = self.fin_height_nm + self.gate_oxide_thickness_nm + self.gate_height_nm
        if self.include_chamber and manager is None and parent is None:
            # Short-WD high-NA immersion CD-SEM objective collecting sidewall SEs up to ~80 deg
            wd = max(140.0, top_z + 80.0)
            h_pp = 40.0
            r_pp_in = max(850.0, 6.0 * wd)
            r_pp_out = max(r_pp_in + 350.0, 8.5 * wd)
            r_ch = max(2400.0, r_pp_out + 1000.0)
            tw = max(100.0, 0.07 * r_ch)
            stage_t = 150.0
            stage_r = max(600.0, 0.75 * max(self.wafer_width_x_nm, self.wafer_width_y_nm))
            z_bot = min(-650.0, self.bottom_z_nm - stage_t - 200.0)
            z_top = wd + h_pp + 0.8 * wd
            chamber = ChamberBuilder(
                working_distance_nm=wd,
                chamber_radius_nm=r_ch,
                wall_thickness_nm=tw,
                chamber_bottom_z_nm=z_bot,
                chamber_top_z_nm=z_top,
                stage_radius_nm=stage_r,
                stage_thickness_nm=stage_t,
                wafer_bottom_z_nm=self.bottom_z_nm,
                pole_piece_inner_radius_nm=r_pp_in,
                pole_piece_outer_radius_nm=r_pp_out,
                pole_piece_height_nm=h_pp,
                inlens_r_min_frac=0.035,
                inlens_r_max_frac=0.96,
            )
            return chamber.build(specimen=self)

        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.wafer_width_x_nm + 2.0 * self.world_margin_nm,
            world_ly=self.wafer_width_y_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=top_z + self.world_margin_nm,
            manager_name="FinFET",
        )

        wf = self.fin_width_nm
        hf = self.fin_height_nm
        lf = self.fin_length_nm
        lg = self.gate_length_nm
        tox = self.gate_oxide_thickness_nm
        hg = self.gate_height_nm
        wg = self.gate_width_x_nm
        tsp = self.spacer_thickness_nm
        h_sti = self.sti_thickness_nm
        h_sub = self.substrate_thickness_nm

        sub_med = _make_medium(mgr, "Med_FinFET_Sub", self.substrate_material, charging_enabled=False)
        sti_med = _make_medium(mgr, "Med_FinFET_STI", self.sti_material)
        fin_med = _make_medium(mgr, "Med_FinFET_Fin", self.fin_material)
        ox_med = _make_medium(mgr, "Med_FinFET_GateOx", self.gate_oxide_material)
        gate_med = _make_medium(mgr, "Med_FinFET_Gate", self.gate_material)
        sp_med = _make_medium(mgr, "Med_FinFET_Spacer", self.spacer_material)

        def add_box(
            name: str,
            x0: float,
            x1: float,
            y0: float,
            y1: float,
            z0: float,
            z1: float,
            med: GeoMedium,
        ) -> None:
            vol = GeoVolume(
                name,
                Box(x1 - x0, y1 - y0, z1 - z0),
                med,
                metadata={"role": int(VolumeRole.SPECIMEN)},
            )
            target.add_node(
                vol,
                copy_id=0,
                transform_4x4=translation_matrix(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)),
            )

        # 1. Substrate & STI
        add_box(
            "FinFET_Substrate",
            -0.5 * self.wafer_width_x_nm,
            0.5 * self.wafer_width_x_nm,
            -0.5 * self.wafer_width_y_nm,
            0.5 * self.wafer_width_y_nm,
            -h_sti - h_sub,
            -h_sti,
            sub_med,
        )
        add_box(
            "FinFET_STI",
            -0.5 * self.wafer_width_x_nm,
            0.5 * self.wafer_width_x_nm,
            -0.5 * self.wafer_width_y_nm,
            0.5 * self.wafer_width_y_nm,
            -h_sti,
            0.0,
            sti_med,
        )

        # 2. Si Fin
        add_box("FinFET_Fin", -0.5 * wf, 0.5 * wf, -0.5 * lf, 0.5 * lf, 0.0, hf, fin_med)

        # 3. Conformal Gate Oxide (y in [-lg/2, +lg/2])
        ox_z_top = hf + tox
        add_box("FinFET_GateOx_Left", -0.5 * wf - tox, -0.5 * wf, -0.5 * lg, 0.5 * lg, 0.0, hf, ox_med)
        add_box("FinFET_GateOx_Right", 0.5 * wf, 0.5 * wf + tox, -0.5 * lg, 0.5 * lg, 0.0, hf, ox_med)
        add_box("FinFET_GateOx_Top", -0.5 * wf, 0.5 * wf, -0.5 * lg, 0.5 * lg, hf, ox_z_top, ox_med)

        # 4. Conformal 3D Metal Gate with Self-Aligned Contact (SAC) dielectric cap:
        #    Sits at height hg over the STI flanks and conformally rides over the fin
        #    between x = ±wf/2, with conformal TiN sidewall rims flanking a recessed
        #    spacer-dielectric SAC cap across the horizontal gate surfaces (standard RMG FinFET).
        gate_z_top = ox_z_top + hg
        cap_h = min(6.0, 0.25 * hg)
        rim_w = min(1.5, 0.20 * wf)
        z_flank_cap_bot = hg - cap_h
        add_box(
            "FinFET_Gate_Left", -0.5 * wg, -0.5 * wf - tox, -0.5 * lg, 0.5 * lg, 0.0, z_flank_cap_bot, gate_med
        )
        add_box(
            "FinFET_Gate_SAC_Left", -0.5 * wg, -0.5 * wf - tox, -0.5 * lg, 0.5 * lg, z_flank_cap_bot, hg, sp_med
        )
        add_box(
            "FinFET_Gate_Right", 0.5 * wf + tox, 0.5 * wg, -0.5 * lg, 0.5 * lg, 0.0, z_flank_cap_bot, gate_med
        )
        add_box(
            "FinFET_Gate_SAC_Right", 0.5 * wf + tox, 0.5 * wg, -0.5 * lg, 0.5 * lg, z_flank_cap_bot, hg, sp_med
        )
        z_cap_bot = gate_z_top - cap_h
        add_box("FinFET_Gate_Top", -0.5 * wf, 0.5 * wf, -0.5 * lg, 0.5 * lg, ox_z_top, z_cap_bot, gate_med)
        add_box(
            "FinFET_Gate_Top_LeftRim",
            -0.5 * wf,
            -0.5 * wf + rim_w,
            -0.5 * lg,
            0.5 * lg,
            z_cap_bot,
            gate_z_top,
            gate_med,
        )
        add_box(
            "FinFET_Gate_Top_RightRim",
            0.5 * wf - rim_w,
            0.5 * wf,
            -0.5 * lg,
            0.5 * lg,
            z_cap_bot,
            gate_z_top,
            gate_med,
        )
        add_box(
            "FinFET_Gate_SAC_Cap",
            -0.5 * wf + rim_w,
            0.5 * wf - rim_w,
            -0.5 * lg,
            0.5 * lg,
            z_cap_bot,
            gate_z_top,
            sp_med,
        )

        # 5. Conformal Spacers on +Y and -Y sides (avoiding Fin)
        for tag, y0, y1 in (
            ("Pos", 0.5 * lg, 0.5 * lg + tsp),
            ("Neg", -0.5 * lg - tsp, -0.5 * lg),
        ):
            add_box(f"FinFET_Spacer_{tag}_Left", -0.5 * wg, -0.5 * wf, y0, y1, 0.0, hg, sp_med)
            add_box(f"FinFET_Spacer_{tag}_Right", 0.5 * wf, 0.5 * wg, y0, y1, 0.0, hg, sp_med)
            add_box(f"FinFET_Spacer_{tag}_Top", -0.5 * wf, 0.5 * wf, y0, y1, hf, gate_z_top, sp_med)

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 6. MetalLine (Single Interconnect or Periodic Line/Space Grating)
# ---------------------------------------------------------------------------


@dataclass
class MetalLine:
    """Single metal interconnect line or periodic line/space grating on dielectric."""

    width_nm: float = 50.0
    height_nm: float = 60.0
    length_nm: float = 400.0
    line_material: str | GeoMaterial = "Cu"
    dielectric_material: str | GeoMaterial = "SiO2"
    substrate_material: str | GeoMaterial = "Si"
    dielectric_thickness_nm: float = 100.0
    substrate_thickness_nm: float = 300.0
    wafer_width_x_nm: float = 400.0
    n_lines: int = 1
    pitch_nm: float = 100.0
    grounded: bool = True
    bias_voltage_V: float = 0.0
    world_margin_nm: float = 300.0
    material: InitVar[str | GeoMaterial | None] = None

    def __post_init__(self, material: str | GeoMaterial | None = None) -> None:
        if material is not None:
            self.line_material = material
        if any(
            not math.isfinite(float(v))
            for v in (
                self.width_nm,
                self.height_nm,
                self.length_nm,
                self.dielectric_thickness_nm,
                self.substrate_thickness_nm,
                self.wafer_width_x_nm,
                self.pitch_nm,
                self.bias_voltage_V,
                self.world_margin_nm,
            )
        ):
            raise ValueError("All MetalLine numeric dimensions must be finite")
        if self.width_nm <= 0.0 or self.height_nm <= 0.0 or self.length_nm <= 0.0:
            raise ValueError("MetalLine width_nm, height_nm, length_nm must be positive")
        if self.n_lines < 1:
            raise ValueError("MetalLine n_lines must be >= 1")
        if self.n_lines > 1 and self.pitch_nm <= self.width_nm:
            raise ValueError("MetalLine pitch_nm must exceed width_nm when n_lines > 1")
        span_x = (self.n_lines - 1) * self.pitch_nm + self.width_nm
        if span_x > self.wafer_width_x_nm:
            raise ValueError(
                f"MetalLine grating span ({span_x} nm) exceeds wafer_width_x_nm ({self.wafer_width_x_nm} nm)"
            )
        if self.dielectric_thickness_nm <= 0.0 or self.substrate_thickness_nm <= 0.0:
            raise ValueError("dielectric_thickness_nm and substrate_thickness_nm must be positive")
        if self.world_margin_nm <= 0.0:
            raise ValueError("MetalLine world_margin_nm must be positive")
        _resolve_material(self.line_material)
        _resolve_material(self.dielectric_material)
        _resolve_material(self.substrate_material)

    @property
    def bottom_z_nm(self) -> float:
        return -(self.dielectric_thickness_nm + self.substrate_thickness_nm)

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.wafer_width_x_nm + 2.0 * self.world_margin_nm,
            world_ly=self.length_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=self.height_nm + self.world_margin_nm,
            manager_name="MetalLine",
        )
        lx = self.wafer_width_x_nm
        ly = self.length_nm
        h_diel = self.dielectric_thickness_nm
        h_sub = self.substrate_thickness_nm

        sub_med = _make_medium(mgr, "Med_LineSub", self.substrate_material, charging_enabled=False)
        diel_med = _make_medium(mgr, "Med_LineDiel", self.dielectric_material)
        line_med = _make_medium(
            mgr,
            "Med_MetalLine",
            self.line_material,
            is_floating_conductor=not self.grounded,
            bias_voltage_V=float(self.bias_voltage_V) if self.grounded else 0.0,
            charging_enabled=not self.grounded,
        )

        sub_vol = GeoVolume("MetalLine_Substrate", Box(lx, ly, h_sub), sub_med, {"role": int(VolumeRole.SPECIMEN)})
        diel_vol = GeoVolume("MetalLine_Dielectric", Box(lx, ly, h_diel), diel_med, {"role": int(VolumeRole.SPECIMEN)})
        target.add_node(sub_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -h_diel - 0.5 * h_sub))
        target.add_node(diel_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -0.5 * h_diel))

        line_vol = GeoVolume(
            "MetalLine_Bar",
            Box(self.width_nm, ly, self.height_nm),
            line_med,
            {"role": int(VolumeRole.SPECIMEN)},
        )
        x_start = -0.5 * (self.n_lines - 1) * self.pitch_nm
        for i in range(self.n_lines):
            cx = x_start + i * self.pitch_nm
            target.add_node(
                line_vol,
                copy_id=i,
                transform_4x4=translation_matrix(cx, 0.0, 0.5 * self.height_nm),
            )

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 7. DefectParticle (Spherical or Irregular Nanoparticle on Wafer)
# ---------------------------------------------------------------------------


@dataclass
class DefectParticle:
    """Spherical or irregular nanoparticle defect resting on ``z = 0`` with zero penetration."""

    diameter_nm: float = 30.0
    particle_material: str | GeoMaterial = "Au"
    substrate_material: str | GeoMaterial = "Si"
    dielectric_material: str | GeoMaterial | None = None
    dielectric_thickness_nm: float = 0.0
    center_xy_nm: tuple[float, float] = (0.0, 0.0)
    shape_kind: str = "sphere"
    seed: int = 42
    wafer_width_nm: float = 300.0
    substrate_thickness_nm: float = 200.0
    world_margin_nm: float = 200.0
    radius_nm: InitVar[float | None] = None
    material: InitVar[str | GeoMaterial | None] = None

    def __post_init__(
        self,
        radius_nm: float | None = None,
        material: str | GeoMaterial | None = None,
    ) -> None:
        if radius_nm is not None:
            self.diameter_nm = 2.0 * float(radius_nm)
        if material is not None:
            self.particle_material = material
        cx, cy = self.center_xy_nm
        if any(
            not math.isfinite(float(v))
            for v in (
                self.diameter_nm,
                self.dielectric_thickness_nm,
                cx,
                cy,
                self.wafer_width_nm,
                self.substrate_thickness_nm,
                self.world_margin_nm,
            )
        ):
            raise ValueError("All DefectParticle numeric dimensions must be finite")
        if self.diameter_nm <= 0.0:
            raise ValueError("DefectParticle diameter_nm must be positive")
        if self.shape_kind not in ("sphere", "irregular"):
            raise ValueError(f"shape_kind must be 'sphere' or 'irregular', got {self.shape_kind!r}")
        if self.wafer_width_nm <= self.diameter_nm:
            raise ValueError("wafer_width_nm must exceed diameter_nm")
        if self.substrate_thickness_nm <= 0.0 or self.dielectric_thickness_nm < 0.0:
            raise ValueError("Invalid substrate/dielectric thickness")
        if self.world_margin_nm <= 0.0:
            raise ValueError("DefectParticle world_margin_nm must be positive")
        r = 0.5 * self.diameter_nm
        if abs(cx) + r > 0.5 * self.wafer_width_nm or abs(cy) + r > 0.5 * self.wafer_width_nm:
            raise ValueError("DefectParticle center_xy_nm places particle outside wafer footprint")
        _resolve_material(self.particle_material)
        _resolve_material(self.substrate_material)
        if self.dielectric_thickness_nm > 0.0 and self.dielectric_material is not None:
            _resolve_material(self.dielectric_material)

    @property
    def bottom_z_nm(self) -> float:
        return -(self.dielectric_thickness_nm + self.substrate_thickness_nm)

    def build(
        self,
        manager: GeoManager | None = None,
        parent: GeoVolume | None = None,
    ) -> GeoManager:
        r = 0.5 * self.diameter_nm
        mgr, target, _ = _create_world_if_needed(
            manager,
            parent,
            world_lx=self.wafer_width_nm + 2.0 * self.world_margin_nm,
            world_ly=self.wafer_width_nm + 2.0 * self.world_margin_nm,
            world_z_min=self.bottom_z_nm - self.world_margin_nm,
            world_z_max=2.0 * self.diameter_nm + self.world_margin_nm,
            manager_name="DefectParticle",
        )
        w = self.wafer_width_nm
        h_diel = self.dielectric_thickness_nm
        h_sub = self.substrate_thickness_nm

        sub_med = _make_medium(mgr, "Med_DefectSub", self.substrate_material, charging_enabled=False)
        sub_vol = GeoVolume("Defect_Substrate", Box(w, w, h_sub), sub_med, {"role": int(VolumeRole.SPECIMEN)})
        target.add_node(sub_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -h_diel - 0.5 * h_sub))

        if h_diel > 0.0 and self.dielectric_material is not None:
            diel_med = _make_medium(mgr, "Med_DefectDiel", self.dielectric_material)
            diel_vol = GeoVolume("Defect_Dielectric", Box(w, w, h_diel), diel_med, {"role": int(VolumeRole.SPECIMEN)})
            target.add_node(diel_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -0.5 * h_diel))

        part_med = _make_medium(mgr, "Med_DefectParticle", self.particle_material)
        cx, cy = self.center_xy_nm
        if self.shape_kind == "sphere":
            part_vol = GeoVolume(
                "Defect_Particle",
                Sphere(r_max=r),
                part_med,
                {"role": int(VolumeRole.SPECIMEN), "shape_kind": "sphere"},
            )
            target.add_node(part_vol, copy_id=0, transform_4x4=translation_matrix(cx, cy, r))
        else:
            ico = trimesh.creation.icosphere(subdivisions=2, radius=r)
            verts = np.asarray(ico.vertices, dtype=np.float64).copy()
            faces = np.asarray(ico.faces, dtype=np.int64).copy()
            rng = np.random.default_rng(self.seed)
            # Smooth deterministic radial harmonic perturbation (keeps mesh watertight & star-shaped)
            norms = np.linalg.norm(verts, axis=1, keepdims=True)
            unit = verts / np.maximum(norms, 1.0e-15)
            dirs = rng.normal(size=(6, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            amps = rng.uniform(0.04, 0.12, size=6)
            scale = np.ones(len(verts), dtype=np.float64)
            for k in range(6):
                proj = unit @ dirs[k]
                scale += amps[k] * np.cos(2.0 * proj)
            verts = verts * scale[:, None]
            z_min = float(np.min(verts[:, 2]))
            verts[:, 2] -= z_min  # Lowest vertex rests at z = 0.0 with zero wafer penetration
            mesh_shape = TessellatedMesh(verts, faces, validate=True)
            part_vol = GeoVolume(
                "Defect_Particle",
                mesh_shape,
                part_med,
                {"role": int(VolumeRole.SPECIMEN), "shape_kind": "irregular"},
            )
            target.add_node(part_vol, copy_id=0, transform_4x4=translation_matrix(cx, cy, 0.0))

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


# ---------------------------------------------------------------------------
# 8. ChamberBuilder (Physical SEM/EBI Chamber, Pole Piece & 3D Sensitive Detectors)
# ---------------------------------------------------------------------------


@dataclass
class ChamberBuilder:
    """Physical 3D SEM/EBI chamber with Al walls/stage, W pole piece, and ETD/In-Lens/BSE detectors."""

    working_distance_nm: float = 5.0e6
    chamber_radius_nm: float = 1.5e7
    wall_thickness_nm: float = 1.0e6
    chamber_bottom_z_nm: float = -3.0e6
    chamber_top_z_nm: float = 1.0e7
    stage_radius_nm: float = 5.0e6
    stage_thickness_nm: float = 1.0e6
    wafer_bottom_z_nm: float = -1000.0
    pole_piece_inner_radius_nm: float = 1.0e6
    pole_piece_outer_radius_nm: float = 4.0e6
    pole_piece_height_nm: float = 2.0e6
    wall_material: str | GeoMaterial = "Al"
    stage_material: str | GeoMaterial = "Al"
    pole_piece_material: str | GeoMaterial = "W"
    etd_housing_material: str | GeoMaterial = "Al"
    etd_scint_material: str | GeoMaterial = "Au"
    inlens_material: str | GeoMaterial = "Si"
    bse_material: str | GeoMaterial = "Si"
    bse_n_quadrants: int = 4
    bse_n_rings: int = 1
    etd_grid_bias_V: float = 300.0
    inlens_bias_V: float = 0.0
    inlens_r_min_frac: float = 0.35
    inlens_r_max_frac: float = 0.85

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(float(v))
            for v in (
                self.working_distance_nm,
                self.chamber_radius_nm,
                self.wall_thickness_nm,
                self.chamber_bottom_z_nm,
                self.chamber_top_z_nm,
                self.stage_radius_nm,
                self.stage_thickness_nm,
                self.wafer_bottom_z_nm,
                self.pole_piece_inner_radius_nm,
                self.pole_piece_outer_radius_nm,
                self.pole_piece_height_nm,
                self.etd_grid_bias_V,
                self.inlens_bias_V,
                self.inlens_r_min_frac,
                self.inlens_r_max_frac,
            )
        ):
            raise ValueError("All ChamberBuilder numeric parameters must be finite")
        if self.working_distance_nm <= 0.0 or self.chamber_radius_nm <= 0.0 or self.wall_thickness_nm <= 0.0:
            raise ValueError("Chamber dimensions must be positive")
        if self.stage_radius_nm <= 0.0 or self.stage_thickness_nm <= 0.0 or self.pole_piece_height_nm <= 0.0:
            raise ValueError("Stage and pole piece dimensions must be positive")
        if self.pole_piece_inner_radius_nm <= 0.0 or self.pole_piece_outer_radius_nm <= self.pole_piece_inner_radius_nm:
            raise ValueError("Pole piece requires 0 < inner_radius < outer_radius")
        if self.pole_piece_outer_radius_nm >= self.chamber_radius_nm:
            raise ValueError("Pole piece outer radius must be smaller than chamber_radius_nm")
        if self.stage_radius_nm >= self.chamber_radius_nm:
            raise ValueError("Stage radius must be smaller than chamber_radius_nm")
        if self.chamber_bottom_z_nm >= self.wafer_bottom_z_nm - self.stage_thickness_nm:
            raise ValueError("chamber_bottom_z_nm must lie below the specimen stage")
        if self.bse_n_quadrants < 1 or self.bse_n_rings < 1:
            raise ValueError("BSE detector requires bse_n_quadrants >= 1 and bse_n_rings >= 1")
        if not (0.0 < self.inlens_r_min_frac < self.inlens_r_max_frac <= 1.0):
            raise ValueError(
                "inlens_r_min_frac and inlens_r_max_frac must satisfy "
                f"0 < r_min_frac < r_max_frac <= 1, got ({self.inlens_r_min_frac}, {self.inlens_r_max_frac})"
            )
        min_top_z = self.working_distance_nm + self.pole_piece_height_nm + 0.35 * self.working_distance_nm
        if self.chamber_top_z_nm <= min_top_z:
            raise ValueError(f"chamber_top_z_nm ({self.chamber_top_z_nm}) must exceed {min_top_z}")
        for m in (
            self.wall_material,
            self.stage_material,
            self.pole_piece_material,
            self.etd_housing_material,
            self.etd_scint_material,
            self.inlens_material,
            self.bse_material,
        ):
            _resolve_material(m)

    def build(
        self,
        specimen: WaferStack | Trench | Via | ContactHole | FinFET | MetalLine | DefectParticle | None = None,
    ) -> GeoManager:
        wafer_bot_z = self.wafer_bottom_z_nm
        if specimen is not None:
            wafer_bot_z = float(specimen.bottom_z_nm)
            if self.chamber_bottom_z_nm >= wafer_bot_z - self.stage_thickness_nm:
                raise ValueError("Specimen bottom extends into chamber bottom plate")

        r_ch = self.chamber_radius_nm
        tw = self.wall_thickness_nm
        z_bot = self.chamber_bottom_z_nm
        z_top = self.chamber_top_z_nm
        wd = self.working_distance_nm
        r_pp_in = self.pole_piece_inner_radius_nm
        r_pp_out = self.pole_piece_outer_radius_nm
        h_pp = self.pole_piece_height_nm

        world_half_xy = r_ch + tw + 0.1 * r_ch
        world_half_z = max(abs(z_bot - tw), abs(z_top + tw)) + 0.1 * r_ch

        mgr = GeoManager(name="SEMChamber")
        vac_med = _ensure_vacuum_medium(mgr)
        world = GeoVolume(
            name="World",
            shape=Box(2.0 * world_half_xy, 2.0 * world_half_xy, 2.0 * world_half_z),
            medium=vac_med,
            metadata={"role": int(VolumeRole.VACUUM)},
        )
        mgr.set_top_volume(world)

        wall_med = _make_medium(mgr, "Med_ChamberWall", self.wall_material, charging_enabled=False)
        stage_med = _make_medium(mgr, "Med_Stage", self.stage_material, charging_enabled=False)
        pp_med = _make_medium(mgr, "Med_PolePiece", self.pole_piece_material, charging_enabled=False)
        etd_house_med = _make_medium(mgr, "Med_ETD_Housing", self.etd_housing_material, charging_enabled=False)
        etd_scint_med = _make_medium(
            mgr,
            "Med_ETD_Scintillator",
            self.etd_scint_material,
            is_sensitive_detector=True,
            detector_id=0,
            bias_voltage_V=float(self.etd_grid_bias_V),
            charging_enabled=False,
        )
        inlens_med = _make_medium(
            mgr,
            "Med_InLens_Detector",
            self.inlens_material,
            is_sensitive_detector=True,
            detector_id=1,
            bias_voltage_V=float(self.inlens_bias_V),
            charging_enabled=False,
        )
        bse_med = _make_medium(
            mgr,
            "Med_BSE_Detector",
            self.bse_material,
            is_sensitive_detector=True,
            detector_id=2,
            charging_enabled=False,
        )

        # 1. Chamber Cylinder Wall
        ch_h = z_top - z_bot
        ch_wall = GeoVolume(
            "Chamber_Wall",
            Tube(r_max=r_ch + tw, r_min=r_ch, dz=ch_h),
            wall_med,
            metadata={"role": int(VolumeRole.CHAMBER_WALL)},
        )
        world.add_node(ch_wall, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, 0.5 * (z_bot + z_top)))

        # 2. Chamber Bottom Plate
        ch_bot = GeoVolume(
            "Chamber_BottomPlate",
            Tube(r_max=r_ch + tw, r_min=0.0, dz=tw),
            wall_med,
            metadata={"role": int(VolumeRole.CHAMBER_WALL)},
        )
        world.add_node(ch_bot, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, z_bot - 0.5 * tw))

        # 3. Chamber Top Plate (with beam bore)
        ch_top = GeoVolume(
            "Chamber_TopPlate",
            Tube(r_max=r_ch + tw, r_min=r_pp_in, dz=tw),
            wall_med,
            metadata={"role": int(VolumeRole.CHAMBER_WALL)},
        )
        world.add_node(ch_top, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, z_top + 0.5 * tw))

        # 4. Specimen Stage
        stage_vol = GeoVolume(
            "Specimen_Stage",
            Tube(r_max=self.stage_radius_nm, r_min=0.0, dz=self.stage_thickness_nm),
            stage_med,
            metadata={"role": int(VolumeRole.STAGE)},
        )
        world.add_node(
            stage_vol,
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, wafer_bot_z - 0.5 * self.stage_thickness_nm),
        )

        # 5. Objective Pole Piece (high-Z W -> physical SE3 source)
        pp_vol = GeoVolume(
            "Objective_PolePiece",
            Tube(r_max=r_pp_out, r_min=r_pp_in, dz=h_pp),
            pp_med,
            metadata={"role": int(VolumeRole.POLE_PIECE)},
        )
        world.add_node(pp_vol, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, wd + 0.5 * h_pp))

        # 6. Everhart-Thornley Detector (ETD, detector_id=0, off-axis tilted toward origin)
        etd_x = 0.65 * r_ch
        etd_z = 0.5 * wd
        etd_r = min(0.10 * r_ch, 0.22 * wd)
        etd_len = 0.8 * etd_r
        etd_scint_t = 0.2 * etd_r
        # Tilt local +Z away from origin (so local -Z faces origin)
        tilt_deg = math.degrees(math.atan2(etd_x, etd_z))
        etd_rot = rotation_y_matrix(tilt_deg)
        etd_tf = translation_matrix(etd_x, 0.0, etd_z) @ etd_rot

        etd_house = GeoVolume(
            "ETD_Housing",
            Tube(r_max=etd_r, r_min=0.76 * etd_r, dz=etd_len),
            etd_house_med,
            metadata={"role": int(VolumeRole.DETECTOR_HOUSING)},
        )
        world.add_node(etd_house, copy_id=0, transform_4x4=etd_tf)

        etd_scint = GeoVolume(
            "ETD_Scintillator",
            Tube(r_max=0.72 * etd_r, r_min=0.0, dz=etd_scint_t),
            etd_scint_med,
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 0, "segment_id": 0},
        )
        scint_local_offset = translation_matrix(0.0, 0.0, 0.5 * (etd_len - etd_scint_t))
        world.add_node(
            etd_scint,
            copy_id=0,
            transform_4x4=etd_tf @ scint_local_offset,
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 0, "segment_id": 0},
        )

        # 7. In-Lens / TTL SE Detector (detector_id=1, inside bore above pole piece)
        il_gap = 0.05 * wd
        il_h = min(0.15 * wd, 0.4 * (z_top - (wd + h_pp + il_gap)))
        inlens_vol = GeoVolume(
            "InLens_Detector",
            Tube(
                r_max=self.inlens_r_max_frac * r_pp_in,
                r_min=self.inlens_r_min_frac * r_pp_in,
                dz=il_h,
            ),
            inlens_med,
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 1, "segment_id": 0},
        )
        world.add_node(
            inlens_vol,
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, wd + h_pp + il_gap + 0.5 * il_h),
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 1, "segment_id": 0},
        )

        # 8. Segmented Annular Solid-State BSE Detector (detector_id=2, below pole piece)
        bse_gap = 0.04 * wd
        bse_t = 0.05 * wd
        bse_z = wd - bse_gap - 0.5 * bse_t
        r_bse_in = r_pp_in
        r_bse_out = 0.90 * r_pp_out
        dr_ring = (r_bse_out - r_bse_in) / self.bse_n_rings
        dphi_quad = 360.0 / self.bse_n_quadrants

        for ring_idx in range(self.bse_n_rings):
            r0 = r_bse_in + ring_idx * dr_ring
            r1 = r0 + dr_ring
            for quad_idx in range(self.bse_n_quadrants):
                seg_id = ring_idx * self.bse_n_quadrants + quad_idx
                p0 = quad_idx * dphi_quad
                p1 = p0 + dphi_quad
                seg_vol = GeoVolume(
                    f"BSE_Seg_R{ring_idx}_Q{quad_idx}",
                    Tube(r_max=r1, r_min=r0, dz=bse_t, phi_min_deg=p0, phi_max_deg=p1),
                    bse_med,
                    metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 2, "segment_id": seg_id},
                )
                world.add_node(
                    seg_vol,
                    copy_id=seg_id,
                    transform_4x4=translation_matrix(0.0, 0.0, bse_z),
                    metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 2, "segment_id": seg_id},
                )

        # Optional specimen attachment
        if specimen is not None:
            specimen.build(manager=mgr, parent=world)

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


def build_chamber_geometry(
    specimen_material: str | GeoMaterial = "Au",
    *,
    specimen_width_nm: float = 400.0,
    specimen_thickness_nm: float = 100.0,
    working_distance_nm: float = 1200.0,
    chamber_radius_nm: float = 3000.0,
    etd_grid_bias_V: float = 300.0,
    bse_n_quadrants: int = 4,
    bse_n_rings: int = 1,
) -> GeoManager:
    """Build a compact zero-overlap physical SEM chamber with specimen, pole piece, and detectors."""
    specimen = WaferStack(
        layers=[("Specimen", specimen_material, float(specimen_thickness_nm))],
        width_x_nm=float(specimen_width_nm),
        width_y_nm=float(specimen_width_nm),
        world_margin_nm=200.0,
    )
    wd = float(working_distance_nm)
    r_ch = float(chamber_radius_nm)
    tw = max(100.0, 0.07 * r_ch)
    h_pp = 0.5 * wd
    r_pp_in = min(0.15 * r_ch, max(250.0, 0.25 * wd))
    r_pp_out = min(0.45 * r_ch, max(r_pp_in + 200.0, 0.9 * wd))
    stage_t = max(150.0, 0.15 * wd)
    stage_r = min(0.55 * r_ch, max(specimen_width_nm, 0.35 * r_ch))
    chamber = ChamberBuilder(
        working_distance_nm=wd,
        chamber_radius_nm=r_ch,
        wall_thickness_nm=tw,
        chamber_bottom_z_nm=-(float(specimen_thickness_nm) + stage_t + 0.5 * wd),
        chamber_top_z_nm=wd + h_pp + 0.8 * wd,
        stage_radius_nm=stage_r,
        stage_thickness_nm=stage_t,
        wafer_bottom_z_nm=-float(specimen_thickness_nm),
        pole_piece_inner_radius_nm=r_pp_in,
        pole_piece_outer_radius_nm=r_pp_out,
        pole_piece_height_nm=h_pp,
        bse_n_quadrants=bse_n_quadrants,
        bse_n_rings=bse_n_rings,
        etd_grid_bias_V=etd_grid_bias_V,
    )
    return chamber.build(specimen=specimen)


@dataclass
class SEMVisionG10ChamberBuilder:
    """High-fidelity zero-overlap physical SEMVision G10/G10e chamber & electron column assembly.

    Upgrades :class:`ChamberBuilder` based on the engineering CAD architecture of
    ``SEM_3D_Project_G10e`` (``column.js`` + ``chassis.js``), modeling:
    1. Specimen chamber weldment (wall, bottom/top plates, quartz optical navigation viewport).
    2. Multi-layer precision stage with ``Si3N4``/ceramic electrostatic chuck (ESC), metrology
       base, and isolated specimen bias terminal.
    3. Tapered conical ``W`` objective pole nose, magnetic yoke, ``Cu`` excitation winding,
       grounded ``W`` beam liner bore, octopole stigmator ring, and ``TiN`` aperture strip.
    4. Side-mounted tilted Everhart-Thornley SE chain (``detector_id=0``): biased collector
       grid ring + Faraday housing + ``Au``-coated scintillator + ``SiO2`` quartz light guide.
    5. Through-the-Lens / In-Lens annular Top-SE detector (``detector_id=1``) + electrostatic
       beam booster sleeve inside the objective bore.
    6. Elluminator™ segmented annular Si PIN BSE head (``detector_id=2``, ``segment_id=0..N-1``)
       with inter-sector guard-ring kerf gaps, ceramic carrier backing, plus optional Front/Rear
       grazing low-angle satellite Si PIN BSE diodes (``segment_id=N, N+1``) and mounts.
    7. Opposing off-axis ACC charge-control flood gun (housing, ``W`` emitter, ``Au`` control
       electrode) and annular surface-field control ring above the wafer.
    """

    working_distance_nm: float = 5.0e6
    chamber_radius_nm: float = 1.5e7
    wall_thickness_nm: float = 1.0e6
    chamber_bottom_z_nm: float = -3.0e6
    chamber_top_z_nm: float = 1.0e7
    stage_radius_nm: float = 5.0e6
    stage_thickness_nm: float = 1.0e6
    wafer_bottom_z_nm: float = -1000.0
    pole_piece_inner_radius_nm: float = 1.0e6
    pole_piece_outer_radius_nm: float = 4.0e6
    pole_piece_height_nm: float = 2.0e6
    wall_material: str | GeoMaterial = "Al"
    stage_material: str | GeoMaterial = "Al"
    esc_material: str | GeoMaterial = "Si3N4"
    pole_piece_material: str | GeoMaterial = "W"
    coil_material: str | GeoMaterial = "Cu"
    aperture_material: str | GeoMaterial = "TiN"
    etd_housing_material: str | GeoMaterial = "Al"
    etd_scint_material: str | GeoMaterial = "Au"
    lightguide_material: str | GeoMaterial = "SiO2"
    inlens_material: str | GeoMaterial = "Si"
    bse_material: str | GeoMaterial = "Si"
    bse_carrier_material: str | GeoMaterial = "SiO2"
    bse_n_quadrants: int = 4
    bse_n_rings: int = 1
    bse_sector_kerf_deg: float = 3.0
    include_low_angle_bse: bool = True
    include_acc_flood_gun: bool = True
    include_surface_electrode: bool = True
    etd_grid_bias_V: float = 300.0
    inlens_bias_V: float = 0.0
    specimen_bias_V: float = 0.0
    surface_electrode_bias_V: float = 0.0
    inlens_r_min_frac: float = 0.35
    inlens_r_max_frac: float = 0.82
    etd_radius_scale: float = 1.0
    low_angle_bse_scale: float = 1.0
    low_angle_bse_radial_frac: float = 0.64

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(float(v))
            for v in (
                self.working_distance_nm,
                self.chamber_radius_nm,
                self.wall_thickness_nm,
                self.chamber_bottom_z_nm,
                self.chamber_top_z_nm,
                self.stage_radius_nm,
                self.stage_thickness_nm,
                self.wafer_bottom_z_nm,
                self.pole_piece_inner_radius_nm,
                self.pole_piece_outer_radius_nm,
                self.pole_piece_height_nm,
                self.bse_sector_kerf_deg,
                self.etd_grid_bias_V,
                self.inlens_bias_V,
                self.specimen_bias_V,
                self.surface_electrode_bias_V,
                self.inlens_r_min_frac,
                self.inlens_r_max_frac,
                self.etd_radius_scale,
                self.low_angle_bse_scale,
                self.low_angle_bse_radial_frac,
            )
        ):
            raise ValueError("All SEMVisionG10ChamberBuilder numeric parameters must be finite")
        if self.working_distance_nm <= 0.0 or self.chamber_radius_nm <= 0.0 or self.wall_thickness_nm <= 0.0:
            raise ValueError("Chamber dimensions must be positive")
        if self.etd_radius_scale <= 0.0 or self.low_angle_bse_scale <= 0.0:
            raise ValueError("Detector aperture scale factors must be positive")
        if not (0.25 <= self.low_angle_bse_radial_frac <= 0.82):
            raise ValueError("low_angle_bse_radial_frac must lie in [0.25, 0.82]")
        if self.stage_radius_nm <= 0.0 or self.stage_thickness_nm <= 0.0 or self.pole_piece_height_nm <= 0.0:
            raise ValueError("Stage and pole piece dimensions must be positive")
        if self.pole_piece_inner_radius_nm <= 0.0 or self.pole_piece_outer_radius_nm <= self.pole_piece_inner_radius_nm:
            raise ValueError("Pole piece requires 0 < inner_radius < outer_radius")
        if self.pole_piece_outer_radius_nm >= 0.92 * self.chamber_radius_nm:
            raise ValueError("Pole piece outer radius must fit inside chamber_radius_nm")
        if self.stage_radius_nm >= 0.92 * self.chamber_radius_nm:
            raise ValueError("Stage radius must fit inside chamber_radius_nm")
        if self.chamber_bottom_z_nm >= self.wafer_bottom_z_nm - self.stage_thickness_nm:
            raise ValueError("chamber_bottom_z_nm must lie below the specimen stage")
        if self.bse_n_quadrants < 1 or self.bse_n_rings < 1:
            raise ValueError("BSE detector requires bse_n_quadrants >= 1 and bse_n_rings >= 1")
        max_kerf = (360.0 / self.bse_n_quadrants) * 0.5 if self.bse_n_quadrants > 1 else 0.0
        if self.bse_sector_kerf_deg < 0.0 or (self.bse_n_quadrants > 1 and self.bse_sector_kerf_deg >= max_kerf):
            raise ValueError(f"bse_sector_kerf_deg must be in [0, {max_kerf:.2f})")
        if not (0.0 < self.inlens_r_min_frac < self.inlens_r_max_frac <= 0.92):
            raise ValueError(
                "inlens_r_min_frac and inlens_r_max_frac must satisfy "
                f"0 < r_min_frac < r_max_frac <= 0.92, got ({self.inlens_r_min_frac}, {self.inlens_r_max_frac})"
            )
        min_top_z = self.working_distance_nm + self.pole_piece_height_nm + 0.35 * self.working_distance_nm
        if self.chamber_top_z_nm <= min_top_z:
            raise ValueError(f"chamber_top_z_nm ({self.chamber_top_z_nm}) must exceed {min_top_z}")
        for m in (
            self.wall_material,
            self.stage_material,
            self.esc_material,
            self.pole_piece_material,
            self.coil_material,
            self.aperture_material,
            self.etd_housing_material,
            self.etd_scint_material,
            self.lightguide_material,
            self.inlens_material,
            self.bse_material,
            self.bse_carrier_material,
        ):
            _resolve_material(m)

    @property
    def total_bse_segments(self) -> int:
        return self.bse_n_rings * self.bse_n_quadrants + (2 if self.include_low_angle_bse else 0)

    def etd_collector_geometry_nm(self) -> tuple[tuple[float, float, float], float]:
        """Return ``((etd_x_nm, 0.0, etd_z_nm), etd_scint_radius_nm)`` for DetectorEField coupling."""
        r_ch = float(self.chamber_radius_nm)
        wd = float(self.working_distance_nm)
        etd_x = 0.68 * r_ch
        etd_z = 0.50 * wd
        base_r = min(0.085 * r_ch, 0.18 * wd)
        etd_r = min(0.22 * r_ch, base_r * float(self.etd_radius_scale))
        return (etd_x, 0.0, etd_z), 0.72 * etd_r

    def build(
        self,
        specimen: Any | None = None,
    ) -> GeoManager:
        wafer_bot_z = self.wafer_bottom_z_nm
        if specimen is not None:
            wafer_bot_z = float(specimen.bottom_z_nm)
            if self.chamber_bottom_z_nm >= wafer_bot_z - self.stage_thickness_nm:
                raise ValueError("Specimen bottom extends into chamber bottom plate")

        r_ch = float(self.chamber_radius_nm)
        tw = float(self.wall_thickness_nm)
        z_bot = float(self.chamber_bottom_z_nm)
        z_top = float(self.chamber_top_z_nm)
        wd = float(self.working_distance_nm)
        r_pp_in = float(self.pole_piece_inner_radius_nm)
        r_pp_out = float(self.pole_piece_outer_radius_nm)
        h_pp = float(self.pole_piece_height_nm)
        st_r = float(self.stage_radius_nm)
        st_t = float(self.stage_thickness_nm)

        world_half_xy = r_ch + tw + 0.16 * r_ch
        world_half_z = max(abs(z_bot - tw), abs(z_top + tw)) + 0.12 * r_ch

        mgr = GeoManager(name="SEMVisionG10Chamber")
        vac_med = _ensure_vacuum_medium(mgr)
        world = GeoVolume(
            name="World",
            shape=Box(2.0 * world_half_xy, 2.0 * world_half_xy, 2.0 * world_half_z),
            medium=vac_med,
            metadata={"role": int(VolumeRole.VACUUM)},
        )
        mgr.set_top_volume(world)

        wall_med = _make_medium(mgr, "Med_G10_ChamberWall", self.wall_material, charging_enabled=False)
        stage_med = _make_medium(mgr, "Med_G10_StageBase", self.stage_material, charging_enabled=False)
        esc_med = _make_medium(
            mgr,
            "Med_G10_ESC_Chuck",
            self.esc_material,
            is_floating_conductor=False,
            bias_voltage_V=float(self.specimen_bias_V),
            charging_enabled=False,
        )
        bias_pin_med = _make_medium(
            mgr,
            "Med_G10_BiasPin",
            "Au",
            is_floating_conductor=False,
            bias_voltage_V=float(self.specimen_bias_V),
            charging_enabled=False,
        )
        pp_med = _make_medium(mgr, "Med_G10_PolePiece", self.pole_piece_material, charging_enabled=False)
        coil_med = _make_medium(mgr, "Med_G10_ExcitationCoil", self.coil_material, charging_enabled=False)
        ap_med = _make_medium(mgr, "Med_G10_Aperture", self.aperture_material, charging_enabled=False)
        ctrl_ring_med = _make_medium(
            mgr,
            "Med_G10_SurfaceElectrode",
            self.aperture_material,
            is_floating_conductor=False,
            bias_voltage_V=float(self.surface_electrode_bias_V),
            charging_enabled=False,
        )
        etd_grid_med = _make_medium(
            mgr,
            "Med_G10_ETD_Grid",
            self.pole_piece_material,
            is_floating_conductor=False,
            bias_voltage_V=float(self.etd_grid_bias_V),
            charging_enabled=False,
        )
        etd_house_med = _make_medium(
            mgr, "Med_G10_ETD_Housing", self.etd_housing_material, charging_enabled=False
        )
        lg_med = _make_medium(mgr, "Med_G10_LightGuide", self.lightguide_material, charging_enabled=False)
        etd_scint_med = _make_medium(
            mgr,
            "Med_G10_ETD_Scintillator",
            self.etd_scint_material,
            is_sensitive_detector=True,
            detector_id=0,
            bias_voltage_V=float(self.etd_grid_bias_V),
            charging_enabled=False,
        )
        inlens_med = _make_medium(
            mgr,
            "Med_G10_InLens_Detector",
            self.inlens_material,
            is_sensitive_detector=True,
            detector_id=1,
            bias_voltage_V=float(self.inlens_bias_V),
            charging_enabled=False,
        )
        bse_carrier_med = _make_medium(
            mgr, "Med_G10_BSE_Carrier", self.bse_carrier_material, charging_enabled=False
        )
        bse_med = _make_medium(
            mgr,
            "Med_G10_BSE_Detector",
            self.bse_material,
            is_sensitive_detector=True,
            detector_id=2,
            charging_enabled=False,
        )

        # 1. Specimen Chamber Weldment + Optical Navigation Viewport
        ch_h = z_top - z_bot
        world.add_node(
            GeoVolume(
                "Chamber_Wall",
                Tube(r_max=r_ch + tw, r_min=r_ch, dz=ch_h),
                wall_med,
                metadata={"role": int(VolumeRole.CHAMBER_WALL), "g10_part": "chamber-weldment"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, 0.5 * (z_bot + z_top)),
        )
        world.add_node(
            GeoVolume(
                "Chamber_BottomPlate",
                Tube(r_max=r_ch + tw, r_min=0.0, dz=tw),
                wall_med,
                metadata={"role": int(VolumeRole.CHAMBER_WALL), "g10_part": "chamber-weldment"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, z_bot - 0.5 * tw),
        )
        world.add_node(
            GeoVolume(
                "Chamber_TopPlate",
                Tube(r_max=r_ch + tw, r_min=r_pp_in, dz=tw),
                wall_med,
                metadata={"role": int(VolumeRole.CHAMBER_WALL), "g10_part": "chamber-right-wall"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, z_top + 0.5 * tw),
        )
        vp_thick = 0.35 * tw
        vp_radius = min(0.12 * r_ch, 0.25 * ch_h)
        world.add_node(
            GeoVolume(
                "Optical_Navigation_Viewport",
                Tube(r_max=vp_radius, r_min=0.0, dz=vp_thick),
                lg_med,
                metadata={"role": int(VolumeRole.CHAMBER_WALL), "g10_part": "aux-viewport"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, -(r_ch + tw + 0.65 * vp_thick), 0.55 * wd)
            @ rotation_x_matrix(90.0),
        )

        # 2. Multi-Layer Precision Stage + Ceramic ESC + Specimen Bias Terminal
        z_gap_st = max(1.0e-2, 0.02 * st_t)
        esc_h = 0.28 * st_t
        base_h = 0.66 * st_t
        esc_r = 0.88 * st_r
        esc_z = wafer_bot_z - z_gap_st - 0.5 * esc_h
        base_z = wafer_bot_z - 2.0 * z_gap_st - esc_h - 0.5 * base_h
        world.add_node(
            GeoVolume(
                "ESC_CeramicChuck",
                Tube(r_max=esc_r, r_min=0.0, dz=esc_h),
                esc_med,
                metadata={"role": int(VolumeRole.STAGE), "g10_part": "chuck"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, esc_z),
        )
        world.add_node(
            GeoVolume(
                "Stage_MetrologyBase",
                Tube(r_max=st_r, r_min=0.0, dz=base_h),
                stage_med,
                metadata={"role": int(VolumeRole.STAGE), "g10_part": "stage-base"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, base_z),
        )
        pin_r = min(0.04 * st_r, 0.4 * (st_r - esc_r))
        if pin_r > 1.0e-3:
            world.add_node(
                GeoVolume(
                    "Specimen_BiasTerminal",
                    Tube(r_max=pin_r, r_min=0.0, dz=0.85 * esc_h),
                    bias_pin_med,
                    metadata={"role": int(VolumeRole.STAGE), "g10_part": "chuck-bias"},
                ),
                copy_id=0,
                transform_4x4=translation_matrix(esc_r + 0.55 * (st_r - esc_r), 0.0, esc_z),
            )

        # 3. SEMVision G10 Conical Objective Lens, Excitation Coil, Beam Liner, Stigmator & Aperture
        h_nose = 0.34 * h_pp
        z_gap_pp = 0.02 * h_pp
        h_yoke = 0.64 * h_pp
        dr_pp = r_pp_out - r_pp_in
        r_nose_bot = r_pp_in + 0.48 * dr_pp
        world.add_node(
            GeoVolume(
                "Objective_PoleNose",
                Cone(
                    r_bot=r_nose_bot,
                    r_top=r_pp_out,
                    dz=h_nose,
                    r_in_bot=r_pp_in,
                    r_in_top=r_pp_in,
                ),
                pp_med,
                metadata={"role": int(VolumeRole.POLE_PIECE), "g10_part": "objective-nose"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, wd + 0.5 * h_nose),
        )

        yoke_z = wd + h_nose + z_gap_pp + 0.5 * h_yoke
        r_liner_out = r_pp_in + 0.14 * dr_pp
        r_coil_in = r_pp_in + 0.18 * dr_pp
        r_coil_out = r_pp_in + 0.68 * dr_pp
        r_yoke_in = r_pp_in + 0.72 * dr_pp
        world.add_node(
            GeoVolume(
                "Beam_Liner_Tube",
                Tube(r_max=r_liner_out, r_min=r_pp_in, dz=h_yoke),
                pp_med,
                metadata={"role": int(VolumeRole.APERTURE), "g10_part": "beam-tube"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, yoke_z),
        )
        world.add_node(
            GeoVolume(
                "Objective_ExcitationCoil",
                Tube(r_max=r_coil_out, r_min=r_coil_in, dz=0.88 * h_yoke),
                coil_med,
                metadata={"role": int(VolumeRole.POLE_PIECE), "g10_part": "objective-coil"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, yoke_z),
        )
        world.add_node(
            GeoVolume(
                "Objective_MagneticYoke",
                Tube(r_max=r_pp_out, r_min=r_yoke_in, dz=h_yoke),
                pp_med,
                metadata={"role": int(VolumeRole.POLE_PIECE), "g10_part": "objective-yoke"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, yoke_z),
        )

        # 4. Upper Column Bore: In-Lens / TTL Detector (id=1), Beam Booster, Octopole Stigmator & Aperture
        z_upper_base = wd + h_pp + 0.04 * wd
        avail_upper = z_top - z_upper_base
        il_h = min(0.16 * wd, 0.30 * avail_upper)
        il_z = z_upper_base + 0.5 * il_h
        world.add_node(
            GeoVolume(
                "InLens_Detector",
                Tube(
                    r_max=self.inlens_r_max_frac * r_pp_in,
                    r_min=self.inlens_r_min_frac * r_pp_in,
                    dz=il_h,
                ),
                inlens_med,
                metadata={
                    "role": int(VolumeRole.DETECTOR),
                    "detector_id": 1,
                    "segment_id": 0,
                    "g10_part": "inlens-detector",
                },
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, il_z),
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 1, "segment_id": 0},
        )
        booster_r_in = 0.94 * r_pp_in
        booster_r_out = r_pp_in + 0.12 * dr_pp
        world.add_node(
            GeoVolume(
                "InLens_BeamBooster",
                Tube(r_max=booster_r_out, r_min=booster_r_in, dz=0.85 * avail_upper),
                ap_med,
                metadata={"role": int(VolumeRole.APERTURE), "g10_part": "inlens-booster"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, z_upper_base + 0.45 * avail_upper),
        )
        stig_r_in = booster_r_out + 0.06 * dr_pp
        stig_r_out = min(0.85 * r_pp_out, stig_r_in + 0.30 * dr_pp)
        if stig_r_out > stig_r_in + 1.0e-3:
            world.add_node(
                GeoVolume(
                    "Octopole_Stigmator",
                    Tube(r_max=stig_r_out, r_min=stig_r_in, dz=0.22 * avail_upper),
                    coil_med,
                    metadata={"role": int(VolumeRole.APERTURE), "g10_part": "stigmator"},
                ),
                copy_id=0,
                transform_4x4=translation_matrix(0.0, 0.0, z_upper_base + 0.52 * avail_upper),
            )
            world.add_node(
                GeoVolume(
                    "Column_Aperture_Strip",
                    Tube(r_max=stig_r_out, r_min=stig_r_in, dz=0.08 * avail_upper),
                    ap_med,
                    metadata={"role": int(VolumeRole.APERTURE), "g10_part": "aperture-wheel"},
                ),
                copy_id=0,
                transform_4x4=translation_matrix(0.0, 0.0, z_upper_base + 0.82 * avail_upper),
            )

        # 5. Side-Mounted Everhart-Thornley SE Detector Chain (+X, detector_id=0)
        etd_x = 0.68 * r_ch
        etd_z = 0.50 * wd
        etd_r = min(0.22 * r_ch, min(0.085 * r_ch, 0.18 * wd) * float(self.etd_radius_scale))
        etd_len = 0.82 * etd_r
        etd_tilt = math.degrees(math.atan2(etd_x, etd_z))
        etd_tf = translation_matrix(etd_x, 0.0, etd_z) @ rotation_y_matrix(etd_tilt)

        world.add_node(
            GeoVolume(
                "ETD_CollectorGrid",
                Tube(r_max=0.94 * etd_r, r_min=0.74 * etd_r, dz=0.08 * etd_len),
                etd_grid_med,
                metadata={"role": int(VolumeRole.APERTURE), "g10_part": "se-grid"},
            ),
            copy_id=0,
            transform_4x4=etd_tf @ translation_matrix(0.0, 0.0, -0.58 * etd_len),
        )
        world.add_node(
            GeoVolume(
                "ETD_Housing",
                Tube(r_max=etd_r, r_min=0.78 * etd_r, dz=etd_len),
                etd_house_med,
                metadata={"role": int(VolumeRole.DETECTOR_HOUSING), "g10_part": "se-pmt-shell"},
            ),
            copy_id=0,
            transform_4x4=etd_tf,
        )
        world.add_node(
            GeoVolume(
                "ETD_Scintillator",
                Tube(r_max=0.72 * etd_r, r_min=0.0, dz=0.18 * etd_len),
                etd_scint_med,
                metadata={
                    "role": int(VolumeRole.DETECTOR),
                    "detector_id": 0,
                    "segment_id": 0,
                    "g10_part": "se-scintillator",
                },
            ),
            copy_id=0,
            transform_4x4=etd_tf @ translation_matrix(0.0, 0.0, -0.22 * etd_len),
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 0, "segment_id": 0},
        )
        world.add_node(
            GeoVolume(
                "ETD_LightGuide",
                Tube(r_max=0.68 * etd_r, r_min=0.0, dz=0.42 * etd_len),
                lg_med,
                metadata={"role": int(VolumeRole.DETECTOR_HOUSING), "g10_part": "se-lightguide"},
            ),
            copy_id=0,
            transform_4x4=etd_tf @ translation_matrix(0.0, 0.0, 0.22 * etd_len),
        )

        # 6. Elluminator™ Segmented Annular Si PIN BSE Head + Ceramic Carrier + Low-Angle Diodes (id=2)
        bse_carrier_t = 0.028 * wd
        bse_t = 0.042 * wd
        bse_carrier_z = wd - 0.022 * wd - 0.5 * bse_carrier_t
        bse_z = bse_carrier_z - 0.5 * bse_carrier_t - 0.008 * wd - 0.5 * bse_t
        r_bse_in = r_pp_in
        r_bse_out = max(r_pp_in + 0.15 * dr_pp, 0.94 * r_nose_bot)
        world.add_node(
            GeoVolume(
                "BSE_CeramicCarrier",
                Tube(r_max=1.03 * r_bse_out, r_min=r_bse_in, dz=bse_carrier_t),
                bse_carrier_med,
                metadata={"role": int(VolumeRole.DETECTOR_HOUSING), "g10_part": "bse-carrier"},
            ),
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, bse_carrier_z),
        )

        dr_ring = (r_bse_out - r_bse_in) / self.bse_n_rings
        dphi_quad = 360.0 / self.bse_n_quadrants
        half_kerf = 0.5 * self.bse_sector_kerf_deg if self.bse_n_quadrants > 1 else 0.0
        for ring_idx in range(self.bse_n_rings):
            r0 = r_bse_in + ring_idx * dr_ring
            r1 = r0 + dr_ring
            for quad_idx in range(self.bse_n_quadrants):
                seg_id = ring_idx * self.bse_n_quadrants + quad_idx
                p0 = quad_idx * dphi_quad + half_kerf
                p1 = (quad_idx + 1) * dphi_quad - half_kerf
                tag = ("a", "b", "c", "d")[quad_idx % 4]
                seg_vol = GeoVolume(
                    f"BSE_Seg_R{ring_idx}_Q{quad_idx}",
                    Tube(r_max=r1, r_min=r0, dz=bse_t, phi_min_deg=p0, phi_max_deg=p1),
                    bse_med,
                    metadata={
                        "role": int(VolumeRole.DETECTOR),
                        "detector_id": 2,
                        "segment_id": seg_id,
                        "g10_part": f"bse-si-{tag}",
                    },
                )
                world.add_node(
                    seg_vol,
                    copy_id=seg_id,
                    transform_4x4=translation_matrix(0.0, 0.0, bse_z),
                    metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 2, "segment_id": seg_id},
                )

        if self.include_low_angle_bse:
            n_ann = self.bse_n_rings * self.bse_n_quadrants
            la_y = float(self.low_angle_bse_radial_frac) * r_ch
            la_z = 0.36 * wd
            la_r = min(0.20 * r_ch, min(0.075 * r_ch, 0.16 * wd) * float(self.low_angle_bse_scale))
            la_t = min(0.20 * la_r, 0.12 * wd)
            for low_idx, (sign_y, label, g10_id) in enumerate(
                ((1.0, "Front", "bse-front"), (-1.0, "Rear", "bse-rear"))
            ):
                seg_id = n_ann + low_idx
                tilt_x = -sign_y * math.degrees(math.atan2(la_y, la_z))
                la_tf = translation_matrix(0.0, sign_y * la_y, la_z) @ rotation_x_matrix(tilt_x)
                world.add_node(
                    GeoVolume(
                        f"BSE_LowAngle_{label}",
                        Tube(r_max=la_r, r_min=0.0, dz=la_t),
                        bse_med,
                        metadata={
                            "role": int(VolumeRole.DETECTOR),
                            "detector_id": 2,
                            "segment_id": seg_id,
                            "g10_part": g10_id,
                        },
                    ),
                    copy_id=seg_id,
                    transform_4x4=la_tf,
                    metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 2, "segment_id": seg_id},
                )
                world.add_node(
                    GeoVolume(
                        f"BSE_LowAngle_{label}_Carrier",
                        Tube(r_max=1.08 * la_r, r_min=0.0, dz=1.2 * la_t),
                        bse_carrier_med,
                        metadata={"role": int(VolumeRole.DETECTOR_HOUSING), "g10_part": g10_id},
                    ),
                    copy_id=low_idx,
                    transform_4x4=la_tf @ translation_matrix(0.0, 0.0, 1.35 * la_t),
                )

        # 7. Charge Control Subsystem: Opposing -X ACC Flood Gun + Annular Surface Field Ring
        if self.include_acc_flood_gun:
            acc_x = 0.68 * r_ch
            acc_z = 0.52 * wd
            acc_r = min(0.075 * r_ch, 0.16 * wd)
            acc_len = 0.80 * acc_r
            acc_tilt = -math.degrees(math.atan2(acc_x, acc_z))
            acc_tf = translation_matrix(-acc_x, 0.0, acc_z) @ rotation_y_matrix(acc_tilt)

            world.add_node(
                GeoVolume(
                    "ACC_ControlElectrode",
                    Tube(r_max=0.88 * acc_r, r_min=0.24 * acc_r, dz=0.09 * acc_len),
                    bias_pin_med,
                    metadata={"role": int(VolumeRole.APERTURE), "g10_part": "acc-electrode"},
                ),
                copy_id=0,
                transform_4x4=acc_tf @ translation_matrix(0.0, 0.0, -0.58 * acc_len),
            )
            world.add_node(
                GeoVolume(
                    "ACC_FloodGun_Housing",
                    Tube(r_max=acc_r, r_min=0.76 * acc_r, dz=acc_len),
                    etd_house_med,
                    metadata={"role": int(VolumeRole.DETECTOR_HOUSING), "g10_part": "acc-gun"},
                ),
                copy_id=0,
                transform_4x4=acc_tf,
            )
            world.add_node(
                GeoVolume(
                    "ACC_FloodEmitter",
                    Tube(r_max=0.28 * acc_r, r_min=0.0, dz=0.46 * acc_len),
                    pp_med,
                    metadata={"role": int(VolumeRole.APERTURE), "g10_part": "acc-emitter"},
                ),
                copy_id=0,
                transform_4x4=acc_tf @ translation_matrix(0.0, 0.0, 0.12 * acc_len),
            )

        if self.include_surface_electrode:
            r_ctrl_in = max(1.12 * r_pp_in, 0.34 * r_ch)
            r_ctrl_out = min(0.42 * r_ch, r_ctrl_in + 0.05 * r_ch)
            if r_ctrl_out > r_ctrl_in + 1.0e-3:
                world.add_node(
                    GeoVolume(
                        "Surface_Field_ControlRing",
                        Tube(r_max=r_ctrl_out, r_min=r_ctrl_in, dz=0.032 * wd),
                        ctrl_ring_med,
                        metadata={"role": int(VolumeRole.APERTURE), "g10_part": "surface-electrode"},
                    ),
                    copy_id=0,
                    transform_4x4=translation_matrix(0.0, 0.0, 0.72 * wd),
                )

        if specimen is not None:
            specimen.build(manager=mgr, parent=world)

        if mgr.top_volume is not None:
            mgr.rebuild_tree()
        return mgr


def build_g10_chamber_geometry(
    specimen_material: Any = "Au",
    *,
    specimen: Any | None = None,
    specimen_width_nm: float = 400.0,
    specimen_thickness_nm: float = 100.0,
    working_distance_nm: float = 1200.0,
    chamber_radius_nm: float = 3000.0,
    etd_grid_bias_V: float = 300.0,
    specimen_bias_V: float = 0.0,
    surface_electrode_bias_V: float = 0.0,
    bse_n_quadrants: int = 4,
    bse_n_rings: int = 1,
    include_low_angle_bse: bool = True,
    include_acc_flood_gun: bool = True,
    include_surface_electrode: bool = True,
) -> GeoManager:
    """Build a zero-overlap SEMVision G10/G10e chamber & electron column assembly."""
    if (
        specimen is None
        and not isinstance(specimen_material, (str, GeoMaterial))
        and hasattr(specimen_material, "build")
    ):
        specimen = specimen_material
        specimen_material = "Au"

    active_specimen = (
        specimen
        if specimen is not None
        else WaferStack(
            layers=[("Specimen", specimen_material, float(specimen_thickness_nm))],
            width_x_nm=float(specimen_width_nm),
            width_y_nm=float(specimen_width_nm),
            world_margin_nm=200.0,
        )
    )
    wafer_bot_z = float(active_specimen.bottom_z_nm)
    eff_width_nm = float(specimen_width_nm)
    for attr in ("width_x_nm", "width_y_nm", "wafer_width_nm", "wafer_width_x_nm", "wafer_width_y_nm"):
        val = getattr(active_specimen, attr, None)
        if val is not None:
            eff_width_nm = max(eff_width_nm, float(val))
    wd = float(working_distance_nm)
    r_ch = max(float(chamber_radius_nm), eff_width_nm * 1.6)
    tw = max(30.0, 0.07 * r_ch)
    h_pp = max(24.0, 0.45 * wd)
    r_pp_in = min(0.18 * r_ch, max(110.0, 0.22 * wd))
    r_pp_out = min(0.46 * r_ch, max(r_pp_in + 120.0, 0.85 * wd))
    stage_t = max(60.0, 0.16 * wd)
    stage_r = min(0.56 * r_ch, max(eff_width_nm * 0.75, 0.36 * r_ch))
    builder = SEMVisionG10ChamberBuilder(
        working_distance_nm=wd,
        chamber_radius_nm=r_ch,
        wall_thickness_nm=tw,
        chamber_bottom_z_nm=wafer_bot_z - stage_t - 0.45 * wd,
        chamber_top_z_nm=wd + h_pp + 0.85 * wd,
        stage_radius_nm=stage_r,
        stage_thickness_nm=stage_t,
        wafer_bottom_z_nm=wafer_bot_z,
        pole_piece_inner_radius_nm=r_pp_in,
        pole_piece_outer_radius_nm=r_pp_out,
        pole_piece_height_nm=h_pp,
        bse_n_quadrants=bse_n_quadrants,
        bse_n_rings=bse_n_rings,
        include_low_angle_bse=include_low_angle_bse,
        include_acc_flood_gun=include_acc_flood_gun,
        include_surface_electrode=include_surface_electrode,
        etd_grid_bias_V=etd_grid_bias_V,
        specimen_bias_V=specimen_bias_V,
        surface_electrode_bias_V=surface_electrode_bias_V,
    )
    return builder.build(specimen=active_specimen)


def build_pvc_via_pair(
    via_material: str | GeoMaterial = "Cu",
    ild_material: str | GeoMaterial = "SiO2",
    substrate_material: str | GeoMaterial = "Si",
    via_diameter_nm: float = 40.0,
    via_pitch_nm: float = 120.0,
    ild_thickness_nm: float = 150.0,
    *,
    floating_bottom_gap_nm: float | None = None,
    substrate_thickness_nm: float = 150.0,
    wafer_width_x_nm: float | None = None,
    wafer_width_y_nm: float = 200.0,
    include_upper_detector: bool = True,
    world_margin_nm: float = 250.0,
) -> GeoManager:
    """Build a zero-overlap grounded-vs-floating via pair for Passive Voltage Contrast (PVC) EBI.

    - Grounded via centered at ``x = -via_pitch_nm / 2, y = 0`` extends through the full ILD
      to the grounded substrate (``is_floating_conductor=False, bias_voltage_V=0.0``).
    - Floating (open) via centered at ``x = +via_pitch_nm / 2, y = 0`` is electrically isolated
      above the substrate by ``floating_bottom_gap_nm`` of ILD (``is_floating_conductor=True``).
    - Optional upper sensitive ETD collector (``detector_id=0``) sits above the charging region.
    """
    d_via = float(via_diameter_nm)
    pitch = float(via_pitch_nm)
    h_ild = float(ild_thickness_nm)
    h_sub = float(substrate_thickness_nm)
    wy = float(wafer_width_y_nm)
    margin = float(world_margin_nm)

    if any(not math.isfinite(v) or v <= 0.0 for v in (d_via, pitch, h_ild, h_sub, wy, margin)):
        raise ValueError("All PVC via pair dimensions must be finite and positive")
    if pitch <= d_via:
        raise ValueError(f"via_pitch_nm ({pitch}) must exceed via_diameter_nm ({d_via})")
    if wy <= d_via:
        raise ValueError(f"wafer_width_y_nm ({wy}) must exceed via_diameter_nm ({d_via})")

    gap = (
        max(0.5 * h_ild, h_ild - 10.0)
        if floating_bottom_gap_nm is None
        else float(floating_bottom_gap_nm)
    )
    if not math.isfinite(gap) or gap <= 0.0 or gap >= h_ild:
        raise ValueError(
            f"floating_bottom_gap_nm ({gap}) must satisfy 0 < gap < ild_thickness_nm ({h_ild})"
        )

    wx = (
        max(320.0, pitch + 2.0 * d_via + 120.0)
        if wafer_width_x_nm is None
        else float(wafer_width_x_nm)
    )
    if not math.isfinite(wx) or wx <= pitch + d_via:
        raise ValueError(f"wafer_width_x_nm ({wx}) must exceed via_pitch_nm + via_diameter_nm")

    _resolve_material(via_material)
    _resolve_material(ild_material)
    _resolve_material(substrate_material)

    det_z_center = 500.0
    det_dz = 10.0
    det_lx = max(wx + 1.8 * margin, 1050.0)
    det_ly = max(wy + 1.8 * margin, 1050.0)
    world_lx = max(wx + 2.0 * margin, det_lx + 40.0)
    world_ly = max(wy + 2.0 * margin, det_ly + 40.0)
    world_z_max = max(margin, det_z_center + det_dz + 60.0)
    mgr, target, _ = _create_world_if_needed(
        None,
        None,
        world_lx=world_lx,
        world_ly=world_ly,
        world_z_min=-(h_ild + h_sub) - margin,
        world_z_max=world_z_max,
        manager_name="PVCViaPair",
    )

    sub_med = _make_medium(
        mgr,
        "Med_PVC_Substrate",
        substrate_material,
        is_floating_conductor=False,
        bias_voltage_V=0.0,
        charging_enabled=False,
    )
    ild_med = _make_medium(mgr, "Med_PVC_ILD", ild_material, charging_enabled=False)
    gnd_via_med = _make_medium(
        mgr,
        "Med_PVC_ViaGrounded",
        via_material,
        is_floating_conductor=False,
        bias_voltage_V=0.0,
        charging_enabled=False,
    )
    flt_via_med = _make_medium(
        mgr,
        "Med_PVC_ViaFloating",
        via_material,
        is_floating_conductor=True,
        bias_voltage_V=0.0,
        charging_enabled=True,
    )

    sub_vol = GeoVolume(
        "PVC_Substrate",
        Box(wx, wy, h_sub),
        sub_med,
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    ild_vol = GeoVolume(
        "PVC_ILD",
        Box(wx, wy, h_ild),
        ild_med,
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )

    r_via = 0.5 * d_via
    gnd_via_vol = GeoVolume(
        "PVC_Via_Grounded",
        Tube(r_max=r_via, dz=h_ild),
        gnd_via_med,
        metadata={"role": int(VolumeRole.SPECIMEN), "grounded": True},
    )
    flt_depth = h_ild - gap
    flt_via_vol = GeoVolume(
        "PVC_Via_Floating",
        Tube(r_max=r_via, dz=flt_depth),
        flt_via_med,
        metadata={"role": int(VolumeRole.SPECIMEN), "grounded": False},
    )

    # Inside ILD (local z in [-h_ild/2, +h_ild/2] <-> world z in [-h_ild, 0]):
    ild_vol.add_node(
        gnd_via_vol,
        copy_id=0,
        transform_4x4=translation_matrix(-0.5 * pitch, 0.0, 0.0),
    )
    ild_vol.add_node(
        flt_via_vol,
        copy_id=0,
        transform_4x4=translation_matrix(0.5 * pitch, 0.0, 0.5 * (h_ild - flt_depth)),
    )

    target.add_node(
        sub_vol,
        copy_id=0,
        transform_4x4=translation_matrix(0.0, 0.0, -h_ild - 0.5 * h_sub),
    )
    target.add_node(
        ild_vol,
        copy_id=0,
        transform_4x4=translation_matrix(0.0, 0.0, -0.5 * h_ild),
    )

    if include_upper_detector:
        etd_med = _make_medium(
            mgr,
            "Med_PVC_ETD",
            "Au",
            is_sensitive_detector=True,
            detector_id=0,
            charging_enabled=False,
        )
        etd_vol = GeoVolume(
            "PVC_UpperETD",
            Box(det_lx, det_ly, det_dz),
            etd_med,
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 0, "segment_id": 0},
        )
        target.add_node(
            etd_vol,
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, det_z_center),
            metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 0, "segment_id": 0},
        )

    if mgr.top_volume is not None:
        mgr.rebuild_tree()
    return mgr


def build_bse_comp_topo_test_wafer(
    materials: Sequence[str | GeoMaterial] = ("SiO2", "Si", "Cu", "W"),
    strip_width_nm: float = 80.0,
    step_height_nm: float = 40.0,
    *,
    strip_thickness_nm: float = 35.0,
    strip_length_nm: float = 200.0,
    substrate_material: str | GeoMaterial = "Si",
    substrate_thickness_nm: float = 200.0,
    include_bse_detector: bool = True,
    world_margin_nm: float = 300.0,
) -> GeoManager:
    """Build a multi-material compositional + topographic step test wafer with 4-quadrant SSD-BSE.

    Places adjacent thin-film material strips centered around ``x = 0`` (spanning ``[-N*w/2, +N*w/2]``)
    flanked by continuous wafer shoulders. Strip 0 remains flat (for zero-topography symmetry checks),
    while the rightmost strip (index ``N - 1``, e.g., ``W`` for 4 strips) is raised by ``step_height_nm``
    to form opposing ``-X`` and ``+X`` vertical sidewalls. When ``include_bse_detector=True``, adds a
    low-parallax 4-quadrant annular sensitive BSE detector (``detector_id=2``, ``segment_id=0..3``).
    """
    mat_list = list(materials)
    if len(mat_list) == 0:
        raise ValueError("materials must contain at least one material")
    w_strip = float(strip_width_nm)
    h_step = float(step_height_nm)
    h_strip = float(strip_thickness_nm)
    l_strip = float(strip_length_nm)
    h_sub = float(substrate_thickness_nm)
    margin = float(world_margin_nm)

    if any(not math.isfinite(v) or v <= 0.0 for v in (w_strip, h_strip, l_strip, h_sub, margin)):
        raise ValueError("All wafer dimensions must be finite and positive")
    if not math.isfinite(h_step) or h_step < 0.0:
        raise ValueError(f"step_height_nm must be finite and >= 0, got {step_height_nm}")

    resolved_mats = [_resolve_material(m) for m in mat_list]
    _resolve_material(substrate_material)

    n_strips = len(resolved_mats)
    total_x = n_strips * w_strip
    x_start = -0.5 * total_x

    # Low-parallax 4-quadrant annular SSD-BSE geometry (~0.5% parallax, 6-67 deg cone)
    bse_z_center = 25000.0
    bse_dz = 200.0
    bse_r_min = 2500.0
    bse_r_max = 60000.0
    flank_pad_x = 400.0
    wafer_lx = total_x + 2.0 * flank_pad_x
    wafer_ly = max(l_strip, 600.0)

    if include_bse_detector:
        world_lx = max(wafer_lx + 2.0 * margin, 2.0 * (bse_r_max + 2000.0))
        world_ly = max(wafer_ly + 2.0 * margin, 2.0 * (bse_r_max + 2000.0))
        world_z_max = max(h_step + margin, bse_z_center + bse_dz + 2000.0)
    else:
        world_lx = wafer_lx + 2.0 * margin
        world_ly = wafer_ly + 2.0 * margin
        world_z_max = h_step + margin

    mgr, target, _ = _create_world_if_needed(
        None,
        None,
        world_lx=world_lx,
        world_ly=world_ly,
        world_z_min=-(h_strip + h_sub) - margin,
        world_z_max=world_z_max,
        manager_name="BSECompTopoWafer",
    )

    sub_med = _make_medium(
        mgr,
        "Med_BSETest_Sub",
        substrate_material,
        is_floating_conductor=False,
        charging_enabled=False,
    )
    sub_vol = GeoVolume(
        "BSETest_Substrate",
        Box(wafer_lx, wafer_ly, h_sub),
        sub_med,
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    target.add_node(
        sub_vol,
        copy_id=0,
        transform_4x4=translation_matrix(0.0, 0.0, -h_strip - 0.5 * h_sub),
    )

    raised_idx = n_strips - 1
    strip_meds: list[GeoMedium] = []
    for idx, mat in enumerate(resolved_mats):
        x0 = x_start + idx * w_strip
        x1 = x0 + w_strip
        z_top = h_step if (idx == raised_idx and h_step > 0.0) else 0.0
        z_bot = -h_strip
        med = _make_medium(mgr, f"Med_BSEStrip_{idx}_{mat.name}", mat, charging_enabled=False)
        strip_meds.append(med)
        strip_vol = GeoVolume(
            f"BSETest_Strip_{idx}_{mat.name}",
            Box(x1 - x0, wafer_ly, z_top - z_bot),
            med,
            metadata={"role": int(VolumeRole.SPECIMEN), "strip_index": idx},
        )
        target.add_node(
            strip_vol,
            copy_id=0,
            transform_4x4=translation_matrix(0.5 * (x0 + x1), 0.0, 0.5 * (z_bot + z_top)),
        )

    # Continuous wafer shoulders outside the FOV prevent artificial edge-cliff BSE escape
    left_flank_vol = GeoVolume(
        "BSETest_Flank_Left",
        Box(flank_pad_x, wafer_ly, h_strip),
        strip_meds[0],
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    target.add_node(
        left_flank_vol,
        copy_id=0,
        transform_4x4=translation_matrix(x_start - 0.5 * flank_pad_x, 0.0, -0.5 * h_strip),
    )
    right_flank_vol = GeoVolume(
        "BSETest_Flank_Right",
        Box(flank_pad_x, wafer_ly, h_strip),
        strip_meds[-1],
        metadata={"role": int(VolumeRole.SPECIMEN)},
    )
    target.add_node(
        right_flank_vol,
        copy_id=0,
        transform_4x4=translation_matrix(x_start + total_x + 0.5 * flank_pad_x, 0.0, -0.5 * h_strip),
    )

    if include_bse_detector:
        bse_med = _make_medium(
            mgr,
            "Med_BSETest_Detector",
            "Si",
            is_sensitive_detector=True,
            detector_id=2,
            charging_enabled=False,
        )
        for q in range(4):
            p0 = q * 90.0
            p1 = p0 + 90.0
            seg_vol = GeoVolume(
                f"BSETest_Seg_Q{q}",
                Tube(r_max=bse_r_max, r_min=bse_r_min, dz=bse_dz, phi_min_deg=p0, phi_max_deg=p1),
                bse_med,
                metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 2, "segment_id": q},
            )
            target.add_node(
                seg_vol,
                copy_id=q,
                transform_4x4=translation_matrix(0.0, 0.0, bse_z_center),
                metadata={"role": int(VolumeRole.DETECTOR), "detector_id": 2, "segment_id": q},
            )

    if mgr.top_volume is not None:
        mgr.rebuild_tree()
    return mgr


__all__ = [
    "ChamberBuilder",
    "ContactHole",
    "DefectParticle",
    "FinFET",
    "MetalLine",
    "SEMVisionG10ChamberBuilder",
    "Trench",
    "Via",
    "VolumeRole",
    "WaferStack",
    "build_bse_comp_topo_test_wafer",
    "build_chamber_geometry",
    "build_g10_chamber_geometry",
    "build_pvc_via_pair",
]
