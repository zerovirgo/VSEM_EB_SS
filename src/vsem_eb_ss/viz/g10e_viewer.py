"""Interactive Three.js SEMVision G10e 3D Atlas + Live VSEM_EB_SS Simulation Display.

Integrates the 202-part parametric SEMVision G10e 3D machine assembly (gun, optics,
In-Lens/ETD/6-channel BSE detectors, 300 mm wafer stage, ACC flood gun, vacuum & electronics)
with VSEM_EB_SS nanoscale 3D semiconductor specimens, 3D Monte Carlo electron trajectories,
3D electrostatic potential slices, and a live 2D multi-channel SEM detector mixer & line-profile
metrology display.

Supports both:
- Single-file self-contained offline HTML export (:func:`build_g10e_viewer_html`).
- Multi-file standalone web project directory export (:func:`export_g10e_project_dir`).
"""

from __future__ import annotations

import base64
import json
import math
import re
import shutil
import struct
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from vsem_eb_ss.core.schema import (
    BeamEvent,
    DetectorSimHit,
    ParticleSpecies,
    ProcessType,
    SEMImage,
    SimTrack,
    SimVertex,
    TrackFlag,
)
from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.geometry.volume import GeoManager, GeoNode
from vsem_eb_ss.materials.material import MaterialCategory
from vsem_eb_ss.pipeline.imaging import normalize_lut
from vsem_eb_ss.viz.scene3d import (
    SPECIES_COLORS,
    _extract_grid_field_data,
    _infer_mesh_color,
    _is_vacuum_like_name,
    _resolve_node_role,
    decimate_trajectory,
    resolve_volume_style,
)

ASSETS_DIR = Path(__file__).resolve().parent / "g10e_assets"

_VENDOR_SCRIPTS: tuple[str, ...] = (
    "vendor/three.min.js",
    "vendor/OrbitControls.js",
    "vendor/RoomEnvironment.js",
    "vendor/BufferGeometryUtils.js",
    "vendor/GLTFExporter.js",
)

_APP_SCRIPTS: tuple[str, ...] = (
    "chassis.js",
    "column.js",
    "engine.js",
    "icons.js",
    "viewer.js",
)

_CHAMBER_ROLES_DEFAULT: frozenset[VolumeRole] = frozenset(
    {
        VolumeRole.CHAMBER_WALL,
        VolumeRole.STAGE,
        VolumeRole.POLE_PIECE,
        VolumeRole.APERTURE,
        VolumeRole.DETECTOR,
        VolumeRole.DETECTOR_HOUSING,
    }
)


def _encode_png_rgba_or_gray(arr: np.ndarray) -> bytes:
    """Losslessly encode a 2D uint8 grayscale or 3D (H, W, 4) uint8 RGBA array as PNG bytes."""
    data = np.ascontiguousarray(arr, dtype=np.uint8)
    if data.ndim == 2:
        h, w = int(data.shape[0]), int(data.shape[1])
        color_type = 0  # grayscale
        scanlines = b"".join(b"\x00" + data[row].tobytes() for row in range(h))
    elif data.ndim == 3 and data.shape[2] == 4:
        h, w = int(data.shape[0]), int(data.shape[1])
        color_type = 6  # RGBA
        scanlines = b"".join(b"\x00" + data[row].tobytes() for row in range(h))
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 4) uint8 array, got {data.shape}")

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    idat = zlib.compress(scanlines, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _arr2d_to_b64_png(arr2d: np.ndarray, *, flip_y: bool = True) -> str:
    u8 = normalize_lut(arr2d, low_percentile=0.5, high_percentile=99.5, gamma=1.0, out_dtype=np.uint8)
    if flip_y and u8.ndim == 2 and u8.shape[0] > 1:
        u8 = np.flipud(u8)
    raw = _encode_png_rgba_or_gray(u8)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _field_slice_to_payload(field_source: Any) -> dict[str, Any] | None:
    if field_source is None:
        return None
    try:
        extracted = _extract_grid_field_data(field_source, "potential_V")
    except Exception:
        return None
    if extracted is None:
        return None
    grid, phi_3d, _ = extracted
    cx, cy, cz = grid.cell_centers()
    if phi_3d.size == 0:
        return None
    iy = int(len(cy) // 2)
    slice_xz = np.asarray(phi_3d[:, iy, :], dtype=np.float64).T  # shape (nz, nx)
    if slice_xz.shape[0] > 1:
        slice_xz = np.flipud(slice_xz)
    vmax = float(np.nanmax(np.abs(slice_xz)))
    if not np.isfinite(vmax) or vmax <= 1.0e-12:
        norm = np.full_like(slice_xz, 0.5, dtype=np.float64)
    else:
        norm = np.clip(0.5 + 0.5 * (slice_xz / vmax), 0.0, 1.0)

    # Diverging RdBu-style RGBA colormap
    h, w = norm.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    low = norm < 0.5
    u_low = norm * 2.0
    u_hi = (norm - 0.5) * 2.0
    rgba[..., 0] = np.where(low, 35.0 + 205.0 * u_low, 240.0 - 20.0 * u_hi).astype(np.uint8)
    rgba[..., 1] = np.where(low, 90.0 + 150.0 * u_low, 240.0 - 175.0 * u_hi).astype(np.uint8)
    rgba[..., 2] = np.where(low, 195.0 + 45.0 * u_low, 240.0 - 190.0 * u_hi).astype(np.uint8)
    rgba[..., 3] = 205
    raw = _encode_png_rgba_or_gray(rgba)
    return {
        "label": f"Potential φ (±{vmax:.2f} V)",
        "x_range_nm": [float(cx[0]), float(cx[-1])],
        "z_range_nm": [float(cz[0]), float(cz[-1])],
        "y_pos_nm": float(cy[iy]),
        "image_b64": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
    }


def _infer_specimen_layer_label(path: str, mat_name: str) -> str:
    leaf = path.strip("/").split("/")[-1]
    lower = leaf.lower()
    is_flt = "floating" in lower or "openmd" in lower or "isolatedpad" in lower or "openvia" in lower

    # Case 6: 5-Layer Non-Ideal 3D 6T-SRAM M0
    if lower.startswith("s5_m0"):
        return "S5_M0_Floating_PVC" if is_flt else "S5_M0_Cu"
    if lower.startswith("s4_via"):
        return "S4_VD_VG_Vias"
    if lower.startswith("s3_meol"):
        return "S3_MEOL_MD"
    if lower.startswith("s2_feol"):
        return "S2_FEOL_RMG"
    if lower.startswith("s1_sti"):
        return "S1_STI_Fins"
    if lower.startswith("s0_sub"):
        return "S0_Si_Bulk"

    # Case 5: 6T-SRAM MEOL Post-MG
    if lower.startswith(("l4_meol", "l5_meol")):
        if is_flt:
            return "L4_MEOL_Floating_OpenMD"
        if "sac_cap" in lower:
            return "L3_Si3N4_SAC_Cap"
        return "L4_MEOL_MD_VG_W"
    if lower.startswith("l3_sac"):
        if "short" in lower:
            return "L3_DOI_Buried_SAC_Short"
        if is_flt:
            return "L4_MEOL_Floating_OpenMD"
        if mat_name == "Si3N4":
            return "L3_Si3N4_SAC_Cap"
        return "L3_MEOL_Subsurface_W"
    if lower.startswith("l2_feol"):
        if mat_name == "W":
            return "L2_FEOL_RMG_W"
        if "epi" in lower or "sige" in mat_name.lower():
            return "L2_FEOL_SiGe_Epi"
        if mat_name == "Si":
            return "L1_Active_Si_Fins"
        return "L2_FEOL_Spacers_CMG"
    if lower.startswith("l1_sti"):
        return "L1_Active_Si_Fins"
    if lower.startswith("l0_sub"):
        return "L0_Si_Bulk"

    # Case 1: 11-Fin HKMG FinFET
    if lower.startswith(("ff3_", "ff1_", "ff2_", "ff0_")):
        if lower.startswith("ff0_"):
            return "FF0_Si_Bulk"
        if is_flt:
            return "FF3_Gate_Floating_PVC"
        if mat_name == "W":
            return "FF3_HKMG_W_Gates"
        if "epibridge" in lower:
            return "FF2_DOI_EpiBridge"
        if mat_name == "Si":
            return "FF2_Active_Si_Fins"
        return "FF3_Spacers_HfO2"

    # Case 2: 4-Tower Si/SiGe GAA Nanosheet
    if lower.startswith("gaa"):
        if lower.startswith("gaa0_"):
            return "GAA0_Si_Backing"
        if is_flt:
            return "GAA3_RMG_Floating_PVC"
        if mat_name == "W":
            return "GAA3_WrapAround_RMG_W"
        if "sige" in mat_name.lower() or "sige" in lower:
            return "GAA2_SiGe25_Superlattice"
        if mat_name == "Si":
            return "GAA1_Si_Nanosheets"
        return "GAA4_InnerSpacers_ONO"

    # Case 3: 5x5 HAR 40 nm Contact Array
    if lower.startswith("h4_hardmask"):
        return "H4_Si3N4_Chamfer_Rim"
    if lower.startswith(("h3_mainshaft", "h2_bottometch")):
        return "H3_HAR_SiO2_25Hole_Matrix"
    if lower.startswith("h1_landing"):
        return "H1_Floating_Blind_Pads" if is_flt else "H1_Grounded_Silicide_Pads"
    if lower.startswith("h0_sibulk"):
        return "H0_Si_Bulk"

    # Case 4: 11-Line BEOL Cu Dual-Damascene
    if lower.startswith(("b3_cmp", "b2_damascene")):
        return "B2_Floating_Cu_PVC" if is_flt else "B2_Damascene_Cu_Lines"
    if lower.startswith("b1_buried"):
        return "B1_Buried_Cu_Vias"
    if lower.startswith("b0_sub"):
        return "B0_Si_Bulk"

    # Case 7: Non-Ideal 3D FEOL CD-SEM Ortho Bars
    if lower.startswith("fcd3_"):
        return "FCD3_Floating_TiN_Bar" if is_flt else "FCD3_NonIdeal_TiN_Bars"
    if lower.startswith("fcd2_"):
        return "FCD2_SiO2_STI_Floor"
    if lower.startswith("fcd1_"):
        return "FCD1_Buried_W_Ref_Straps" if mat_name == "W" else "FCD0_Si_Bulk"
    if lower.startswith("fcd0_"):
        return "FCD0_Si_Bulk"

    # Case 8: Non-Ideal 3D BEOL CD-SEM Damascene Trenches
    if lower.startswith("bcd3_"):
        return "BCD3_3D_LowK_Damascene_Trenches"
    if lower.startswith("bcd2_"):
        return "BCD2_Si3N4_EtchStop"
    if lower.startswith("bcd1_"):
        return "BCD1_Floating_Buried_M0" if is_flt else "BCD1_Buried_M0_Cu_Rails"
    if lower.startswith("bcd0_"):
        return "BCD0_Si_Bulk"

    m_sram = re.match(r"^(S\d+_[A-Za-z0-9]+)", leaf)
    if m_sram:
        return m_sram.group(1)
    if "sub" in lower:
        return "0_Substrate"
    if "sti" in lower or "floor" in lower:
        return "1_STI_Floor"
    if "fin" in lower or "ns" in lower or "epi" in lower:
        return "2_Active_Fin_NS"
    if "gate" in lower or "hk" in lower or "spacer" in lower or "rmg" in lower:
        return "3_Gate_Stack"
    if "ild" in lower or "diel" in lower or "sac" in lower or "cap" in lower or "ox" in lower:
        return "4_Dielectric_ILD"
    if "via" in lower or "contact" in lower or "md" in lower or "vd" in lower or "vg" in lower:
        return "5_Contacts_Vias"
    if "m0" in lower or "m1" in lower or "line" in lower or "metal" in lower or "cu" in lower:
        return "6_Metal_Interconnect"
    return f"Layer_{mat_name}"


def _resolve_specimen_3d_style(node: GeoNode, path: str, layer: str, mat_name: str) -> tuple[str, float, str]:
    """Return (hex_color, opacity, role_tag) with high-contrast semantic palette across all 8 G10e cases."""
    leaf_low = path.strip("/").split("/")[-1].lower()
    mat = node.volume.medium.material
    is_flt = (
        bool(getattr(node.volume.medium, "is_floating_conductor", False))
        or ("floating" in leaf_low)
        or ("openmd" in leaf_low)
        or ("isolatedpad" in leaf_low)
        or ("openvia" in leaf_low)
    )
    is_doi = any(k in leaf_low for k in ("doi", "bridge", "unland", "short", "residue", "protrusion", "pinch"))

    # Floating PVC conductors across ALL 8 cases -> unmistakable coral-pink
    if is_flt:
        return "#ff5d73", 0.96, "SPECIMEN"

    # Case 8 sculpted 3D Low-k damascene trench heightfield & Case 7 STI floor
    if layer == "BCD3_3D_LowK_Damascene_Trenches":
        return "#5aa9d6", 0.84, "SPECIMEN"
    if layer == "BCD2_Si3N4_EtchStop":
        return "#38b2ac", 0.72, "SPECIMEN"
    if layer == "FCD2_SiO2_STI_Floor":
        return "#355070", 0.78, "SPECIMEN"
    if layer == "FCD3_NonIdeal_TiN_Bars":
        return "#f4b942", 0.95, "SPECIMEN"

    # Case 3 perforated 25-hole HAR oxide matrix & chamfered Si3N4 top rim
    if layer == "H3_HAR_SiO2_25Hole_Matrix":
        return "#6baed6", 0.36, "SPECIMEN"
    if layer == "H4_Si3N4_Chamfer_Rim":
        return "#38bdf8", 0.80, "SPECIMEN"
    if layer == "H1_Grounded_Silicide_Pads":
        return "#ffd166", 0.94, "SPECIMEN"

    # Copper interconnect layers (Cases 4, 6, 8)
    if mat_name == "Cu":
        if "via" in layer.lower() or layer.startswith("B1_"):
            return "#ffd166", 0.95, "SPECIMEN"
        return ("#ffae52" if is_doi else "#e88b4d"), 0.95, "SPECIMEN"

    # Tungsten layers separated clearly by vertical tier: Vias/Straps (gold) vs MEOL MD (sky-blue) vs FEOL Gate/RMG (violet)
    if mat_name == "W":
        if any(k in layer for k in ("S4_VD_VG", "FCD1_Buried_W")):
            return ("#ff9f1c" if is_doi else "#ffd166"), 0.95, "SPECIMEN"
        if any(k in layer for k in ("S3_MEOL", "L4_MEOL", "L3_MEOL", "L3_DOI_Buried_SAC_Short")):
            return ("#ffae52" if is_doi else "#4ea8de"), 0.94, "SPECIMEN"
        return ("#ffae52" if is_doi else "#a371f7"), 0.93, "SPECIMEN"

    # Si0.75Ge0.25 superlattice / epitaxial S/D (Cases 1, 2, 5, 6)
    if "sige" in mat_name.lower() or "epi" in leaf_low or "sige" in layer.lower():
        return ("#ffae52" if is_doi else "#39c5cf"), 0.92, "SPECIMEN"

    # Silicon fins / nanosheets (emerald) vs bulk substrate (deep slate)
    if mat_name == "Si":
        if any(k in layer for k in ("Bulk", "Backing", "0_Sub")):
            return "#2b3a4a", 0.88, "SPECIMEN"
        return "#3fb950", 0.92, "SPECIMEN"

    # Semi-transparent spacers / SAC caps / HfO2 liners so underlying gates & shorts remain visible
    if mat_name in ("Si3N4", "HfO2"):
        return "#52b788" if mat_name == "Si3N4" else "#94a3b8", 0.24, "SPECIMEN"

    color, opacity = resolve_volume_style(node)
    if mat.category == MaterialCategory.INSULATOR and mat_name in ("SiO2", "PMMA"):
        opacity = min(float(opacity), 0.28)
    return color, float(opacity), "SPECIMEN"


def _serialize_specimen_meshes(
    geometry: GeoManager | Mapping[str, trimesh.Trimesh] | None,
    *,
    resolution: int = 20,
    include_chamber_in_nano: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Extract and group specimen meshes into compact JSON dictionaries + lateral span in nm."""
    if geometry is None:
        return [], 240.0

    grouped_verts: dict[tuple[str, str, str, float, str], list[np.ndarray]] = defaultdict(list)
    grouped_faces: dict[tuple[str, str, str, float, str], list[np.ndarray]] = defaultdict(list)
    grouped_offsets: dict[tuple[str, str, str, float, str], int] = defaultdict(int)
    grouped_sample_name: dict[tuple[str, str, str, float, str], str] = {}
    bbox_min: np.ndarray | None = None
    bbox_max: np.ndarray | None = None
    ild_bg_bmin: np.ndarray | None = None
    ild_bg_bmax: np.ndarray | None = None

    def _accum_bounds(v: np.ndarray) -> None:
        nonlocal bbox_min, bbox_max
        if v.size == 0:
            return
        vmin = v.min(axis=0)
        vmax = v.max(axis=0)
        bbox_min = vmin if bbox_min is None else np.minimum(bbox_min, vmin)
        bbox_max = vmax if bbox_max is None else np.maximum(bbox_max, vmax)

    if isinstance(geometry, GeoManager):
        meshes = geometry.export_meshes(resolution=resolution)
        node_map = {n.physical_path: n for n in geometry.get_all_nodes()}
        for path, mesh in meshes.items():
            node = node_map.get(path)
            if node is None or node.parent is None:
                continue
            mat = node.volume.medium.material
            role = _resolve_node_role(node)
            if mat.category == MaterialCategory.VACUUM or role == VolumeRole.VACUUM:
                continue
            if not include_chamber_in_nano and role in _CHAMBER_ROLES_DEFAULT:
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if verts.size == 0 or faces.size == 0:
                continue
            _accum_bounds(verts)

            leaf_low = path.strip("/").split("/")[-1].lower()
            is_har_perforated = leaf_low.startswith(("h2_", "h3_", "h4_"))
            if (
                not is_har_perforated
                and "_bg_" in leaf_low
                and mat.category == MaterialCategory.INSULATOR
                and mat.name in ("SiO2", "PMMA")
            ):
                vmin = verts.min(axis=0)
                vmax = verts.max(axis=0)
                ild_bg_bmin = vmin if ild_bg_bmin is None else np.minimum(ild_bg_bmin, vmin)
                ild_bg_bmax = vmax if ild_bg_bmax is None else np.maximum(ild_bg_bmax, vmax)
                continue

            layer = _infer_specimen_layer_label(path, mat.name)
            color, opacity, role_tag = _resolve_specimen_3d_style(node, path, layer, mat.name)
            key = (layer, mat.name, color, round(float(opacity), 2), role_tag)
            off = grouped_offsets[key]
            grouped_verts[key].append(verts)
            grouped_faces[key].append(faces + off)
            grouped_offsets[key] = off + int(verts.shape[0])
            grouped_sample_name.setdefault(key, path.lstrip("/"))
    elif isinstance(geometry, Mapping):
        for idx, (name, mesh) in enumerate(geometry.items()):
            if _is_vacuum_like_name(str(name)):
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if verts.size == 0 or faces.size == 0:
                continue
            _accum_bounds(verts)
            color = _infer_mesh_color(str(name), idx, None)
            layer = _infer_specimen_layer_label(str(name), "Mesh")
            key = (layer, "Mesh", color, 0.88, "SPECIMEN")
            off = grouped_offsets[key]
            grouped_verts[key].append(verts)
            grouped_faces[key].append(faces + off)
            grouped_offsets[key] = off + int(verts.shape[0])
            grouped_sample_name.setdefault(key, str(name).lstrip("/"))

    if ild_bg_bmin is not None and ild_bg_bmax is not None:
        ext = np.maximum(0.2, ild_bg_bmax - ild_bg_bmin)
        ctr = 0.5 * (ild_bg_bmin + ild_bg_bmax)
        shell_tm = trimesh.creation.box(extents=ext)
        shell_tm.apply_translation(ctr)
        s_key = ("ILD_Dielectric", "SiO2", "#7fb3d5", 0.07, "ILD_SHELL")
        grouped_verts[s_key].append(np.asarray(shell_tm.vertices, dtype=np.float64))
        grouped_faces[s_key].append(np.asarray(shell_tm.faces, dtype=np.int64))
        grouped_sample_name[s_key] = "ILD_Dielectric_Shell"

    out_meshes: list[dict[str, Any]] = []
    for key in sorted(grouped_verts.keys(), key=lambda k: k[0]):
        layer, mat_name, color, opacity, role_tag = key
        v_all = np.vstack(grouped_verts[key])
        f_all = np.vstack(grouped_faces[key])
        out_meshes.append(
            {
                "name": grouped_sample_name[key],
                "layer": layer,
                "material": mat_name,
                "role": role_tag,
                "color": color,
                "opacity": opacity,
                "vertices": [round(float(x), 2) for x in v_all.ravel()],
                "faces": [int(i) for i in f_all.ravel()],
            }
        )

    if bbox_min is not None and bbox_max is not None:
        span_xy = float(max(bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1], 40.0))
    else:
        span_xy = 240.0
    return out_meshes, span_xy


def _serialize_tracks(
    tracks: Sequence[SimTrack] | None,
    *,
    max_tracks: int = 160,
    max_points_per_track: int = 80,
    z_clip_nm: float | None = None,
) -> list[dict[str, Any]]:
    if not tracks or max_tracks <= 0:
        return []
    by_sp: dict[ParticleSpecies, list[SimTrack]] = defaultdict(list)
    for trk in tracks:
        if trk.traj_pos_nm is None:
            continue
        pts = np.asarray(trk.traj_pos_nm, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] >= 2:
            by_sp[ParticleSpecies(int(trk.species))].append(trk)
    if not by_sp:
        return []

    total = sum(len(v) for v in by_sp.values())
    out: list[dict[str, Any]] = []
    for sp in sorted(by_sp.keys(), key=lambda s: int(s)):
        sp_list = by_sp[sp]
        if total <= max_tracks:
            chosen = sp_list
        else:
            quota = max(1, int(round(max_tracks * len(sp_list) / total)))
            idx = np.unique(np.linspace(0, len(sp_list) - 1, min(quota, len(sp_list)), dtype=np.int64))
            chosen = [sp_list[int(i)] for i in idx]

        polylines: list[list[float]] = []
        for trk in chosen:
            assert trk.traj_pos_nm is not None
            pts = decimate_trajectory(trk.traj_pos_nm, max_points=max_points_per_track)
            if z_clip_nm is not None:
                pts = _clip_polyline_to_envelope(
                    pts,
                    env_xy=float(z_clip_nm) * 2.0,
                    env_z_min=-float(z_clip_nm) * 2.0,
                    env_z_max=float(z_clip_nm),
                )
                if pts.shape[0] < 2:
                    continue
            polylines.append([round(float(x), 2) for x in pts.ravel()])
        out.append(
            {
                "species": sp.name,
                "color": SPECIES_COLORS.get(sp, "#87e6c7"),
                "count": len(chosen),
                "polylines": polylines,
            }
        )
    return out


_PROCESS_SHORT: dict[ProcessType, str] = {
    ProcessType.PRIMARY: "入射發射",
    ProcessType.ELASTIC: "Mott彈性散射",
    ProcessType.INELASTIC_PLASMON: "電漿子非彈散射",
    ProcessType.INELASTIC_IONIZATION: "內殼層游離",
    ProcessType.PHONON_ACOUSTIC: "聲學聲子散射",
    ProcessType.PHONON_LO: "Fröhlich光學聲子",
    ProcessType.POLARON_TRAP: "極化子自陷捕獲",
    ProcessType.BOUNDARY_CROSS: "界面司乃耳折射",
    ProcessType.SURFACE_BARRIER: "表面勢壘全反射",
    ProcessType.AUGER_EMIT: "鄂惹電子躍遷",
    ProcessType.XRAY_EMIT: "韌致/特徵X光",
    ProcessType.DETECTOR_HIT: "探測器捕捉",
    ProcessType.TERMINATED: "截止熱化吸收",
}

PHYSICS_LAW_CATALOG: dict[str, dict[str, str]] = {
    "PRIMARY": {
        "short": "入射發射",
        "name": "高斯電子束探針真空發射",
        "law": "相對論能量–動量關係 E_k=(γ−1)m_e c² + 高斯束斑相空間抽樣 + 真空 Lorentz 力 F=−e(E+v×B)",
        "interaction": "於鏡筒真空區無碰撞入射，受浸沒磁場與表面靜電場導引落向試片指定掃描點",
    },
    "ELASTIC": {
        "short": "Mott彈性散射",
        "name": "原子核庫侖場相對論彈性散射",
        "law": "Browning (1994) 相對論 Mott 彈性截面 σ_Mott(E,Z)∝Z^1.7 + Thomas–Fermi 屏蔽 Rutherford 角分佈",
        "interaction": "與固體原子核發生無能量損失 (ΔE=0) 大角度動量偏折，產生背向散射電子 (BSE) 與原子序 Z 襯度",
    },
    "INELASTIC_PLASMON": {
        "short": "電漿子非彈散射",
        "name": "價帶介電響應 / 集體電漿子激發",
        "law": "Penn 全光學演算法 (FPA) / Mermin–Drude–Lindhard 介電損失函數 Im[−1/ε(q,ω)] 非彈性自由程定律",
        "interaction": "激發金屬費米海或跨半導體/絕緣體能隙 (ΔE>E_g) 產生二次電子 (SE1/SE2/SE3)，並於固體留下 +e 電洞",
    },
    "INELASTIC_IONIZATION": {
        "short": "內殼層游離",
        "name": "原子內殼層電子雙體撞擊游離",
        "law": "Gryzinski (1965) 內殼層游離截面定律 σ_k(E)=N_k(πe⁴/E_b²)g(E/E_b)，嚴格門檻 E > E_b",
        "interaction": "高能電子擊出深層束縛殼層電子產生內殼層空穴，隨後依螢光產率 ω_f 分支觸發 Auger 或特徵 X 光",
    },
    "PHONON_ACOUSTIC": {
        "short": "聲學聲子散射",
        "name": "晶格聲學聲子準彈性動量弛豫",
        "law": "Schreiber–Fitting 變形勢 (Deformation Potential) 溫度相依聲學聲子散射定律",
        "interaction": "低能二次電子與晶格聲學波發生準各向同性散射並微幅熱化 (ΔE≈k_B T≈0.025 eV)，決定 SE 逃逸擴散步長",
    },
    "PHONON_LO_EMIT": {
        "short": "LO光學聲子發射",
        "name": "極性介電質縱光學聲子 (LO Phonon) 發射",
        "law": "Fröhlich 極性光學聲子耦合定律 (發射率 ∝ n_B(ħω_LO,T)+1，小角度前向偶極散射)",
        "interaction": "低能電子於極性非金屬 (SiO₂/Si₃N₄/HfO₂) 激發晶格極化振盪並損失量子能量 +ħω_LO",
    },
    "PHONON_LO_ABSORB": {
        "short": "LO光學聲子吸收",
        "name": "極性介電質熱縱光學聲子吸收",
        "law": "Fröhlich 極性光學聲子耦合 + Bose–Einstein 熱佔據律 n_B=[exp(ħω_LO/k_B T)−1]⁻¹",
        "interaction": "低能電子於極性非金屬吸收晶格熱聲子獲得能量 (ΔE=−ħω_LO)，純金屬因自由電子屏蔽不會發生",
    },
    "POLARON_TRAP": {
        "short": "極化子自陷捕獲",
        "name": "絕緣體極化子自陷 / 缺陷電荷捕獲消滅",
        "law": "Ganachaud–Mokrani 低能指數型極化子捕獲律 s_trap(E)=C_trap·exp(−γ_trap·E)",
        "interaction": "超低能電子於絕緣介電層內誘發局部晶格極化自陷並停止，沉積 −1e 負空間電荷形成電壓對比 (PVC)",
    },
    "BOUNDARY_CROSS": {
        "short": "界面司乃耳折射",
        "name": "異質界面量子勢壘穿透與電子光學折射",
        "law": "一維量子階梯勢壘穿透率 T=4k₁k₂/(k₁+k₂)² + 電子司乃耳定律 √E_a sinθ_a = √E_b sinθ_b (E_⊥>ΔU₀)",
        "interaction": "電子跨越固–真或異質材料界面，隨內電位差 ΔU₀ 加減動能並偏折出射角（決定表面 SE 逃逸錐）",
    },
    "SURFACE_BARRIER": {
        "short": "表面勢壘全反射",
        "name": "表面功函數 / 電子親和力勢壘量子反射",
        "law": "量子表面勢壘全反射與鏡面反射定律 d'=d−2(d·n)n（當法向動能 E_⊥ ≤ ΔU₀ 或穿透抽樣未過）",
        "interaction": "低能電子抵達固–真或高勢壘界面時因法向動能不足以克服功函數/親和力而被無損彈回材料內部",
    },
    "AUGER_EMIT": {
        "short": "鄂惹電子躍遷",
        "name": "內殼層空穴無輻射鄂惹 (Auger) 三電子放射",
        "law": "無輻射鄂惹弛豫分支律 P_Auger = 1 − ω_f(Z)，特徵動能 E_Auger ≈ E_K − 2E_L",
        "interaction": "外層電子填補內殼層電洞並將能量非輻射轉移予另一電子逸出，留下雙重正電洞",
    },
    "XRAY_EMIT": {
        "short": "韌致/特徵X光",
        "name": "原子核場韌致輻射 / 特徵 X 射線放射",
        "law": "Kramers / Bethe–Heitler 庫侖減速輻射截面定律 (σ_brem ∝ Z²/E) 與螢光產率分支律",
        "interaction": "高能電子受原子核強庫侖場減速或內殼層躍遷放射 X 射線光子",
    },
    "DET_INLENS": {
        "short": "In-Lens捕捉",
        "name": "鏡筒內 In-Lens / TTL 軸向浸沒探測捕捉",
        "law": "Glaser 軸對稱浸沒磁透鏡絕熱磁通導引 B(z) + 減速柵極高通能量濾波定律",
        "interaction": "近軸逸出之 SE1/SE2 與高仰角 BSE 沿磁力線螺旋上升穿過物鏡下極靴孔，命中鏡筒內環形感測器",
    },
    "DET_ETD": {
        "short": "ETD側向捕捉",
        "name": "Everhart–Thornley (+300V) 側向吸引捕捉",
        "law": "Yukawa 屏蔽球對稱吸引電場 E = −∇[V_grid(R/r)e^{−(r−R)/λ}] + Lorentz 軌跡偏折 + 10kV 閃爍倍增",
        "interaction": "逸出真空之低能二次電子受 +X 側 +300V 法拉第籠靜電場彎曲牽引，穿過開放格網命中閃爍體",
    },
    "DET_BSE_ANN": {
        "short": "環形BSE捕捉",
        "name": "Elluminator 四象限環形矽 PIN 背向散射捕捉",
        "law": "Kanaya–Okayama 鋁死層穿透門檻 + 矽耗盡區 Fano 統計電子–電洞對產率 μ=(E−E_dead)/3.6eV (F=0.115)",
        "interaction": "中高出射仰角 (25°–68°) 高能 BSE 直線飛入下極靴下方 A/B/C/D 扇區矽 PIN 晶片產生成分與形貌電流",
    },
    "DET_BSE_LOW": {
        "short": "低角BSE捕捉",
        "name": "前後側低仰角 (Grazing) 衛星矽 PIN 捕捉",
        "law": "掠角出射幾何立體角選擇 (10°–26°) + 矽 PIN 二極體 Fano 電荷收集定律",
        "interaction": "大角度掠射離開試片表面之高能 BSE 命中 ±Y 低角度衛星二極體，強化表面微凸起與側壁立體陰影襯度",
    },
    "TERMINATED": {
        "short": "截止熱化吸收",
        "name": "連續減速耗盡 / 低於逃逸門檻熱化吸收",
        "law": "固體最低傳播截止判據 E < E_cut（動能低於表面功函數/親和力勢壘）+ 電荷與能量守恆定律",
        "interaction": "電子於固體材料或腔壁極靴內經多次散射耗盡動能並熱化併入導帶/晶格，沉積 −1e 電荷",
    },
}

DETECTOR_FATE_GROUPS: tuple[str, ...] = (
    "det_inlens",
    "det_etd",
    "det_bse_annular",
    "det_bse_low",
)


def _estimate_sem_imaging_snr(arr2d: np.ndarray) -> float:
    """Estimate realistic SEM micrograph Contrast-to-Noise Ratio (ASTM E3060 / Immerkaer Laplacian)."""
    a = np.asarray(arr2d, dtype=np.float64)
    if a.ndim != 2 or a.size < 16 or not np.all(np.isfinite(a)):
        return 0.0
    p95, p05 = np.percentile(a, [95.0, 5.0])
    signal_span = float(p95 - p05)
    if signal_span <= 1.0e-15:
        return 0.0
    h, w = a.shape
    if h >= 4 and w >= 4:
        # 2D discrete Laplacian kernel [[1, -2, 1], [-2, 4, -2], [1, -2, 1]] suppresses smooth feature edges
        lap = (
            a[:-2, :-2] - 2.0 * a[:-2, 1:-1] + a[:-2, 2:]
            - 2.0 * a[1:-1, :-2] + 4.0 * a[1:-1, 1:-1] - 2.0 * a[1:-1, 2:]
            + a[2:, :-2] - 2.0 * a[2:, 1:-1] + a[2:, 2:]
        )
        sigma_n = float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(lap)) / 6.0)
    else:
        sigma_n = float(np.std(np.diff(a, axis=-1))) / np.sqrt(2.0)
    if sigma_n <= 1.0e-15:
        return 45.0
    return float(min(99.9, max(0.05, signal_span / sigma_n)))


def _clip_polyline_to_envelope(
    pts: np.ndarray,
    env_xy: float,
    env_z_min: float,
    env_z_max: float,
) -> np.ndarray:
    """Clip a 3D trajectory cleanly against the sample interaction bounding box, preserving exit slopes."""
    if pts.shape[0] < 2:
        return pts
    bmin = np.array([-env_xy, -env_xy, env_z_min], dtype=np.float64)
    bmax = np.array([env_xy, env_xy, env_z_max], dtype=np.float64)
    out: list[np.ndarray] = []

    for idx in range(pts.shape[0] - 1):
        p0 = pts[idx]
        p1 = pts[idx + 1]
        d = p1 - p0
        t0, t1 = 0.0, 1.0
        inside = True
        for ax in range(3):
            if abs(d[ax]) <= 1.0e-12:
                if p0[ax] < bmin[ax] or p0[ax] > bmax[ax]:
                    inside = False
                    break
            else:
                inv = 1.0 / d[ax]
                ta = (bmin[ax] - p0[ax]) * inv
                tb = (bmax[ax] - p0[ax]) * inv
                if ta > tb:
                    ta, tb = tb, ta
                t0 = max(t0, ta)
                t1 = min(t1, tb)
                if t0 > t1:
                    inside = False
                    break
        if not inside:
            continue
        pa = p0 + t0 * d
        pb = p0 + t1 * d
        if not out or float(np.linalg.norm(pa - out[-1])) > 1.0e-3:
            out.append(pa)
        if float(np.linalg.norm(pb - out[-1])) > 1.0e-3:
            out.append(pb)

    if len(out) >= 2:
        return np.vstack(out)
    # Track lies completely outside the local sample envelope (e.g., pole-piece SE3):
    # never squash onto box faces/ceiling!
    return np.empty((0, 3), dtype=np.float64)


def _kanaya_okayama_range_nm(
    energy_eV: float,
    z_eff: float = 14.0,
    a_eff: float = 28.09,
    density_g_cm3: float = 2.33,
) -> float:
    """Compute theoretical Kanaya–Okayama electron penetration range R_KO in nm."""
    e_keV = max(0.1, float(energy_eV) / 1000.0)
    z_c = max(1.0, float(z_eff))
    a_c = max(1.0, float(a_eff))
    rho_c = max(0.2, float(density_g_cm3))
    return float(27.6 * a_c * (e_keV**1.67) / (rho_c * (z_c**0.89)))


def _infer_point_surface_info(
    x_nm: float,
    y_nm: float,
    specimen_nodes: Sequence[GeoNode],
    default_z_max: float = 0.0,
) -> tuple[str, float, str, float, float, float]:
    """Infer topmost physical specimen structure, z_surf, and effective material parameters at (x_nm, y_nm)."""
    from vsem_eb_ss.geometry.shapes import Box, TessellatedMesh

    best_z = -1.0e18
    best_label = "Vacuum / Outside"
    best_mat = "Si"
    best_zeff = 14.0
    best_aeff = 28.09
    best_rho = 2.33
    for node in specimen_nodes:
        bmin, bmax = node.world_bounding_box()
        if not ((bmin[0] - 0.15) <= x_nm <= (bmax[0] + 0.15) and (bmin[1] - 0.15) <= y_nm <= (bmax[1] + 0.15)):
            continue
        shape = node.volume.shape
        z_cand: float | None = None
        if isinstance(shape, Box):
            z_cand = float(bmax[2])
        else:
            z_probe = float(bmax[2]) + 8.0
            p_loc = node.world_to_local_point(np.array([x_nm, y_nm, z_probe], dtype=np.float64))
            d_loc = node.world_to_local_dir(np.array([0.0, 0.0, -1.0], dtype=np.float64))
            if isinstance(shape, TessellatedMesh):
                t_hits, _ = shape._ray_intersect_faces(p_loc, d_loc)
                pos_t = t_hits[t_hits >= 0.0]
                if len(pos_t) > 0:
                    hit_w = node.local_to_world_point(p_loc + float(pos_t[0]) * d_loc)
                    z_cand = float(hit_w[2])
            else:
                ivs = shape.ray_intervals(p_loc, d_loc)
                if ivs:
                    hit_w = node.local_to_world_point(p_loc + float(ivs[0][0]) * d_loc)
                    z_cand = float(hit_w[2])
        if z_cand is not None and z_cand >= best_z:
            best_z = z_cand
            mat = node.volume.medium.material
            best_mat = mat.name
            best_zeff = float(mat.Z_eff) if float(mat.Z_eff) > 0 else 14.0
            best_aeff = float(getattr(mat, "A_eff", 2.0 * best_zeff)) or (2.0 * best_zeff)
            best_rho = float(mat.density_g_cm3) if float(mat.density_g_cm3) > 0 else 2.33
            short_name = node.volume.name.lstrip("/")
            if len(short_name) > 26:
                short_name = short_name[:25] + "…"
            best_label = f"{short_name} ({best_mat})"
    if best_z < -1.0e15:
        best_z = default_z_max
    return best_label, float(best_z), best_mat, best_zeff, best_aeff, best_rho


def _infer_point_structure_label(
    x_nm: float,
    y_nm: float,
    specimen_nodes: Sequence[GeoNode],
) -> str:
    """Infer the topmost physical specimen structure & material at (x_nm, y_nm)."""
    return _infer_point_surface_info(x_nm, y_nm, specimen_nodes)[0]


def _audit_single_vertex(
    proc: ProcessType,
    dE: float,
    vname: str,
    mat_meta: Mapping[str, Any],
    role: VolumeRole,
    fate_group: str,
) -> tuple[str, bool, str]:
    """Classify mechanism code and verify physical plausibility of an interaction at this material/location."""
    cat = str(mat_meta.get("category", "vacuum"))
    mname = str(mat_meta.get("name", "Vacuum"))
    z_eff = float(mat_meta.get("Z_eff", 0.0))
    eg = float(mat_meta.get("Eg_eV", 0.0))
    lo_hw = float(mat_meta.get("lo_eV", 0.0))
    min_eb = float(mat_meta.get("min_Eb_eV", 0.0))
    wf = float(mat_meta.get("wf_eV", 4.5))

    if proc == ProcessType.PRIMARY:
        ok = cat == "vacuum" or role == VolumeRole.VACUUM
        verdict = "合理：上方真空區無碰撞發射入射" if ok else f"異常：入射點位於非真空 {mname}"
        return "PRIMARY", ok, verdict

    if proc == ProcessType.ELASTIC:
        ok = cat != "vacuum" and abs(dE) <= 1.0e-4
        verdict = (
            f"合理：{mname}(Z={z_eff:.0f}) 實體彈性碰撞 ΔE=0"
            if ok
            else f"異常：{mname}({cat}) 彈性 ΔE={dE:.2f}eV"
        )
        return "ELASTIC", ok, verdict

    if proc == ProcessType.INELASTIC_PLASMON:
        ok = cat != "vacuum" and dE >= -1.0e-6
        band_note = f"Eg={eg:.1f}eV" if cat != "metal" and eg > 0 else "金屬費米海"
        verdict = (
            f"合理：{mname}({band_note}) 非彈激發 ΔE={dE:.1f}eV"
            if ok
            else f"異常：{mname}({cat}) 非彈散射不符"
        )
        return "INELASTIC_PLASMON", ok, verdict

    if proc == ProcessType.INELASTIC_IONIZATION:
        ok = cat != "vacuum" and (min_eb <= 0.0 or dE + 0.5 >= min_eb)
        verdict = (
            f"合理：{mname} 殼層游離 ΔE={dE:.1f}≥{min_eb:.1f}eV"
            if ok
            else f"異常：{mname} 游離 {dE:.1f}<{min_eb:.1f}eV"
        )
        return "INELASTIC_IONIZATION", ok, verdict

    if proc == ProcessType.PHONON_ACOUSTIC:
        ok = cat != "vacuum" and -1.0e-5 <= dE <= 0.2
        verdict = (
            f"合理：{mname} 晶格聲子弛豫 ΔE={dE:.3f}eV"
            if ok
            else f"異常：{mname}({cat}) 聲子 ΔE={dE:.3f}eV"
        )
        return "PHONON_ACOUSTIC", ok, verdict

    if proc == ProcessType.PHONON_LO:
        mech = "PHONON_LO_ABSORB" if dE < 0.0 else "PHONON_LO_EMIT"
        ok = cat not in ("vacuum", "metal") and lo_hw > 0.0
        act = f"吸熱聲子 {abs(dE):.3f}eV" if dE < 0.0 else f"發射LO聲子 {dE:.3f}eV"
        verdict = (
            f"合理：極性 {mname} {act}"
            if ok
            else f"異常：{mname}({cat}) 無極性LO聲子"
        )
        return mech, ok, verdict

    if proc == ProcessType.POLARON_TRAP:
        ok = cat == "insulator" and dE >= 0.0
        verdict = (
            f"合理：絕緣體 {mname}(Eg={eg:.1f}eV) 極化子自陷"
            if ok
            else f"異常：非絕緣體 {mname}({cat}) 極化子捕獲"
        )
        return "POLARON_TRAP", ok, verdict

    if proc == ProcessType.BOUNDARY_CROSS:
        ok = True
        verdict = f"合理：跨越 {mname} 界面折射 ΔU₀={dE:+.1f}eV"
        return "BOUNDARY_CROSS", ok, verdict

    if proc == ProcessType.SURFACE_BARRIER:
        ok = abs(dE) <= 1.0e-4
        verdict = (
            f"合理：{mname}(Φ≈{wf:.1f}eV) 勢壘鏡面全反射"
            if ok
            else f"異常：勢壘反射非零損耗 {dE:.2f}eV"
        )
        return "SURFACE_BARRIER", ok, verdict

    if proc == ProcessType.AUGER_EMIT:
        ok = cat != "vacuum"
        verdict = f"合理：{mname} 內殼層空穴鄂惹躍遷" if ok else "異常：真空鄂惹躍遷"
        return "AUGER_EMIT", ok, verdict

    if proc == ProcessType.XRAY_EMIT:
        ok = cat != "vacuum" and dE >= 0.0
        verdict = f"合理：{mname}(Z={z_eff:.0f}) X光放射" if ok else "異常：真空 X 光放射"
        return "XRAY_EMIT", ok, verdict

    if proc == ProcessType.DETECTOR_HIT:
        if fate_group == "det_etd":
            mech = "DET_ETD"
        elif fate_group == "det_bse_annular":
            mech = "DET_BSE_ANN"
        elif fate_group == "det_bse_low":
            mech = "DET_BSE_LOW"
        else:
            mech = "DET_INLENS"
        ok = role == VolumeRole.DETECTOR or "det" in vname.lower() or "scint" in vname.lower() or "bse" in vname.lower()
        verdict = (
            f"合理：命中探測器 {vname} 沉積 {dE:.1f}eV"
            if ok
            else f"異常：非探測器 {vname} 觸發命中"
        )
        return mech, ok, verdict

    ok = cat != "vacuum" or role in _CHAMBER_ROLES_DEFAULT or fate_group == "escaped_out"
    verdict = f"合理：於 {mname} 低於截止能量熱化吸收"
    return "TERMINATED", ok, verdict


def _summarize_depth_zone(
    depths: list[float],
    theory_lo: float,
    theory_hi: float,
    radii: list[float] | None = None,
) -> dict[str, Any]:
    if not depths:
        return {
            "count": 0,
            "med_nm": 0.0,
            "p90_nm": 0.0,
            "r_p90_nm": 0.0,
            "theory_nm": [round(theory_lo, 1), round(theory_hi, 1)],
        }
    arr = np.asarray(depths, dtype=np.float64)
    r_p90 = round(float(np.percentile(np.abs(np.asarray(radii, dtype=np.float64)), 90.0)), 2) if radii else 0.0
    return {
        "count": int(arr.size),
        "med_nm": round(float(np.median(arr)), 2),
        "p90_nm": round(float(np.percentile(arr, 90.0)), 2),
        "r_p90_nm": r_p90,
        "theory_nm": [round(theory_lo, 1), round(theory_hi, 1)],
    }


def _compute_interaction_volume_profile(
    classified_items: Sequence[Mapping[str, Any]],
    *,
    x0_nm: float,
    y0_nm: float,
    z_surf_nm: float,
    mat_name: str,
    z_eff: float,
    a_eff: float,
    density_g_cm3: float,
    node_info: Mapping[int, tuple[str, str, VolumeRole]],
    max_cloud_pts: int = 220,
    specimen_nodes: Sequence[GeoNode] = (),
) -> dict[str, Any]:
    """Compute quantitative Thermo Fisher / Kanaya–Okayama 5-zone interaction volume profile & 2D (r, z) cloud."""
    pe_energies: list[float] = []
    auger_esc_d: list[float] = []
    auger_esc_r: list[float] = []
    se_esc_d: list[float] = []
    se_esc_r: list[float] = []
    se_abs_d: list[float] = []
    bse_turn_d: list[float] = []
    bse_turn_r: list[float] = []
    char_ion_d: list[float] = []
    char_ion_r: list[float] = []
    brem_pe_d: list[float] = []
    pe_lat_r: list[float] = []
    n_pe = 0
    n_bse_esc = 0
    n_se_esc = 0
    n_se_gen = 0
    n_auger_esc = 0
    n_xray_char = 0
    n_xray_brem = 0

    # Cloud candidates: (priority_bucket, r_signed_nm, depth_nm, zone_code)
    # zone_code: 0=Auger_esc, 1=SE_esc, 2=BSE_turn, 3=CharXray_Ion, 4=Brem_PE_stop, 5=Internal_SE_abs
    cloud_by_zone: dict[int, list[list[float]]] = defaultdict(list)

    for info in classified_items:
        trk: SimTrack = info["trk"]
        if trk.traj_pos_nm is None:
            continue
        pts = np.asarray(trk.traj_pos_nm, dtype=np.float64)
        if pts.shape[0] < 1:
            continue
        raw_sp = ParticleSpecies(int(trk.species))
        fg = str(info["fate_group"])
        is_escaped_or_det = fg in DETECTOR_FATE_GROUPS or fg == "escaped_out" or bool(
            trk.flags & int(TrackFlag.ESCAPED | TrackFlag.DETECTED)
        )
        _, _, b_role = node_info.get(int(trk.origin_volume_id), ("Vacuum", "Vacuum", VolumeRole.VACUUM))
        if b_role in _CHAMBER_ROLES_DEFAULT:
            continue

        d_birth = max(0.0, float(z_surf_nm - pts[0, 2]))
        in_solid = pts[pts[:, 2] <= z_surf_nm + 0.5]
        if in_solid.shape[0] > 0:
            i_deep = int(np.argmin(in_solid[:, 2]))
            d_max = max(0.0, float(z_surf_nm - in_solid[i_deep, 2]))
            dx_deep = float(in_solid[i_deep, 0] - x0_nm)
            dy_deep = float(in_solid[i_deep, 1] - y0_nm)
            r_sign_deep = math.copysign(math.hypot(dx_deep, dy_deep), dx_deep if abs(dx_deep) >= 0.2 else (dy_deep or 1.0))
            r_lat_max = float(np.max(np.hypot(in_solid[:, 0] - x0_nm, in_solid[:, 1] - y0_nm)))
        else:
            d_max = d_birth
            r_sign_deep = 0.0
            r_lat_max = 0.0

        dx_b = float(pts[0, 0] - x0_nm)
        dy_b = float(pts[0, 1] - y0_nm)
        r_sign_b = math.copysign(math.hypot(dx_b, dy_b), dx_b if abs(dx_b) >= 0.2 else (dy_b or 1.0))

        if trk.generation == 0:
            n_pe += 1
            pe_energies.append(float(trk.initial_energy_eV))
            if d_max > 0.1:
                brem_pe_d.append(d_max)
                pe_lat_r.append(r_lat_max)
                if not (raw_sp == ParticleSpecies.BSE and is_escaped_or_det):
                    cloud_by_zone[4].append([round(r_sign_deep, 1), round(d_max, 1), 4])
            if raw_sp == ParticleSpecies.BSE and is_escaped_or_det:
                n_bse_esc += 1
                bse_turn_d.append(d_max)
                bse_turn_r.append(abs(r_sign_deep))
                cloud_by_zone[2].append([round(r_sign_deep, 1), round(d_max, 1), 2])
        elif raw_sp == ParticleSpecies.AUGER:
            if is_escaped_or_det:
                z_loc = (
                    _infer_point_surface_info(float(pts[0, 0]), float(pts[0, 1]), specimen_nodes, default_z_max=z_surf_nm)[1]
                    if (specimen_nodes and abs(r_sign_b) > 6.0)
                    else z_surf_nm
                )
                d_aug_loc = max(0.0, float(z_loc - pts[0, 2]))
                if float(pts[-1, 2]) > z_loc + 0.3 and d_aug_loc <= 6.0:
                    n_auger_esc += 1
                    auger_esc_d.append(d_aug_loc)
                    auger_esc_r.append(abs(r_sign_b))
                    cloud_by_zone[0].append([round(r_sign_b, 1), round(d_aug_loc, 1), 0])
                else:
                    char_ion_d.append(d_birth)
                    char_ion_r.append(abs(r_sign_b))
            else:
                char_ion_d.append(d_birth)
                char_ion_r.append(abs(r_sign_b))
        elif raw_sp == ParticleSpecies.XRAY_CHAR:
            n_xray_char += 1
            char_ion_d.append(d_birth)
            char_ion_r.append(abs(r_sign_b))
            cloud_by_zone[3].append([round(r_sign_b, 1), round(d_birth, 1), 3])
        elif raw_sp == ParticleSpecies.XRAY_BREM:
            n_xray_brem += 1
            brem_pe_d.append(d_birth)
            pe_lat_r.append(abs(r_sign_b))
            cloud_by_zone[4].append([round(r_sign_b, 1), round(d_birth, 1), 4])
        elif raw_sp in (ParticleSpecies.SE1, ParticleSpecies.SE2) and is_escaped_or_det and float(pts[-1, 2]) > z_surf_nm + 0.3:
            n_se_esc += 1
            n_se_gen += 1
            se_esc_d.append(d_birth)
            se_esc_r.append(abs(r_sign_b))
            cloud_by_zone[1].append([round(r_sign_b, 1), round(d_birth, 1), 1])
        elif raw_sp == ParticleSpecies.BSE and is_escaped_or_det:
            n_bse_esc += 1
            bse_turn_d.append(d_max)
            bse_turn_r.append(abs(r_sign_deep))
            cloud_by_zone[2].append([round(r_sign_deep, 1), round(d_max, 1), 2])
        else:
            # Absorbed internal specimen cascade electron (generated inside teardrop, re-absorbed before surface!)
            n_se_gen += 1
            if d_birth > 0.05:
                se_abs_d.append(d_birth)
                cloud_by_zone[5].append([round(r_sign_b, 1), round(d_birth, 1), 5])

        # Also harvest inner-shell ionization vertices for Characteristic X-ray / Auger excitation bulb
        for vx in info.get("v_list", ()):
            if vx.process_type == ProcessType.INELASTIC_IONIZATION:
                _, _, v_role = node_info.get(int(vx.volume_id), ("Vacuum", "Vacuum", VolumeRole.VACUUM))
                if v_role == VolumeRole.SPECIMEN:
                    dv = max(0.0, float(z_surf_nm - vx.pos_nm[2]))
                    char_ion_d.append(dv)
                    dxv = float(vx.pos_nm[0] - x0_nm)
                    dyv = float(vx.pos_nm[1] - y0_nm)
                    rsv = math.copysign(math.hypot(dxv, dyv), dxv if abs(dxv) >= 0.2 else (dyv or 1.0))
                    char_ion_r.append(abs(rsv))
                    cloud_by_zone[3].append([round(rsv, 1), round(dv, 1), 3])

    e0_eV = float(np.median(pe_energies)) if pe_energies else 2000.0
    r_ko = _kanaya_okayama_range_nm(e0_eV, z_eff=z_eff, a_eff=a_eff, density_g_cm3=density_g_cm3)

    z_auger = _summarize_depth_zone(auger_esc_d, 0.3, min(6.0, max(2.5, 0.06 * r_ko)), radii=auger_esc_r)
    z_se = _summarize_depth_zone(se_esc_d, 0.5, min(18.0, max(4.5, 0.14 * r_ko)), radii=se_esc_r)
    z_bse = _summarize_depth_zone(bse_turn_d, max(2.0, 0.06 * r_ko), max(12.0, 0.52 * r_ko), radii=bse_turn_r)
    z_char = _summarize_depth_zone(char_ion_d, max(2.5, 0.10 * r_ko), max(16.0, 0.76 * r_ko), radii=char_ion_r)
    z_brem = _summarize_depth_zone(brem_pe_d, max(4.0, 0.18 * r_ko), max(22.0, 1.05 * r_ko), radii=pe_lat_r)

    lat_p90 = round(float(np.percentile(pe_lat_r, 90.0)), 2) if pe_lat_r else round(0.42 * r_ko, 2)
    depth_p95 = round(float(np.percentile(brem_pe_d, 95.0)), 2) if brem_pe_d else round(0.85 * r_ko, 2)
    aspect = round(lat_p90 / max(2.0, depth_p95), 2)
    shape_class = (
        "梨形淚滴狀 (Pear / Teardrop · 低-中原子序深穿透)"
        if (z_eff < 24.0 and aspect < 1.18)
        else "寬扁半球狀 (Hemispherical Dome · 高原子序強背散射)"
    )

    # Sample balanced 2D (r_signed_nm, depth_nm, zone_code) cross-section scatter cloud
    rz_cloud: list[list[float]] = []
    zone_quotas = [(0, 18), (1, 44), (2, 46), (3, 30), (4, 48), (5, max(24, max_cloud_pts - 186))]
    for zc, q in zone_quotas:
        pts_z = cloud_by_zone.get(zc, [])
        if not pts_z:
            continue
        if len(pts_z) <= q:
            rz_cloud.extend(pts_z)
        else:
            idxs = np.unique(np.linspace(0, len(pts_z) - 1, q, dtype=np.int64))
            rz_cloud.extend(pts_z[int(i)] for i in idxs)
    rz_cloud = rz_cloud[:max_cloud_pts]

    eta_bse = round(n_bse_esc / max(1, n_pe), 3)
    delta_se = round(n_se_esc / max(1, n_pe), 3)
    reabs_pct = round(100.0 * max(0, n_se_gen - n_se_esc) / max(1, n_se_gen), 1)

    auger_med = z_auger["med_nm"]
    se_med = z_se["med_nm"]
    bse_med = z_bse["med_nm"]
    char_med = z_char["med_nm"]
    char_p90 = z_char["p90_nm"]
    pe_p90 = z_brem["p90_nm"]
    order_ok = True
    if z_auger["count"] >= 2 and z_bse["count"] >= 3:
        order_ok = order_ok and (auger_med <= bse_med + 1.0)
    if z_se["count"] >= 3 and z_bse["count"] >= 3:
        order_ok = order_ok and (se_med <= bse_med + 1.5)
    if z_se["count"] >= 3 and z_char["count"] >= 3:
        order_ok = order_ok and (se_med <= char_p90 + 1.5)
    if z_char["count"] >= 3 and z_brem["count"] >= 3:
        order_ok = order_ok and (char_med <= pe_p90 + 3.0)
    if z_bse["count"] >= 3 and z_brem["count"] >= 3:
        order_ok = order_ok and (bse_med <= pe_p90 + 2.5)

    return {
        "material": mat_name,
        "Z_eff": round(z_eff, 1),
        "density_g_cm3": round(density_g_cm3, 2),
        "beam_energy_eV": round(e0_eV, 0),
        "z_surf_nm": round(z_surf_nm, 1),
        "r_ko_nm": round(r_ko, 1),
        "max_depth_p95_nm": depth_p95,
        "lateral_p90_nm": lat_p90,
        "aspect_ratio": aspect,
        "shape_class": shape_class,
        "n_pe": n_pe,
        "bse_yield_eta": eta_bse,
        "se_yield_delta": delta_se,
        "n_se_generated": n_se_gen,
        "n_se_escaped": n_se_esc,
        "se_reabsorption_pct": reabs_pct,
        "n_auger_escaped": n_auger_esc,
        "n_xray_char": n_xray_char,
        "n_xray_brem": n_xray_brem,
        "depth_order_valid": bool(order_ok),
        "zones": {
            "auger": z_auger,
            "se": z_se,
            "bse": z_bse,
            "char_xray": z_char,
            "continuum_teardrop": z_brem,
        },
        "rz_cloud": rz_cloud,
    }


def _serialize_interaction_data(
    geometry: GeoManager | Mapping[str, trimesh.Trimesh] | None,
    tracks: Sequence[SimTrack] | None,
    *,
    beam_events: Sequence[BeamEvent] | None = None,
    vertices: Sequence[SimVertex] | None = None,
    detector_hits: Sequence[DetectorSimHit] | None = None,
    span_nm: float = 240.0,
    max_tracks: int = 1560,
    max_points_per_track: int = 16,
) -> dict[str, Any] | None:
    """Serialize scan-point-resolved electron lifecycle, Thermo Fisher interaction volume & physics law audit."""
    if not tracks:
        return None

    node_info: dict[int, tuple[str, str, VolumeRole]] = {}
    material_catalog: dict[str, dict[str, Any]] = {
        "Vacuum": {
            "name": "Vacuum",
            "category": "vacuum",
            "Z_eff": 0.0,
            "A_eff": 0.0,
            "density": 0.0,
            "Eg_eV": 0.0,
            "EF_eV": 0.0,
            "wf_eV": 0.0,
            "plasmon_eV": 0.0,
            "lo_eV": 0.0,
            "min_Eb_eV": 0.0,
        }
    }
    specimen_nodes: list[GeoNode] = []
    spec_z_mins: list[float] = []
    spec_z_maxs: list[float] = []
    spec_xy_max: float = max(80.0, 0.5 * span_nm)

    if isinstance(geometry, GeoManager):
        for n in geometry.get_all_nodes():
            role = _resolve_node_role(n)
            mat = n.volume.medium.material
            node_info[int(n.node_id)] = (n.volume.name, mat.name, role)
            if mat.name not in material_catalog:
                min_eb = (
                    min(float(sh.binding_energy_eV) for sh in mat.inner_shells)
                    if getattr(mat, "inner_shells", ())
                    else 0.0
                )
                zeff_v = float(mat.Z_eff)
                aeff_v = float(getattr(mat, "A_eff", 2.0 * zeff_v)) or (2.0 * zeff_v)
                material_catalog[mat.name] = {
                    "name": mat.name,
                    "category": str(mat.category.value),
                    "Z_eff": round(zeff_v, 2),
                    "A_eff": round(aeff_v, 2),
                    "density": round(float(mat.density_g_cm3), 3),
                    "Eg_eV": round(float(mat.band_gap_eV), 2),
                    "EF_eV": round(float(mat.fermi_energy_eV), 2),
                    "wf_eV": round(float(mat.work_function_eV or mat.electron_affinity_eV), 2),
                    "plasmon_eV": round(float(mat.plasmon_energy_eV), 2),
                    "lo_eV": round(float(mat.lo_phonon_energy_eV), 4),
                    "min_Eb_eV": round(min_eb, 2),
                }
            if role == VolumeRole.SPECIMEN and mat.category != MaterialCategory.VACUUM:
                specimen_nodes.append(n)
                bmin, bmax = n.world_bounding_box()
                spec_z_mins.append(float(bmin[2]))
                spec_z_maxs.append(float(bmax[2]))
                spec_xy_max = max(
                    spec_xy_max,
                    abs(float(bmin[0])),
                    abs(float(bmax[0])),
                    abs(float(bmin[1])),
                    abs(float(bmax[1])),
                )

    spec_z_min = min(spec_z_mins) if spec_z_mins else -120.0
    spec_z_max = max(spec_z_maxs) if spec_z_maxs else 45.0
    env_xy = max(115.0, min(spec_xy_max * 1.08, max(span_nm * 0.62, 160.0)))
    env_z_min = spec_z_min - 18.0
    env_z_max = max(spec_z_max + 70.0, 95.0)

    # 1. Group primary beam scan points & map event_id -> scan_point_id
    event_to_pt: dict[int, int] = {}
    scan_points: list[dict[str, Any]] = []
    pt_surf_meta: dict[int, tuple[float, str, float, float, float]] = {}
    if beam_events:
        px_groups: dict[tuple[int, int], list[BeamEvent]] = defaultdict(list)
        for ev in beam_events:
            px_groups[(int(ev.pixel_ix), int(ev.pixel_iy))].append(ev)
        # Sort pixel keys so (0, 0) is strictly Scan Point #0
        for pt_id, (ix, iy) in enumerate(sorted(px_groups.keys(), key=lambda k: (k[1], k[0]))):
            evs = px_groups[(ix, iy)]
            x_nm = float(np.mean([float(e.pos_nm[0]) for e in evs]))
            y_nm = float(np.mean([float(e.pos_nm[1]) for e in evs]))
            for e in evs:
                event_to_pt[int(e.event_id)] = pt_id
            s_lbl, z_s, m_nm, z_ef, a_ef, rho_v = _infer_point_surface_info(
                x_nm, y_nm, specimen_nodes, default_z_max=spec_z_max
            )
            pt_surf_meta[pt_id] = (z_s, m_nm, z_ef, a_ef, rho_v)
            scan_points.append(
                {
                    "id": pt_id,
                    "ix": ix,
                    "iy": iy,
                    "x_nm": round(x_nm, 2),
                    "y_nm": round(y_nm, 2),
                    "z_surf_nm": round(z_s, 2),
                    "n_pe": len(evs),
                    "structure": s_lbl,
                    "n_tracks": 0,
                    "n_detected": 0,
                    "n_absorbed": 0,
                    "n_escaped": 0,
                    "det_counts": {fg: 0 for fg in DETECTOR_FATE_GROUPS},
                }
            )
    else:
        ev_coords: dict[int, tuple[float, float]] = {}
        for trk in tracks:
            if trk.generation == 0 and trk.traj_pos_nm is not None and trk.traj_pos_nm.shape[0] >= 1:
                ev_coords.setdefault(
                    int(trk.event_id),
                    (float(trk.traj_pos_nm[0, 0]), float(trk.traj_pos_nm[0, 1])),
                )
        pt_groups: dict[tuple[float, float], list[int]] = defaultdict(list)
        for ev_id, (x0, y0) in ev_coords.items():
            pt_groups[(round(x0, 1), round(y0, 1))].append(ev_id)
        for pt_id, ((rx, ry), ev_ids) in enumerate(pt_groups.items()):
            for eid in ev_ids:
                event_to_pt[eid] = pt_id
            s_lbl, z_s, m_nm, z_ef, a_ef, rho_v = _infer_point_surface_info(
                float(rx), float(ry), specimen_nodes, default_z_max=spec_z_max
            )
            pt_surf_meta[pt_id] = (z_s, m_nm, z_ef, a_ef, rho_v)
            scan_points.append(
                {
                    "id": pt_id,
                    "ix": pt_id,
                    "iy": 0,
                    "x_nm": float(rx),
                    "y_nm": float(ry),
                    "z_surf_nm": round(z_s, 2),
                    "n_pe": len(ev_ids),
                    "structure": s_lbl,
                    "n_tracks": 0,
                    "n_detected": 0,
                    "n_absorbed": 0,
                    "n_escaped": 0,
                    "det_counts": {fg: 0 for fg in DETECTOR_FATE_GROUPS},
                }
            )

    if not scan_points:
        s_lbl, z_s, m_nm, z_ef, a_ef, rho_v = _infer_point_surface_info(
            0.0, 0.0, specimen_nodes, default_z_max=spec_z_max
        )
        pt_surf_meta[0] = (z_s, m_nm, z_ef, a_ef, rho_v)
        scan_points.append(
            {
                "id": 0,
                "ix": 0,
                "iy": 0,
                "x_nm": 0.0,
                "y_nm": 0.0,
                "z_surf_nm": round(z_s, 2),
                "n_pe": 1,
                "structure": s_lbl,
                "n_tracks": 0,
                "n_detected": 0,
                "n_absorbed": 0,
                "n_escaped": 0,
                "det_counts": {fg: 0 for fg in DETECTOR_FATE_GROUPS},
            }
        )

    # 2. Index detector hits & simulation vertices by track_id
    hits_by_track: dict[int, DetectorSimHit] = {}
    if detector_hits:
        for hit in detector_hits:
            hits_by_track.setdefault(int(hit.track_id), hit)

    vtx_by_track: dict[int, list[SimVertex]] = defaultdict(list)
    if vertices:
        for vtx in vertices:
            vtx_by_track[int(vtx.track_id)].append(vtx)

    # 3. Classify every specimen-relevant track (excluding internal chamber-wall sub-cascades that never enter vacuum)
    raw_valid_tracks: list[SimTrack] = []
    for trk in tracks:
        if trk.traj_pos_nm is None:
            continue
        pts = np.asarray(trk.traj_pos_nm, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] >= 2:
            raw_valid_tracks.append(trk)

    if not raw_valid_tracks:
        return None

    fate_totals: dict[str, int] = defaultdict(int)
    species_totals: dict[str, int] = defaultdict(int)
    classified: dict[int, dict[str, Any]] = {}
    chamber_internal_thermalized = 0
    valid_tracks: list[SimTrack] = []

    for trk in raw_valid_tracks:
        tid = int(trk.track_id)
        sp = ParticleSpecies(int(trk.species))
        pt_id = event_to_pt.get(int(trk.event_id), 0)
        if pt_id >= len(scan_points):
            pt_id = 0
        assert trk.traj_pos_nm is not None
        pts = np.asarray(trk.traj_pos_nm, dtype=np.float64)
        end_pt = pts[-1]
        v_list = vtx_by_track.get(tid, [])
        hit = hits_by_track.get(tid)

        b_vname, b_mat, b_role = node_info.get(
            int(trk.origin_volume_id), ("Vacuum", "Vacuum", VolumeRole.VACUUM)
        )
        end_vol_id = int(v_list[-1].volume_id) if v_list else int(trk.origin_volume_id)
        e_vname, e_mat, e_role = node_info.get(end_vol_id, ("Vacuum", "Vacuum", VolumeRole.VACUUM))

        # Exclude sub-cascade electrons both born AND immediately thermalized inside chamber walls/pole-piece
        # so they don't masquerade as specimen SE3 or escaped specimen electrons.
        if (
            trk.generation > 0
            and b_role in _CHAMBER_ROLES_DEFAULT
            and e_role in _CHAMBER_ROLES_DEFAULT
            and sp == ParticleSpecies.ABSORBED
            and hit is None
            and not bool(trk.flags & int(TrackFlag.DETECTED | TrackFlag.ESCAPED))
        ):
            chamber_internal_thermalized += 1
            continue

        valid_tracks.append(trk)
        b_vname = b_vname.lstrip("/")
        e_vname = e_vname.lstrip("/")
        if trk.generation == 0:
            birth_proc = "一次電子束入射 (Primary)"
        elif sp == ParticleSpecies.AUGER:
            birth_proc = f"鄂惹電子放射 ({b_vname} · {b_mat})"
        elif sp in (ParticleSpecies.XRAY_CHAR, ParticleSpecies.XRAY_BREM):
            birth_proc = f"X光放射 ({b_vname} · {b_mat})"
        elif sp == ParticleSpecies.SE3 or b_role in _CHAMBER_ROLES_DEFAULT:
            birth_proc = f"極靴/腔壁二次激發 ({b_vname})"
        else:
            birth_proc = f"游離散射二次電子 ({b_vname} · {b_mat})"

        det_id: int | None = None
        seg_id: int | None = None
        hit_energy_eV: float | None = None
        tof_ns: float | None = None

        if hit is not None or bool(trk.flags & int(TrackFlag.DETECTED)):
            if hit is not None:
                det_id = int(hit.detector_id)
                seg_id = int(hit.segment_id)
                hit_energy_eV = round(float(hit.entry_energy_eV), 2)
                tof_ns = round(float(hit.tof_ns), 3)
            if det_id == 1:
                fate = "det_inlens"
                fate_group = "det_inlens"
                det_label = "In-Lens / TTL 鏡筒內探測器"
            elif det_id == 0:
                fate = "det_etd"
                fate_group = "det_etd"
                det_label = "ETD 側向二次電子探測器 (+300V)"
            elif det_id == 2:
                if seg_id is not None and 0 <= seg_id < 4:
                    q_tag = ("A", "B", "C", "D")[seg_id]
                    fate = f"det_bse_q{seg_id}"
                    fate_group = "det_bse_annular"
                    det_label = f"環形 BSE 扇區 {q_tag} (Q{seg_id})"
                elif seg_id == 4:
                    fate = "det_bse_front"
                    fate_group = "det_bse_low"
                    det_label = "前側低角度 BSE 探測器 (+Y)"
                elif seg_id == 5:
                    fate = "det_bse_rear"
                    fate_group = "det_bse_low"
                    det_label = "後側低角度 BSE 探測器 (−Y)"
                else:
                    fate = "det_bse_other"
                    fate_group = "det_bse_annular"
                    det_label = f"BSE 區段 {seg_id}"
            else:
                fate = "det_other"
                fate_group = "det_inlens"
                det_label = "探測器命中吸收"
            scan_points[pt_id]["n_detected"] += 1
            if fate_group in scan_points[pt_id]["det_counts"]:
                scan_points[pt_id]["det_counts"][fate_group] += 1
        elif bool(trk.flags & int(TrackFlag.TRAPPED)):
            fate = "trapped"
            fate_group = "absorbed_specimen"
            det_label = f"絕緣層極化子捕獲消滅 ({e_vname} · {e_mat})"
            scan_points[pt_id]["n_absorbed"] += 1
        elif (e_role == VolumeRole.SPECIMEN and float(end_pt[2]) <= spec_z_max + 2.0) or (
            float(end_pt[2]) <= spec_z_max + 0.5
            and abs(float(end_pt[0])) <= spec_xy_max + 1.0
            and abs(float(end_pt[1])) <= spec_xy_max + 1.0
            and not bool(trk.flags & int(TrackFlag.ESCAPED))
        ):
            fate = "absorbed_specimen"
            fate_group = "absorbed_specimen"
            det_label = f"試片內能量耗盡吸收 ({e_vname} · {e_mat})"
            scan_points[pt_id]["n_absorbed"] += 1
        elif e_role in _CHAMBER_ROLES_DEFAULT:
            fate = "escaped_chamber"
            fate_group = "escaped_out"
            det_label = f"逸出試片後撞擊腔壁/極靴 ({e_vname})"
            scan_points[pt_id]["n_escaped"] += 1
        else:
            fate = "escaped_out"
            fate_group = "escaped_out"
            det_label = "跑出探測範圍外 (未命中探測器)"
            scan_points[pt_id]["n_escaped"] += 1

        if sp == ParticleSpecies.ABSORBED:
            if trk.generation == 0:
                sp_name = "PE" if fate_group == "absorbed_specimen" else "BSE"
            elif b_role in _CHAMBER_ROLES_DEFAULT:
                sp_name = "SE3"
            else:
                d_birth_nm = max(0.0, float(scan_points[pt_id]["z_surf_nm"]) - float(pts[0, 2]))
                sp_name = "SE1" if (trk.generation == 1 and d_birth_nm <= 5.0) else "SE2"
        elif sp in (ParticleSpecies.XRAY_CHAR, ParticleSpecies.XRAY_BREM):
            sp_name = sp.name
        else:
            sp_name = sp.name

        scan_points[pt_id]["n_tracks"] += 1
        fate_totals[fate_group] += 1
        species_totals[sp_name] += 1

        classified[tid] = {
            "trk": trk,
            "pt": pt_id,
            "sp": sp_name,
            "fate": fate,
            "fate_group": fate_group,
            "det_label": det_label,
            "det_id": det_id,
            "seg_id": seg_id,
            "hit_e": hit_energy_eV,
            "tof_ns": tof_ns,
            "birth_mat": b_mat,
            "birth_vol": b_vname,
            "birth_proc": birth_proc,
            "end_mat": e_mat,
            "end_vol": e_vname,
            "v_list": v_list,
        }

    if not valid_tracks:
        return None

    children_map: dict[int, list[int]] = defaultdict(list)
    for t in valid_tracks:
        if t.parent_track_id >= 0 and int(t.parent_track_id) in classified:
            children_map[int(t.parent_track_id)].append(int(t.track_id))

    # Compute per-point & overall Thermo Fisher / Kanaya–Okayama Interaction Volume stratification
    items_by_pt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for info in classified.values():
        items_by_pt[int(info["pt"])].append(info)

    for sp_pt in scan_points:
        pid_k = int(sp_pt["id"])
        z_s, m_nm, z_ef, a_ef, rho_v = pt_surf_meta.get(pid_k, (spec_z_max, "Si", 14.0, 28.09, 2.33))
        cloud_cap = 320 if pid_k == 0 else 110
        sp_pt["interaction_volume"] = _compute_interaction_volume_profile(
            items_by_pt.get(pid_k, ()),
            x0_nm=float(sp_pt["x_nm"]),
            y0_nm=float(sp_pt["y_nm"]),
            z_surf_nm=z_s,
            mat_name=m_nm,
            z_eff=z_ef,
            a_eff=a_ef,
            density_g_cm3=rho_v,
            node_info=node_info,
            max_cloud_pts=cloud_cap,
            specimen_nodes=specimen_nodes,
        )

    z_s0, m_nm0, z_ef0, a_ef0, rho_v0 = pt_surf_meta.get(0, (spec_z_max, "Si", 14.0, 28.09, 2.33))
    overall_iv = _compute_interaction_volume_profile(
        list(classified.values()),
        x0_nm=float(scan_points[0]["x_nm"]),
        y0_nm=float(scan_points[0]["y_nm"]),
        z_surf_nm=z_s0,
        mat_name=m_nm0,
        z_eff=z_ef0,
        a_eff=a_ef0,
        density_g_cm3=rho_v0,
        node_info=node_info,
        max_cloud_pts=260,
        specimen_nodes=specimen_nodes,
    )
    # Use Point #0's coherent single-beam rz_cloud for the overall reference cloud so lateral r isn't smeared across multiple scan points
    if scan_points and scan_points[0].get("interaction_volume", {}).get("rz_cloud"):
        overall_iv["rz_cloud"] = scan_points[0]["interaction_volume"]["rz_cloud"]

    # 4. Genealogy-preserving, Point-#0 dense interaction-volume showcase & per-(point, detector) stratified selection
    clipped_by_tid: dict[int, np.ndarray] = {}
    for tid, info in classified.items():
        raw_pts = np.asarray(info["trk"].traj_pos_nm, dtype=np.float64)
        clip_pts = _clip_polyline_to_envelope(raw_pts, env_xy, env_z_min, env_z_max)
        if clip_pts.shape[0] >= 2:
            clipped_by_tid[tid] = clip_pts

    eligible_classified = {tid: info for tid, info in classified.items() if tid in clipped_by_tid}
    if len(eligible_classified) <= max_tracks:
        selected_ids = sorted(eligible_classified.keys())
    else:
        chosen_set: set[int] = set()

        def _add_with_ancestors(cand_tid: int, limit: int) -> None:
            chain: list[int] = []
            cur = cand_tid
            guard = 0
            while cur >= 0 and cur in eligible_classified and cur not in chosen_set and guard < 10:
                chain.append(cur)
                cur = int(eligible_classified[cur]["trk"].parent_track_id)
                guard += 1
            for anc_id in reversed(chain):
                if len(chosen_set) < limit or anc_id == cand_tid:
                    chosen_set.add(anc_id)

        # Group detected tracks by (pt_id, detector_fate_group)
        det_buckets: dict[tuple[int, str], list[int]] = defaultdict(list)
        for tid, info in eligible_classified.items():
            fg = str(info["fate_group"])
            if fg in DETECTOR_FATE_GROUPS:
                det_buckets[(int(info["pt"]), fg)].append(tid)

        # Priority A: Guarantee at least 3 tracks per (scan_point, detector) pair across ALL scan points first
        det_keys = sorted(det_buckets.keys())
        det_cursors = {k: 0 for k in det_keys}
        for _round in range(3):
            for k in det_keys:
                lst = det_buckets[k]
                idx = det_cursors[k]
                while idx < len(lst) and lst[idx] in chosen_set:
                    idx += 1
                if idx < len(lst) and len(chosen_set) < max_tracks:
                    _add_with_ancestors(lst[idx], max_tracks)
                    idx += 1
                det_cursors[k] = idx

        # Priority A2: Dense Scan Point #0 Interaction Volume Showcase (~44% of max_tracks at Point #0!)
        if len(scan_points) >= 2 and max_tracks >= 400:
            pt0_target = min(max_tracks - 120, len(chosen_set) + int(round(max_tracks * 0.42)))
            pt0_groups: dict[str, list[int]] = defaultdict(list)
            for tid, info in eligible_classified.items():
                if int(info["pt"]) == 0 and tid not in chosen_set:
                    sp_k = str(info["sp"])
                    if sp_k in ("PE", "BSE"):
                        pt0_groups["0_primary_bse"].append(tid)
                    elif sp_k in ("AUGER", "XRAY_CHAR", "XRAY_BREM"):
                        pt0_groups["1_auger_xray"].append(tid)
                    elif sp_k in ("SE1", "SE2") and str(info["fate_group"]) != "absorbed_specimen":
                        pt0_groups["2_escaped_se"].append(tid)
                    else:
                        pt0_groups["3_internal_cascade"].append(tid)
            # Prioritize full PE/BSE teardrop skeleton + escaped Auger/SE/Xray, then balanced internal cascade cloud
            for gk in ("0_primary_bse", "1_auger_xray", "2_escaped_se", "3_internal_cascade"):
                g_list = pt0_groups.get(gk, [])
                if not g_list:
                    continue
                if gk == "3_internal_cascade" and len(g_list) > max(1, pt0_target - len(chosen_set)):
                    rem = max(1, pt0_target - len(chosen_set))
                    pick_idx = np.unique(np.linspace(0, len(g_list) - 1, min(len(g_list), rem), dtype=np.int64))
                    g_list = [g_list[int(i)] for i in pick_idx]
                for cand_id in g_list:
                    if len(chosen_set) >= pt0_target:
                        break
                    _add_with_ancestors(cand_id, pt0_target)

        # Priority B: Fill rich detected-electron quota up to 78% of max_tracks round-robin across (pt, det)
        det_quota = max(len(chosen_set), int(round(max_tracks * 0.78)))
        while len(chosen_set) < det_quota:
            progressed = False
            for k in det_keys:
                lst = det_buckets[k]
                idx = det_cursors[k]
                while idx < len(lst) and lst[idx] in chosen_set:
                    idx += 1
                if idx < len(lst):
                    _add_with_ancestors(lst[idx], det_quota)
                    idx += 1
                    det_cursors[k] = idx
                    progressed = True
                    if len(chosen_set) >= det_quota:
                        break
                else:
                    det_cursors[k] = idx
            if not progressed:
                break

        # Priority C: Round-robin per scan point across PE, escaped, polaron-trapped, and absorbed tracks
        buckets_by_pt: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for tid, info in eligible_classified.items():
            if tid not in chosen_set:
                prio = (
                    0 if info["sp"] in ("PE", "BSE")
                    else (
                        1 if info["fate"] == "trapped"
                        else (2 if info["fate_group"] == "escaped_out" else (3 if info["sp"] in ("SE1", "SE2", "AUGER") else 4))
                    )
                )
                buckets_by_pt[int(info["pt"])].append((prio, tid))
        for pt_k in buckets_by_pt:
            buckets_by_pt[pt_k].sort(key=lambda x: x[0])

        pt_keys = sorted(buckets_by_pt.keys())
        cursors = {k: 0 for k in pt_keys}
        while len(chosen_set) < max_tracks:
            progressed = False
            for k in pt_keys:
                lst = buckets_by_pt[k]
                idx = cursors[k]
                while idx < len(lst) and lst[idx][1] in chosen_set:
                    idx += 1
                if idx < len(lst):
                    _add_with_ancestors(int(lst[idx][1]), max_tracks)
                    idx += 1
                    cursors[k] = idx
                    progressed = True
                    if len(chosen_set) >= max_tracks:
                        break
                else:
                    cursors[k] = idx
            if not progressed:
                break

        selected_ids = sorted(chosen_set)

    chosen_final = set(selected_ids)

    # 5. Audit physics laws, material interactions & location plausibility across all selected particles
    audited_vertices = 0
    plausible_vertices = 0
    plausible_tracks = 0
    mechanism_counts: dict[str, int] = defaultdict(int)
    material_interaction_counts: dict[str, int] = defaultdict(int)
    stored_det_by_pt: dict[int, dict[str, int]] = {
        int(sp_pt["id"]): {fg: 0 for fg in DETECTOR_FATE_GROUPS} for sp_pt in scan_points
    }
    stored_tracks_by_pt: dict[int, int] = defaultdict(int)

    out_tracks: list[dict[str, Any]] = []
    for tid in selected_ids:
        info = eligible_classified[tid]
        trk: SimTrack = info["trk"]
        clipped_pts = clipped_by_tid[tid]
        dec_pts = decimate_trajectory(clipped_pts, max_points=max_points_per_track)

        birth_pt = dec_pts[0]
        end_pt_disp = dec_pts[-1]
        fg = str(info["fate_group"])
        pt_idx = int(info["pt"])
        stored_tracks_by_pt[pt_idx] += 1
        if fg in DETECTOR_FATE_GROUPS and pt_idx in stored_det_by_pt:
            stored_det_by_pt[pt_idx][fg] += 1

        track_ok = True
        track_mechs: list[str] = []
        track_mats: list[str] = []
        audited_vtx_records: list[tuple[int, list[Any]]] = []

        v_seq: list[SimVertex] = list(info["v_list"])
        for v_i, vx in enumerate(v_seq):
            v_vol_raw, v_mat_name, v_role = node_info.get(
                int(vx.volume_id), ("Vacuum", "Vacuum", VolumeRole.VACUUM)
            )
            v_vol_short = v_vol_raw.lstrip("/")
            mat_meta = material_catalog.get(v_mat_name, material_catalog["Vacuum"])
            mech_code, is_ok, verdict = _audit_single_vertex(
                vx.process_type,
                float(vx.energy_loss_eV),
                v_vol_short,
                mat_meta,
                v_role,
                fg,
            )
            audited_vertices += 1
            if is_ok:
                plausible_vertices += 1
            else:
                track_ok = False
            mechanism_counts[mech_code] += 1
            if v_mat_name != "Vacuum":
                material_interaction_counts[v_mat_name] += 1
            if mech_code not in track_mechs:
                track_mechs.append(mech_code)
            if v_mat_name != "Vacuum" and v_mat_name not in track_mats:
                track_mats.append(v_mat_name)

            vp = vx.pos_nm
            short_lbl = PHYSICS_LAW_CATALOG.get(mech_code, {}).get(
                "short", _PROCESS_SHORT.get(vx.process_type, vx.process_type.name)
            )
            is_endpoint = v_i == 0 or v_i == len(v_seq) - 1
            is_rare = mech_code in (
                "DET_INLENS",
                "DET_ETD",
                "DET_BSE_ANN",
                "DET_BSE_LOW",
                "POLARON_TRAP",
                "INELASTIC_IONIZATION",
                "AUGER_EMIT",
                "XRAY_EMIT",
                "PHONON_LO_EMIT",
                "PHONON_LO_ABSORB",
                "SURFACE_BARRIER",
            )
            prio_v = 0 if not is_ok else (1 if is_endpoint else (2 if is_rare else (3 if mech_code == "INELASTIC_PLASMON" else 4)))
            audited_vtx_records.append(
                (
                    prio_v,
                    [
                        round(float(vp[0]), 1),
                        round(float(vp[1]), 1),
                        round(float(vp[2]), 1),
                        short_lbl,
                        round(float(vx.energy_loss_eV), 2),
                        mech_code,
                        v_vol_short,
                        v_mat_name,
                        1 if is_ok else 0,
                        verdict,
                    ],
                )
            )

        if len(audited_vtx_records) <= 6:
            key_vtx = [rec for _, rec in audited_vtx_records]
        else:
            ranked_indices = sorted(range(len(audited_vtx_records)), key=lambda idx: (audited_vtx_records[idx][0], idx))[:6]
            key_vtx = [audited_vtx_records[idx][1] for idx in sorted(ranked_indices)]

        if not track_mats and info["birth_mat"] != "Vacuum":
            track_mats.append(str(info["birth_mat"]))
        if not track_mats and info["end_mat"] != "Vacuum":
            track_mats.append(str(info["end_mat"]))

        if track_ok:
            plausible_tracks += 1

        out_tracks.append(
            {
                "id": tid,
                "pid": int(trk.parent_track_id),
                "pt": pt_idx,
                "gen": int(trk.generation),
                "sp": info["sp"],
                "fate": info["fate"],
                "fg": fg,
                "det": info["det_label"],
                "det_id": info["det_id"],
                "seg_id": info["seg_id"],
                "e0": round(float(trk.initial_energy_eV), 1),
                "e1": info["hit_e"] if info["hit_e"] is not None else round(float(trk.exit_energy_eV), 1),
                "plen": round(float(trk.path_length_nm), 1),
                "tof": info["tof_ns"],
                "b_proc": info["birth_proc"],
                "b_vol": info["birth_vol"],
                "b_mat": info["birth_mat"],
                "e_vol": info["end_vol"],
                "e_mat": info["end_mat"],
                "b_pt": [round(float(x), 1) for x in birth_pt],
                "e_pt": [round(float(x), 1) for x in end_pt_disp],
                "ok": 1 if track_ok else 0,
                "mechs": track_mechs[:8],
                "mats": track_mats[:6],
                "children": [cid for cid in children_map.get(tid, []) if cid in chosen_final][:24],
                "vtx": key_vtx,
                "pts": [round(float(x), 1) for x in dec_pts.ravel()],
            }
        )

    for sp_pt in scan_points:
        pid_k = int(sp_pt["id"])
        sp_pt["stored_tracks"] = int(stored_tracks_by_pt.get(pid_k, 0))
        sp_pt["stored_det_counts"] = stored_det_by_pt.get(pid_k, {fg: 0 for fg in DETECTOR_FATE_GROUPS})

    all_sim_covered = all(
        all(int(sp_pt["det_counts"].get(fg, 0)) >= 1 for fg in DETECTOR_FATE_GROUPS)
        for sp_pt in scan_points
    )
    all_stored_covered = all(
        all(int(sp_pt["stored_det_counts"].get(fg, 0)) >= 1 for fg in DETECTOR_FATE_GROUPS)
        for sp_pt in scan_points
    )

    pass_rate = round(100.0 * plausible_vertices / max(1, audited_vertices), 2)
    physics_audit = {
        "audited_tracks": len(out_tracks),
        "plausible_tracks": plausible_tracks,
        "audited_vertices": audited_vertices,
        "plausible_vertices": plausible_vertices,
        "pass_rate_pct": pass_rate,
        "chamber_internal_thermalized": chamber_internal_thermalized,
        "point0_stored_tracks": int(stored_tracks_by_pt.get(0, 0)),
        "mechanism_counts": dict(sorted(mechanism_counts.items(), key=lambda kv: -kv[1])),
        "material_interaction_counts": dict(sorted(material_interaction_counts.items(), key=lambda kv: -kv[1])),
        "all_points_all_detectors_sim": all_sim_covered,
        "all_points_all_detectors_stored": all_stored_covered,
    }

    return {
        "total_sim_tracks": len(valid_tracks),
        "stored_tracks": len(out_tracks),
        "spec_z_range_nm": [round(spec_z_min, 1), round(spec_z_max, 1)],
        "envelope_nm": [round(env_xy, 1), round(env_z_min, 1), round(env_z_max, 1)],
        "fate_totals": dict(fate_totals),
        "species_totals": dict(species_totals),
        "interaction_volume": overall_iv,
        "physics_catalog": PHYSICS_LAW_CATALOG,
        "material_catalog": material_catalog,
        "physics_audit": physics_audit,
        "scan_points": scan_points,
        "tracks": out_tracks,
    }


_BSE_SEG_VIEW_ALIAS: dict[str, str] = {
    "BSE_SEG_0": "BSE_Sector_A",
    "BSE_SEG_1": "BSE_Sector_B",
    "BSE_SEG_2": "BSE_Sector_C",
    "BSE_SEG_3": "BSE_Sector_D",
}


def serialize_sem_condition(
    cond_id: str,
    label: str,
    *,
    energy_eV: float,
    mode_badge: str = "Standard",
    acc_mode: str = "OFF",
    desc: str = "",
    r_ko_nm: float | None = None,
    raw_views: Mapping[str, np.ndarray],
    energy_filters: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Encode a complete SEM operating condition (Landing Energy, Energy Filters & Multi-Detector Views)."""
    views_b64: dict[str, str] = {}
    snr_by_view: dict[str, float] = {}
    for v_name, arr in raw_views.items():
        canon = _BSE_SEG_VIEW_ALIAS.get(v_name, v_name)
        arr_f = np.asarray(arr, dtype=np.float64)
        views_b64[canon] = _arr2d_to_b64_png(arr_f)
        snr_by_view[canon] = round(max(0.1, _estimate_sem_imaging_snr(arr_f)), 2)

    ev = float(energy_eV)
    e_lbl = f"{ev / 1000.0:.2f} kV" if ev >= 1000.0 else f"{ev:.0f} V"
    default_filters: dict[str, dict[str, str]] = {
        "open_0v": {"label": "全能譜 0 V (Open SE+BSE)", "inlens_ch": "InLens"},
    }
    if "InLens_WienSE1" in views_b64:
        default_filters["wien_se1"] = {"label": "Wien 窄帶 SE1 (1–12 eV 表面濾波)", "inlens_ch": "InLens_WienSE1"}
    if "InLens_Ret15V" in views_b64:
        default_filters["ret_15v"] = {"label": "減速柵極 +15 V 高通電位濾波", "inlens_ch": "InLens_Ret15V"}
    if "InLens_LLBSE50V" in views_b64:
        default_filters["llbse_50v"] = {"label": "高通 >50 V 鏡筒內低損耗背散射 (LL-BSE)", "inlens_ch": "InLens_LLBSE50V"}

    flt_out = {k: dict(v) for k, v in (energy_filters.items() if energy_filters else default_filters.items())}
    return {
        "id": str(cond_id),
        "label": str(label),
        "energy_eV": round(ev, 1),
        "energy_label": e_lbl,
        "mode_badge": str(mode_badge),
        "acc_mode": str(acc_mode),
        "desc": str(desc),
        "r_ko_nm": round(float(r_ko_nm if r_ko_nm is not None else _kanaya_okayama_range_nm(ev)), 1),
        "energy_filters": flt_out,
        "views": views_b64,
        "snr_by_view": snr_by_view,
    }


def serialize_g10e_case(
    case_id: str,
    title: str,
    *,
    subtitle: str = "",
    geometry: GeoManager | Mapping[str, trimesh.Trimesh] | None = None,
    tracks: Sequence[SimTrack] | None = None,
    beam_events: Sequence[BeamEvent] | None = None,
    vertices: Sequence[SimVertex] | None = None,
    detector_hits: Sequence[DetectorSimHit] | None = None,
    sem_image: SEMImage | None = None,
    extra_channels: Mapping[str, np.ndarray] | None = None,
    conditions: Sequence[Mapping[str, Any]] | None = None,
    reference_comparison: Mapping[str, Any] | None = None,
    field_source: Any = None,
    recipe: Mapping[str, Any] | None = None,
    mesh_resolution: int = 20,
    max_tracks: int = 160,
    max_points_per_track: int = 80,
    max_interaction_tracks: int = 1560,
) -> dict[str, Any]:
    """Serialize a VSEM_EB_SS simulation case into a JSON-serializable dictionary for the G10e viewer."""
    meshes, span_nm = _serialize_specimen_meshes(geometry, resolution=mesh_resolution)
    tracks_payload = _serialize_tracks(
        tracks,
        max_tracks=max_tracks,
        max_points_per_track=max_points_per_track,
        z_clip_nm=max(span_nm * 0.9, 150.0),
    )
    interaction_payload = _serialize_interaction_data(
        geometry,
        tracks,
        beam_events=beam_events,
        vertices=vertices,
        detector_hits=detector_hits,
        span_nm=span_nm,
        max_tracks=max_interaction_tracks,
    )

    channels_b64: dict[str, str] = {}
    snr_map: dict[str, float] = {}
    dqe_map: dict[str, float] = {}
    fov_x_nm = span_nm
    fov_y_nm = span_nm
    inferred_recipe: dict[str, Any] = {
        "energy_label": "1.0 kV",
        "current_pA": 50.0,
        "data_rate_MHz": 25.0,
        "frames": 1,
        "acc_mode": "OFF",
    }

    raw_channel_arrays: dict[str, np.ndarray] = {}
    if sem_image is not None:
        first_arr = next(iter(sem_image.channels.values()), None)
        if first_arr is not None:
            ny, nx = int(first_arr.shape[0]), int(first_arr.shape[1])
            fov_x_nm = float(nx * sem_image.pixel_size_nm)
            fov_y_nm = float(ny * sem_image.pixel_size_nm)
        dwell_ns = float(sem_image.dwell_time_ns) if sem_image.dwell_time_ns > 0 else 40.0
        inferred_recipe["data_rate_MHz"] = round(1000.0 / dwell_ns, 1)
        inferred_recipe["frames"] = int(sem_image.frame_count)
        if "beam_current_pA" in sem_image.metadata:
            inferred_recipe["current_pA"] = round(float(sem_image.metadata["beam_current_pA"]), 1)
        if "beam_energy_eV" in sem_image.metadata:
            ev = float(sem_image.metadata["beam_energy_eV"])
            inferred_recipe["energy_label"] = f"{ev / 1000.0:.2f} kV" if ev >= 1000.0 else f"{ev:.0f} V"

        for ch_name, arr in sem_image.channels.items():
            if ch_name in _BSE_SEG_VIEW_ALIAS:
                raw_channel_arrays[_BSE_SEG_VIEW_ALIAS[ch_name]] = np.asarray(arr, dtype=np.float64)
            elif ch_name.startswith("BSE_SEG_"):
                continue
            else:
                raw_channel_arrays[ch_name] = np.asarray(arr, dtype=np.float64)
        for k, v in sem_image.dqe_by_channel.items():
            if np.isfinite(float(v)):
                dqe_map[k] = round(float(v), 3)

    if extra_channels:
        for ch_name, arr in extra_channels.items():
            if ch_name in _BSE_SEG_VIEW_ALIAS:
                raw_channel_arrays[_BSE_SEG_VIEW_ALIAS[ch_name]] = np.asarray(arr, dtype=np.float64)
            elif ch_name.startswith("BSE_SEG_"):
                continue
            else:
                raw_channel_arrays[ch_name] = np.asarray(arr, dtype=np.float64)

    # Order InLens first, then ETD, individual directional views, and synthesized BSE channels
    preferred_order = [
        "InLens",
        "ETD",
        "BSE_Sector_A",
        "BSE_Sector_B",
        "BSE_Sector_C",
        "BSE_Sector_D",
        "BSE_LOW_FRONT",
        "BSE_LOW_REAR",
        "BSE_A_plus_B",
        "BSE_A_minus_B",
        "BSE_LOW_SUM",
        "BSE_LOW_DIFF",
        "BSE_ALL_SUM",
        "BSE_SUM",
        "BSE_SSD",
    ]
    ordered_names = [k for k in preferred_order if k in raw_channel_arrays] + [
        k for k in raw_channel_arrays if k not in preferred_order
    ]
    for ch_name in ordered_names:
        arr_f = raw_channel_arrays[ch_name]
        channels_b64[ch_name] = _arr2d_to_b64_png(arr_f)
        est_snr = _estimate_sem_imaging_snr(arr_f)
        if est_snr > 0.0:
            snr_map[ch_name] = round(est_snr, 2)
        elif sem_image is not None and ch_name in sem_image.snr_by_channel:
            val_s = float(sem_image.snr_by_channel[ch_name])
            if np.isfinite(val_s):
                snr_map[ch_name] = round(val_s, 2)

    if recipe:
        inferred_recipe.update(dict(recipe))

    field_payload = _field_slice_to_payload(field_source)

    out_dict: dict[str, Any] = {
        "id": str(case_id),
        "title": str(title),
        "subtitle": str(subtitle),
        "span_nm": round(float(max(span_nm, fov_x_nm)), 2),
        "fov_x_nm": round(float(fov_x_nm), 2),
        "fov_y_nm": round(float(fov_y_nm), 2),
        "recipe": inferred_recipe,
        "snr_by_channel": snr_map,
        "dqe_by_channel": dqe_map,
        "channels": channels_b64,
        "meshes": meshes,
        "tracks_by_species": tracks_payload,
        "field_slice": field_payload,
        "interaction": interaction_payload,
    }
    if conditions:
        out_dict["conditions"] = [dict(c) for c in conditions]
    if reference_comparison:
        out_dict["reference_comparison"] = dict(reference_comparison)
    return out_dict


class G10eViewerBuilder:
    """Builder for the standalone Three.js SEMVision G10e 3D Atlas + Live Simulation Display."""

    def __init__(self, title: str = "SEM Atlas · SEMVision G10e 三維模擬與檢測工作台") -> None:
        self.title = str(title)
        self._cases: list[dict[str, Any]] = []

    def add_serialized_case(self, case_dict: Mapping[str, Any]) -> G10eViewerBuilder:
        self._cases.append(dict(case_dict))
        return self

    def add_case(
        self,
        case_id: str,
        title: str,
        *,
        subtitle: str = "",
        geometry: GeoManager | Mapping[str, trimesh.Trimesh] | None = None,
        tracks: Sequence[SimTrack] | None = None,
        beam_events: Sequence[BeamEvent] | None = None,
        vertices: Sequence[SimVertex] | None = None,
        detector_hits: Sequence[DetectorSimHit] | None = None,
        sem_image: SEMImage | None = None,
        extra_channels: Mapping[str, np.ndarray] | None = None,
        field_source: Any = None,
        recipe: Mapping[str, Any] | None = None,
        mesh_resolution: int = 20,
        max_tracks: int = 160,
        max_interaction_tracks: int = 620,
    ) -> G10eViewerBuilder:
        self._cases.append(
            serialize_g10e_case(
                case_id,
                title,
                subtitle=subtitle,
                geometry=geometry,
                tracks=tracks,
                beam_events=beam_events,
                vertices=vertices,
                detector_hits=detector_hits,
                sem_image=sem_image,
                extra_channels=extra_channels,
                field_source=field_source,
                recipe=recipe,
                mesh_resolution=mesh_resolution,
                max_tracks=max_tracks,
                max_interaction_tracks=max_interaction_tracks,
            )
        )
        return self

    def build_data_payload(
        self,
        *,
        default_tab: str = "tree",
        default_nano_view: bool = False,
        default_sample_view: bool = False,
        compress_cases: bool = False,
    ) -> dict[str, Any]:
        base: dict[str, Any] = {
            "defaultTab": default_tab,
            "defaultNanoView": bool(default_nano_view),
            "defaultSampleView": bool(default_sample_view),
        }
        if compress_cases:
            raw_json = json.dumps(
                list(self._cases), separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
            comp = zlib.compressobj(level=9, wbits=16 + zlib.MAX_WBITS)
            gz_bytes = comp.compress(raw_json) + comp.flush()
            base["cases_titles"] = [str(c.get("title", "")) for c in self._cases]
            base["cases_gz_b64"] = base64.b64encode(gz_bytes).decode("ascii")
        else:
            base["cases"] = list(self._cases)
        return base

    def build_html_string(
        self,
        *,
        default_tab: str = "tree",
        default_nano_view: bool = False,
        default_sample_view: bool = False,
        compress_cases: bool = False,
    ) -> str:
        """Assemble a 100% self-contained offline HTML document with all Three.js & CAD assets inline."""
        index_html = (ASSETS_DIR / "index.html").read_text(encoding="utf-8")
        css_text = (ASSETS_DIR / "viewer.css").read_text(encoding="utf-8")

        payload = self.build_data_payload(
            default_tab=default_tab,
            default_nano_view=default_nano_view,
            default_sample_view=default_sample_view,
            compress_cases=compress_cases,
        )
        safe_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace(
            "</", "<\\/"
        )

        script_blocks: list[str] = []
        for rel in _VENDOR_SCRIPTS:
            js = (ASSETS_DIR / rel).read_text(encoding="utf-8")
            script_blocks.append(f"<script>\n{js}\n</script>")
        for rel in ("chassis.js", "column.js", "engine.js", "icons.js"):
            js = (ASSETS_DIR / rel).read_text(encoding="utf-8")
            script_blocks.append(f"<script>\n{js}\n</script>")
        script_blocks.append(f"<script>\nwindow.VSEM_G10E_DATA = {safe_json};\n</script>")
        viewer_js = (ASSETS_DIR / "viewer.js").read_text(encoding="utf-8")
        script_blocks.append(f"<script>\n{viewer_js}\n</script>")

        # Replace external CSS + deferred script tags with inline style + body scripts
        head_clean = re.sub(r'\s*<link rel="stylesheet" href="viewer\.css">', "", index_html)
        head_clean = re.sub(r'\s*<script defer src="[^"]+"></script>', "", head_clean)
        head_clean = re.sub(
            r"<title>.*?</title>",
            f"<title>{self.title}</title>",
            head_clean,
            count=1,
        )
        head_clean = head_clean.replace("</head>", f"  <style>\n{css_text}\n  </style>\n</head>", 1)
        joined_scripts = "\n".join(script_blocks)
        return head_clean.replace("</body>", f"{joined_scripts}\n</body>", 1)

    def to_html(
        self,
        output_path: str | Path,
        *,
        default_tab: str = "tree",
        default_nano_view: bool = False,
        default_sample_view: bool = False,
        compress_cases: bool = False,
    ) -> Path:
        """Write a self-contained single-file SEMVision G10e 3D viewer HTML."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            self.build_html_string(
                default_tab=default_tab,
                default_nano_view=default_nano_view,
                default_sample_view=default_sample_view,
                compress_cases=compress_cases,
            ),
            encoding="utf-8",
        )
        return out

    def export_project_dir(
        self,
        output_dir: str | Path,
        *,
        default_tab: str = "tree",
        default_nano_view: bool = False,
        default_sample_view: bool = False,
        compress_cases: bool = False,
    ) -> Path:
        """Export the multi-file ``SEM_3D_Project_G10e`` web directory with ``sim_data.js``."""
        out_dir = Path(output_dir)
        (out_dir / "vendor").mkdir(parents=True, exist_ok=True)
        for item in ASSETS_DIR.iterdir():
            if item.is_file():
                shutil.copy2(item, out_dir / item.name)
        for vfile in (ASSETS_DIR / "vendor").iterdir():
            if vfile.is_file():
                shutil.copy2(vfile, out_dir / "vendor" / vfile.name)

        payload = self.build_data_payload(
            default_tab=default_tab,
            default_nano_view=default_nano_view,
            default_sample_view=default_sample_view,
            compress_cases=compress_cases,
        )
        sim_js = "window.VSEM_G10E_DATA = " + json.dumps(
            payload, separators=(",", ":"), ensure_ascii=False
        ) + ";\n"
        (out_dir / "sim_data.js").write_text(sim_js, encoding="utf-8")
        return out_dir


def build_g10e_viewer_html(
    output_path: str | Path,
    *,
    geometry: GeoManager | Mapping[str, trimesh.Trimesh] | None = None,
    tracks: Sequence[SimTrack] | None = None,
    beam_events: Sequence[BeamEvent] | None = None,
    vertices: Sequence[SimVertex] | None = None,
    detector_hits: Sequence[DetectorSimHit] | None = None,
    sem_image: SEMImage | None = None,
    field_source: Any = None,
    cases: Sequence[Mapping[str, Any]] | None = None,
    case_title: str = "VSEM_EB_SS Simulation",
    subtitle: str = "",
    recipe: Mapping[str, Any] | None = None,
    title: str = "SEM Atlas · SEMVision G10e 三維模擬與檢測工作台",
    default_tab: str = "tree",
    default_nano_view: bool = False,
    default_sample_view: bool = False,
    compress_cases: bool = False,
) -> Path:
    """One-shot helper to write a self-contained SEMVision G10e 3D Atlas + Simulation HTML."""
    builder = G10eViewerBuilder(title=title)
    if cases:
        for c in cases:
            builder.add_serialized_case(c)
    elif geometry is not None or sem_image is not None or tracks is not None:
        builder.add_case(
            "sim_run",
            case_title,
            subtitle=subtitle,
            geometry=geometry,
            tracks=tracks,
            beam_events=beam_events,
            vertices=vertices,
            detector_hits=detector_hits,
            sem_image=sem_image,
            field_source=field_source,
            recipe=recipe,
        )
    return builder.to_html(
        output_path,
        default_tab=default_tab,
        default_nano_view=default_nano_view,
        default_sample_view=default_sample_view,
        compress_cases=compress_cases,
    )


def export_g10e_project_dir(
    output_dir: str | Path,
    *,
    cases: Sequence[Mapping[str, Any]] | None = None,
    geometry: GeoManager | None = None,
    tracks: Sequence[SimTrack] | None = None,
    beam_events: Sequence[BeamEvent] | None = None,
    vertices: Sequence[SimVertex] | None = None,
    detector_hits: Sequence[DetectorSimHit] | None = None,
    sem_image: SEMImage | None = None,
    field_source: Any = None,
    case_title: str = "VSEM_EB_SS Simulation",
    default_tab: str = "tree",
    default_nano_view: bool = False,
    default_sample_view: bool = False,
    compress_cases: bool = False,
) -> Path:
    """Export the complete upgraded ``SEM_3D_Project_G10e`` multi-file directory."""
    builder = G10eViewerBuilder()
    if cases:
        for c in cases:
            builder.add_serialized_case(c)
    elif geometry is not None or sem_image is not None or tracks is not None:
        builder.add_case(
            "sim_run",
            case_title,
            geometry=geometry,
            tracks=tracks,
            beam_events=beam_events,
            vertices=vertices,
            detector_hits=detector_hits,
            sem_image=sem_image,
            field_source=field_source,
        )
    return builder.export_project_dir(
        output_dir,
        default_tab=default_tab,
        default_nano_view=default_nano_view,
        default_sample_view=default_sample_view,
        compress_cases=compress_cases,
    )


__all__ = [
    "ASSETS_DIR",
    "G10eViewerBuilder",
    "build_g10e_viewer_html",
    "export_g10e_project_dir",
    "serialize_g10e_case",
    "serialize_sem_condition",
]
