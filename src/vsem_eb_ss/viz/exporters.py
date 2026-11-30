"""3D mesh and interactive scene exporters for VSEM_EB_SS.

Supported formats:
- ``.stl``  — Binary STL triangle mesh (via ``trimesh``).
- ``.obj``  — Wavefront OBJ mesh / scene (via ``trimesh``).
- ``.glb``  — Binary glTF 2.0 colored 3D scene (via ``trimesh``).
- ``.vtp``  — Pure-Python VTK XML PolyData (``xml.etree.ElementTree``, zero ``vtk`` dependency)
  with ``Points``, ``Polys``, and ``PointData`` / ``CellData`` scalar & vector arrays.
- ``.html`` — Interactive Plotly WebGL 3D scene.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import trimesh

from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.materials.material import MaterialCategory
from vsem_eb_ss.viz.scene3d import (
    Scene3DBuilder,
    _is_vacuum_like_name,
    _resolve_node_role,
    build_scene3d,
    render_scene_html,
    resolve_volume_style,
)

SUPPORTED_EXPORT_FORMATS: tuple[str, ...] = (".stl", ".obj", ".glb", ".vtp", ".html")

_NUMPY_TO_VTK_TYPE: dict[str, str] = {
    "float64": "Float64",
    "float32": "Float32",
    "int64": "Int64",
    "int32": "Int32",
    "int16": "Int16",
    "int8": "Int8",
    "uint64": "UInt64",
    "uint32": "UInt32",
    "uint16": "UInt16",
    "uint8": "UInt8",
}


def _hex_to_rgba(hex_color: str, opacity: float) -> np.ndarray:
    s = hex_color.lstrip("#")
    if len(s) != 6:
        return np.array([140, 155, 170, int(np.clip(opacity, 0.0, 1.0) * 255)], dtype=np.uint8)
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    a = int(round(float(np.clip(opacity, 0.0, 1.0)) * 255.0))
    return np.array([r, g, b, a], dtype=np.uint8)


def _sanitize_filename(name: str) -> str:
    cleaned = name.strip("/").replace("/", "__")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    return cleaned or "volume"


def _collect_named_meshes(
    source: Any,
    *,
    resolution: int = 32,
    include_vacuum: bool = False,
    include_world: bool = False,
) -> list[tuple[str, trimesh.Trimesh, dict[str, Any]]]:
    """Normalize supported 3D sources into ``[(name, Trimesh, metadata), ...]``."""
    entries: list[tuple[str, trimesh.Trimesh, dict[str, Any]]] = []

    if isinstance(source, (go.Figure, Scene3DBuilder)):
        raise TypeError(
            f"Cannot export {type(source).__name__} as a triangle mesh; use '.html' format instead."
        )

    if isinstance(source, trimesh.Trimesh):
        if len(source.vertices) > 0 and len(source.faces) > 0:
            entries.append(("mesh", source.copy(), {}))
    elif isinstance(source, trimesh.Scene):
        for node_name in source.graph.nodes_geometry:
            tf, geom_name = source.graph[node_name]
            geom = source.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0 and len(geom.faces) > 0:
                m = geom.copy()
                if tf is not None:
                    m.apply_transform(tf)
                entries.append((str(node_name), m, {}))
    elif isinstance(source, GeoManager):
        meshes = source.export_meshes(resolution=resolution)
        node_map = {n.physical_path: n for n in source.get_all_nodes()}
        for path, mesh in meshes.items():
            node = node_map.get(path)
            if node is None:
                continue
            if node.parent is None and not include_world:
                continue
            mat = node.volume.medium.material
            role = _resolve_node_role(node)
            is_vac = mat.category == MaterialCategory.VACUUM or role == VolumeRole.VACUUM
            if is_vac and not include_vacuum:
                continue
            if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                continue
            color_hex, opacity = resolve_volume_style(node)
            entries.append(
                (
                    path.lstrip("/") or "World",
                    mesh.copy(),
                    {
                        "node_id": int(node.node_id),
                        "medium_id": int(node.volume.medium.medium_id),
                        "material": mat.name,
                        "role": int(role),
                        "color_hex": color_hex,
                        "opacity": opacity,
                    },
                )
            )
    elif isinstance(source, Mapping):
        for name, mesh in source.items():
            if not isinstance(mesh, trimesh.Trimesh):
                raise TypeError(
                    f"Mapping value for {name!r} must be trimesh.Trimesh, got {type(mesh).__name__}"
                )
            if not include_vacuum and _is_vacuum_like_name(str(name)):
                continue
            if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                continue
            entries.append((str(name).lstrip("/") or "mesh", mesh.copy(), {}))
    else:
        raise TypeError(
            f"Unsupported mesh export source type {type(source).__name__}; expected "
            "GeoManager, trimesh.Trimesh, trimesh.Scene, or Mapping[str, trimesh.Trimesh]"
        )

    if not entries:
        raise ValueError("No non-empty 3D meshes available to export")
    return entries


def _apply_entry_colors(mesh: trimesh.Trimesh, meta: Mapping[str, Any]) -> trimesh.Trimesh:
    out = mesh.copy()
    color_hex = meta.get("color_hex")
    if isinstance(color_hex, str):
        opacity = float(meta.get("opacity", 0.9))
        rgba = _hex_to_rgba(color_hex, opacity)
        out.visual.face_colors = np.tile(rgba, (len(out.faces), 1))
    return out


def _build_colored_trimesh_scene(
    entries: Sequence[tuple[str, trimesh.Trimesh, dict[str, Any]]],
) -> trimesh.Scene:
    scene = trimesh.Scene()
    seen: dict[str, int] = {}
    for name, mesh, meta in entries:
        base = name or "mesh"
        count = seen.get(base, 0)
        seen[base] = count + 1
        unique_name = base if count == 0 else f"{base}_{count}"
        colored = _apply_entry_colors(mesh, meta)
        scene.add_geometry(colored, node_name=unique_name, geom_name=unique_name)
    return scene


def _merge_entries(
    entries: Sequence[tuple[str, trimesh.Trimesh, dict[str, Any]]],
) -> tuple[trimesh.Trimesh, dict[str, np.ndarray]]:
    """Merge named mesh entries into one combined mesh plus per-face cell metadata arrays."""
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    node_ids: list[np.ndarray] = []
    medium_ids: list[np.ndarray] = []
    has_geo_meta = False

    v_offset = 0
    for idx, (_name, mesh, meta) in enumerate(entries):
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64)
        verts_list.append(v)
        faces_list.append(f + v_offset)
        v_offset += len(v)

        if "node_id" in meta and "medium_id" in meta:
            has_geo_meta = True
            node_ids.append(np.full(len(f), int(meta["node_id"]), dtype=np.int32))
            medium_ids.append(np.full(len(f), int(meta["medium_id"]), dtype=np.int32))
        else:
            node_ids.append(np.full(len(f), idx, dtype=np.int32))
            medium_ids.append(np.full(len(f), -1, dtype=np.int32))

    merged_v = np.vstack(verts_list)
    merged_f = np.vstack(faces_list)
    merged = trimesh.Trimesh(vertices=merged_v, faces=merged_f, process=False)

    auto_cell_data: dict[str, np.ndarray] = {}
    if has_geo_meta:
        auto_cell_data["node_id"] = np.concatenate(node_ids)
        auto_cell_data["medium_id"] = np.concatenate(medium_ids)
    return merged, auto_cell_data


def _format_vtk_array_text(arr: np.ndarray) -> str:
    flat = np.ascontiguousarray(arr).ravel()
    if np.issubdtype(flat.dtype, np.integer):
        return " ".join(str(int(x)) for x in flat.tolist())
    return " ".join(f"{float(x):.8g}" for x in flat.tolist())


def _append_data_array(
    parent: ET.Element,
    name: str,
    values: np.ndarray,
    *,
    expected_rows: int,
) -> None:
    arr = np.asarray(values)
    if arr.ndim == 1:
        n_rows = int(arr.shape[0])
        n_comp = 1
    elif arr.ndim == 2:
        n_rows = int(arr.shape[0])
        n_comp = int(arr.shape[1])
    else:
        raise ValueError(f"VTK DataArray {name!r} must be 1D or 2D, got shape {arr.shape}")

    if n_rows != expected_rows:
        raise ValueError(
            f"VTK DataArray {name!r} has length {n_rows}, expected {expected_rows}"
        )

    dtype_name = str(arr.dtype)
    if dtype_name not in _NUMPY_TO_VTK_TYPE:
        arr = arr.astype(np.float64)
        dtype_name = "float64"

    elem = ET.SubElement(
        parent,
        "DataArray",
        {
            "type": _NUMPY_TO_VTK_TYPE[dtype_name],
            "Name": str(name),
            "NumberOfComponents": str(n_comp),
            "format": "ascii",
        },
    )
    elem.text = _format_vtk_array_text(arr)


def write_vtp_polydata(
    output_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray | None = None,
    *,
    lines: Sequence[Sequence[int]] | None = None,
    point_data: Mapping[str, np.ndarray] | None = None,
    cell_data: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Write a pure-Python VTK XML PolyData (``.vtp``) file with zero ``vtk`` dependency.

    Parameters
    ----------
    output_path : str | Path
        Destination ``.vtp`` file path.
    vertices : np.ndarray
        ``(N, 3)`` array of 3D point coordinates (in nm).
    faces : np.ndarray | None
        Optional ``(M, 3)`` triangle connectivity array.
    lines : Sequence[Sequence[int]] | None
        Optional polyline vertex index lists (e.g., 3D trajectories).
    point_data : Mapping[str, np.ndarray] | None
        Optional per-point scalar/vector arrays of length ``N``.
    cell_data : Mapping[str, np.ndarray] | None
        Optional per-cell scalar/vector arrays of length ``len(lines) + M``.
    """
    pts = np.asarray(vertices, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {pts.shape}")
    n_points = int(pts.shape[0])

    if faces is not None:
        tris = np.asarray(faces, dtype=np.int64)
        if tris.size == 0:
            tris = np.empty((0, 3), dtype=np.int64)
        elif tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError(f"faces must have shape (M, 3), got {tris.shape}")
    else:
        tris = np.empty((0, 3), dtype=np.int64)
    n_polys = int(tris.shape[0])

    line_list = [list(map(int, ln)) for ln in lines] if lines is not None else []
    n_lines = len(line_list)
    n_cells = n_lines + n_polys

    vtk_file = ET.Element(
        "VTKFile",
        {
            "type": "PolyData",
            "version": "0.1",
            "byte_order": "LittleEndian",
        },
    )
    poly_data = ET.SubElement(vtk_file, "PolyData")
    piece = ET.SubElement(
        poly_data,
        "Piece",
        {
            "NumberOfPoints": str(n_points),
            "NumberOfVerts": "0",
            "NumberOfLines": str(n_lines),
            "NumberOfStrips": "0",
            "NumberOfPolys": str(n_polys),
        },
    )

    if point_data:
        pd_elem = ET.SubElement(piece, "PointData")
        for arr_name, arr_val in point_data.items():
            _append_data_array(pd_elem, arr_name, np.asarray(arr_val), expected_rows=n_points)

    if cell_data:
        cd_elem = ET.SubElement(piece, "CellData")
        for arr_name, arr_val in cell_data.items():
            _append_data_array(cd_elem, arr_name, np.asarray(arr_val), expected_rows=n_cells)

    points_elem = ET.SubElement(piece, "Points")
    pts_arr = ET.SubElement(
        points_elem,
        "DataArray",
        {
            "type": "Float64",
            "NumberOfComponents": "3",
            "format": "ascii",
        },
    )
    pts_arr.text = _format_vtk_array_text(pts)

    if n_lines > 0:
        lines_elem = ET.SubElement(piece, "Lines")
        conn: list[int] = []
        offsets: list[int] = []
        running = 0
        for ln in line_list:
            conn.extend(ln)
            running += len(ln)
            offsets.append(running)
        conn_el = ET.SubElement(
            lines_elem,
            "DataArray",
            {"type": "Int64", "Name": "connectivity", "format": "ascii"},
        )
        conn_el.text = " ".join(str(i) for i in conn)
        off_el = ET.SubElement(
            lines_elem,
            "DataArray",
            {"type": "Int64", "Name": "offsets", "format": "ascii"},
        )
        off_el.text = " ".join(str(o) for o in offsets)

    polys_elem = ET.SubElement(piece, "Polys")
    poly_conn = ET.SubElement(
        polys_elem,
        "DataArray",
        {"type": "Int64", "Name": "connectivity", "format": "ascii"},
    )
    poly_conn.text = _format_vtk_array_text(tris) if n_polys > 0 else ""

    poly_off = ET.SubElement(
        polys_elem,
        "DataArray",
        {"type": "Int64", "Name": "offsets", "format": "ascii"},
    )
    if n_polys > 0:
        offsets_arr = np.arange(3, 3 * n_polys + 1, 3, dtype=np.int64)
        poly_off.text = _format_vtk_array_text(offsets_arr)
    else:
        poly_off.text = ""

    ET.indent(vtk_file, space="  ")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(vtk_file)
    tree.write(str(out), encoding="utf-8", xml_declaration=True)
    return out


def export_stl(
    source: Any,
    output_path: str | Path,
    *,
    resolution: int = 32,
    include_vacuum: bool = False,
    include_world: bool = False,
) -> Path:
    """Export 3D geometry/meshes to binary STL (``.stl``)."""
    entries = _collect_named_meshes(
        source,
        resolution=resolution,
        include_vacuum=include_vacuum,
        include_world=include_world,
    )
    merged, _ = _merge_entries(entries)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.export(str(out), file_type="stl")
    return out


def export_obj(
    source: Any,
    output_path: str | Path,
    *,
    resolution: int = 32,
    include_vacuum: bool = False,
    include_world: bool = False,
    merge: bool = False,
) -> Path:
    """Export 3D geometry/meshes to Wavefront OBJ (``.obj``)."""
    entries = _collect_named_meshes(
        source,
        resolution=resolution,
        include_vacuum=include_vacuum,
        include_world=include_world,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if merge or len(entries) == 1:
        merged, _ = _merge_entries(entries)
        merged.export(str(out), file_type="obj")
    else:
        scene = _build_colored_trimesh_scene(entries)
        scene.export(str(out), file_type="obj")
    return out


def export_glb(
    source: Any,
    output_path: str | Path,
    *,
    resolution: int = 32,
    include_vacuum: bool = False,
    include_world: bool = False,
    merge: bool = False,
) -> Path:
    """Export 3D geometry/meshes to colored binary glTF 2.0 (``.glb``)."""
    entries = _collect_named_meshes(
        source,
        resolution=resolution,
        include_vacuum=include_vacuum,
        include_world=include_world,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if merge:
        merged, _ = _merge_entries(entries)
        merged.export(str(out), file_type="glb")
    else:
        scene = _build_colored_trimesh_scene(entries)
        scene.export(str(out), file_type="glb")
    return out


def export_vtp(
    source: Any,
    output_path: str | Path,
    *,
    resolution: int = 32,
    include_vacuum: bool = False,
    include_world: bool = False,
    cell_data: Mapping[str, np.ndarray] | None = None,
    point_data: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Export 3D geometry/meshes to pure-Python VTK XML PolyData (``.vtp``)."""
    entries = _collect_named_meshes(
        source,
        resolution=resolution,
        include_vacuum=include_vacuum,
        include_world=include_world,
    )
    merged, auto_cell_data = _merge_entries(entries)
    combined_cell_data: dict[str, np.ndarray] = dict(auto_cell_data)
    if cell_data is not None:
        combined_cell_data.update({k: np.asarray(v) for k, v in cell_data.items()})

    return write_vtp_polydata(
        output_path,
        vertices=np.asarray(merged.vertices, dtype=np.float64),
        faces=np.asarray(merged.faces, dtype=np.int64),
        point_data=point_data,
        cell_data=combined_cell_data if combined_cell_data else None,
    )


def export_html(
    source: Any,
    output_path: str | Path,
    *,
    resolution: int = 24,
    include_vacuum: bool = False,
    include_world: bool = False,
    title: str = "VSEM_EB_SS 3D Scene",
    include_plotlyjs: str | bool = "cdn",
    full_html: bool = True,
) -> Path:
    """Export a Plotly figure, :class:`Scene3DBuilder`, :class:`GeoManager`, or meshes to HTML."""
    if isinstance(source, (go.Figure, Scene3DBuilder)):
        return render_scene_html(
            source,
            output_path,
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
        )
    if isinstance(source, GeoManager):
        fig = build_scene3d(
            source,
            resolution=resolution,
            show_vacuum=include_vacuum,
            show_world=include_world,
            title=title,
        )
        return render_scene_html(
            fig,
            output_path,
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
        )
    if isinstance(source, trimesh.Trimesh):
        fig = build_scene3d({"mesh": source}, show_vacuum=True, title=title)
        return render_scene_html(
            fig,
            output_path,
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
        )
    if isinstance(source, trimesh.Scene):
        entries = _collect_named_meshes(source, include_vacuum=True, include_world=True)
        mesh_dict = {name: mesh for name, mesh, _ in entries}
        fig = build_scene3d(mesh_dict, show_vacuum=True, title=title)
        return render_scene_html(
            fig,
            output_path,
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
        )
    if isinstance(source, Mapping):
        fig = build_scene3d(source, show_vacuum=include_vacuum, title=title)
        return render_scene_html(
            fig,
            output_path,
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
        )
    raise TypeError(
        f"Unsupported HTML export source type {type(source).__name__}; expected "
        "go.Figure, Scene3DBuilder, GeoManager, trimesh.Trimesh, trimesh.Scene, or Mapping"
    )


def export_scene(
    source: Any,
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    """Export a 3D scene or geometry, dispatching automatically by file extension."""
    out = Path(output_path)
    ext = out.suffix.lower()
    if ext == ".stl":
        return export_stl(source, out, **kwargs)
    if ext == ".obj":
        return export_obj(source, out, **kwargs)
    if ext == ".glb":
        return export_glb(source, out, **kwargs)
    if ext == ".vtp":
        return export_vtp(source, out, **kwargs)
    if ext == ".html":
        return export_html(source, out, **kwargs)
    raise ValueError(
        f"Unsupported export format {ext!r}; supported formats are {SUPPORTED_EXPORT_FORMATS}"
    )


def export_geometry_per_volume(
    manager: GeoManager,
    output_dir: str | Path,
    *,
    fmt: str = ".stl",
    resolution: int = 32,
    include_vacuum: bool = False,
    include_world: bool = False,
) -> dict[str, Path]:
    """Export each physical volume node of a :class:`GeoManager` to its own mesh file."""
    ext = fmt.lower() if fmt.startswith(".") else f".{fmt.lower()}"
    if ext not in (".stl", ".obj", ".glb", ".vtp"):
        raise ValueError(
            f"Unsupported per-volume format {fmt!r}; expected one of '.stl', '.obj', '.glb', '.vtp'"
        )
    entries = _collect_named_meshes(
        manager,
        resolution=resolution,
        include_vacuum=include_vacuum,
        include_world=include_world,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[str, Path] = {}
    used_stems: dict[str, int] = {}
    for name, mesh, meta in entries:
        stem = _sanitize_filename(name)
        cnt = used_stems.get(stem, 0)
        used_stems[stem] = cnt + 1
        final_stem = stem if cnt == 0 else f"{stem}_{cnt}"
        target = out_dir / f"{final_stem}{ext}"

        if ext == ".stl":
            mesh.export(str(target), file_type="stl")
        elif ext == ".obj":
            mesh.export(str(target), file_type="obj")
        elif ext == ".glb":
            _apply_entry_colors(mesh, meta).export(str(target), file_type="glb")
        else:  # .vtp
            n_f = len(mesh.faces)
            cell_meta = {
                "node_id": np.full(n_f, int(meta.get("node_id", 0)), dtype=np.int32),
                "medium_id": np.full(n_f, int(meta.get("medium_id", -1)), dtype=np.int32),
            }
            write_vtp_polydata(
                target,
                vertices=np.asarray(mesh.vertices, dtype=np.float64),
                faces=np.asarray(mesh.faces, dtype=np.int64),
                cell_data=cell_meta,
            )
        exported[name] = target
    return exported


def export_geometry_meshes(
    geometry: Any,
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    """Export 3D geometry meshes (`.stl`, `.obj`, `.glb`, `.vtp`, `.html`) via :func:`export_scene`."""
    return export_scene(geometry, output_path, **kwargs)


def export_trajectories_vtp(
    tracks: Sequence[Any],
    output_path: str | Path,
    *,
    max_tracks: int = 500,
    max_points_per_track: int = 200,
) -> Path:
    """Export 3D particle trajectories as VTK XML PolyData (``.vtp``) polylines."""
    from vsem_eb_ss.viz.scene3d import decimate_trajectory

    valid_tracks: list[Any] = []
    for trk in tracks:
        pts_raw = getattr(trk, "traj_pos_nm", None)
        if pts_raw is None:
            continue
        pts = np.asarray(pts_raw, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] >= 2:
            valid_tracks.append(trk)

    if max_tracks > 0 and len(valid_tracks) > max_tracks:
        idx = np.unique(np.linspace(0, len(valid_tracks) - 1, max_tracks, dtype=np.int64))
        valid_tracks = [valid_tracks[int(i)] for i in idx]

    all_pts: list[np.ndarray] = []
    all_en: list[np.ndarray] = []
    all_tm: list[np.ndarray] = []
    lines: list[list[int]] = []
    track_ids: list[int] = []
    species_ids: list[int] = []
    generations: list[int] = []

    offset = 0
    for trk in valid_tracks:
        pts_full = np.asarray(trk.traj_pos_nm, dtype=np.float64)
        n_full = pts_full.shape[0]
        if max_points_per_track > 0 and n_full > max_points_per_track:
            sample_idx = np.unique(
                np.linspace(0, n_full - 1, max_points_per_track, dtype=np.int64)
            )
            pts = decimate_trajectory(pts_full, max_points=max_points_per_track)
            if len(pts) != len(sample_idx):
                sample_idx = np.unique(np.linspace(0, n_full - 1, len(pts), dtype=np.int64))
        else:
            pts = pts_full
            sample_idx = np.arange(n_full, dtype=np.int64)

        n_pts = int(pts.shape[0])
        all_pts.append(pts)
        lines.append(list(range(offset, offset + n_pts)))
        offset += n_pts

        raw_en = getattr(trk, "traj_energy_eV", None)
        if raw_en is not None and len(raw_en) == n_full:
            all_en.append(np.asarray(raw_en, dtype=np.float64)[sample_idx])
        else:
            all_en.append(np.full(n_pts, float(getattr(trk, "initial_energy_eV", 0.0)), dtype=np.float64))

        raw_tm = getattr(trk, "traj_time_ns", None)
        if raw_tm is not None and len(raw_tm) == n_full:
            all_tm.append(np.asarray(raw_tm, dtype=np.float64)[sample_idx])
        else:
            all_tm.append(np.zeros(n_pts, dtype=np.float64))

        track_ids.append(int(getattr(trk, "track_id", 0)))
        species_ids.append(int(getattr(trk, "species", 0)))
        generations.append(int(getattr(trk, "generation", 0)))

    if all_pts:
        vertices = np.vstack(all_pts)
        point_data = {
            "energy_eV": np.concatenate(all_en),
            "time_ns": np.concatenate(all_tm),
        }
        cell_data = {
            "track_id": np.asarray(track_ids, dtype=np.int32),
            "species": np.asarray(species_ids, dtype=np.int32),
            "generation": np.asarray(generations, dtype=np.int32),
        }
    else:
        vertices = np.empty((0, 3), dtype=np.float64)
        point_data = None
        cell_data = None

    return write_vtp_polydata(
        output_path,
        vertices=vertices,
        faces=None,
        lines=lines,
        point_data=point_data,
        cell_data=cell_data,
    )


__all__ = [
    "SUPPORTED_EXPORT_FORMATS",
    "export_geometry_meshes",
    "export_geometry_per_volume",
    "export_glb",
    "export_html",
    "export_obj",
    "export_scene",
    "export_stl",
    "export_trajectories_vtp",
    "export_vtp",
    "write_vtp_polydata",
]
