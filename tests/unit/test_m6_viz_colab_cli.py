"""Unit tests for Milestone M6: 3D/2D visualization, CAD/VTK export, CLI, Colab notebooks & README."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import struct
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import plotly.graph_objects as go
import pytest
import tifffile
import trimesh
import yaml

from vsem_eb_ss.charging import ChargingSolver, Grid3D
from vsem_eb_ss.cli import main as cli_main
from vsem_eb_ss.core.schema import (
    BeamEvent,
    ParticleSpecies,
    ProcessType,
    SEMImage,
    SimTrack,
    SimVertex,
)
from vsem_eb_ss.fields import CompositeEMField, ExtractorField, GridPotentialEField
from vsem_eb_ss.geometry import (
    Box,
    ContactHole,
    FinFET,
    GeoManager,
    GeoVolume,
    Via,
    VolumeRole,
)
from vsem_eb_ss.materials import CANONICAL_MATERIALS, GeoMaterial, MaterialCategory
from vsem_eb_ss.transport import TransportEngine
from vsem_eb_ss.viz import (
    CATEGORY_COLORS,
    MATERIAL_COLORS,
    ROLE_STYLE,
    SPECIES_COLORS,
    Scene3DBuilder,
    build_scene3d,
    compute_scale_bar,
    decimate_trajectory,
    export_geometry_per_volume,
    export_scene,
    format_sem_metadata,
    plot_multichannel_sem,
    plot_sem_image,
    render_scene_html,
    resolve_volume_style,
    save_figure,
    save_png,
    save_tiff16,
    write_vtp_polydata,
)
from vsem_eb_ss.viz.scene3d import _infer_mesh_color

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
NOTEBOOK_NAMES = (
    "01_quickstart_sem_gpu.ipynb",
    "02_charging_vc_and_acc.ipynb",
    "03_root_cmssw_detector_analysis.ipynb",
    "04_3d_wafer_and_trajectories.ipynb",
)
VSEM_SIM_BIN = Path(sys.executable).parent / "vsem-sim"


def _load_check_secrets_module() -> Any:
    if "check_secrets_mod" in sys.modules:
        return sys.modules["check_secrets_mod"]
    script_path = REPO_ROOT / "scripts" / "check_secrets.py"
    spec = importlib.util.spec_from_file_location("check_secrets_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_png_chunks(raw: bytes) -> list[tuple[bytes, bytes]]:
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        crc_stored = struct.unpack(">I", raw[pos + 8 + length : pos + 12 + length])[0]
        crc_calc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        assert crc_stored == crc_calc
        chunks.append((ctype, cdata))
        pos += 12 + length
    return chunks


# ===========================================================================
# A. scene3d.py tests
# ===========================================================================


def test_material_category_role_and_species_color_coverage() -> None:
    for mat_name in CANONICAL_MATERIALS:
        assert mat_name in MATERIAL_COLORS, f"Missing MATERIAL_COLORS entry for {mat_name}"
        assert MATERIAL_COLORS[mat_name].startswith("#")
    for cat in MaterialCategory:
        assert cat in CATEGORY_COLORS
    for role in VolumeRole:
        assert role in ROLE_STYLE
    for sp in ParticleSpecies:
        assert sp in SPECIES_COLORS


def test_resolve_volume_style_specimen_detector_and_custom() -> None:
    mgr = GeoManager("StyleTest")
    custom_mat = GeoMaterial(
        name="GaN_Custom",
        category=MaterialCategory.SEMICONDUCTOR,
        Z_eff=19.0,
        A_eff=41.9,
        density_g_cm3=6.15,
        mean_excitation_eV=190.0,
    )
    med_custom = mgr.create_medium("Med_GaN", custom_mat)
    med_det = mgr.create_medium("Med_Det", "Si", is_sensitive_detector=True, detector_id=0)
    vol_custom = GeoVolume("GaN_Layer", Box(20, 20, 10), med_custom)
    vol_det = GeoVolume("Det_Active", Box(20, 20, 10), med_det)

    c_custom, op_custom = resolve_volume_style(vol_custom)
    assert c_custom == CATEGORY_COLORS[MaterialCategory.SEMICONDUCTOR]
    assert op_custom == pytest.approx(ROLE_STYLE[VolumeRole.SPECIMEN][1])

    c_det, op_det = resolve_volume_style(vol_det)
    assert c_det == ROLE_STYLE[VolumeRole.DETECTOR][0]
    assert op_det == pytest.approx(ROLE_STYLE[VolumeRole.DETECTOR][1])


def test_build_scene3d_geomanager_hides_vacuum_and_world_by_default() -> None:
    finfet = FinFET().build()
    fig_default = build_scene3d(finfet, resolution=16)
    names_default = [tr.name for tr in fig_default.data]
    assert len(names_default) >= 4
    assert all(isinstance(tr, go.Mesh3d) for tr in fig_default.data)
    assert "World" not in names_default

    fig_with_world = build_scene3d(finfet, resolution=16, show_world=True, show_vacuum=True)
    names_world = [tr.name for tr in fig_with_world.data]
    assert "World" in names_world

    # ContactHole contains an interior vacuum void that must be hidden by default
    hole = ContactHole().build()
    fig_hole = build_scene3d(hole, resolution=16)
    hole_names = [tr.name for tr in fig_hole.data]
    assert all("Void" not in n for n in hole_names)

    fig_hole_vac = build_scene3d(hole, resolution=16, show_vacuum=True)
    hole_vac_names = [tr.name for tr in fig_hole_vac.data]
    assert any("Void" in n for n in hole_vac_names)


def test_build_scene3d_from_mesh_dict() -> None:
    finfet = FinFET().build()
    meshes = finfet.export_meshes(resolution=16)
    fig = build_scene3d(meshes, title="Mesh Dict Scene")
    assert len(fig.data) >= 4
    assert all("World" != tr.name for tr in fig.data)
    assert fig.layout.scene.aspectmode == "data"
    assert fig.layout.scene.xaxis.title.text == "X (nm)"
    assert fig.layout.scene.yaxis.title.text == "Y (nm)"
    assert fig.layout.scene.zaxis.title.text == "Z (nm)"

    # Verify longer material tokens (SiO2, Si3N4) match before shorter substring (Si)
    # and 1-char materials (W, C) match exact alphanumeric tokens without false-matching Wafer/Chamber
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    fig_mat = build_scene3d(
        {
            "Wafer": box,
            "Oxide_SiO2": box,
            "Spacer_Si3N4": box,
            "Sub_Si": box,
            "W": box,
            "Plug_W": box,
            "C": box,
            "Layer_C": box,
            "Chamber": box,
        }
    )
    colors_by_name = {tr.name: tr.color for tr in fig_mat.data}
    assert colors_by_name["Oxide_SiO2"] == MATERIAL_COLORS["SiO2"]
    assert colors_by_name["Spacer_Si3N4"] == MATERIAL_COLORS["Si3N4"]
    assert colors_by_name["Sub_Si"] == MATERIAL_COLORS["Si"]
    assert colors_by_name["W"] == MATERIAL_COLORS["W"]
    assert colors_by_name["Plug_W"] == MATERIAL_COLORS["W"]
    assert colors_by_name["C"] == MATERIAL_COLORS["C"]
    assert colors_by_name["Layer_C"] == MATERIAL_COLORS["C"]
    assert colors_by_name["Wafer"] != MATERIAL_COLORS["W"]
    assert colors_by_name["Chamber"] == ROLE_STYLE[VolumeRole.CHAMBER_WALL][0]
    assert colors_by_name["Chamber"] != MATERIAL_COLORS["C"]
    assert _infer_mesh_color("W", 0, None) == MATERIAL_COLORS["W"]
    assert _infer_mesh_color("Plug_W", 0, None) == MATERIAL_COLORS["W"]
    assert _infer_mesh_color("C", 0, None) == MATERIAL_COLORS["C"]
    assert _infer_mesh_color("Layer_C", 0, None) == MATERIAL_COLORS["C"]
    assert _infer_mesh_color("Wafer", 0, None) != MATERIAL_COLORS["W"]
    assert _infer_mesh_color("Cap_Generic", 0, None) != MATERIAL_COLORS["C"]


def test_decimate_trajectory_and_species_lod() -> None:
    pts = np.column_stack(
        [np.linspace(0.0, 100.0, 500), np.zeros(500), np.linspace(50.0, -50.0, 500)]
    )
    dec = decimate_trajectory(pts, max_points=25)
    assert dec.shape[0] <= 25
    assert dec.shape[1] == 3
    assert np.allclose(dec[0], pts[0])
    assert np.allclose(dec[-1], pts[-1])

    short = pts[:5]
    assert np.array_equal(decimate_trajectory(short, max_points=25), short)

    with pytest.raises(ValueError):
        decimate_trajectory(np.zeros((10, 2)), max_points=5)
    with pytest.raises(ValueError):
        decimate_trajectory(pts, max_points=1)

    # Create 40 PE tracks + 3 BSE tracks + 2 SE1 tracks + 1 AUGER track and cap at max_tracks=10
    tracks: list[SimTrack] = []
    tid = 0
    for sp, count in (
        (ParticleSpecies.PE, 40),
        (ParticleSpecies.BSE, 3),
        (ParticleSpecies.SE1, 2),
        (ParticleSpecies.AUGER, 1),
    ):
        for k in range(count):
            traj = np.array(
                [[k, 0.0, 20.0], [k + 1.0, 1.0, 0.0], [k + 2.0, 2.0, -10.0]],
                dtype=np.float64,
            )
            tracks.append(
                SimTrack(
                    track_id=tid,
                    parent_track_id=-1 if sp == ParticleSpecies.PE else 0,
                    event_id=0,
                    generation=0 if sp == ParticleSpecies.PE else 1,
                    species=sp,
                    origin_volume_id=1,
                    initial_energy_eV=1000.0,
                    exit_energy_eV=10.0,
                    path_length_nm=30.0,
                    traj_pos_nm=traj,
                )
            )
            tid += 1

    verts = [
        SimVertex(
            vertex_id=i,
            track_id=0,
            pos_nm=np.array([float(i), 0.0, -float(i)], dtype=np.float64),
            time_ns=0.01 * i,
            process_type=ProcessType.ELASTIC,
            volume_id=1,
            energy_loss_eV=0.0,
        )
        for i in range(20)
    ]

    fig = (
        Scene3DBuilder("Tracks LOD")
        .add_tracks(tracks, max_tracks=10, max_points_per_track=10, show_endpoints=True)
        .add_vertices(verts, max_vertices=8)
        .build()
    )
    line_traces = [tr for tr in fig.data if isinstance(tr, go.Scatter3d) and tr.mode == "lines"]
    # All 4 species must survive stratified LOD selection
    assert len(line_traces) == 4
    color_by_prefix = {tr.name.split()[0]: tr.line.color for tr in line_traces}
    assert color_by_prefix["PE"] == SPECIES_COLORS[ParticleSpecies.PE]
    assert color_by_prefix["BSE"] == SPECIES_COLORS[ParticleSpecies.BSE]
    assert color_by_prefix["SE1"] == SPECIES_COLORS[ParticleSpecies.SE1]
    assert color_by_prefix["AUGER"] == SPECIES_COLORS[ParticleSpecies.AUGER]


def test_scene3d_field_slices_all_sources(tmp_path: Path) -> None:
    via_mgr = Via(
        diameter_nm=60.0,
        depth_nm=80.0,
        grounded=False,
        bottom_gap_nm=20.0,
        substrate_thickness_nm=60.0,
        wafer_width_nm=150.0,
        world_margin_nm=60.0,
    ).build()
    solver = ChargingSolver.from_geometry(via_mgr, spacing_nm=30.0)
    solver.deposit_charge(np.array([0.0, 0.0, -20.0]), charge_e=-5.0, energy_dep_eV=500.0)
    solver.update_fields(dt_ns=1.0)

    # 1. ChargingSolver across xy, xz, yz + vector cones
    b1 = Scene3DBuilder("ChargingSolver")
    b1.add_geometry(via_mgr, resolution=12)
    b1.add_field_slice(solver, plane="xz", quantity="potential_V", show_vectors=True, vector_stride=2)
    b1.add_field_slice(solver, plane="xy", position_nm=0.0, quantity="E_mag_V_nm")
    b1.add_field_slice(solver, plane="yz", quantity="charge_density_e_nm3")
    fig1 = b1.build()
    surfaces = [tr for tr in fig1.data if isinstance(tr, go.Surface)]
    assert len(surfaces) == 3

    # 2. charging_state dict from a real TransportEngine run
    ev = [
        BeamEvent(
            event_id=0,
            pixel_ix=0,
            pixel_iy=0,
            scan_time_ns=0.0,
            pos_nm=np.array([0.0, 0.0, 40.0]),
            dir=np.array([0.0, 0.0, -1.0]),
            energy_eV=1000.0,
            beam_current_pA=100.0,
            dwell_time_ns=5.0,
        )
    ]
    sim = TransportEngine(seed=1, charging_update_interval_events=1).run(
        via_mgr, ev, charging_solver=solver, backend="cpu"
    )
    assert sim.charging_state is not None
    fig2 = build_scene3d(via_mgr, field_source=sim.charging_state, field_plane="xz", field_quantity="potential_V")
    assert any(isinstance(tr, go.Surface) for tr in fig2.data)

    # 3. GridPotentialEField & (Grid3D, ndarray)
    grid_field: GridPotentialEField = solver.as_charging_field()
    fig3 = Scene3DBuilder().add_field_slice(grid_field, plane="xy", quantity="E_z_V_nm").build()
    assert len(fig3.data) == 1

    grid = Grid3D(origin_nm=(-30.0, -30.0, -30.0), spacing_nm=(15.0, 15.0, 15.0), shape=(4, 4, 4))
    vec_arr = np.ones((4, 4, 4, 3), dtype=np.float64) * 0.01
    fig4 = Scene3DBuilder().add_field_slice((grid, vec_arr), plane="xz", quantity="E_mag_V_nm", show_vectors=True).build()
    assert any(isinstance(tr, go.Surface) for tr in fig4.data)
    assert any(isinstance(tr, go.Cone) for tr in fig4.data)

    # 4. CompositeEMField + HTML export
    em = CompositeEMField([ExtractorField(E_ext_V_nm=1.0e-3, z_min_nm=0.0, z_max_nm=200.0)])
    fig5 = (
        Scene3DBuilder("EM Field")
        .add_field_slice(em, plane="xz", quantity="E_mag_V_nm", grid_resolution=8, show_vectors=True)
        .set_camera(eye=(2.0, 2.0, 1.2))
        .build()
    )
    html_path = render_scene_html(fig5, tmp_path / "scene.html")
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "<html" in content.lower() and "plotly" in content.lower()


# ===========================================================================
# B. exporters.py tests
# ===========================================================================


def test_export_stl_obj_glb_single_and_geomanager(tmp_path: Path) -> None:
    box_mesh = trimesh.creation.box(extents=[20.0, 30.0, 10.0])
    finfet = FinFET().build()

    for ext in (".stl", ".obj", ".glb"):
        p_single = export_scene(box_mesh, tmp_path / f"box{ext}")
        assert p_single.exists() and p_single.stat().st_size > 0
        reloaded_single = trimesh.load(p_single)
        if isinstance(reloaded_single, trimesh.Scene):
            assert len(reloaded_single.geometry) >= 1
        else:
            assert len(reloaded_single.vertices) > 0 and len(reloaded_single.faces) > 0

        p_geo = export_scene(finfet, tmp_path / f"finfet{ext}", resolution=16)
        assert p_geo.exists() and p_geo.stat().st_size > 0
        reloaded_geo = trimesh.load(p_geo)
        if ext == ".glb":
            assert isinstance(reloaded_geo, trimesh.Scene)
            assert len(reloaded_geo.geometry) >= 4
        elif isinstance(reloaded_geo, trimesh.Scene):
            assert len(reloaded_geo.geometry) >= 1
        else:
            assert len(reloaded_geo.faces) > 0


def test_export_vtp_valid_vtk_xml_with_scalars(tmp_path: Path) -> None:
    finfet = FinFET().build()
    p_vtp = export_scene(finfet, tmp_path / "finfet.vtp", resolution=16)
    root = ET.fromstring(p_vtp.read_text(encoding="utf-8"))
    assert root.tag == "VTKFile"
    assert root.attrib["type"] == "PolyData"

    piece = root.find("./PolyData/Piece")
    assert piece is not None
    n_pts = int(piece.attrib["NumberOfPoints"])
    n_polys = int(piece.attrib["NumberOfPolys"])
    assert n_pts > 0 and n_polys > 0

    cell_arrays = {el.attrib["Name"]: el for el in piece.findall("./CellData/DataArray")}
    assert "node_id" in cell_arrays and "medium_id" in cell_arrays
    assert len((cell_arrays["node_id"].text or "").split()) == n_polys

    polys_arrays = {el.attrib["Name"]: el for el in piece.findall("./Polys/DataArray")}
    conn = [int(x) for x in (polys_arrays["connectivity"].text or "").split()]
    offsets = [int(x) for x in (polys_arrays["offsets"].text or "").split()]
    assert len(conn) == 3 * n_polys
    assert offsets == [3 * (i + 1) for i in range(n_polys)]

    # Custom PointData + CellData + polyline support
    box_mesh = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    n_v = len(box_mesh.vertices)
    n_f = len(box_mesh.faces)
    p_custom = export_scene(
        box_mesh,
        tmp_path / "custom.vtp",
        point_data={"potential_V": np.linspace(-1.0, 1.0, n_v)},
        cell_data={"flux": np.ones(n_f, dtype=np.float32), "normal_vec": np.zeros((n_f, 3))},
    )
    root2 = ET.fromstring(p_custom.read_text(encoding="utf-8"))
    p2 = root2.find("./PolyData/Piece")
    assert p2 is not None
    pd_names = {el.attrib["Name"] for el in p2.findall("./PointData/DataArray")}
    cd_map = {el.attrib["Name"]: el for el in p2.findall("./CellData/DataArray")}
    assert "potential_V" in pd_names
    assert "flux" in cd_map and cd_map["normal_vec"].attrib["NumberOfComponents"] == "3"

    # Polyline-only VTP (e.g., particle tracks)
    p_lines = write_vtp_polydata(
        tmp_path / "tracks.vtp",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0]], dtype=np.float64),
        lines=[[0, 1, 2]],
        cell_data={"species": np.array([1], dtype=np.int32)},
    )
    root3 = ET.fromstring(p_lines.read_text(encoding="utf-8"))
    p3 = root3.find("./PolyData/Piece")
    assert p3 is not None and p3.attrib["NumberOfLines"] == "1"


def test_export_html_and_per_volume_and_errors(tmp_path: Path) -> None:
    finfet = FinFET().build()
    p_html1 = export_scene(finfet, tmp_path / "geo.html", resolution=12)
    assert p_html1.exists() and "plotly" in p_html1.read_text(encoding="utf-8").lower()

    fig = build_scene3d(finfet, resolution=12)
    p_html2 = export_scene(fig, tmp_path / "fig.html")
    assert p_html2.exists() and p_html2.stat().st_size > 0

    per_stl = export_geometry_per_volume(finfet, tmp_path / "parts_stl", fmt=".stl", resolution=12)
    per_vtp = export_geometry_per_volume(finfet, tmp_path / "parts_vtp", fmt=".vtp", resolution=12)
    assert len(per_stl) >= 4 and len(per_stl) == len(per_vtp)
    assert all(p.exists() and p.stat().st_size > 0 for p in per_stl.values())
    assert all(p.exists() and p.stat().st_size > 0 for p in per_vtp.values())

    with pytest.raises(ValueError, match="Unsupported export format"):
        export_scene(finfet, tmp_path / "bad.xyz")
    with pytest.raises(TypeError, match="Cannot export"):
        export_scene(fig, tmp_path / "bad.stl")
    with pytest.raises(ValueError, match="has length"):
        export_scene(
            trimesh.creation.box(),
            tmp_path / "bad_len.vtp",
            cell_data={"bad": np.zeros(1)},
        )


# ===========================================================================
# C. image2d.py tests
# ===========================================================================


def test_compute_scale_bar_across_resolutions() -> None:
    sb_fine = compute_scale_bar(256, 0.1)  # FOV 25.6 nm -> ~5 nm
    assert sb_fine.label.endswith("nm")
    assert 0.05 <= sb_fine.length_px / 256.0 <= 0.45

    sb_mid = compute_scale_bar(128, 5.0)  # FOV 640 nm -> ~100 or 200 nm
    assert sb_mid.label.endswith("nm")
    assert sb_mid.length_nm in (100.0, 200.0)

    sb_um = compute_scale_bar(512, 10.0)  # FOV 5120 nm -> 1 µm
    assert sb_um.label == "1 µm"
    assert sb_um.length_nm == pytest.approx(1000.0)

    with pytest.raises(ValueError):
        compute_scale_bar(0, 1.0)
    with pytest.raises(ValueError):
        compute_scale_bar(100, -1.0)


def test_plot_sem_image_and_multichannel_missing_dqe(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    etd = rng.uniform(100.0, 500.0, size=(32, 32))
    bse_sum = rng.uniform(50.0, 200.0, size=(32, 32))
    bse_diff = rng.normal(0.0, 25.0, size=(32, 32))
    flat = np.zeros((32, 32), dtype=np.float64)

    # Note: BSE_A_plus_B and BSE_A_minus_B are intentionally absent from dqe_by_channel
    sem = SEMImage(
        channels={
            "ETD": etd,
            "BSE_A_plus_B": bse_sum,
            "BSE_A_minus_B": bse_diff,
            "FLAT": flat,
        },
        pixel_size_nm=5.0,
        dwell_time_ns=20.0,
        scan_rate_MHz=50.0,
        frame_count=2,
        snr_by_channel={"ETD": 14.2, "BSE_A_plus_B": 9.5, "BSE_A_minus_B": 4.1, "FLAT": 0.0},
        dqe_by_channel={"ETD": 0.72},
        metadata={"beam_energy_eV": 2000.0, "beam_current_pA": 100.0, "temperature_K": 300.0},
    )

    banner_etd = format_sem_metadata(sem, "ETD")
    assert "E0=2 keV" in banner_etd and "DQE=0.72" in banner_etd
    banner_bse = format_sem_metadata(sem, "BSE_A_minus_B")
    assert "BSE_A_minus_B" in banner_bse and "DQE=" not in banner_bse

    fig1 = plot_sem_image(sem, channel="ETD", show_scale_bar=True, show_metadata=True, show_histogram=True, show_colorbar=True)
    p1 = save_figure(fig1, tmp_path / "single.png", dpi=100)
    assert p1.exists() and p1.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    fig_flat = plot_sem_image(sem, channel="FLAT", show_histogram=False)
    p_flat = save_figure(fig_flat, tmp_path / "flat.png", dpi=80)
    assert p_flat.exists()

    fig_multi = plot_multichannel_sem(sem, show_scale_bar=True, show_metadata=True, show_histogram=True)
    # Figure-level footer should show shared beam/scan metadata without repeating channel-0 SNR/DQE
    footer_texts = [t.get_text() for t in fig_multi.texts]
    assert len(footer_texts) == 1
    assert "E0=2 keV" in footer_texts[0]
    assert "SNR=" not in footer_texts[0] and "DQE=" not in footer_texts[0]
    p_multi = save_figure(fig_multi, tmp_path / "multi.png", dpi=100)
    assert p_multi.exists() and p_multi.stat().st_size > 0


def test_image2d_nonfinite_nan_and_inf_preserved_without_warnings(tmp_path: Path) -> None:
    mixed = np.linspace(10.0, 100.0, 64, dtype=np.float64).reshape(8, 8)
    mixed[0, 0] = np.nan
    mixed[0, 1] = np.inf
    mixed[0, 2] = -np.inf

    div_mixed = np.linspace(-50.0, 50.0, 64, dtype=np.float64).reshape(8, 8)
    div_mixed[0, 0] = np.nan
    div_mixed[0, 1] = np.inf
    div_mixed[0, 2] = -np.inf

    all_nonfinite = np.full((4, 4), np.nan, dtype=np.float64)
    all_nonfinite[0, 1] = np.inf
    all_nonfinite[0, 2] = -np.inf

    sem_mixed = SEMImage(
        channels={
            "ETD": mixed,
            "BSE_A_minus_B": div_mixed,
            "ALL_BAD": all_nonfinite,
        },
        pixel_size_nm=1.0,
        dwell_time_ns=10.0,
        scan_rate_MHz=100.0,
        frame_count=1,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        # 1. plot_sem_image (standard + diverging + all-nonfinite)
        fig_std = plot_sem_image(mixed, pixel_size_nm=1.0, show_histogram=True)
        disp_std = np.asarray(fig_std.axes[0].images[0].get_array(), dtype=np.float64)
        assert np.all(np.isfinite(disp_std))
        assert disp_std[1:, :].max() > 0.8
        assert disp_std[1:, :].min() < disp_std[1:, :].max()

        fig_div = plot_sem_image(div_mixed, pixel_size_nm=1.0, cmap="RdBu_r", show_histogram=True)
        disp_div = np.asarray(fig_div.axes[0].images[0].get_array(), dtype=np.float64)
        assert np.all(np.isfinite(disp_div))
        assert disp_div[1:, :].min() < 0.0 and disp_div[1:, :].max() > 0.0
        assert disp_div[0, 0] == pytest.approx(0.0)
        assert disp_div[0, 1] > 0.0 and disp_div[0, 2] < 0.0

        fig_bad = plot_sem_image(all_nonfinite, pixel_size_nm=1.0, show_histogram=True)
        disp_bad = np.asarray(fig_bad.axes[0].images[0].get_array(), dtype=np.float64)
        assert np.all(disp_bad == 0.0)

        # 2. plot_multichannel_sem
        fig_multi = plot_multichannel_sem(sem_mixed, show_histogram=True)
        etd_disp = np.asarray(fig_multi.axes[0].images[0].get_array(), dtype=np.float64)
        assert np.all(np.isfinite(etd_disp))
        assert etd_disp[1:, :].max() > 0.8

        # 3. save_tiff16 (mixed + all-nonfinite)
        p_tif = save_tiff16(mixed, tmp_path / "mixed.tif", pixel_size_nm=1.0)
        t_mixed = tifffile.imread(p_tif)
        assert t_mixed.dtype == np.uint16
        assert int(t_mixed[1:, :].min()) < int(t_mixed[1:, :].max())
        assert int(t_mixed[1:, :].max()) > 50000

        p_tif_bad = save_tiff16(all_nonfinite, tmp_path / "all_bad.tif", pixel_size_nm=1.0)
        assert np.all(tifffile.imread(p_tif_bad) == 0)

        # 4. save_png: 16-bit grayscale, 8-bit grayscale, and RGB colormap
        p_png16 = save_png(mixed, tmp_path / "mixed16.png", bit_depth=16, pixel_size_nm=1.0)
        ch16 = _parse_png_chunks(p_png16.read_bytes())
        raw16 = zlib.decompress(b"".join(d for t, d in ch16 if t == b"IDAT"))
        rows16 = np.frombuffer(raw16, dtype=np.uint8).reshape(8, 1 + 16)
        arr16 = np.frombuffer(rows16[:, 1:].tobytes(), dtype=">u2").reshape(8, 8).astype(np.uint16)
        assert int(arr16[1:, :].max()) > 50000
        assert int(arr16[1:, :].min()) < int(arr16[1:, :].max())

        p_png8 = save_png(mixed, tmp_path / "mixed8.png", bit_depth=8, pixel_size_nm=1.0)
        ch8 = _parse_png_chunks(p_png8.read_bytes())
        raw8 = zlib.decompress(b"".join(d for t, d in ch8 if t == b"IDAT"))
        arr8 = np.frombuffer(raw8, dtype=np.uint8).reshape(8, 1 + 8)[:, 1:]
        assert int(arr8[1:, :].max()) > 200
        assert int(arr8[1:, :].min()) < int(arr8[1:, :].max())

        p_png_rgb = save_png(mixed, tmp_path / "mixed_rgb.png", colormap="inferno", pixel_size_nm=1.0)
        ch_rgb = _parse_png_chunks(p_png_rgb.read_bytes())
        raw_rgb = zlib.decompress(b"".join(d for t, d in ch_rgb if t == b"IDAT"))
        arr_rgb = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(8, 1 + 24)[:, 1:].reshape(8, 8, 3)
        assert int(arr_rgb[1:, :, :].max()) > 200
        assert int(arr_rgb[1:, :, :].min()) < int(arr_rgb[1:, :, :].max())

        p_png_bad = save_png(all_nonfinite, tmp_path / "bad16.png", bit_depth=16)
        ch_bad = _parse_png_chunks(p_png_bad.read_bytes())
        raw_bad = zlib.decompress(b"".join(d for t, d in ch_bad if t == b"IDAT"))
        rows_bad = np.frombuffer(raw_bad, dtype=np.uint8).reshape(4, 1 + 8)
        arr_bad = np.frombuffer(rows_bad[:, 1:].tobytes(), dtype=">u2").reshape(4, 4)
        assert np.all(arr_bad == 0)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warnings]}"


def test_save_tiff16_exact_lossless_roundtrip(tmp_path: Path) -> None:
    exact = np.arange(16 * 20, dtype=np.uint16).reshape(16, 20) * np.uint16(180)
    p_tif = save_tiff16(exact, tmp_path / "exact.tif", pixel_size_nm=2.5)
    loaded = tifffile.imread(p_tif)
    assert loaded.dtype == np.uint16
    assert np.array_equal(loaded, exact)

    with tifffile.TiffFile(p_tif) as tf:
        desc = json.loads(tf.pages[0].description)
        assert desc["pixel_size_nm"] == pytest.approx(2.5)

    sem = SEMImage(
        channels={"ETD": np.linspace(0.0, 10.0, 64).reshape(8, 8)},
        pixel_size_nm=4.0,
        dwell_time_ns=10.0,
        scan_rate_MHz=100.0,
        frame_count=1,
    )
    p_sem = save_tiff16(sem, tmp_path / "sem.tif", channel="ETD")
    arr_sem = tifffile.imread(p_sem)
    assert arr_sem.dtype == np.uint16
    assert arr_sem.min() == 0 and arr_sem.max() == 65535


def test_save_png_16bit_8bit_and_colormap_zero_pillow(tmp_path: Path) -> None:
    # Verify image2d does not import PIL
    import vsem_eb_ss.viz.image2d as img_mod

    src_text = Path(img_mod.__file__).read_text(encoding="utf-8")
    assert "import PIL" not in src_text and "from PIL" not in src_text

    # 1. Lossless 16-bit grayscale PNG exact pixel verification
    exact16 = np.array([[0, 257, 4096, 65535], [100, 12345, 54321, 32768]], dtype=np.uint16)
    p16 = save_png(exact16, tmp_path / "exact16.png", bit_depth=16, pixel_size_nm=1.5)
    chunks16 = _parse_png_chunks(p16.read_bytes())
    w, h, bit_depth, color_type, *_ = struct.unpack(">IIBBBBB", chunks16[0][1])
    assert (w, h, bit_depth, color_type) == (4, 2, 16, 0)

    idat16 = b"".join(d for t, d in chunks16 if t == b"IDAT")
    raw_scan = zlib.decompress(idat16)
    # 2 rows * (1 filter byte + 4 * 2 bytes) = 18 bytes
    rows = np.frombuffer(raw_scan, dtype=np.uint8).reshape(2, 1 + 8)
    assert np.all(rows[:, 0] == 0)
    decoded16 = np.frombuffer(rows[:, 1:].tobytes(), dtype=">u2").reshape(2, 4).astype(np.uint16)
    assert np.array_equal(decoded16, exact16)

    text_map = {}
    for t, d in chunks16:
        if t == b"tEXt":
            k, v = d.split(b"\x00", 1)
            text_map[k.decode("latin-1")] = v.decode("latin-1")
    assert text_map["Software"] == "VSEM_EB_SS"
    assert text_map["pixel_size_nm"] == "1.5"

    # 2. Lossless 8-bit grayscale PNG
    exact8 = np.array([[0, 64, 128, 255], [10, 20, 30, 40]], dtype=np.uint8)
    p8 = save_png(exact8, tmp_path / "exact8.png", bit_depth=8)
    chunks8 = _parse_png_chunks(p8.read_bytes())
    assert struct.unpack(">IIBBBBB", chunks8[0][1])[:4] == (4, 2, 8, 0)

    # 3. Colormapped 8-bit RGB PNG
    p_rgb = save_png(exact16, tmp_path / "inferno.png", colormap="inferno")
    chunks_rgb = _parse_png_chunks(p_rgb.read_bytes())
    assert struct.unpack(">IIBBBBB", chunks_rgb[0][1])[:4] == (4, 2, 8, 2)


# ===========================================================================
# D. cli.py tests
# ===========================================================================


def test_cli_version_help_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    rc_ver = cli_main(["--version"])
    assert rc_ver == 0
    assert "vsem-sim" in capsys.readouterr().out

    rc_txt = cli_main(["info"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "VSEM_EB_SS" in out_txt and "Backend:" in out_txt

    rc_json = cli_main(["info", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["materials"]) == 11
    assert "active_backend" in payload["backend"]

    # Subprocess check via installed .venv/bin/vsem-sim wrapper
    assert VSEM_SIM_BIN.exists()
    proc = subprocess.run(
        [str(VSEM_SIM_BIN), "info", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    sub_payload = json.loads(proc.stdout)
    assert sub_payload["version"] == payload["version"]


def test_cli_run_redigitize_and_export_image_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "sim.yaml"
    cfg_data = {
        "geometry": {"preset": "trench", "with_chamber": True},
        "beam": {"energy_eV": 1500.0, "z_start_nm": 200.0},
        "scan": {
            "nx": 4,
            "ny": 4,
            "pixel_size_nm": 15.0,
            "dwell_time_ns": 5.0,
            "beam_current_pA": 64.0,
            "seed": 11,
        },
        "detectors": [{"type": "etd", "grid_bias_V": 300.0}, {"type": "bse_ssd"}],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    root_out = tmp_path / "run.root"
    tif_out = tmp_path / "run.tif"
    png_out = tmp_path / "run.png"
    html_out = tmp_path / "run.html"

    rc_run = cli_main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--energy",
            "1200",
            "--output",
            str(root_out),
            "--export-tiff",
            str(tif_out),
            "--export-png",
            str(png_out),
            "--export-html",
            str(html_out),
            "--json",
        ]
    )
    assert rc_run == 0
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["n_tracks"] > 0
    assert root_out.exists() and tif_out.exists() and png_out.exists() and html_out.exists()
    assert tifffile.imread(tif_out).shape == (4, 4)

    # Decoupled redigitize inferring ScanConfig directly from run.root
    h5_redigi = tmp_path / "redigi.h5"
    rc_redigi = cli_main(
        [
            "redigitize",
            "--hits",
            str(root_out),
            "--detectors",
            "etd,inlens",
            "--etd-grid-bias",
            "-50",
            "--inlens-retarding",
            "10",
            "--output",
            str(h5_redigi),
            "--json",
        ]
    )
    assert rc_redigi == 0
    redigi_summary = json.loads(capsys.readouterr().out)
    assert redigi_summary["shape_xy"] == [4, 4]
    assert h5_redigi.exists()

    # export-image: raw 16-bit TIFF, 8-bit PNG, annotated PNG, multichannel PNG
    img_tif = tmp_path / "exp.tif"
    img_png = tmp_path / "exp8.png"
    img_ann = tmp_path / "exp_ann.png"
    img_multi = tmp_path / "exp_multi.png"
    assert cli_main(["export-image", "--input", str(root_out), "--output", str(img_tif)]) == 0
    assert cli_main(["export-image", "--input", str(root_out), "--output", str(img_png), "--bit-depth", "8"]) == 0
    assert cli_main(["export-image", "--input", str(root_out), "--output", str(img_ann), "--annotated"]) == 0
    assert cli_main(["export-image", "--input", str(root_out), "--output", str(img_multi), "--multichannel"]) == 0
    for p in (img_tif, img_png, img_ann, img_multi):
        assert p.exists() and p.stat().st_size > 0


def test_cli_export_mesh_formats(tmp_path: Path) -> None:
    for ext in (".stl", ".obj", ".glb", ".vtp", ".html"):
        out = tmp_path / f"via{ext}"
        rc = cli_main(["export-mesh", "--geometry", "via", "--output", str(out), "--resolution", "16"])
        assert rc == 0
        assert out.exists() and out.stat().st_size > 0

    parts_dir = tmp_path / "via_parts"
    rc_pv = cli_main(
        [
            "export-mesh",
            "--geometry",
            "via",
            "--per-volume-dir",
            str(parts_dir),
            "--per-volume-fmt",
            ".vtp",
            "--resolution",
            "12",
        ]
    )
    assert rc_pv == 0
    assert len(list(parts_dir.glob("*.vtp"))) >= 3


def test_cli_invalid_inputs_clean_nonzero_no_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_yaml = tmp_path / "malformed.yaml"
    bad_yaml.write_text("geometry: [unclosed\n", encoding="utf-8")

    invalid_cases = [
        ["run", "--energy", "-100"],
        ["run", "--pixel-size", "0"],
        ["run", "--dwell", "10", "--scan-rate", "50"],
        ["run", "--config", str(tmp_path / "nonexistent.yaml")],
        ["run", "--config", str(bad_yaml)],
        ["run", "--geometry", "bogus_preset"],
        ["export-mesh", "--geometry", "finfet", "--output", str(tmp_path / "bad.xyz")],
        ["export-mesh", "--geometry", "finfet"],
        ["redigitize", "--hits", str(tmp_path / "missing.root")],
        ["export-image", "--input", str(tmp_path / "missing.root"), "--output", str(tmp_path / "a.png")],
    ]

    for argv in invalid_cases:
        rc = cli_main(argv)
        captured = capsys.readouterr()
        assert rc != 0, f"Expected non-zero exit code for {argv}"
        assert "Traceback" not in captured.err
        assert captured.err.strip() != ""

    # Subprocess verification: no unhandled Python traceback on stderr
    proc = subprocess.run(
        [str(VSEM_SIM_BIN), "run", "--energy", "-50"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "Error:" in proc.stderr


# ===========================================================================
# E. Notebooks, README.md & Secret Hygiene tests
# ===========================================================================


@pytest.mark.parametrize("nb_name", NOTEBOOK_NAMES)
def test_notebooks_valid_nbformat_colab_metadata_and_zero_secrets(nb_name: str) -> None:
    nb_path = NOTEBOOK_DIR / nb_name
    assert nb_path.exists(), f"Missing notebook {nb_path}"

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat == 4
    assert nb.metadata.get("accelerator") == "GPU"

    full_text_parts: list[str] = []
    for cell in nb.cells:
        full_text_parts.append(cell.source)
        if cell.cell_type == "code":
            assert cell.outputs == [], f"Notebook {nb_name} has non-empty outputs in committed file"
            assert cell.execution_count is None
            # Must be pure valid Python (no IPython ! or % magics)
            ast.parse(cell.source)

    joined = "\n".join(full_text_parts)
    assert "https://github.com/zerovirgo/VSEM_EB_SS.git" in joined
    assert "google.colab.userdata" in joined
    assert "colab-badge.svg" in joined

    scanner = _load_check_secrets_module()
    findings = scanner.scan_notebook(nb_path)
    assert findings == [], f"Secret scanner flagged {nb_name}: {findings}"


@pytest.mark.parametrize("nb_name", NOTEBOOK_NAMES)
def test_notebooks_headless_cpu_execution(nb_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb_path = NOTEBOOK_DIR / nb_name
    nb = nbformat.read(nb_path, as_version=4)

    ns: dict[str, Any] = {}
    for cell in nb.cells:
        if cell.cell_type == "code":
            code = compile(cell.source, f"{nb_name}:{cell.get('id', 'cell')}", "exec")
            exec(code, ns)

    if nb_name == "01_quickstart_sem_gpu.ipynb":
        res = ns["result"]
        etd_hits = [h for h in res.detector_hits if h.detector_id == 0]
        assert len(etd_hits) > 0, "NB01 must record genuine ETD hits (detector_id == 0)"
        assert res.sem_image.dqe_by_channel.get("ETD", 0.0) > 0.0
        assert int(res.digis["ETD"].n_hits.sum()) > 0
        assert float(res.digis["ETD"].signal_analog.max()) > 0.0
        assert res.sem_image.dqe_by_channel.get("BSE_SSD", 0.0) > 0.0
        assert int(res.digis["BSE_SSD"].n_hits.sum()) > 0
    elif nb_name == "03_root_cmssw_detector_analysis.ipynb":
        out = ns["out"]
        redigi_img = ns["redigi_img"]
        etd_hits = [h for h in out.detector_hits if h.detector_id == 0]
        assert len(etd_hits) > 0, "NB03 must record genuine ETD hits (detector_id == 0)"
        assert out.sem_image.dqe_by_channel.get("BSE_SSD", 0.0) > 0.0
        assert int(out.digis["BSE_SSD"].n_hits.sum()) > 0
        assert redigi_img.dqe_by_channel.get("ETD_SE_pos300V", 0.0) > 0.0
        assert redigi_img.dqe_by_channel.get("BSE_SSD", 0.0) > 0.0
        assert (
            float(redigi_img.channels["ETD_SE_pos300V"].mean())
            > float(redigi_img.channels["ETD_BSE_neg50V"].mean())
        )


def test_readme_structure_badges_and_secret_hygiene() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.exists()
    text = readme_path.read_text(encoding="utf-8")

    for nb_name in NOTEBOOK_NAMES:
        badge_url = f"https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/{nb_name}"
        assert badge_url in text, f"Missing Colab badge URL for {nb_name}"

    assert "vsem-sim" in text
    assert "google.colab.userdata" in text
    assert "scripts/check_secrets.py" in text
    assert "https://github.com/zerovirgo/VSEM_EB_SS.git" in text
    # Must not advertise non-existent extras
    assert ".[viz]" not in text and ".[root]" not in text

    scanner = _load_check_secrets_module()
    findings = scanner.scan_file(readme_path)
    assert findings == [], f"Secret scanner flagged README.md: {findings}"
    assert os.environ.get("GH_TOKEN", "") not in text or os.environ.get("GH_TOKEN", "") == ""
