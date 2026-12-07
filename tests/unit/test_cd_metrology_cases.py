"""Unit tests for non-ideal reverse-engineered 3D FEOL & BEOL CD-SEM metrology specimens."""

from __future__ import annotations

import numpy as np
from scripts.run_g10e_wide_case_worker import _rasterize_mesh_node_z

from vsem_eb_ss.geometry import (
    BEOLCDSEMDamasceneTrenchSpecimen,
    Box,
    FEOLCDSEMOrthoBarSpecimen,
    GeoManager,
    GeoVolume,
    build_cd_metrology_chamber_geometry,
    compile_geometry,
)
from vsem_eb_ss.geometry.cd_metrology_cases import (
    build_heightfield_slab_mesh,
    build_nonideal_cd_bar_mesh,
    evaluate_beol_damascene_heightfield,
    generate_correlated_ler_1d,
)
from vsem_eb_ss.materials.library import get_material
from vsem_eb_ss.viz.g10e_viewer import _infer_point_surface_info


def test_nonideal_cd_bar_mesh_is_watertight_outward_oriented_tapered_and_rough() -> None:
    for orient in ("V", "H"):
        mesh_shape = build_nonideal_cd_bar_mesh(
            length_nm=80.0,
            mid_cd_nm=20.0,
            height_nm=43.0,
            swa_deg=84.5,
            r_top_nm=4.8,
            r_foot_nm=3.8,
            ler_sigma_nm=0.65,
            orientation=orient,
            seed=123,
        )
        tm = mesh_shape.to_trimesh()
        assert tm.is_watertight, f"Lofted non-ideal CD metrology bar ({orient}) must be 100% watertight"
        assert float(tm.volume) > 20_000.0, f"Outward-pointing face normals required (got volume={tm.volume})"

    # Aggressive sub-10 nm narrow-CD + high-LER stress test (verifies minor-axis floor prevents self-intersection)
    thin_mesh = build_nonideal_cd_bar_mesh(
        length_nm=64.0,
        mid_cd_nm=9.5,
        height_nm=36.0,
        swa_deg=83.8,
        r_top_nm=3.8,
        r_foot_nm=3.2,
        ler_sigma_nm=1.1,
        orientation="V",
        seed=909,
    )
    tm_thin = thin_mesh.to_trimesh()
    assert tm_thin.is_watertight
    assert float(tm_thin.volume) > 5_000.0

    mesh_v = build_nonideal_cd_bar_mesh(
        length_nm=80.0,
        mid_cd_nm=20.0,
        height_nm=43.0,
        swa_deg=84.5,
        r_top_nm=4.8,
        r_foot_nm=3.8,
        ler_sigma_nm=0.65,
        orientation="V",
        seed=123,
    )
    verts = mesh_v.vertices
    bot_ring = verts[verts[:, 2] < 0.05]
    top_ring = verts[verts[:, 2] > 39.0]
    bot_width = float(np.max(bot_ring[:, 0]) - np.min(bot_ring[:, 0]))
    top_width = float(np.max(top_ring[:, 0]) - np.min(top_ring[:, 0]))
    # Trapezoidal SWA < 90 deg + bottom footing + top corner rounding -> bottom strictly wider than top
    assert bot_width > top_width + 6.0

    # Verify non-zero correlated LER along straight sidewalls
    ler = generate_correlated_ler_1d(64, 80.0, sigma_nm=0.65, corr_len_nm=18.0, seed=7)
    assert abs(float(np.mean(ler))) < 1.0e-9
    assert 0.45 < float(np.std(ler)) < 0.85


def test_beol_heightfield_slab_is_watertight_with_arde_and_dogbone_rounding() -> None:
    xs = np.linspace(-288.0, 288.0, 73)
    ys = np.linspace(-288.0, 288.0, 73)
    zt = evaluate_beol_damascene_heightfield(xs, ys, ler_3sigma_nm=2.3, seed=808)

    # Long horizontal trench at y ~ +0.7 nm etches deeper (~-55 nm) than RIE-lagged short inner trench at y ~ +61.2 nm (~-38.5 nm)
    iy_long = int(np.argmin(np.abs(ys - 0.7)))
    iy_short = int(np.argmin(np.abs(ys - 61.2)))
    ix_ctr = int(np.argmin(np.abs(xs - 0.0)))
    assert float(zt[iy_long, ix_ctr]) < -52.0
    assert -42.0 < float(zt[iy_short, ix_ctr]) < -34.0

    # Dog-bone bulbous trench-end rounding: wider opening near x = +148 nm than mid-waist x = 0 nm on the central long trench
    ix_bulb = int(np.argmin(np.abs(xs - 148.0)))
    central_band = np.abs(ys - 0.7) < 35.0
    w_waist = int(np.sum(zt[central_band, ix_ctr] < -20.0))
    w_bulb = int(np.sum(zt[central_band, ix_bulb] < -20.0))
    assert w_bulb > w_waist

    slab = build_heightfield_slab_mesh(xs, ys, zt, z_bot_nm=-58.0)
    tm = slab.to_trimesh()
    assert tm.is_watertight, "Heightfield damascene trench slab must be 100% watertight"
    assert float(tm.volume) > 1.0e6, "Heightfield slab face normals must be outward-oriented"


def test_pitfall4_beol_mesh_ray_surface_and_triangle_rasterizer_resolve_arde_trenches() -> None:
    """Regression guard for Pitfall #4: never flatten TessellatedMesh trenches to outer AABB z_max."""
    mgr = GeoManager()
    vac = mgr.create_medium("World_Vac", get_material("Si"), is_floating_conductor=False)
    world = GeoVolume("World", Box(700.0, 700.0, 400.0), vac)
    mgr.set_top_volume(world)
    BEOLCDSEMDamasceneTrenchSpecimen(grid_n=73).build(mgr, world)
    mgr.rebuild_tree()

    spec_nodes = [n for n in mgr.get_all_nodes() if n.volume.name != "World"]
    _, z_ridge, mat_ridge, _, _, _ = _infer_point_surface_info(-112.0, 61.2, spec_nodes)
    _, z_short, mat_short, _, _, _ = _infer_point_surface_info(0.0, 61.2, spec_nodes)
    _, z_long, mat_long, _, _, _ = _infer_point_surface_info(0.0, 0.7, spec_nodes)
    assert mat_ridge == "SiO2" and -1.8 <= z_ridge <= 1.5
    assert mat_short == "SiO2" and -42.5 <= z_short <= -34.0
    assert mat_long == "SiO2" and -57.5 <= z_long <= -51.5

    slab_node = next(n for n in mgr.get_all_nodes() if "BCD3_EtchedLowK" in n.volume.name)
    xs = np.array([-112.0, 0.0], dtype=np.float64)
    ys = np.array([0.7, 61.2], dtype=np.float64)
    _, z_hi_sub, valid = _rasterize_mesh_node_z(slab_node, xs, ys, 0, 2, 0, 2)
    assert np.all(valid)
    assert -57.5 <= float(z_hi_sub[0, 1]) <= -51.5  # (x=0.0, y=0.7) full-depth long trench
    assert -42.5 <= float(z_hi_sub[1, 1]) <= -34.0  # (x=0.0, y=61.2) ARDE shallower short trench
    assert -1.8 <= float(z_hi_sub[1, 0]) <= 1.5     # (x=-112.0, y=61.2) unetched Low-k ridge


def test_feol_and_beol_cd_specimens_zero_overlaps_and_bvh_compile() -> None:
    feol_geo = build_cd_metrology_chamber_geometry(
        FEOLCDSEMOrthoBarSpecimen(), chamber_model="g10e", verify_overlaps=True
    )
    comp_feol = compile_geometry(feol_geo)
    assert comp_feol.n_triangles > 3000

    beol_geo = build_cd_metrology_chamber_geometry(
        BEOLCDSEMDamasceneTrenchSpecimen(grid_n=57), chamber_model="g10e", verify_overlaps=True
    )
    comp_beol = compile_geometry(beol_geo)
    assert comp_beol.n_triangles > 6000
