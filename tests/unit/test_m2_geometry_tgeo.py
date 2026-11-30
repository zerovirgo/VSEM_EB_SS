"""Unit tests for Milestone M2: ROOT TGeo-inspired 3D geometry & BVH navigator."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from vsem_eb_ss.geometry import (
    BoolOp,
    Box,
    ChamberBuilder,
    CompiledGeometry,
    CompositeShape,
    Cone,
    ContactHole,
    DefectParticle,
    ExtrudedPolygon,
    FinFET,
    GeoManager,
    GeoVolume,
    MetalLine,
    Navigator,
    OverlapError,
    Sphere,
    TessellatedMesh,
    Trench,
    Tube,
    Via,
    VolumeRole,
    WaferStack,
    compile_geometry,
    compose_transform,
    translation_matrix,
)
from vsem_eb_ss.materials import VACUUM, GeoMedium

# ---------------------------------------------------------------------------
# Group 1: Analytic CSG Primitives
# ---------------------------------------------------------------------------


def test_box_analytic_and_mesh() -> None:
    box = Box(100.0, 60.0, 40.0)
    bmin, bmax = box.bounding_box()
    np.testing.assert_allclose(bmin, [-50.0, -30.0, -20.0])
    np.testing.assert_allclose(bmax, [50.0, 30.0, 20.0])

    assert box.contains([0.0, 0.0, 0.0])
    assert box.contains([50.0, -30.0, 20.0])
    assert not box.contains([50.1, 0.0, 0.0])

    assert math.isclose(box.dist_from_inside([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 50.0, abs_tol=1e-12)
    assert math.isclose(box.dist_from_outside([-80.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 30.0, abs_tol=1e-12)
    assert math.isinf(box.dist_from_outside([-80.0, 0.0, 0.0], [-1.0, 0.0, 0.0]))

    assert math.isclose(box.safety([10.0, 0.0, 0.0], inside=True), 20.0, abs_tol=1e-12)
    assert math.isclose(box.safety([53.0, 34.0, 0.0], inside=False), 5.0, abs_tol=1e-12)

    n_top = box.normal([0.0, 0.0, 20.0], [0.0, 0.0, 1.0], inside=True)
    np.testing.assert_allclose(n_top, [0.0, 0.0, 1.0], atol=1e-12)

    mesh = box.to_trimesh()
    assert mesh.is_watertight
    assert math.isclose(abs(mesh.volume), 100.0 * 60.0 * 40.0, rel_tol=1e-6)


def test_tube_solid_hollow_and_sector() -> None:
    solid = Tube(r_max=25.0, dz=100.0)
    assert solid.contains([0.0, 0.0, 0.0])
    assert solid.contains([20.0, 0.0, 49.0])
    assert not solid.contains([26.0, 0.0, 0.0])
    assert math.isclose(solid.dist_from_inside([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 25.0, abs_tol=1e-12)
    assert math.isclose(solid.dist_from_outside([-40.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 15.0, abs_tol=1e-12)
    assert math.isclose(solid.safety([15.0, 0.0, 0.0], inside=True), 10.0, abs_tol=1e-12)
    np.testing.assert_allclose(solid.normal([25.0, 0.0, 0.0], [1.0, 0.0, 0.0], inside=True), [1.0, 0.0, 0.0])
    assert solid.to_trimesh(resolution=32).is_watertight

    hollow = Tube(r_max=30.0, r_min=10.0, dz=80.0)
    assert not hollow.contains([0.0, 0.0, 0.0])
    assert hollow.contains([20.0, 0.0, 0.0])
    assert math.isclose(hollow.dist_from_outside([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 10.0, abs_tol=1e-12)
    assert math.isclose(hollow.dist_from_inside([20.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), 10.0, abs_tol=1e-12)
    np.testing.assert_allclose(hollow.normal([10.0, 0.0, 0.0], [-1.0, 0.0, 0.0], inside=True), [-1.0, 0.0, 0.0])
    assert hollow.to_trimesh(resolution=32).is_watertight

    sector = Tube(r_max=30.0, r_min=10.0, dz=40.0, phi_min_deg=0.0, phi_max_deg=90.0)
    assert sector.contains([15.0, 15.0, 0.0])
    assert not sector.contains([-15.0, 15.0, 0.0])
    assert sector.to_trimesh(resolution=32).is_watertight


def test_cone_frustum_hollow_and_apex() -> None:
    frustum = Cone(r_bot=10.0, r_top=30.0, dz=40.0)
    # At z = 0, radius = 20.0
    assert frustum.contains([19.9, 0.0, 0.0])
    assert not frustum.contains([20.1, 0.0, 0.0])
    assert math.isclose(frustum.dist_from_inside([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 20.0, abs_tol=1e-10)
    assert math.isclose(frustum.dist_from_outside([-35.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 15.0, abs_tol=1e-10)
    n_wall = frustum.normal([20.0, 0.0, 0.0], [1.0, 0.0, 0.0], inside=True)
    # k = (30 - 10) / 40 = 0.5 -> outward normal proportional to (1, 0, -0.5)
    expected_n = np.array([1.0, 0.0, -0.5]) / math.hypot(1.0, 0.5)
    np.testing.assert_allclose(n_wall, expected_n, atol=1e-10)
    assert frustum.to_trimesh(resolution=32).is_watertight

    # Pointed cone (r_top == 0) must not emit degenerate triangles
    pointed = Cone(r_bot=20.0, r_top=0.0, dz=40.0)
    m_pointed = pointed.to_trimesh(resolution=32)
    assert m_pointed.is_watertight
    assert len(m_pointed.faces) > 0

    # Hollow frustum
    hollow = Cone(r_bot=20.0, r_top=30.0, dz=40.0, r_in_bot=5.0, r_in_top=10.0)
    assert not hollow.contains([0.0, 0.0, 0.0])
    assert hollow.contains([15.0, 0.0, 0.0])
    assert hollow.to_trimesh(resolution=32).is_watertight


def test_sphere_solid_and_hollow() -> None:
    s = Sphere(r_max=50.0)
    assert s.contains([0.0, 0.0, 0.0])
    assert not s.contains([51.0, 0.0, 0.0])
    assert math.isclose(s.dist_from_inside([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 50.0, abs_tol=1e-12)
    assert math.isclose(s.dist_from_outside([0.0, -80.0, 0.0], [0.0, 1.0, 0.0]), 30.0, abs_tol=1e-12)
    assert math.isclose(s.safety([30.0, 0.0, 0.0], inside=True), 20.0, abs_tol=1e-12)
    np.testing.assert_allclose(s.normal([50.0, 0.0, 0.0], [1.0, 0.0, 0.0], inside=True), [1.0, 0.0, 0.0])
    assert s.to_trimesh(resolution=32).is_watertight

    shell = Sphere(r_max=50.0, r_min=20.0)
    assert not shell.contains([0.0, 0.0, 0.0])
    assert shell.contains([35.0, 0.0, 0.0])
    assert math.isclose(shell.dist_from_outside([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 20.0, abs_tol=1e-12)
    assert math.isclose(shell.safety([30.0, 0.0, 0.0], inside=True), 10.0, abs_tol=1e-12)
    np.testing.assert_allclose(shell.normal([20.0, 0.0, 0.0], [-1.0, 0.0, 0.0], inside=True), [-1.0, 0.0, 0.0])


def test_extruded_polygon_convex_and_nonconvex() -> None:
    # Non-convex L-shaped polygon (area = 40*40 - 20*20 = 1200 nm^2)
    l_verts = [
        [0.0, 0.0],
        [40.0, 0.0],
        [40.0, 20.0],
        [20.0, 20.0],
        [20.0, 40.0],
        [0.0, 40.0],
    ]
    poly = ExtrudedPolygon(l_verts, dz=10.0)
    assert math.isclose(poly.area_2d, 1200.0, abs_tol=1e-9)
    assert poly.contains([10.0, 10.0, 0.0])
    assert poly.contains([10.0, 30.0, 0.0])
    assert not poly.contains([30.0, 30.0, 0.0])  # Concave cutout

    # Ray passing through concave cutout from left to right at y = 30
    assert math.isclose(poly.dist_from_outside([-10.0, 30.0, 0.0], [1.0, 0.0, 0.0]), 10.0, abs_tol=1e-10)
    assert math.isclose(poly.dist_from_inside([5.0, 30.0, 0.0], [1.0, 0.0, 0.0]), 15.0, abs_tol=1e-10)

    mesh = poly.to_trimesh()
    assert mesh.is_watertight
    assert math.isclose(abs(mesh.volume), 1200.0 * 10.0, rel_tol=1e-6)


def test_shape_validation_errors() -> None:
    with pytest.raises(ValueError):
        Box(0.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        Box(-1.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        Sphere(r_max=10.0, r_min=10.0)
    with pytest.raises(ValueError):
        Tube(r_max=10.0, r_min=12.0, dz=5.0)
    with pytest.raises(ValueError):
        Tube(r_max=10.0, dz=5.0, phi_min_deg=0.0, phi_max_deg=400.0)
    with pytest.raises(ValueError):
        Cone(r_bot=0.0, r_top=0.0, dz=10.0)
    with pytest.raises(ValueError):
        # Self-intersecting bowtie polygon
        ExtrudedPolygon([[0, 0], [10, 10], [10, 0], [0, 10]], dz=5.0)
    with pytest.raises(ValueError):
        # Collinear zero-area polygon
        ExtrudedPolygon([[0, 0], [5, 0], [10, 0]], dz=5.0)


# ---------------------------------------------------------------------------
# Group 2: Boolean CSG (CompositeShape)
# ---------------------------------------------------------------------------


def test_composite_union_subtraction_intersection() -> None:
    b1 = Box(40.0, 40.0, 40.0)
    b2 = Box(20.0, 20.0, 60.0)

    union = b1 | b2
    assert union.contains([0.0, 0.0, 25.0])
    assert union.contains([15.0, 0.0, 0.0])
    assert not union.contains([15.0, 0.0, 25.0])
    assert math.isclose(union.dist_from_inside([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]), 30.0, abs_tol=1e-10)

    sub = b1 - b2
    assert not sub.contains([0.0, 0.0, 0.0])
    assert sub.contains([15.0, 0.0, 0.0])
    # Ray from inside left wall (+x) hits cavity wall at x = -10
    assert math.isclose(sub.dist_from_inside([-15.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 5.0, abs_tol=1e-10)
    # Outward normal on cavity wall at x = -10 points INTO the subtracted cavity (+x)
    n_cav = sub.normal([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], inside=True)
    np.testing.assert_allclose(n_cav, [1.0, 0.0, 0.0], atol=1e-9)

    inter = b1 & b2
    assert inter.contains([5.0, 5.0, 15.0])
    assert not inter.contains([15.0, 0.0, 0.0])
    assert not inter.contains([0.0, 0.0, 25.0])


def test_composite_with_transform_and_fallback_trimesh() -> None:
    plate = Box(60.0, 60.0, 20.0)
    hole = Tube(r_max=10.0, dz=30.0)
    drilled = CompositeShape(plate, hole, BoolOp.SUBTRACTION, right_transform=translation_matrix(10.0, 0.0, 0.0))

    assert not drilled.contains([10.0, 0.0, 0.0])
    assert drilled.contains([-15.0, 0.0, 0.0])
    assert math.isclose(drilled.dist_from_inside([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 10.0, abs_tol=1e-9)

    mesh = drilled.to_trimesh(resolution=24)
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.faces) > 0


# ---------------------------------------------------------------------------
# Group 3: TessellatedMesh & STL / OBJ Round-Trip
# ---------------------------------------------------------------------------


def test_tessellated_mesh_stl_obj_roundtrip(tmp_path: Path) -> None:
    box = Box(40.0, 30.0, 20.0)
    tmesh = TessellatedMesh.from_trimesh(box.to_trimesh())

    assert tmesh.contains([0.0, 0.0, 0.0])
    assert not tmesh.contains([25.0, 0.0, 0.0])
    assert math.isclose(tmesh.dist_from_inside([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 20.0, abs_tol=1e-9)
    assert math.isclose(tmesh.dist_from_outside([-50.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 30.0, abs_tol=1e-9)
    assert math.isclose(tmesh.safety([5.0, 0.0, 0.0], inside=True), 10.0, abs_tol=1e-9)

    for ext in ("stl", "obj"):
        out_path = tmp_path / f"sample.{ext}"
        tmesh.export(out_path)
        reloaded = TessellatedMesh.from_file(out_path)
        bmin, bmax = reloaded.bounding_box()
        np.testing.assert_allclose(bmin, [-20.0, -15.0, -10.0], atol=1e-5)
        np.testing.assert_allclose(bmax, [20.0, 15.0, 10.0], atol=1e-5)
        assert reloaded.contains([0.0, 0.0, 0.0])
        assert not reloaded.contains([25.0, 0.0, 0.0])


def test_tessellated_mesh_validation_rejects_bad_inputs() -> None:
    # Degenerate zero-area triangle
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="degenerate"):
        TessellatedMesh(verts, faces)

    # Duplicate vertex index in face
    verts2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="duplicate"):
        TessellatedMesh(verts2, np.array([[0, 1, 1]]))

    # Out-of-range face index
    with pytest.raises(ValueError, match="out of range"):
        TessellatedMesh(verts2, np.array([[0, 1, 5]]))


# ---------------------------------------------------------------------------
# Group 4: TGeo Volume Hierarchy, divide(), Cycles, Overlaps, Export
# ---------------------------------------------------------------------------


def test_volume_hierarchy_transforms_and_shared_volume() -> None:
    mgr = GeoManager("HierarchyTest")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si")
    cu = mgr.create_medium("Cu", "Cu")

    world = GeoVolume("World", Box(500.0, 500.0, 500.0), vac)
    wafer = GeoVolume("Wafer", Box(200.0, 200.0, 100.0), si)
    pad = GeoVolume("Pad", Box(20.0, 20.0, 10.0), cu)

    wafer.add_node(pad, copy_id=0, transform_4x4=translation_matrix(-40.0, 0.0, 45.0))
    wafer.add_node(pad, copy_id=1, transform_4x4=compose_transform((40.0, 0.0, 45.0), (0.0, 0.0, 45.0)))
    world.add_node(wafer, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -50.0))
    mgr.set_top_volume(world)

    nodes = mgr.get_all_nodes()
    assert len(nodes) == 4
    pad0 = mgr.find_node("/World/Wafer_0/Pad_0")
    pad1 = mgr.find_node("/World/Wafer_0/Pad_1")
    assert pad0 is not None and pad1 is not None
    np.testing.assert_allclose(pad0.local_to_world_point([0.0, 0.0, 0.0]), [-40.0, 0.0, -5.0])
    np.testing.assert_allclose(pad1.local_to_world_point([0.0, 0.0, 0.0]), [40.0, 0.0, -5.0])
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []


def test_volume_divide_box_tube_cone() -> None:
    mgr = GeoManager("DivideTest")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si")

    world = GeoVolume("World", Box(500.0, 500.0, 500.0), vac)
    slab = GeoVolume("Slab", Box(100.0, 100.0, 40.0), si)
    slices = slab.divide("z", 4)
    assert len(slices) == 4
    world.add_node(slab, copy_id=0)

    ring = GeoVolume("Ring", Tube(r_max=40.0, r_min=20.0, dz=10.0), si)
    quads = ring.divide("phi", 4)
    assert len(quads) == 4
    world.add_node(ring, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, 60.0))

    cone = GeoVolume("Frustum", Cone(r_bot=10.0, r_top=30.0, dz=30.0), si)
    c_slices = cone.divide("z", 3)
    assert len(c_slices) == 3
    world.add_node(cone, copy_id=0, transform_4x4=translation_matrix(0.0, 0.0, -60.0))

    mgr.set_top_volume(world)
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []


def test_cycle_detection_raises() -> None:
    vac = GeoMedium(0, "Vac", VACUUM)
    a = GeoVolume("A", Box(100, 100, 100), vac)
    b = GeoVolume("B", Box(50, 50, 50), vac)
    c = GeoVolume("C", Box(20, 20, 20), vac)

    with pytest.raises(ValueError, match="Cyclic"):
        a.add_node(a)

    a.add_node(b)
    b.add_node(c)
    with pytest.raises(ValueError, match="Cyclic"):
        c.add_node(a)


def test_overlap_detection_sibling_and_extrusion() -> None:
    mgr = GeoManager("OverlapTest")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si")

    # 1. Sibling overlap
    world = GeoVolume("World", Box(500.0, 500.0, 500.0), vac)
    b1 = GeoVolume("B1", Box(40.0, 40.0, 40.0), si)
    b2 = GeoVolume("B2", Box(40.0, 40.0, 40.0), si)
    world.add_node(b1, copy_id=0, transform_4x4=translation_matrix(-10.0, 0.0, 0.0))
    world.add_node(b2, copy_id=0, transform_4x4=translation_matrix(+10.0, 0.0, 0.0))
    mgr.set_top_volume(world)

    recs = mgr.check_overlaps(tolerance_nm=1e-3)
    assert any(r.overlap_type == "sibling_overlap" for r in recs)
    with pytest.raises(OverlapError):
        mgr.check_overlaps(tolerance_nm=1e-3, raise_on_overlap=True)

    # 2. Daughter extrusion
    mgr2 = GeoManager("ExtrusionTest")
    vac2 = mgr2.create_medium("Vac", VACUUM, medium_id=0)
    si2 = mgr2.create_medium("Si", "Si")
    world2 = GeoVolume("World", Box(100.0, 100.0, 100.0), vac2)
    outer = GeoVolume("Outer", Box(40.0, 40.0, 40.0), si2)
    inner = GeoVolume("Inner", Box(60.0, 10.0, 10.0), si2)
    outer.add_node(inner, copy_id=0)
    world2.add_node(outer, copy_id=0)
    mgr2.set_top_volume(world2)

    recs2 = mgr2.check_overlaps(tolerance_nm=1e-3)
    assert any(r.overlap_type == "daughter_extrusion" for r in recs2)


def test_export_meshes() -> None:
    mgr = WaferStack([("Oxide", "SiO2", 50.0), ("Sub", "Si", 200.0)]).build()
    meshes = mgr.export_meshes(resolution=16)
    assert isinstance(meshes, dict)
    assert "/World" in meshes
    assert len(meshes) == 3
    for m in meshes.values():
        assert isinstance(m, trimesh.Trimesh)
        assert len(m.faces) > 0


# ---------------------------------------------------------------------------
# Group 5: Parametric Semiconductor Structure Builders
# ---------------------------------------------------------------------------


def test_wafer_stack_builder() -> None:
    stack = WaferStack(
        layers=[("PMMA", "PMMA", 30.0), ("SiO2", "SiO2", 70.0), ("Si", "Si", 200.0)],
        width_x_nm=400.0,
        width_y_nm=400.0,
        grounded_substrate=True,
    )
    assert math.isclose(stack.total_thickness_nm, 300.0)
    assert math.isclose(stack.bottom_z_nm, -300.0)

    mgr = stack.build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    nav = Navigator(mgr)
    c = nav.compiled

    _, m_vac = nav.locate_point([0.0, 0.0, 50.0])
    _, m_pmma = nav.locate_point([0.0, 0.0, -15.0])
    _, m_ox = nav.locate_point([0.0, 0.0, -60.0])
    _, m_si = nav.locate_point([0.0, 0.0, -150.0])

    assert c.medium_map[m_vac].material.name == "Vacuum"
    assert c.medium_map[m_pmma].material.name == "PMMA"
    assert c.medium_map[m_ox].material.name == "SiO2"
    assert c.medium_map[m_si].material.name == "Si"


def test_trench_straight_and_tapered() -> None:
    # Straight trench
    mgr_straight = Trench(width_nm=60.0, depth_nm=100.0, sidewall_angle_deg=90.0).build()
    assert mgr_straight.check_overlaps(tolerance_nm=1e-3) == []
    nav_s = Navigator(mgr_straight)
    _, m_gap = nav_s.locate_point([0.0, 0.0, -50.0])
    _, m_wall = nav_s.locate_point([60.0, 0.0, -50.0])
    _, m_sub = nav_s.locate_point([0.0, 0.0, -150.0])
    assert nav_s.compiled.medium_map[m_gap].material.name == "Vacuum"
    assert nav_s.compiled.medium_map[m_wall].material.name == "SiO2"
    assert nav_s.compiled.medium_map[m_sub].material.name == "Si"

    # Tapered trench (80 deg sidewall -> narrower at bottom)
    t_tap = Trench(width_nm=80.0, depth_nm=100.0, sidewall_angle_deg=80.0)
    assert t_tap.bottom_width_nm < 80.0
    mgr_tap = t_tap.build()
    assert mgr_tap.check_overlaps(tolerance_nm=1e-3) == []
    nav_t = Navigator(mgr_tap)
    # Near top at x = 35 nm is inside vacuum trench; near bottom at x = 35 nm is inside SiO2 wall
    _, m_top_edge = nav_t.locate_point([35.0, 0.0, -5.0])
    _, m_bot_edge = nav_t.locate_point([35.0, 0.0, -95.0])
    assert nav_t.compiled.medium_map[m_top_edge].material.name == "Vacuum"
    assert nav_t.compiled.medium_map[m_bot_edge].material.name == "SiO2"


def test_via_grounded_and_floating_pvc() -> None:
    # Grounded Cu via
    mgr_g = Via(diameter_nm=50.0, depth_nm=120.0, grounded=True, bias_voltage_V=2.5).build()
    assert mgr_g.check_overlaps(tolerance_nm=1e-3) == []
    nav_g = Navigator(mgr_g)
    nid_via, mid_via = nav_g.locate_point([0.0, 0.0, -60.0])
    assert nav_g.compiled.medium_map[mid_via].material.name == "Cu"
    assert not nav_g.compiled.node_is_floating[nid_via]
    assert math.isclose(nav_g.compiled.node_bias_voltage_V[nid_via], 2.5)

    # Floating Cu via (PVC) with bottom insulating gap
    via_f = Via(diameter_nm=50.0, bottom_diameter_nm=30.0, depth_nm=100.0, grounded=False, bottom_gap_nm=25.0)
    mgr_f = via_f.build()
    assert mgr_f.check_overlaps(tolerance_nm=1e-3) == []
    nav_f = Navigator(mgr_f)
    nid_fv, mid_fv = nav_f.locate_point([0.0, 0.0, -50.0])
    _, mid_gap = nav_f.locate_point([0.0, 0.0, -112.0])
    assert nav_f.compiled.medium_map[mid_fv].material.name == "Cu"
    assert nav_f.compiled.node_is_floating[nid_fv]
    assert nav_f.compiled.medium_map[mid_gap].material.name == "SiO2"


def test_contact_hole_har_and_liner() -> None:
    ch = ContactHole(diameter_nm=40.0, depth_nm=400.0, liner_thickness_nm=5.0, liner_material="Si3N4")
    assert math.isclose(ch.aspect_ratio, 10.0)
    mgr = ch.build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    nav = Navigator(mgr)
    c = nav.compiled

    _, m_void = nav.locate_point([0.0, 0.0, -200.0])
    _, m_liner = nav.locate_point([22.5, 0.0, -200.0])
    _, m_ox = nav.locate_point([60.0, 0.0, -200.0])
    _, m_sub = nav.locate_point([0.0, 0.0, -450.0])

    assert c.medium_map[m_void].material.name == "Vacuum"
    assert c.medium_map[m_liner].material.name == "Si3N4"
    assert c.medium_map[m_ox].material.name == "SiO2"
    assert c.medium_map[m_sub].material.name == "Si"


def test_finfet_3d_zero_overlaps_and_subregions() -> None:
    finfet = FinFET()
    mgr = finfet.build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    nav = Navigator(mgr)
    c = nav.compiled

    # Fin core: x=0, y=0, z=20 -> Si
    _, m_fin = nav.locate_point([0.0, 0.0, 20.0])
    # Gate oxide top: x=0, y=0, z=41 -> HfO2
    _, m_ox = nav.locate_point([0.0, 0.0, 41.0])
    # Metal gate top: x=0, y=0, z=55 -> TiN
    _, m_gate = nav.locate_point([0.0, 0.0, 55.0])
    # Spacer (+Y side): x=0, y=13, z=55 -> Si3N4
    _, m_sp = nav.locate_point([0.0, 13.0, 55.0])
    # STI oxide: x=50, y=50, z=-20 -> SiO2
    _, m_sti = nav.locate_point([50.0, 50.0, -20.0])

    assert c.medium_map[m_fin].material.name == "Si"
    assert c.medium_map[m_ox].material.name == "HfO2"
    assert c.medium_map[m_gate].material.name == "TiN"
    assert c.medium_map[m_sp].material.name == "Si3N4"
    assert c.medium_map[m_sti].material.name == "SiO2"


def test_metal_line_grating() -> None:
    mgr = MetalLine(width_nm=40.0, height_nm=50.0, n_lines=3, pitch_nm=100.0, line_material="Cu").build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    nav = Navigator(mgr)
    c = nav.compiled

    for cx in (-100.0, 0.0, 100.0):
        _, m_bar = nav.locate_point([cx, 0.0, 25.0])
        assert c.medium_map[m_bar].material.name == "Cu"
    _, m_space = nav.locate_point([50.0, 0.0, 25.0])
    assert c.medium_map[m_space].material.name == "Vacuum"


def test_defect_particle_sphere_and_irregular() -> None:
    for kind in ("sphere", "irregular"):
        dp = DefectParticle(diameter_nm=30.0, particle_material="Au", shape_kind=kind)
        mgr = dp.build()
        assert mgr.check_overlaps(tolerance_nm=1e-3) == []
        nav = Navigator(mgr)
        c = nav.compiled
        _, m_p = nav.locate_point([0.0, 0.0, 15.0])
        _, m_s = nav.locate_point([0.0, 0.0, -50.0])
        assert c.medium_map[m_p].material.name == "Au"
        assert c.medium_map[m_s].material.name == "Si"


def test_semiconductor_invalid_params() -> None:
    with pytest.raises(ValueError):
        WaferStack(layers=[])
    with pytest.raises(ValueError):
        Trench(width_nm=10.0, depth_nm=100.0, sidewall_angle_deg=60.0)  # Pinches off
    with pytest.raises(ValueError):
        Via(grounded=False, bottom_gap_nm=0.0)
    with pytest.raises(ValueError):
        FinFET(gate_width_x_nm=5.0, fin_width_nm=8.0)
    with pytest.raises(ValueError):
        MetalLine(width_nm=50.0, n_lines=3, pitch_nm=40.0)
    with pytest.raises(ValueError):
        DefectParticle(shape_kind="cube")


# ---------------------------------------------------------------------------
# Group 6: Physical SEM Chamber & Sensitive Detectors
# ---------------------------------------------------------------------------


def test_chamber_builder_full_assembly() -> None:
    mgr = ChamberBuilder(bse_n_quadrants=4, bse_n_rings=1).build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    compiled = mgr.compile(resolution=24)

    # Verify physical non-vacuum materials for SE3 generation
    wall_nodes = [i for i, r in enumerate(compiled.node_role) if r == int(VolumeRole.CHAMBER_WALL)]
    pp_nodes = [i for i, r in enumerate(compiled.node_role) if r == int(VolumeRole.POLE_PIECE)]
    stage_nodes = [i for i, r in enumerate(compiled.node_role) if r == int(VolumeRole.STAGE)]
    assert len(wall_nodes) == 3
    assert len(pp_nodes) == 1
    assert len(stage_nodes) == 1
    assert compiled.medium_map[int(compiled.node_medium_id[wall_nodes[0]])].material.name == "Al"
    assert compiled.medium_map[int(compiled.node_medium_id[pp_nodes[0]])].material.name == "W"
    assert compiled.medium_map[int(compiled.node_medium_id[stage_nodes[0]])].material.name == "Al"

    # Verify sensitive detectors: ETD (0), In-Lens (1), 4-quadrant BSE (2, seg 0..3)
    det_nodes = [i for i, s in enumerate(compiled.node_is_sensitive) if s]
    det_ids = [int(compiled.node_detector_id[i]) for i in det_nodes]
    assert det_ids.count(0) == 1
    assert det_ids.count(1) == 1
    assert det_ids.count(2) == 4

    bse_segs = sorted(
        int(compiled.node_segment_id[i]) for i in det_nodes if int(compiled.node_detector_id[i]) == 2
    )
    assert bse_segs == [0, 1, 2, 3]


def test_chamber_with_specimen_attached() -> None:
    specimen = WaferStack([("SiO2", "SiO2", 100.0), ("Si", "Si", 400.0)], width_x_nm=1000.0, width_y_nm=1000.0)
    mgr = ChamberBuilder().build(specimen=specimen)
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    nav = Navigator(mgr, resolution=24)
    c = nav.compiled

    _, m_ox = nav.locate_point([0.0, 0.0, -50.0])
    _, m_si = nav.locate_point([0.0, 0.0, -250.0])
    _, m_stage = nav.locate_point([0.0, 0.0, -1000.0])
    assert c.medium_map[m_ox].material.name == "SiO2"
    assert c.medium_map[m_si].material.name == "Si"
    assert c.medium_map[m_stage].material.name == "Al"


# ---------------------------------------------------------------------------
# Group 7: BVH Navigator Accuracy, Grazing Guard, Safety & Batch Parity
# ---------------------------------------------------------------------------


def test_compiled_geometry_flat_contiguous_arrays() -> None:
    mgr = Via().build()
    compiled = mgr.compile(resolution=24)
    assert isinstance(compiled, CompiledGeometry)
    for arr in (
        compiled.tri_v0,
        compiled.tri_v1,
        compiled.tri_v2,
        compiled.tri_normal,
        compiled.tri_node_id,
        compiled.bvh_bbox_min,
        compiled.bvh_bbox_max,
        compiled.bvh_left,
        compiled.bvh_right,
        compiled.node_medium_id,
        compiled.node_is_sensitive,
        compiled.node_role,
    ):
        assert isinstance(arr, np.ndarray)
        assert arr.flags["C_CONTIGUOUS"]
        assert arr.dtype != object


def test_bvh_vs_analytic_box_exact() -> None:
    mgr = GeoManager("BoxNav")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si")
    world = GeoVolume("World", Box(500.0, 500.0, 500.0), vac)
    box_shape = Box(80.0, 60.0, 40.0)
    world.add_node(GeoVolume("Target", box_shape, si), copy_id=0)
    mgr.set_top_volume(world)
    nav = Navigator(mgr)

    rng = np.random.default_rng(123)
    for _ in range(25):
        # Shoot rays from outside toward the box center
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        start = -120.0 * d + rng.uniform(-5.0, 5.0, size=3)
        d_analytic = box_shape.dist_from_outside(start, d)
        d_bvh, normal, _, next_med = nav.find_next_boundary(start, d, max_step_nm=1000.0)
        assert abs(d_bvh - d_analytic) < 1e-9
        assert math.isclose(float(np.linalg.norm(normal)), 1.0, abs_tol=1e-9)
        assert next_med == si.medium_id


def test_bvh_vs_analytic_curved_shapes() -> None:
    for shape in (Sphere(r_max=40.0), Tube(r_max=30.0, dz=80.0), Cone(r_bot=20.0, r_top=35.0, dz=60.0)):
        mgr = GeoManager("CurvedNav")
        vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
        cu = mgr.create_medium("Cu", "Cu")
        world = GeoVolume("World", Box(500.0, 500.0, 500.0), vac)
        world.add_node(GeoVolume("Obj", shape, cu), copy_id=0)
        mgr.set_top_volume(world)
        nav = Navigator(mgr, resolution=64)

        start = np.array([-100.0, 0.0, 0.0])
        direction = np.array([1.0, 0.0, 0.0])
        d_analytic = shape.dist_from_outside(start, direction)
        d_bvh, _, _, next_med = nav.find_next_boundary(start, direction, max_step_nm=500.0)
        assert abs(d_bvh - d_analytic) < 0.5
        assert next_med == cu.medium_id


def test_locate_point_outside_world_and_multilayer_march() -> None:
    mgr = WaferStack([("Ox", "SiO2", 50.0), ("Si", "Si", 150.0)], width_x_nm=400.0, width_y_nm=400.0).build()
    nav = Navigator(mgr)
    c = nav.compiled

    assert nav.locate_point([1e6, 0.0, 0.0]) == (-1, -1)

    # March a vertical downward ray from z = +100 through Vacuum -> SiO2 -> Si -> Vacuum -> World exit
    pos = np.array([0.0, 0.0, 100.0])
    direction = np.array([0.0, 0.0, -1.0])
    visited_materials: list[str] = []
    for _ in range(10):
        dist, _, next_node, next_med = nav.find_next_boundary(pos, direction, max_step_nm=2000.0)
        pos = pos + (dist + 2.0 * c.epsil_nm) * direction
        if next_node == -1:
            visited_materials.append("OUTSIDE")
            break
        visited_materials.append(c.medium_map[next_med].material.name)

    assert visited_materials[:4] == ["SiO2", "Si", "Vacuum", "OUTSIDE"]


def test_grazing_angle_and_coplanar_no_infinite_loop() -> None:
    mgr = WaferStack([("Ox", "SiO2", 50.0), ("Si", "Si", 150.0)], width_x_nm=200.0, width_y_nm=200.0).build()
    nav = Navigator(mgr)

    # Coplanar ray skimming exactly along z = 0 interface
    pos = np.array([-150.0, 0.0, 0.0])
    direction = np.array([1.0, 0.0, 0.0])
    dist, _, _, _ = nav.find_next_boundary(pos, direction, max_step_nm=500.0)
    assert 0.0 <= dist <= 500.0

    # Grazing ray barely skimming the corner of the wafer
    pos2 = np.array([-150.0, 0.0, 1e-6])
    dir2 = np.array([1.0, 0.0, -1e-8])
    dir2 /= np.linalg.norm(dir2)
    dist2, _, _, _ = nav.find_next_boundary(pos2, dir2, max_step_nm=500.0)
    assert 0.0 <= dist2 <= 500.0


def test_safety_distance_accuracy() -> None:
    mgr = GeoManager("SafetyTest")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si")
    world = GeoVolume("World", Box(500.0, 500.0, 500.0), vac)
    world.add_node(GeoVolume("Cube", Box(40.0, 40.0, 40.0), si), copy_id=0)
    mgr.set_top_volume(world)
    nav = Navigator(mgr)

    # Center of 40x40x40 cube -> distance to nearest face is 20 nm
    assert math.isclose(nav.safety_distance([0.0, 0.0, 0.0]), 20.0, abs_tol=1e-9)
    # Outside cube at x = 35 -> distance to face at x = 20 is 15 nm
    assert math.isclose(nav.safety_distance([35.0, 0.0, 0.0]), 15.0, abs_tol=1e-9)


def test_batch_navigator_parity_and_validation() -> None:
    mgr = Via(diameter_nm=50.0, depth_nm=100.0, grounded=False).build()
    nav = Navigator(mgr, resolution=24)

    pts = np.array(
        [
            [0.0, 0.0, 50.0],
            [0.0, 0.0, -50.0],
            [60.0, 0.0, -50.0],
            [0.0, 0.0, -110.0],
            [0.0, 0.0, -200.0],
            [1e5, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    dirs = np.tile(np.array([0.0, 0.0, -1.0]), (len(pts), 1))
    steps = np.full(len(pts), 500.0, dtype=np.float64)

    b_nodes, b_meds = nav.locate_points_batch(pts)
    b_dists, b_norms, b_nn, b_nm = nav.find_next_boundaries_batch(pts, dirs, steps)
    b_safety = nav.safety_distances_batch(pts)

    for i in range(len(pts)):
        nid, mid = nav.locate_point(pts[i])
        assert b_nodes[i] == nid
        assert b_meds[i] == mid

        dist, norm, nn, nm = nav.find_next_boundary(pts[i], dirs[i], steps[i])
        assert math.isclose(b_dists[i], dist, abs_tol=1e-12)
        np.testing.assert_allclose(b_norms[i], norm, atol=1e-12)
        assert b_nn[i] == nn
        assert b_nm[i] == nm

        assert math.isclose(b_safety[i], nav.safety_distance(pts[i]), abs_tol=1e-12)

    with pytest.raises(ValueError):
        nav.find_next_boundary([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        nav.find_next_boundary([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], max_step_nm=-1.0)


def test_trench_with_metal_fill() -> None:
    mgr = Trench(width_nm=50.0, depth_nm=80.0, sidewall_angle_deg=82.0, fill_material="Cu").build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    nav = Navigator(mgr)
    _, mid = nav.locate_point([0.0, 0.0, -40.0])
    assert nav.compiled.medium_map[mid].material.name == "Cu"


def test_chamber_bse_multiring_segments() -> None:
    mgr = ChamberBuilder(bse_n_quadrants=4, bse_n_rings=2).build()
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []
    compiled = mgr.compile(resolution=24)
    bse_segs = sorted(
        int(compiled.node_segment_id[i])
        for i in range(compiled.n_geo_nodes)
        if compiled.node_is_sensitive[i] and int(compiled.node_detector_id[i]) == 2
    )
    assert bse_segs == list(range(8))


def test_box_from_half_extents_and_divide_xy() -> None:
    b = Box.from_half_extents(25.0, 15.0, 10.0)
    assert math.isclose(b.lx, 50.0) and math.isclose(b.ly, 30.0) and math.isclose(b.lz, 20.0)
    mgr = GeoManager("DivideXY")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si")
    world = GeoVolume("World", Box(300.0, 300.0, 300.0), vac)
    vx = GeoVolume("SlabX", Box(80.0, 40.0, 20.0), si)
    vx.divide("x", 4)
    vy = GeoVolume("SlabY", Box(40.0, 80.0, 20.0), si)
    vy.divide("y", 4)
    world.add_node(vx, copy_id=0, transform_4x4=translation_matrix(-60.0, 0.0, 0.0))
    world.add_node(vy, copy_id=0, transform_4x4=translation_matrix(+60.0, 0.0, 0.0))
    mgr.set_top_volume(world)
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []


def test_navigator_accepts_compiled_geometry_directly() -> None:
    mgr = WaferStack([("Si", "Si", 100.0)]).build()
    compiled = mgr.compile(resolution=16, check_overlaps=True)
    nav = Navigator(compiled)
    assert nav.compiled is compiled
    _, mid = nav.locate_point([0.0, 0.0, -50.0])
    assert compiled.medium_map[mid].material.name == "Si"


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests (CSG Watertightness, Boundary Tunneling, Validation)
# ---------------------------------------------------------------------------


def _make_single_shape_navigator(shape: object, resolution: int = 24) -> Navigator:
    mgr = GeoManager("SingleShapeNav")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si", medium_id=1)
    world = GeoVolume("World", Box(300.0, 300.0, 300.0), vac)
    world.add_node(GeoVolume("ShapeVol", shape, si), copy_id=0)  # type: ignore[arg-type]
    mgr.set_top_volume(world)
    return Navigator(mgr, resolution=resolution)


def test_composite_csg_watertight_and_navigator_accuracy() -> None:
    # 1. Shifted through-hole subtraction: Box(60,60,20) - Tube(10,30) at (10,0,0)
    s1 = CompositeShape(
        Box(60.0, 60.0, 20.0),
        Tube(r_max=10.0, dz=30.0),
        BoolOp.SUBTRACTION,
        right_transform=translation_matrix(10.0, 0.0, 0.0),
    )
    m1 = s1.to_trimesh(resolution=24)
    assert m1.is_watertight
    assert m1.volume > 0.0
    nav1 = _make_single_shape_navigator(s1, resolution=24)
    assert nav1.locate_point([10.0, 0.0, 0.0]) == (0, 0)
    assert nav1.locate_point([-15.0, 0.0, 0.0]) == (1, 1)

    # 2. Through-hole with taller tool: Box(20,20,20) - Tube(5,40) (no protruding phantom triangles)
    s2 = Box(20.0, 20.0, 20.0) - Tube(r_max=5.0, dz=40.0)
    m2 = s2.to_trimesh(resolution=24)
    assert m2.is_watertight
    assert float(np.min(m2.vertices[:, 2])) >= -10.0 - 1e-6
    assert float(np.max(m2.vertices[:, 2])) <= 10.0 + 1e-6
    nav2 = _make_single_shape_navigator(s2, resolution=24)
    assert nav2.locate_point([0.0, 0.0, 12.0]) == (0, 0)
    dist2, _, nn2, nm2 = nav2.find_next_boundary([-20.0, 0.0, 12.0], [1.0, 0.0, 0.0], 50.0)
    assert math.isclose(dist2, 50.0, abs_tol=1e-9)
    assert (nn2, nm2) == (0, 0)
    assert math.isclose(nav2.safety_distance([5.0, 0.0, 12.0]), 2.0, abs_tol=1e-6)

    # 3. Shifted spherical cavity: Box(60,60,60) - Sphere(20) at (20,0,0)
    s3 = CompositeShape(
        Box(60.0, 60.0, 60.0),
        Sphere(r_max=20.0),
        BoolOp.SUBTRACTION,
        right_transform=translation_matrix(20.0, 0.0, 0.0),
    )
    m3 = s3.to_trimesh(resolution=16)
    assert m3.is_watertight
    nav3 = _make_single_shape_navigator(s3, resolution=16)
    assert nav3.locate_point([20.0, 0.0, 0.0]) == (0, 0)
    assert nav3.locate_point([-15.0, 0.0, 0.0]) == (1, 1)

    # 4. Crossing-bar union: Box(40,4,4) | Box(4,40,4) (no internal wall)
    s4 = Box(40.0, 4.0, 4.0) | Box(4.0, 40.0, 4.0)
    m4 = s4.to_trimesh(resolution=16)
    assert m4.is_watertight
    assert math.isclose(m4.volume, 1216.0, rel_tol=1e-6)
    nav4 = _make_single_shape_navigator(s4, resolution=16)
    dist4, _, _, nm4 = nav4.find_next_boundary([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0)
    assert math.isclose(dist4, 30.0, abs_tol=1e-6)
    assert nm4 == 0

    # 5. Identical union: A | A -> valid watertight box A
    s5 = Box(40.0, 40.0, 40.0) | Box(40.0, 40.0, 40.0)
    m5 = s5.to_trimesh(resolution=16)
    assert m5.is_watertight
    assert len(m5.faces) > 0
    assert math.isclose(m5.volume, 64000.0, rel_tol=1e-6)

    # 6. Self-subtraction: A - A -> empty 0-face mesh
    s6 = Box(10.0, 10.0, 10.0) - Box(10.0, 10.0, 10.0)
    m6 = s6.to_trimesh(resolution=16)
    assert len(m6.faces) == 0
    nav6 = _make_single_shape_navigator(s6, resolution=16)
    assert nav6.locate_point([0.0, 0.0, 0.0]) == (0, 0)

    # 7. Curved intersection: Box(40,40,40) & Sphere(25)
    s7 = Box(40.0, 40.0, 40.0) & Sphere(r_max=25.0)
    m7 = s7.to_trimesh(resolution=16)
    assert m7.is_watertight
    assert m7.volume > 0.0
    nav7 = _make_single_shape_navigator(s7, resolution=16)
    assert nav7.locate_point([0.0, 0.0, 0.0]) == (1, 1)
    assert nav7.locate_point([19.0, 19.0, 19.0]) == (0, 0)


def test_boundary_no_tunneling_at_and_near_interfaces() -> None:
    mgr = WaferStack(
        layers=[("Top", "SiO2", 50.0), ("Mid", "Si3N4", 50.0), ("Sub", "Si", 100.0)],
        width_x_nm=400.0,
        width_y_nm=400.0,
    ).build()
    eps = 1.0e-4
    nav = Navigator(mgr, epsil_nm=eps)

    for z0, expected_next_med in [
        (0.0, 1),
        (0.1 * eps, 1),
        (0.3 * eps, 1),
        (0.4 * eps, 1),
        (-50.0, 2),
        (-50.0 + 0.3 * eps, 2),
        (-100.0, 3),
        (-100.0 + 0.3 * eps, 3),
    ]:
        dist, _, _, next_med = nav.find_next_boundary([0.0, 0.0, z0], [0.0, 0.0, -1.0], 500.0)
        assert next_med == expected_next_med
        assert 0.0 <= dist < eps

    # Moving away from z = 0 into Vacuum must advance cleanly to world top, not stick at 0
    dist_up, _, next_node_up, _ = nav.find_next_boundary([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2000.0)
    assert dist_up > 100.0
    assert next_node_up == -1

    # Grazing / coplanar rays along +x must terminate cleanly without infinite loops
    for z0 in (0.0, 1.0e-9, -1.0e-9, 1.0e-6, -1.0e-6, eps, -eps):
        d_graze, _, _, _ = nav.find_next_boundary([-250.0, 0.0, z0], [1.0, 0.0, 0.0], 600.0)
        assert 0.0 <= d_graze <= 600.0


def test_tube_sector_safety_and_arbitrary_phi_bbox() -> None:
    sec = Tube(r_max=10.0, dz=10.0, phi_min_deg=0.0, phi_max_deg=90.0)
    # True distance from (-20, 0, 0) to sector (which contains origin) is 20.0 nm
    assert sec.safety([-20.0, 0.0, 0.0], inside=False) <= 20.0 + 1e-12

    # Arbitrary phi ranges outside [-360, 720] must include interior cardinal extrema
    t_pos = Tube(r_max=10.0, dz=10.0, phi_min_deg=720.0, phi_max_deg=900.0)
    assert t_pos.contains([0.0, 10.0, 0.0]) is True
    _, bmax = t_pos.bounding_box()
    assert math.isclose(float(bmax[1]), 10.0, abs_tol=1e-9)

    t_neg = Tube(r_max=10.0, dz=10.0, phi_min_deg=-900.0, phi_max_deg=-720.0)
    assert t_neg.contains([0.0, -10.0, 0.0]) is True
    bmin, _ = t_neg.bounding_box()
    assert math.isclose(float(bmin[1]), -10.0, abs_tol=1e-9)


def test_batch_navigator_input_validation() -> None:
    mgr = WaferStack([("Si", "Si", 100.0)]).build()
    nav = Navigator(mgr, resolution=16)

    with pytest.raises(ValueError):
        nav.locate_points_batch([[np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError):
        nav.locate_points_batch([[np.inf, 0.0, 0.0]])
    with pytest.raises(ValueError):
        nav.safety_distances_batch([[np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError):
        nav.find_next_boundaries_batch([[np.nan, 0.0, 0.0]], [[0.0, 0.0, -1.0]], [10.0])
    with pytest.raises(ValueError):
        nav.find_next_boundaries_batch([[0.0, 0.0, 0.0]], [[np.inf, 0.0, -1.0]], [10.0])
    with pytest.raises(ValueError):
        nav.find_next_boundaries_batch([[0.0, 0.0, 0.0]], [[0.0, 0.0, -1.0]], [np.nan])
    with pytest.raises(ValueError):
        nav.find_next_boundaries_batch([[0.0, 0.0, 0.0]], [[0.0, 0.0, -1.0]], [-5.0])


def test_metal_line_and_defect_particle_world_margin_and_detached_build() -> None:
    for bad_margin in (0.0, -50.0):
        with pytest.raises(ValueError):
            MetalLine(world_margin_nm=bad_margin)
        with pytest.raises(ValueError):
            DefectParticle(world_margin_nm=bad_margin)

    # Building into a detached parent before set_top_volume must not raise
    mgr = GeoManager("DetachedAssembly")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    detached = GeoVolume("DetachedWorld", Box(1000.0, 1000.0, 1000.0), vac)
    WaferStack([("Si", "Si", 100.0)], width_x_nm=200.0, width_y_nm=200.0).build(
        manager=mgr, parent=detached
    )
    mgr.set_top_volume(detached)
    assert mgr.check_overlaps(tolerance_nm=1e-3) == []


# ---------------------------------------------------------------------------
# Iteration 3 Regression Tests (Grazing-Loop Exhaustion & epsil_nm Validation)
# ---------------------------------------------------------------------------


def test_grazing_metal_line_hits_world_wall_without_tunneling() -> None:
    ml = MetalLine(n_lines=10, wafer_width_x_nm=1200.0)
    nav = Navigator(ml.build(), epsil_nm=1.0e-4)
    wmin = nav.compiled.world_bbox_min
    wmax = nav.compiled.world_bbox_max
    x0 = float(wmin[0]) + 1.0
    expected_dist = float(wmax[0]) - x0

    dist, norm, next_node, next_med = nav.find_next_boundary(
        [x0, 0.0, 60.0], [1.0, 0.0, 0.0], 5000.0
    )
    assert math.isclose(dist, expected_dist, abs_tol=1e-6)
    assert (next_node, next_med) == (-1, -1)
    assert float(np.linalg.norm(norm)) > 0.5


def test_grazing_divided_slab_12_slices_hits_solid_target() -> None:
    mgr = GeoManager("GrazingDiv12")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si", medium_id=1)
    world = GeoVolume("World", Box(200.0, 200.0, 200.0), vac)

    slab = GeoVolume("Slab", Box(60.0, 40.0, 10.0), si)
    slab.divide("X", 12, name_prefix="Slice")
    world.add_node(slab, transform_4x4=translation_matrix(-10.0, 0.0, -5.0))

    target = GeoVolume("Target", Box(10.0, 20.0, 20.0), si)
    world.add_node(target, transform_4x4=translation_matrix(30.0, 0.0, 0.0))
    mgr.set_top_volume(world)

    nav = Navigator(mgr, epsil_nm=1.0e-4)
    dist, norm, next_node, next_med = nav.find_next_boundary(
        [-45.0, 0.0, 0.0], [1.0, 0.0, 0.0], 200.0
    )
    assert math.isclose(dist, 70.0, abs_tol=1e-6)
    assert math.isclose(float(norm[0]), -1.0, abs_tol=1e-6)
    assert next_node > 0
    assert next_med == 1


def test_grazing_divided_slab_over_64_slices_marches_to_target_without_tunneling() -> None:
    mgr = GeoManager("GrazingDiv80")
    vac = mgr.create_medium("Vac", VACUUM, medium_id=0)
    si = mgr.create_medium("Si", "Si", medium_id=1)
    world = GeoVolume("World", Box(200.0, 200.0, 200.0), vac)

    slab = GeoVolume("Slab", Box(60.0, 40.0, 10.0), si)
    slab.divide("X", 80, name_prefix="Slice")
    world.add_node(slab, transform_4x4=translation_matrix(-10.0, 0.0, -5.0))

    target = GeoVolume("Target", Box(10.0, 20.0, 20.0), si)
    world.add_node(target, transform_4x4=translation_matrix(30.0, 0.0, 0.0))
    mgr.set_top_volume(world)

    nav = Navigator(mgr, epsil_nm=1.0e-4)
    pos = np.array([-45.0, 0.0, 0.0], dtype=np.float64)
    direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    remaining = 200.0
    total_traveled = 0.0
    hit_target = False

    for _ in range(32):
        dist, norm, next_node, next_med = nav.find_next_boundary(pos, direction, remaining)
        assert dist > 0.0
        assert dist <= remaining + 1e-12
        total_traveled += dist
        if next_med == 1:
            assert math.isclose(total_traveled, 70.0, abs_tol=1e-5)
            assert math.isclose(float(norm[0]), -1.0, abs_tol=1e-6)
            assert next_node > 0
            hit_target = True
            break
        # Must not tunnel past the target face at x = 25.0 (total_traveled = 70.0)
        assert total_traveled < 70.0
        pos = pos + dist * direction
        remaining -= dist

    assert hit_target


def test_compile_geometry_rejects_nonfinite_epsil_nm() -> None:
    mgr = WaferStack([("Si", "Si", 100.0)]).build()
    for bad_eps in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0e-4):
        with pytest.raises(ValueError, match="epsil_nm"):
            compile_geometry(mgr, epsil_nm=bad_eps)



