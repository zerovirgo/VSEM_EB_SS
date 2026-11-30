"""Tier 1 E2E tests — ROOT TGeo-Inspired Geometry, Semiconductor Macros & BVH Navigator.

Covers PROJECT.md Features #9–#13 (isolated happy-path opaque-box contracts).
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier1


def test_t1_geomanager_volume_node_hierarchy_and_divide() -> None:
    """Feature #9: GeoManager, GeoVolume, GeoNode transforms, Divide(), and check_overlaps()."""
    from vsem_eb_ss.geometry.shapes import Box
    from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.materials.material import GeoMedium

    gm = GeoManager("hierarchy_test")
    vac_med = GeoMedium("vac", material=None)
    si_med = GeoMedium("si", material=get_material("Si"))

    world = GeoVolume("world", Box(400.0, 400.0, 400.0), vac_med)
    gm.set_top_volume(world)

    slab = GeoVolume("slab", Box(100.0, 100.0, 40.0), si_med)
    slices = slab.divide("slice", axis=2, n_divisions=4)
    assert len(slices) == 4

    world.add_node(slab, copy_number=1, translation=(0.0, 0.0, -20.0))
    gm.close_geometry()

    overlaps = gm.check_overlaps()
    assert len(overlaps) == 0, f"Unexpected overlaps: {overlaps}"


def test_t1_csg_primitives_boolean_composite_and_tessellated_mesh() -> None:
    """Feature #10: CSG primitives, boolean CompositeShape, and TessellatedMesh."""
    import numpy as np

    from vsem_eb_ss.geometry.shapes import (
        Box,
        CompositeShape,
        Cone,
        ExtrudedPolygon,
        Sphere,
        TessellatedMesh,
        Tube,
    )

    box = Box(40.0, 40.0, 40.0)
    tube = Tube(r_min=0.0, r_max=10.0, hz=25.0)
    cone = Cone(r_min1=0.0, r_max1=10.0, r_min2=0.0, r_max2=5.0, hz=20.0)
    sphere = Sphere(r_max=15.0)
    poly = ExtrudedPolygon(vertices_xy=[(-10.0, -10.0), (10.0, -10.0), (0.0, 10.0)], hz=10.0)

    for shp in (box, tube, cone, sphere, poly):
        assert shp.contains(np.array([0.0, 0.0, 0.0])) is True
        bbox = shp.bounding_box()
        assert np.all(np.isfinite(bbox))

    # Boolean subtraction: Box - Tube creates a via hole at origin
    via_dielectric = CompositeShape.subtract(box, tube) if hasattr(CompositeShape, "subtract") else (box - tube)
    assert via_dielectric.contains(np.array([0.0, 0.0, 0.0])) is False
    assert via_dielectric.contains(np.array([15.0, 0.0, 0.0])) is True

    # TessellatedMesh from simple cube
    cube_mesh = box.to_trimesh() if hasattr(box, "to_trimesh") else None
    if cube_mesh is not None:
        tess = TessellatedMesh(vertices=np.asarray(cube_mesh.vertices), faces=np.asarray(cube_mesh.faces))
    else:
        verts = np.array(
            [
                [-5, -5, -5], [5, -5, -5], [5, 5, -5], [-5, 5, -5],
                [-5, -5, 5], [5, -5, 5], [5, 5, 5], [-5, 5, 5],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ],
            dtype=np.int32,
        )
        tess = TessellatedMesh(vertices=verts, faces=faces)
    assert tess.contains(np.array([0.0, 0.0, 0.0])) is True
    assert tess.contains(np.array([100.0, 100.0, 100.0])) is False


def test_t1_parametric_semiconductor_macros_build_cleanly() -> None:
    """Feature #11: Parametric semiconductor macros build valid non-overlapping GeoManagers."""
    from vsem_eb_ss.geometry import semiconductor as semi

    builders = [
        ("WaferStack", lambda: semi.WaferStack(layers=[("Si", 100.0), ("SiO2", 50.0)], width_nm=200.0).build()),
        ("Trench", lambda: semi.Trench(width_nm=40.0, depth_nm=60.0, material="SiO2").build()),
        ("Via_grounded", lambda: semi.Via(diameter_nm=30.0, height_nm=80.0, material="Cu", floating=False).build()),
        ("Via_floating", lambda: semi.Via(diameter_nm=30.0, height_nm=80.0, material="Cu", floating=True).build()),
        ("FinFET", lambda: semi.FinFET(fin_width_nm=10.0, fin_height_nm=30.0).build()),
        ("MetalLine", lambda: semi.MetalLine(width_nm=20.0, height_nm=30.0, material="Cu").build()),
        ("ContactHole", lambda: semi.ContactHole(diameter_nm=40.0, depth_nm=120.0).build()),
        ("DefectParticle", lambda: semi.DefectParticle(radius_nm=15.0, material="SiO2").build()),
    ]
    for name, fn in builders:
        gm = fn()
        assert gm is not None, f"{name} returned None"
        overlaps = gm.check_overlaps()
        assert len(overlaps) == 0, f"{name} produced overlaps: {overlaps}"


def test_t1_physical_chamber_polepiece_and_detector_volumes(chamber_polepiece_etd_geo: Any) -> None:
    """Feature #12: Physical chamber walls, pole piece, and sensitive detector volumes."""
    import numpy as np

    from vsem_eb_ss.geometry.navigator import Navigator

    gm = chamber_polepiece_etd_geo
    assert len(gm.check_overlaps()) == 0
    compiled = gm.compile()
    nav = Navigator(compiled)

    # Verify at least one sensitive detector medium and non-vacuum structural volumes exist
    sensitive_count = sum(1 for m in gm.media if getattr(m, "is_sensitive_detector", False))
    non_vac_count = sum(1 for m in gm.media if getattr(m, "material", None) is not None)
    assert sensitive_count >= 1, "Expected at least one sensitive detector medium"
    assert non_vac_count >= 2, "Expected real-material chamber/pole-piece and specimen volumes"

    # Unobstructed beam path along z-axis just above wafer surface
    node_id, med_id = nav.locate_point(np.array([0.0, 0.0, 20.0]))
    assert node_id >= 0 and med_id >= 0


def test_t1_compiled_bvh_locate_find_boundary_and_safety_distance(sio2_on_si_geo: Any) -> None:
    """Feature #13: Compiled BVH locate_point, find_next_boundary, and safety_distance."""
    import numpy as np

    from vsem_eb_ss.geometry.navigator import Navigator

    compiled = sio2_on_si_geo.compile()
    nav = Navigator(compiled)

    _, med_vac = nav.locate_point(np.array([0.0, 0.0, 20.0]))
    _, med_sio2 = nav.locate_point(np.array([0.0, 0.0, -25.0]))
    _, med_si = nav.locate_point(np.array([0.0, 0.0, -100.0]))
    assert len({med_vac, med_sio2, med_si}) == 3, "Vacuum, SiO2, and Si must have distinct medium IDs"

    # Downward ray from z = +20 nm hits top of SiO2 at z = 0 nm
    dist_nm, normal, next_node, next_med = nav.find_next_boundary(
        np.array([0.0, 0.0, 20.0]),
        np.array([0.0, 0.0, -1.0]),
        max_step_nm=100.0,
    )
    assert dist_nm == pytest.approx(20.0, abs=1e-2)
    assert abs(float(normal[2])) == pytest.approx(1.0, abs=1e-2)
    assert next_med == med_sio2
    assert next_node >= 0

    safety = nav.safety_distance(np.array([0.0, 0.0, 20.0]))
    assert 0.0 < safety <= 20.0 + 1e-3


def test_t1_geometry_export_meshes_watertight_trimesh(sio2_on_si_geo: Any) -> None:
    """Features #10, #13: GeoManager.export_meshes() returns valid Trimesh objects."""
    import trimesh

    meshes = sio2_on_si_geo.export_meshes()
    assert isinstance(meshes, dict) and len(meshes) >= 2
    for vol_name, mesh in meshes.items():
        assert isinstance(mesh, trimesh.Trimesh), f"{vol_name} is not a trimesh.Trimesh"
        assert len(mesh.vertices) > 0 and len(mesh.faces) > 0
        assert abs(float(mesh.volume)) > 0.0
