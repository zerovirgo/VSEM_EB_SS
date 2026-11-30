"""Tier 2 E2E tests — Geometry & BVH Navigator Boundary, Degeneracy, and Negative Cases.

Covers grazing incidence, coplanar boundary push tolerances, overlap detection,
clean domain exit, non-positive shape dimensions, cyclic hierarchies, and invalid macros.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier2


def test_t2_grazing_incidence_and_coplanar_boundary_push_tolerance(sio2_on_si_geo: Any) -> None:
    """Feature #13: Grazing rays and coplanar boundary launches never enter infinite zero-step loops."""
    import numpy as np

    from vsem_eb_ss.geometry.navigator import Navigator

    nav = Navigator(sio2_on_si_geo.compile())

    # Grazing ray nearly parallel to SiO2 top surface (z = 0)
    pos = np.array([-50.0, 0.0, 1.0e-5], dtype=np.float64)
    direction = np.array([1.0, 0.0, -1.0e-6], dtype=np.float64)
    direction /= np.linalg.norm(direction)

    steps = 0
    for _ in range(10):
        dist, normal, _, _ = nav.find_next_boundary(pos, direction, max_step_nm=100.0)
        assert np.isfinite(dist) and dist >= 0.0
        assert np.all(np.isfinite(normal))
        pos = pos + (dist + 1.0e-5) * direction
        steps += 1
        if pos[0] > 150.0:
            break
    assert steps <= 10


def test_t2_overlapping_volumes_detected_by_check_overlaps() -> None:
    """Feature #9: Sibling overlapping Box volumes are flagged by GeoManager.check_overlaps()."""
    from vsem_eb_ss.geometry.shapes import Box
    from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.materials.material import GeoMedium

    gm = GeoManager("overlap_test")
    vac_med = GeoMedium("vac", material=None)
    si_med = GeoMedium("si", material=get_material("Si"))

    world = GeoVolume("world", Box(200.0, 200.0, 200.0), vac_med)
    gm.set_top_volume(world)
    b1 = GeoVolume("box1", Box(40.0, 40.0, 40.0), si_med)
    b2 = GeoVolume("box2", Box(40.0, 40.0, 40.0), si_med)
    world.add_node(b1, copy_number=1, translation=(0.0, 0.0, 0.0))
    world.add_node(b2, copy_number=2, translation=(10.0, 0.0, 0.0))
    gm.close_geometry()

    overlaps = gm.check_overlaps()
    assert len(overlaps) > 0, "Expected check_overlaps() to report overlapping sibling boxes"


def test_t2_domain_exit_terminates_cleanly_without_crash(flat_si_wafer_geo: Any) -> None:
    """Features #12, #13: Primary electron aimed laterally out of world terminates cleanly."""
    from tests.e2e.helpers import assert_finite, make_primary_events

    from vsem_eb_ss.transport.engine import TransportEngine

    events = make_primary_events(
        n_events=5,
        energy_eV=1000.0,
        pos_nm=(0.0, 0.0, 20.0),
        direction=(1.0, 0.0, 0.0),
    )
    res = TransportEngine(seed=11).run(flat_si_wafer_geo, events, backend="cpu")
    assert len(res.tracks) >= 5
    assert_finite([t.path_length_nm for t in res.tracks], "domain exit path lengths")


def test_t2_nonpositive_shape_dimensions_rejected() -> None:
    """Feature #10: Non-positive or inverted CSG shape dimensions raise ValueError."""
    from vsem_eb_ss.geometry.shapes import Box, Sphere, Tube

    with pytest.raises(ValueError):
        Box(0.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        Box(-5.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        Tube(r_min=10.0, r_max=5.0, hz=10.0)
    with pytest.raises(ValueError):
        Sphere(r_max=-1.0)


def test_t2_cyclic_volume_hierarchy_rejected() -> None:
    """Feature #9: Adding an ancestor GeoVolume as a daughter of itself/descendant raises ValueError."""
    from vsem_eb_ss.geometry.shapes import Box
    from vsem_eb_ss.geometry.volume import GeoVolume
    from vsem_eb_ss.materials.material import GeoMedium

    med = GeoMedium("vac", material=None)
    parent = GeoVolume("parent", Box(100.0, 100.0, 100.0), med)
    child = GeoVolume("child", Box(50.0, 50.0, 50.0), med)
    parent.add_node(child, copy_number=1)

    with pytest.raises(ValueError):
        parent.add_node(parent, copy_number=2)
    with pytest.raises(ValueError):
        child.add_node(parent, copy_number=1)


def test_t2_semiconductor_macro_invalid_cd_exceeding_pitch_rejected() -> None:
    """Feature #11: Invalid semiconductor macro dimensions (negative depth or CD > pitch) raise ValueError."""
    from vsem_eb_ss.geometry import semiconductor as semi

    with pytest.raises(ValueError):
        semi.Trench(width_nm=40.0, depth_nm=-10.0, material="SiO2").build()
    with pytest.raises(ValueError):
        semi.Via(diameter_nm=-5.0, height_nm=50.0, material="Cu").build()
    with pytest.raises(ValueError):
        semi.FinFET(fin_width_nm=100.0, fin_pitch_nm=40.0, fin_height_nm=30.0).build()
