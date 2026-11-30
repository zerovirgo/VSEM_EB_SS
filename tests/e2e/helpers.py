"""Opaque-box test builders, contract adapters, and physics invariant verifiers.

All helpers interact strictly with the public APIs and unit system defined in
``PROJECT.md`` (nm, eV, ns, V, V/nm, T, K, pA, nA). Third-party and
``vsem_eb_ss`` imports are kept inside functions for clean pytest collection.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------------------
# Security / Secret Pattern Helpers (constructed dynamically to avoid self-hits)
# ---------------------------------------------------------------------------


def secret_pattern_regexes() -> list[re.Pattern[str]]:
    """Return compiled regexes matching forbidden credential/token patterns."""
    prefixes = [
        "gh" + "p_[A-Za-z0-9]{20,}",
        "gh" + "o_[A-Za-z0-9]{20,}",
        "github_" + "pat_[A-Za-z0-9_]{20,}",
        "AI" + "za[0-9A-Za-z_-]{20,}",
        "ya" + "29\\.[0-9A-Za-z_-]{20,}",
        "sk" + "-[A-Za-z0-9]{20,}",
        "BEGIN " + "PRIVATE KEY",
        "Authori" + "zation:\\s*(Bearer|Basic|token)\\s+\\S+",
        "https?://[^/\\s:@]+:[^/\\s@]+@",
        "/opt/anti" + "gravity/tokens",
    ]
    return [re.compile(p) for p in prefixes]


def assert_no_secrets_in_text(text: str, source_label: str = "artifact") -> None:
    """Assert that no forbidden secret or credential pattern appears in text."""
    for pat in secret_pattern_regexes():
        match = pat.search(text)
        assert match is None, (
            f"Forbidden credential pattern {pat.pattern!r} detected in {source_label}"
        )


# ---------------------------------------------------------------------------
# Generic Numerical & Genealogy Invariant Verifiers
# ---------------------------------------------------------------------------


def assert_finite(arr: Any, label: str = "array") -> None:
    """Assert that an array or scalar contains only finite values (no NaN/Inf)."""
    import numpy as np

    a = np.asarray(arr)
    assert a.size > 0, f"{label} is unexpectedly empty"
    assert np.all(np.isfinite(a)), f"Non-finite values found in {label}: {a}"


def assert_valid_genealogy(tracks: Sequence[Any]) -> None:
    """Verify CMSSW-inspired track genealogy invariants across SimTrack records."""
    from vsem_eb_ss.core.schema import ParticleSpecies

    assert len(tracks) > 0, "Expected non-empty SimTrack list"
    by_id: dict[int, Any] = {}
    for trk in tracks:
        assert trk.track_id not in by_id, f"Duplicate track_id {trk.track_id}"
        by_id[trk.track_id] = trk

    for trk in tracks:
        assert trk.initial_energy_eV >= 0.0, f"Negative initial energy on track {trk.track_id}"
        assert trk.exit_energy_eV >= 0.0, f"Negative exit energy on track {trk.track_id}"
        assert trk.path_length_nm >= 0.0, f"Negative path length on track {trk.track_id}"
        if trk.species == ParticleSpecies.PE:
            assert trk.generation == 0, f"PE track {trk.track_id} has generation {trk.generation}"
            assert trk.parent_track_id in (-1, None), (
                f"PE track {trk.track_id} has unexpected parent {trk.parent_track_id}"
            )
        else:
            if trk.generation >= 1:
                assert trk.parent_track_id in by_id, (
                    f"Orphan track {trk.track_id} (species={trk.species}) "
                    f"references missing parent_track_id={trk.parent_track_id}"
                )
                parent = by_id[trk.parent_track_id]
                assert parent.event_id == trk.event_id, (
                    f"Cross-event parent link: track {trk.track_id} (event {trk.event_id}) "
                    f"-> parent {parent.track_id} (event {parent.event_id})"
                )

        if trk.traj_pos_nm is not None:
            import numpy as np

            pos = np.asarray(trk.traj_pos_nm)
            assert pos.ndim == 2 and pos.shape[1] == 3
            assert np.all(np.isfinite(pos))
            if trk.traj_energy_eV is not None:
                en = np.asarray(trk.traj_energy_eV)
                assert len(en) == len(pos)
                assert np.all(np.isfinite(en)) and np.all(en >= 0.0)
            if trk.traj_time_ns is not None:
                tt = np.asarray(trk.traj_time_ns)
                assert len(tt) == len(pos)
                assert np.all(np.isfinite(tt))
                if len(tt) > 1:
                    assert np.all(np.diff(tt) >= -1e-12), "Trajectory timestamps went backward"


def measure_fast_axis_tail_ratio(image_2d: Any, step_col: int) -> float:
    """Measure RC-bandwidth streaking tail ratio after a bright impulse column."""
    import numpy as np

    img = np.asarray(image_2d, dtype=np.float64)
    profile = img.mean(axis=0) if img.ndim == 2 else img
    peak = float(profile[step_col])
    baseline = float(profile[0]) if step_col > 0 else 0.0
    denom = max(peak - baseline, 1e-12)
    tail_cols = [c for c in (step_col + 1, step_col + 2) if c < len(profile)]
    assert tail_cols, f"No tail columns after step_col={step_col} for width {len(profile)}"
    tail_mean = float(np.mean([max(profile[c] - baseline, 0.0) for c in tail_cols]))
    return tail_mean / denom


def measure_edge_width_20_80_nm(profile_1d: Any, pixel_size_nm: float) -> float:
    """Compute 20%–80% transition width (in nm) of a 1D step-edge profile."""
    import numpy as np

    p = np.asarray(profile_1d, dtype=np.float64)
    lo = float(np.percentile(p[: max(2, len(p) // 4)], 50))
    hi = float(np.percentile(p[min(len(p) - 2, 3 * len(p) // 4) :], 50))
    if hi < lo:
        p = -p
        lo, hi = -lo, -hi
    span = max(hi - lo, 1e-12)
    norm = (p - lo) / span
    idx20 = np.where(norm >= 0.2)[0]
    idx80 = np.where(norm >= 0.8)[0]
    if len(idx20) == 0 or len(idx80) == 0:
        return float(len(p) * pixel_size_nm)
    return float(max(idx80[0] - idx20[0], 1) * pixel_size_nm)


# ---------------------------------------------------------------------------
# Flexible Keyword-Filtered Constructor Helper
# ---------------------------------------------------------------------------


def call_with_accepted_kwargs(callable_obj: Any, /, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable_obj passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(callable_obj)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return callable_obj(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return callable_obj(*args, **filtered)


# ---------------------------------------------------------------------------
# Schema Builders: BeamEvent & DetectorSimHit
# ---------------------------------------------------------------------------


def make_primary_events(
    n_events: int,
    energy_eV: float = 1000.0,
    pos_nm: tuple[float, float, float] = (0.0, 0.0, 50.0),
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
    beam_current_pA: float = 100.0,
    dwell_time_ns: float = 50.0,
    grid_xy: tuple[int, int] = (4, 4),
    pixel_size_nm: float = 5.0,
) -> list[Any]:
    """Build deterministic BeamEvent objects following PROJECT.md schema."""
    import numpy as np
    from vsem_eb_ss.core.schema import BeamEvent

    nx, ny = grid_xy
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    events: list[Any] = []
    for i in range(n_events):
        ix = i % nx
        iy = (i // nx) % ny
        px = pos_nm[0] + (ix - 0.5 * (nx - 1)) * pixel_size_nm
        py = pos_nm[1] + (iy - 0.5 * (ny - 1)) * pixel_size_nm
        pz = pos_nm[2]
        ev = BeamEvent(
            event_id=i,
            pixel_ix=ix,
            pixel_iy=iy,
            scan_time_ns=float(i) * (dwell_time_ns / max(n_events / max(nx * ny, 1), 1.0)),
            pos_nm=np.array([px, py, pz], dtype=np.float64),
            dir=d.copy(),
            energy_eV=float(energy_eV),
            beam_current_pA=float(beam_current_pA),
            dwell_time_ns=float(dwell_time_ns),
        )
        events.append(ev)
    return events


def make_synthetic_hits(
    n_hits: int,
    entry_energy_eV: float,
    species: Any,
    detector_id: int = 0,
    segment_ids: Sequence[int] | None = None,
    shape_xy: tuple[int, int] = (8, 8),
    tof_ns: float = 1.0,
    fixed_pixel: tuple[int, int] | None = None,
    origin_volume_id: int = 1,
) -> list[Any]:
    """Create controlled DetectorSimHit records for deterministic DIGI testing."""
    import numpy as np
    from vsem_eb_ss.core.schema import DetectorSimHit

    nx, ny = shape_xy
    segs = list(segment_ids) if segment_ids is not None else [0]
    hits: list[Any] = []
    for i in range(n_hits):
        if fixed_pixel is not None:
            ix, iy = fixed_pixel
        else:
            ix = i % nx
            iy = (i // nx) % ny
        seg = segs[i % len(segs)]
        hits.append(
            DetectorSimHit(
                hit_id=i,
                event_id=i,
                track_id=i + 1,
                detector_id=detector_id,
                segment_id=seg,
                entry_pos_nm=np.array([0.0, 0.0, 100.0], dtype=np.float64),
                entry_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                entry_energy_eV=float(entry_energy_eV),
                deposited_energy_eV=float(entry_energy_eV),
                tof_ns=float(tof_ns),
                pixel_ix=ix,
                pixel_iy=iy,
                species=species,
                origin_volume_id=origin_volume_id,
            )
        )
    return hits


# ---------------------------------------------------------------------------
# Geometry Builders (ROOT TGeo-Inspired Public API)
# ---------------------------------------------------------------------------


def build_flat_wafer_geometry(
    substrate_material: str = "Si",
    width_nm: float = 200.0,
    thickness_nm: float = 100.0,
    world_size_nm: float = 600.0,
    include_upper_detector: bool = True,
) -> Any:
    """Build a compact flat wafer GeoManager with top surface at z = 0 nm."""
    from vsem_eb_ss.geometry.shapes import Box
    from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.materials.material import GeoMedium

    gm = GeoManager("flat_wafer")
    vac_mat = get_material("Vacuum") if _has_material("Vacuum") else None
    vac_med = GeoMedium("vacuum", material=vac_mat)
    sub_mat = get_material(substrate_material)
    sub_med = GeoMedium(f"{substrate_material}_med", material=sub_mat)

    world = GeoVolume("world", Box(world_size_nm, world_size_nm, world_size_nm), vac_med)
    gm.set_top_volume(world)

    wafer = GeoVolume("substrate", Box(width_nm, width_nm, thickness_nm), sub_med)
    world.add_node(wafer, copy_number=1, translation=(0.0, 0.0, -0.5 * thickness_nm))

    if include_upper_detector:
        det_med = GeoMedium(
            "upper_detector_med",
            material=get_material("Si"),
            is_sensitive_detector=True,
        )
        det = GeoVolume("upper_detector", Box(width_nm * 1.5, width_nm * 1.5, 10.0), det_med)
        world.add_node(det, copy_number=1, translation=(0.0, 0.0, 0.35 * world_size_nm))

    gm.close_geometry()
    return gm


def build_layered_wafer_geometry(
    layers: Sequence[tuple[str, float]],
    width_nm: float = 200.0,
    world_size_nm: float = 600.0,
    include_upper_detector: bool = True,
) -> Any:
    """Build a multi-layer wafer stack (bottom-to-top) with top surface at z = 0 nm."""
    from vsem_eb_ss.geometry.shapes import Box
    from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.materials.material import GeoMedium

    total_h = sum(h for _, h in layers)
    gm = GeoManager("layered_wafer")
    vac_mat = get_material("Vacuum") if _has_material("Vacuum") else None
    vac_med = GeoMedium("vacuum", material=vac_mat)
    world = GeoVolume("world", Box(world_size_nm, world_size_nm, world_size_nm), vac_med)
    gm.set_top_volume(world)

    z_cursor = -total_h
    for idx, (mat_name, thickness_nm) in enumerate(layers):
        mat = get_material(mat_name)
        med = GeoMedium(f"layer_{idx}_{mat_name}", material=mat)
        vol = GeoVolume(f"layer_{idx}_{mat_name}", Box(width_nm, width_nm, thickness_nm), med)
        world.add_node(vol, copy_number=idx + 1, translation=(0.0, 0.0, z_cursor + 0.5 * thickness_nm))
        z_cursor += thickness_nm

    if include_upper_detector:
        det_med = GeoMedium(
            "upper_detector_med",
            material=get_material("Si"),
            is_sensitive_detector=True,
        )
        det = GeoVolume("upper_detector", Box(width_nm * 1.5, width_nm * 1.5, 10.0), det_med)
        world.add_node(det, copy_number=1, translation=(0.0, 0.0, 0.35 * world_size_nm))

    gm.close_geometry()
    return gm


def build_step_edge_geometry(
    top_material: str = "W",
    substrate_material: str = "Si",
    step_height_nm: float = 30.0,
    width_nm: float = 300.0,
    substrate_thickness_nm: float = 100.0,
    world_size_nm: float = 800.0,
    include_upper_detector: bool = True,
) -> Any:
    """Build a single vertical step edge at x = 0 (substrate for x < 0, top half-slab for x > 0)."""
    from vsem_eb_ss.geometry.shapes import Box
    from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume
    from vsem_eb_ss.materials.library import get_material
    from vsem_eb_ss.materials.material import GeoMedium

    gm = GeoManager("step_edge_wafer")
    vac_mat = get_material("Vacuum") if _has_material("Vacuum") else None
    vac_med = GeoMedium("vacuum", material=vac_mat)
    world = GeoVolume("world", Box(world_size_nm, world_size_nm, world_size_nm), vac_med)
    gm.set_top_volume(world)

    sub_med = GeoMedium(f"{substrate_material}_sub_med", material=get_material(substrate_material))
    sub = GeoVolume("substrate", Box(width_nm, width_nm, substrate_thickness_nm), sub_med)
    world.add_node(sub, copy_number=1, translation=(0.0, 0.0, -0.5 * substrate_thickness_nm))

    half_w = 0.5 * width_nm
    top_med = GeoMedium(f"{top_material}_step_med", material=get_material(top_material))
    top_slab = GeoVolume("step_slab", Box(half_w, width_nm, step_height_nm), top_med)
    world.add_node(top_slab, copy_number=1, translation=(0.5 * half_w, 0.0, 0.5 * step_height_nm))

    if include_upper_detector:
        det_med = GeoMedium(
            "upper_detector_med",
            material=get_material("Si"),
            is_sensitive_detector=True,
        )
        det = GeoVolume("upper_detector", Box(width_nm * 1.5, width_nm * 1.5, 10.0), det_med)
        world.add_node(det, copy_number=1, translation=(0.0, 0.0, 0.35 * world_size_nm))

    gm.close_geometry()
    return gm


def build_chamber_with_specimen(specimen_material: str = "Au") -> Any:
    """Build a physical Al chamber + pole piece + specimen + side ETD sensitive volume."""
    from vsem_eb_ss.geometry.semiconductor import build_chamber_geometry

    return build_chamber_geometry(specimen_material=specimen_material)


def _has_material(name: str) -> bool:
    from vsem_eb_ss.materials.library import get_material

    try:
        get_material(name)
        return True
    except (KeyError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Beam, Scan, Detector & Pipeline Config Factories
# ---------------------------------------------------------------------------


def make_scan_config(
    nx: int = 8,
    ny: int = 8,
    pixel_size_nm: float = 2.0,
    pattern: str = "RASTER",
    dwell_time_ns: float = 50.0,
    frame_count: int = 1,
    scan_rate_MHz: float | None = None,
    **extra: Any,
) -> Any:
    """Construct a ScanConfig via vsem_eb_ss.beam.scanner."""
    from vsem_eb_ss.beam.scanner import ScanConfig

    kwargs: dict[str, Any] = {
        "nx": nx,
        "ny": ny,
        "pixel_size_nm": pixel_size_nm,
        "pattern": pattern,
        "dwell_time_ns": dwell_time_ns,
        "frame_count": frame_count,
        **extra,
    }
    if scan_rate_MHz is not None:
        kwargs["scan_rate_MHz"] = scan_rate_MHz
        kwargs["dwell_time_ns"] = (1.0e3 / scan_rate_MHz) if scan_rate_MHz > 0.0 else 0.0
    return call_with_accepted_kwargs(ScanConfig, **kwargs)


def make_beam_config(
    energy_eV: float = 1000.0,
    beam_current_pA: float = 100.0,
    tilt_deg: float = 0.0,
    working_distance_mm: float = 5.0,
    **extra: Any,
) -> Any:
    """Construct a BeamConfig / BeamOptics via vsem_eb_ss.beam.optics."""
    from vsem_eb_ss.beam.optics import BeamConfig

    return call_with_accepted_kwargs(
        BeamConfig,
        energy_eV=energy_eV,
        beam_current_pA=beam_current_pA,
        tilt_deg=tilt_deg,
        working_distance_mm=working_distance_mm,
        **extra,
    )


def get_channel(sem_image: Any, key_hint: str) -> Any:
    """Retrieve a 2D image channel by canonical name or case-insensitive substring."""
    channels = sem_image.channels
    if key_hint in channels:
        return channels[key_hint]
    hint_low = key_hint.lower()
    for k, v in channels.items():
        if hint_low in k.lower():
            return v
    raise KeyError(f"Channel matching {key_hint!r} not found in {list(channels.keys())}")


def extract_surface_potential_V(sim_or_charging: Any) -> Any:
    """Extract a 2D/3D surface potential array (V) from SimResult or ChargingState."""
    import numpy as np

    state = getattr(sim_or_charging, "charging_state", sim_or_charging)
    assert state is not None, "Expected non-None charging_state"
    for attr in ("surface_potential_V", "potential_3d_V", "potential_V"):
        val = getattr(state, attr, None)
        if val is not None:
            return np.asarray(val, dtype=np.float64)
    if isinstance(state, dict):
        for k in ("surface_potential_V", "potential_3d_V", "potential_V"):
            if k in state and state[k] is not None:
                return np.asarray(state[k], dtype=np.float64)
    return np.asarray(state, dtype=np.float64)
