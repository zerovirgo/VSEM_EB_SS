"""Abstract base class and shared signal-processing primitives for SEM/EBI detectors.

All physical detectors in VSEM_EB_SS inherit from :class:`DetectorBase`
(aliased as :class:`SensitiveDetector`) and transform CMSSW-style
``DetectorSimHit`` collections into digitized ``DetectorDigi`` objects.

Global unit conventions (PROJECT.md):
- Length: nm
- Energy: eV
- Time: ns
- Potential: V
- Current: nA (detector analog)
- 2D image/detector arrays have shape ``(ny, nx)`` indexed as ``arr[iy, ix]``,
  while ``DetectorDigi.shape_xy`` stores ``(nx, ny)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

import numpy as np

from vsem_eb_ss.core.schema import (
    DetectorDigi,
    DetectorSimHit,
    ParticleSpecies,
    ScanConfig,
    ScanPattern,
)


def filter_hits(
    hits: Sequence[DetectorSimHit],
    *,
    detector_id: int | None = None,
    segment_id: int | None = None,
    allowed_species: Iterable[ParticleSpecies] | None = None,
    excluded_species: Iterable[ParticleSpecies] | None = None,
) -> list[DetectorSimHit]:
    """Filter ``DetectorSimHit`` objects by detector, segment, and particle species."""
    allowed_set = set(allowed_species) if allowed_species is not None else None
    excluded_set = set(excluded_species) if excluded_species is not None else None
    result: list[DetectorSimHit] = []
    for hit in hits:
        if detector_id is not None and hit.detector_id != detector_id:
            continue
        if segment_id is not None and hit.segment_id != segment_id:
            continue
        if allowed_set is not None and hit.species not in allowed_set:
            continue
        if excluded_set is not None and hit.species in excluded_set:
            continue
        result.append(hit)
    return result


def pixel_scan_order(scan_config: ScanConfig) -> np.ndarray:
    """Return chronological pixel coordinates ``(ix, iy)`` for a single frame.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(nx * ny, 2)`` where each row is ``(ix, iy)``
        in the exact temporal order visited by ``scan_config.pattern``.
    """
    nx = scan_config.nx
    ny = scan_config.ny
    pattern = scan_config.pattern

    if pattern in (ScanPattern.RASTER, ScanPattern.MULTI_FRAME):
        iy_grid, ix_grid = np.meshgrid(
            np.arange(ny, dtype=np.int64),
            np.arange(nx, dtype=np.int64),
            indexing="ij",
        )
        return np.column_stack((ix_grid.ravel(), iy_grid.ravel()))

    if pattern == ScanPattern.SERPENTINE:
        coords = np.empty((nx * ny, 2), dtype=np.int64)
        idx = 0
        for iy in range(ny):
            xs = range(nx) if (iy % 2 == 0) else range(nx - 1, -1, -1)
            for ix in xs:
                coords[idx, 0] = ix
                coords[idx, 1] = iy
                idx += 1
        return coords

    if pattern == ScanPattern.INTERLACED:
        stride = max(1, scan_config.interlace_stride)
        coords = np.empty((nx * ny, 2), dtype=np.int64)
        idx = 0
        for phase in range(stride):
            for iy in range(phase, ny, stride):
                for ix in range(nx):
                    coords[idx, 0] = ix
                    coords[idx, 1] = iy
                    idx += 1
        return coords

    if pattern == ScanPattern.LEAPFROG:
        stride = max(2, scan_config.interlace_stride)
        coords = np.empty((nx * ny, 2), dtype=np.int64)
        idx = 0
        for py in range(stride):
            for px in range(stride):
                for iy in range(py, ny, stride):
                    for ix in range(px, nx, stride):
                        coords[idx, 0] = ix
                        coords[idx, 1] = iy
                        idx += 1
        return coords

    if pattern == ScanPattern.RANDOM_VECTOR:
        iy_grid, ix_grid = np.meshgrid(
            np.arange(ny, dtype=np.int64),
            np.arange(nx, dtype=np.int64),
            indexing="ij",
        )
        all_coords = np.column_stack((ix_grid.ravel(), iy_grid.ravel()))
        rng = np.random.default_rng(scan_config.seed)
        perm = rng.permutation(len(all_coords))
        return all_coords[perm]

    raise ValueError(f"Unsupported ScanPattern: {pattern!r}")


def apply_rc_bandwidth_filter(
    signal_2d: np.ndarray,
    scan_config: ScanConfig,
    tau_rc_ns: float,
) -> np.ndarray:
    """Apply an exact discrete-time 1-pole RC low-pass filter along scan order.

    For a piecewise-constant input ``x[n]`` held for pixel dwell time ``dt``,
    the exact zero-order-hold recurrence for a 1-pole RC filter with time
    constant ``tau_rc_ns`` is:

    .. math::
        y[n] = \\alpha \\, y[n-1] + (1 - \\alpha) \\, x[n], \\qquad
        \\alpha = \\exp(-\\Delta t / \\tau_{\\text{RC}})

    If ``scan_config.flyback_time_ns > 0``, the filter state decays toward zero
    by ``exp(-flyback_time_ns / tau_rc_ns)`` whenever the scan transitions to a
    new row (beam blanked during line flyback).
    """
    arr = np.asarray(signal_2d, dtype=np.float64)
    expected_shape = (scan_config.ny, scan_config.nx)
    if arr.shape != expected_shape:
        raise ValueError(f"signal_2d shape {arr.shape} does not match (ny, nx)={expected_shape}")
    if not math.isfinite(tau_rc_ns) or tau_rc_ns < 0.0:
        raise ValueError(f"tau_rc_ns must be finite and non-negative, got {tau_rc_ns}")
    if tau_rc_ns == 0.0:
        return arr.copy()

    order = pixel_scan_order(scan_config)
    dt_ns = scan_config.dwell_time_ns
    alpha = math.exp(-dt_ns / tau_rc_ns)
    one_minus_alpha = 1.0 - alpha
    flyback_decay = (
        math.exp(-scan_config.flyback_time_ns / tau_rc_ns)
        if scan_config.flyback_time_ns > 0.0
        else 1.0
    )

    out = np.empty_like(arr)
    y_prev = 0.0
    prev_iy = int(order[0, 1]) if len(order) > 0 else 0

    for k in range(len(order)):
        ix = int(order[k, 0])
        iy = int(order[k, 1])
        if k > 0 and iy != prev_iy and flyback_decay != 1.0:
            y_prev *= flyback_decay
        y_curr = alpha * y_prev + one_minus_alpha * float(arr[iy, ix])
        out[iy, ix] = y_curr
        y_prev = y_curr
        prev_iy = iy

    return out


def apply_dead_time(
    hits: Sequence[DetectorSimHit],
    dead_time_ns: float,
    mode: str = "non_paralyzable",
    scan_config: ScanConfig | None = None,
) -> tuple[list[DetectorSimHit], int]:
    """Filter chronologically ordered hits through a detector dead-time model.

    Parameters
    ----------
    hits
        Sequence of hits arriving at the detector.
    dead_time_ns
        Dead-time duration in nanoseconds. If ``0.0``, all hits are accepted.
    mode
        Either ``"non_paralyzable"`` (fixed dead window after each accepted hit)
        or ``"paralyzable"`` (every arriving hit—accepted or not—extends the
        dead window by ``dead_time_ns``).
    scan_config
        Optional scan configuration used to place multi-pixel hits whose
        ``tof_ns`` values are relative flight times (span ``<= dwell_time_ns``)
        onto the scan timeline so distinct pixels are not collapsed as simultaneous.

    Returns
    -------
    tuple[list[DetectorSimHit], int]
        ``(accepted_hits, lost_count)``.
    """
    if not math.isfinite(dead_time_ns) or dead_time_ns < 0.0:
        raise ValueError(f"dead_time_ns must be finite and non-negative, got {dead_time_ns}")
    if mode not in ("non_paralyzable", "paralyzable"):
        raise ValueError(f"mode must be 'non_paralyzable' or 'paralyzable', got {mode!r}")

    if scan_config is not None:
        valid_hits = [
            h
            for h in hits
            if math.isfinite(float(h.tof_ns))
            and 0 <= int(h.pixel_ix) < scan_config.nx
            and 0 <= int(h.pixel_iy) < scan_config.ny
        ]
    else:
        valid_hits = [h for h in hits if math.isfinite(float(h.tof_ns))]
    if dead_time_ns == 0.0 or not valid_hits:
        return valid_hits, 0

    use_scan_offset = False
    if scan_config is not None and len(valid_hits) > 1:
        distinct_pixels = {(int(h.pixel_ix), int(h.pixel_iy)) for h in valid_hits}
        if len(distinct_pixels) > 1:
            min_tof = min(float(h.tof_ns) for h in valid_hits)
            max_tof = max(float(h.tof_ns) for h in valid_hits)
            if (max_tof - min_tof) <= scan_config.dwell_time_ns:
                use_scan_offset = True

    if use_scan_offset and scan_config is not None:
        order = pixel_scan_order(scan_config)
        pix_start: dict[tuple[int, int], float] = {}
        t_cursor = 0.0
        prev_iy = int(order[0, 1]) if len(order) > 0 else 0
        for k in range(len(order)):
            ix = int(order[k, 0])
            iy = int(order[k, 1])
            if k > 0 and iy != prev_iy:
                t_cursor += scan_config.flyback_time_ns
            pix_start[(ix, iy)] = t_cursor
            t_cursor += scan_config.dwell_time_ns
            prev_iy = iy

        events_per_pix: dict[tuple[int, int], dict[int, int]] = {}
        for h in valid_hits:
            key = (int(h.pixel_ix), int(h.pixel_iy))
            ev_map = events_per_pix.setdefault(key, {})
            ev_id = int(h.event_id)
            if ev_id not in ev_map:
                ev_map[ev_id] = 0
        for ev_map in events_per_pix.values():
            for ev_rank, ev_id in enumerate(sorted(ev_map.keys())):
                ev_map[ev_id] = ev_rank

        timed_hits: list[tuple[float, int, DetectorSimHit]] = []
        for h in valid_hits:
            key = (int(h.pixel_ix), int(h.pixel_iy))
            ev_map = events_per_pix[key]
            ev_rank = ev_map[int(h.event_id)]
            n_unique_events = max(len(ev_map), 1)
            t_base = pix_start.get(key, 0.0)
            t_intra = (ev_rank + 0.5) * (scan_config.dwell_time_ns / n_unique_events)
            timed_hits.append((t_base + t_intra + float(h.tof_ns), h.hit_id, h))
        timed_hits.sort(key=lambda item: (item[0], item[1]))
    else:
        timed_hits = sorted(
            ((float(h.tof_ns), h.hit_id, h) for h in valid_hits),
            key=lambda item: (item[0], item[1]),
        )

    accepted: list[DetectorSimHit] = []
    lost = 0
    busy_until = -math.inf

    for t, _hid, hit in timed_hits:
        if t >= busy_until:
            accepted.append(hit)
            busy_until = t + dead_time_ns
        else:
            lost += 1
            if mode == "paralyzable":
                busy_until = t + dead_time_ns

    return accepted, lost


def quantize_adc_16bit(
    voltage_V: np.ndarray,
    v_min_V: float = 0.0,
    v_max_V: float = 10.0,
    *,
    flag_underflow: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize an analog voltage array to unsigned 16-bit ADC counts.

    Values at or above ``v_max_V`` clip to ``65535`` and are flagged as
    saturated. Values strictly below ``v_min_V`` clip to ``0`` and are flagged
    as saturated (underflow) when ``flag_underflow=True``; exact ``v_min_V``
    (e.g. ``0.0 V`` dark baseline) is not flagged as saturated.
    """
    if not (math.isfinite(v_min_V) and math.isfinite(v_max_V)) or v_max_V <= v_min_V:
        raise ValueError(f"v_max_V ({v_max_V}) must be finite and exceed v_min_V ({v_min_V})")
    v = np.asarray(voltage_V, dtype=np.float64)
    saturated = (v >= v_max_V) | (v < v_min_V) if flag_underflow else (v >= v_max_V)
    raw_norm = (v - v_min_V) / (v_max_V - v_min_V)
    norm = np.clip(np.nan_to_num(raw_norm, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    counts = np.rint(norm * 65535.0).astype(np.uint16)
    return counts, saturated.astype(np.bool_)


class DetectorBase(ABC):
    """Abstract base class for physical SEM/EBI sensitive detectors."""

    def __init__(self, detector_id: int, name: str) -> None:
        self.detector_id = int(detector_id)
        self.name = str(name)

    @staticmethod
    def _ensure_rng(rng: np.random.Generator | None) -> np.random.Generator:
        return rng if rng is not None else np.random.default_rng(42)

    def filter_hits(
        self,
        hits: Sequence[DetectorSimHit],
        *,
        segment_id: int | None = None,
        allowed_species: Iterable[ParticleSpecies] | None = None,
        excluded_species: Iterable[ParticleSpecies] | None = None,
    ) -> list[DetectorSimHit]:
        """Select hits belonging to this detector (and optional segment/species)."""
        return filter_hits(
            hits,
            detector_id=self.detector_id,
            segment_id=segment_id,
            allowed_species=allowed_species,
            excluded_species=excluded_species,
        )

    @abstractmethod
    def digitize(
        self,
        hits: Sequence[DetectorSimHit],
        scan_config: ScanConfig,
        rng: np.random.Generator | None = None,
    ) -> DetectorDigi:
        """Convert physical ``DetectorSimHit`` arrivals into a ``DetectorDigi``."""


SensitiveDetector = DetectorBase

__all__ = [
    "DetectorBase",
    "SensitiveDetector",
    "apply_dead_time",
    "apply_rc_bandwidth_filter",
    "filter_hits",
    "pixel_scan_order",
    "quantize_adc_16bit",
]
