"""SEM / E-Beam Inspection scan patterns, scan-rate coupling, and BeamEvent generator.

Implements Feature #21:
- All 6 scan patterns: RASTER, SERPENTINE, INTERLACED, LEAPFROG, RANDOM_VECTOR, MULTI_FRAME.
- 0.1-10 nm/px resolution support and scan-rate coupling from slow SEM to 10-800 MHz EBI.
- Poisson primary electron count sampling N_p ~ Poisson(I_b * t_dwell / e) + deterministic override.
- Exact scan-order parity with ``vsem_eb_ss.detectors.base.pixel_scan_order`` and
  ``SimulationPipeline.run_gen`` hook ``generate_beam_events(...)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from vsem_eb_ss.beam.optics import BeamConfig, BeamOptics
from vsem_eb_ss.core.constants import (
    ROOM_TEMP_K,
    electrons_per_pixel,
    scan_rate_MHz_to_dwell_ns,
)
from vsem_eb_ss.core.schema import BeamEvent, ScanConfig, ScanPattern

RECOMMENDED_PIXEL_SIZE_MIN_NM: float = 0.1
RECOMMENDED_PIXEL_SIZE_MAX_NM: float = 10.0


def make_scan_config(
    nx: int,
    ny: int,
    pixel_size_nm: float,
    *,
    scan_rate_MHz: float | None = None,
    dwell_time_ns: float | None = None,
    beam_current_pA: float = 100.0,
    pattern: ScanPattern | str = ScanPattern.RASTER,
    n_frames: int = 1,
    flyback_time_ns: float = 0.0,
    interlace_stride: int = 2,
    origin_nm: tuple[float, float] | None = None,
    seed: int = 42,
) -> ScanConfig:
    """Construct a :class:`ScanConfig` from either ``scan_rate_MHz`` or ``dwell_time_ns``."""
    if (scan_rate_MHz is None) == (dwell_time_ns is None):
        raise ValueError("Provide exactly one of scan_rate_MHz or dwell_time_ns.")
    if scan_rate_MHz is not None:
        resolved_dwell_ns = scan_rate_MHz_to_dwell_ns(scan_rate_MHz)
    else:
        assert dwell_time_ns is not None
        resolved_dwell_ns = float(dwell_time_ns)
    return ScanConfig(
        nx=int(nx),
        ny=int(ny),
        pixel_size_nm=float(pixel_size_nm),
        dwell_time_ns=resolved_dwell_ns,
        beam_current_pA=float(beam_current_pA),
        pattern=ScanPattern(pattern),
        n_frames=int(n_frames),
        flyback_time_ns=float(flyback_time_ns),
        interlace_stride=int(interlace_stride),
        origin_nm=origin_nm,
        seed=int(seed),
    )


def pixel_scan_order(scan_config: ScanConfig) -> np.ndarray:
    """Return chronological pixel coordinates ``(ix, iy)`` for a single frame.

    Matches ``vsem_eb_ss.detectors.base.pixel_scan_order`` identically across all
    6 :class:`ScanPattern` modes.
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
        perm = np.random.default_rng(scan_config.seed).permutation(nx * ny)
        return all_coords[perm]

    raise ValueError(f"Unsupported ScanPattern: {pattern!r}")


class BeamScanner:
    """Chronological SEM/EBI beam scanner producing :class:`BeamEvent` packets."""

    def __init__(
        self,
        scan_config: ScanConfig,
        beam_optics: BeamOptics | BeamConfig | None = None,
        *,
        frame_overhead_ns: float = 0.0,
        temperature_K: float | None = None,
        fixed_electrons_per_pixel: int | None = None,
    ) -> None:
        if not math.isfinite(frame_overhead_ns) or frame_overhead_ns < 0.0:
            raise ValueError(
                f"frame_overhead_ns must be finite and >= 0, got {frame_overhead_ns}"
            )
        if temperature_K is not None:
            t_val = float(temperature_K)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
            temperature_K = t_val
        if fixed_electrons_per_pixel is not None and fixed_electrons_per_pixel < 0:
            raise ValueError(
                f"fixed_electrons_per_pixel must be >= 0, got {fixed_electrons_per_pixel}"
            )

        self.scan_config: ScanConfig = scan_config
        if beam_optics is None:
            self.beam_optics: BeamOptics = BeamOptics(
                BeamConfig(beam_current_pA=scan_config.beam_current_pA)
            )
        elif isinstance(beam_optics, BeamConfig):
            self.beam_optics = BeamOptics(beam_optics)
        else:
            self.beam_optics = beam_optics

        self.frame_overhead_ns: float = float(frame_overhead_ns)
        self.temperature_K: float | None = temperature_K
        self.fixed_electrons_per_pixel: int | None = fixed_electrons_per_pixel

    def pixel_order(self) -> np.ndarray:
        """Return single-frame ``(nx * ny, 2)`` array of ``(ix, iy)`` pixel indices."""
        return pixel_scan_order(self.scan_config)

    def _visit_schedule(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute per-visit ``(ix, iy, t_start_ns)`` across all frames and total duration."""
        cfg = self.scan_config
        order = self.pixel_order()
        n_pix = int(order.shape[0])
        n_frames = cfg.n_frames
        n_visits = n_pix * n_frames

        visit_ix = np.empty(n_visits, dtype=np.int64)
        visit_iy = np.empty(n_visits, dtype=np.int64)
        visit_t_start = np.empty(n_visits, dtype=np.float64)

        t_cursor = 0.0
        out_idx = 0
        dwell = cfg.dwell_time_ns
        flyback = cfg.flyback_time_ns

        for frame in range(n_frames):
            if frame > 0:
                t_cursor += self.frame_overhead_ns
            prev_iy = -1
            for k in range(n_pix):
                ix = int(order[k, 0])
                iy = int(order[k, 1])
                if k > 0 and iy != prev_iy:
                    t_cursor += flyback
                visit_ix[out_idx] = ix
                visit_iy[out_idx] = iy
                visit_t_start[out_idx] = t_cursor
                t_cursor += dwell
                prev_iy = iy
                out_idx += 1

        return visit_ix, visit_iy, visit_t_start, t_cursor

    def total_scan_time_ns(self) -> float:
        """Return exact total scan duration across all frames including flyback & overhead."""
        _, _, _, total_t = self._visit_schedule()
        return total_t

    def generate_arrays(self, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Vectorized generation of chronological primary electron arrays."""
        if rng is None:
            rng = np.random.default_rng(self.scan_config.seed)

        cfg = self.scan_config
        visit_ix, visit_iy, visit_t_start, _ = self._visit_schedule()
        n_visits = int(visit_ix.shape[0])

        if self.fixed_electrons_per_pixel is not None:
            counts = np.full(n_visits, self.fixed_electrons_per_pixel, dtype=np.int64)
        else:
            mean_np = electrons_per_pixel(cfg.beam_current_pA, cfg.dwell_time_ns)
            counts = rng.poisson(mean_np, size=n_visits).astype(np.int64)

        total_events = int(np.sum(counts))
        if total_events == 0:
            return {
                "event_id": np.empty(0, dtype=np.int64),
                "pixel_ix": np.empty(0, dtype=np.int64),
                "pixel_iy": np.empty(0, dtype=np.int64),
                "scan_time_ns": np.empty(0, dtype=np.float64),
                "pos_nm": np.empty((0, 3), dtype=np.float64),
                "dir": np.empty((0, 3), dtype=np.float64),
                "energy_eV": np.empty(0, dtype=np.float64),
                "beam_current_pA": np.float64(cfg.beam_current_pA),
                "dwell_time_ns": np.float64(cfg.dwell_time_ns),
            }

        event_ix = np.repeat(visit_ix, counts)
        event_iy = np.repeat(visit_iy, counts)

        # Compute intra-pixel evenly spaced timestamps: t_start + (p + 0.5) * dwell / n_p
        nonzero_mask = counts > 0
        nz_counts = counts[nonzero_mask]
        nz_starts = visit_t_start[nonzero_mask]
        offsets = np.cumsum(nz_counts) - nz_counts
        within_idx = np.arange(total_events, dtype=np.float64) - np.repeat(offsets, nz_counts)
        rep_counts = np.repeat(nz_counts, nz_counts).astype(np.float64)
        rep_starts = np.repeat(nz_starts, nz_counts)
        scan_time_ns = rep_starts + (within_idx + 0.5) * (cfg.dwell_time_ns / rep_counts)

        # Pixel centers + stage thermal drift
        ox, oy = cfg.origin_nm
        vx_nm_ns, vy_nm_ns = self.beam_optics.drift_velocity_nm_ns(
            temperature_K=self.temperature_K
        )
        target_xy = np.empty((total_events, 2), dtype=np.float64)
        target_xy[:, 0] = ox + (event_ix + 0.5) * cfg.pixel_size_nm + vx_nm_ns * scan_time_ns
        target_xy[:, 1] = oy + (event_iy + 0.5) * cfg.pixel_size_nm + vy_nm_ns * scan_time_ns

        pos_nm, dir_arr, energy_eV = self.beam_optics.sample_rays_batch(target_xy, rng=rng)

        return {
            "event_id": np.arange(total_events, dtype=np.int64),
            "pixel_ix": event_ix,
            "pixel_iy": event_iy,
            "scan_time_ns": scan_time_ns,
            "pos_nm": pos_nm,
            "dir": dir_arr,
            "energy_eV": energy_eV,
            "beam_current_pA": np.float64(cfg.beam_current_pA),
            "dwell_time_ns": np.float64(cfg.dwell_time_ns),
        }

    def generate(self, rng: np.random.Generator | None = None) -> list[BeamEvent]:
        """Generate chronological list of :class:`BeamEvent` objects."""
        data = self.generate_arrays(rng=rng)
        event_ids = data["event_id"]
        n = int(event_ids.shape[0])
        if n == 0:
            return []

        ix_arr = data["pixel_ix"]
        iy_arr = data["pixel_iy"]
        t_arr = data["scan_time_ns"]
        pos_arr = data["pos_nm"]
        dir_arr = data["dir"]
        e_arr = data["energy_eV"]
        beam_i = float(self.scan_config.beam_current_pA)
        dwell = float(self.scan_config.dwell_time_ns)

        return [
            BeamEvent(
                event_id=int(event_ids[i]),
                pixel_ix=int(ix_arr[i]),
                pixel_iy=int(iy_arr[i]),
                scan_time_ns=float(t_arr[i]),
                pos_nm=pos_arr[i].copy(),
                dir=dir_arr[i].copy(),
                energy_eV=float(e_arr[i]),
                beam_current_pA=beam_i,
                dwell_time_ns=dwell,
            )
            for i in range(n)
        ]

    def pixel_counts_2d(self, events: Sequence[BeamEvent]) -> np.ndarray:
        """Accumulate event counts into a ``(ny, nx)`` ``int64`` image array."""
        counts = np.zeros((self.scan_config.ny, self.scan_config.nx), dtype=np.int64)
        for ev in events:
            if 0 <= ev.pixel_iy < self.scan_config.ny and 0 <= ev.pixel_ix < self.scan_config.nx:
                counts[ev.pixel_iy, ev.pixel_ix] += 1
        return counts


def generate_beam_events(
    scan_config: ScanConfig,
    *,
    beam_optics: BeamOptics | BeamConfig | None = None,
    energy_eV: float = 5000.0,
    z_start_nm: float = 500.0,
    temperature_K: float = ROOM_TEMP_K,
    frame_overhead_ns: float = 0.0,
    fixed_electrons_per_pixel: int | None = None,
    rng: np.random.Generator | None = None,
) -> list[BeamEvent]:
    """Generate chronological :class:`BeamEvent` packets for a scan configuration.

    Compatible with ``SimulationPipeline.run_gen`` in ``vsem_eb_ss.pipeline.runner``.
    """
    if beam_optics is None:
        optics = BeamOptics(
            BeamConfig(
                energy_eV=energy_eV,
                beam_current_pA=scan_config.beam_current_pA,
                emission_z_nm=z_start_nm,
                temperature_K=temperature_K,
            )
        )
    elif isinstance(beam_optics, BeamConfig):
        optics = BeamOptics(beam_optics)
    else:
        optics = beam_optics

    scanner = BeamScanner(
        scan_config,
        beam_optics=optics,
        frame_overhead_ns=frame_overhead_ns,
        temperature_K=temperature_K,
        fixed_electrons_per_pixel=fixed_electrons_per_pixel,
    )
    return scanner.generate(rng=rng)


class ScanGenerator:
    """High-level scan event generator syncing beam current and delegating to :class:`BeamScanner`."""

    def generate(
        self,
        scan_config: ScanConfig,
        beam_config: BeamConfig | BeamOptics | None = None,
        *,
        rng: np.random.Generator | None = None,
        fixed_electrons_per_pixel: int | None = None,
    ) -> list[BeamEvent]:
        """Generate chronological :class:`BeamEvent` list for ``scan_config`` and ``beam_config``."""
        effective_scan = scan_config
        if beam_config is not None:
            b_cfg = beam_config.config if isinstance(beam_config, BeamOptics) else beam_config
            if abs(b_cfg.beam_current_pA - scan_config.beam_current_pA) > 1.0e-12:
                effective_scan = ScanConfig(
                    nx=scan_config.nx,
                    ny=scan_config.ny,
                    pixel_size_nm=scan_config.pixel_size_nm,
                    dwell_time_ns=scan_config.dwell_time_ns,
                    beam_current_pA=b_cfg.beam_current_pA,
                    pattern=scan_config.pattern,
                    n_frames=scan_config.n_frames,
                    flyback_time_ns=scan_config.flyback_time_ns,
                    interlace_stride=scan_config.interlace_stride,
                    origin_nm=scan_config.origin_nm,
                    seed=scan_config.seed,
                )
        scanner = BeamScanner(
            effective_scan,
            beam_optics=beam_config,
            fixed_electrons_per_pixel=fixed_electrons_per_pixel,
        )
        return scanner.generate(rng=rng)
