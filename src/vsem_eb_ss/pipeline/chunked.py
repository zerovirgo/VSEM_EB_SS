"""VRAM-budgeted multi-batch simulation splitter and progressive signal accumulator.

Designed specifically for GPU-memory-constrained environments such as Google Colab
**NVIDIA L4 (24 GB VRAM)** / T4 (16 GB VRAM) / A100 when running high-resolution,
high-dose **SEMVision G10e / H20** recipes (hundreds of electrons per pixel across
16–128+ frames or large FOV grids) without ever triggering ``CUDA_ERROR_OUT_OF_MEMORY``
or host RAM exhaustion.

Three-tier hierarchical decomposition:
1. **Frame Packing / Frame Splitting** — Packs up to ``frames_per_subbatch`` frames into
   a single GPU launch when frames are small, or processes 1 frame at a time when frames
   are large or when chronological ``ChargingSolver`` / ``ACCController`` coupling is active.
2. **Horizontal Y-Row Stripe Tiling** — When a single frame exceeds ``max_pe_subbatch``,
   splits the frame along ``Y`` into full-width ``(stripe_ny, nx)`` horizontal scan-line
   stripes so 1-pole RC amplifier filtering along ``X`` has zero boundary seams.
3. **Intra-Stripe Sub-Exposure Dose Splitting** — When even a single scan row exceeds
   ``max_pe_subbatch``, splits ``beam_current_pA`` into ``S`` Poisson-additive sub-exposures
   ``I_b / S`` and merges raw ``DetectorSimHit``s prior to single-frame digitization so
   electronic Johnson thermal noise and dark current are never artificially multiplied.

After each completed frame, digitized detector channels are accumulated into a 64-bit
floating-point frame-averaging buffer (exact hardware Frame Integration behavior:
calibrated Volts preserved without 16-bit ADC overflow, while shot noise and thermal
noise scale down as ``1 / sqrt(N_frames)``), followed by explicit Python GC and Numba/CuPy
GPU memory pool flushing.
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from vsem_eb_ss.beam.scanner import BeamScanner
from vsem_eb_ss.core.backend import select_backend
from vsem_eb_ss.core.constants import electrons_per_pixel
from vsem_eb_ss.core.schema import (
    DetectorDigi,
    DetectorSimHit,
    ParticleSpecies,
    ScanConfig,
    ScanPattern,
    SEMImage,
)
from vsem_eb_ss.detectors.inlens import quantize_adc_16bit
from vsem_eb_ss.geometry.navigator import CompiledGeometry, Navigator
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.pipeline.imaging import compute_dqe, compute_snr
from vsem_eb_ss.pipeline.io import SimResult
from vsem_eb_ss.pipeline.runner import PipelineConfig, PipelineOutput, SimulationPipeline
from vsem_eb_ss.transport.engine import TransportEngine

_GIB = float(1024**3)
_GB_DEC = 1.0e9


@dataclass(frozen=True)
class VRAMStatus:
    """Snapshot of GPU / fallback memory status in bytes."""

    backend: str
    device_name: str
    free_bytes: int
    total_bytes: int
    used_bytes: int

    @property
    def free_gb(self) -> float:
        return self.free_bytes / _GB_DEC

    @property
    def total_gb(self) -> float:
        return self.total_bytes / _GB_DEC

    @property
    def used_gb(self) -> float:
        return self.used_bytes / _GB_DEC


@dataclass
class VRAMBudgetConfig:
    """VRAM & host-memory budget parameters for multi-batch simulation splitting."""

    vram_limit_gb: float = 24.0
    vram_safety_fraction: float = 0.35
    max_pe_per_subbatch: int | None = None
    bytes_per_active_slot: float = 2048.0
    snapshot_frames: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    checkpoint_path: str | Path | None = None
    checkpoint_every_frames: int = 4
    resume_from_checkpoint: bool = True
    verbose: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.vram_limit_gb) or self.vram_limit_gb <= 0.0:
            raise ValueError(f"vram_limit_gb must be finite and > 0, got {self.vram_limit_gb}")
        if not (0.05 <= self.vram_safety_fraction <= 0.95):
            raise ValueError(
                f"vram_safety_fraction must be in [0.05, 0.95], got {self.vram_safety_fraction}"
            )
        if self.max_pe_per_subbatch is not None and self.max_pe_per_subbatch < 1:
            raise ValueError(
                f"max_pe_per_subbatch must be >= 1 when specified, got {self.max_pe_per_subbatch}"
            )
        if not math.isfinite(self.bytes_per_active_slot) or self.bytes_per_active_slot <= 0.0:
            raise ValueError("bytes_per_active_slot must be finite and > 0")
        if self.checkpoint_every_frames < 1:
            raise ValueError("checkpoint_every_frames must be >= 1")


@dataclass(frozen=True)
class BatchPlan:
    """Pre-computed multi-batch execution plan under a target VRAM budget."""

    active_backend: str
    device_name: str
    vram_total_gb: float
    vram_free_gb: float
    vram_working_budget_gb: float
    nx: int
    ny: int
    total_frames: int
    mean_pe_per_pixel_per_frame: float
    mean_pe_per_pixel_total: float
    expected_pe_per_frame: float
    expected_total_pe: float
    cascade_multiplier: float
    max_pe_per_subbatch: int
    strategy: str  # "multi_frame_pack" | "row_stripe_tiling" | "row_stripe_plus_subexposure"
    frames_per_subbatch: int
    rows_per_stripe: int
    stripes_per_frame: int
    sub_exposures_per_stripe: int
    total_subbatches: int
    est_unchunked_peak_vram_gb: float
    est_subbatch_peak_vram_gb: float
    would_oom_unchunked: bool


@dataclass(frozen=True)
class FrameProgressRecord:
    """Per-frame telemetry recorded as frames accumulate."""

    frames_completed: int
    total_frames: int
    cumulative_primaries: int
    cumulative_hits: int
    snr_by_channel: dict[str, float]
    vram_used_gb: float
    vram_free_gb: float
    elapsed_s: float


@dataclass
class ChunkedPipelineOutput:
    """Output of :func:`run_chunked_pipeline` with progressive snapshots & VRAM telemetry."""

    pipeline_output: PipelineOutput
    batch_plan: BatchPlan
    progress_history: list[FrameProgressRecord] = field(default_factory=list)
    frame_snapshots: dict[int, SEMImage] = field(default_factory=dict)
    total_primaries_simulated: int = 0
    total_detector_hits: int = 0
    species_hit_counts: dict[str, int] = field(default_factory=dict)
    peak_vram_used_gb: float = 0.0

    @property
    def sem_image(self) -> SEMImage:
        return self.pipeline_output.sem_image

    @property
    def digis(self) -> dict[str, DetectorDigi]:
        return self.pipeline_output.digis

    @property
    def sim_result(self) -> SimResult:
        return self.pipeline_output.sim_result


def query_gpu_vram(backend: str = "auto", fallback_vram_gb: float = 24.0) -> VRAMStatus:
    """Query live CUDA free/total VRAM bytes, or return ``fallback_vram_gb`` on CPU/CUDASIM."""
    active = select_backend(backend)
    if active == "cuda":
        try:
            from numba import cuda

            dev = cuda.get_current_device()
            raw_name = getattr(dev, "name", "CUDA GPU")
            dev_name = (
                raw_name.decode("utf-8", errors="replace")
                if isinstance(raw_name, bytes)
                else str(raw_name)
            )
            ctx = cuda.current_context()
            free_b, total_b = ctx.get_memory_info()
            free_i = int(free_b)
            total_i = int(total_b)
            return VRAMStatus(
                backend="cuda",
                device_name=dev_name,
                free_bytes=free_i,
                total_bytes=total_i,
                used_bytes=max(0, total_i - free_i),
            )
        except Exception:
            pass

    total_i = int(round(fallback_vram_gb * _GB_DEC))
    return VRAMStatus(
        backend=active,
        device_name="CUDASIM" if active == "cudasim" else f"CPU (Ref {fallback_vram_gb:.0f}GB Budget)",
        free_bytes=total_i,
        total_bytes=total_i,
        used_bytes=0,
    )


def flush_gpu_memory(backend: str = "auto") -> None:
    """Run Python GC and flush Numba CUDA deferred deallocations & CuPy memory pools."""
    gc.collect()
    try:
        active = select_backend(backend)
    except Exception:
        active = "cpu"
    if active != "cuda":
        return
    try:
        from numba import cuda

        ctx = cuda.current_context()
        if hasattr(ctx, "deallocations") and ctx.deallocations is not None:
            ctx.deallocations.clear()
    except Exception:
        pass
    try:
        import cupy  # type: ignore[import-not-found]

        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def estimate_cascade_multiplier(beam_energy_eV: float) -> float:
    """Conservative peak active-wavefront expansion factor ``max(n_active) / N_PE``."""
    return float(min(24.0, max(4.0, 4.0 + float(beam_energy_eV) / 500.0)))


def plan_vram_batches(
    scan_config: ScanConfig,
    *,
    beam_energy_eV: float = 1000.0,
    backend: str = "auto",
    has_dynamic_charging_or_acc: bool = False,
    budget: VRAMBudgetConfig | None = None,
) -> BatchPlan:
    """Compute a guaranteed OOM-safe hierarchical batch plan for ``scan_config``."""
    b_cfg = budget if budget is not None else VRAMBudgetConfig()
    vram = query_gpu_vram(backend=backend, fallback_vram_gb=b_cfg.vram_limit_gb)
    active = vram.backend

    limit_bytes = int(round(b_cfg.vram_limit_gb * _GB_DEC))
    effective_free_bytes = min(vram.free_bytes, limit_bytes)
    working_budget_bytes = max(int(64 * 1024 * 1024), int(effective_free_bytes * b_cfg.vram_safety_fraction))

    cascade_mult = estimate_cascade_multiplier(beam_energy_eV)
    bytes_per_pe_peak = b_cfg.bytes_per_active_slot * cascade_mult
    vram_cap_pe = max(64, int(working_budget_bytes // max(bytes_per_pe_peak, 1.0)))

    if b_cfg.max_pe_per_subbatch is not None:
        max_pe_subbatch = min(vram_cap_pe, int(b_cfg.max_pe_per_subbatch))
    else:
        default_host_cap = 150_000 if active == "cuda" else 30_000
        max_pe_subbatch = min(vram_cap_pe, default_host_cap)
    max_pe_subbatch = max(1, max_pe_subbatch)

    nx = int(scan_config.nx)
    ny = int(scan_config.ny)
    total_frames = int(scan_config.n_frames)
    pe_px_frame = electrons_per_pixel(scan_config.beam_current_pA, scan_config.dwell_time_ns)
    pe_per_frame = float(nx * ny) * pe_px_frame
    total_pe = pe_per_frame * total_frames

    # note: interlace / random_vector require full-frame scan order unless striped cleanly
    can_stripe_y = scan_config.pattern in (
        ScanPattern.RASTER,
        ScanPattern.SERPENTINE,
        ScanPattern.MULTI_FRAME,
    )

    if pe_per_frame <= max_pe_subbatch:
        strategy = "multi_frame_pack"
        if has_dynamic_charging_or_acc or pe_per_frame <= 0.0:
            frames_per_subbatch = 1
        else:
            frames_per_subbatch = max(1, min(total_frames, int(max_pe_subbatch // max(pe_per_frame, 1.0))))
        rows_per_stripe = ny
        stripes_per_frame = 1
        sub_exposures = 1
        total_subbatches = int(math.ceil(total_frames / frames_per_subbatch))
        peak_subbatch_pe = pe_per_frame * frames_per_subbatch
    elif can_stripe_y:
        frames_per_subbatch = 1
        pe_per_row = float(nx) * pe_px_frame
        if pe_per_row <= max_pe_subbatch:
            strategy = "row_stripe_tiling"
            rows_per_stripe = max(1, min(ny, int(max_pe_subbatch // max(pe_per_row, 1.0))))
            stripes_per_frame = int(math.ceil(ny / rows_per_stripe))
            sub_exposures = 1
            peak_subbatch_pe = pe_per_row * rows_per_stripe
        else:
            strategy = "row_stripe_plus_subexposure"
            rows_per_stripe = 1
            stripes_per_frame = ny
            sub_exposures = max(1, int(math.ceil(pe_per_row / max_pe_subbatch)))
            peak_subbatch_pe = pe_per_row / sub_exposures
        total_subbatches = total_frames * stripes_per_frame * sub_exposures
    else:
        # Full-frame non-row-separable scan pattern (e.g., RANDOM_VECTOR / LEAPFROG): split via sub-exposures
        strategy = "row_stripe_plus_subexposure"
        frames_per_subbatch = 1
        rows_per_stripe = ny
        stripes_per_frame = 1
        sub_exposures = max(1, int(math.ceil(pe_per_frame / max_pe_subbatch)))
        total_subbatches = total_frames * sub_exposures
        peak_subbatch_pe = pe_per_frame / sub_exposures

    est_unchunked_gb = (total_pe * bytes_per_pe_peak) / _GB_DEC
    est_subbatch_gb = (peak_subbatch_pe * bytes_per_pe_peak) / _GB_DEC
    effective_total_gb = min(vram.total_gb, b_cfg.vram_limit_gb)

    return BatchPlan(
        active_backend=active,
        device_name=vram.device_name,
        vram_total_gb=round(vram.total_gb, 3),
        vram_free_gb=round(vram.free_gb, 3),
        vram_working_budget_gb=round(working_budget_bytes / _GB_DEC, 3),
        nx=nx,
        ny=ny,
        total_frames=total_frames,
        mean_pe_per_pixel_per_frame=pe_px_frame,
        mean_pe_per_pixel_total=pe_px_frame * total_frames,
        expected_pe_per_frame=pe_per_frame,
        expected_total_pe=total_pe,
        cascade_multiplier=cascade_mult,
        max_pe_per_subbatch=max_pe_subbatch,
        strategy=strategy,
        frames_per_subbatch=frames_per_subbatch,
        rows_per_stripe=rows_per_stripe,
        stripes_per_frame=stripes_per_frame,
        sub_exposures_per_stripe=sub_exposures,
        total_subbatches=total_subbatches,
        est_unchunked_peak_vram_gb=round(est_unchunked_gb, 4),
        est_subbatch_peak_vram_gb=round(est_subbatch_gb, 4),
        would_oom_unchunked=bool(est_unchunked_gb > 0.80 * effective_total_gb),
    )


def _resolve_explicit_origin_nm(scan_config: ScanConfig, has_geometry: bool) -> tuple[float, float]:
    if has_geometry and getattr(scan_config, "_origin_defaulted", False):
        return (
            -0.5 * scan_config.nx * scan_config.pixel_size_nm,
            -0.5 * scan_config.ny * scan_config.pixel_size_nm,
        )
    assert scan_config.origin_nm is not None
    return (float(scan_config.origin_nm[0]), float(scan_config.origin_nm[1]))


def _save_accumulator_checkpoint(
    ckpt_path: Path,
    *,
    frames_completed: int,
    total_primaries: int,
    total_hits: int,
    sum_channels: dict[str, np.ndarray],
    sum_digi_hits: dict[str, np.ndarray],
    sum_digi_analog: dict[str, np.ndarray],
    sum_digi_voltage: dict[str, np.ndarray],
    sum_dead_lost: dict[str, int],
    species_counts: dict[str, int],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "__frames_completed": np.array(frames_completed, dtype=np.int64),
        "__total_primaries": np.array(total_primaries, dtype=np.int64),
        "__total_hits": np.array(total_hits, dtype=np.int64),
        "__ch_keys": np.array(list(sum_channels.keys()), dtype=str),
        "__digi_keys": np.array(list(sum_digi_hits.keys()), dtype=str),
        "__sp_keys": np.array(list(species_counts.keys()), dtype=str),
        "__sp_vals": np.array(list(species_counts.values()), dtype=np.int64),
    }
    for k, arr in sum_channels.items():
        payload[f"ch__{k}"] = arr
    for k in sum_digi_hits:
        payload[f"dh__{k}"] = sum_digi_hits[k]
        payload[f"da__{k}"] = sum_digi_analog[k]
        payload[f"dv__{k}"] = sum_digi_voltage[k]
        payload[f"dl__{k}"] = np.array(sum_dead_lost[k], dtype=np.int64)
    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(ckpt_path)


def _load_accumulator_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    with np.load(ckpt_path, allow_pickle=False) as data:
        frames_completed = int(data["__frames_completed"])
        total_primaries = int(data["__total_primaries"])
        total_hits = int(data["__total_hits"])
        ch_keys = [str(x) for x in data["__ch_keys"].tolist()]
        digi_keys = [str(x) for x in data["__digi_keys"].tolist()]
        sp_keys = [str(x) for x in data["__sp_keys"].tolist()]
        sp_vals = [int(x) for x in data["__sp_vals"].tolist()]
        sum_channels = {k: np.asarray(data[f"ch__{k}"], dtype=np.float64).copy() for k in ch_keys}
        sum_digi_hits = {k: np.asarray(data[f"dh__{k}"], dtype=np.int64).copy() for k in digi_keys}
        sum_digi_analog = {k: np.asarray(data[f"da__{k}"], dtype=np.float64).copy() for k in digi_keys}
        sum_digi_voltage = {k: np.asarray(data[f"dv__{k}"], dtype=np.float64).copy() for k in digi_keys}
        sum_dead_lost = {k: int(data[f"dl__{k}"]) for k in digi_keys}
        species_counts = dict(zip(sp_keys, sp_vals, strict=True))
    return {
        "frames_completed": frames_completed,
        "total_primaries": total_primaries,
        "total_hits": total_hits,
        "sum_channels": sum_channels,
        "sum_digi_hits": sum_digi_hits,
        "sum_digi_analog": sum_digi_analog,
        "sum_digi_voltage": sum_digi_voltage,
        "sum_dead_lost": sum_dead_lost,
        "species_counts": species_counts,
    }


def _build_merged_sem_image(
    *,
    frames_done: int,
    scan_config_full: ScanConfig,
    sum_channels: dict[str, np.ndarray],
    sum_digi_hits: dict[str, np.ndarray],
    sum_digi_analog: dict[str, np.ndarray],
    sum_digi_voltage: dict[str, np.ndarray],
    sum_dead_lost: dict[str, int],
    template_digis: dict[str, DetectorDigi],
    total_hits_by_det: dict[str, int],
    base_metadata: dict[str, Any],
) -> tuple[dict[str, DetectorDigi], SEMImage]:
    """Build frame-averaged ``DetectorDigi`` map and ``SEMImage`` after ``frames_done`` frames."""
    inv_f = 1.0 / float(max(frames_done, 1))
    merged_digis: dict[str, DetectorDigi] = {}

    for key, tmpl in template_digis.items():
        avg_analog = sum_digi_analog[key] * inv_f
        avg_volt = sum_digi_voltage[key] * inv_f
        v_min = float(tmpl.metadata.get("adc_v_min_V", 0.0))
        v_max = float(tmpl.metadata.get("adc_v_max_V", 10.0))
        adc_counts, saturated = quantize_adc_16bit(
            avg_volt,
            v_min_V=v_min,
            v_max_V=v_max,
            flag_underflow=(v_min < 0.0),
        )
        # Electronic RMS noise drops by 1/sqrt(N_frames) under hardware frame averaging
        raw_elec_rms = float(tmpl.metadata.get("electronic_noise_rms_nA", 0.0))
        eff_elec_rms = raw_elec_rms * math.sqrt(inv_f)
        meta = dict(tmpl.metadata)
        meta["electronic_noise_rms_nA"] = eff_elec_rms
        meta["total_input_hits"] = int(total_hits_by_det.get(key, int(np.sum(sum_digi_hits[key]))))
        meta["accepted_hits"] = int(np.sum(sum_digi_hits[key]))
        meta["frames_averaged"] = int(frames_done)

        merged_digis[key] = DetectorDigi(
            detector_id=tmpl.detector_id,
            segment_id=tmpl.segment_id,
            shape_xy=tmpl.shape_xy,
            n_hits=sum_digi_hits[key].copy(),
            signal_analog=avg_analog,
            filtered_voltage_V=avg_volt,
            adc_counts=adc_counts,
            saturated=saturated,
            dead_time_lost_hits=int(sum_dead_lost[key]),
            metadata=meta,
        )

    channels: dict[str, np.ndarray] = {}
    snr_by_channel: dict[str, float] = {}
    dqe_by_channel: dict[str, float] = {}

    for ch_name, sum_arr in sum_channels.items():
        avg_arr = sum_arr * inv_f
        channels[ch_name] = avg_arr
        snr_by_channel[ch_name] = compute_snr(avg_arr)
        if ch_name in merged_digis:
            dqe_by_channel[ch_name] = compute_dqe(merged_digis[ch_name])

    eff_scan = replace(scan_config_full, n_frames=int(frames_done))
    sem_img = SEMImage(
        channels=channels,
        pixel_size_nm=eff_scan.pixel_size_nm,
        dwell_time_ns=eff_scan.dwell_time_ns,
        scan_rate_MHz=eff_scan.scan_rate_MHz,
        frame_count=int(frames_done),
        snr_by_channel=snr_by_channel,
        dqe_by_channel=dqe_by_channel,
        metadata={
            "scan_pattern": eff_scan.pattern.value,
            "nx": eff_scan.nx,
            "ny": eff_scan.ny,
            "beam_current_pA": eff_scan.beam_current_pA,
            "frames_averaged": int(frames_done),
            **base_metadata,
        },
    )
    return merged_digis, sem_img


def run_chunked_pipeline(
    config: PipelineConfig,
    *,
    budget: VRAMBudgetConfig | None = None,
    on_frame_done: Callable[[FrameProgressRecord], None] | None = None,
) -> ChunkedPipelineOutput:
    """Execute ``config`` in VRAM-bounded sub-batches and merge all detector signals cleanly.

    Automatically falls back from ``cuda`` to ``cpu`` if a GPU JIT compilation error occurs,
    flushes GPU deferred deallocation pools after every sub-batch, and optionally checkpoints
    running accumulators to disk / Google Drive.
    """
    t0 = time.perf_counter()
    b_cfg = budget if budget is not None else VRAMBudgetConfig()

    if config.record_trajectories:
        # Trajectory mini-passes are tiny; delegate directly while keeping output contract uniform
        plan = plan_vram_batches(
            config.scan_config,
            beam_energy_eV=config.beam_energy_eV,
            backend=config.backend,
            has_dynamic_charging_or_acc=bool(config.charging_solver or config.acc_controller),
            budget=b_cfg,
        )
        out_direct = SimulationPipeline().run_all(config)
        flush_gpu_memory(plan.active_backend)
        sp_counts: dict[str, int] = {}
        for h in out_direct.detector_hits:
            sp_name = h.species.name if isinstance(h.species, ParticleSpecies) else str(h.species)
            sp_counts[sp_name] = sp_counts.get(sp_name, 0) + 1
        return ChunkedPipelineOutput(
            pipeline_output=out_direct,
            batch_plan=plan,
            progress_history=[],
            frame_snapshots={config.scan_config.n_frames: out_direct.sem_image},
            total_primaries_simulated=len(out_direct.beam_events),
            total_detector_hits=len(out_direct.detector_hits),
            species_hit_counts=sp_counts,
            peak_vram_used_gb=query_gpu_vram(plan.active_backend, b_cfg.vram_limit_gb).used_gb,
        )

    # Compile geometry BVH once up front so sub-batches share it with zero rebuild overhead
    raw_geo = config.geometry
    compiled_geo: Any
    if isinstance(raw_geo, GeoManager):
        compiled_geo = raw_geo.compile()
    elif isinstance(raw_geo, (CompiledGeometry, Navigator)):
        compiled_geo = raw_geo
    else:
        compiled_geo = raw_geo

    has_dyn = (config.charging_solver is not None) or (config.acc_controller is not None)
    eff_backend_req = config.backend
    plan = plan_vram_batches(
        config.scan_config,
        beam_energy_eV=config.beam_energy_eV,
        backend=eff_backend_req,
        has_dynamic_charging_or_acc=has_dyn,
        budget=b_cfg,
    )

    if b_cfg.verbose:
        oom_note = (
            " [WOULD OOM UNCHUNKED -> PROTECTED!]"
            if plan.would_oom_unchunked
            else " [VRAM-SAFE]"
        )
        print(
            f"  [VRAM Plan] Device={plan.device_name} | Free={plan.vram_free_gb:.2f}/{plan.vram_total_gb:.2f} GB "
            f"(Budget={plan.vram_working_budget_gb:.2f} GB) | Strategy={plan.strategy} | "
            f"Sub-batches={plan.total_subbatches} (max {plan.max_pe_per_subbatch:,} PE/batch, "
            f"est peak {plan.est_subbatch_peak_vram_gb:.3f} GB vs {plan.est_unchunked_peak_vram_gb:.3f} GB unchunked){oom_note}",
            flush=True,
        )

    sc_full = config.scan_config
    nx, ny = sc_full.nx, sc_full.ny
    px = sc_full.pixel_size_nm
    total_frames = sc_full.n_frames
    full_ox, full_oy = _resolve_explicit_origin_nm(sc_full, compiled_geo is not None)
    scan_1frame = replace(sc_full, n_frames=1, origin_nm=(full_ox, full_oy))
    t_single_frame_ns = BeamScanner(scan_1frame).total_scan_time_ns()

    # Persistent TransportEngine with record_vertices=False saves ~95% host RAM & reuses material tables
    engine = TransportEngine(seed=config.seed, record_vertices=False)
    pipeline = SimulationPipeline(geometry=compiled_geo, transport_engine=engine)

    # Generate a zero-hit template digitization once so detector metadata & ADC ranges are known
    template_digis, template_extra = pipeline.run_digi(
        [], config.detectors, scan_1frame, seed=config.seed
    )
    all_ch_names = list(template_digis.keys()) + [
        k for k in template_extra if k not in template_digis
    ]

    sum_channels: dict[str, np.ndarray] = {
        k: np.zeros((ny, nx), dtype=np.float64) for k in all_ch_names
    }
    sum_digi_hits: dict[str, np.ndarray] = {
        k: np.zeros((ny, nx), dtype=np.int64) for k in template_digis
    }
    sum_digi_analog: dict[str, np.ndarray] = {
        k: np.zeros((ny, nx), dtype=np.float64) for k in template_digis
    }
    sum_digi_voltage: dict[str, np.ndarray] = {
        k: np.zeros((ny, nx), dtype=np.float64) for k in template_digis
    }
    sum_dead_lost: dict[str, int] = {k: 0 for k in template_digis}
    total_hits_by_det: dict[str, int] = {k: 0 for k in template_digis}
    det_id_to_keys: dict[int, list[str]] = {}
    for k, d in template_digis.items():
        det_id_to_keys.setdefault(int(d.detector_id), []).append(k)

    species_counts: dict[str, int] = {}
    frames_completed = 0
    total_primaries = 0
    total_hits = 0

    ckpt_file = Path(b_cfg.checkpoint_path) if b_cfg.checkpoint_path is not None else None
    if ckpt_file is not None and b_cfg.resume_from_checkpoint and ckpt_file.exists():
        loaded = _load_accumulator_checkpoint(ckpt_file)
        if loaded["frames_completed"] <= total_frames:
            frames_completed = loaded["frames_completed"]
            total_primaries = loaded["total_primaries"]
            total_hits = loaded["total_hits"]
            sum_channels.update(loaded["sum_channels"])
            sum_digi_hits.update(loaded["sum_digi_hits"])
            sum_digi_analog.update(loaded["sum_digi_analog"])
            sum_digi_voltage.update(loaded["sum_digi_voltage"])
            sum_dead_lost.update(loaded["sum_dead_lost"])
            species_counts.update(loaded["species_counts"])
            if b_cfg.verbose:
                print(
                    f"  [Checkpoint] Resumed from {ckpt_file} at frame {frames_completed}/{total_frames}",
                    flush=True,
                )

    progress_history: list[FrameProgressRecord] = []
    frame_snapshots: dict[int, SEMImage] = {}
    snapshot_targets = set(b_cfg.snapshot_frames) | {total_frames}
    last_charging_state: dict[str, Any] | None = None
    last_sim_meta: dict[str, Any] = {}
    peak_vram_gb = query_gpu_vram(plan.active_backend, b_cfg.vram_limit_gb).used_gb
    active_run_backend = eff_backend_req
    subbatch_counter = 0

    def _run_sim_with_fallback(events_sub: list[Any], cfg_sub: PipelineConfig, sub_seed: int) -> SimResult:
        nonlocal active_run_backend, peak_vram_gb
        engine.seed = int(sub_seed)
        cfg_sub.backend = active_run_backend
        try:
            res = pipeline.run_sim(events_sub, cfg_sub)
        except Exception as exc:
            if active_run_backend != "cpu":
                if b_cfg.verbose:
                    print(
                        f"  [VRAM/Backend] '{active_run_backend}' raised {type(exc).__name__}: {exc}; "
                        "flushing GPU & falling back to 'cpu'.",
                        flush=True,
                    )
                flush_gpu_memory(active_run_backend)
                active_run_backend = "cpu"
                cfg_sub.backend = "cpu"
                res = pipeline.run_sim(events_sub, cfg_sub)
            else:
                raise
        v_now = query_gpu_vram(active_run_backend, b_cfg.vram_limit_gb)
        peak_vram_gb = max(peak_vram_gb, v_now.used_gb)
        return res

    def _ingest_single_frame_hits(frame_idx_1based: int, frame_hits: list[DetectorSimHit]) -> None:
        nonlocal total_hits
        total_hits += len(frame_hits)
        for h in frame_hits:
            sp_name = h.species.name if isinstance(h.species, ParticleSpecies) else str(h.species)
            species_counts[sp_name] = species_counts.get(sp_name, 0) + 1
            for k in det_id_to_keys.get(int(h.detector_id), ()):
                total_hits_by_det[k] += 1

        frame_seed = int(config.seed + frame_idx_1based * 7919)
        digis_f, extra_f = pipeline.run_digi(
            frame_hits, config.detectors, scan_1frame, seed=frame_seed
        )
        for k, d in digis_f.items():
            sum_digi_hits[k] += d.n_hits
            sum_digi_analog[k] += d.signal_analog
            sum_digi_voltage[k] += d.filtered_voltage_V
            sum_dead_lost[k] += int(d.dead_time_lost_hits)
            sum_channels[k] += d.filtered_voltage_V
        for k, arr in extra_f.items():
            if k not in sum_channels:
                sum_channels[k] = np.zeros((ny, nx), dtype=np.float64)
            sum_channels[k] += arr

        v_stat = query_gpu_vram(active_run_backend, b_cfg.vram_limit_gb)
        need_snap = frame_idx_1based in snapshot_targets
        inv_f = 1.0 / float(frame_idx_1based)
        cur_snrs = {k: compute_snr(sum_channels[k] * inv_f) for k in sum_channels}
        rec = FrameProgressRecord(
            frames_completed=frame_idx_1based,
            total_frames=total_frames,
            cumulative_primaries=total_primaries,
            cumulative_hits=total_hits,
            snr_by_channel=cur_snrs,
            vram_used_gb=round(v_stat.used_gb, 3),
            vram_free_gb=round(v_stat.free_gb, 3),
            elapsed_s=round(time.perf_counter() - t0, 2),
        )
        progress_history.append(rec)

        if need_snap:
            _, snap_img = _build_merged_sem_image(
                frames_done=frame_idx_1based,
                scan_config_full=sc_full,
                sum_channels=sum_channels,
                sum_digi_hits=sum_digi_hits,
                sum_digi_analog=sum_digi_analog,
                sum_digi_voltage=sum_digi_voltage,
                sum_dead_lost=sum_dead_lost,
                template_digis=template_digis,
                total_hits_by_det=total_hits_by_det,
                base_metadata={
                    "beam_energy_eV": config.beam_energy_eV,
                    "temperature_K": config.temperature_K,
                    **config.metadata,
                },
            )
            frame_snapshots[frame_idx_1based] = snap_img

        if (
            ckpt_file is not None
            and (frame_idx_1based % b_cfg.checkpoint_every_frames == 0 or frame_idx_1based == total_frames)
        ):
            _save_accumulator_checkpoint(
                ckpt_file,
                frames_completed=frame_idx_1based,
                total_primaries=total_primaries,
                total_hits=total_hits,
                sum_channels=sum_channels,
                sum_digi_hits=sum_digi_hits,
                sum_digi_analog=sum_digi_analog,
                sum_digi_voltage=sum_digi_voltage,
                sum_dead_lost=sum_dead_lost,
                species_counts=species_counts,
            )

        if on_frame_done is not None:
            on_frame_done(rec)

    t_gen_total = 0.0
    t_sim_total = 0.0
    t_digi_total = 0.0

    frame_cursor = frames_completed
    while frame_cursor < total_frames:
        if plan.strategy == "multi_frame_pack":
            k_cur = min(plan.frames_per_subbatch, total_frames - frame_cursor)
            sub_seed = int(config.seed + subbatch_counter * 10007 + frame_cursor * 131)
            sub_scan = replace(sc_full, n_frames=k_cur, origin_nm=(full_ox, full_oy), seed=sub_seed)
            cfg_sub = replace(
                config,
                geometry=compiled_geo,
                scan_config=sub_scan,
                seed=sub_seed,
                save_hits_path=None,
            )

            tg0 = time.perf_counter()
            events_sub = pipeline.run_gen(cfg_sub)
            # Map event_id -> local frame index [0, k_cur - 1] before global time shift
            ev_frame_map: dict[int, int] = {}
            time_offset_ns = float(frame_cursor) * t_single_frame_ns
            for ev in events_sub:
                f_local = (
                    min(k_cur - 1, max(0, int(ev.scan_time_ns // t_single_frame_ns)))
                    if t_single_frame_ns > 0.0
                    else 0
                )
                ev_frame_map[int(ev.event_id)] = f_local
                if time_offset_ns > 0.0:
                    ev.scan_time_ns += time_offset_ns
            t_gen_total += time.perf_counter() - tg0

            total_primaries += len(events_sub)
            ts0 = time.perf_counter()
            sim_sub = _run_sim_with_fallback(events_sub, cfg_sub, sub_seed)
            t_sim_total += time.perf_counter() - ts0

            if sim_sub.charging_state is not None:
                last_charging_state = sim_sub.charging_state
            last_sim_meta = dict(sim_sub.metadata)

            # Partition detector hits by local frame index
            hits_by_local_frame: list[list[DetectorSimHit]] = [[] for _ in range(k_cur)]
            for h in sim_sub.detector_hits:
                f_loc = ev_frame_map.get(int(h.event_id), 0)
                hits_by_local_frame[f_loc].append(h)

            # Immediately release tracks/events & flush GPU memory pool
            del sim_sub, events_sub, ev_frame_map
            flush_gpu_memory(active_run_backend)

            td0 = time.perf_counter()
            for m in range(k_cur):
                frame_cursor += 1
                _ingest_single_frame_hits(frame_cursor, hits_by_local_frame[m])
                hits_by_local_frame[m].clear()
            t_digi_total += time.perf_counter() - td0
            subbatch_counter += 1

        else:
            # Frame-by-frame with Y-row stripe tiling and/or Poisson sub-exposure splitting
            frame_hits_assembled: list[DetectorSimHit] = []
            next_hit_id_frame = 0
            next_event_id_frame = 0
            n_sub = plan.sub_exposures_per_stripe
            sub_cur_pA = sc_full.beam_current_pA / float(n_sub)

            for y0 in range(0, ny, plan.rows_per_stripe):
                y1 = min(ny, y0 + plan.rows_per_stripe)
                stripe_ny = y1 - y0
                stripe_origin = (full_ox, full_oy + float(y0) * px)
                stripe_time_offset_ns = (
                    float(frame_cursor) * t_single_frame_ns
                    + float(y0) * (float(nx) * sc_full.dwell_time_ns + sc_full.flyback_time_ns)
                )

                for s_idx in range(n_sub):
                    sub_seed = int(
                        config.seed
                        + subbatch_counter * 10007
                        + frame_cursor * 997
                        + y0 * 31
                        + s_idx
                    )
                    stripe_scan = replace(
                        sc_full,
                        ny=stripe_ny,
                        n_frames=1,
                        beam_current_pA=sub_cur_pA,
                        origin_nm=stripe_origin,
                        seed=sub_seed,
                    )
                    sub_beam_cfg = (
                        replace(config.beam_config, beam_current_pA=sub_cur_pA)
                        if config.beam_config is not None
                        and hasattr(config.beam_config, "beam_current_pA")
                        else config.beam_config
                    )
                    cfg_sub = replace(
                        config,
                        geometry=compiled_geo,
                        beam_config=sub_beam_cfg,
                        scan_config=stripe_scan,
                        seed=sub_seed,
                        save_hits_path=None,
                    )

                    tg0 = time.perf_counter()
                    events_sub = pipeline.run_gen(cfg_sub)
                    if stripe_time_offset_ns > 0.0:
                        for ev in events_sub:
                            ev.scan_time_ns += stripe_time_offset_ns
                    t_gen_total += time.perf_counter() - tg0

                    n_ev_sub = len(events_sub)
                    total_primaries += n_ev_sub

                    ts0 = time.perf_counter()
                    sim_sub = _run_sim_with_fallback(events_sub, cfg_sub, sub_seed)
                    t_sim_total += time.perf_counter() - ts0

                    if sim_sub.charging_state is not None:
                        last_charging_state = sim_sub.charging_state
                    last_sim_meta = dict(sim_sub.metadata)

                    for h in sim_sub.detector_hits:
                        frame_hits_assembled.append(
                            DetectorSimHit(
                                hit_id=next_hit_id_frame,
                                event_id=int(h.event_id) + next_event_id_frame,
                                track_id=int(h.track_id),
                                detector_id=int(h.detector_id),
                                segment_id=int(h.segment_id),
                                entry_pos_nm=h.entry_pos_nm,
                                entry_dir=h.entry_dir,
                                entry_energy_eV=float(h.entry_energy_eV),
                                deposited_energy_eV=float(h.deposited_energy_eV),
                                tof_ns=float(h.tof_ns),
                                pixel_ix=int(h.pixel_ix),
                                pixel_iy=int(h.pixel_iy) + y0,
                                species=h.species,
                                origin_volume_id=int(h.origin_volume_id),
                            )
                        )
                        next_hit_id_frame += 1
                    next_event_id_frame += n_ev_sub

                    del sim_sub, events_sub
                    flush_gpu_memory(active_run_backend)
                    subbatch_counter += 1

            frame_cursor += 1
            td0 = time.perf_counter()
            _ingest_single_frame_hits(frame_cursor, frame_hits_assembled)
            frame_hits_assembled.clear()
            t_digi_total += time.perf_counter() - td0

    t_reco0 = time.perf_counter()
    merged_digis, merged_sem_image = _build_merged_sem_image(
        frames_done=total_frames,
        scan_config_full=sc_full,
        sum_channels=sum_channels,
        sum_digi_hits=sum_digi_hits,
        sum_digi_analog=sum_digi_analog,
        sum_digi_voltage=sum_digi_voltage,
        sum_dead_lost=sum_dead_lost,
        template_digis=template_digis,
        total_hits_by_det=total_hits_by_det,
        base_metadata={
            "beam_energy_eV": config.beam_energy_eV,
            "temperature_K": config.temperature_K,
            "chunked_strategy": plan.strategy,
            "total_subbatches": plan.total_subbatches,
            "total_primaries_simulated": total_primaries,
            "total_detector_hits": total_hits,
            **config.metadata,
        },
    )
    t_reco_total = time.perf_counter() - t_reco0

    summary_sim_result = SimResult(
        tracks=[],
        vertices=[],
        detector_hits=[],
        charging_state=last_charging_state,
        metadata={
            **last_sim_meta,
            "chunked_accumulation": True,
            "strategy": plan.strategy,
            "total_subbatches": plan.total_subbatches,
            "n_events": total_primaries,
            "n_detector_hits_accumulated": total_hits,
            "species_hit_counts": dict(species_counts),
            "peak_vram_used_gb": round(peak_vram_gb, 3),
        },
    )

    pipe_out = PipelineOutput(
        beam_events=[],
        sim_result=summary_sim_result,
        detector_hits=[],
        digis=merged_digis,
        sem_image=merged_sem_image,
        stage_timings_s={
            "gen": t_gen_total,
            "sim": t_sim_total,
            "hit": 0.0,
            "digi": t_digi_total,
            "reco": t_reco_total,
        },
    )

    return ChunkedPipelineOutput(
        pipeline_output=pipe_out,
        batch_plan=plan,
        progress_history=progress_history,
        frame_snapshots=frame_snapshots,
        total_primaries_simulated=total_primaries,
        total_detector_hits=total_hits,
        species_hit_counts=species_counts,
        peak_vram_used_gb=round(peak_vram_gb, 3),
    )


__all__ = [
    "BatchPlan",
    "ChunkedPipelineOutput",
    "FrameProgressRecord",
    "VRAMBudgetConfig",
    "VRAMStatus",
    "estimate_cascade_multiplier",
    "flush_gpu_memory",
    "plan_vram_batches",
    "query_gpu_vram",
    "run_chunked_pipeline",
]
