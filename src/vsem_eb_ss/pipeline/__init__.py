"""CMSSW-inspired 5-stage simulation pipeline, SEM imaging, and columnar I/O."""

from __future__ import annotations

from vsem_eb_ss.pipeline.chunked import (
    BatchPlan,
    ChunkedPipelineOutput,
    FrameProgressRecord,
    VRAMBudgetConfig,
    VRAMStatus,
    estimate_cascade_multiplier,
    flush_gpu_memory,
    plan_vram_batches,
    query_gpu_vram,
    run_chunked_pipeline,
)
from vsem_eb_ss.pipeline.imaging import (
    average_frames,
    compute_dqe,
    compute_snr,
    normalize_lut,
    reconstruct_sem_image,
)
from vsem_eb_ss.pipeline.io import (
    SimResult,
    load_hdf5,
    load_hits,
    load_parquet,
    load_root,
    save_hdf5,
    save_parquet,
    save_root,
)
from vsem_eb_ss.pipeline.runner import (
    DetectorSpec,
    PipelineConfig,
    PipelineOutput,
    SimulationPipeline,
)

__all__ = [
    "BatchPlan",
    "ChunkedPipelineOutput",
    "DetectorSpec",
    "FrameProgressRecord",
    "PipelineConfig",
    "PipelineOutput",
    "SimResult",
    "SimulationPipeline",
    "VRAMBudgetConfig",
    "VRAMStatus",
    "average_frames",
    "compute_dqe",
    "compute_snr",
    "estimate_cascade_multiplier",
    "flush_gpu_memory",
    "load_hdf5",
    "load_hits",
    "load_parquet",
    "load_root",
    "normalize_lut",
    "plan_vram_batches",
    "query_gpu_vram",
    "reconstruct_sem_image",
    "run_chunked_pipeline",
    "save_hdf5",
    "save_parquet",
    "save_root",
]
