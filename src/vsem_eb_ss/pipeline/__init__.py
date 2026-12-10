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
from vsem_eb_ss.pipeline.life_history import (
    LifeHistoryDataset,
    SingleElectronImageAccumulator,
    export_lifehistory_raw_bundle,
    extract_full_life_history,
    load_lifehistory_raw_bundle,
    write_bytes_inplace_preserve_drive_id,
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
    "LifeHistoryDataset",
    "PipelineConfig",
    "PipelineOutput",
    "SimResult",
    "SimulationPipeline",
    "SingleElectronImageAccumulator",
    "VRAMBudgetConfig",
    "VRAMStatus",
    "average_frames",
    "compute_dqe",
    "compute_snr",
    "estimate_cascade_multiplier",
    "export_lifehistory_raw_bundle",
    "extract_full_life_history",
    "flush_gpu_memory",
    "load_hdf5",
    "load_hits",
    "load_lifehistory_raw_bundle",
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
    "write_bytes_inplace_preserve_drive_id",
]
