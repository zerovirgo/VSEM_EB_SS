"""CMSSW-inspired 5-stage simulation pipeline, SEM imaging, and columnar I/O."""

from __future__ import annotations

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
    "DetectorSpec",
    "PipelineConfig",
    "PipelineOutput",
    "SimResult",
    "SimulationPipeline",
    "average_frames",
    "compute_dqe",
    "compute_snr",
    "load_hdf5",
    "load_hits",
    "load_parquet",
    "load_root",
    "normalize_lut",
    "reconstruct_sem_image",
    "save_hdf5",
    "save_parquet",
    "save_root",
]
