"""Core physical constants, compute backend selection, and CMSSW-inspired schemas."""

from __future__ import annotations

from vsem_eb_ss.core import constants
from vsem_eb_ss.core.backend import (
    BackendInfo,
    get_array_module,
    get_backend_info,
    is_cuda_available,
    is_cudasim_enabled,
    is_cupy_available,
    resolve_backend,
    select_backend,
    to_numpy,
)
from vsem_eb_ss.core.schema import (
    SCHEMA_VERSION,
    BeamEvent,
    DetectorDigi,
    DetectorSimHit,
    ParticleSpecies,
    ProcessType,
    ScanConfig,
    ScanPattern,
    SEMImage,
    SimTrack,
    SimVertex,
    TrackFlag,
)

__all__ = [
    "constants",
    "BackendInfo",
    "get_array_module",
    "get_backend_info",
    "is_cuda_available",
    "is_cudasim_enabled",
    "is_cupy_available",
    "resolve_backend",
    "select_backend",
    "to_numpy",
    "SCHEMA_VERSION",
    "ParticleSpecies",
    "ProcessType",
    "TrackFlag",
    "ScanPattern",
    "ScanConfig",
    "BeamEvent",
    "SimTrack",
    "SimVertex",
    "DetectorSimHit",
    "DetectorDigi",
    "SEMImage",
]
