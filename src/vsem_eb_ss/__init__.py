"""VSEM_EB_SS: GPU-accelerated 3D SEM & E-Beam Inspection semiconductor simulator."""

from __future__ import annotations

from vsem_eb_ss.core.backend import (
    BackendInfo,
    detect_backend,
    get_backend_info,
    get_device_info,
    select_backend,
)
from vsem_eb_ss.core.schema import SCHEMA_VERSION

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "BackendInfo",
    "detect_backend",
    "get_backend_info",
    "get_device_info",
    "select_backend",
]
