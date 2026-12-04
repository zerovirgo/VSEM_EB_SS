"""Compute backend detection and CPU/CUDA/CUDASIM/CuPy dispatch."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BackendInfo:
    """Snapshot of the selected compute backend and hardware capabilities."""

    active_backend: str  # "cpu" | "cuda" | "cudasim"
    cuda_available: bool  # True ONLY for real hardware CUDA GPU
    cudasim_enabled: bool  # True when NUMBA_ENABLE_CUDASIM == "1"
    cupy_available: bool  # True ONLY when cupy imports AND sees CUDA GPU
    numba_version: str  # numba.__version__ or "unavailable"
    device_name: str | None
    compute_capability: tuple[int, int] | None
    total_memory_bytes: int | None
    cpu_count: int


def is_cudasim_enabled() -> bool:
    """Return True if Numba CUDA simulator mode is enabled via NUMBA_ENABLE_CUDASIM=1."""
    return os.environ.get("NUMBA_ENABLE_CUDASIM", "0") == "1"


def is_cuda_available() -> bool:
    """Return True only when a physical NVIDIA CUDA GPU is accessible via Numba."""
    if is_cudasim_enabled():
        return False
    try:
        from numba import cuda

        return bool(cuda.is_available())
    except Exception:
        return False


def is_cupy_available() -> bool:
    """Return True only when CuPy imports cleanly and detects a CUDA GPU."""
    try:
        import cupy  # type: ignore[import-not-found]

        return bool(cupy.cuda.is_available())
    except Exception:
        return False


def select_backend(requested: str = "auto") -> str:
    """Resolve a requested backend ('auto', 'cpu', 'cuda', 'cudasim') to an active backend."""
    req = requested.strip().lower()
    if req == "auto":
        if is_cuda_available():
            return "cuda"
        if is_cudasim_enabled():
            return "cudasim"
        return "cpu"
    if req == "cpu":
        return "cpu"
    if req == "cuda":
        if is_cuda_available():
            return "cuda"
        if is_cudasim_enabled():
            return "cudasim"
        raise RuntimeError("CUDA backend requested, but no physical CUDA GPU is available.")
    if req == "cudasim":
        if is_cudasim_enabled():
            return "cudasim"
        raise RuntimeError(
            "CUDASIM backend requested, but NUMBA_ENABLE_CUDASIM is not set to '1'."
        )
    raise ValueError(
        f"Unknown backend: {requested!r}. Expected 'auto', 'cpu', 'cuda', or 'cudasim'."
    )


resolve_backend = select_backend
detect_backend = select_backend


def get_backend_info(requested: str = "auto") -> BackendInfo:
    """Inspect environment capabilities and return a BackendInfo descriptor."""
    active = select_backend(requested)
    cuda_ok = is_cuda_available()
    cudasim_ok = is_cudasim_enabled()
    cupy_ok = is_cupy_available()

    try:
        import numba

        numba_ver = str(numba.__version__)
    except Exception:
        numba_ver = "unavailable"

    device_name: str | None = None
    compute_capability: tuple[int, int] | None = None
    total_memory_bytes: int | None = None

    if active == "cuda" and cuda_ok:
        try:
            from numba import cuda

            dev = cuda.get_current_device()
            raw_name = getattr(dev, "name", None)
            if isinstance(raw_name, bytes):
                device_name = raw_name.decode("utf-8", errors="replace")
            elif raw_name is not None:
                device_name = str(raw_name)
            cc = getattr(dev, "compute_capability", None)
            if cc is not None and len(cc) == 2:
                compute_capability = (int(cc[0]), int(cc[1]))
            try:
                ctx = cuda.current_context()
                _, total_mem = ctx.get_memory_info()
                total_memory_bytes = int(total_mem)
            except Exception:
                total_memory_bytes = None
        except Exception:
            device_name = None
    elif active == "cudasim":
        device_name = "CUDASIM"

    return BackendInfo(
        active_backend=active,
        cuda_available=cuda_ok,
        cudasim_enabled=cudasim_ok,
        cupy_available=cupy_ok,
        numba_version=numba_ver,
        device_name=device_name,
        compute_capability=compute_capability,
        total_memory_bytes=total_memory_bytes,
        cpu_count=os.cpu_count() or 1,
    )


get_device_info = get_backend_info


def get_array_module(backend: str = "auto") -> Any:
    """Return CuPy when running on physical CUDA with CuPy installed, else NumPy."""
    if select_backend(backend) == "cuda" and is_cupy_available():
        import cupy  # type: ignore[import-not-found]

        return cupy
    return np


def to_numpy(arr: Any) -> np.ndarray:
    """Convert a NumPy or CuPy array-like object to a host NumPy ndarray."""
    if hasattr(arr, "get") and callable(arr.get):
        return np.asarray(arr.get())
    return np.asarray(arr)


__all__ = [
    "BackendInfo",
    "detect_backend",
    "get_array_module",
    "get_backend_info",
    "get_device_info",
    "is_cuda_available",
    "is_cudasim_enabled",
    "is_cupy_available",
    "resolve_backend",
    "select_backend",
    "to_numpy",
]
