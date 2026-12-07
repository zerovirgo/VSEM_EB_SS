"""Pytest configuration and shared opaque-box fixtures for VSEM_EB_SS E2E tests.

All ``vsem_eb_ss`` and third-party scientific imports are deferred inside
fixtures and test functions so ``pytest tests/e2e --collect-only`` succeeds
cleanly in any Python environment without triggering premature import errors.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

# Force headless Matplotlib rendering on CI / VM environments without $DISPLAY.
os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E tier and hardware markers."""
    markers = [
        "tier1: Feature coverage — isolated happy-path tests across all 30 features",
        "tier2: Boundary, corner, numerical stability, and negative input tests",
        "tier3: Cross-feature pairwise interaction tests",
        "tier4: End-to-end real-world semiconductor SEM/EBI application scenarios",
        "gpu_optional: Tests validating native CUDA acceleration when a GPU is present",
    ]
    for marker in markers:
        config.addinivalue_line("markers", marker)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the VSEM_EB_SS repository root."""
    root = Path(__file__).resolve().parents[2]
    assert (root / "PROJECT.md").is_file(), f"Expected PROJECT.md in {root}"
    return root


@pytest.fixture(scope="function")
def rng() -> Any:
    """Deterministic NumPy Generator for reproducible MC and digitization tests."""
    import numpy as np

    return np.random.default_rng(20261129)


@pytest.fixture(scope="function")
def artifact_dir(tmp_path: Path) -> Path:
    """Isolated temporary directory for E2E output artifacts (.root, .h5, .html, etc.)."""
    out = tmp_path / "e2e_artifacts"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(scope="session")
def jit_warmup_once() -> bool:
    """Optional session-level warmup helper to amortize Numba @njit compilation."""
    from tests.e2e.helpers import build_flat_wafer_geometry, make_primary_events

    from vsem_eb_ss.transport.engine import TransportEngine

    geo = build_flat_wafer_geometry(substrate_material="Si", width_nm=100.0, thickness_nm=50.0)
    events = make_primary_events(n_events=4, energy_eV=1000.0, pos_nm=(0.0, 0.0, 20.0))
    engine = TransportEngine()
    engine.run(geo, events, backend="cpu")
    return True


@pytest.fixture(scope="function")
def flat_si_wafer_geo() -> Any:
    """Compact 200x200x100 nm flat Si wafer inside a 600 nm vacuum world with upper detector."""
    from tests.e2e.helpers import build_flat_wafer_geometry

    return build_flat_wafer_geometry(
        substrate_material="Si",
        width_nm=200.0,
        thickness_nm=100.0,
        world_size_nm=600.0,
        include_upper_detector=True,
    )


@pytest.fixture(scope="function")
def sio2_on_si_geo() -> Any:
    """50 nm SiO2 dielectric film on 100 nm grounded Si substrate."""
    from tests.e2e.helpers import build_layered_wafer_geometry

    return build_layered_wafer_geometry(
        layers=[("Si", 100.0), ("SiO2", 50.0)],
        width_nm=200.0,
        world_size_nm=600.0,
        include_upper_detector=True,
    )


@pytest.fixture(scope="function")
def chamber_polepiece_etd_geo() -> Any:
    """Compact physical Al chamber, pole piece, Au/Si wafer, and off-axis ETD volume."""
    from tests.e2e.helpers import build_chamber_with_specimen

    return build_chamber_with_specimen(specimen_material="Au")


@pytest.fixture(scope="function")
def fast_scan_config() -> Any:
    """Compact 8x8 px raster scan configuration (2.0 nm/px, 50 ns dwell = 20 MHz)."""
    from tests.e2e.helpers import make_scan_config

    return make_scan_config(
        nx=8,
        ny=8,
        pixel_size_nm=2.0,
        pattern="RASTER",
        dwell_time_ns=50.0,
        frame_count=1,
    )


@pytest.fixture(scope="function")
def fast_beam_config() -> Any:
    """Standard low-kV semiconductor SEM beam configuration (1 keV, 25 pA)."""
    from tests.e2e.helpers import make_beam_config

    return make_beam_config(
        energy_eV=1000.0,
        beam_current_pA=25.0,
        tilt_deg=0.0,
        working_distance_mm=5.0,
    )


@pytest.fixture(scope="function")
def etd_se_config() -> dict[str, Any]:
    """Positive-grid SE-mode Everhart-Thornley detector configuration."""
    return {
        "detector_id": 0,
        "V_grid_V": 300.0,
        "V_scint_V": 10000.0,
        "E_dead_eV": 1500.0,
        "scintillator": "YAG:Ce",
        "pmt_gain": 1.0e6,
        "bandwidth_MHz": 20.0,
        "adc_bits": 16,
    }


@pytest.fixture(scope="function")
def inlens_config() -> dict[str, Any]:
    """In-Lens / TTL SE detector configuration with retarding high-pass grid."""
    return {
        "detector_id": 1,
        "V_ret_V": 5.0,
        "extraction_mode": "immersion",
        "filter_mode": "retarding",
        "adc_bits": 16,
    }


@pytest.fixture(scope="function")
def ssd_bse_config() -> dict[str, Any]:
    """4-quadrant annular solid-state Si PIN BSE detector configuration."""
    return {
        "detector_id": 2,
        "n_segments": 4,
        "E_th_eV": 1500.0,
        "eh_energy_eV": 3.6,
        "fano_factor": 0.115,
        "bandwidth_MHz": 5.0,
        "adc_bits": 16,
    }
