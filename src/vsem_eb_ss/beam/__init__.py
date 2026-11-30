"""Aberrated 3D beam optics, scan patterns, and primary BeamEvent generation."""

from vsem_eb_ss.beam.optics import (
    FWHM_TO_SIGMA,
    MAX_BEAM_ENERGY_EV,
    MIN_BEAM_ENERGY_EV,
    BeamConfig,
    BeamOptics,
    PSFBreakdown,
)
from vsem_eb_ss.beam.scanner import (
    RECOMMENDED_PIXEL_SIZE_MAX_NM,
    RECOMMENDED_PIXEL_SIZE_MIN_NM,
    BeamEvent,
    BeamScanner,
    ScanConfig,
    ScanGenerator,
    ScanPattern,
    generate_beam_events,
    make_scan_config,
    pixel_scan_order,
)

__all__ = [
    "BeamConfig",
    "BeamEvent",
    "BeamOptics",
    "BeamScanner",
    "FWHM_TO_SIGMA",
    "MAX_BEAM_ENERGY_EV",
    "MIN_BEAM_ENERGY_EV",
    "PSFBreakdown",
    "RECOMMENDED_PIXEL_SIZE_MAX_NM",
    "RECOMMENDED_PIXEL_SIZE_MIN_NM",
    "ScanConfig",
    "ScanGenerator",
    "ScanPattern",
    "generate_beam_events",
    "make_scan_config",
    "pixel_scan_order",
]
