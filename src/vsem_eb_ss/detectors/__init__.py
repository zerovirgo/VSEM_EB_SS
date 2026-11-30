"""High-fidelity physical SEM/EBI detector models for VSEM_EB_SS."""

from __future__ import annotations

from vsem_eb_ss.detectors.base import (
    DetectorBase,
    SensitiveDetector,
    apply_dead_time,
    apply_rc_bandwidth_filter,
    filter_hits,
    pixel_scan_order,
    quantize_adc_16bit,
)
from vsem_eb_ss.detectors.bse_ssd import (
    SI_EH_PAIR_ENERGY_EV,
    SI_FANO_FACTOR,
    BSESSDConfig,
    SegmentedBSEDetector,
    SSDBSEDetector,
    si_dead_layer_threshold_eV,
)
from vsem_eb_ss.detectors.etd import (
    SCINTILLATOR_DB,
    ETDConfig,
    ETDDetector,
    EverhartThornleyDetector,
    al_dead_layer_threshold_eV,
)
from vsem_eb_ss.detectors.inlens import (
    InLensConfig,
    InLensDetector,
    wien_fields_to_center_energy_eV,
)

__all__ = [
    "BSESSDConfig",
    "DetectorBase",
    "ETDConfig",
    "ETDDetector",
    "EverhartThornleyDetector",
    "InLensConfig",
    "InLensDetector",
    "SCINTILLATOR_DB",
    "SI_EH_PAIR_ENERGY_EV",
    "SI_FANO_FACTOR",
    "SSDBSEDetector",
    "SegmentedBSEDetector",
    "SensitiveDetector",
    "al_dead_layer_threshold_eV",
    "apply_dead_time",
    "apply_rc_bandwidth_filter",
    "filter_hits",
    "pixel_scan_order",
    "quantize_adc_16bit",
    "si_dead_layer_threshold_eV",
    "wien_fields_to_center_energy_eV",
]
