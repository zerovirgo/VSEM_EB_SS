"""Tier 2 E2E tests — Detector Digitization & Pipeline Boundary / Negative Cases.

Covers ETD Al dead-layer cutoff, negative ETD grid SE repulsion, fast-scan RC
bandwidth streaking, 16-bit ADC saturation clamping, SSD-BSE dead-layer cutoff,
flat-wafer A-B zero-mean symmetry, and invalid detector/IO configs.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytestmark = pytest.mark.tier2


def test_t2_etd_al_dead_layer_cutoff_zero_photons(
    etd_se_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #24: Sub-dead-layer energy (V_scint=0, E < E_dead) yields zero scintillation signal."""
    from tests.e2e.helpers import make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.etd import ETDDetector

    cfg = dict(etd_se_config, V_scint_V=0.0, E_dead_eV=1500.0, dark_current_nA=0.0, thermal_noise_enabled=False)
    hits = make_synthetic_hits(50, entry_energy_eV=500.0, species=ParticleSpecies.SE1, shape_xy=(8, 8))
    digi = ETDDetector(**cfg).digitize(hits, fast_scan_config, rng)

    assert float(digi.signal_analog.min()) >= 0.0
    assert float(digi.signal_analog.max()) == pytest.approx(0.0, abs=1e-9)


def test_t2_etd_negative_grid_bias_repels_se_passes_bse(
    etd_se_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #24: ETD at V_grid = -50 V repels 10 eV SEs while collecting 5 keV BSEs."""
    from tests.e2e.helpers import make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.etd import ETDDetector

    cfg = dict(etd_se_config, V_grid_V=-50.0, dark_current_nA=0.0, thermal_noise_enabled=False)
    det = ETDDetector(**cfg)

    se_hits = make_synthetic_hits(100, entry_energy_eV=10.0, species=ParticleSpecies.SE1, shape_xy=(8, 8))
    bse_hits = make_synthetic_hits(100, entry_energy_eV=5000.0, species=ParticleSpecies.BSE, shape_xy=(8, 8))

    digi_se = det.digitize(se_hits, fast_scan_config, rng)
    digi_bse = det.digitize(bse_hits, fast_scan_config, rng)

    assert float(digi_se.signal_analog.sum()) == pytest.approx(0.0, abs=1e-6)
    assert float(digi_bse.signal_analog.sum()) > 0.0


def test_t2_high_scan_rate_rc_bandwidth_streaking_tail(
    etd_se_config: dict[str, Any],
    rng: Any,
) -> None:
    """Features #24, #26: Fast 20 ns dwell produces stronger RC streaking tail than slow 2000 ns dwell."""
    from tests.e2e.helpers import (
        make_scan_config,
        make_synthetic_hits,
        measure_fast_axis_tail_ratio,
    )

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.etd import ETDDetector

    # Impulse along column ix = 2 across all 4 rows of a 16x4 scan
    hits = []
    for iy in range(4):
        hits.extend(
            make_synthetic_hits(
                20,
                entry_energy_eV=15.0,
                species=ParticleSpecies.SE1,
                shape_xy=(16, 4),
                fixed_pixel=(2, iy),
            )
        )

    det = ETDDetector(**dict(etd_se_config, scintillator="YAG:Ce", bandwidth_MHz=2.0, thermal_noise_enabled=False))
    scan_fast = make_scan_config(nx=16, ny=4, pixel_size_nm=5.0, dwell_time_ns=20.0)
    scan_slow = make_scan_config(nx=16, ny=4, pixel_size_nm=5.0, dwell_time_ns=2000.0)

    digi_fast = det.digitize(hits, scan_fast, rng)
    digi_slow = det.digitize(hits, scan_slow, rng)

    tail_fast = measure_fast_axis_tail_ratio(digi_fast.filtered_voltage_V, step_col=2)
    tail_slow = measure_fast_axis_tail_ratio(digi_slow.filtered_voltage_V, step_col=2)
    assert tail_fast > tail_slow, f"Expected fast-scan tail ({tail_fast:.3f}) > slow-scan tail ({tail_slow:.3f})"


def test_t2_adc_saturation_flag_and_uint16_clamping(
    etd_se_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #24: Extreme hit burst clamps uint16 ADC at 65535 without wraparound and sets saturated=True."""
    from tests.e2e.helpers import make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.etd import ETDDetector

    hits = make_synthetic_hits(
        5000,
        entry_energy_eV=20.0,
        species=ParticleSpecies.SE1,
        shape_xy=(8, 8),
        fixed_pixel=(3, 4),
    )
    det = ETDDetector(**dict(etd_se_config, pmt_gain=1.0e8, adc_bits=16))
    digi = det.digitize(hits, fast_scan_config, rng)

    assert int(digi.adc_counts[4, 3]) == 65535
    assert bool(digi.saturated[4, 3]) is True
    assert bool(digi.saturated[0, 0]) is False


def test_t2_ssd_bse_low_kv_dead_layer_cutoff(
    ssd_bse_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #26: Low-kV BSE hits below SSD dead-layer threshold E_th=1500 eV yield zero e-h pairs."""
    import numpy as np
    from tests.e2e.helpers import make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.bse_ssd import SSDBSEDetector

    cfg = dict(ssd_bse_config, E_th_eV=1500.0, dark_current_nA=0.0, thermal_noise_enabled=False)
    hits = make_synthetic_hits(100, entry_energy_eV=800.0, species=ParticleSpecies.BSE, detector_id=2, segment_ids=[0, 1, 2, 3])
    digis = SSDBSEDetector(**cfg).digitize(hits, fast_scan_config, rng)

    if isinstance(digis, (list, tuple)):
        for d in digis:
            assert float(np.max(np.abs(d.signal_analog))) == pytest.approx(0.0, abs=1e-9)
    elif isinstance(digis, dict):
        for arr in digis.values():
            assert float(np.max(np.abs(arr))) == pytest.approx(0.0, abs=1e-9)
    else:
        assert float(np.max(np.abs(digis.signal_analog))) == pytest.approx(0.0, abs=1e-9)


def test_t2_ssd_bse_flat_wafer_a_minus_b_zero_mean_symmetry(
    ssd_bse_config: dict[str, Any],
    rng: Any,
) -> None:
    """Feature #26: Symmetric 4-quadrant BSE illumination yields statistically zero-mean A-B topo signal."""
    import numpy as np
    from tests.e2e.helpers import make_scan_config, make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.bse_ssd import SSDBSEDetector

    scan_16 = make_scan_config(nx=16, ny=16, pixel_size_nm=5.0, dwell_time_ns=100.0)
    # Place equal hits on all 4 segments for every pixel
    hits = []
    for seg in (0, 1, 2, 3):
        hits.extend(
            make_synthetic_hits(256, entry_energy_eV=5000.0, species=ParticleSpecies.BSE, detector_id=2, segment_ids=[seg], shape_xy=(16, 16))
        )

    digis = SSDBSEDetector(**ssd_bse_config).digitize(hits, scan_16, rng)
    if isinstance(digis, (list, tuple)):
        q = [np.asarray(d.signal_analog, dtype=np.float64) for d in digis]
        comp = q[0] + q[1] + q[2] + q[3]
        topo = (q[0] + q[3]) - (q[1] + q[2])
    elif isinstance(digis, dict):
        comp = np.asarray(digis.get("BSE_Comp_A+B", digis.get("comp")), dtype=np.float64)
        topo = np.asarray(digis.get("BSE_Topo_A-B", digis.get("topo")), dtype=np.float64)
    else:
        comp = np.asarray(digis.metadata["comp_A_plus_B"], dtype=np.float64)
        topo = np.asarray(digis.metadata["topo_A_minus_B"], dtype=np.float64)

    assert float(np.mean(comp)) > 0.0
    stderr = float(np.std(topo)) / math.sqrt(topo.size) + 1e-9
    assert abs(float(np.mean(topo))) < 3.5 * stderr


def test_t2_invalid_detector_configs_rejected(etd_se_config: dict[str, Any]) -> None:
    """Features #24–#28: Out-of-range grid bias, negative gain/BW, bad ADC bits, unwritable I/O rejected."""
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.pipeline.io import save_root

    with pytest.raises(ValueError):
        ETDDetector(**dict(etd_se_config, V_grid_V=-500.0))
    with pytest.raises(ValueError):
        ETDDetector(**dict(etd_se_config, V_grid_V=+5000.0))
    with pytest.raises(ValueError):
        ETDDetector(**dict(etd_se_config, pmt_gain=-10.0))
    with pytest.raises(ValueError):
        ETDDetector(**dict(etd_se_config, bandwidth_MHz=-1.0))
    with pytest.raises(ValueError):
        ETDDetector(**dict(etd_se_config, adc_bits=0))

    with pytest.raises((OSError, IOError, ValueError)):
        save_root("/nonexistent_root_dir_xyz/forbidden/out.root", None, None)
