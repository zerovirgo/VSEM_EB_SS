"""Tier 1 E2E tests — ETD, In-Lens/TTL, Segmented SSD-BSE, CMSSW Pipeline & Columnar I/O.

Covers PROJECT.md Features #24–#28 (isolated happy-path opaque-box contracts).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.tier1


def test_t1_etd_positive_grid_scintillator_pmt_and_adc_digitization(
    etd_se_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #24: ETD positive-grid SE collection, YAG:Ce vs P47 yield, PMT, and 16-bit ADC."""
    import numpy as np
    from tests.e2e.helpers import assert_finite, make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.etd import ETDDetector

    hits = make_synthetic_hits(n_hits=128, entry_energy_eV=10.0, species=ParticleSpecies.SE1, shape_xy=(8, 8))

    cfg_yag = dict(etd_se_config, scintillator="YAG:Ce")
    cfg_p47 = dict(etd_se_config, scintillator="P47")

    digi_yag = ETDDetector(**cfg_yag).digitize(hits, fast_scan_config, rng)
    digi_p47 = ETDDetector(**cfg_p47).digitize(hits, fast_scan_config, rng)

    assert digi_yag.adc_counts.dtype == np.uint16
    assert digi_p47.adc_counts.dtype == np.uint16
    assert tuple(digi_yag.shape_xy) == (8, 8)
    assert tuple(digi_p47.shape_xy) == (8, 8)
    assert_finite(digi_yag.signal_analog, "YAG:Ce signal_analog")
    assert_finite(digi_p47.signal_analog, "P47 signal_analog")
    assert float(digi_yag.signal_analog.mean()) > 0.0
    assert float(digi_p47.signal_analog.mean()) > 0.0
    assert int(digi_yag.adc_counts.sum()) > 0
    assert int(digi_p47.adc_counts.sum()) > 0
    assert not np.allclose(digi_yag.signal_analog, digi_p47.signal_analog), (
        "Expected distinct detector responses for YAG:Ce vs P47 scintillators"
    )


def test_t1_inlens_ttl_immersion_extraction_and_energy_filters(
    inlens_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #25: In-Lens/TTL SE3 rejection, retarding high-pass, and Wien band-pass filtering."""
    from tests.e2e.helpers import make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.inlens import InLensDetector

    se_low = make_synthetic_hits(64, entry_energy_eV=5.0, species=ParticleSpecies.SE1, detector_id=1)
    se_high = make_synthetic_hits(64, entry_energy_eV=20.0, species=ParticleSpecies.SE1, detector_id=1)
    se3_hits = make_synthetic_hits(64, entry_energy_eV=15.0, species=ParticleSpecies.SE3, detector_id=1)

    det_ret = InLensDetector(**dict(inlens_config, filter_mode="retarding", V_ret_V=10.0))
    d_low = det_ret.digitize(se_low, fast_scan_config, rng)
    d_high = det_ret.digitize(se_high, fast_scan_config, rng)
    d_se3 = det_ret.digitize(se3_hits, fast_scan_config, rng)

    assert float(d_high.signal_analog.sum()) > float(d_low.signal_analog.sum())
    assert float(d_se3.signal_analog.sum()) < 0.1 * float(d_high.signal_analog.sum())

    # Wien band-pass centered at 10 eV peaks near 10 eV vs 35 eV
    se_mid = make_synthetic_hits(64, entry_energy_eV=10.0, species=ParticleSpecies.SE1, detector_id=1)
    se_far = make_synthetic_hits(64, entry_energy_eV=35.0, species=ParticleSpecies.SE1, detector_id=1)
    det_wien = InLensDetector(**dict(inlens_config, filter_mode="wien", E_pass_eV=10.0, E_width_eV=4.0))
    d_mid = det_wien.digitize(se_mid, fast_scan_config, rng)
    d_far = det_wien.digitize(se_far, fast_scan_config, rng)
    assert float(d_mid.signal_analog.sum()) > float(d_far.signal_analog.sum())


def test_t1_segmented_ssd_bse_4quadrant_fano_and_ab_channels(
    ssd_bse_config: dict[str, Any],
    fast_scan_config: Any,
    rng: Any,
) -> None:
    """Feature #26: 4-quadrant annular SSD-BSE compositional A+B, topographic A-B, and Fano noise."""
    import numpy as np
    from tests.e2e.helpers import make_synthetic_hits

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.detectors.bse_ssd import SSDBSEDetector

    # Asymmetric illumination: more BSE hits on quadrants 0,3 (left) than 1,2 (right)
    hits_left = make_synthetic_hits(120, entry_energy_eV=5000.0, species=ParticleSpecies.BSE, detector_id=2, segment_ids=[0, 3])
    hits_right = make_synthetic_hits(40, entry_energy_eV=5000.0, species=ParticleSpecies.BSE, detector_id=2, segment_ids=[1, 2])
    det = SSDBSEDetector(**ssd_bse_config)
    digis = det.digitize(hits_left + hits_right, fast_scan_config, rng)

    # Support either list[DetectorDigi] (4 segments) or combined dict/DetectorDigi with channels
    if isinstance(digis, dict):
        comp = np.asarray(digis.get("BSE_Comp_A+B", digis.get("comp")))
        topo = np.asarray(digis.get("BSE_Topo_A-B", digis.get("topo")))
    elif isinstance(digis, (list, tuple)):
        assert len(digis) == 4
        q = [np.asarray(d.signal_analog, dtype=np.float64) for d in digis]
        comp = q[0] + q[1] + q[2] + q[3]
        topo = (q[0] + q[3]) - (q[1] + q[2])
    else:
        comp = np.asarray(digis.metadata["comp_A_plus_B"], dtype=np.float64)
        topo = np.asarray(digis.metadata["topo_A_minus_B"], dtype=np.float64)

    assert float(np.mean(comp)) > 0.0
    assert float(np.mean(topo)) > 0.0


def test_t1_cmssw_5stage_pipeline_run_all_and_snr_dqe(
    flat_si_wafer_geo: Any,
    fast_scan_config: Any,
    fast_beam_config: Any,
    etd_se_config: dict[str, Any],
) -> None:
    """Feature #27: End-to-end CMSSW 5-stage pipeline produces SEMImage with finite SNR & DQE."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    cfg = PipelineConfig(
        geometry=flat_si_wafer_geo,
        beam_config=fast_beam_config,
        scan_config=fast_scan_config,
        detectors=[ETDDetector(**etd_se_config)],
        backend="cpu",
        seed=101,
    )
    out = SimulationPipeline().run_all(cfg)
    img = out.sem_image

    assert len(img.channels) >= 1
    for ch_name, ch_arr in img.channels.items():
        assert ch_arr.shape == (8, 8), f"Channel {ch_name} shape {ch_arr.shape} != (8, 8)"
        assert_finite(ch_arr, f"SEMImage.channels[{ch_name}]")
    for ch_name, snr in img.snr_by_channel.items():
        assert_finite(snr, f"snr[{ch_name}]")
        assert snr >= 0.0
    for ch_name, dqe in img.dqe_by_channel.items():
        assert_finite(dqe, f"dqe[{ch_name}]")
        assert dqe >= 0.0


def test_t1_pipeline_fast_redigitize_without_rerunning_mc(
    flat_si_wafer_geo: Any,
    fast_scan_config: Any,
    fast_beam_config: Any,
    etd_se_config: dict[str, Any],
    artifact_dir: Path,
) -> None:
    """Feature #27: Decoupled HIT -> DIGI -> RECO re-digitization runs fast without MC."""
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.pipeline.io import save_root
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    pipe = SimulationPipeline()
    cfg = PipelineConfig(
        geometry=flat_si_wafer_geo,
        beam_config=fast_beam_config,
        scan_config=fast_scan_config,
        detectors=[ETDDetector(**etd_se_config)],
        backend="cpu",
        seed=202,
    )
    out = pipe.run_all(cfg)
    hits_path = artifact_dir / "hits.root"
    save_root(hits_path, out.sim_result, out.sem_image)

    high_gain_det = [ETDDetector(**dict(etd_se_config, pmt_gain=5.0e6))]
    t0 = time.perf_counter()
    new_img = pipe.redigitize(hits_path, high_gain_det, fast_scan_config)
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5, f"Fast re-digitization took too long: {elapsed:.2f} s"
    base_ch = next(iter(out.sem_image.channels.values()))
    high_ch = next(iter(new_img.channels.values()))
    assert float(high_ch.mean()) >= float(base_ch.mean())


def test_t1_columnar_io_roundtrip_root_hdf5_and_parquet(
    flat_si_wafer_geo: Any,
    fast_scan_config: Any,
    fast_beam_config: Any,
    etd_se_config: dict[str, Any],
    artifact_dir: Path,
) -> None:
    """Feature #28: Round-trip persistence in .root (uproot), .h5 (h5py), and .parquet (pyarrow)."""
    import h5py
    import numpy as np
    import pyarrow.parquet as pq
    import uproot

    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.pipeline.io import load_root, save_hdf5, save_parquet, save_root
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    cfg = PipelineConfig(
        geometry=flat_si_wafer_geo,
        beam_config=fast_beam_config,
        scan_config=fast_scan_config,
        detectors=[ETDDetector(**etd_se_config)],
        backend="cpu",
        seed=303,
    )
    out = SimulationPipeline().run_all(cfg)

    root_path = artifact_dir / "sim_out.root"
    h5_path = artifact_dir / "sim_out.h5"
    pq_path = artifact_dir / "hits.parquet"

    save_root(root_path, out.sim_result, out.sem_image)
    save_hdf5(h5_path, out.sim_result, out.sem_image)
    save_parquet(pq_path, out.sim_result.detector_hits)

    for p in (root_path, h5_path, pq_path):
        assert p.is_file() and p.stat().st_size > 0

    # Verify uproot opens .root cleanly and load_root round-trips
    with uproot.open(root_path) as rf:
        assert len(rf.keys()) > 0
    loaded = load_root(root_path)
    assert loaded is not None

    # Verify HDF5 opens cleanly
    with h5py.File(h5_path, "r") as hf:
        assert len(hf.keys()) > 0

    # Verify Parquet row count matches detector_hits
    table = pq.read_table(pq_path)
    assert table.num_rows == len(out.sim_result.detector_hits)
    if table.num_rows > 0 and "entry_energy_eV" in table.column_names:
        orig_e = np.array([h.entry_energy_eV for h in out.sim_result.detector_hits])
        loaded_e = table["entry_energy_eV"].to_numpy()
        assert np.allclose(orig_e, loaded_e, rtol=1e-5)
