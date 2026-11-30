"""Comprehensive unit tests for Milestone M5 (detectors & CMSSW 5-stage pipeline)."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import uproot

from vsem_eb_ss.core.constants import V_PER_NM_TO_V_M, energy_to_speed_nm_ns
from vsem_eb_ss.core.schema import (
    BeamEvent,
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
from vsem_eb_ss.detectors import (
    BSESSDConfig,
    DetectorBase,
    ETDConfig,
    EverhartThornleyDetector,
    InLensConfig,
    InLensDetector,
    SegmentedBSEDetector,
    SensitiveDetector,
    apply_dead_time,
    apply_rc_bandwidth_filter,
    filter_hits,
    pixel_scan_order,
    quantize_adc_16bit,
    wien_fields_to_center_energy_eV,
)
from vsem_eb_ss.pipeline import (
    PipelineConfig,
    SimResult,
    SimulationPipeline,
    average_frames,
    compute_dqe,
    compute_snr,
    load_hdf5,
    load_hits,
    load_parquet,
    load_root,
    normalize_lut,
    reconstruct_sem_image,
    save_hdf5,
    save_parquet,
    save_root,
)


def _make_hit(
    hit_id: int = 0,
    detector_id: int = 0,
    segment_id: int = 0,
    energy_eV: float = 5.0,
    deposited_eV: float | None = None,
    tof_ns: float = 1.0,
    ix: int = 0,
    iy: int = 0,
    species: ParticleSpecies = ParticleSpecies.SE1,
    origin_volume_id: int = 1,
) -> DetectorSimHit:
    return DetectorSimHit(
        hit_id=hit_id,
        event_id=hit_id,
        track_id=hit_id + 1,
        detector_id=detector_id,
        segment_id=segment_id,
        entry_pos_nm=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        entry_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        entry_energy_eV=energy_eV,
        deposited_energy_eV=energy_eV if deposited_eV is None else deposited_eV,
        tof_ns=tof_ns,
        pixel_ix=ix,
        pixel_iy=iy,
        species=species,
        origin_volume_id=origin_volume_id,
    )


# ===========================================================================
# 1. detectors/base.py
# ===========================================================================


class TestDetectorBasePrimitives:
    def test_sensitive_detector_alias(self) -> None:
        assert SensitiveDetector is DetectorBase

    def test_filter_hits_criteria(self) -> None:
        hits = [
            _make_hit(0, detector_id=0, segment_id=0, species=ParticleSpecies.SE1),
            _make_hit(1, detector_id=1, segment_id=0, species=ParticleSpecies.SE3),
            _make_hit(2, detector_id=2, segment_id=3, species=ParticleSpecies.BSE),
            _make_hit(3, detector_id=2, segment_id=1, species=ParticleSpecies.BSE),
        ]
        assert len(filter_hits(hits, detector_id=2)) == 2
        assert [h.hit_id for h in filter_hits(hits, detector_id=2, segment_id=3)] == [2]
        assert [h.hit_id for h in filter_hits(hits, excluded_species=[ParticleSpecies.SE3])] == [0, 2, 3]
        assert [h.hit_id for h in filter_hits(hits, allowed_species=[ParticleSpecies.BSE])] == [2, 3]

    @pytest.mark.parametrize("pattern", list(ScanPattern))
    def test_pixel_scan_order_bijection(self, pattern: ScanPattern) -> None:
        sc = ScanConfig(nx=5, ny=4, pixel_size_nm=2.0, dwell_time_ns=20.0, pattern=pattern, seed=7)
        order = pixel_scan_order(sc)
        assert order.shape == (20, 2)
        visited = {(int(ix), int(iy)) for ix, iy in order}
        assert len(visited) == 20
        assert visited == {(ix, iy) for ix in range(5) for iy in range(4)}

    def test_serpentine_reverses_odd_rows(self) -> None:
        sc = ScanConfig(nx=4, ny=2, pixel_size_nm=1.0, dwell_time_ns=10.0, pattern=ScanPattern.SERPENTINE)
        order = pixel_scan_order(sc)
        assert list(order[:4, 0]) == [0, 1, 2, 3]
        assert list(order[4:, 0]) == [3, 2, 1, 0]

    def test_rc_bandwidth_filter_exact_decay_and_flyback(self) -> None:
        sc = ScanConfig(nx=6, ny=2, pixel_size_nm=1.0, dwell_time_ns=10.0, pattern=ScanPattern.RASTER)
        sig = np.zeros((2, 6), dtype=np.float64)
        sig[0, 0] = 1.0
        tau = 20.0
        out = apply_rc_bandwidth_filter(sig, sc, tau_rc_ns=tau)
        alpha = math.exp(-10.0 / tau)
        assert math.isclose(out[0, 0], 1.0 - alpha, rel_tol=1e-12)
        assert math.isclose(out[0, 1], alpha * (1.0 - alpha), rel_tol=1e-12)
        assert math.isclose(out[0, 2], (alpha**2) * (1.0 - alpha), rel_tol=1e-12)

        # With flyback, row 1 start decays faster than without flyback
        sc_fb = ScanConfig(nx=6, ny=2, pixel_size_nm=1.0, dwell_time_ns=10.0, flyback_time_ns=100.0)
        out_fb = apply_rc_bandwidth_filter(sig, sc_fb, tau_rc_ns=tau)
        assert out_fb[1, 0] < out[1, 0] * 0.02

        # Zero tau returns exact copy
        assert np.array_equal(apply_rc_bandwidth_filter(sig, sc, tau_rc_ns=0.0), sig)

    def test_dead_time_non_paralyzable_vs_paralyzable(self) -> None:
        # Arrivals at t = 0, 5, 10, 15, 25 ns with dead_time = 10 ns
        hits = [_make_hit(i, tof_ns=t) for i, t in enumerate([0.0, 5.0, 10.0, 15.0, 25.0])]

        # Non-paralyzable: accepts 0 (busy->10), rejects 5, accepts 10 (busy->20), rejects 15, accepts 25
        acc_np, lost_np = apply_dead_time(hits, dead_time_ns=10.0, mode="non_paralyzable")
        assert [h.hit_id for h in acc_np] == [0, 2, 4]
        assert lost_np == 2

        # Paralyzable: accepts 0 (busy->10), 5 extends->15, 10 extends->20, 15 extends->25, accepts 25
        acc_p, lost_p = apply_dead_time(hits, dead_time_ns=10.0, mode="paralyzable")
        assert [h.hit_id for h in acc_p] == [0, 4]
        assert lost_p == 3

    def test_quantize_adc_16bit_and_saturation(self) -> None:
        v = np.array([-0.5, 0.0, 5.0, 10.0, 12.5], dtype=np.float64)
        counts, sat = quantize_adc_16bit(v, v_min_V=0.0, v_max_V=10.0)
        assert counts.dtype == np.uint16
        assert sat.dtype == np.bool_
        assert list(counts) == [0, 0, 32768, 65535, 65535]
        assert list(sat) == [True, False, False, True, True]


# ===========================================================================
# 2. detectors/etd.py
# ===========================================================================


class TestEverhartThornleyDetector:
    def test_grid_bias_negative_rejects_se_keeps_bse(self) -> None:
        sc = ScanConfig(nx=4, ny=4, pixel_size_nm=5.0, dwell_time_ns=1000.0)
        se_hits = [_make_hit(i, detector_id=0, energy_eV=10.0, tof_ns=i * 50.0, ix=1, iy=1, species=ParticleSpecies.SE1) for i in range(40)]
        bse_hits = [_make_hit(100 + i, detector_id=0, energy_eV=4000.0, tof_ns=2500.0 + i * 50.0, ix=2, iy=2, species=ParticleSpecies.BSE) for i in range(20)]
        all_hits = se_hits + bse_hits

        etd_pos = EverhartThornleyDetector(ETDConfig(grid_bias_V=300.0, temperature_K=0.0))
        etd_neg = EverhartThornleyDetector(ETDConfig(grid_bias_V=-50.0, temperature_K=0.0))

        digi_pos = etd_pos.digitize(all_hits, sc, rng=np.random.default_rng(1))
        digi_neg = etd_neg.digitize(all_hits, sc, rng=np.random.default_rng(1))

        # Positive bias collects SEs at (1, 1) and BSEs at (2, 2)
        assert digi_pos.n_hits[1, 1] > 30
        assert digi_pos.n_hits[2, 2] == 20
        # Negative -50 V bias completely rejects 10 eV SEs while keeping 4 keV BSEs
        assert digi_neg.n_hits[1, 1] == 0
        assert digi_neg.n_hits[2, 2] >= 18

    def test_al_dead_layer_blocks_unaccelerated_low_energy(self) -> None:
        sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=500.0)
        hits = [_make_hit(i, detector_id=0, energy_eV=20.0, tof_ns=i * 20.0, ix=0, iy=0) for i in range(10)]

        etd_no_accel = EverhartThornleyDetector(
            ETDConfig(grid_bias_V=300.0, post_accel_V=0.0, al_dead_layer_nm=50.0, temperature_K=0.0)
        )
        digi = etd_no_accel.digitize(hits, sc, rng=np.random.default_rng(2))
        # Hits arrive, but 20 eV cannot penetrate ~1.84 keV Al dead layer -> 0 analog signal
        assert np.all(digi.signal_analog == 0.0)

    def test_high_scan_rate_rc_scintillator_streaking_yag_vs_p47(self) -> None:
        # Single bright pixel at (0, 0) in a 10x1 raster scan
        hits = [
            _make_hit(i, detector_id=0, energy_eV=15.0, tof_ns=i * 0.2, ix=0, iy=0)
            for i in range(50)
        ]
        # Fast EBI scan: 200 MHz -> 5 ns dwell (<< 70 ns YAG:Ce and 40 ns P47)
        sc_fast = ScanConfig(nx=10, ny=1, pixel_size_nm=1.0, dwell_time_ns=5.0)
        # Slow SEM scan: 0.2 MHz -> 5000 ns dwell (>> 70 ns)
        sc_slow = ScanConfig(nx=10, ny=1, pixel_size_nm=1.0, dwell_time_ns=5000.0)

        etd_yag = EverhartThornleyDetector(
            ETDConfig(scintillator="YAG:Ce", dead_time_ns=0.0, temperature_K=0.0, bandwidth_MHz=20.0)
        )
        etd_p47 = EverhartThornleyDetector(
            ETDConfig(scintillator="P47", dead_time_ns=0.0, temperature_K=0.0, bandwidth_MHz=20.0)
        )

        digi_fast_yag = etd_yag.digitize(hits, sc_fast, rng=np.random.default_rng(3))
        digi_fast_p47 = etd_p47.digitize(hits, sc_fast, rng=np.random.default_rng(3))
        digi_slow_yag = etd_yag.digitize(hits, sc_slow, rng=np.random.default_rng(3))

        # Fast scan produces strong trailing streak at ix=1,2,3; slow scan has ~0 streak
        streak_ratio_fast = digi_fast_yag.filtered_voltage_V[0, 3] / digi_fast_yag.filtered_voltage_V[0, 0]
        streak_ratio_slow = digi_slow_yag.filtered_voltage_V[0, 3] / max(digi_slow_yag.filtered_voltage_V[0, 0], 1e-30)
        assert streak_ratio_fast > 0.3
        assert streak_ratio_slow < 1e-6

        # P47 (40 ns) decays faster than YAG:Ce (70 ns) -> smaller relative tail at ix=6
        tail_yag = digi_fast_yag.filtered_voltage_V[0, 6] / digi_fast_yag.filtered_voltage_V[0, 0]
        tail_p47 = digi_fast_p47.filtered_voltage_V[0, 6] / digi_fast_p47.filtered_voltage_V[0, 0]
        assert tail_p47 < tail_yag

    def test_etd_empty_hits_and_saturation(self) -> None:
        sc = ScanConfig(nx=4, ny=3, pixel_size_nm=2.0, dwell_time_ns=100.0)
        etd = EverhartThornleyDetector(ETDConfig(adc_v_max_V=1.0, dead_time_ns=0.0, temperature_K=0.0))

        # Empty hits
        digi_empty = etd.digitize([], sc, rng=np.random.default_rng(4))
        assert digi_empty.shape_xy == (4, 3)
        assert digi_empty.adc_counts.shape == (3, 4)
        assert np.all(digi_empty.n_hits == 0)
        assert not np.any(digi_empty.saturated)

        # Intense flux -> ADC saturation
        intense_hits = [_make_hit(i, detector_id=0, energy_eV=20.0, tof_ns=float(i), ix=1, iy=1) for i in range(500)]
        etd_high_gain = EverhartThornleyDetector(
            ETDConfig(pmt_gain=1e6, load_resistance_ohm=1e5, adc_v_max_V=5.0, dead_time_ns=0.0, temperature_K=0.0)
        )
        digi_sat = etd_high_gain.digitize(intense_hits, sc, rng=np.random.default_rng(5))
        assert bool(digi_sat.saturated[1, 1]) is True
        assert int(digi_sat.adc_counts[1, 1]) == 65535

    def test_grid_collection_probability_continuous_and_monotonic(self) -> None:
        v_grid = [-100.0, -50.0, -25.0, -10.0, -1.0, -1e-6, 0.0, 1e-6, 10.0, 50.0, 150.0, 400.0]
        cases = [
            (5.0, ParticleSpecies.SE1),
            (25.0, ParticleSpecies.SE2),
            (500.0, ParticleSpecies.BSE),
            (5000.0, ParticleSpecies.BSE),
        ]
        for energy_eV, species in cases:
            probs = [
                EverhartThornleyDetector(ETDConfig(grid_bias_V=vg)).grid_collection_probability(
                    energy_eV, species
                )
                for vg in v_grid
            ]
            # Monotonically non-decreasing across [-100, +400] V
            for p_prev, p_curr in zip(probs[:-1], probs[1:], strict=True):
                assert p_curr >= p_prev - 1e-12
            # Continuous at V_g = 0 V
            p_neg_eps = EverhartThornleyDetector(ETDConfig(grid_bias_V=-1e-9)).grid_collection_probability(
                energy_eV, species
            )
            p_zero = EverhartThornleyDetector(ETDConfig(grid_bias_V=0.0)).grid_collection_probability(
                energy_eV, species
            )
            p_pos_eps = EverhartThornleyDetector(ETDConfig(grid_bias_V=1e-9)).grid_collection_probability(
                energy_eV, species
            )
            assert math.isclose(p_neg_eps, p_zero, abs_tol=1e-6)
            assert math.isclose(p_pos_eps, p_zero, abs_tol=1e-6)

        # Specific regression check for 25 eV SE2
        p_m10 = EverhartThornleyDetector(ETDConfig(grid_bias_V=-10.0)).grid_collection_probability(
            25.0, ParticleSpecies.SE2
        )
        p_0 = EverhartThornleyDetector(ETDConfig(grid_bias_V=0.0)).grid_collection_probability(
            25.0, ParticleSpecies.SE2
        )
        p_p50 = EverhartThornleyDetector(ETDConfig(grid_bias_V=50.0)).grid_collection_probability(
            25.0, ParticleSpecies.SE2
        )
        assert p_m10 < p_0 < p_p50

    def test_al_dead_layer_subthreshold_hit_does_not_trigger_dead_time(self) -> None:
        sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=500.0)
        hits = [
            _make_hit(0, detector_id=0, energy_eV=20.0, tof_ns=10.0, ix=0, iy=0, species=ParticleSpecies.SE1),
            _make_hit(1, detector_id=0, energy_eV=5000.0, tof_ns=12.0, ix=0, iy=0, species=ParticleSpecies.BSE),
        ]
        etd = EverhartThornleyDetector(
            ETDConfig(
                grid_bias_V=300.0,
                post_accel_V=0.0,
                al_dead_layer_nm=50.0,
                dead_time_ns=20.0,
                temperature_K=0.0,
            )
        )
        digi = etd.digitize(hits, sc, rng=np.random.default_rng(6))
        assert digi.dead_time_lost_hits == 0
        assert int(digi.n_hits[0, 0]) == 1
        assert digi.metadata["below_al_threshold_hits"] == 1


# ===========================================================================
# 3. detectors/inlens.py
# ===========================================================================


class TestInLensDetector:
    def test_se3_rejection_and_se1_collection(self) -> None:
        sc = ScanConfig(nx=4, ny=4, pixel_size_nm=1.0, dwell_time_ns=500.0)
        hits = [
            _make_hit(i, detector_id=1, energy_eV=8.0, tof_ns=i * 20.0, ix=0, iy=0, species=ParticleSpecies.SE3)
            for i in range(30)
        ] + [
            _make_hit(100 + i, detector_id=1, energy_eV=8.0, tof_ns=1000.0 + i * 20.0, ix=1, iy=1, species=ParticleSpecies.SE1)
            for i in range(30)
        ]

        det = InLensDetector(InLensConfig(reject_se3=True, temperature_K=0.0))
        digi = det.digitize(hits, sc, rng=np.random.default_rng(10))

        assert digi.n_hits[0, 0] == 0
        assert digi.metadata["rejected_se3"] == 30
        assert digi.n_hits[1, 1] > 20

    def test_retarding_field_high_pass_filter(self) -> None:
        sc = ScanConfig(nx=2, ny=2, pixel_size_nm=1.0, dwell_time_ns=500.0)
        low_e = [_make_hit(i, detector_id=1, energy_eV=3.0, tof_ns=i * 20.0, ix=0, iy=0) for i in range(40)]
        high_e = [_make_hit(100 + i, detector_id=1, energy_eV=20.0, tof_ns=1000.0 + i * 20.0, ix=1, iy=0) for i in range(40)]

        det = InLensDetector(
            InLensConfig(retarding_grid_V=10.0, retarding_resolution_eV=0.5, temperature_K=0.0)
        )
        digi = det.digitize(low_e + high_e, sc, rng=np.random.default_rng(11))
        assert digi.n_hits[0, 0] == 0
        assert digi.n_hits[0, 1] > 25

    def test_wien_bandpass_direct_and_physical_fields(self) -> None:
        # Verify physical E/B -> relativistic center energy conversion
        target_eV = 12.0
        v_target = energy_to_speed_nm_ns(target_eV)
        b_T = 0.01
        e_V_nm = (v_target * b_T) / V_PER_NM_TO_V_M
        computed_eV = wien_fields_to_center_energy_eV(e_V_nm, b_T)
        assert math.isclose(computed_eV, target_eV, rel_tol=1e-9)

        det_phys = InLensDetector(
            InLensConfig(wien_enabled=True, wien_E_V_nm=e_V_nm, wien_B_T=b_T, wien_fwhm_eV=2.0, temperature_K=0.0)
        )
        assert det_phys.effective_wien_center_eV is not None
        assert math.isclose(det_phys.effective_wien_center_eV, target_eV, rel_tol=1e-9)

        # Hits at 4 eV (below), 12 eV (passband), 25 eV (above)
        sc = ScanConfig(nx=3, ny=1, pixel_size_nm=1.0, dwell_time_ns=1000.0)
        hits = (
            [_make_hit(i, detector_id=1, energy_eV=4.0, tof_ns=i * 15.0, ix=0, iy=0) for i in range(40)]
            + [_make_hit(100 + i, detector_id=1, energy_eV=12.0, tof_ns=1000.0 + i * 15.0, ix=1, iy=0) for i in range(40)]
            + [_make_hit(200 + i, detector_id=1, energy_eV=25.0, tof_ns=2000.0 + i * 15.0, ix=2, iy=0) for i in range(40)]
        )
        digi = det_phys.digitize(hits, sc, rng=np.random.default_rng(12))
        assert digi.n_hits[0, 0] == 0
        assert digi.n_hits[0, 1] > 25
        assert digi.n_hits[0, 2] == 0


# ===========================================================================
# 4. detectors/bse_ssd.py
# ===========================================================================


class TestSegmentedBSEDetector:
    def test_dead_layer_and_fano_variance(self) -> None:
        cfg = BSESSDConfig(
            dead_layer_threshold_eV=1000.0,
            eh_pair_energy_eV=3.6,
            fano_factor=0.115,
            charge_collection_efficiency=1.0,
        )
        det = SegmentedBSEDetector(cfg)
        rng = np.random.default_rng(20)

        # Below dead layer -> 0 pairs
        assert det.sample_eh_pairs(500.0, rng) == 0.0
        assert det.sample_eh_pairs(1000.0, rng) == 0.0

        # 10 keV BSE -> E_eff = 9000 eV -> mu = 2500 pairs, var = 0.115 * 2500 = 287.5
        samples = np.array([det.sample_eh_pairs(10000.0, rng) for _ in range(4000)])
        expected_mean = 9000.0 / 3.6
        expected_var = 0.115 * expected_mean
        assert math.isclose(float(np.mean(samples)), expected_mean, rel_tol=0.01)
        assert math.isclose(float(np.var(samples, ddof=1)), expected_var, rel_tol=0.10)

    def test_quadrant_and_ring_channel_synthesis(self) -> None:
        cfg = BSESSDConfig(
            n_quadrants=4,
            n_rings=2,
            dead_layer_threshold_eV=500.0,
            dark_current_pA=0.0,
            temperature_K=0.0,
            bandwidth_MHz=0.0,
            dead_time_ns=0.0,
        )
        det = SegmentedBSEDetector(cfg)
        sc = ScanConfig(nx=3, ny=1, pixel_size_nm=5.0, dwell_time_ns=1000.0)

        # Pixel (0, 0): +X hemisphere (ring 0, Q0=seg 0) -> A-B > 0
        # Pixel (1, 0): -X hemisphere (ring 0, Q1=seg 1) -> A-B < 0
        # Pixel (2, 0): symmetric in outer ring (ring 1, Q0=seg 4 & Q1=seg 5) -> A-B ~ 0, RING_1 > 0
        hits = (
            [_make_hit(i, detector_id=2, segment_id=0, energy_eV=5000.0, ix=0, iy=0, species=ParticleSpecies.BSE) for i in range(10)]
            + [_make_hit(100 + i, detector_id=2, segment_id=1, energy_eV=5000.0, ix=1, iy=0, species=ParticleSpecies.BSE) for i in range(10)]
            + [_make_hit(200 + i, detector_id=2, segment_id=4, energy_eV=5000.0, ix=2, iy=0, species=ParticleSpecies.BSE) for i in range(10)]
            + [_make_hit(300 + i, detector_id=2, segment_id=5, energy_eV=5000.0, ix=2, iy=0, species=ParticleSpecies.BSE) for i in range(10)]
        )

        seg_digis = det.digitize_segments(hits, sc, rng=np.random.default_rng(21))
        assert len(seg_digis) == 8
        channels = det.synthesize_channels(seg_digis)

        # Compositional A+B is positive at all 3 pixels, and ~2x larger at pixel (2,0)
        ab_sum = channels["BSE_A_plus_B"]
        assert ab_sum[0, 0] > 0.0 and ab_sum[0, 1] > 0.0
        assert math.isclose(ab_sum[0, 2] / ab_sum[0, 0], 2.0, rel_tol=0.05)

        # Topographic A-B distinguishes +X vs -X slopes and cancels on symmetric illumination
        ab_diff = channels["BSE_A_minus_B"]
        assert ab_diff[0, 0] > 0.0
        assert ab_diff[0, 1] < 0.0
        assert abs(ab_diff[0, 2]) < 0.05 * ab_sum[0, 2]

        # Per-ring isolation
        assert channels["BSE_RING_0"][0, 0] > 0.0 and channels["BSE_RING_0"][0, 2] == 0.0
        assert channels["BSE_RING_1"][0, 2] > 0.0 and channels["BSE_RING_1"][0, 0] == 0.0

        # Combined digitize() matches summed hit counts
        combined = det.digitize(hits, sc, rng=np.random.default_rng(21))
        assert combined.segment_id == -1
        assert int(np.sum(combined.n_hits)) == 40

    def test_subthreshold_se_does_not_trigger_dead_time_for_subsequent_bse(self) -> None:
        cfg = BSESSDConfig(
            n_quadrants=1,
            n_rings=1,
            dead_layer_threshold_eV=1000.0,
            dead_time_ns=20.0,
            dark_current_pA=0.0,
            temperature_K=0.0,
        )
        det = SegmentedBSEDetector(cfg)
        sc = ScanConfig(nx=2, ny=2, pixel_size_nm=5.0, dwell_time_ns=500.0)
        # 10 eV SE arrives at t=10 ns, followed 5 ns later (inside 20 ns dead-time window) by 5 keV BSE
        hits = [
            _make_hit(0, detector_id=2, segment_id=0, energy_eV=10.0, tof_ns=10.0, ix=0, iy=0, species=ParticleSpecies.SE1),
            _make_hit(1, detector_id=2, segment_id=0, energy_eV=5000.0, tof_ns=15.0, ix=0, iy=0, species=ParticleSpecies.BSE),
        ]
        digi = det.digitize(hits, sc, rng=np.random.default_rng(22))
        assert digi.dead_time_lost_hits == 0
        assert int(digi.n_hits[0, 0]) == 1
        assert digi.metadata["below_dead_layer_hits"] == 1
        assert digi.signal_analog[0, 0] > 0.0


# ===========================================================================
# 5. pipeline/imaging.py
# ===========================================================================


class TestImagingMetrology:
    def test_snr_uniform_and_rose_contrast(self) -> None:
        rng = np.random.default_rng(30)
        img = rng.normal(loc=10.0, scale=2.0, size=(64, 64))
        snr_u = compute_snr(img)
        assert math.isclose(snr_u, 5.0, rel_tol=0.10)

        sig_mask = np.zeros((64, 64), dtype=np.bool_)
        sig_mask[:, :32] = True
        bg_mask = ~sig_mask
        img_c = rng.normal(loc=0.0, scale=1.0, size=(64, 64))
        img_c[sig_mask] += 6.0
        snr_rose = compute_snr(img_c, signal_mask=sig_mask, background_mask=bg_mask)
        assert math.isclose(snr_rose, 6.0, rel_tol=0.10)

    def test_multiframe_averaging_sqrt_n_snr_scaling(self) -> None:
        rng = np.random.default_rng(31)
        n_frames = 16
        frames = [rng.normal(loc=5.0, scale=1.0, size=(64, 64)) for _ in range(n_frames)]
        snr_single = compute_snr(frames[0])
        avg = average_frames(frames)
        snr_avg = compute_snr(avg)
        ratio = snr_avg / snr_single
        assert math.isclose(ratio, math.sqrt(n_frames), rel_tol=0.12)

    def test_dqe_physical_range_on_uniform_etd_flux(self) -> None:
        rng = np.random.default_rng(32)
        sc = ScanConfig(nx=32, ny=32, pixel_size_nm=2.0, dwell_time_ns=5000.0)
        hits: list[DetectorSimHit] = []
        hid = 0
        for iy in range(sc.ny):
            for ix in range(sc.nx):
                n_h = int(rng.poisson(25.0))
                for _k in range(n_h):
                    hits.append(
                        _make_hit(
                            hid,
                            detector_id=0,
                            energy_eV=15.0,
                            tof_ns=hid * 50.0,
                            ix=ix,
                            iy=iy,
                            species=ParticleSpecies.SE1,
                        )
                    )
                    hid += 1

        etd = EverhartThornleyDetector(
            ETDConfig(grid_bias_V=400.0, dead_time_ns=0.0, pmt_excess_noise_factor=1.25, temperature_K=300.0)
        )
        digi = etd.digitize(hits, sc, rng=np.random.default_rng(33))
        dqe = compute_dqe(digi)
        assert 0.3 < dqe <= 1.0

    @pytest.mark.parametrize("scan_rate_MHz", [0.01, 10.0, 100.0, 800.0])
    def test_dqe_bounded_across_detectors_and_scan_rates(self, scan_rate_MHz: float) -> None:
        dwell_ns = 1000.0 / scan_rate_MHz
        sc = ScanConfig(nx=24, ny=24, pixel_size_nm=2.0, dwell_time_ns=dwell_ns)
        rng = np.random.default_rng(100 + int(scan_rate_MHz * 100))

        se_hits: list[DetectorSimHit] = []
        inlens_hits: list[DetectorSimHit] = []
        bse_hits: list[DetectorSimHit] = []
        hid = 0
        for iy in range(sc.ny):
            for ix in range(sc.nx):
                n_h = int(rng.poisson(20.0))
                t0 = (iy * sc.nx + ix) * dwell_ns
                for k in range(n_h):
                    t_arr = t0 + (k + 0.5) * dwell_ns / max(n_h, 1)
                    se_hits.append(
                        _make_hit(hid, detector_id=0, energy_eV=15.0, tof_ns=t_arr, ix=ix, iy=iy, species=ParticleSpecies.SE1)
                    )
                    inlens_hits.append(
                        _make_hit(hid, detector_id=1, energy_eV=12.0, tof_ns=t_arr, ix=ix, iy=iy, species=ParticleSpecies.SE1)
                    )
                    bse_hits.append(
                        _make_hit(hid, detector_id=2, segment_id=k % 4, energy_eV=5000.0, tof_ns=t_arr, ix=ix, iy=iy, species=ParticleSpecies.BSE)
                    )
                    hid += 1

        etd_digi = EverhartThornleyDetector(ETDConfig(dead_time_ns=0.0)).digitize(
            se_hits, sc, rng=np.random.default_rng(201)
        )
        inlens_digi = InLensDetector(InLensConfig(dead_time_ns=0.0)).digitize(
            inlens_hits, sc, rng=np.random.default_rng(202)
        )
        bse_digi = SegmentedBSEDetector(BSESSDConfig(dead_time_ns=0.0)).digitize(
            bse_hits, sc, rng=np.random.default_rng(203)
        )

        for digi in (etd_digi, inlens_digi, bse_digi):
            dqe = compute_dqe(digi)
            assert 0.0 < dqe <= 1.0

    def test_dqe_degrades_with_lower_efficiency_and_raw_array_mode(self) -> None:
        rng = np.random.default_rng(305)
        sc = ScanConfig(nx=24, ny=24, pixel_size_nm=2.0, dwell_time_ns=1000.0)
        hits: list[DetectorSimHit] = []
        hid = 0
        for iy in range(sc.ny):
            for ix in range(sc.nx):
                for _k in range(int(rng.poisson(25.0))):
                    hits.append(
                        _make_hit(hid, detector_id=1, energy_eV=10.0, tof_ns=hid * 5.0, ix=ix, iy=iy, species=ParticleSpecies.SE1)
                    )
                    hid += 1

        hi_eff = InLensDetector(InLensConfig(se1_collection_efficiency=0.95, dead_time_ns=0.0))
        lo_eff = InLensDetector(InLensConfig(se1_collection_efficiency=0.40, dead_time_ns=0.0))
        dqe_hi = compute_dqe(hi_eff.digitize(hits, sc, rng=np.random.default_rng(306)))
        dqe_lo = compute_dqe(lo_eff.digitize(hits, sc, rng=np.random.default_rng(306)))
        assert 0.0 < dqe_lo < dqe_hi <= 1.0

        # Raw ndarray mode
        raw_img = rng.poisson(25.0, size=(32, 32)).astype(np.float64)
        dqe_raw = compute_dqe(raw_img, mean_input_electrons=25.0)
        assert 0.5 < dqe_raw <= 1.0
        assert compute_dqe(raw_img, mean_input_electrons=0.0) == 0.0

    def test_reconstruct_sem_image_mapping_and_sequence(self) -> None:
        sc = ScanConfig(nx=4, ny=3, pixel_size_nm=2.5, dwell_time_ns=200.0, n_frames=2)
        etd = EverhartThornleyDetector(ETDConfig(temperature_K=0.0))
        hits = [_make_hit(i, detector_id=0, energy_eV=10.0, tof_ns=i * 30.0, ix=i % 4, iy=i // 4) for i in range(12)]
        digi = etd.digitize(hits, sc, rng=np.random.default_rng(34))

        img_seq = reconstruct_sem_image([digi], sc, extra_channels={"CUSTOM": np.ones((3, 4))})
        assert "ETD" in img_seq.channels and "CUSTOM" in img_seq.channels
        assert img_seq.frame_count == 2
        assert "ETD" in img_seq.snr_by_channel and "ETD" in img_seq.dqe_by_channel

    def test_normalize_lut_dtypes_and_constant(self) -> None:
        arr = np.linspace(10.0, 110.0, 100).reshape(10, 10)
        u8 = normalize_lut(arr, low_percentile=0.0, high_percentile=100.0, out_dtype=np.uint8)
        u16 = normalize_lut(arr, low_percentile=0.0, high_percentile=100.0, out_dtype=np.uint16)
        assert u8.dtype == np.uint8 and int(u8.min()) == 0 and int(u8.max()) == 255
        assert u16.dtype == np.uint16 and int(u16.min()) == 0 and int(u16.max()) == 65535

        const = np.full((4, 4), 7.0)
        assert np.all(normalize_lut(const) == 0.0)

    def test_normalize_lut_handles_nan_and_inf_without_warnings(self, recwarn: pytest.WarningsRecorder) -> None:
        arr = np.linspace(0.0, 100.0, 16).reshape(4, 4)
        arr[0, 0] = np.nan
        arr[0, 1] = np.inf
        arr[0, 2] = -np.inf

        u8 = normalize_lut(arr, low_percentile=0.0, high_percentile=100.0, out_dtype=np.uint8)
        assert len(recwarn) == 0
        assert u8.dtype == np.uint8
        assert int(u8[0, 0]) == 0
        assert int(u8[0, 1]) == 255
        assert int(u8[0, 2]) == 0
        # Valid maximum pixel at (3, 3) is preserved at 255
        assert int(u8[3, 3]) == 255

        all_nan = np.full((3, 3), np.nan)
        u16 = normalize_lut(all_nan, out_dtype=np.uint16)
        assert len(recwarn) == 0
        assert u16.dtype == np.uint16
        assert np.all(u16 == 0)


# ===========================================================================
# 6. pipeline/io.py (.root, .h5, .parquet round-trips)
# ===========================================================================


class TestColumnarIO:
    def _sample_data(self) -> tuple[SimResult, SEMImage]:
        tracks = [
            SimTrack(
                track_id=1,
                parent_track_id=-1,
                event_id=0,
                generation=0,
                species=ParticleSpecies.PE,
                origin_volume_id=0,
                initial_energy_eV=5000.0,
                exit_energy_eV=0.0,
                path_length_nm=125.5,
                flags=int(TrackFlag.TERMINATED),
                traj_pos_nm=np.array([[0.0, 0.0, 10.0], [1.0, 2.0, -5.0], [2.5, 3.5, -20.0]]),
                traj_energy_eV=np.array([5000.0, 3200.0, 50.0]),
                traj_time_ns=np.array([0.0, 0.001, 0.003]),
            ),
            SimTrack(
                track_id=2,
                parent_track_id=1,
                event_id=0,
                generation=1,
                species=ParticleSpecies.SE1,
                origin_volume_id=2,
                initial_energy_eV=12.0,
                exit_energy_eV=8.5,
                path_length_nm=4.2,
                flags=int(TrackFlag.ESCAPED | TrackFlag.DETECTED),
                traj_pos_nm=None,
            ),
        ]
        vertices = [
            SimVertex(
                vertex_id=10,
                track_id=1,
                pos_nm=np.array([1.0, 2.0, -5.0]),
                time_ns=0.001,
                process_type=ProcessType.INELASTIC_IONIZATION,
                volume_id=2,
                energy_loss_eV=18.5,
            )
        ]
        hits = [
            _make_hit(0, detector_id=0, segment_id=0, energy_eV=8.5, tof_ns=12.3, ix=1, iy=2, species=ParticleSpecies.SE1),
            _make_hit(1, detector_id=2, segment_id=3, energy_eV=4100.0, tof_ns=1.7, ix=0, iy=1, species=ParticleSpecies.BSE),
        ]
        sim_res = SimResult(
            tracks=tracks,
            vertices=vertices,
            detector_hits=hits,
            metadata={"specimen": "Cu_Via", "temperature_K": 300.0},
        )
        sem_img = SEMImage(
            channels={
                "ETD": np.arange(12, dtype=np.float64).reshape(3, 4),
                "BSE_A_minus_B": np.linspace(-1.0, 1.0, 12).reshape(3, 4),
            },
            pixel_size_nm=2.0,
            dwell_time_ns=50.0,
            scan_rate_MHz=20.0,
            frame_count=2,
            snr_by_channel={"ETD": 4.2, "BSE_A_minus_B": 1.1},
            dqe_by_channel={"ETD": 0.72},
            metadata={"note": "roundtrip_test"},
        )
        return sim_res, sem_img

    @pytest.mark.parametrize(
        ("ext", "save_fn", "load_fn"),
        [
            (".root", save_root, load_root),
            (".h5", save_hdf5, load_hdf5),
            (".parquet", save_parquet, load_parquet),
        ],
    )
    def test_full_round_trip(self, tmp_path: Path, ext: str, save_fn, load_fn) -> None:
        sim_res, sem_img = self._sample_data()
        out_file = tmp_path / f"sample{ext}"
        save_fn(out_file, sim_res, sem_img)
        assert out_file.exists()

        loaded_sim, loaded_img = load_fn(out_file)
        assert len(loaded_sim.tracks) == 2
        assert len(loaded_sim.vertices) == 1
        assert len(loaded_sim.detector_hits) == 2
        assert loaded_sim.metadata == sim_res.metadata

        # Verify trajectory round-trip (both present and None)
        assert loaded_sim.tracks[0].traj_pos_nm is not None
        assert np.allclose(loaded_sim.tracks[0].traj_pos_nm, sim_res.tracks[0].traj_pos_nm)
        assert np.allclose(loaded_sim.tracks[0].traj_energy_eV, sim_res.tracks[0].traj_energy_eV)
        assert np.allclose(loaded_sim.tracks[0].traj_time_ns, sim_res.tracks[0].traj_time_ns)
        assert loaded_sim.tracks[1].traj_pos_nm is None

        # Verify vertex & hit fields
        assert loaded_sim.vertices[0].process_type == ProcessType.INELASTIC_IONIZATION
        assert loaded_sim.detector_hits[1].species == ParticleSpecies.BSE
        assert math.isclose(loaded_sim.detector_hits[0].tof_ns, 12.3)

        # Verify SEMImage round-trip
        assert loaded_img is not None
        assert set(loaded_img.channels.keys()) == {"ETD", "BSE_A_minus_B"}
        for ch_name, arr in sem_img.channels.items():
            assert np.allclose(loaded_img.channels[ch_name], arr)
        assert loaded_img.snr_by_channel == sem_img.snr_by_channel
        assert loaded_img.dqe_by_channel == sem_img.dqe_by_channel
        assert loaded_img.metadata == sem_img.metadata

        # Verify load_hits dispatch
        hits_only = load_hits(out_file)
        assert len(hits_only) == 2

    @pytest.mark.parametrize(
        ("ext", "save_fn", "load_fn"),
        [
            (".root", save_root, load_root),
            (".h5", save_hdf5, load_hdf5),
            (".parquet", save_parquet, load_parquet),
        ],
    )
    def test_empty_collections_round_trip(self, tmp_path: Path, ext: str, save_fn, load_fn) -> None:
        empty_sim = SimResult()
        out_file = tmp_path / f"empty{ext}"
        save_fn(out_file, empty_sim, None)
        loaded_sim, loaded_img = load_fn(out_file)
        assert loaded_sim.tracks == []
        assert loaded_sim.vertices == []
        assert loaded_sim.detector_hits == []
        assert loaded_img is None

    def test_native_file_structure_inspection(self, tmp_path: Path) -> None:
        sim_res, sem_img = self._sample_data()

        r_path = save_root(tmp_path / "native.root", sim_res, sem_img)
        with uproot.open(r_path) as rf:
            keys = {k.split(";")[0] for k in rf.keys()}
            assert {"detector_hits", "tracks", "trajectories", "vertices"} <= keys

        h_path = save_hdf5(tmp_path / "native.h5", sim_res, sem_img)
        with h5py.File(h_path, "r") as hf:
            assert {"detector_hits", "tracks", "vertices", "sem_image"} <= set(hf.keys())

        p_path = save_parquet(tmp_path / "native.parquet", sim_res, sem_img)
        tbl = pq.read_table(p_path)
        assert tbl.num_rows == 2
        assert {"hit_id", "detector_id", "entry_energy_eV", "species"} <= set(tbl.column_names)

    def test_hdf5_round_trip_channel_names_with_slash(self, tmp_path: Path) -> None:
        sim_res, _ = self._sample_data()
        ratio_arr = np.linspace(0.1, 2.5, 12).reshape(3, 4)
        sem_img = SEMImage(
            channels={
                "SE/BSE_ratio": ratio_arr,
                "nested/a/b": np.ones((3, 4), dtype=np.float64),
            },
            pixel_size_nm=2.0,
            dwell_time_ns=50.0,
            scan_rate_MHz=20.0,
            frame_count=1,
            snr_by_channel={"SE/BSE_ratio": 3.5},
            dqe_by_channel={},
            metadata={},
        )
        h_path = save_hdf5(tmp_path / "slash_channels.h5", sim_res, sem_img)
        _, loaded_img = load_hdf5(h_path)
        assert loaded_img is not None
        assert set(loaded_img.channels.keys()) == {"SE/BSE_ratio", "nested/a/b"}
        assert np.allclose(loaded_img.channels["SE/BSE_ratio"], ratio_arr)
        assert np.allclose(loaded_img.channels["nested/a/b"], np.ones((3, 4)))


# ===========================================================================
# 7. pipeline/runner.py (5-stage pipeline & decoupled redigitize)
# ===========================================================================


class TestSimulationPipeline:
    def test_end_to_end_5_stage_and_decoupled_redigitize(self, tmp_path: Path) -> None:
        sim_calls = 0

        def mock_transport(geometry, beam_events: list[BeamEvent], **_kwargs) -> SimResult:
            nonlocal sim_calls
            sim_calls += 1
            hits: list[DetectorSimHit] = []
            hid = 0
            for ev in beam_events:
                # Emit one SE1 to ETD (det=0), one SE1 & SE3 to InLens (det=1), one BSE to SSD (det=2)
                hits.append(
                    _make_hit(
                        hid,
                        detector_id=0,
                        segment_id=0,
                        energy_eV=12.0,
                        tof_ns=ev.scan_time_ns + 2.0,
                        ix=ev.pixel_ix,
                        iy=ev.pixel_iy,
                        species=ParticleSpecies.SE1,
                    )
                )
                hid += 1
                hits.append(
                    _make_hit(
                        hid,
                        detector_id=1,
                        segment_id=0,
                        energy_eV=10.0,
                        tof_ns=ev.scan_time_ns + 1.5,
                        ix=ev.pixel_ix,
                        iy=ev.pixel_iy,
                        species=ParticleSpecies.SE1,
                    )
                )
                hid += 1
                hits.append(
                    _make_hit(
                        hid,
                        detector_id=2,
                        segment_id=ev.pixel_ix % 4,
                        energy_eV=4000.0,
                        tof_ns=ev.scan_time_ns + 0.5,
                        ix=ev.pixel_ix,
                        iy=ev.pixel_iy,
                        species=ParticleSpecies.BSE,
                    )
                )
                hid += 1
            return SimResult(detector_hits=hits)

        sc = ScanConfig(nx=4, ny=3, pixel_size_nm=2.0, dwell_time_ns=500.0, beam_current_pA=100.0)
        hits_root = tmp_path / "run_hits.root"
        cfg = PipelineConfig(
            scan_config=sc,
            detectors=[
                ETDConfig(grid_bias_V=300.0, temperature_K=0.0),
                InLensConfig(reject_se3=True, temperature_K=0.0),
                BSESSDConfig(n_quadrants=4, n_rings=1, temperature_K=0.0, dark_current_pA=0.0),
            ],
            save_hits_path=hits_root,
            seed=99,
        )

        pipe = SimulationPipeline(transport_engine=mock_transport)
        out = pipe.run_all(cfg)

        assert sim_calls == 1
        assert hits_root.exists()
        assert len(out.beam_events) > 0
        assert len(out.detector_hits) == 3 * len(out.beam_events)
        assert {"ETD", "InLens", "BSE_SSD", "BSE_A_plus_B", "BSE_A_minus_B"} <= set(out.sem_image.channels.keys())
        assert set(out.stage_timings_s.keys()) == {"gen", "sim", "hit", "digi", "reco"}

        # Re-digitize from saved .root with negative ETD grid bias (-50 V) -> zero SIM calls!
        re_img = pipe.redigitize(
            hits_root,
            detector_configs=[ETDConfig(grid_bias_V=-50.0, temperature_K=0.0)],
            scan_config=sc,
            seed=99,
        )
        assert sim_calls == 1  # SIM was NOT re-run
        assert float(np.sum(out.sem_image.channels["ETD"])) > 0.0
        assert float(np.sum(re_img.channels["ETD"])) == 0.0

        # Also test redigitize from .h5 and .parquet
        hits_h5 = save_hdf5(tmp_path / "run_hits.h5", out.sim_result)
        hits_pq = save_parquet(tmp_path / "run_hits.parquet", out.sim_result)
        re_h5 = pipe.redigitize(hits_h5, [ETDConfig(grid_bias_V=300.0, temperature_K=0.0)], sc, seed=99)
        re_pq = pipe.redigitize(hits_pq, [ETDConfig(grid_bias_V=300.0, temperature_K=0.0)], sc, seed=99)
        assert np.allclose(re_h5.channels["ETD"], re_pq.channels["ETD"])
        assert np.allclose(re_h5.channels["ETD"], out.sem_image.channels["ETD"])

    @pytest.mark.parametrize("scan_rate_MHz", [0.01, 100.0])
    def test_bse_ssd_pipeline_vs_direct_digitize_metadata_and_dqe_parity(
        self, scan_rate_MHz: float
    ) -> None:
        dwell_ns = 1000.0 / scan_rate_MHz
        sc = ScanConfig(nx=16, ny=16, pixel_size_nm=2.0, dwell_time_ns=dwell_ns)
        rng = np.random.default_rng(500 + int(scan_rate_MHz * 100))

        hits: list[DetectorSimHit] = []
        hid = 0
        for iy in range(sc.ny):
            for ix in range(sc.nx):
                n_bse = int(rng.poisson(20.0))
                t0 = (iy * sc.nx + ix) * dwell_ns
                for k in range(n_bse):
                    t_arr = t0 + (k + 0.5) * dwell_ns / max(n_bse, 1)
                    hits.append(
                        _make_hit(
                            hid,
                            detector_id=2,
                            segment_id=k % 4,
                            energy_eV=5000.0,
                            tof_ns=t_arr,
                            ix=ix,
                            iy=iy,
                            species=ParticleSpecies.BSE,
                        )
                    )
                    hid += 1
                # Add a sub-threshold SE hit to exercise below_dead_layer_hits & total_input_hits
                if (ix + iy) % 4 == 0:
                    hits.append(
                        _make_hit(
                            hid,
                            detector_id=2,
                            segment_id=0,
                            energy_eV=15.0,
                            tof_ns=t0 + 0.1 * dwell_ns,
                            ix=ix,
                            iy=iy,
                            species=ParticleSpecies.SE1,
                        )
                    )
                    hid += 1

        cfg = BSESSDConfig(
            n_quadrants=4,
            n_rings=1,
            dark_current_pA=50.0,
            temperature_K=300.0,
            dead_time_ns=0.0,
        )
        det = SegmentedBSEDetector(cfg)

        direct_digi = det.digitize(hits, sc, rng=np.random.default_rng(77))
        direct_dqe = compute_dqe(direct_digi)

        pipe = SimulationPipeline()
        pipe_digis, extra_channels = pipe.run_digi(hits, [det], sc, seed=77)
        sem_img = pipe.run_reco(pipe_digis, sc, extra_channels=extra_channels)
        pipe_digi = pipe_digis["BSE_SSD"]

        # Exact metadata parity (including dark_baseline_nA, electronic_noise_rms_nA, hit counters)
        assert pipe_digi.metadata == direct_digi.metadata
        assert pipe_digi.metadata["dark_baseline_nA"] > 0.0
        assert pipe_digi.metadata["electronic_noise_rms_nA"] > 0.0
        assert pipe_digi.metadata["below_dead_layer_hits"] > 0
        assert pipe_digi.metadata["total_input_hits"] == len(hits)
        assert pipe_digi.metadata["accepted_hits"] < pipe_digi.metadata["total_input_hits"]

        # Exact array & scalar parity
        assert np.array_equal(pipe_digi.n_hits, direct_digi.n_hits)
        assert np.array_equal(pipe_digi.signal_analog, direct_digi.signal_analog)
        assert np.array_equal(pipe_digi.filtered_voltage_V, direct_digi.filtered_voltage_V)
        assert np.array_equal(pipe_digi.adc_counts, direct_digi.adc_counts)
        assert np.array_equal(pipe_digi.saturated, direct_digi.saturated)
        assert pipe_digi.dead_time_lost_hits == direct_digi.dead_time_lost_hits

        # Exact DQE parity
        pipe_dqe = sem_img.dqe_by_channel["BSE_SSD"]
        assert 0.0 < pipe_dqe <= 1.0
        assert math.isclose(pipe_dqe, direct_dqe, rel_tol=1e-12, abs_tol=1e-12)

    def test_bse_ssd_pipeline_dqe_responds_to_dark_current_and_temperature(
        self, tmp_path: Path
    ) -> None:
        # 0.1 MHz scan (10 us dwell) with ~20 BSE hits/pixel so electronic/dark noise impacts DQE
        sc = ScanConfig(nx=16, ny=16, pixel_size_nm=2.0, dwell_time_ns=10_000.0, beam_current_pA=0.32)

        def bse_transport(_geometry, beam_events: list[BeamEvent], **_kwargs) -> SimResult:
            hits: list[DetectorSimHit] = []
            for hid, ev in enumerate(beam_events):
                hits.append(
                    _make_hit(
                        hid,
                        detector_id=2,
                        segment_id=hid % 4,
                        energy_eV=5000.0,
                        tof_ns=ev.scan_time_ns + 0.5,
                        ix=ev.pixel_ix,
                        iy=ev.pixel_iy,
                        species=ParticleSpecies.BSE,
                    )
                )
            return SimResult(detector_hits=hits)

        low_noise_cfg = BSESSDConfig(
            n_quadrants=4,
            n_rings=1,
            dark_current_pA=50.0,
            temperature_K=300.0,
            dead_time_ns=0.0,
        )
        high_noise_cfg = BSESSDConfig(
            n_quadrants=4,
            n_rings=1,
            dark_current_pA=50_000.0,  # 50 nA
            temperature_K=600.0,
            dead_time_ns=0.0,
        )

        hits_root = tmp_path / "bse_noise_hits.root"
        pipe = SimulationPipeline(transport_engine=bse_transport)

        out_low = pipe.run_all(
            PipelineConfig(
                scan_config=sc,
                detectors=[low_noise_cfg],
                save_hits_path=hits_root,
                seed=123,
            )
        )
        out_high = pipe.run_all(
            PipelineConfig(
                scan_config=sc,
                detectors=[high_noise_cfg],
                seed=123,
            )
        )

        dqe_low_run_all = out_low.sem_image.dqe_by_channel["BSE_SSD"]
        dqe_high_run_all = out_high.sem_image.dqe_by_channel["BSE_SSD"]

        assert 0.0 < dqe_high_run_all < dqe_low_run_all <= 1.0
        assert dqe_high_run_all < 0.5 * dqe_low_run_all
        assert (
            out_high.digis["BSE_SSD"].metadata["dark_baseline_nA"]
            > out_low.digis["BSE_SSD"].metadata["dark_baseline_nA"]
        )
        assert (
            out_high.digis["BSE_SSD"].metadata["electronic_noise_rms_nA"]
            > out_low.digis["BSE_SSD"].metadata["electronic_noise_rms_nA"]
        )

        # Decoupled redigitize from saved .root must match run_all DQE and respond identically
        re_low = pipe.redigitize(hits_root, [low_noise_cfg], sc, seed=123)
        re_high = pipe.redigitize(hits_root, [high_noise_cfg], sc, seed=123)

        dqe_low_redigi = re_low.dqe_by_channel["BSE_SSD"]
        dqe_high_redigi = re_high.dqe_by_channel["BSE_SSD"]
        assert math.isclose(dqe_low_redigi, dqe_low_run_all, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(dqe_high_redigi, dqe_high_run_all, rel_tol=1e-12, abs_tol=1e-12)
        assert 0.0 < dqe_high_redigi < dqe_low_redigi <= 1.0

