"""Multi-channel SEM/EBI image reconstruction, SNR/DQE metrology, LUT, and frame averaging."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vsem_eb_ss.core.schema import DetectorDigi, ScanConfig, SEMImage


def compute_snr(
    image: np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    signal_mask: np.ndarray | None = None,
    background_mask: np.ndarray | None = None,
) -> float:
    """Compute Signal-to-Noise Ratio (SNR) of a 2D SEM/EBI image channel.

    - When both ``signal_mask`` and ``background_mask`` are provided, returns
      the Rose / feature-contrast SNR:
      ``|mean(sig) - mean(bg)| / sqrt(0.5 * (var(sig) + var(bg)))``.
    - Otherwise returns the uniform-ROI SNR ``|mean(vals)| / std(vals)`` over
      ``roi_mask`` (or the full image if ``roi_mask`` is ``None``).
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.size == 0:
        return 0.0

    if signal_mask is not None and background_mask is not None:
        sig = arr[np.asarray(signal_mask, dtype=np.bool_)]
        bg = arr[np.asarray(background_mask, dtype=np.bool_)]
        if sig.size == 0 or bg.size == 0:
            return 0.0
        mu_diff = abs(float(np.mean(sig)) - float(np.mean(bg)))
        var_sig = float(np.var(sig, ddof=1)) if sig.size > 1 else 0.0
        var_bg = float(np.var(bg, ddof=1)) if bg.size > 1 else 0.0
        denom = math.sqrt(0.5 * (var_sig + var_bg))
        if denom <= 0.0:
            return 0.0 if mu_diff == 0.0 else float("inf")
        return float(mu_diff / denom)

    vals = arr[np.asarray(roi_mask, dtype=np.bool_)] if roi_mask is not None else arr.ravel()
    if vals.size == 0:
        return 0.0
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    if std_val <= 0.0:
        return 0.0 if mean_val == 0.0 else float("inf")
    return float(abs(mean_val) / std_val)


def compute_dqe(
    digi: DetectorDigi | np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    mean_input_electrons: float | None = None,
) -> float:
    """Compute Detective Quantum Efficiency ``DQE = SNR_out^2 / SNR_in^2`` in ``[0, 1]``.

    For a stationary Poisson electron flux with mean ``N_bar`` incident electrons
    per pixel, ``SNR_in^2 = N_bar``.

    - When passed a :class:`DetectorDigi`, computes uncorrelated per-pixel net
      analog current ``signal_analog - dark_baseline_nA`` (avoiding RC low-pass
      pixel-to-pixel correlation bias at high scan rates), includes input-referred
      electronic noise variance ``electronic_noise_rms_nA**2`` (Johnson + dark
      shot noise), and uses ``total_input_hits / n_pixels`` when available so
      collection and dead-time losses properly reduce DQE.
    - When passed a raw 2D/1D ``ndarray`` alongside ``mean_input_electrons``,
      computes ``min(1.0, max(0.0, compute_snr(arr)**2 / mean_input_electrons))``.
    """
    if not isinstance(digi, DetectorDigi):
        if (
            mean_input_electrons is None
            or not math.isfinite(mean_input_electrons)
            or mean_input_electrons <= 0.0
        ):
            return 0.0
        snr = compute_snr(digi, roi_mask=roi_mask)
        if not math.isfinite(snr) or snr <= 0.0:
            return 0.0
        dqe = (snr * snr) / float(mean_input_electrons)
        return float(min(1.0, max(0.0, dqe)))

    hits_full = np.asarray(digi.n_hits, dtype=np.float64)
    signal_analog = np.asarray(digi.signal_analog, dtype=np.float64)
    use_analog = bool(np.any(signal_analog)) or not bool(np.any(digi.filtered_voltage_V))

    if use_analog:
        dark_baseline_nA = float(digi.metadata.get("dark_baseline_nA", 0.0))
        elec_noise_rms_nA = float(digi.metadata.get("electronic_noise_rms_nA", 0.0))
        net_signal = signal_analog - dark_baseline_nA
    else:
        elec_noise_rms_nA = 0.0
        net_signal = np.asarray(digi.filtered_voltage_V, dtype=np.float64)

    if roi_mask is not None:
        mask = np.asarray(roi_mask, dtype=np.bool_)
        net_vals = net_signal[mask]
        hits_vals = hits_full[mask]
    else:
        net_vals = net_signal.ravel()
        hits_vals = hits_full.ravel()

    if net_vals.size < 2:
        return 0.0

    mu = float(np.mean(net_vals))
    if not math.isfinite(mu) or mu <= 0.0:
        return 0.0

    var_out = float(np.var(net_vals, ddof=1)) + elec_noise_rms_nA * elec_noise_rms_nA
    if not math.isfinite(var_out) or var_out <= 0.0:
        return 0.0

    snr_out_sq = (mu * mu) / var_out

    if mean_input_electrons is not None:
        mean_in = float(mean_input_electrons)
    else:
        total_input_hits = digi.metadata.get("total_input_hits")
        if total_input_hits is not None and float(total_input_hits) > 0.0 and hits_full.size > 0:
            mean_in = float(total_input_hits) / float(hits_full.size)
        else:
            mean_in = float(np.mean(hits_vals))

    if not math.isfinite(mean_in) or mean_in <= 0.0:
        return 0.0

    dqe = snr_out_sq / mean_in
    return float(min(1.0, max(0.0, dqe)))


def normalize_lut(
    image: np.ndarray,
    *,
    low_percentile: float = 0.0,
    high_percentile: float = 100.0,
    gamma: float = 1.0,
    out_dtype: Any = np.float64,
) -> np.ndarray:
    """Apply percentile contrast stretch and gamma LUT normalization.

    Returns values in ``[0, 1]`` for floating-point ``out_dtype``,
    ``[0, 255]`` for ``uint8``, or ``[0, 65535]`` for ``uint16``.
    Non-finite pixels (``NaN``/``inf``) are excluded from percentile estimation
    and sanitized cleanly before scaling/casting.
    """
    if (
        not (math.isfinite(low_percentile) and math.isfinite(high_percentile))
        or not (0.0 <= low_percentile < high_percentile <= 100.0)
    ):
        raise ValueError(
            f"Require finite 0 <= low_percentile < high_percentile <= 100, "
            f"got ({low_percentile}, {high_percentile})"
        )
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be finite and positive, got {gamma}")

    arr = np.asarray(image, dtype=np.float64)
    dtype = np.dtype(out_dtype)
    if arr.size == 0:
        return np.empty_like(arr, dtype=dtype)

    finite_vals = arr[np.isfinite(arr)]
    if finite_vals.size == 0:
        return np.zeros_like(arr, dtype=dtype)

    lo = float(np.nanpercentile(finite_vals, low_percentile))
    hi = float(np.nanpercentile(finite_vals, high_percentile))
    if hi <= lo:
        norm = np.zeros_like(arr, dtype=np.float64)
    else:
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        norm = np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0)
        if gamma != 1.0:
            norm = np.power(norm, gamma)

    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.rint(norm * float(info.max)).astype(dtype)
    return norm.astype(dtype)


def average_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Average a sequence of 2D frames to improve SNR by ``sqrt(N_frames)``."""
    if not frames:
        raise ValueError("average_frames requires at least one frame")
    first = np.asarray(frames[0], dtype=np.float64)
    acc = first.copy()
    for idx, frame in enumerate(frames[1:], start=1):
        arr = np.asarray(frame, dtype=np.float64)
        if arr.shape != first.shape:
            raise ValueError(
                f"Frame {idx} shape {arr.shape} does not match frame 0 shape {first.shape}"
            )
        acc += arr
    return acc / float(len(frames))


def reconstruct_sem_image(
    digis: Mapping[str, DetectorDigi] | Sequence[DetectorDigi],
    scan_config: ScanConfig,
    *,
    extra_channels: Mapping[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
) -> SEMImage:
    """Assemble a calibrated multi-channel :class:`SEMImage` from digitized detectors."""
    if isinstance(digis, Mapping):
        digi_map: dict[str, DetectorDigi] = dict(digis)
    else:
        digi_map = {}
        for idx, d in enumerate(digis):
            default_name = str(d.metadata.get("name", f"det_{d.detector_id}_seg_{d.segment_id}"))
            key = default_name if default_name not in digi_map else f"{default_name}_{idx}"
            digi_map[key] = d

    channels: dict[str, np.ndarray] = {}
    snr_by_channel: dict[str, float] = {}
    dqe_by_channel: dict[str, float] = {}

    for name, digi in digi_map.items():
        img = np.asarray(digi.filtered_voltage_V, dtype=np.float64).copy()
        channels[name] = img
        snr_by_channel[name] = compute_snr(img)
        dqe_by_channel[name] = compute_dqe(digi)

    if extra_channels is not None:
        for name, arr in extra_channels.items():
            img = np.asarray(arr, dtype=np.float64).copy()
            channels[name] = img
            snr_by_channel[name] = compute_snr(img)

    merged_meta: dict[str, Any] = {
        "scan_pattern": scan_config.pattern.value,
        "nx": scan_config.nx,
        "ny": scan_config.ny,
        "beam_current_pA": scan_config.beam_current_pA,
    }
    if metadata:
        merged_meta.update(metadata)

    return SEMImage(
        channels=channels,
        pixel_size_nm=scan_config.pixel_size_nm,
        dwell_time_ns=scan_config.dwell_time_ns,
        scan_rate_MHz=scan_config.scan_rate_MHz,
        frame_count=scan_config.n_frames,
        snr_by_channel=snr_by_channel,
        dqe_by_channel=dqe_by_channel,
        metadata=merged_meta,
    )


__all__ = [
    "average_frames",
    "compute_dqe",
    "compute_snr",
    "normalize_lut",
    "reconstruct_sem_image",
]
