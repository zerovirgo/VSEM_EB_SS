"""Calibrated 2D multi-channel SEM/EBI micrograph visualization and lossless export.

Features:
- Completely headless-safe object-oriented Matplotlib rendering
  (:class:`matplotlib.figure.Figure` + :class:`FigureCanvasAgg`), avoiding
  interactive backend issues (e.g., ``tkagg`` without an X display).
- Auto-scaled 1-2-5 nm/µm scale bar calibration across 0.1–10+ nm/px.
- Safe beam/detector/scan/SNR/DQE metadata banner formatting (tolerant of
  synthesized channels absent from ``dqe_by_channel``).
- Optional intensity histogram panel and customizable LUT colormaps (grayscale
  default, automatic zero-centered diverging colormap for topographic ``A-B``
  difference channels).
- Lossless 16-bit TIFF export via ``tifffile`` with embedded spatial calibration.
- Pure-Python zero-Pillow lossless 16-bit grayscale and 8-bit grayscale/RGB/RGBA
  PNG encoder built solely on ``struct`` and ``zlib``.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import tifffile
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from vsem_eb_ss.core.schema import SEMImage
from vsem_eb_ss.pipeline.imaging import normalize_lut

LUT_COLORMAPS: dict[str, str] = {
    "gray": "gray",
    "inferno": "inferno",
    "viridis": "viridis",
    "magma": "magma",
    "plasma": "plasma",
    "cividis": "cividis",
    "RdBu_r": "RdBu_r",
}

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class ScaleBarSpec:
    """Calibrated physical scale bar specification."""

    length_nm: float
    length_px: float
    label: str


def _format_length_label(length_nm: float) -> str:
    if length_nm >= 1000.0:
        val = length_nm / 1000.0
        unit = "µm"
    else:
        val = length_nm
        unit = "nm"

    if abs(val - round(val)) < 1e-9:
        num_str = str(int(round(val)))
    else:
        num_str = f"{val:.3g}"
    return f"{num_str} {unit}"


def compute_scale_bar(
    width_px: int,
    pixel_size_nm: float,
    *,
    target_fraction: float = 0.22,
) -> ScaleBarSpec:
    """Compute a nice 1-2-5 physical scale bar (nm or µm) for an image width."""
    if width_px < 1:
        raise ValueError(f"width_px must be >= 1, got {width_px}")
    if not np.isfinite(pixel_size_nm) or pixel_size_nm <= 0.0:
        raise ValueError(f"pixel_size_nm must be finite and positive, got {pixel_size_nm}")
    if not (0.0 < target_fraction < 1.0):
        raise ValueError(f"target_fraction must be in (0, 1), got {target_fraction}")

    fov_nm = float(width_px) * float(pixel_size_nm)
    target_nm = fov_nm * float(target_fraction)
    decade = math.floor(math.log10(max(target_nm, 1e-12)))

    candidates: list[float] = []
    for exp in range(decade - 2, decade + 3):
        base = 10.0**exp
        for mult in (1.0, 2.0, 5.0):
            candidates.append(mult * base)

    max_len_nm = 0.45 * fov_nm
    valid = [c for c in candidates if c <= max_len_nm]
    if valid:
        chosen_nm = min(valid, key=lambda c: abs(math.log(c / target_nm)))
    else:
        chosen_nm = min(candidates)

    length_px = chosen_nm / float(pixel_size_nm)
    return ScaleBarSpec(
        length_nm=float(chosen_nm),
        length_px=float(length_px),
        label=_format_length_label(chosen_nm),
    )


def _is_difference_channel(name: str) -> bool:
    low = name.lower()
    return (
        "a-b" in low
        or "a_minus_b" in low
        or "minus" in low
        or "diff" in low
        or "topo" in low
    )


def format_sem_metadata(
    sem_image: SEMImage,
    channel: str | None = None,
    *,
    include_channel_metrics: bool = True,
) -> str:
    """Format calibrated beam, scan, detector, and SNR/DQE metadata into a concise banner."""
    ch = channel
    if ch is None and include_channel_metrics and sem_image.channels:
        ch = next(iter(sem_image.channels))

    parts: list[str] = []
    if ch is not None:
        parts.append(str(ch))

    meta = sem_image.metadata or {}
    energy_eV = meta.get("beam_energy_eV")
    if energy_eV is not None and np.isfinite(float(energy_eV)):
        e_val = float(energy_eV)
        if e_val >= 1000.0:
            parts.append(f"E0={e_val / 1000.0:.2g} keV")
        else:
            parts.append(f"E0={e_val:.0f} eV")

    current_pA = meta.get("beam_current_pA")
    if current_pA is not None and np.isfinite(float(current_pA)):
        parts.append(f"Ib={float(current_pA):.3g} pA")

    parts.append(f"{sem_image.pixel_size_nm:.3g} nm/px")
    parts.append(f"dwell={sem_image.dwell_time_ns:.3g} ns ({sem_image.scan_rate_MHz:.3g} MHz)")
    parts.append(f"{sem_image.frame_count} frame{'s' if sem_image.frame_count != 1 else ''}")

    temp_K = meta.get("temperature_K")
    if temp_K is not None and np.isfinite(float(temp_K)):
        parts.append(f"T={float(temp_K):.0f} K")

    if include_channel_metrics and ch is not None:
        snr = sem_image.snr_by_channel.get(ch)
        if snr is not None and np.isfinite(float(snr)):
            parts.append(f"SNR={float(snr):.2f}")
        dqe = sem_image.dqe_by_channel.get(ch)
        if dqe is not None and np.isfinite(float(dqe)):
            parts.append(f"DQE={float(dqe):.2f}")

    return " | ".join(parts)


def _extract_image_array(
    image_or_sem: SEMImage | np.ndarray,
    channel: str | None = None,
) -> tuple[np.ndarray, str | None, dict[str, Any]]:
    """Return ``(array_2d, resolved_channel_name, calibration_meta)``."""
    if isinstance(image_or_sem, SEMImage):
        if not image_or_sem.channels:
            raise ValueError("SEMImage contains no channels")
        if channel is None:
            ch = next(iter(image_or_sem.channels))
        else:
            if channel not in image_or_sem.channels:
                raise KeyError(
                    f"Channel {channel!r} not found in SEMImage; "
                    f"available channels: {list(image_or_sem.channels)}"
                )
            ch = channel
        arr = np.asarray(image_or_sem.channels[ch])
        if arr.ndim != 2:
            raise ValueError(f"Channel {ch!r} must be 2D, got shape {arr.shape}")
        meta: dict[str, Any] = {
            "channel": ch,
            "pixel_size_nm": float(image_or_sem.pixel_size_nm),
            "dwell_time_ns": float(image_or_sem.dwell_time_ns),
            "scan_rate_MHz": float(image_or_sem.scan_rate_MHz),
            "frame_count": int(image_or_sem.frame_count),
        }
        snr = image_or_sem.snr_by_channel.get(ch)
        if snr is not None and np.isfinite(float(snr)):
            meta["snr"] = float(snr)
        dqe = image_or_sem.dqe_by_channel.get(ch)
        if dqe is not None and np.isfinite(float(dqe)):
            meta["dqe"] = float(dqe)
        if image_or_sem.metadata:
            for k, v in image_or_sem.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[str(k)] = v
        return arr, ch, meta

    arr = np.asarray(image_or_sem)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image array or SEMImage, got shape {arr.shape}")
    return arr, channel, {}


def _sanitize_nonfinite(
    raw: np.ndarray,
    *,
    diverging: bool = False,
    vmax: float | None = None,
) -> np.ndarray:
    """Replace ``NaN`` and ``±Inf`` with finite bounds to prevent floating-point overflow."""
    arr = np.asarray(raw, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float64)

    if diverging:
        bound = (
            float(vmax)
            if (vmax is not None and np.isfinite(vmax) and vmax > 0.0)
            else float(np.max(np.abs(finite)))
        )
        if bound <= 0.0:
            bound = 1.0
        return np.nan_to_num(arr, nan=0.0, posinf=bound, neginf=-bound)

    fmin = float(np.min(finite))
    fmax = float(np.max(finite))
    return np.nan_to_num(arr, nan=fmin, posinf=fmax, neginf=fmin)


def _prepare_display_array(
    arr: np.ndarray,
    *,
    low_percentile: float,
    high_percentile: float,
    gamma: float,
    diverging: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Return ``(display_data, vmin, vmax)`` safe for constant, non-finite, or diverging images."""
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

    raw = np.asarray(arr, dtype=np.float64)
    finite = raw[np.isfinite(raw)]
    if finite.size == 0:
        return np.zeros_like(raw, dtype=np.float64), 0.0, 1.0

    if diverging:
        vmax = float(np.percentile(np.abs(finite), min(100.0, max(50.0, high_percentile))))
        if vmax <= 0.0:
            vmax = float(np.max(np.abs(finite)))
        if vmax <= 0.0:
            vmax = 1.0
        return _sanitize_nonfinite(raw, diverging=True, vmax=vmax), -vmax, vmax

    if float(np.max(finite) - np.min(finite)) <= 1e-15:
        return np.zeros_like(raw, dtype=np.float64), 0.0, 1.0

    norm = normalize_lut(
        _sanitize_nonfinite(raw),
        low_percentile=low_percentile,
        high_percentile=high_percentile,
        gamma=gamma,
        out_dtype=np.float64,
    )
    return norm, 0.0, 1.0


def _draw_scale_bar(ax: Any, width_px: int, height_px: int, spec: ScaleBarSpec) -> None:
    """Draw a high-contrast physical scale bar in the lower-right corner of ``ax``."""
    pad_x = max(0.04 * width_px, 0.5)
    pad_y = max(0.06 * height_px, 0.5)
    bar_h = max(0.025 * height_px, 0.35)
    x0 = width_px - pad_x - spec.length_px
    y0 = height_px - pad_y - bar_h

    # Subtle dark backdrop behind bar + label for legibility on bright or dark micrographs
    bg_x = max(0.0, x0 - 0.02 * width_px)
    bg_w = min(width_px - bg_x, spec.length_px + 0.04 * width_px)
    bg_y = max(0.0, y0 - max(0.11 * height_px, 1.0))
    bg_h = min(height_px - bg_y, bar_h + max(0.14 * height_px, 1.4))
    ax.add_patch(
        Rectangle(
            (bg_x, bg_y),
            bg_w,
            bg_h,
            facecolor="black",
            edgecolor="none",
            alpha=0.55,
            zorder=5,
        )
    )
    ax.add_patch(
        Rectangle(
            (x0, y0),
            spec.length_px,
            bar_h,
            facecolor="white",
            edgecolor="black",
            linewidth=0.5,
            zorder=6,
        )
    )
    ax.text(
        x0 + 0.5 * spec.length_px,
        y0 - max(0.02 * height_px, 0.15),
        spec.label,
        color="white",
        fontsize=8.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=7,
    )


def plot_sem_image(
    image_or_sem: SEMImage | np.ndarray,
    *,
    channel: str | None = None,
    pixel_size_nm: float | None = None,
    cmap: str = "gray",
    low_percentile: float = 0.5,
    high_percentile: float = 99.5,
    gamma: float = 1.0,
    show_scale_bar: bool = True,
    show_metadata: bool = True,
    show_histogram: bool = True,
    show_colorbar: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Render a calibrated 2D SEM/EBI micrograph using headless-safe OO Matplotlib."""
    arr, resolved_ch, meta = _extract_image_array(image_or_sem, channel)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Image dimensions must be >= 1, got {arr.shape}")
    ny, nx = arr.shape
    px_nm = pixel_size_nm if pixel_size_nm is not None else meta.get("pixel_size_nm")
    if px_nm is not None:
        px_f = float(px_nm)
        if not math.isfinite(px_f) or px_f <= 0.0:
            raise ValueError(f"pixel_size_nm must be finite and positive, got {px_nm}")
        px_nm = px_f

    resolved_cmap = LUT_COLORMAPS.get(cmap, cmap)
    diverging = resolved_cmap.lower().startswith("rdbu") or (
        resolved_ch is not None and _is_difference_channel(resolved_ch) and cmap == "RdBu_r"
    )
    disp, vmin, vmax = _prepare_display_array(
        arr,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
        gamma=gamma,
        diverging=diverging,
    )

    if figsize is None:
        figsize = (8.5, 5.2) if show_histogram else (6.0, 5.5)

    fig = Figure(figsize=figsize, dpi=120)
    FigureCanvasAgg(fig)

    if show_histogram:
        gs = GridSpec(1, 2, figure=fig, width_ratios=[3.2, 1.3], wspace=0.25)
        ax_img = fig.add_subplot(gs[0, 0])
        ax_hist = fig.add_subplot(gs[0, 1])
    else:
        ax_img = fig.add_subplot(1, 1, 1)
        ax_hist = None

    im = ax_img.imshow(
        disp,
        cmap=resolved_cmap,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
    )
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    if title is not None:
        ax_img.set_title(title, fontsize=11, fontweight="bold")
    elif resolved_ch is not None:
        ax_img.set_title(f"SEM Channel: {resolved_ch}", fontsize=11, fontweight="bold")
    else:
        ax_img.set_title("SEM Micrograph", fontsize=11, fontweight="bold")

    if show_scale_bar and px_nm is not None and float(px_nm) > 0.0:
        sb = compute_scale_bar(nx, float(px_nm))
        _draw_scale_bar(ax_img, nx, ny, sb)

    if show_colorbar:
        fig.colorbar(im, ax=ax_img, fraction=0.046, pad=0.04)

    if ax_hist is not None:
        raw_vals = np.asarray(arr, dtype=np.float64).ravel()
        finite_vals = raw_vals[np.isfinite(raw_vals)]
        if finite_vals.size > 0:
            n_bins = min(64, max(8, int(math.sqrt(finite_vals.size))))
            ax_hist.hist(finite_vals, bins=n_bins, color="#4A6FA5", edgecolor="#2C3E50", alpha=0.85)
            mean_v = float(np.mean(finite_vals))
            std_v = float(np.std(finite_vals))
            ax_hist.axvline(mean_v, color="#D62728", linestyle="--", linewidth=1.2)
            ax_hist.set_title(f"Histogram\nμ={mean_v:.3g}, σ={std_v:.3g}", fontsize=9)
        else:
            ax_hist.set_title("Histogram (empty)", fontsize=9)
        ax_hist.set_xlabel("Intensity", fontsize=8.5)
        ax_hist.set_ylabel("Pixels", fontsize=8.5)
        ax_hist.tick_params(labelsize=8)

    if show_metadata:
        if isinstance(image_or_sem, SEMImage):
            banner = format_sem_metadata(image_or_sem, resolved_ch)
        else:
            px_str = f"{float(px_nm):.3g} nm/px" if px_nm is not None else "uncalibrated"
            banner = f"{nx}x{ny} px | {px_str}"
        fig.text(
            0.5,
            0.015,
            banner,
            ha="center",
            va="bottom",
            fontsize=8.5,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F2F4F7", "edgecolor": "#CFD8DC"},
        )
        fig.subplots_adjust(bottom=0.11, top=0.90)
    else:
        fig.subplots_adjust(bottom=0.06, top=0.90)

    return fig


def plot_multichannel_sem(
    sem_image: SEMImage,
    *,
    channels: Sequence[str] | None = None,
    cmap: str = "gray",
    topo_cmap: str = "RdBu_r",
    auto_diverging: bool = True,
    low_percentile: float = 0.5,
    high_percentile: float = 99.5,
    gamma: float = 1.0,
    show_scale_bar: bool = True,
    show_metadata: bool = True,
    show_histogram: bool = False,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Render a multi-channel calibrated SEM/EBI panel grid with safe SNR/DQE labels."""
    if not sem_image.channels:
        raise ValueError("SEMImage contains no channels")

    if channels is None:
        ch_list = list(sem_image.channels.keys())
    else:
        ch_list = list(channels)
        for ch in ch_list:
            if ch not in sem_image.channels:
                raise KeyError(
                    f"Channel {ch!r} not found in SEMImage; "
                    f"available channels: {list(sem_image.channels)}"
                )
    if not ch_list:
        raise ValueError("channels must be non-empty")

    px_nm = float(sem_image.pixel_size_nm)
    if not math.isfinite(px_nm) or px_nm <= 0.0:
        raise ValueError(
            f"pixel_size_nm must be finite and positive, got {sem_image.pixel_size_nm}"
        )
    for ch in ch_list:
        arr_chk = np.asarray(sem_image.channels[ch])
        if arr_chk.ndim != 2 or arr_chk.shape[0] < 1 or arr_chk.shape[1] < 1:
            raise ValueError(
                f"Channel {ch!r} must be a non-empty 2D array, got shape {arr_chk.shape}"
            )

    n_ch = len(ch_list)
    cols = min(n_ch, 3) if ncols is None else max(1, int(ncols))
    rows = math.ceil(n_ch / cols)
    total_rows = rows * 2 if show_histogram else rows

    if figsize is None:
        figsize = (4.2 * cols, (4.8 if show_histogram else 4.0) * rows)

    fig = Figure(figsize=figsize, dpi=120)
    FigureCanvasAgg(fig)

    height_ratios = [3.0, 1.0] * rows if show_histogram else [1.0] * rows
    gs = GridSpec(total_rows, cols, figure=fig, height_ratios=height_ratios, wspace=0.18, hspace=0.30)

    base_cmap = LUT_COLORMAPS.get(cmap, cmap)
    div_cmap = LUT_COLORMAPS.get(topo_cmap, topo_cmap)

    for idx, ch in enumerate(ch_list):
        r = idx // cols
        c = idx % cols
        grid_r = r * 2 if show_histogram else r
        ax = fig.add_subplot(gs[grid_r, c])

        arr = np.asarray(sem_image.channels[ch], dtype=np.float64)
        ny, nx = arr.shape
        use_div = auto_diverging and _is_difference_channel(ch)
        ch_cmap = div_cmap if use_div else base_cmap
        disp, vmin, vmax = _prepare_display_array(
            arr,
            low_percentile=low_percentile,
            high_percentile=high_percentile,
            gamma=gamma,
            diverging=use_div,
        )

        ax.imshow(disp, cmap=ch_cmap, vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

        snr = sem_image.snr_by_channel.get(ch)
        dqe = sem_image.dqe_by_channel.get(ch)
        metric_bits: list[str] = []
        if snr is not None and np.isfinite(float(snr)):
            metric_bits.append(f"SNR={float(snr):.1f}")
        if dqe is not None and np.isfinite(float(dqe)):
            metric_bits.append(f"DQE={float(dqe):.2f}")
        subtitle = f"{ch}\n({', '.join(metric_bits)})" if metric_bits else ch
        ax.set_title(subtitle, fontsize=9.5, fontweight="bold")

        if show_scale_bar:
            sb = compute_scale_bar(nx, px_nm)
            _draw_scale_bar(ax, nx, ny, sb)

        if show_histogram:
            ax_h = fig.add_subplot(gs[grid_r + 1, c])
            vals = arr.ravel()
            vals = vals[np.isfinite(vals)]
            if vals.size > 0:
                ax_h.hist(vals, bins=min(32, max(6, int(math.sqrt(vals.size)))), color="#4A6FA5")
            ax_h.tick_params(labelsize=7)

    if show_metadata:
        footer = format_sem_metadata(sem_image, channel=None, include_channel_metrics=False)
        fig.text(
            0.5,
            0.012,
            footer,
            ha="center",
            va="bottom",
            fontsize=8.5,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F2F4F7", "edgecolor": "#CFD8DC"},
        )
        fig.subplots_adjust(bottom=0.09, top=0.92)
    else:
        fig.subplots_adjust(bottom=0.04, top=0.92)

    return fig


def save_figure(fig: Figure, output_path: str | Path, *, dpi: int = 150) -> Path:
    """Save a Matplotlib :class:`Figure` cleanly in headless or interactive mode."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fig.canvas is None:
        FigureCanvasAgg(fig)
    fig.savefig(str(out), dpi=int(dpi), bbox_inches="tight")
    return out


def _sanitize_json_meta(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for strict RFC 8259 JSON."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_meta(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_meta(v) for v in obj]
    return obj


def save_tiff16(
    image_or_sem: SEMImage | np.ndarray,
    output_path: str | Path,
    *,
    channel: str | None = None,
    normalize: bool | None = None,
    low_percentile: float = 0.0,
    high_percentile: float = 100.0,
    gamma: float = 1.0,
    pixel_size_nm: float | None = None,
) -> Path:
    """Export a 2D micrograph or :class:`SEMImage` channel as a lossless 16-bit TIFF."""
    arr, _ch, meta = _extract_image_array(image_or_sem, channel)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"TIFF dimensions must be >= 1, got {arr.shape}")
    if pixel_size_nm is not None:
        px_override = float(pixel_size_nm)
        if not math.isfinite(px_override) or px_override <= 0.0:
            raise ValueError(f"pixel_size_nm must be finite and positive, got {pixel_size_nm}")
        meta["pixel_size_nm"] = px_override

    if arr.dtype == np.uint16 and normalize is not True:
        data_u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    else:
        data_u16 = np.ascontiguousarray(
            normalize_lut(
                _sanitize_nonfinite(arr),
                low_percentile=low_percentile,
                high_percentile=high_percentile,
                gamma=gamma,
                out_dtype=np.uint16,
            ),
            dtype=np.uint16,
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    px_nm = meta.get("pixel_size_nm")
    kwargs: dict[str, Any] = {
        "photometric": "minisblack",
        "description": json.dumps(_sanitize_json_meta(meta), sort_keys=True, allow_nan=False),
    }
    if px_nm is not None:
        px_f = float(px_nm)
        if not math.isfinite(px_f) or px_f <= 0.0:
            raise ValueError(f"pixel_size_nm must be finite and positive, got {px_nm}")
        px_per_cm = 1.0e7 / px_f
        kwargs["resolution"] = (px_per_cm, px_per_cm)
        kwargs["resolutionunit"] = "CENTIMETER"

    tifffile.imwrite(str(out), data_u16, **kwargs)
    return out


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_png(arr: np.ndarray, text_chunks: Mapping[str, str] | None = None) -> bytes:
    """Pure-Python stdlib PNG encoder (zero Pillow dependency).

    Supports:
    - ``(H, W)`` ``uint16``  -> 16-bit grayscale (``color_type=0, bit_depth=16``)
    - ``(H, W)`` ``uint8``   -> 8-bit grayscale  (``color_type=0, bit_depth=8``)
    - ``(H, W, 3)`` ``uint8`` -> 8-bit RGB       (``color_type=2, bit_depth=8``)
    - ``(H, W, 4)`` ``uint8`` -> 8-bit RGBA      (``color_type=6, bit_depth=8``)
    """
    a = np.asarray(arr)
    if a.ndim == 2 and a.dtype == np.uint16:
        height, width = int(a.shape[0]), int(a.shape[1])
        bit_depth, color_type = 16, 0
        be = np.ascontiguousarray(a, dtype=">u2")
        raw_rows = be.view(np.uint8).reshape(height, width * 2)
    elif a.ndim == 2 and a.dtype == np.uint8:
        height, width = int(a.shape[0]), int(a.shape[1])
        bit_depth, color_type = 8, 0
        raw_rows = np.ascontiguousarray(a, dtype=np.uint8)
    elif a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8:
        height, width = int(a.shape[0]), int(a.shape[1])
        bit_depth, color_type = 8, 2
        raw_rows = np.ascontiguousarray(a, dtype=np.uint8).reshape(height, width * 3)
    elif a.ndim == 3 and a.shape[2] == 4 and a.dtype == np.uint8:
        height, width = int(a.shape[0]), int(a.shape[1])
        bit_depth, color_type = 8, 6
        raw_rows = np.ascontiguousarray(a, dtype=np.uint8).reshape(height, width * 4)
    else:
        raise ValueError(
            f"Unsupported PNG array shape/dtype ({a.shape}, {a.dtype}); expected "
            "(H,W) uint16/uint8 or (H,W,3|4) uint8"
        )

    if height < 1 or width < 1:
        raise ValueError(f"PNG dimensions must be >= 1, got {(height, width)}")

    # Prefix each scanline with filter type 0 (None)
    filter_col = np.zeros((height, 1), dtype=np.uint8)
    scanlines = np.concatenate([filter_col, raw_rows], axis=1).tobytes()

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    chunks = [_PNG_SIGNATURE, _png_chunk(b"IHDR", ihdr)]

    if text_chunks:
        for key, val in text_chunks.items():
            k_bytes = str(key).encode("latin-1", errors="replace")[:79]
            v_bytes = str(val).encode("latin-1", errors="replace")
            if k_bytes:
                chunks.append(_png_chunk(b"tEXt", k_bytes + b"\x00" + v_bytes))

    compressed = zlib.compress(scanlines, level=6)
    chunks.append(_png_chunk(b"IDAT", compressed))
    chunks.append(_png_chunk(b"IEND", b""))
    return b"".join(chunks)


def save_png(
    image_or_sem: SEMImage | np.ndarray,
    output_path: str | Path,
    *,
    channel: str | None = None,
    bit_depth: Literal[8, 16] = 16,
    colormap: str | None = None,
    normalize: bool | None = None,
    low_percentile: float = 0.0,
    high_percentile: float = 100.0,
    gamma: float = 1.0,
    pixel_size_nm: float | None = None,
) -> Path:
    """Export a 2D micrograph or :class:`SEMImage` channel to lossless 16-bit or 8-bit PNG.

    Uses a pure-Python stdlib PNG encoder (zero Pillow dependency).
    """
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, got {bit_depth}")

    arr, ch, meta = _extract_image_array(image_or_sem, channel)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"PNG dimensions must be >= 1, got {arr.shape}")
    if pixel_size_nm is not None:
        px_override = float(pixel_size_nm)
        if not math.isfinite(px_override) or px_override <= 0.0:
            raise ValueError(f"pixel_size_nm must be finite and positive, got {pixel_size_nm}")
        meta["pixel_size_nm"] = px_override
    elif meta.get("pixel_size_nm") is not None:
        px_meta = float(meta["pixel_size_nm"])
        if not math.isfinite(px_meta) or px_meta <= 0.0:
            raise ValueError(
                f"pixel_size_nm must be finite and positive, got {meta['pixel_size_nm']}"
            )

    text_chunks: dict[str, str] = {"Software": "VSEM_EB_SS"}
    if ch is not None:
        text_chunks["channel"] = str(ch)
    if "pixel_size_nm" in meta:
        text_chunks["pixel_size_nm"] = f"{float(meta['pixel_size_nm']):.6g}"

    if colormap is not None:
        cmap_name = LUT_COLORMAPS.get(colormap, colormap)
        cmap_obj = matplotlib.colormaps[cmap_name]
        norm = normalize_lut(
            _sanitize_nonfinite(arr),
            low_percentile=low_percentile,
            high_percentile=high_percentile,
            gamma=gamma,
            out_dtype=np.float64,
        )
        rgba = cmap_obj(norm)
        rgb_u8 = np.clip(np.round(rgba[..., :3] * 255.0), 0, 255).astype(np.uint8)
        png_bytes = _encode_png(rgb_u8, text_chunks=text_chunks)
    elif bit_depth == 16:
        if arr.dtype == np.uint16 and normalize is not True:
            data_u16 = np.ascontiguousarray(arr, dtype=np.uint16)
        else:
            data_u16 = normalize_lut(
                _sanitize_nonfinite(arr),
                low_percentile=low_percentile,
                high_percentile=high_percentile,
                gamma=gamma,
                out_dtype=np.uint16,
            )
        png_bytes = _encode_png(data_u16, text_chunks=text_chunks)
    else:
        if arr.dtype == np.uint8 and normalize is not True:
            data_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
        else:
            data_u8 = normalize_lut(
                _sanitize_nonfinite(arr),
                low_percentile=low_percentile,
                high_percentile=high_percentile,
                gamma=gamma,
                out_dtype=np.uint8,
            )
        png_bytes = _encode_png(data_u8, text_chunks=text_chunks)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png_bytes)
    return out


def export_sem_tiff16(
    sem_image: SEMImage | np.ndarray,
    channel: str | None,
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    """Export a :class:`SEMImage` channel as a lossless 16-bit TIFF."""
    return save_tiff16(sem_image, output_path, channel=channel, **kwargs)


def export_sem_png(
    sem_image: SEMImage | np.ndarray,
    channel: str | None,
    output_path: str | Path,
    *,
    annotated: bool = True,
    dpi: int = 150,
    **kwargs: Any,
) -> Path:
    """Export a :class:`SEMImage` channel as an annotated or raw lossless PNG."""
    if annotated:
        fig = plot_sem_image(sem_image, channel=channel, **kwargs)
        return save_figure(fig, output_path, dpi=dpi)
    return save_png(sem_image, output_path, channel=channel, **kwargs)


__all__ = [
    "LUT_COLORMAPS",
    "ScaleBarSpec",
    "compute_scale_bar",
    "export_sem_png",
    "export_sem_tiff16",
    "format_sem_metadata",
    "plot_multichannel_sem",
    "plot_sem_image",
    "save_figure",
    "save_png",
    "save_tiff16",
]
