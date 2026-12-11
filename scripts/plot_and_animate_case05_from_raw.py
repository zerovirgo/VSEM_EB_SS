"""Post-process Case 05 raw HDF5 / animation payload into publication-grade figures, GIF, and interactive HTML.

Works both locally (on smoke outputs) and inside Colab / offline workstations using downloaded
``case05_electron_lifehistory.h5`` + ``case05_animation_payload.json.gz`` raw files.
Generates:
  1. ``Case05_Trajectory_and_SingleElectron_Audit.png`` (4-panel unified 3D/1:1/counting/bio audit)
  2. ``Case05_7Stage_Storyboard_Audit.png`` (7-stage full pipeline visual storyboard)
  3. ``Case05_SEM_Formation_Overview.gif`` (animated overview with progressive +1 pixel accumulation)
  4. ``Case05_SEM_Image_Formation_Animation.html`` (interactive HTML5 workbench & single-electron inspector)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib import patches
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_case05_lifehistory_animation import render_case05_html  # noqa: E402
from vsem_eb_ss.pipeline import (  # noqa: E402
    load_lifehistory_raw_bundle,
    write_bytes_inplace_preserve_drive_id,
)

AZIMUTH_RAD = np.deg2rad(34.0)
COS_A = float(np.cos(AZIMUTH_RAD))
SIN_A = float(np.sin(AZIMUTH_RAD))

FATE_COLORS = {
    "det_inlens": "#38bdf8",
    "det_etd": "#34d399",
    "det_bse_annular": "#fbbf24",
    "det_bse_low": "#c084fc",
    "trapped": "#f472b6",
    "absorbed_specimen": "#64748b",
    "escaped_world": "#f87171",
}

SPECIES_COLORS = {
    "PE": "#38bdf8",
    "SE1": "#34d399",
    "SE2": "#a3e635",
    "SE3": "#f472b6",
    "BSE": "#fbbf24",
    "AUGER": "#c084fc",
    "XRAY_CHAR": "#fb923c",
    "XRAY_BREM": "#fb7185",
}


def _rotate_u(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    return x * COS_A - y * SIN_A


def _z_warp_chamber(z: np.ndarray | float) -> np.ndarray | float:
    """Continuous monotonic warp matching build_case05_lifehistory_animation.py (zero z=+95 kink)."""
    z_arr = np.asarray(z, dtype=np.float64)
    s_max = float(np.arcsinh((380.0 - 15.0) / 85.0))
    out = np.where(
        z_arr <= 15.0,
        ((z_arr + 150.0) / 165.0) * 0.22,
        0.22 + (np.arcsinh((np.clip(z_arr, -200.0, 395.0) - 15.0) / 85.0) / s_max) * 0.78,
    )
    return float(out) if np.ndim(z) == 0 else out


def _rebuild_payload_from_h5(h5_path: Path) -> dict[str, Any]:
    """Reconstruct animation payload directly from ``case05_electron_lifehistory.h5`` alone."""
    raw = load_lifehistory_raw_bundle(h5_path)
    meta = dict(raw.get("metadata", {}))
    vols = list(raw.get("volumes", []))
    det_vols = [
        v for v in vols
        if (
            v.get("role") == "DETECTOR"
            or any(k in str(v.get("volume_name", "")) for k in ("InLens_Detector", "BSE_Seg_R0_", "BSE_LowAngle", "ETD_Scintillator", "ETD_CollectorGrid"))
        )
        and not any(s in str(v.get("volume_name", "")) for s in ("Carrier", "Housing", "LightGuide", "BeamBooster"))
    ]

    from run_case05_colab_lifehistory_and_accumulation import (  # noqa: E402
        CONDITIONS_SPEC,
        _build_curated_tracks_for_animation,
        _sample_hit_stream_for_animation,
    )
    from vsem_eb_ss.pipeline.life_history import LifeHistoryDataset  # noqa: E402

    lh = raw["lifehistory"]
    ds = LifeHistoryDataset(
        volumes_meta=vols,
        tracks=lh.get("tracks", {}),
        life_events=lh.get("life_events", {}),
        interface_crossings=lh.get("interface_crossings", {}),
        trajectory_points=lh.get("trajectory_points", {}),
    )
    curated = _build_curated_tracks_for_animation(ds, max_curated=210)
    conds_out: list[dict[str, Any]] = []
    acc_raw = raw.get("accumulation", {})
    channels_keep = ("All_Detected", "InLens_SE", "InLens_BSE_50V", "InLens_Total", "ETD", "BSE_Annular", "BSE_Low")
    for spec_c in CONDITIONS_SPEC:
        cid = str(spec_c["id"])
        if cid not in acc_raw:
            continue
        cobj = acc_raw[cid]
        final_counts = {
            ch: cobj["final_counts"][ch].ravel().astype(int).tolist()
            for ch in channels_keep
            if ch in cobj["final_counts"]
        }
        snaps = {}
        for fnum, sdict in sorted(cobj.get("snapshots", {}).items()):
            snaps[str(fnum)] = {
                ch: sdict[ch].ravel().astype(int).tolist()
                for ch in channels_keep
                if ch in sdict
            }
        stream = cobj.get("detector_hit_stream", {})
        conds_out.append(
            {
                **spec_c,
                "nx": int(cobj["nx"]),
                "ny": int(cobj["ny"]),
                "frames_completed": int(cobj["frames_completed"]),
                "total_hits": int(cobj["total_hits_recorded"]),
                "channel_totals": {
                    ch: int(np.sum(cobj["final_counts"][ch]))
                    for ch in channels_keep
                    if ch in cobj["final_counts"]
                },
                "final_counts": final_counts,
                "snapshots": snaps,
                "hit_stream_sample": _sample_hit_stream_for_animation(stream, max_hits=12000) if stream else [],
            }
        )
    return {
        "metadata": meta,
        "detector_volumes": det_vols,
        "curated_tracks": curated,
        "biographies_sample": [
            {k: t[k] for k in ("track_id", "sp", "fate_label", "e0", "e1", "media", "interfaces", "events") if k in t}
            for t in curated[:120]
        ],
        "conditions": conds_out,
    }


def load_case05_raw_sources(raw_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    raw_dir = Path(raw_dir)
    h5_path = raw_dir / "case05_electron_lifehistory.h5"
    payload_gz = raw_dir / "case05_animation_payload.json.gz"

    if payload_gz.exists():
        payload = json.loads(gzip.decompress(payload_gz.read_bytes()).decode("utf-8"))
        return payload, None
    if h5_path.exists():
        payload = _rebuild_payload_from_h5(h5_path)
        return payload, None
    raise FileNotFoundError(
        f"Neither {payload_gz} nor {h5_path} found inside {raw_dir}."
    )


def _draw_chamber_detectors_mpl(ax: plt.Axes, det_vols: list[dict[str, Any]]) -> None:
    labeled_groups: set[str] = set()
    for v in det_vols:
        nm = str(v["volume_name"])
        if any(s in nm for s in ("Carrier", "Housing", "LightGuide", "BeamBooster")):
            continue
        b0 = np.asarray(v["bbox_min_nm"], dtype=np.float64)
        b1 = np.asarray(v["bbox_max_nm"], dtype=np.float64)
        z_lo, z_hi = float(b0[2]), float(b1[2])
        if "LowAngle" in nm:
            z_mid = 0.5 * (z_lo + z_hi)
            z_lo, z_hi = z_mid - 34.0, z_mid + 34.0
        corners = np.array(
            [[xi, yi, zi] for xi in (b0[0], b1[0]) for yi in (b0[1], b1[1]) for zi in (z_lo, z_hi)],
            dtype=np.float64,
        )
        us = _rotate_u(corners[:, 0], corners[:, 1])
        zws = _z_warp_chamber(corners[:, 2])
        u0, u1 = float(np.min(us)), float(np.max(us))
        y0, y1 = float(np.min(zws)), float(np.max(zws))
        if "InLens" in nm:
            col, lbl_key = "#38bdf8", "InLens (z=304..346 nm)"
        elif "ETD" in nm:
            col, lbl_key = "#34d399", "ETD +220V (x~1020 nm)"
        elif "LowAngle_Front" in nm:
            col, lbl_key = "#c084fc", "LowAngle Front"
        elif "LowAngle_Rear" in nm:
            col, lbl_key = "#c084fc", "LowAngle Rear"
        else:
            col, lbl_key = "#fbbf24", "4Q Annular BSE"
        rect = patches.Rectangle(
            (u0, y0), max(15.0, u1 - u0), max(0.025, y1 - y0),
            facecolor=col, edgecolor=col, alpha=0.22, linewidth=1.2, zorder=2,
        )
        ax.add_patch(rect)
        ax.add_patch(
            patches.Rectangle(
                (u0, y0), max(15.0, u1 - u0), max(0.025, y1 - y0),
                facecolor="none", edgecolor=col, linewidth=1.2, zorder=3,
            )
        )
        if lbl_key not in labeled_groups:
            labeled_groups.add(lbl_key)
            va_pos = "top" if "4Q Annular" in lbl_key else "bottom"
            y_lbl = (y0 - 0.014) if "4Q Annular" in lbl_key else min(0.985, y1 + 0.012)
            ax.text(
                0.5 * (u0 + u1), y_lbl, lbl_key,
                color=col, fontsize=7.6, fontweight="bold", ha="center", va=va_pos,
            )


def _draw_specimen_bands_mpl(
    ax: plt.Axes,
    u_left: float,
    u_right: float,
    *,
    warp_z: bool = False,
) -> None:
    layers = [
        (-145.0, -95.04, "#334155", "L0 Si Sub"),
        (-95.0, -68.04, "#16a34a", "L1 Fin/SiGe"),
        (-68.0, -24.04, "#1e3a5f", "L2 RMG/STI"),
        (-24.0, -10.04, "#059669", "L3 Si3N4 SAC"),
        (-10.0, 2.06, "#38bdf8", "L4/5 W MD"),
    ]
    for z0, z1, col, lbl in layers:
        y0 = float(_z_warp_chamber(z0)) if warp_z else z0
        y1 = float(_z_warp_chamber(z1)) if warp_z else z1
        ax.add_patch(
            patches.Rectangle(
                (u_left, y0), u_right - u_left, max(1e-3, y1 - y0),
                facecolor=col, edgecolor="#475569", alpha=0.72, linewidth=0.8, zorder=1,
            )
        )
        if not warp_z:
            ax.text(
                u_right + 10.0, 0.5 * (y0 + y1), f"{lbl} ({z0:.0f}..{z1:.0f})",
                color="#e2e8f0", fontsize=7.4, va="center", ha="left",
            )


def render_4panel_trajectory_and_counting_audit(
    payload: dict[str, Any],
    h5_bundle: dict[str, Any] | None,
    out_png: Path,
) -> Path:
    """Render the 4-panel static scientific verification PNG."""
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 12.6), dpi=140, facecolor="#08101c")
    gs = fig.add_gridspec(2, 2, hspace=0.31, wspace=0.20, left=0.055, right=0.97, top=0.91, bottom=0.06)

    meta = payload["metadata"]
    tracks = payload.get("curated_tracks", [])
    det_vols = payload.get("detector_volumes", [])

    fig.suptitle(
        f"Case 05 (6T-SRAM MEOL · {meta.get('fov_nm', 540)} nm FOV) — Un-Clamped 3D Trajectory Projection, "
        f"Material Interfaces ({meta.get('n_interface_crossings', 0):,}) & +1 Counting Audit [{meta.get('device_name', 'CPU')}]",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.965,
    )

    # Panel A: Full 3D Chamber Projected Trajectories + True Projected Detectors
    ax_a = fig.add_subplot(gs[0, 0], facecolor="#0d172a")
    _draw_specimen_bands_mpl(ax_a, -300.0, 300.0, warp_z=True)
    _draw_chamber_detectors_mpl(ax_a, det_vols)

    for tr in tracks:
        pts = np.asarray(tr.get("pts", []), dtype=np.float64)
        if pts.shape[0] < 2:
            continue
        fg = str(tr.get("fg", "absorbed_specimen"))
        if fg == "absorbed_specimen":
            continue
        us = _rotate_u(pts[:, 0], pts[:, 1])
        ys = _z_warp_chamber(pts[:, 2])
        col = FATE_COLORS.get(fg, "#94a3b8")
        ax_a.plot(us, ys, color=col, linewidth=1.1, alpha=0.82, zorder=4)
        ax_a.scatter([us[-1]], [ys[-1]], color=col, s=14, zorder=5)

    y_ticks_z = [-145.0, 0.0, 95.0, 200.0, 300.0, 360.0]
    ax_a.set_yticks([float(_z_warp_chamber(z)) for z in y_ticks_z])
    ax_a.set_yticklabels([f"{z:.0f} nm" for z in y_ticks_z], fontsize=8.5)
    ax_a.set_xlim(-1340.0, 1340.0)
    ax_a.set_ylim(-0.02, 1.04)
    ax_a.set_xlabel("Rotated Chamber Coordinate u = x cos 34° - y sin 34° (nm)", fontsize=9.5)
    ax_a.set_title("A. Unified 3D Chamber Trajectory Projection (Zero z=+95nm Clamping)", fontsize=11.5, fontweight="bold", color="#38bdf8", pad=8)
    ax_a.grid(True, alpha=0.18, linestyle="--")

    # Panel B: 1:1 Specimen Micro Cross-Section + Interface Crossings
    ax_b = fig.add_subplot(gs[0, 1], facecolor="#0d172a")
    _draw_specimen_bands_mpl(ax_b, -280.0, 280.0, warp_z=False)
    for tr in tracks[:120]:
        pts = np.asarray(tr.get("pts", []), dtype=np.float64)
        if pts.shape[0] < 2:
            continue
        sp = str(tr.get("sp", "PE"))
        col = SPECIES_COLORS.get(sp, "#38bdf8")
        us = _rotate_u(pts[:, 0], pts[:, 1])
        ax_b.plot(us, pts[:, 2], color=col, linewidth=0.9, alpha=0.65, zorder=3)
        ics = tr.get("interfaces", [])
        if ics:
            ic_arr = np.asarray([[float(r[1]), float(r[2]), float(r[3])] for r in ics], dtype=np.float64)
            ax_b.scatter(_rotate_u(ic_arr[:, 0], ic_arr[:, 1]), ic_arr[:, 2], color="#f5b942", edgecolors="#08101c", s=22, zorder=5)
    ax_b.set_xlim(-295.0, 495.0)
    ax_b.set_ylim(-152.0, 38.0)
    ax_b.set_xlabel("u (nm)  [Specimen + Right Layer Key]", fontsize=9.5)
    ax_b.set_ylabel("z Depth (nm)", fontsize=9.5)
    ax_b.set_title("B. 1:1 Specimen Cross-Section & Material Interface Crossings (Gold Dots)", fontsize=11.5, fontweight="bold", color="#f5b942", pad=8)
    ax_b.grid(True, alpha=0.18, linestyle="--")

    # Panel C: Literal +1 Pixel Count Progressive 2x2 Montage
    ax_c_parent = fig.add_subplot(gs[1, 0], facecolor="#0d172a")
    ax_c_parent.text(
        0.5, 1.075,
        "C. Literal Single-Electron (+1 Count) Accumulation (lv_800v InLens_Total)",
        transform=ax_c_parent.transAxes, ha="center", va="bottom",
        fontsize=11.5, fontweight="bold", color="#34d399",
    )
    ax_c_parent.axis("off")
    sub_gs = gs[1, 0].subgridspec(2, 2, wspace=0.14, hspace=0.28)

    cond0 = payload["conditions"][0]
    nx, ny = int(cond0["nx"]), int(cond0["ny"])
    snaps = cond0.get("snapshots", {})
    snap_keys = sorted(int(k) for k in snaps.keys())
    if len(snap_keys) >= 4:
        pick = [
            snap_keys[0],
            snap_keys[max(1, len(snap_keys) // 3)],
            snap_keys[max(2, (2 * len(snap_keys)) // 3)],
            snap_keys[-1],
        ]
    elif snap_keys:
        pick = (snap_keys + [snap_keys[-1]] * 4)[:4]
    else:
        pick = [cond0["frames_completed"]] * 4

    final_mat = np.asarray(cond0["final_counts"]["InLens_Total"], dtype=np.uint32).reshape(ny, nx)
    vmax_c = max(1, int(np.percentile(final_mat, 99.5)))
    for i, fnum in enumerate(pick):
        sax = fig.add_subplot(sub_gs[i // 2, i % 2], facecolor="#08101c")
        if str(fnum) in snaps and "InLens_Total" in snaps[str(fnum)]:
            mat = np.asarray(snaps[str(fnum)]["InLens_Total"], dtype=np.uint32).reshape(ny, nx)
        else:
            mat = final_mat
        sax.imshow(mat, cmap="gray", vmin=0, vmax=vmax_c if fnum == pick[-1] else max(1, int(mat.max())))
        sax.set_title(f"Frame {fnum}/{cond0['frames_completed']} | {int(mat.sum()):,} e- (max={int(mat.max())}/px)", fontsize=8.3, color="#e2e8f0", pad=4)
        sax.set_xticks([])
        sax.set_yticks([])

    # Panel D: Chronological Life-History Timeline (t_rel vs z & interface ticks)
    ax_d = fig.add_subplot(gs[1, 1], facecolor="#0d172a")
    rep_tracks: list[dict[str, Any]] = []
    preferred_pairs = (
        ("det_inlens", ("SE1", "SE2", "AUGER")),
        ("det_bse_annular", ("BSE", "SE2")),
        ("det_etd", ("SE3", "SE2", "SE1")),
        ("escaped_world", ("BSE", "SE3", "AUGER")),
    )
    for target_fg, pref_sps in preferred_pairs:
        cand = None
        for sp_pref in pref_sps:
            cand = next(
                (t for t in tracks if t.get("fg") == target_fg and t.get("sp") == sp_pref and len(t.get("pts", [])) >= 4),
                None,
            )
            if cand is not None:
                break
        if cand is None:
            cand = next((t for t in tracks if t.get("fg") == target_fg and len(t.get("pts", [])) >= 4), None)
        if cand is not None:
            rep_tracks.append(cand)
    if not rep_tracks:
        rep_tracks = tracks[:4]

    for idx_r, tr in enumerate(rep_tracks):
        pts = np.asarray(tr["pts"], dtype=np.float64)
        t_rel = (pts[:, 3] - pts[0, 3]) * 1e3  # ps!
        zs = pts[:, 2]
        col = FATE_COLORS.get(str(tr.get("fg")), "#38bdf8")
        lbl = f"#{tr['track_id']} {tr['sp']}->{tr['fate_label']} ({tr['n_ic']} IC)"
        ax_d.plot(t_rel, zs, color=col, linewidth=1.8, label=lbl)
        t0_tr = float(pts[0, 3])
        for ic in tr.get("interfaces", [])[:8]:
            it_ps = (float(ic[0]) - t0_tr) * 1e3
            iz = float(ic[3])
            ax_d.scatter([it_ps], [iz], color="#f5b942", s=26, edgecolors="#08101c", zorder=6)
        if len(t_rel) > 0:
            ax_d.annotate(
                f"{tr['sp']}@{zs[-1]:.0f}nm",
                xy=(t_rel[-1], zs[-1]),
                xytext=(4, (-6 if idx_r % 2 else 4)),
                textcoords="offset points",
                fontsize=7.8,
                color=col,
            )

    ax_d.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax_d.set_xlabel("Chronological Life Time Δt = t - t_birth (ps)", fontsize=9.5)
    ax_d.set_ylabel("Vertical Coordinate z (nm)", fontsize=9.5)
    ax_d.set_title("D. Chronological Single-Electron Trajectories & Interface Crossing Timestamps", fontsize=11.5, fontweight="bold", color="#c084fc", pad=8)
    ax_d.legend(loc="best", fontsize=8, framealpha=0.6)
    ax_d.grid(True, alpha=0.18, linestyle="--")

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def _render_single_stage_card_img(
    payload: dict[str, Any],
    stage_idx: int,
    frac_t: float,
    width: int = 900,
    height: int = 500,
) -> Image.Image:
    """Render one crisp frame of the Case 05 7-stage formation pipeline + live +1 count monitor."""
    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="#08101c")
    left_pad = 0.145 if stage_idx in (3, 4) else 0.08
    gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.14, left=left_pad, right=0.97, top=0.86, bottom=0.12)

    stage_titles = [
        "Stage 1 [GEN]: ZrO/W Beam Scan (z=+210nm)",
        "Stage 2 [SIM]: 1:1 Specimen & Interface Crossings",
        "Stage 3 [HIT]: Unified 3D Chamber (No z=95 Shelf)",
        "Stage 4A [DIGI]: ETD/InLens Scintillator + PMT",
        "Stage 4B [DIGI]: 4Q Si PIN BSE Transduction",
        "Stage 4C [DIGI]: RC Low-Pass Filter & 16-bit ADC",
        "Stage 5 [RECO/IO]: +1 Electron Counting & HDF5",
    ]
    fig.suptitle(stage_titles[stage_idx], color="#38bdf8", fontsize=12.5, fontweight="bold", y=0.95)

    meta = payload["metadata"]
    tracks = payload.get("curated_tracks", [])
    det_vols = payload.get("detector_volumes", [])
    cond0 = payload["conditions"][0]
    nx, ny = int(cond0["nx"]), int(cond0["ny"])

    ax_l = fig.add_subplot(gs[0, 0], facecolor="#0d172a")
    if stage_idx == 1:
        _draw_specimen_bands_mpl(ax_l, -275.0, 275.0, warp_z=False)
        for tr in tracks[:110]:
            pts = np.asarray(tr.get("pts", []), dtype=np.float64)
            if pts.shape[0] < 2:
                continue
            n_v = max(2, int(len(pts) * max(0.15, frac_t)))
            us = _rotate_u(pts[:n_v, 0], pts[:n_v, 1])
            ax_l.plot(us, pts[:n_v, 2], color=SPECIES_COLORS.get(tr["sp"], "#38bdf8"), lw=1.0, alpha=0.75)
        ax_l.set_xlim(-285.0, 505.0)
        ax_l.set_ylim(-152.0, 36.0)
        ax_l.set_ylabel("z (nm)", fontsize=8.5)
    elif stage_idx == 2:
        _draw_specimen_bands_mpl(ax_l, -280.0, 280.0, warp_z=True)
        _draw_chamber_detectors_mpl(ax_l, det_vols)
        for tr in tracks:
            if tr.get("fg") == "absorbed_specimen":
                continue
            pts = np.asarray(tr.get("pts", []), dtype=np.float64)
            if pts.shape[0] < 2:
                continue
            n_v = max(2, int(len(pts) * max(0.15, frac_t)))
            ax_l.plot(
                _rotate_u(pts[:n_v, 0], pts[:n_v, 1]),
                _z_warp_chamber(pts[:n_v, 2]),
                color=FATE_COLORS.get(tr["fg"], "#38bdf8"),
                lw=1.05,
                alpha=0.82,
            )
        ax_l.set_xlim(-1320.0, 1320.0)
        ax_l.set_ylim(-0.02, 1.04)
        ax_l.set_yticks([])
    elif stage_idx == 5:
        mat = np.asarray(cond0["final_counts"]["InLens_Total"], dtype=np.float64).reshape(ny, nx)
        row = mat[ny // 3, :]
        rc = np.zeros_like(row)
        rc[0] = row[0]
        for k in range(1, len(row)):
            rc[k] = 0.5 * rc[k - 1] + 0.5 * row[k]
        m_x = max(2, int(frac_t * (nx - 1)))
        ax_l.plot(row[: m_x + 1], color="#f5b942", lw=1.3, label="Raw e⁻/px")
        ax_l.plot(rc[: m_x + 1], color="#38bdf8", lw=2.0, label="RC Filtered")
        ax_l.legend(fontsize=8)
        ax_l.set_xlabel("Pixel Column ix", fontsize=8.5)
        ax_l.set_ylabel("Counts (e⁻)", fontsize=8.5)
    elif stage_idx == 3:
        tot = cond0.get("channel_totals", {})
        keys = ["InLens_SE", "InLens_BSE_50V", "InLens_Total", "ETD"]
        vals = [tot.get(k, 0) for k in keys]
        y_pos = np.arange(len(keys))
        ax_l.barh(y_pos, vals, color=["#34d399", "#38bdf8", "#0284c7", "#a3e635"])
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(keys, fontsize=8.2)
        ax_l.set_xlabel("PMT Scintillator Counts (+1 e⁻)", fontsize=8.5)
    elif stage_idx == 4:
        tot = cond0.get("channel_totals", {})
        cond_hv = payload["conditions"][-1]
        tot_hv = cond_hv.get("channel_totals", {})
        keys = ["LV BSE_Ann", "LV BSE_Low", "HV BSE_Ann", "HV BSE_Low"]
        vals = [
            tot.get("BSE_Annular", 0),
            tot.get("BSE_Low", 0),
            tot_hv.get("BSE_Annular", 0),
            tot_hv.get("BSE_Low", 0),
        ]
        y_pos = np.arange(len(keys))
        ax_l.barh(y_pos, vals, color=["#fbbf24", "#c084fc", "#f59e0b", "#a855f7"])
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(keys, fontsize=8.2)
        ax_l.set_xlabel("Si PIN BSE Counts (+1 e⁻: LV vs HV)", fontsize=8.5)
    elif stage_idx == 0:
        _draw_specimen_bands_mpl(ax_l, -280.0, 280.0, warp_z=False)
        bx = -220.0 + 440.0 * (0.5 + 0.45 * np.sin(frac_t * np.pi * 2.0))
        ax_l.plot([0.0, bx], [40.0, 2.0], color="#38bdf8", lw=2.4)
        ax_l.scatter([bx], [2.0], color="#f5b942", s=55, zorder=6)
        ax_l.set_xlim(-285.0, 505.0)
        ax_l.set_ylim(-152.0, 44.0)
    else:
        ax_l.axis("off")
        summary_lines = [
            f"Stage-A Complete Tracks : {meta.get('n_tracks', 0):,}",
            f"Material Interfaces     : {meta.get('n_interface_crossings', 0):,}",
            f"Un-clamped Traj Points  : {meta.get('n_trajectory_points', 0):,}",
            f"Grid Resolution         : {nx}x{ny} ({nx*ny:,} px)",
            f"lv_800v Total +1 Hits   : {cond0.get('total_hits', 0):,}",
            "",
            "Exported Files:",
            " • case05_electron_lifehistory.h5",
            " • case05_raw_parquet_bundle.tar.gz",
            " • sample_electron_biographies.jsonl",
        ]
        ax_l.text(0.06, 0.92, "\n".join(summary_lines), va="top", family="monospace", fontsize=9.5, color="#e2e8f0")

    # Right monitor: Literal +1 single-electron count build-up
    ax_r = fig.add_subplot(gs[0, 1], facecolor="#08101c")
    snaps = cond0.get("snapshots", {})
    s_keys = sorted(int(k) for k in snaps.keys())
    stream = cond0.get("hit_stream_sample", [])
    if stage_idx == 6 and stream:
        prog_mat = np.zeros((ny, nx), dtype=np.uint32)
        if frac_t < 0.45:
            n_sub = max(1, int((frac_t / 0.45) * min(len(stream), 3000)))
            for h in stream[:n_sub]:
                if h[4] == 1:  # InLens
                    prog_mat[h[2], h[3]] += 1
            title_r = f"+1 Counting Replay ({n_sub} single hits)"
        else:
            fnum = s_keys[min(len(s_keys) - 1, int(((frac_t - 0.45) / 0.55) * len(s_keys)))] if s_keys else cond0["frames_completed"]
            prog_mat = np.asarray(snaps[str(fnum)]["InLens_Total"], dtype=np.uint32).reshape(ny, nx) if str(fnum) in snaps else np.asarray(cond0["final_counts"]["InLens_Total"], dtype=np.uint32).reshape(ny, nx)
            title_r = f"Frame {fnum}/{cond0['frames_completed']} | sum={int(prog_mat.sum()):,}"
    else:
        prog_mat = np.asarray(cond0["final_counts"]["InLens_Total"], dtype=np.uint32).reshape(ny, nx)
        title_r = f"Final +1 Count Matrix ({int(prog_mat.sum()):,} e⁻)"

    ax_r.imshow(prog_mat, cmap="gray", vmin=0, vmax=max(1, int(np.percentile(prog_mat, 99.5)) if prog_mat.max() > 0 else 1))
    ax_r.set_title(title_r, color="#34d399", fontsize=9.5, fontweight="bold")
    ax_r.set_xticks([])
    ax_r.set_yticks([])

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    im = Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    return im


def render_storyboard_and_gif(
    payload: dict[str, Any],
    out_storyboard_png: Path,
    out_gif: Path,
) -> tuple[Path, Path]:
    cards = [_render_single_stage_card_img(payload, idx, 0.92, width=640, height=360) for idx in range(7)]

    # Assemble 4x2 grid (7 cards + legend card)
    cols, rows = 2, 4
    cw, ch = 640, 360
    board = Image.new("RGB", (cols * cw, rows * ch), (8, 16, 28))
    for i, cimg in enumerate(cards):
        board.paste(cimg, ((i % cols) * cw, (i // cols) * ch))
    board.save(out_storyboard_png)

    # Assemble animated GIF cycling through key physics stages & +1 accumulation
    gif_frames: list[Image.Image] = []
    sequence = [
        (0, 0.35), (0, 0.75),
        (1, 0.35), (1, 0.85),
        (2, 0.35), (2, 0.70), (2, 1.00),
        (3, 0.95), (4, 0.95),
        (5, 0.50), (5, 0.98),
        (6, 0.15), (6, 0.32), (6, 0.62), (6, 0.98),
    ]
    for st_i, ft in sequence:
        gif_frames.append(_render_single_stage_card_img(payload, st_i, ft, width=760, height=430))
    gif_frames[0].save(
        out_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=520,
        loop=0,
        optimize=True,
    )
    return out_storyboard_png, out_gif


def build_all_from_raw(
    *,
    raw_dir: Path,
    out_dir: Path,
    drive_sync_dir: Path | None = None,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload, h5_bundle = load_case05_raw_sources(raw_dir)

    audit_png = render_4panel_trajectory_and_counting_audit(
        payload,
        h5_bundle,
        out_dir / "Case05_Trajectory_and_SingleElectron_Audit.png",
    )
    storyboard_png, overview_gif = render_storyboard_and_gif(
        payload,
        out_dir / "Case05_7Stage_Storyboard_Audit.png",
        out_dir / "Case05_SEM_Formation_Overview.gif",
    )
    anim_html = render_case05_html(
        payload,
        out_dir / "Case05_SEM_Image_Formation_Animation.html",
    )

    if drive_sync_dir is not None:
        sync_dir = Path(drive_sync_dir)
        sync_dir.mkdir(parents=True, exist_ok=True)
        write_bytes_inplace_preserve_drive_id(sync_dir / "raw_data_verification_preview.png", audit_png)
        write_bytes_inplace_preserve_drive_id(sync_dir / "Case05_SEM_Image_Formation_Animation.html", anim_html)

    print(
        f"[Rendered Case 05 Suite from Raw]\n"
        f"  Audit PNG : {audit_png} ({audit_png.stat().st_size / 1e3:.1f} KB)\n"
        f"  Board PNG : {storyboard_png} ({storyboard_png.stat().st_size / 1e3:.1f} KB)\n"
        f"  GIF       : {overview_gif} ({overview_gif.stat().st_size / 1e3:.1f} KB)\n"
        f"  HTML      : {anim_html} ({anim_html.stat().st_size / 1e3:.1f} KB)",
        flush=True,
    )
    return {
        "audit_png": audit_png,
        "storyboard_png": storyboard_png,
        "gif": overview_gif,
        "html": anim_html,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot static trajectory/+1-counting audits, storyboard/GIF, and interactive HTML from Case 05 raw HDF5/payload."
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with case05_electron_lifehistory.h5 / payload.json.gz.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG/GIF/HTML deliverables.")
    parser.add_argument(
        "--drive-sync-dir",
        type=Path,
        default=None,
        help="Optional Google Drive sync dir for in-place raw_data_verification_preview.png & HTML update.",
    )
    args = parser.parse_args()
    build_all_from_raw(raw_dir=args.raw_dir, out_dir=args.out_dir, drive_sync_dir=args.drive_sync_dir)


if __name__ == "__main__":
    main()
