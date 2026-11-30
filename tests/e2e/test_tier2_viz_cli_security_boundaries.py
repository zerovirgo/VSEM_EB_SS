"""Tier 2 E2E tests — Visualization, CLI, and Security Boundary / Negative Cases.

Covers Plotly 3D LOD subsampling on 5,000 tracks, missing trajectory handling,
secret scanner detection of dynamically assembled synthetic tokens, CLI invalid
arguments, and all-zero/saturated 2D image export stability.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.tier2


def test_t2_plotly_3d_lod_subsampling_large_trajectory_set(flat_si_wafer_geo: Any) -> None:
    """Feature #29: Plotly 3D LOD subsampling caps large 5,000-track inputs without stalling."""
    import time

    import numpy as np

    from vsem_eb_ss.core.schema import ParticleSpecies, SimTrack
    from vsem_eb_ss.viz.scene3d import build_3d_scene

    pts = np.linspace(0.0, 20.0, 20)
    base_traj = np.column_stack([pts, np.zeros_like(pts), 50.0 - pts])
    tracks = [
        SimTrack(
            track_id=i,
            parent_track_id=-1,
            event_id=i,
            generation=0,
            species=ParticleSpecies.PE,
            origin_volume_id=0,
            initial_energy_eV=1000.0,
            exit_energy_eV=0.0,
            path_length_nm=20.0,
            flags=0,
            traj_pos_nm=base_traj,
        )
        for i in range(5000)
    ]

    t0 = time.perf_counter()
    fig = build_3d_scene(geometry=flat_si_wafer_geo, tracks=tracks, max_tracks=500)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"LOD 3D scene build took too long: {elapsed:.2f} s"
    # Total plotted trajectory points must be strictly below raw 5000 * 20 = 100,000 points
    scatter_pts = sum(
        len(tr.x) for tr in fig.data if getattr(tr, "type", "") == "scatter3d" and getattr(tr, "x", None) is not None
    )
    assert scatter_pts < 50000, f"LOD subsampling did not cap trajectory points: {scatter_pts}"


def test_t2_viz_missing_trajectories_warns_or_handles_gracefully(flat_si_wafer_geo: Any) -> None:
    """Feature #29: Passing SimTracks with traj_pos_nm=None renders cleanly without crashing."""
    import plotly.graph_objects as go

    from vsem_eb_ss.core.schema import ParticleSpecies, SimTrack
    from vsem_eb_ss.viz.scene3d import build_3d_scene

    tracks = [
        SimTrack(
            track_id=1,
            parent_track_id=-1,
            event_id=0,
            generation=0,
            species=ParticleSpecies.PE,
            origin_volume_id=0,
            initial_energy_eV=1000.0,
            exit_energy_eV=0.0,
            path_length_nm=10.0,
            flags=0,
            traj_pos_nm=None,
        )
    ]
    with warnings.catch_warnings(record=True):
        fig = build_3d_scene(geometry=flat_si_wafer_geo, tracks=tracks)
    assert isinstance(fig, go.Figure)


def test_t2_secret_scanner_detects_synthetic_token_patterns(repo_root: Path, tmp_path: Path) -> None:
    """Feature #1: scripts/check_secrets.py exits non-zero and flags synthetic tokens in .py & .ipynb."""
    scanner = repo_root / "scripts" / "check_secrets.py"
    assert scanner.is_file(), "scripts/check_secrets.py missing"

    # Assemble synthetic fake tokens dynamically so this test file contains zero secret literals
    fake_gh = "gh" + "p_" + ("A" * 36)
    fake_gcp = "AI" + "za" + ("B" * 35)

    bad_py = tmp_path / "leaked_example.py"
    bad_py.write_text(f'TOKEN = "{fake_gh}"\n', encoding="utf-8")

    bad_nb = tmp_path / "leaked_notebook.ipynb"
    nb_obj = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": [f'API_KEY = "{fake_gcp}"\n'],
                "outputs": [],
                "execution_count": None,
            }
        ],
    }
    bad_nb.write_text(json.dumps(nb_obj), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(scanner), str(tmp_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, "check_secrets.py failed to catch synthetic leaked tokens!"
    combined = proc.stdout + proc.stderr
    assert "leaked_example.py" in combined or "leaked_notebook.ipynb" in combined


def test_t2_cli_invalid_arguments_and_missing_config_nonzero_exit(repo_root: Path) -> None:
    """Feature #30: CLI returns non-zero exit code with informative stderr on invalid args/missing config."""
    proc_bad_flag = subprocess.run(
        [sys.executable, "-m", "vsem_eb_ss.cli", "--invalid-flag-xyz"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_flag.returncode != 0
    assert len(proc_bad_flag.stderr.strip()) > 0

    proc_missing_cfg = subprocess.run(
        [sys.executable, "-m", "vsem_eb_ss.cli", "--config", "/nonexistent/vsem_missing_config.yaml"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing_cfg.returncode != 0
    assert len((proc_missing_cfg.stderr + proc_missing_cfg.stdout).strip()) > 0


def test_t2_2d_image_viewer_handles_all_zero_and_saturated_channels(artifact_dir: Path) -> None:
    """Feature #29: 2D viewer & 16-bit TIFF/PNG export handle all-zero and saturated channels cleanly."""
    import numpy as np

    from vsem_eb_ss.core.schema import SEMImage
    from vsem_eb_ss.viz.image2d import export_sem_png, export_sem_tiff16

    sem_img = SEMImage(
        channels={
            "ZERO": np.zeros((8, 8), dtype=np.uint16),
            "SAT": np.full((8, 8), 65535, dtype=np.uint16),
        },
        pixel_size_nm=2.0,
        dwell_time_ns=50.0,
        scan_rate_MHz=20.0,
        frame_count=1,
        snr_by_channel={"ZERO": 0.0, "SAT": 0.0},
        dqe_by_channel={"ZERO": 0.0, "SAT": 0.0},
        metadata={},
    )

    for ch in ("ZERO", "SAT"):
        t_path = artifact_dir / f"{ch.lower()}.tiff"
        p_path = artifact_dir / f"{ch.lower()}.png"
        export_sem_tiff16(sem_img, ch, t_path)
        export_sem_png(sem_img, ch, p_path)
        assert t_path.is_file() and t_path.stat().st_size > 0
        assert p_path.is_file() and p_path.stat().st_size > 0
