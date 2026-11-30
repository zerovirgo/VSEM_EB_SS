"""Tier 1 E2E tests — Colab-Native 3D/2D Visualization, Mesh Export, CLI & Colab Notebooks.

Covers PROJECT.md Features #29–#30 (plus Feature #1 notebook hygiene).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.tier1


def test_t1_plotly_3d_scene_geometry_trajectories_and_field_slices(
    flat_si_wafer_geo: Any,
    artifact_dir: Path,
) -> None:
    """Feature #29: Plotly 3D scene renders geometry, trajectories, and potential slices to HTML."""
    import numpy as np
    import plotly.graph_objects as go
    from tests.e2e.helpers import assert_no_secrets_in_text, make_primary_events

    from vsem_eb_ss.transport.engine import TransportEngine
    from vsem_eb_ss.viz.scene3d import build_3d_scene, export_scene_html

    events = make_primary_events(n_events=15, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))
    res = TransportEngine(seed=7).run(
        flat_si_wafer_geo, events, record_trajectories=True, backend="cpu"
    )
    pot_3d = np.linspace(-1.0, 2.0, 8 * 8 * 8).reshape((8, 8, 8))

    fig = build_3d_scene(geometry=flat_si_wafer_geo, tracks=res.tracks, potential_3d_V=pot_3d)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2

    html_path = artifact_dir / "scene3d.html"
    export_scene_html(fig, html_path)
    assert html_path.is_file() and html_path.stat().st_size > 0
    assert_no_secrets_in_text(html_path.read_text(encoding="utf-8"), str(html_path))


def test_t1_mesh_and_trajectory_export_stl_obj_glb_vtp_html(
    flat_si_wafer_geo: Any,
    artifact_dir: Path,
) -> None:
    """Feature #29: Exporters write reloadable .stl, .obj, .glb, .vtp, and .html artifacts."""
    import trimesh
    from tests.e2e.helpers import make_primary_events

    from vsem_eb_ss.transport.engine import TransportEngine
    from vsem_eb_ss.viz.exporters import export_geometry_meshes, export_trajectories_vtp
    from vsem_eb_ss.viz.scene3d import build_3d_scene, export_scene_html

    events = make_primary_events(n_events=10, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))
    res = TransportEngine(seed=8).run(
        flat_si_wafer_geo, events, record_trajectories=True, backend="cpu"
    )

    stl_path = artifact_dir / "wafer.stl"
    obj_path = artifact_dir / "wafer.obj"
    glb_path = artifact_dir / "wafer.glb"
    vtp_path = artifact_dir / "tracks.vtp"
    html_path = artifact_dir / "tracks.html"

    export_geometry_meshes(flat_si_wafer_geo, stl_path)
    export_geometry_meshes(flat_si_wafer_geo, obj_path)
    export_geometry_meshes(flat_si_wafer_geo, glb_path)
    export_trajectories_vtp(res.tracks, vtp_path)
    fig = build_3d_scene(geometry=flat_si_wafer_geo, tracks=res.tracks)
    export_scene_html(fig, html_path)

    for p in (stl_path, obj_path, glb_path, vtp_path, html_path):
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty export: {p}"

    for mesh_path in (stl_path, obj_path, glb_path):
        loaded = trimesh.load(mesh_path)
        assert loaded is not None


def test_t1_2d_calibrated_sem_viewer_and_16bit_tiff_png_export(artifact_dir: Path) -> None:
    """Feature #29: 2D calibrated SEM viewer exports 16-bit TIFF and annotated PNG."""
    import numpy as np
    from PIL import Image

    from vsem_eb_ss.core.schema import SEMImage
    from vsem_eb_ss.viz.image2d import export_sem_png, export_sem_tiff16

    data = np.linspace(1000, 50000, 64, dtype=np.uint16).reshape((8, 8))
    sem_img = SEMImage(
        channels={"SE_ETD": data},
        pixel_size_nm=2.0,
        dwell_time_ns=50.0,
        scan_rate_MHz=20.0,
        frame_count=1,
        snr_by_channel={"SE_ETD": 15.0},
        dqe_by_channel={"SE_ETD": 0.6},
        metadata={"energy_eV": 1000.0},
    )

    tiff_path = artifact_dir / "micrograph.tiff"
    png_path = artifact_dir / "micrograph.png"
    export_sem_tiff16(sem_img, "SE_ETD", tiff_path)
    export_sem_png(sem_img, "SE_ETD", png_path)

    assert tiff_path.is_file() and tiff_path.stat().st_size > 0
    assert png_path.is_file() and png_path.stat().st_size > 0

    reloaded_tiff = np.asarray(Image.open(tiff_path))
    assert reloaded_tiff.dtype == np.uint16
    assert reloaded_tiff.shape == (8, 8)

    with Image.open(png_path) as im_png:
        assert im_png.size[0] > 0 and im_png.size[1] > 0


def test_t1_cli_vsem_sim_help_and_minimal_run(repo_root: Path, artifact_dir: Path) -> None:
    """Feature #30: CLI entry point supports --help and executes a minimal fast simulation."""
    help_proc = subprocess.run(
        [sys.executable, "-m", "vsem_eb_ss.cli", "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, f"CLI --help failed:\n{help_proc.stderr}"
    assert "vsem" in (help_proc.stdout + help_proc.stderr).lower() or "usage" in help_proc.stdout.lower()

    run_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vsem_eb_ss.cli",
            "--preset",
            "quickstart",
            "--output-dir",
            str(artifact_dir),
            "--nx",
            "4",
            "--ny",
            "4",
            "--backend",
            "cpu",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"CLI minimal run failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}"
    produced = list(artifact_dir.rglob("*"))
    assert any(p.is_file() and p.stat().st_size > 0 for p in produced), "CLI produced no output files"


def test_t1_colab_notebooks_valid_json_public_url_zero_secrets(repo_root: Path) -> None:
    """Features #1, #30: All 4 Colab GPU notebooks are valid JSON with public URL and zero secrets."""
    from tests.e2e.helpers import assert_no_secrets_in_text

    expected = [
        "01_quickstart_sem_gpu.ipynb",
        "02_charging_vc_and_acc.ipynb",
        "03_root_cmssw_detector_analysis.ipynb",
        "04_3d_wafer_and_trajectories.ipynb",
    ]
    nb_dir = repo_root / "notebooks"
    for nb_name in expected:
        nb_path = nb_dir / nb_name
        assert nb_path.is_file(), f"Missing Colab notebook: {nb_path}"
        raw_text = nb_path.read_text(encoding="utf-8")
        assert_no_secrets_in_text(raw_text, nb_name)

        nb = json.loads(raw_text)
        assert nb.get("nbformat", 0) >= 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 2

        full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "https://github.com/zerovirgo/VSEM_EB_SS.git" in full_src, (
            f"{nb_name} missing public HTTPS clone/install URL"
        )


def test_t1_readme_and_colab_badges_present(repo_root: Path) -> None:
    """Feature #30: README.md exists, has Open-in-Colab badges, and documents security hygiene."""
    from tests.e2e.helpers import assert_no_secrets_in_text

    readme_path = repo_root / "README.md"
    assert readme_path.is_file(), "README.md missing"
    text = readme_path.read_text(encoding="utf-8")
    assert len(text.strip()) > 100
    assert "colab.research.google.com/github/zerovirgo/VSEM_EB_SS" in text
    assert "check_secrets" in text or "security" in text.lower()
    assert_no_secrets_in_text(text, "README.md")
