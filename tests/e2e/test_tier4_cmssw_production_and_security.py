"""Tier 4 E2E Scenario 6 — Full CMSSW Production Pipeline, Multi-Format Export & Security/Colab Hygiene.

Validates complete GEN->SIM->HIT->DIGI->RECO production execution, round-trip
persistence (.root, .h5, .parquet), 3D/2D visual artifact export (.html, .stl,
16-bit .tiff), CLI execution, secret scanner hygiene, and Colab notebooks.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.tier4


def test_t4_scenario6_full_cmssw_production_and_exports(
    etd_se_config: dict[str, Any],
    ssd_bse_config: dict[str, Any],
    artifact_dir: Path,
) -> None:
    """Scenario 6a: Full CMSSW 5-stage production run + .root/.h5/.parquet/.html/.stl/.tiff exports."""
    import h5py
    import numpy as np
    import pyarrow.parquet as pq
    import trimesh
    import uproot
    from PIL import Image
    from tests.e2e.helpers import (
        assert_no_secrets_in_text,
        assert_valid_genealogy,
        make_beam_config,
        make_scan_config,
    )

    from vsem_eb_ss.detectors.bse_ssd import SSDBSEDetector
    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.geometry.semiconductor import FinFET
    from vsem_eb_ss.pipeline.io import load_root, save_hdf5, save_parquet, save_root
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline
    from vsem_eb_ss.viz.exporters import export_geometry_meshes
    from vsem_eb_ss.viz.image2d import export_sem_tiff16
    from vsem_eb_ss.viz.scene3d import build_3d_scene, export_scene_html

    geo = FinFET(fin_width_nm=15.0, fin_height_nm=30.0, include_chamber=True).build()
    scan_cfg = make_scan_config(nx=8, ny=8, pixel_size_nm=5.0, dwell_time_ns=25.0, frame_count=1)
    beam_cfg = make_beam_config(energy_eV=2000.0, beam_current_pA=50.0)

    out = SimulationPipeline().run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_cfg,
            scan_config=scan_cfg,
            detectors=[ETDDetector(**etd_se_config), SSDBSEDetector(**ssd_bse_config)],
            record_trajectories=True,
            backend="cpu",
            seed=4601,
        )
    )
    assert_valid_genealogy(out.sim_result.tracks)

    # 1) Columnar persistence: .root, .h5, .parquet
    root_p = artifact_dir / "production.root"
    h5_p = artifact_dir / "production.h5"
    pq_p = artifact_dir / "production_hits.parquet"
    save_root(root_p, out.sim_result, out.sem_image)
    save_hdf5(h5_p, out.sim_result, out.sem_image)
    save_parquet(pq_p, out.sim_result.detector_hits)

    with uproot.open(root_p) as rf:
        assert len(rf.keys()) > 0
    assert load_root(root_p) is not None

    with h5py.File(h5_p, "r") as hf:
        assert len(hf.keys()) > 0

    tbl = pq.read_table(pq_p)
    assert tbl.num_rows == len(out.sim_result.detector_hits)

    # 2) Interactive 3D Plotly HTML & 3D STL mesh export
    html_p = artifact_dir / "production_3d.html"
    stl_p = artifact_dir / "production_wafer.stl"
    fig = build_3d_scene(geometry=geo, tracks=out.sim_result.tracks, max_tracks=200)
    export_scene_html(fig, html_p)
    export_geometry_meshes(geo, stl_p)

    assert html_p.is_file() and html_p.stat().st_size > 0
    assert_no_secrets_in_text(html_p.read_text(encoding="utf-8"), str(html_p))
    assert stl_p.is_file() and stl_p.stat().st_size > 0
    assert trimesh.load(stl_p) is not None

    # 3) Calibrated 16-bit TIFF micrograph export
    first_ch = next(iter(out.sem_image.channels.keys()))
    tiff_p = artifact_dir / "production_micrograph.tiff"
    export_sem_tiff16(out.sem_image, first_ch, tiff_p)
    arr_tiff = np.asarray(Image.open(tiff_p))
    assert arr_tiff.dtype == np.uint16
    assert arr_tiff.shape == (8, 8)


def test_t4_scenario6_cli_secrets_and_colab_notebook_hygiene(repo_root: Path) -> None:
    """Scenario 6b: CLI --help, scripts/check_secrets.py, .gitignore, and all 4 Colab notebooks pass hygiene."""
    from tests.e2e.helpers import assert_no_secrets_in_text

    # 1) CLI help
    cli_proc = subprocess.run(
        [sys.executable, "-m", "vsem_eb_ss.cli", "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, f"CLI --help failed:\n{cli_proc.stderr}"

    # 2) Automated secret scanner across repo
    sec_proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "check_secrets.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert sec_proc.returncode == 0, (
        f"scripts/check_secrets.py failed:\nSTDOUT:\n{sec_proc.stdout}\nSTDERR:\n{sec_proc.stderr}"
    )

    # 3) .gitignore security coverage
    gi_text = (repo_root / ".gitignore").read_text(encoding="utf-8")
    for pat in (".agents/", ".env", "*token*", "*secret*", ".venv/", "*.pem", "*.key"):
        assert pat in gi_text, f"Missing .gitignore rule: {pat}"

    # 4) All 4 Colab notebooks: valid JSON, public HTTPS URL, zero secrets
    nb_names = [
        "01_quickstart_sem_gpu.ipynb",
        "02_charging_vc_and_acc.ipynb",
        "03_root_cmssw_detector_analysis.ipynb",
        "04_3d_wafer_and_trajectories.ipynb",
    ]
    for nb_name in nb_names:
        nb_path = repo_root / "notebooks" / nb_name
        assert nb_path.is_file(), f"Missing notebook {nb_name}"
        raw = nb_path.read_text(encoding="utf-8")
        assert_no_secrets_in_text(raw, nb_name)
        nb = json.loads(raw)
        assert nb.get("nbformat", 0) >= 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) > 0
        src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "https://github.com/zerovirgo/VSEM_EB_SS.git" in src
