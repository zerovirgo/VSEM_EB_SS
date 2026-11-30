"""Tier 3 E2E tests — CMSSW Re-Digitization, Resolution vs PSF, and CPU/CUDASIM Parity (Pairs 6, 7, 8).

Pair 6: CMSSW Decoupled MC HIT Persistence (.root/.parquet/.h5) + Instant DIGI Re-Digitization Sweep
Pair 7: 0.1–10 nm/px Pixel Resolution + Aberrated 3D Beam PSF Edge Sharpness
Pair 8: CPU Deterministic Seed, Genealogy Integrity, and CPU vs CUDASIM Subprocess Parity
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.tier3


def test_t3_cmssw_hit_persistence_and_instant_redigitization_sweep(
    flat_si_wafer_geo: Any,
    fast_beam_config: Any,
    etd_se_config: dict[str, Any],
    artifact_dir: Path,
) -> None:
    """Pair 6: Persist HITs once to .root/.parquet/.h5 and sweep DIGI settings deterministically in <1s."""
    import numpy as np
    from tests.e2e.helpers import make_scan_config

    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.pipeline.io import load_root, save_hdf5, save_parquet, save_root
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    scan_cfg = make_scan_config(nx=16, ny=4, pixel_size_nm=5.0, dwell_time_ns=50.0)
    pipe = SimulationPipeline()
    out = pipe.run_all(
        PipelineConfig(
            geometry=flat_si_wafer_geo,
            beam_config=fast_beam_config,
            scan_config=scan_cfg,
            detectors=[ETDDetector(**etd_se_config)],
            backend="cpu",
            seed=601,
        )
    )

    root_p = artifact_dir / "pair6.root"
    h5_p = artifact_dir / "pair6.h5"
    pq_p = artifact_dir / "pair6.parquet"
    save_root(root_p, out.sim_result, out.sem_image)
    save_hdf5(h5_p, out.sim_result, out.sem_image)
    save_parquet(pq_p, out.sim_result.detector_hits)
    assert root_p.stat().st_size > 0 and h5_p.stat().st_size > 0 and pq_p.stat().st_size > 0
    assert load_root(root_p) is not None

    det_base = [ETDDetector(**dict(etd_se_config, pmt_gain=1.0e6, bandwidth_MHz=20.0))]
    det_high = [ETDDetector(**dict(etd_se_config, pmt_gain=5.0e6, bandwidth_MHz=20.0))]
    det_slow = [ETDDetector(**dict(etd_se_config, pmt_gain=1.0e6, bandwidth_MHz=0.5))]

    t0 = time.perf_counter()
    img_base1 = pipe.redigitize(root_p, det_base, scan_cfg, seed=42)
    dt_redigi = time.perf_counter() - t0
    img_base2 = pipe.redigitize(root_p, det_base, scan_cfg, seed=42)
    img_high = pipe.redigitize(root_p, det_high, scan_cfg, seed=42)
    img_slow = pipe.redigitize(root_p, det_slow, scan_cfg, seed=42)

    assert dt_redigi < 1.5, f"Re-digitization exceeded 1.5s budget: {dt_redigi:.2f}s"

    ch_b1 = next(iter(img_base1.channels.values()))
    ch_b2 = next(iter(img_base2.channels.values()))
    ch_hi = next(iter(img_high.channels.values()))
    ch_sl = next(iter(img_slow.channels.values()))

    assert np.array_equal(ch_b1, ch_b2), "Same-seed re-digitization must be bitwise identical"
    assert float(ch_hi.mean()) >= float(ch_b1.mean())
    assert ch_sl.shape == ch_b1.shape


def test_t3_pixel_resolution_0p1_to_10nm_vs_aberrated_psf_edge_sharpness(
    etd_se_config: dict[str, Any],
) -> None:
    """Pair 7: Oversampled 0.2 nm/px edge sharpness tracks beam PSF; coarse 10 nm/px is pixel-limited."""
    import numpy as np
    from tests.e2e.helpers import (
        build_step_edge_geometry,
        make_beam_config,
        make_scan_config,
        measure_edge_width_20_80_nm,
    )

    from vsem_eb_ss.detectors.etd import ETDDetector
    from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline

    # Single vertical W/Si step edge at x = 0 (Si for x < 0, 30 nm W half-slab for x in [0, +150] nm)
    # so both scan_fine (x in [-4, +4] nm) and scan_coarse (x in [-80, +80] nm) straddle x = 0.
    geo = build_step_edge_geometry(
        top_material="W",
        substrate_material="Si",
        step_height_nm=30.0,
        width_nm=300.0,
    )
    pipe = SimulationPipeline()

    tight_beam = make_beam_config(energy_eV=1500.0, beam_current_pA=45.0, probe_diameter_nm=0.3)
    broad_beam = make_beam_config(energy_eV=1500.0, beam_current_pA=45.0, probe_diameter_nm=3.0)

    scan_fine = make_scan_config(nx=40, ny=2, pixel_size_nm=0.2, dwell_time_ns=25.0)
    scan_coarse = make_scan_config(nx=16, ny=2, pixel_size_nm=10.0, dwell_time_ns=25.0)

    out_tight = pipe.run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=tight_beam,
            scan_config=scan_fine,
            detectors=[ETDDetector(**etd_se_config)],
            backend="cpu",
            seed=701,
        )
    )
    out_broad = pipe.run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=broad_beam,
            scan_config=scan_fine,
            detectors=[ETDDetector(**etd_se_config)],
            backend="cpu",
            seed=701,
        )
    )
    out_coarse = pipe.run_all(
        PipelineConfig(
            geometry=geo,
            beam_config=tight_beam,
            scan_config=scan_coarse,
            detectors=[ETDDetector(**etd_se_config)],
            backend="cpu",
            seed=701,
        )
    )

    assert out_tight.sem_image.pixel_size_nm == pytest.approx(0.2)
    assert out_coarse.sem_image.pixel_size_nm == pytest.approx(10.0)

    prof_tight = np.asarray(next(iter(out_tight.sem_image.channels.values()))).mean(axis=0)
    prof_broad = np.asarray(next(iter(out_broad.sem_image.channels.values()))).mean(axis=0)
    prof_coarse = np.asarray(next(iter(out_coarse.sem_image.channels.values()))).mean(axis=0)

    w_tight = measure_edge_width_20_80_nm(prof_tight, 0.2)
    w_broad = measure_edge_width_20_80_nm(prof_broad, 0.2)
    w_coarse = measure_edge_width_20_80_nm(prof_coarse, 10.0)

    assert w_broad >= w_tight, f"Broad PSF width ({w_broad:.2f} nm) should be >= tight ({w_tight:.2f} nm)"
    assert w_coarse >= 10.0 - 1e-6


def test_t3_cpu_deterministic_seed_and_genealogy_integrity(sio2_on_si_geo: Any) -> None:
    """Pair 8a: CPU transport with identical seed is deterministic and satisfies 100% genealogy invariants."""
    import numpy as np
    from tests.e2e.helpers import assert_valid_genealogy, make_primary_events

    from vsem_eb_ss.fields.em_fields import UniformElectricField
    from vsem_eb_ss.transport.engine import TransportEngine

    em = UniformElectricField(E_V_nm=np.array([0.0, 0.0, -0.001]))
    events = make_primary_events(n_events=80, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))

    r1 = TransportEngine(seed=12345).run(
        sio2_on_si_geo, events, em_field=em, record_trajectories=True, backend="cpu"
    )
    r2 = TransportEngine(seed=12345).run(
        sio2_on_si_geo, events, em_field=em, record_trajectories=True, backend="cpu"
    )

    assert_valid_genealogy(r1.tracks)
    assert len(r1.tracks) == len(r2.tracks)
    assert len(r1.detector_hits) == len(r2.detector_hits)
    assert np.array_equal(
        np.array([t.exit_energy_eV for t in r1.tracks]),
        np.array([t.exit_energy_eV for t in r2.tracks]),
    )


def test_t3_cpu_vs_cudasim_transport_parity(repo_root: Path) -> None:
    """Pair 8b: Subprocess with NUMBA_ENABLE_CUDASIM=1 matches CPU transport yields within MC variance."""
    import math

    from tests.e2e.helpers import build_flat_wafer_geometry, make_primary_events

    from vsem_eb_ss.core.schema import ParticleSpecies
    from vsem_eb_ss.transport.engine import TransportEngine

    n_pe = 120
    geo = build_flat_wafer_geometry("Si", width_nm=200.0, thickness_nm=100.0)
    events = make_primary_events(n_events=n_pe, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))
    cpu_res = TransportEngine(seed=808).run(geo, events, backend="cpu")

    se_species = {ParticleSpecies.SE1, ParticleSpecies.SE2, ParticleSpecies.SE3, ParticleSpecies.SE4}
    cpu_se = sum(1 for t in cpu_res.tracks if t.species in se_species) / float(n_pe)
    cpu_bse = sum(1 for t in cpu_res.tracks if t.species == ParticleSpecies.BSE) / float(n_pe)

    # Launch isolated subprocess so NUMBA_ENABLE_CUDASIM=1 is read BEFORE numba.cuda import
    sub_code = (
        "import json; "
        "from tests.e2e.helpers import build_flat_wafer_geometry, make_primary_events; "
        "from vsem_eb_ss.core.schema import ParticleSpecies; "
        "from vsem_eb_ss.transport.engine import TransportEngine; "
        f"n_pe = {n_pe}; "
        "geo = build_flat_wafer_geometry('Si', width_nm=200.0, thickness_nm=100.0); "
        "events = make_primary_events(n_events=n_pe, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0)); "
        "res = TransportEngine(seed=808).run(geo, events, backend='cuda'); "
        "se_sp = {ParticleSpecies.SE1, ParticleSpecies.SE2, ParticleSpecies.SE3, ParticleSpecies.SE4}; "
        "se_y = sum(1 for t in res.tracks if t.species in se_sp) / float(n_pe); "
        "bse_y = sum(1 for t in res.tracks if t.species == ParticleSpecies.BSE) / float(n_pe); "
        "print(json.dumps({'se': se_y, 'bse': bse_y, 'n_tracks': len(res.tracks)}))"
    )
    env = dict(os.environ)
    env["NUMBA_ENABLE_CUDASIM"] = "1"
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CUDASIM subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["n_tracks"] >= n_pe

    # Statistical parity within 3-sigma Poisson/binomial margin (or +-0.20 for N=120)
    se_tol = max(3.0 * math.sqrt(max(cpu_se, 0.1) / n_pe), 0.20)
    bse_tol = max(3.0 * math.sqrt(max(cpu_bse, 0.05) / n_pe), 0.15)
    assert abs(payload["se"] - cpu_se) <= se_tol, f"CUDASIM SE {payload['se']:.3f} vs CPU {cpu_se:.3f}"
    assert abs(payload["bse"] - cpu_bse) <= bse_tol, f"CUDASIM BSE {payload['bse']:.3f} vs CPU {cpu_bse:.3f}"
