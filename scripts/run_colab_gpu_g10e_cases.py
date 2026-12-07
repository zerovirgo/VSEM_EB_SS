"""Colab GPU / Multi-Case Runner for SEMVision G10e 3D Specimen-Electron Interaction & CD-SEM Atlas.

Supports all 8 benchmark semiconductor & non-ideal 3D CD-SEM cases (`finfet`, `gaa`, `feol_har`,
`beol`, `sram_meol`, `sram_m0`, `feol_cdsem`, `beol_cdsem`) on Google Colab GPU runtimes
(`T4 / L4 24 GB VRAM / A100`) or multi-core CPUs via ``--backend auto`` and builds the standalone
`<6 MB` ``SEMVision_G10e_Atlas_Viewer.html`` + ``SEM_3D_Project_G10e`` bundle + 10-gate physics audit.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ALL_CASES: tuple[str, ...] = (
    "finfet",
    "gaa",
    "feol_har",
    "beol",
    "sram_meol",
    "sram_m0",
    "feol_cdsem",
    "beol_cdsem",
)

CASE_JSON_NAMES: dict[str, str] = {
    "finfet": "01_finfet.json",
    "gaa": "02_gaa.json",
    "feol_har": "03_feol_har.json",
    "beol": "04_beol.json",
    "sram_meol": "05_sram_meol.json",
    "sram_m0": "06_sram_m0.json",
    "feol_cdsem": "07_feol_cdsem.json",
    "beol_cdsem": "08_beol_cdsem.json",
}


def _detect_gpu_banner() -> str:
    """Return a concise CUDA / GPU summary string without requiring CUDA to be installed."""
    try:
        import cupy as cp  # type: ignore[import-not-found]

        n_dev = int(cp.cuda.runtime.getDeviceCount())
        if n_dev > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            name = props["name"].decode("utf-8", errors="replace") if isinstance(props["name"], bytes) else str(props["name"])
            vram_gb = props["totalGlobalMem"] / 1e9
            return f"CUDA GPU detected: {name} ({vram_gb:.1f} GB VRAM, {n_dev} device(s))"
    except Exception:
        pass
    try:
        from numba import cuda  # type: ignore[import-not-found]

        if cuda.is_available():
            dev = cuda.get_current_device()
            return f"Numba CUDA GPU detected: {dev.name}"
    except Exception:
        pass
    return "No CUDA GPU runtime detected locally — falling back cleanly to CPU / auto backend"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 1 or all 8 wide-FOV SEMVision G10e + CD-SEM cases on Colab GPU (--backend auto) or CPU"
    )
    parser.add_argument(
        "--case",
        default="all",
        choices=[*ALL_CASES, "all"],
        help="Target benchmark case or 'all' to build the 8-case combined G10e Atlas (default: all)",
    )
    parser.add_argument(
        "--mode",
        default="wide-workbench",
        choices=["wide-workbench", "legacy-benchmark"],
        help="'wide-workbench' runs 540x540 nm 4-condition + dense Point #0 IV pipeline (8 cases); 'legacy-benchmark' runs run_literature_benchmarks.py",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("outputs/g10e_colab_atlas"),
        help="Output directory for per-case JSONs, SEMVision_G10e_Atlas_Viewer.html, and SEM_3D_Project_G10e",
    )
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "cpu", "cudasim"])
    parser.add_argument("--high-res", action="store_true", help="Enable higher-resolution 2D micrograph sampling (recommended on Colab GPU)")
    parser.add_argument("--dose-scale", type=float, default=1.0)
    parser.add_argument("--vram-limit-gb", type=float, default=24.0)
    args = parser.parse_args()

    print(f"[Colab/GPU Status] {_detect_gpu_banner()}", flush=True)
    scripts_dir = Path(__file__).resolve().parent

    if args.mode == "legacy-benchmark" and args.case not in ("feol_cdsem", "beol_cdsem", "all"):
        bench_script = scripts_dir / "run_literature_benchmarks.py"
        cmd = [
            sys.executable,
            str(bench_script),
            "--case",
            args.case,
            "--out-root",
            str(args.out_root),
            "--backend",
            args.backend,
            "--chamber-model",
            "g10e",
            "--dose-scale",
            str(args.dose_scale),
            "--vram-limit-gb",
            str(args.vram_limit_gb),
        ]
        if args.high_res:
            cmd.append("--high-res")
        print(f"[Dispatch] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        return

    worker_script = scripts_dir / "run_g10e_wide_case_worker.py"
    merge_script = scripts_dir / "merge_g10e_wide_atlas.py"
    verify_script = scripts_dir / "verify_g10e_workbench_quality.py"
    cases_dir = args.out_root / "wide_cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    selected = list(ALL_CASES) if args.case == "all" else [args.case]
    for c_key in selected:
        out_json = cases_dir / CASE_JSON_NAMES[c_key]
        cmd = [
            sys.executable,
            str(worker_script),
            "--case",
            c_key,
            "--out-json",
            str(out_json),
            "--backend",
            args.backend,
            "--dose-scale",
            str(args.dose_scale),
            "--vram-limit-gb",
            str(args.vram_limit_gb),
        ]
        if args.high_res:
            cmd.append("--high-res")
        print(f"[Dispatch Worker] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    out_html = args.out_root / "SEMVision_G10e_Atlas_Viewer.html"
    out_proj = args.out_root / "SEM_3D_Project_G10e"
    merge_cmd = [
        sys.executable,
        str(merge_script),
        "--in-dir",
        str(cases_dir),
        "--out-html",
        str(out_html),
        "--out-project-dir",
        str(out_proj),
    ]
    print(f"[Dispatch Merge] {' '.join(merge_cmd)}", flush=True)
    subprocess.run(merge_cmd, check=True)

    verify_cmd = [
        sys.executable,
        str(verify_script),
        "--html",
        str(out_html),
        "--expected-cases",
        str(len(selected)),
    ]
    print(f"[Dispatch 10-Gate Audit] {' '.join(verify_cmd)}", flush=True)
    subprocess.run(verify_cmd, check=True)


if __name__ == "__main__":
    main()
