---
name: vsem-subagent-colab-gpu-orchestration
description: Orchestrate parallel subagents, Google Colab T4/L4/A100 GPU chunked Monte Carlo offloading, live browser WebGL verification, independent peer-review subagent consensus, and zero-secret GitHub commits for VSEM_EB_SS.
---

# VSEM Subagent Parallelization, Colab GPU Offloading & Peer-Review Orchestration Skill

Use this skill whenever coordinating multi-case `VSEM_EB_SS` simulations across subagents, offloading high-dose GPU workloads to Google Colab (`T4 / L4 24 GB VRAM / A100`), verifying the 3D/2D WebGL workbench in a headless/remote VM browser, or preparing peer-reviewed commits to `https://github.com/zerovirgo/VSEM_EB_SS`.

## 1. Parallel Subagent & `/swarm` Wave Protocol (`invoke_subagent` / `swarm`)

1. **Workspace & Model Rules**:
   - Always pass `Workspace: "inherit"` (branched/shared workspaces are unsupported in remote devboxes) and `Model: "inherit"` (or omit `model` in `/swarm`) for simulation/review/docs workers (`Model: "flash"` for `browser` subagents).
2. **Strict Disjoint File Ownership (`invoke_subagent` & `/swarm`)**:
   - Freeze shared Python modules (`src/vsem_eb_ss/...` and `scripts/run_g10e_wide_case_worker.py`) and verify syntax + unit tests **before** launching worker waves.
   - Assign **strictly disjoint file ownership** to every worker: 1 worker per benchmark case writing exclusively to its own output JSON (`01_finfet.json` .. `08_beol_cdsem.json`) and preview PNG, and dedicated documentation/verification workers owning disjoint file lists without touching `src/`, `scripts/`, `notebooks/`, or `tests/`.
   - Run `scripts/merge_g10e_wide_atlas.py` in a single coordinator/merger pass only after all case wave workers complete.
3. **2-vCPU Remote VM Healthcheck Stability Rule (`NUMBA_NUM_THREADS=1 nice -n 15`)**:
   - On 2-vCPU remote devboxes, uncapped multi-threaded Numba `@njit` MC workers running simultaneously peg 100% of all cores and can starve the container healthcheck/heartbeat daemon.
   - **Mandatory safeguard**: Always prefix heavy CPU Numba MC commands and pytest runs with `NUMBA_NUM_THREADS=1 nice -n 15`, schedule **at most 2 concurrent MC workers per wave** (or **1 worker at a time** / Google Colab GPU for high-triangle `>6,000`-face `TessellatedMesh` CD-SEM cases at fine MC grids) so CPU sharing never starves VM healthchecks or exceeds the `600 s` command timeout.
4. **Reactive Wakeup (Never Poll in a Loop)**:
   - After `invoke_subagent` (or `post_message` + `swarm_wait` inside an active `/swarm`), continue independent authoring/testing work or end your tool turn; waiting costs zero tokens and the host automatically wakes you when workers report back.

---

## 2. Google Colab GPU (`T4 / L4 24 GB / A100`) Offloading Guide

When running high-resolution (`>= 128×128` to `512×512`) or ultra-high-dose (`>= 200–1,000 PE/px`) raw Monte Carlo scans where CPU runtime would exceed a few minutes:

1. **Zero-Credential Setup on Google Colab**:
   ```python
   import subprocess, sys
   subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/zerovirgo/VSEM_EB_SS.git"])
   subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "cupy-cuda12x"])
   ```
   - For private forks, load `GH_TOKEN` at runtime via `google.colab.userdata.get("GH_TOKEN")` — **never** embed credentials in URLs or notebook outputs.
2. **OOM-Safe 24 GB VRAM Chunked Execution**:
   - Use `--backend auto` (or `--backend cuda`) with `--high-res`, `--dose-scale`, and `--vram-limit-gb 24.0` in `scripts/run_colab_gpu_g10e_cases.py` or `scripts/run_g10e_wide_case_worker.py`, or open [`notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb`](../../notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb) (`run_chunked_pipeline`).
   - `VRAMBudgetConfig` + `plan_vram_batches` + `run_chunked_pipeline` (`src/vsem_eb_ss/pipeline/chunked.py`) split primary electron packets into OOM-safe CUDA wavefront sub-batches while accumulating `DetectorSimHit` and `ChargingSolver` state seamlessly across chunks.
   - Locally on CPU-only machines, validate CUDA kernel code paths anytime via `NUMBA_ENABLE_CUDASIM=1 pytest tests/unit/test_m4_transport_beam.py`.
3. **Avoid Full-Grid Transient 3D Poisson Timeouts on CPU Workers**:
   - On CPU VMs, run a coarse `12×12` (`20×20×18` FDM grid, `~4 s`) `ChargingSolver` pre-charge pass to obtain genuine 3D electrostatic field slices (`field_slice`), combined with triangle-rasterized floating-conductor steady-state retarding barriers (`_extract_pvc_barrier_map_V`). Reserve full-frame transient per-pixel 3D Poisson stepping for Colab GPU notebooks (`notebooks/02_charging_vc_and_acc.ipynb`).

---

## 3. Live WebGL Browser Verification & Daemon Hygiene

1. **Remote VM Localhost Rule**:
   - Servers started in the cloud VM are **unreachable from the user's local browser via `localhost`**. Prefer standalone `.html` artifacts in the conversation artifact directory (`SEMVision_G10e_Atlas_Viewer.html`, `UserFacing: true`) so the user can preview with 1 click in the Artifact pane.
2. **Ephemeral Server Lifecycle for `browser` Subagent Audits**:
   - Start a temporary HTTP server on an unused port (`python3 -m http.server 8766`, `IsDaemon: true`), immediately delegate live DOM/WebGL/Canvas inspection to the `browser` subagent (`Model: "flash"`), verify `BROWSER_HOST_FACTS` + `0` console errors, and **immediately terminate the daemon (`manage_task(Action="kill")`)** when verification finishes so `0` background tasks remain running.

---

## 4. Independent Peer-Review Subagent Consensus & GitHub Push Hygiene

1. **Mandatory Peer Review Before Commit**:
   - Spawn an independent Reviewer subagent (`TypeName: "self"`, `Role: "Architecture & Physics Peer Reviewer"`, `Workspace: "inherit"`) to audit all changed code, tests, `AGENTS.md`, and `skills/*/SKILL.md`.
   - Discuss concrete findings via `send_message`, apply agreed refinements, and record explicit consensus before `git commit`.
2. **Security, `.gitignore` & `gh` CLI Rules**:
   - Keep `.agents/` in `.gitignore` untouched (enforced by `tests/unit/test_m1_foundation_materials.py` and e2e security tests); track repository skills under `skills/<skill-name>/SKILL.md`.
   - Never create files matching `*token*`, `*secret*`, `*cookie*`, or `*credential*`, and always run `.venv/bin/python scripts/check_secrets.py` (must report `0 findings`).
   - Run `git` and `gh` as **separate** shell commands (never chain `gh ... && git ...` on one command line). If direct push to `main` is policy-restricted, push a feature branch and open/merge a PR via `gh pr create`.
