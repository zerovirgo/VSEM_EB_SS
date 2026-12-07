# VSEM_EB_SS

**GPU-Accelerated 3D Scanning Electron Microscope (SEM) & E-Beam Inspection (EBI) Semiconductor Simulator**

[![Open 01 Quickstart In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/01_quickstart_sem_gpu.ipynb)
[![Open 02 Charging & ACC In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/02_charging_vc_and_acc.ipynb)
[![Open 03 ROOT/CMSSW Pipeline In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/03_root_cmssw_detector_analysis.ipynb)
[![Open 04 3D Wafer & Trajectories In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/04_3d_wafer_and_trajectories.ipynb)

**VSEM_EB_SS** combines a **Nebula-inspired CPU/CUDA wavefront Monte Carlo engine**, a **CERN ROOT `TGeo`-inspired 3D CSG/mesh geometry hierarchy**, a **CMSSW-inspired 5-stage decoupled event/detector pipeline** (`GEN -> SIM -> HIT -> DIGI -> RECO`), peer-reviewed semiconductor charging/voltage-contrast/ACC physics, and Colab-native 3D/2D visualization.

---

## Key Capabilities

- **Dual-Backend Wavefront Monte Carlo (`CPU` & `CUDA`)**: Numba `@njit` CPU + `@cuda.jit` GPU kernels (with local `NUMBA_ENABLE_CUDASIM=1` verification and optional CuPy support) tracking full particle cascades and genealogy (`PE`, `BSE`, `SE1`–`SE4`, `AUGER`, `XRAY_CHAR`, `XRAY_BREM`, `ABSORBED`).
- **11-Material Semiconductor Physics Library**: `Si`, `SiO2`, `Si3N4`, `HfO2`, `PMMA`, `Cu`, `W`, `Al`, `TiN`, `Au`, `C` (plus custom YAML materials) with relativistic Mott elastic scattering, FPA/Mermin dielectric inelastic cross-sections, temperature-dependent acoustic & Fröhlich LO phonons (77–600 K), polaron trapping, Varshni $E_g(T)$, and work-function barriers.
- **3D ROOT `TGeo`-Inspired Geometry & BVH Navigator**: Hierarchical `GeoManager`/`GeoVolume`/`GeoNode` tree with CSG + boolean + STL/OBJ tessellated shapes, parametric semiconductor macros (`WaferStack`, `Trench`, `Via`, `ContactHole`, `FinFET`, `MetalLine`, `DefectParticle`), physical chamber/pole-piece/detector volumes (`ChamberBuilder`), and Numba-accelerated BVH ray tracing.
- **3D EM Fields, Dynamic Charging, Voltage Contrast & ACC**: Superposed extractor, retarding, magnetic immersion, Wien $\mathbf{E}\times\mathbf{B}$, detector, and dynamic charging fields; relativistic Boris & adaptive RK45 pushers; 3D heterogeneous FDM Poisson solver with RIC/Poole-Frenkel/Fowler-Nordheim/SRH/breakdown; Passive/Active/Transient Capacitive Voltage Contrast (`PVC`/`AVC`/`CCVC`); and closed-loop Auto Charge Control (`ACCController`).
- **Aberrated 3D Beam Optics & Flexible Scanning**: 0.1–10+ nm/px resolution, quadrature 3D PSF ($d_g, d_d, d_s, d_c, d_{\text{def}}, d_{\text{ast}}$), thermal drift, and 6 scan patterns (`raster`, `serpentine`, `interlaced`, `leapfrog`, `random_vector`, `multi_frame`) across slow SEM to high-MHz EBI scan rates.
- **Physical Multi-Detector Modeling & Decoupled Re-Digitization**: `EverhartThornleyDetector` (grid bias, YAG:Ce/P47 scintillator, PMT, RC bandwidth, dead time, 16-bit ADC), `InLensDetector` (SE3 rejection, retarding high-pass & Wien band-pass filters), and `SegmentedBSEDetector` (4-quadrant/ring Si diode, Fano noise, $A+B$ compositional & $A-B$ topographic channels). Re-digitize saved `.root`/`.h5`/`.parquet` hits under new detector settings without re-running MC.
- **Colab-Native 3D/2D Visualization & CAD/VTK Export**: Interactive Plotly WebGL 3D scenes (geometry, LOD multi-species trajectories, EM/potential slices), `.stl`/`.obj`/`.glb`/pure-Python `.vtp`/`.html` export, calibrated Matplotlib micrographs (auto-scaled nm/µm scale bar, SNR/DQE banner, histograms), and lossless 16-bit TIFF & 8/16-bit PNG export.

---

## Architecture & Unit System

```text
Beam & Scan Config (0.1–10 nm/px, scan rate, aberrated PSF, ACC schedule)
  └─► [1. GEN]  BeamEvent (chronological primary electron packets)
        └─► [2. SIM]  Wavefront MC (CPU @njit / GPU @cuda.jit)
                      + 3D TGeo BVH + Relativistic Boris/RK45 EM Pusher
                      + 3D Heterogeneous Poisson Charging + RIC/PF/FN/ACC
                      ──► SimTrack + SimVertex (PE, BSE, SE1–SE4, Auger, X-ray)
              └─► [3. HIT]  Sensitive 3D Detector Volumes (ETD, In-Lens, BSE-SSD)
                            ──► DetectorSimHit (.root TTree / .h5 / .parquet)
                    └─► [4. DIGI] Physical Detector Response (re-runnable without MC)
                                  ──► DetectorDigi (16-bit ADC, noise, RC-BW, dead time)
                          └─► [5. RECO] Multi-Channel 2D SEMImage, SNR/DQE,
                                        16-bit TIFF/PNG & Plotly/VTK/STL/GLB 3D Viz
```

| Quantity | Global Unit |
|---|---|
| Length | `nm` |
| Energy | `eV` |
| Time | `ns` (`1 nm/ns = 1 m/s`) |
| Potential | `V` |
| Electric Field | `V/nm` |
| Magnetic Field | `T` |
| Temperature | `K` |
| Beam / Detector Current | `pA` / `nA` |

---

## Installation

Requires **Python 3.10–3.12**.

```bash
# Core package (includes CPU Numba, uproot/ROOT, HDF5, Parquet, trimesh, Plotly, Matplotlib, tifffile)
pip install -e .

# With development & test tools (pytest, ruff, nbformat, nbconvert)
pip install -e ".[dev]"

# Optional NVIDIA CUDA CuPy extra (for Linux/Colab CUDA 12 GPUs)
pip install -e ".[gpu]"
```

Verify CUDA kernels locally on a CPU-only machine using Numba's CUDA simulator:

```bash
NUMBA_ENABLE_CUDASIM=1 pytest tests/unit/test_m4_transport_beam.py -v
```

In **Google Colab** (zero credentials required):

```python
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/zerovirgo/VSEM_EB_SS.git"])
```

---

## Quickstart (Python API)

```python
from vsem_eb_ss.core.schema import ScanConfig
from vsem_eb_ss.detectors import EverhartThornleyDetector, InLensDetector, SegmentedBSEDetector
from vsem_eb_ss.geometry import ChamberBuilder, MetalLine
from vsem_eb_ss.pipeline import PipelineConfig, SimulationPipeline
from vsem_eb_ss.viz import plot_multichannel_sem, save_tiff16

specimen = MetalLine(width_nm=40.0, height_nm=50.0, n_lines=2, pitch_nm=100.0)
mgr = ChamberBuilder(
    working_distance_nm=1200.0, chamber_radius_nm=3000.0, wall_thickness_nm=200.0,
    chamber_bottom_z_nm=-1200.0, chamber_top_z_nm=2600.0, stage_radius_nm=1000.0,
    stage_thickness_nm=200.0, wafer_bottom_z_nm=specimen.bottom_z_nm,
    pole_piece_inner_radius_nm=250.0, pole_piece_outer_radius_nm=900.0, pole_piece_height_nm=400.0,
).build(specimen=specimen)

cfg = PipelineConfig(
    scan_config=ScanConfig(nx=8, ny=8, pixel_size_nm=10.0, dwell_time_ns=20.0, origin_nm=(-40.0, -40.0)),
    detectors=[EverhartThornleyDetector(), InLensDetector(), SegmentedBSEDetector()],
    beam_energy_eV=2000.0, beam_z_nm=200.0,
)
out = SimulationPipeline(geometry=mgr).run_all(cfg)
fig = plot_multichannel_sem(out.sem_image)
save_tiff16(out.sem_image, "etd_micrograph.tif", channel="ETD")
```

---

## CLI Reference (`vsem-sim`)

```bash
# Show version, active CPU/GPU backend, materials, and presets
vsem-sim info
vsem-sim info --json

# Run an end-to-end 5-stage simulation and persist ROOT + 16-bit TIFF/PNG + interactive 3D HTML
vsem-sim run --geometry trench --nx 8 --ny 8 --pixel-size 5.0 --energy 2000 \
  --output trench_run.root --export-tiff etd.tif --export-png etd.png --export-html scene3d.html

# Run from a YAML/JSON configuration file with CLI overrides
vsem-sim run --config sim_config.yaml --energy 1500 --output run.h5

# Fast decoupled re-digitization on saved .root/.h5/.parquet hits (no MC re-run!)
vsem-sim redigitize --hits trench_run.root --etd-grid-bias -50 --inlens-retarding 10 \
  --output redigi_bse.h5 --export-tiff bse_only.tif

# Export parametric 3D semiconductor CAD/VTK/WebGL meshes
vsem-sim export-mesh --geometry finfet --output finfet.glb
vsem-sim export-mesh --geometry via --output via.vtp --per-volume-dir via_parts/ --per-volume-fmt .stl

# Export calibrated 2D micrographs from saved simulation files
vsem-sim export-image --input trench_run.root --output etd_annotated.png --annotated
vsem-sim export-image --input trench_run.root --output all_channels.png --multichannel
```

Example `sim_config.yaml`:

```yaml
geometry:
  preset: trench          # wafer | trench | via | contact_hole | finfet | metal_line | defect_particle
  with_chamber: true
beam:
  energy_eV: 2000.0
  z_start_nm: 200.0
  temperature_K: 300.0
scan:
  nx: 8
  ny: 8
  pixel_size_nm: 5.0
  dwell_time_ns: 20.0
  beam_current_pA: 100.0
  pattern: raster
detectors:
  - type: etd
    grid_bias_V: 300.0
  - type: inlens
  - type: bse_ssd
charging:
  enabled: false
  spacing_nm: 40.0
acc:
  mode: off               # off | flood_gun | interleaved_bias | pid | hybrid
transport:
  backend: auto
  record_trajectories: false
```

---

## Interactive Google Colab Notebooks

| Notebook | Topic | Launch |
|---|---|---|
| [`notebooks/01_quickstart_sem_gpu.ipynb`](notebooks/01_quickstart_sem_gpu.ipynb) | CPU/GPU detection, Cu interconnect geometry, 5-stage pipeline, calibrated TIFF/PNG | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/01_quickstart_sem_gpu.ipynb) |
| [`notebooks/02_charging_vc_and_acc.ipynb`](notebooks/02_charging_vc_and_acc.ipynb) | 3D Poisson charging, grounded vs. floating via PVC, AVC, CCVC, and ACC PID | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/02_charging_vc_and_acc.ipynb) |
| [`notebooks/03_root_cmssw_detector_analysis.ipynb`](notebooks/03_root_cmssw_detector_analysis.ipynb) | ROOT `TTree` / HDF5 / Parquet I/O, ETD/In-Lens/BSE-SSD comparison & fast re-digitization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/03_root_cmssw_detector_analysis.ipynb) |
| [`notebooks/04_3d_wafer_and_trajectories.ipynb`](notebooks/04_3d_wafer_and_trajectories.ipynb) | 3D FinFET geometry, multi-species trajectory cascades, Plotly 3D & STL/OBJ/GLB/VTP export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/04_3d_wafer_and_trajectories.ipynb) |
| [`notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb`](notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb) | OOM-safe 24 GB VRAM chunked GPU accumulation for high-SNR wide-FOV SEM/EBI simulation on NVIDIA L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb) |

---

## SEMVision G10e 8-Case Wide-FOV (`540 × 540 nm`) Workbench & Non-Ideal 3D CD-SEM Metrology

Build and audit all 8 wide-FOV multi-condition (`500 V – 10 kV`, In-Lens Wien/Retarding energy filters, `+ / −` multi-detector differential synthesis, `Sample-Only 1:1 nm` 3D mode, and dense Scan Point `#0` Thermo Fisher 5-zone Interaction Volume teardrop) semiconductor & reverse-engineered non-ideal 3D CD-SEM cases (`finfet`, `gaa`, `feol_har`, `beol`, `sram_meol`, `sram_m0`, `feol_cdsem`, `beol_cdsem`):

```bash
# Run 1 or all 8 wide-FOV G10e + non-ideal 3D CD-SEM cases (auto-selects CUDA on Colab GPU or CPU locally)
python scripts/run_colab_gpu_g10e_cases.py --case all --backend auto --out-root outputs/g10e_colab_atlas

# Run the automated 10-gate physics, speckle-free SNR, Interaction Volume & CD-SEM reference auditor
python scripts/verify_g10e_workbench_quality.py --html outputs/g10e_colab_atlas/SEMVision_G10e_Atlas_Viewer.html --expected-cases 8
```

For autonomous coding agents, see [`AGENTS.md`](AGENTS.md) and the modular skills in [`skills/`](skills/) (`vsem-cdsem-3d-reverse-modeling`, `vsem-g10e-workbench-and-iv-audit`, `vsem-subagent-colab-gpu-orchestration`).

---

## Security & Credential Hygiene

This repository is public and enforces strict zero-credential hygiene:

1. **Zero embedded credentials**: All Colab notebooks install from the public HTTPS URL `https://github.com/zerovirgo/VSEM_EB_SS.git` with no tokens or passwords in clone URLs.
2. **Private forks in Colab**: Never hardcode personal access tokens, API keys, or private keys in code or notebook cells. Store secrets in Google Colab Secrets and load them at runtime with `google.colab.userdata.get("GH_TOKEN")`.
3. **Clean notebook commits**: Clear cell outputs before committing `.ipynb` files so environment variables or session metadata are never persisted.
4. **Automated secret scanning & `.gitignore`**: `.gitignore` excludes `.env*`, `*token*`, `*secret*`, `*cookie*`, `*.pem`, `*.key`, and large simulation artifacts. Always run the automated scanner before committing or pushing:

```bash
python scripts/check_secrets.py
```

---

## Development & Verification

```bash
pytest tests/unit -v
ruff check src tests scripts
python scripts/check_secrets.py
```
