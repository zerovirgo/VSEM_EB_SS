# VSEM_EB_SS

**GPU-Accelerated 3D Scanning Electron Microscope (SEM) & E-Beam Inspection (EBI) Semiconductor Simulator**

[![Open 01 Quickstart In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/01_quickstart_sem_gpu.ipynb)
[![Open 02 Charging & ACC In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/02_charging_vc_and_acc.ipynb)
[![Open 03 ROOT/CMSSW Pipeline In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/03_root_cmssw_detector_analysis.ipynb)
[![Open 04 3D Wafer & Trajectories In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/04_3d_wafer_and_trajectories.ipynb)
[![Open 06 L4 24GB VRAM Chunked Accumulation In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zerovirgo/VSEM_EB_SS/blob/main/notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb)

**VSEM_EB_SS** combines a **Nebula-inspired CPU/CUDA wavefront Monte Carlo engine**, a **CERN ROOT `TGeo`-inspired 3D CSG/mesh geometry hierarchy**, a **CMSSW-inspired 5-stage decoupled event/detector pipeline** (`GEN -> SIM -> HIT -> DIGI -> RECO`), peer-reviewed semiconductor charging/voltage-contrast/ACC physics, OOM-safe **24 GB VRAM chunked GPU accumulation**, and an **8-case wide-FOV (`540 × 540 nm` / `580 × 580 nm`) `SEMVision G10e` + non-ideal 3D SRAM M0 & CD-SEM workbench**.

---

## Key Capabilities

- **Dual-Backend Wavefront Monte Carlo (`CPU` & `CUDA`) & 24 GB VRAM Chunking**: Numba `@njit` CPU + `@cuda.jit` GPU kernels (with local `NUMBA_ENABLE_CUDASIM=1` verification, optional CuPy support, and `run_chunked_pipeline` OOM-safe multi-batch accumulation for NVIDIA L4/T4/A100) tracking full particle cascades and genealogy (`PE`, `BSE`, `SE1`–`SE4`, `AUGER`, `XRAY_CHAR`, `XRAY_BREM`, `ABSORBED`).
- **11-Material Semiconductor Physics Library**: `Si`, `SiO2`, `Si3N4`, `HfO2`, `PMMA`, `Cu`, `W`, `Al`, `TiN`, `Au`, `C` (plus custom YAML materials) with relativistic Mott elastic scattering, FPA/Mermin dielectric inelastic cross-sections, temperature-dependent acoustic & Fröhlich LO phonons (77–600 K), polaron trapping, Varshni $E_g(T)$, and work-function barriers.
- **3D ROOT `TGeo`-Inspired Geometry, Non-Ideal 3D CD-SEM/SRAM Meshes & BVH Navigator**: Hierarchical `GeoManager`/`GeoVolume`/`GeoNode` tree with CSG + boolean + watertight `TessellatedMesh` builders (corner rounding, dog-bone end-bulging, trapezoidal SWA, ARDE RIE-lag, Palasantzas LER/LWR), parametric semiconductor macros (`WaferStack`, `Trench`, `Via`, `ContactHole`, `FinFET`, `MetalLine`, `DefectParticle`), wide-FOV `SEMVisionG10ChamberBuilder`, and Numba-accelerated BVH ray tracing.
- **3D EM Fields, Dynamic Charging, Voltage Contrast & ACC**: Superposed extractor, retarding, magnetic immersion, Wien $\mathbf{E}\times\mathbf{B}$, detector, and dynamic charging fields; relativistic Boris & adaptive RK45 pushers; 3D heterogeneous FDM Poisson solver with RIC/Poole-Frenkel/Fowler-Nordheim/SRH/breakdown; Passive/Active/Transient Capacitive Voltage Contrast (`PVC`/`AVC`/`CCVC`); and closed-loop Auto Charge Control (`ACCController`).
- **Aberrated 3D Beam Optics & Flexible Scanning**: 0.1–10+ nm/px resolution, quadrature 3D PSF ($d_g, d_d, d_s, d_c, d_{\text{def}}, d_{\text{ast}}$), thermal drift, and 6 scan patterns (`raster`, `serpentine`, `interlaced`, `leapfrog`, `random_vector`, `multi_frame`) across slow SEM to high-MHz EBI scan rates.
- **Physical Multi-Detector Modeling & Decoupled Re-Digitization**: `EverhartThornleyDetector` (grid bias, YAG:Ce/P47 scintillator, PMT, RC bandwidth, dead time, 16-bit ADC), `InLensDetector` (SE3 rejection, retarding high-pass & Wien band-pass filters), and `SegmentedBSEDetector` (4-quadrant/ring Si diode, Fano noise, $A+B$ compositional & $A-B$ topographic channels). Re-digitize saved `.root`/`.h5`/`.parquet` hits under new detector settings without re-running MC.
- **Standalone `< 6 MB` `SEMVision G10e` 3D/2D WebGL Atlas & CAD/VTK Export**: Interactive Three.js `SEMVision G10e` 8-case workbench (`Sample-Only 1:1 nm`, `1:1 俯視對齊 SEM`, `ILD_SHELL` transparent outer dielectric, dense Scan Point `#0` Thermo Fisher 5-zone Interaction Volume teardrop), Plotly WebGL 3D scenes, `.stl`/`.obj`/`.glb`/pure-Python `.vtp`/`.html` export, calibrated Matplotlib micrographs, and lossless 16-bit TIFF & 8/16-bit PNG export.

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
from vsem_eb_ss.detectors import (
    BSESSDConfig,
    ETDConfig,
    EverhartThornleyDetector,
    InLensConfig,
    InLensDetector,
    SegmentedBSEDetector,
)
from vsem_eb_ss.fields import CompositeEMField, DetectorEField
from vsem_eb_ss.geometry import ChamberBuilder, MetalLine
from vsem_eb_ss.pipeline import PipelineConfig, SimulationPipeline
from vsem_eb_ss.viz import plot_multichannel_sem, save_tiff16

# 2-line Cu interconnect specimen inside a zero-overlap physical SEM chamber
specimen = MetalLine(
    width_nm=40.0, height_nm=50.0, length_nm=150.0, line_material="Cu",
    wafer_width_x_nm=260.0, n_lines=2, pitch_nm=90.0,
)
mgr = ChamberBuilder(
    working_distance_nm=1200.0, chamber_radius_nm=3000.0, wall_thickness_nm=200.0,
    chamber_bottom_z_nm=-1200.0, chamber_top_z_nm=2600.0, stage_radius_nm=1000.0,
    stage_thickness_nm=200.0, wafer_bottom_z_nm=specimen.bottom_z_nm,
    pole_piece_inner_radius_nm=250.0, pole_piece_outer_radius_nm=900.0, pole_piece_height_nm=400.0,
).build(specimen=specimen)

etd_node = next(n for n in mgr.get_all_nodes() if "ETD_Scintillator" in n.name)
em_field = CompositeEMField([
    DetectorEField(
        center_nm=etd_node.local_to_world[:3, 3],
        radius_nm=250.0, bias_V=300.0, screening_length_nm=2500.0,
    )
])

# 28x28 (7.0 nm/px, 196x196 nm FOV) scan with speckle-free, unclipped detector digitization
cfg = PipelineConfig(
    scan_config=ScanConfig(
        nx=28, ny=28, pixel_size_nm=7.0, dwell_time_ns=20.0,
        beam_current_pA=160.0, origin_nm=(-98.0, -98.0),
    ),
    detectors=[
        EverhartThornleyDetector(ETDConfig(
            grid_bias_V=300.0, pmt_excess_noise_factor=1.0,
            adc_v_max_V=500.0, thermal_noise_enabled=False,
        )),
        InLensDetector(InLensConfig(
            excess_noise_factor=1.0, adc_v_max_V=500.0, thermal_noise_enabled=False,
        )),
        SegmentedBSEDetector(BSESSDConfig(
            n_quadrants=4, dead_layer_nm=5.0,
            adc_v_max_V=500.0, thermal_noise_enabled=False,
        )),
    ],
    beam_energy_eV=1500.0, beam_z_nm=200.0,
)
out = SimulationPipeline(geometry=mgr, em_field=em_field).run_all(cfg)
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

## SEMVision G10e 8-Case Wide-FOV (`540 × 540 nm` / `580 × 580 nm`) Atlas & Non-Ideal 3D SRAM M0 / CD-SEM Metrology

Build and audit all 8 wide-FOV multi-condition (`500 V – 10 kV`), multi-detector (`InLens` Wien/Retarding energy filters + `ETD` + 6-sector `BSE` `+ / −` differential synthesis) semiconductor defect-review and reverse-engineered non-ideal 3D CD-SEM benchmark cases:

| Case ID | Specimen Class | Physical Die / FOV | 3D Structure, Non-Ideal Metrology & Defects of Interest (DOIs) |
|---|---|---|---|
| `01_finfet` | `WideFinFET11FinSpecimen` | `540 × 540 nm` | 14 nm `11-Fin × 3-Gate` HKMG FinFET array (`SiGe` epi-bridge short, fin-cut break, floating gate-cut PVC) |
| `02_gaa` | `WideGAANanosheetArraySpecimen` | `540 × 540 nm` | 2 nm 4-column cleaved 6-pair `Si / Si0.75Ge0.25` GAA superlattice, inner-spacer recesses & wrap-around `W` RMG |
| `03_feol_har` | `WideFEOLHAR5x5Specimen` | `540 × 540 nm` | `5 × 5` array of `40 nm` (`130 nm` deep) HAR contact holes in perforated `SiO2`/`Si3N4` (blind under-etch PVC, merged pair, pinched CD) |
| `04_beol` | `WideBEOL11LineSpecimen` | `540 × 540 nm` | `11-Line` BEOL `Cu` dual-damascene array (open-via floating line PVC, EUV micro-bridge, mouse-bite notch, staggered buried `Cu` vias) |
| `05_sram_meol` | `SRAMMEOLSpecimen` | `580 × 580 nm` (`540 nm` FOV) | `3 × 3` periodic 6T-SRAM MEOL array (open floating `W` MD contact bar PVC & buried Gate-to-MD SAC short) |
| `06_sram_m0` | `WideSRAMM0NonIdeal3DSpecimen` | `580 × 580 nm` (`224 × 224`, `2.41 nm/px`) | Non-ideal 3D `2 × 2` 5-layer 6T-SRAM `M0 Cu -> cylindrical Tube W VD/VG -> MEOL MD -> RMG -> Fin` stack (`700 V` PVC to `10 kV` 5-layer see-through, capsule tips, `81.5°` CMP shoulders, `3σ_LER = 1.50 nm`) |
| `07_feol_cdsem` | `FEOLCDSEMOrthoBarSpecimen` | `540 × 540 nm` | Reverse-engineered non-ideal 3D FEOL `4 × 4` orthogonal `TiN` gate/hardmask bars on `SiO2` STI floor (*Electronics* **14**(15):2973, 2025; *Scanning* **35**(2):127–139, 2013) |
| `08_beol_cdsem` | `BEOLCDSEMDamasceneTrenchSpecimen` | `540 × 540 nm` | Reverse-engineered non-ideal 3D BEOL Low-k dual-damascene trench & Tip-to-Tip (`T2T`) module (*Electronics* **15**(4):803, 2026) with dog-bone bulbous ends, ARDE RIE-lag (`55.2 / 46.8 / 38.5 nm`), `82.2°–83.4°` SWA & Palasantzas LER |

### Upgraded `< 6 MB` Standalone 3D/2D WebGL Atlas Viewer (`SEMVision_G10e_Atlas_Viewer.html`)

- **Dual 3D Modes & `1:1 俯視對齊 SEM` Camera Alignment**: Switch seamlessly between the schematic full `SEMVision G10e` chamber (`VSEM_NanoSpecimen_Stage` / `晶圓疊圖 / 模型結構`) and true nanometer **`Sample-Only 1:1 nm`** mode, with a one-click **`1:1 俯視對齊 SEM`** (`+X` Right, `+Y` Up) preset matching 2D top-down micrographs pixel-for-pixel.
- **`ILD_SHELL` Transparent Outer Dielectric & Sculptural 3D Exemptions**: Subdivided `_BG_` `SiO2` filler tiles collapse into a single `opacity=0.07` outer `ILD_SHELL` bounding box (zero internal wireframe partition clutter), while exempting **Case 3 (`03_feol_har`)** `H2_/H3_/H4_` slices so all **25 perforated HAR contact hole shafts** and chamfered `Si3N4` rims remain visible in 3D, and keeping **Case 8 (`08_beol_cdsem`)** **sculptural 3D Low-k damascene trenches & dog-bone T2T ends** (`BCD3`, `opacity=0.84`) crisp and shaded.
- **`depthWrite` Z-Buffer Fix & Synced Semantic Layer Palette**: Enforces `depthWrite: !isVac && !isShell && effOp > 0.36` across both `VSEM_NanoSpecimen_Stage` and `Sample-Only 1:1 nm` so buried substrates never bleed over top metal interconnects, paired with a unified high-contrast semantic layer palette (`#ff5d73` coral-pink floating PVC conductors across all 8 cases, tiered `Cu` / `W` / `TiN` / `Si0.75Ge0.25` / `Si` layers) and dense **Scan Point `#0` Thermo Fisher 5-zone Interaction Volume** auditing.

```bash
# Run 1 or all 8 wide-FOV G10e + non-ideal 3D SRAM/CD-SEM cases (auto-selects CUDA on Colab L4/T4/A100 or CPU locally)
python scripts/run_colab_gpu_g10e_cases.py --case all --backend auto --vram-limit-gb 24 --out-root outputs/g10e_colab_atlas

# Or run an isolated per-case worker (prefix with NUMBA_NUM_THREADS=1 nice -n 15 on 2-vCPU VMs) and merge into <6 MB HTML
NUMBA_NUM_THREADS=1 nice -n 15 python scripts/run_g10e_wide_case_worker.py --case sram_m0 --out-json outputs/wide_cases/06_sram_m0.json
python scripts/merge_g10e_wide_atlas.py --in-dir outputs/wide_cases --out-html outputs/SEMVision_G10e_Atlas_Viewer.html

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
