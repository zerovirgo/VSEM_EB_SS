# Project: VSEM_EB_SS

## Architecture
**VSEM_EB_SS** is a GPU-accelerated 3D Scanning Electron Microscope (SEM) & E-Beam Inspection (EBI) semiconductor simulator. It builds on the Nebula GPU Monte Carlo architecture (`van Kessel & Hagen 2020`) and extends it with peer-reviewed SEM/EBI physics (dynamic 3D charging & voltage contrast, Auto Charge Control, 3D EM fields & relativistic Lorentz tracking, dynamic temperature 77–600 K, full multi-species particle cascades & genealogy, aberrated 3D beam optics, 0.1–10 nm/px scan patterns & scan rates), a **ROOT `TGeo`-inspired** 3D geometry & material hierarchy, a **CMSSW-inspired** 5-stage decoupled event/detector pipeline (`GEN → SIM → HIT → DIGI → RECO`), Colab-native 3D/2D visualization, and strict public-repository credential hygiene.

### Dual-Backend Execution Model
- **Local CPU (VM / CI)**: Deterministic Python 3.10–3.12 + Numba `@njit` + NumPy/SciPy (`NUMBA_ENABLE_CUDASIM=1` available for verifying CUDA kernels locally without hardware GPU).
- **Google Colab GPU (T4 / L4 / A100)**: Drop-in Numba `@cuda.jit` GPU wavefront kernels + optional CuPy sparse/FFT acceleration, auto-detected via `vsem_eb_ss.core.backend`.

### Data Flow (CMSSW-Inspired 5-Stage Pipeline)
```
Beam & Scan Config (0.1–10 nm/px, scan rate, PSF, ACC schedule)
  └─► [1. GEN] BeamEvent (chronological primary electron packets)
        └─► [2. SIM] Wavefront MC (Mott + FPA/Mermin + T-phonons + Polaron + Auger/X-ray)
                     coupled with 3D TGeo BVH + Relativistic Boris/RK45 EM Pusher
                     + Dynamic 3D Poisson Charging + RIC/PF/FN/Breakdown + ACC
                     ──► SimTrack + SimVertex (PE, BSE, SE1, SE2, SE3, SE4, AUGER, XRAY)
              └─► [3. HIT] Sensitive 3D Detector Volumes (ETD, In-Lens/TTL, Segmented SSD-BSE)
                           ──► DetectorSimHit (persisted in .root / .parquet / .h5)
                    └─► [4. DIGI] Physical Detector Response (Grid/Scint/PMT/Fano/RC-BW/Noise/ADC)
                                  ──► DetectorDigi (re-runnable without re-running MC)
                          └─► [5. RECO] Multi-Channel 2D SEM/EBI Image Formation, SNR/DQE,
                                        Analysis NTuples (.root/.h5) & 3D Plotly/VTK/STL Viz
```

---

## Code Layout
```
/home/antigravity/zerovirgo/VSEM_EB_SS/
├── .gitignore                          # Excludes .agents/, .env*, tokens, .venv/, large outputs
├── pyproject.toml                      # Package config (uv/pip), extras: [gpu], [dev]
├── README.md                           # Overview, architecture, 5 Open-in-Colab badges, G10e 8-case Atlas & security guide
├── PROJECT.md                          # Living global architecture, module catalog & milestone index
├── AGENTS.md                           # Canonical autonomous agent architecture, physics pitfalls & compute playbook
├── TEST_INFRA.md                       # E2E Testing Track infrastructure & coverage plan
├── TEST_READY.md                       # E2E Testing Track completion signal
├── skills/                             # Modular domain skills for autonomous coding agents
│   ├── vsem-cdsem-3d-reverse-modeling/
│   │   └── SKILL.md                    # Non-ideal 3D FEOL/BEOL CD-SEM reverse modeling (rounding, dog-bone, SWA, ARDE, Palasantzas LER)
│   ├── vsem-g10e-workbench-and-iv-audit/
│   │   └── SKILL.md                    # Wide-FOV G10e multi-condition/filter SEM, 1:1 3D viewer, Point #0 5-zone IV audit & <6 MB HTML
│   └── vsem-subagent-colab-gpu-orchestration/
│       └── SKILL.md                    # Wave/swarm parallelization, 2-vCPU VM healthcheck stability, Colab L4 24 GB VRAM & peer review
├── assets/
│   └── ref_cd_sem/                     # Published CD-SEM micrographs & GDS layout crops + ATTRIBUTION.md (Cases 07 & 08)
├── scripts/
│   ├── check_secrets.py                # Automated credential/token/notebook hygiene scanner
│   ├── run_g10e_wide_case_worker.py    # Isolated single-case wide-FOV G10e MC + multi-detector/filter JSON worker
│   ├── merge_g10e_wide_atlas.py        # Merges 8 case JSONs into standalone <6 MB SEMVision_G10e_Atlas_Viewer.html + diagnostic PNGs
│   ├── run_colab_gpu_g10e_cases.py     # End-to-end CPU / Google Colab CUDA (T4 / L4 24 GB / A100) 8-case runner
│   ├── verify_g10e_workbench_quality.py# Automated 10-gate physics, speckle-free SNR, 5-zone IV & CD-SEM reference auditor
│   └── run_literature_benchmarks.py    # Literature physics validation benchmarks (Joy, Kanaya-Okayama, Seiler)
├── src/
│   └── vsem_eb_ss/
│       ├── __init__.py
│       ├── __main__.py
│       ├── core/                       # M1: constants, units, CPU/GPU backend, CMSSW data schemas
│       │   ├── __init__.py
│       │   ├── constants.py            # Physical constants (nm, eV, ns, V, T, K unit system)
│       │   ├── backend.py              # CPU/CUDA/CuPy detection & dispatch
│       │   └── schema.py               # BeamEvent, SimTrack, SimVertex, DetectorSimHit, DetectorDigi, SEMImage
│       ├── materials/                  # M1: TGeoElement/Material/Mixture/Medium + 11-material library
│       │   ├── __init__.py
│       │   ├── elements.py             # GeoElement, periodic table subset
│       │   ├── material.py             # GeoMaterial, GeoMixture, GeoMedium, YAML loader
│       │   ├── library.py              # 11 semiconductor materials (Si, SiO2, Si3N4, HfO2, PMMA, Cu, W, Al, TiN, Au, C)
│       │   └── cross_sections.py       # Mott/Rutherford elastic, FPA/Mermin inelastic, T-dependent acoustic & Fröhlich LO phonons, polaron, σ(T)/Eg(T)/Φ(T)
│       ├── geometry/                   # M2 & M8: ROOT TGeo-inspired 3D CSG/Mesh hierarchy, non-ideal 3D SRAM/CD-SEM & BVH navigator
│       │   ├── __init__.py
│       │   ├── shapes.py               # Box, Tube, Cone, Sphere, ExtrudedPolygon, CompositeShape, TessellatedMesh
│       │   ├── volume.py               # GeoVolume, GeoNode, GeoManager, Divide(), check_overlaps()
│       │   ├── semiconductor.py        # WaferStack, Trench, Via, FinFET, MetalLine, ContactHole, DefectParticle, ChamberBuilder, SEMVisionG10ChamberBuilder, WideFinFET11FinSpecimen, WideGAANanosheetArraySpecimen, WideFEOLHAR5x5Specimen, WideBEOL11LineSpecimen
│       │   ├── sram_cases.py           # SRAMMEOLSpecimen (3x3 6T-SRAM MEOL) & WideSRAMM0NonIdeal3DSpecimen (non-ideal 3D 5-layer 6T-SRAM M0 stack)
│       │   ├── cd_metrology_cases.py   # FEOLCDSEMOrthoBarSpecimen, BEOLCDSEMDamasceneTrenchSpecimen, build_nonideal_cd_bar_mesh, build_heightfield_slab_mesh
│       │   └── navigator.py            # Flat triangle compiler + Numba BVH ray tracer & safety distance
│       ├── fields/                     # M3: 3D EM field superposition & relativistic Boris/RK45 pusher
│       │   ├── __init__.py
│       │   ├── em_fields.py            # Extractor, retarding, immersion B, Wien E×B, detector E, charging E superposition
│       │   └── lorentz.py              # Relativistic Boris pusher & adaptive RK45 with particle-adaptive Δt
│       ├── charging/                   # M3: Dynamic 3D Poisson solver, RIC/PF/FN/breakdown & Voltage Contrast
│       │   ├── __init__.py
│       │   ├── poisson.py              # 3D heterogeneous FDM Poisson solver (Dirichlet/Neumann/floating conductors)
│       │   ├── transport.py            # Charge deposition, RIC, Poole-Frenkel, Fowler-Nordheim, SRH trap/detrap, breakdown
│       │   └── voltage_contrast.py     # PVC, AVC, transient CCVC capacitive coupling
│       ├── acc/                        # M3: Auto Charge Control
│       │   ├── __init__.py
│       │   └── controller.py           # Pre-scan flood gun, interleaved extractor/suppressor frames, closed-loop PID
│       ├── beam/                       # M4: Aberrated 3D PSF, 0.1–10 nm/px scan patterns & scan rates
│       │   ├── __init__.py
│       │   ├── optics.py               # Quadrature 3D PSF (dg, dd, ds, dc, ddef, dast), tilt, WD, thermal drift
│       │   └── scanner.py              # RASTER, SERPENTINE, INTERLACED, LEAPFROG, RANDOM_VECTOR, MULTI_FRAME, Poisson N_p
│       ├── transport/                  # M4: Nebula-inspired CPU/CUDA wavefront Monte Carlo engine
│       │   ├── __init__.py
│       │   ├── kernels_cpu.py          # Numba @njit wavefront MC (scattering, cascades, barrier, genealogy)
│       │   ├── kernels_cuda.py         # Numba @cuda.jit GPU wavefront MC (CUDA + CUDASIM compatible)
│       │   └── engine.py               # Coupled MC + Lorentz + Charging/ACC orchestrator producing SimTrack/SimVertex/DetectorSimHit
│       ├── detectors/                  # M5: High-fidelity physical SEM/EBI detector models
│       │   ├── __init__.py
│       │   ├── base.py                 # SensitiveDetector interface & geometry helper
│       │   ├── etd.py                  # Everhart-Thornley (grid bias, post-accel, dead layer, YAG:Ce/P47, PMT, RC-BW, Johnson/shot, dead time, ADC)
│       │   ├── inlens.py               # In-Lens / TTL SE (immersion extraction, retarding high-pass, Wien band-pass)
│       │   └── bse_ssd.py              # Segmented 4-quadrant/ring Si PIN/Schottky BSE (dead layer, 3.6 eV/pair, Fano 0.115, A+B/A-B)
│       ├── pipeline/                   # M5 & M8: CMSSW 5-stage runner, 24 GB VRAM chunked accumulator, imaging & ROOT/HDF5/Parquet I/O
│       │   ├── __init__.py
│       │   ├── runner.py               # End-to-end & decoupled GEN/SIM/HIT/DIGI/RECO pipeline runner
│       │   ├── chunked.py              # VRAMBudgetConfig, plan_vram_batches, run_chunked_pipeline (OOM-safe 24 GB L4/T4/A100 frame/stripe/dose splitter)
│       │   ├── imaging.py              # Multi-channel SEM/EBI image formation, SNR/DQE, LUT, frame averaging
│       │   └── io.py                   # uproot (.root TTree), pyarrow (.parquet), h5py (.h5) read/write
│       ├── viz/                        # M6 & M8: Colab-native 3D Plotly, Three.js SEMVision G10e 3D/2D Atlas, VTK/STL export & 2D Matplotlib viewers
│       │   ├── __init__.py
│       │   ├── scene3d.py              # Interactive Plotly 3D (geometry, color-coded trajectories w/ LOD, EM/charge slices)
│       │   ├── exporters.py            # trimesh/VTK export (.stl, .obj, .glb, .vtp, .html)
│       │   ├── image2d.py              # Calibrated 2D multi-channel SEM/EBI viewer (scale bar, metadata, histogram, 16-bit TIFF/PNG)
│       │   ├── g10e_viewer.py          # Wide-FOV G10e multi-condition/filter serializer, depth-aware bilateral/non-local guides, 5-zone IV audit & <6 MB HTML bundler
│       │   └── g10e_assets/            # Three.js G10e WebGL workbench (engine.js, viewer.js, chassis.js, column.js, viewer.css, index.html)
│       └── cli.py                      # M6: CLI entry point (`vsem-sim`)
├── notebooks/                          # M6 & M8: Google Colab GPU-ready notebooks
│   ├── 01_quickstart_sem_gpu.ipynb
│   ├── 02_charging_vc_and_acc.ipynb
│   ├── 03_root_cmssw_detector_analysis.ipynb
│   ├── 04_3d_wafer_and_trajectories.ipynb
│   └── 06_l4_24gb_vram_chunked_accumulation_colab.ipynb
└── tests/
    ├── unit/                           # Implementation Track unit tests (M1–M8)
    │   ├── test_m1_foundation_materials.py
    │   ├── test_m2_geometry_tgeo.py
    │   ├── test_m3_fields_charging_acc.py
    │   ├── test_m4_transport_beam.py
    │   ├── test_m5_detectors_pipeline.py
    │   ├── test_m6_viz_colab_cli.py
    │   ├── test_m7_tier2_regressions.py
    │   ├── test_m7_tier3_regressions.py
    │   ├── test_m7_tier4_regressions.py
    │   ├── test_backend_aliases.py
    │   ├── test_chunked_pipeline.py
    │   ├── test_sram_cases.py
    │   ├── test_cd_metrology_cases.py
    │   └── test_g10e_chamber_and_viewer.py
    └── e2e/                            # E2E Testing Track opaque-box suite (Tiers 1–4 + Tier 5)
```

---

## Feature Inventory
Every Survey feature from Explorer 1, Spec Miner 2, and Spec Miner 3 is assigned a Milestone (zero unassigned).

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | Public Repo `.gitignore` & Secret Scanner | `.gitignore` excluding `.agents/`, `.env*`, tokens, large outputs + `scripts/check_secrets.py` + notebook hygiene check | M1 | Survey 1 |
| 2 | Dual-Backend Compute Layer | Python 3.10–3.12 `pyproject.toml`, CPU (`@njit`/NumPy/SciPy) + GPU (`@cuda.jit`/optional CuPy) auto-detection & CUDASIM support | M1 | Survey 1 |
| 3 | TGeo Element/Material/Medium Hierarchy | `GeoElement`, `GeoMaterial`, `GeoMixture`, `GeoMedium` with electrical, dielectric, thermal, trap & sensitive-detector flags | M1 | Survey 3 |
| 4 | Extended 11-Material Semiconductor Library | Complete parameter library for Si, SiO2, Si3N4, HfO2, PMMA/EUV, Cu, W, Al, TiN, Au, C | M1 | Survey 2 |
| 5 | Elastic Mott & Acoustic/LO Phonon + Polaron Physics | Relativistic Mott / screened-Rutherford elastic, Schreiber-Fitting acoustic phonon, Fröhlich LO phonon, polaron trapping | M1 | Survey 2 |
| 6 | Inelastic FPA/Mermin & Inner-Shell Tables | Full Penn / Mermin-ELF dielectric inelastic cross-sections, Fermi-sea + inner-shell ionization tables | M1 | Survey 2 |
| 7 | Dynamic Temperature Physics (77–600 K) | Bose-Einstein $n_B(T)$, $\sigma(T)$, $\mu(T)$, Varshni $E_g(T)$, $\Phi(T)$, Arrhenius detrapping, stage thermal drift | M1 | Survey 2 |
| 8 | CMSSW Shared Data Tier Schemas | `BeamEvent`, `SimTrack`, `SimVertex`, `DetectorSimHit`, `DetectorDigi`, `SEMImage` dataclasses & enums | M1 | Survey 3 |
| 9 | ROOT TGeo Hierarchical Volume & Node Tree | `GeoManager`, `GeoVolume`, `GeoNode` (4×4 transforms, `Divide()`, `check_overlaps()`) | M2 | Survey 3 |
| 10 | Hybrid CSG + Boolean + Tessellated Shapes | `Box`, `Tube`, `Cone`, `Sphere`, `ExtrudedPolygon`, boolean `CompositeShape` (`\|`,`-`,`&`), `TessellatedMesh` (STL/OBJ) | M2 | Survey 3 |
| 11 | Parametric Semiconductor Structure Macros | `WaferStack`, `Trench`, `Via` (grounded/floating), `FinFET`, `MetalLine`, `ContactHole`, `DefectParticle` | M2 | Survey 3 |
| 12 | Physical Chamber, Pole Piece & Detector Volumes | Real-material 3D chamber walls, stage, pole piece, detector housings enabling physical SE3 generation | M2 | Survey 3 |
| 13 | GPU/CPU BVH Ray-Triangle & Boundary Navigator | Flat mesh compiler, BVH/Octree ray tracer, `locate_point`, `find_next_boundary`, `safety_distance`, grazing push tolerance | M2 | Survey 2 & 3 |
| 14 | 3D EM Field Superposition | Extractor, retarding, magnetic immersion, Wien $\mathbf{E}\times\mathbf{B}$, detector & dynamic charging $\mathbf{E},\mathbf{B}$ fields | M3 | Survey 2 |
| 15 | Relativistic Boris & Adaptive RK45 Lorentz Pusher | Symplectic Boris + adaptive RK45 with particle-adaptive $\Delta t$, handling electron mirror reflection & Wien velocity ratios | M3 | Survey 2 |
| 16 | 3D Self-Consistent Heterogeneous Poisson Solver | $\nabla\cdot(\varepsilon\nabla\phi)=-\rho$ FDM solver with Dirichlet, Neumann & floating-conductor capacitive BCs | M3 | Survey 2 |
| 17 | Charge Transport: RIC, PF, FN, SRH & Breakdown | e-h pair & polaron deposition, $\sigma_{\text{RIC}}=k_{\text{RIC}}\dot{D}^\Delta$, Poole-Frenkel, Fowler-Nordheim, SRH trap/detrap, breakdown clamp | M3 | Survey 2 |
| 18 | Passive, Active & Transient Capacitive VC | Grounded vs. floating via PVC, external bias AVC, transient capacitive CCVC for buried structures | M3 | Survey 2 |
| 19 | Auto Charge Control (ACC) | Pre-scan flood gun (e$^-$/ion), interleaved extractor/suppressor bias frames, closed-loop surface potential PID | M3 | Survey 2 |
| 20 | Aberrated 3D Beam Optics & PSF | Quadrature PSF ($d_g, d_d, d_s, d_c, d_{\text{def}}, d_{\text{ast}}$), $E_0\in[100\text{ eV}, 30\text{ keV}]$, $I_b$, tilt, WD, thermal drift | M4 | Survey 2 |
| 21 | 0.1–10 nm/px Scan Patterns & Scan-Rate Coupling | `RASTER`, `SERPENTINE`, `INTERLACED`, `LEAPFROG`, `RANDOM_VECTOR`, `MULTI_FRAME`, $10–800\text{ MHz}$ EBI to slow SEM, Poisson $N_p$ | M4 | Survey 2 & 3 |
| 22 | Split-Kernel CPU/CUDA Wavefront MC Engine | Nebula-style wavefront MC on `@njit` CPU & `@cuda.jit` GPU with quantum step-barrier & Snell refraction | M4 | Survey 1 & 2 |
| 23 | Full Particle Cascades & Unambiguous Genealogy | `track_id`/`parent_track_id`/`generation` classifying PE, BSE, SE1, SE2, SE3, SE4, Auger, X-ray, plasmon decay + 3D trajectories | M4 | Survey 2 & 3 |
| 24 | Everhart-Thornley Detector (ETD) Physics | Grid bias ($-50..+400\text{ V}$), post-accel, Al dead layer, YAG:Ce/P47 yield & decay, PMT excess noise, RC-BW streaking, Johnson/shot, dead time, ADC | M5 | Survey 3 |
| 25 | In-Lens / TTL SE Detector with Energy Filter | Immersion lens extraction (rejecting SE3) + retarding-field high-pass & Wien $\mathbf{E}\times\mathbf{B}$ band-pass filter | M5 | Survey 3 |
| 26 | Segmented Annular Solid-State BSE Detector | 4-quadrant/concentric-ring Si PIN/Schottky diode, dead layer, 3.6 eV/pair, Fano 0.115, TIA RC-BW, $A+B$ comp & $A-B$ topo | M5 | Survey 3 |
| 27 | CMSSW 5-Stage Decoupled Pipeline & Imaging | `GEN → SIM → HIT → DIGI → RECO` runner with fast re-digitization, multi-channel image formation, SNR/DQE | M5 | Survey 3 |
| 28 | ROOT / HDF5 / Parquet Columnar I/O | Pure-Python `.root` (`TTree` via `uproot`), `.parquet` (`pyarrow`), `.h5` (`h5py`) round-trip persistence | M5 | Survey 1 & 3 |
| 29 | Colab-Native 3D/2D Visualization & Mesh Export | Plotly WebGL 3D (geometry, color-coded trajectories w/ LOD, EM/charge slices), `.stl`/`.obj`/`.glb`/`.vtp`/`.html`, Matplotlib 2D + 16-bit TIFF/PNG | M6 | Survey 1 & 3 |
| 30 | CLI & Google Colab GPU Notebooks | `vsem-sim` CLI + 4 self-contained Colab GPU notebooks (zero-credential public GitHub install, CPU-verified) + README | M6 | Survey 1 & 3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orch Conv ID |
|---|------|-------|-------------|--------|------------------|
| M1 | `foundation_materials` | `.gitignore`, secret scanner, `pyproject.toml`, `.venv`, `core/` (constants, backend, schemas), `materials/` (TGeo elements/media, 11-material library, elastic/inelastic/phonon/T cross-sections) | none | DONE (25/25 unit tests, Gate PASS) | a222c4f8fb6e53980f134d722565d3ae |
| M2 | `geometry_tgeo` | `geometry/` (TGeo CSG/boolean/mesh shapes, `GeoManager`/`GeoVolume`/`GeoNode`, semiconductor macros, chamber/pole-piece/detector volumes, BVH ray navigator) | M1 | DONE (45/45 M2, 70/70 unit tests, Gate PASS) | 6150b9c15821eb4ee5329366e94c6a2f |
| M3 | `fields_charging_acc` | `fields/` (3D EM superposition, relativistic Boris/RK45), `charging/` (3D Poisson, RIC/PF/FN/SRH/breakdown, PVC/AVC/CCVC), `acc/` (flood, interleaved bias, PID) | M1, M2 | DONE (28/28 M3, 98/98 M1–M3, Gate PASS, `f5d5b0c`) | f9f30b8ade359c832eddba233e2b25b7 |
| M4 | `transport_beam` | `beam/` (aberrated 3D PSF, 0.1–10 nm/px scan patterns & rates), `transport/` (Numba CPU & CUDA wavefront MC, full cascades & SE1–SE4/Auger/X-ray genealogy, coupled EM/charging) | M1, M2, M3 | DONE (24/24 M4, 169/169 M1–M5 unit tests, Gate PASS, Auditor CLEAN) | 29e2c5ade3c145676ab67b75b48f6800 |
| M5 | `detectors_pipeline` | `detectors/` (ETD, In-Lens/TTL, Segmented SSD-BSE), `pipeline/` (CMSSW 5-stage runner, image formation, `.root`/`.parquet`/`.h5` I/O) | M1, M2 | DONE (47/47 M5, 117/117 M1+M2+M5, Gate PASS) | 93110a41a52e7863578de1d220f2ac22 |
| M6 | `viz_colab_cli` | `viz/` (Plotly 3D, VTK/STL/GLB export, 2D calibrated micrographs), `cli.py`, 4 Google Colab GPU notebooks + `README.md` | M2, M3, M4, M5 | DONE (27/27 M6, 196/196 M1–M6 unit tests, Gate PASS, Auditor CLEAN, `6481125`) | 9d9a8b2ee9de3aab6a14c14e228edd94 |
| E2E | `e2e_testing_track` | Opaque-box requirement-driven E2E test suite (`TEST_INFRA.md`, Tiers 1–4 tests, `TEST_READY.md`) | none (runs parallel) | DONE (93 tests, 30/30 features, TEST_READY.md published) | 442beb3bdaa5fdc19935d85af0b6ce71 |
| M7 | `final_e2e_hardening` | Final Milestone: Phase 1 (pass 100% E2E Tiers 1–4) → Phase 2 (Tier 5 white-box adversarial coverage hardening) | M1–M6, E2E | DONE (Phase 1 Tiers 1–4: 93/93 E2E + Phase 2 Tier 5: 30/30 adversarial E2E + 267/267 unit = 390/390 PASS, 0 warnings, 5/5 Gate PASS, Whole-Project Forensic Auditor CLEAN) | 8a492da85e44d0d810c6279e99c1f00b |
| M8 | `g10e_wide_atlas_and_3d_cdsem` | 8-case wide-FOV (`540×540` / `580×580 nm`) `SEMVision G10e` workbench (`01_finfet`..`08_beol_cdsem`), non-ideal 3D `SRAM M0` & reverse-modeled `FEOL`/`BEOL` CD-SEM (`sram_cases.py`, `cd_metrology_cases.py`), 24 GB VRAM chunked GPU pipeline (`chunked.py`, Notebook `06`), `<6 MB` WebGL Atlas (`g10e_viewer.py` + `g10e_assets/`), `AGENTS.md` & `skills/` | M1–M7 | DONE (10-Gate Workbench Quality Audit 8/8 PASS, `test_sram_cases.py` + `test_cd_metrology_cases.py` + `test_g10e_chamber_and_viewer.py` + `test_chunked_pipeline.py` PASS) | swarm-g10e-8case-atlas |

### M8: Wide-FOV SEMVision G10e 8-Case Atlas & Non-Ideal 3D Reverse-Modeled CD-SEM / SRAM

1. **8-Case Wide-FOV (`540 × 540 nm` / `580 × 580 nm`) Benchmark Suite**:
   - Parametric wide-FOV `SEMVisionG10ChamberBuilder` (`pole_piece_inner_radius_nm >= 440 nm`, `0` volume overlaps) hosting `01_finfet` (`WideFinFET11FinSpecimen`), `02_gaa` (`WideGAANanosheetArraySpecimen`), `03_feol_har` (`WideFEOLHAR5x5Specimen`), `04_beol` (`WideBEOL11LineSpecimen`), and `05_sram_meol` (`SRAMMEOLSpecimen`).
   - Watertight non-ideal 3D `TessellatedMesh` specimens in `sram_cases.py` and `cd_metrology_cases.py`: `06_sram_m0` (`WideSRAMM0NonIdeal3DSpecimen` 5-layer `M0 Cu -> cylindrical Tube W VD/VG -> MEOL MD -> RMG -> Fin` stack with capsule-rounded tips, `81.5°` CMP shoulders, and `3σ_LER = 1.50 nm`), `07_feol_cdsem` (`FEOLCDSEMOrthoBarSpecimen` orthogonal `TiN` bars on `SiO2` STI floor matching *Electronics* **14**(15):2973 & *Scanning* **35**(2):127–139), and `08_beol_cdsem` (`BEOLCDSEMDamasceneTrenchSpecimen` Low-k dual-damascene trenches & dog-bone T2T ends with ARDE RIE-lag `55.2 / 46.8 / 38.5 nm`, `82.2°–83.4°` SWA, and Palasantzas LER matching *Electronics* **15**(4):803).
2. **Speckle-Free, Mosaic-Free Multi-Condition & Energy-Filtered 2D SEM Signal Formation**:
   - Eliminates polka-dot speckles via `excess_noise_factor=1.0`, `pmt_excess_noise_factor=1.0`, `adc_v_max_V=500.0`, `thermal_noise_enabled=False`, `3×3` local MAD clamping, log-sum-exp Joint Bilateral Variance Stabilization, and `np.flipud`-aligned BLAS `sgemm` non-local homogenization (`0%` raw spike re-injection).
   - Eliminates multi-layer periodic mosaic blocks (`馬賽克方塊化`) via Nyquist MC sampling (`mc_px <= 0.34 * pitch`) under active immersion extraction (`extractor_V_nm ≈ -0.012 V/nm`), depth-dependent Rutherford multiple-scattering lateral blur ($\sigma_{\text{lat}}$ from `0 nm` on surface to `16.5 nm` on deep RMG), pure-surface attenuation (`surf_w <= 0.06`) on `>= 3 kV` multilayer BSE, and `sigma >= 135 nm` macro flat-fielding.
   - Decoupled Stage-4 re-digitization produces 4 In-Lens energy passbands (`Full`, `Wien E×B 0–12 eV SE1`, `Retarding >15 V`, `Low-Loss BSE >50 V`) plus `ETD` and 6-sector `BSE` `+ / −` topographic differential channels from a single saved `DetectorSimHit` list, alongside dense Scan Point `#0` (`>= 450–750` tracks) Thermo Fisher 5-zone Interaction Volume depth-order verification.
3. **3D WebGL Atlas Rendering Fidelity, `< 6 MB` Packaging & L4 24 GB VRAM Chunked GPU Pipeline**:
   - Synced `VSEM_NanoSpecimen_Stage` (`晶圓疊圖 / 模型結構`) and `Sample-Only 1:1 nm` (`1:1 俯視對齊 SEM` top-down camera preset) enforcing `depthWrite: !isVac && !isShell && effOp > 0.36` and a unified high-contrast semantic layer palette across all 8 cases.
   - Collapses subdivided `_BG_` `SiO2` filler boxes into a single `opacity=0.07` outer `ILD_SHELL` without internal wireframes while exempting Case 3 (`03_feol_har`) `H2_/H3_/H4_` so all 25 perforated HAR contact hole shafts remain visible in 3D and keeping Case 8 (`08_beol_cdsem`) `BCD3` Low-k damascene trenches at `opacity=0.84` for crisp Z-buffered 3D shading.
   - WebP (`quality=88–90`) + 0.1 nm decimated polylines + client-side `DecompressionStream('gzip')` keeps the 8-case standalone `SEMVision_G10e_Atlas_Viewer.html` strictly `< 6 MB`; `pipeline/chunked.py` (`VRAMBudgetConfig`, `run_chunked_pipeline`) and Notebook `06` provide OOM-safe 24 GB VRAM multi-batch frame/stripe/dose accumulation on Google Colab NVIDIA L4/T4/A100 GPUs.

---

## Interface Contracts

### Unit System (Global across all modules)
- **Length**: `nm` ($10^{-9}\text{ m}$)
- **Energy**: `eV`
- **Time**: `ns` ($10^{-9}\text{ s}$)
- **Potential**: `V`
- **Electric Field**: `V/nm` (note: $1\text{ V/nm} = 10^9\text{ V/m} = 10\text{ MV/cm}$)
- **Magnetic Field**: `T` (Tesla)
- **Temperature**: `K`
- **Current**: `pA` (beam) / `nA` (detector analog)

### `core/schema.py` ↔ All Modules (M1 → M2, M3, M4, M5, M6)
- `ParticleSpecies(IntEnum)`: `PE=0, BSE=1, SE1=2, SE2=3, SE3=4, SE4=5, AUGER=6, XRAY_CHAR=7, XRAY_BREM=8, ABSORBED=9`
- `ProcessType(IntEnum)`: `PRIMARY=0, ELASTIC=1, INELASTIC_PLASMON=2, INELASTIC_IONIZATION=3, PHONON_ACOUSTIC=4, PHONON_LO=5, POLARON_TRAP=6, BOUNDARY_CROSS=7, SURFACE_BARRIER=8, AUGER_EMIT=9, XRAY_EMIT=10, DETECTOR_HIT=11, TERMINATED=12`
- `BeamEvent`: `event_id, pixel_ix, pixel_iy, scan_time_ns, pos_nm[3], dir[3], energy_eV, beam_current_pA, dwell_time_ns`
- `SimTrack`: `track_id, parent_track_id, event_id, generation, species, origin_volume_id, initial_energy_eV, exit_energy_eV, path_length_nm, flags, traj_pos_nm (optional Nx3), traj_energy_eV (optional N), traj_time_ns (optional N)`
- `SimVertex`: `vertex_id, track_id, pos_nm[3], time_ns, process_type, volume_id, energy_loss_eV`
- `DetectorSimHit`: `hit_id, event_id, track_id, detector_id, segment_id, entry_pos_nm[3], entry_dir[3], entry_energy_eV, deposited_energy_eV, tof_ns, pixel_ix, pixel_iy, species, origin_volume_id`
- `DetectorDigi`: `detector_id, segment_id, shape_xy, n_hits, signal_analog, filtered_voltage_V, adc_counts (uint16), saturated (bool array), dead_time_lost_hits, metadata`
- `SEMImage`: `channels (dict[str, ndarray]), pixel_size_nm, dwell_time_ns, scan_rate_MHz, frame_count, snr_by_channel, dqe_by_channel, metadata`

### `materials/` ↔ `geometry/`, `charging/`, `transport/` (M1 → M2, M3, M4)
- `get_material(name: str) -> GeoMaterial` (supports all 11 standard materials + custom YAML)
- `MaterialCrossSections.total_imfp_nm(energy_eV, temperature_K) -> float`
- `MaterialCrossSections.sample_scattering(energy_eV, temperature_K, rng) -> (ProcessType, dE_eV, cos_theta, phi, secondary_energy_eV)`
- `GeoMaterial.conductivity_S_m(temperature_K, dose_rate_Gy_s, e_field_V_nm) -> float`

### `geometry/` ↔ `fields/`, `transport/`, `detectors/`, `viz/` (M2 → M3, M4, M5, M6)
- `GeoManager.compile() -> CompiledGeometry` (flat triangle buffer + BVH nodes + medium ID arrays suitable for Numba CPU/CUDA)
- `Navigator.locate_point(pos_nm) -> (node_id, medium_id)`
- `Navigator.find_next_boundary(pos_nm, dir, max_step_nm) -> (dist_nm, normal[3], next_node_id, next_medium_id)`
- `Navigator.safety_distance(pos_nm) -> float`
- `GeoManager.export_meshes() -> dict[str, trimesh.Trimesh]`

### `fields/` & `charging/` & `acc/` ↔ `transport/` (M3 → M4)
- `CompositeEMField.evaluate(pos_nm, time_ns) -> (E_V_nm[3], B_T[3])`
- `LorentzPusher.step(pos_nm, vel_nm_ns, energy_eV, em_field, dt_ns, time_ns) -> (new_pos, new_vel, new_energy)`
- `ChargingSolver.deposit_charge(pos_nm, charge_e, energy_dep_eV, dt_ns)`
- `ChargingSolver.update_fields(dt_ns, temperature_K) -> potential_3d_V`
- `ACCController.step_phase(time_ns, current_surface_potential_V) -> ACCAction(flood_on, E_ext_V_nm, V_ret_V)`

### `transport/` ↔ `detectors/` & `pipeline/` (M4 ↔ M5)
- `TransportEngine.run(geometry, beam_events, em_field=None, charging_solver=None, acc_controller=None, temperature_K=300.0, record_trajectories=False, backend="auto") -> SimResult(tracks, vertices, detector_hits, charging_state)`

### `detectors/` & `pipeline/` ↔ `viz/` & `cli.py` (M5 → M6)
- `DetectorBase.digitize(hits: list[DetectorSimHit], scan_config: ScanConfig, rng) -> DetectorDigi`
- `SimulationPipeline.run_all(config) -> PipelineOutput`
- `SimulationPipeline.redigitize(hits_path, detector_configs, scan_config) -> SEMImage`
- `save_root(path, sim_result, sem_image)` / `load_root(path)` / `save_hdf5(...)` / `save_parquet(...)`

---

## Security & Credential Hygiene (NON-NEGOTIABLE)
1. `.gitignore` MUST be created in M1 before any commit, excluding `.agents/`, `.env*`, `*token*`, `*secret*`, `*cookie*`, `*.pem`, `*.key`, `.venv/`, large `.root`/`.h5` outputs.
2. `scripts/check_secrets.py` MUST scan all tracked files and `.ipynb` notebooks for secret patterns (`ghp_`, `gho_`, `github_pat_`, `AIza`, `ya29.`, `sk-`, `BEGIN PRIVATE KEY`, `Authorization:`, embedded URL credentials, and platform token directories).
3. Colab notebooks MUST clone/install from the public HTTPS URL (`https://github.com/zerovirgo/VSEM_EB_SS.git`) with **zero credentials**, and document `google.colab.userdata` for private forks.
4. No subagent may ever print, log, commit, or expose any GitHub or Google Drive token.
