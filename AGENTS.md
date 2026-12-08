# AGENTS.md — Autonomous Agent Architecture, Physics Pitfalls & Compute Playbook (`VSEM_EB_SS`)

This document is the canonical engineering, physics, subagent-orchestration, and Colab/GPU resource guide for AI coding agents working on **`VSEM_EB_SS`** (`SEMVision G10e` 3D Specimen–Electron Interaction & Multi-Detector SEM/EBI/CD-SEM Workbench).

Before modifying simulation pipelines, 3D specimen geometries, detector digitization, or viewer bundles, read this playbook and the three modular domain skills in [`skills/`](skills/):

| Skill Directory | When to Read & Apply |
|---|---|
| [`skills/vsem-cdsem-3d-reverse-modeling/SKILL.md`](skills/vsem-cdsem-3d-reverse-modeling/SKILL.md) | Reverse-engineering non-ideal 3D FEOL/BEOL CD-SEM specimens from published SEM micrographs & GDS layouts (2D/3D corner rounding, dog-bone end-bulging, trapezoidal SWA, ARDE RIE-lag, Palasantzas PSD LER/LWR, watertight `TessellatedMesh` builders, and 1D/2D reference matching). |
| [`skills/vsem-g10e-workbench-and-iv-audit/SKILL.md`](skills/vsem-g10e-workbench-and-iv-audit/SKILL.md) | Building or upgrading wide-FOV (`>= 500 nm × 500 nm`) multi-condition / energy-filter / `+ / −` multi-view SEM images, speckle-free digitization, `Sample-Only 1:1 nm` 3D mode, dense Scan Point `#0` Thermo Fisher 5-zone Interaction Volume auditing, and `< 6 MB` standalone HTML bundling. |
| [`skills/vsem-subagent-colab-gpu-orchestration/SKILL.md`](skills/vsem-subagent-colab-gpu-orchestration/SKILL.md) | Parallel subagent wave scheduling (`Workspace: "inherit"`), per-case JSON isolation, Google Colab `T4 / L4 (24 GB VRAM) / A100` GPU offloading, browser verification + daemon cleanup, peer-review subagent consensus, and zero-secret GitHub push hygiene. |

---

## 1. Core Architecture & Global Unit Invariants

`VSEM_EB_SS` implements a decoupled 5-stage event/detector pipeline (`GEN -> SIM -> HIT -> DIGI -> RECO`):

1. **Global Physical Units (Never Mix Units!)**:
   - Length: **`nm`**, Energy: **`eV`**, Time: **`ns`** (`1 nm/ns = 1 m/s`), Potential: **`V`**, Electric field: **`V/nm`**, Magnetic field: **`T`**, Temperature: **`K`**, Current: **`pA`**.
2. **8-Case Wide-FOV (`540 × 540 nm`) G10e Benchmark Baseline**:
   - `01_finfet` (`WideFinFET11FinSpecimen`): 14 nm `11-Fin × 3-Gate` HKMG FinFET array (epi-bridge, fin-cut, floating gate-cut PVC).
   - `02_gaa` (`WideGAANanosheetArraySpecimen`): 2 nm 4-column `Si / Si0.75Ge0.25` cleaved 6-pair GAA superlattice & wrap-around `W` RMG.
   - `03_feol_har` (`WideFEOLHAR5x5Specimen`): `5 × 5` array of `40 nm` (`130 nm` deep) HAR contact holes (under-etched blind holes, merged pair, pinched CD).
   - `04_beol` (`WideBEOL11LineSpecimen`): `11-Line` BEOL `Cu` dual-damascene array (open-via floating line, EUV micro-bridge, mouse-bite notch, staggered buried `Cu` vias).
   - `05_sram_meol` (`SRAMMEOLSpecimen`, `580 × 580 nm`): `3 × 3` periodic 6T-SRAM MEOL array (open floating `W` MD contact PVC & buried Gate-to-MD SAC short).
   - `06_sram_m0` ([`WideSRAMM0NonIdeal3DSpecimen`](src/vsem_eb_ss/geometry/sram_cases.py), `580 × 580 nm`, `224 × 224` `2.41 nm/px`): Non-ideal 3D `2 × 2` 5-layer 6T-SRAM `M0 Cu -> cylindrical Tube W VD/VG -> MEOL MD -> RMG -> Fin` stack (`700 V` PVC to `10 kV` 5-layer see-through) with capsule-rounded `M0` tips, `81.5°` CMP beveled shoulders, `3σ_LER = 1.50 nm`, and 1:1 top-down 3D alignment.
   - `07_feol_cdsem` ([`FEOLCDSEMOrthoBarSpecimen`](src/vsem_eb_ss/geometry/cd_metrology_cases.py)): Non-ideal 3D FEOL `4 × 4` orthogonal `TiN` gate/hardmask bars on `SiO2` STI/gate-oxide floor over `Si` bulk, reverse-engineered from *Electronics* **14**(15):2973 (2025) Fig. 2 & Li/Ding *Scanning* **35**(2):127–139 (2013) (`doi:10.1002/sca.21042`).
   - `08_beol_cdsem` ([`BEOLCDSEMDamasceneTrenchSpecimen`](src/vsem_eb_ss/geometry/cd_metrology_cases.py)): Non-ideal 3D BEOL Low-k dual-damascene trench & Tip-to-Tip (`T2T`) module reverse-engineered from foundry Hitachi CD-SEM (*Electronics* **15**(4):803, 2026, Fig. 5 `Type-1 Original`) with dog-bone bulbous end rounding, ARDE RIE-lag (`55.2 / 46.8 / 38.5 nm`), `82.2°–83.4°` sloped sidewalls, and Palasantzas LER + plasma surface micro-roughness.

---

## 2. Resource Allocation Strategy (Local VM CPU vs. Subagents/`/swarm` vs. Colab GPU)

| Workload Tier | Recommended Execution Strategy | Typical Runtime & Budget |
|---|---|---|
| **1–2 Cases or Unit/Physics Iteration** | Local `NUMBA_NUM_THREADS=1 nice -n 15 .venv/bin/python scripts/run_g10e_wide_case_worker.py --case <key> --backend auto` | `~90–165 s` per case on CPU (`4` conditions + `12`-point full cascade + dense Point `#0`); preserves 2-vCPU VM healthcheck responsiveness. |
| **3–8 Cases Full Atlas Rebuild** | **Parallel `self` Subagents or `/swarm` Workers in Waves** (`Workspace: "inherit"`, **max 2 concurrent MC workers per wave** with `NUMBA_NUM_THREADS=1 nice -n 15`, strict disjoint file ownership where each worker writes only its own `<idx>_<case>.json`), followed by single-process `scripts/merge_g10e_wide_atlas.py`. | `~2.5–3.5 min` wall-clock per wave; zero file-edit contention and zero VM healthcheck starvation. |
| **Ultra-High-Dose Raw Unfiltered MC (`>= 256×256`, `>= 500 PE/px`)** | **Offload to Google Colab NVIDIA L4 (24 GB VRAM) / T4 / A100** using [`scripts/run_colab_gpu_g10e_cases.py`](scripts/run_colab_gpu_g10e_cases.py) (`--backend cuda --high-res --vram-limit-gb 24`) or [`notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb`](notebooks/06_l4_24gb_vram_chunked_accumulation_colab.ipynb) (`run_chunked_pipeline`). | `15–40×` faster wavefront transport; `24 GB` VRAM chunking guarantees zero CUDA OOM. |
| **Detector Filter / Bias Sweep (`Wien`, `Retarding`, `ETD Grid`)** | **Decoupled Stage-4 Re-Digitization** (`detector.digitize(saved_hits, scan)` or `vsem-sim redigitize --hits run.root`) — **never re-run Stage-2 Monte Carlo** just to sweep energy filters! | `< 0.2 s` per passband (`1000×` compute savings). |
| **Live WebGL / Canvas UI Verification** | Start `python3 -m http.server <PORT>` (`IsDaemon=True`), invoke `browser` subagent (`Model: "flash"`, `Workspace: "inherit"`), verify `0` console errors + visual evidence, then **immediately kill the HTTP daemon** so `0` background tasks remain. | `~45 s`; prevents orphaned servers or wrong-project port collisions. |

---

## 3. Top 15 Hard-Won Pitfalls & Mandatory Safeguards (`避坑注意事項`)

1. **Eliminating Polka-Dot / Salt-and-Pepper SEM Speckles (`一顆一顆亮點`)**:
   - **Root cause**: Setting PMT/scintillator `excess_noise_factor > 1.0`, letting high-dose pixels clip `adc_v_max_V` (`1.0 V` default at high gain), or blending `15–20%` raw un-pooled MC pixel counts back into variance-stabilized images creates unnatural bright single-pixel dots on low-PE-per-pixel grids.
   - **Mandatory fix**: Set `excess_noise_factor=1.0`, `pmt_excess_noise_factor=1.0`, `adc_v_max_V=500.0`, apply a `3×3` local `MAD` clamp (`±2.8 * 1.4826 * MAD`) on raw coarse rasters, and use **`0%` raw spike re-injection** before applying the Gaussian optical probe PSF (`σ ≈ 0.52–0.64 px`).
2. **Y-Axis Flip Mismatch Between Serialized Images & Homogenization Guides**:
   - [`serialize_sem_condition`](src/vsem_eb_ss/viz/g10e_viewer.py) encodes 2D arrays with `flip_y=True` (`row 0 == +Y == +270 nm`, matching top-down wafer coordinates where `+Y` is North/Up).
   - Any post-serialization guide tensor built on ascending `ys` (`[-270..+270 nm]`) **MUST** be flipped via `np.flipud(guide)` before non-local homogenization; forgetting `np.flipud` mirrors asymmetric defects (`Fin-Cut`, `Gate-Cut`, `Dog-Bone`, `CD-Pinch`) vertically!
3. **Bilateral Upsampling Underflow (`exp(-d2) -> 0`) on Steep 3D Curved Sidewalls**:
   - On continuous `82°–85°` 3D sidewalls (`Δz ~ 40–55 nm`), un-shifted Gaussian weights `exp(-d2)` can underflow below `1e-12` across all 16 `(4×4)` coarse neighbors, producing artificial black contours!
   - **Mandatory fix**: Always apply **log-sum-exp shift** (`d2 -= np.min(d2, axis=0, keepdims=True)`) and compute slopes in **resolution-invariant physical units** (`np.arcsinh(2.5 * np.gradient(z_surf, dx_nm))`).
4. **Never Use Outer AABB (`world_bounding_box()`) for `TessellatedMesh` Guides or Surface Height**:
   - A `580 × 580 nm` etched damascene `TessellatedMesh` slab has a single outer AABB `[-288..+288, -288..+288, -58..+1]`. Using `bmax[2]` flattens every trench, rounded corner, and LER wave!
   - **Mandatory fix**: Use 3D triangle barycentric rasterization (`_rasterize_mesh_node_z`) for 2D guide/PVC maps and vertical downward ray-triangle intersection (`_ray_intersect_faces` in [`_infer_point_surface_info`](src/vsem_eb_ss/viz/g10e_viewer.py)) for exact `z_surf_nm`.
5. **Material `eh_pair_energy_eV` & Polaron-Trapping SE Contrast Hierarchy in FEOL**:
   - In [`materials/library.py`](src/vsem_eb_ss/materials/library.py), `550 V` planar secondary-electron escape yields `δ` are governed by `eh_pair_energy_eV` and insulator `polaron_C_nm_inv` trapping: `Si (δ=1.90) > Al (1.83) > TiN (1.67) > Cu (1.40) > Au (1.23) > W (1.06) > Si3N4 (0.91) > HfO2 (0.87) > C (0.85) > SiO2 (0.67) > PMMA (0.24)`. Placing `TiN` (`δ=1.67` + `sec(θ)` sidewall bloom) or `Si` fin/gate bars over an etched `Si` floor (`δ=1.90`) inverts low-voltage SE contrast (`Pearson r < 0`); model protruding FEOL `TiN`/`Si` gate/fin bars over an `SiO2` STI/gate-oxide floor (`δ=0.67`) to reproduce bright-bar-on-dark-floor FEOL CD-SEM micrographs.
6. **Never Model CD-SEM Specimens as Sharp Manhattan Boxes (`方方正正`)**:
   - Ideal `90°` `Box` primitives lack top-shoulder rounding (`R_top`), bottom footing (`R_foot`), trapezoidal `sec(θ)` sidewall bloom (`SWA ~ 82°–85°`), 2D corner pull-back / dog-bone end-bulging, ARDE RIE-lag depth variation, and Palasantzas correlated LER/LWR (`doi:10.1002/sca.21042`). Always use [`cd_metrology_cases.py`](src/vsem_eb_ss/geometry/cd_metrology_cases.py) builders (`build_nonideal_cd_bar_mesh`, `build_heightfield_slab_mesh`).
7. **Preventing Low-Voltage Buried-Via Ghosts**:
   - At `500–900 V` (`R_KO ≈ 8–22 nm`), buried vias at `z < -34 nm` are physically unreachable. Guides must weight subsurface layers by Kanaya–Okayama exponential attenuation `exp(-d_top / λ_E) - exp(-d_bot / λ_E)` (`λ_SE ≈ 0.13 * R_KO`, `λ_BSE ≈ 0.46 * R_KO`), never flat Z-projections.
8. **Zero-Overlap Wide-FOV (`>= 540 nm`) G10e Chamber Scaling**:
   - A `580 × 580 nm` specimen has half-diagonal `0.5 * sqrt(580^2 + 580^2) = 410.1 nm`. `pole_piece_inner_radius_nm` **must exceed `435 nm`** (`>= 440 nm`), `stage_radius_nm >= 455 nm`, and `chamber_radius_nm >= 1520 nm`, and Z-layers must tile disjointly (`_tile_z_layer_boxes`) with `>= 0.05 nm` Z clearance beneath `TessellatedMesh` bottoms (`geo.check_overlaps() == []`).
9. **300 mm Wafer vs. Nanometer Specimen Scale Disparity (`600,000 : 1`)**:
   - Never render a `540 nm` specimen visibly enlarged on a literal `300 mm` wafer without labeling the chamber view schematic; provide the dedicated **`Sample-Only 1:1 nm`** mode (`sampleOnlyView`) with true nanometer coordinates and axes.
10. **Particle Species Hygiene (`ABSORBED` Normalization)**:
    - Cascade electrons generated inside the specimen that stop below work-function/cutoff carry `TrackFlag` / raw species `ABSORBED` in transport output. Normalize specimen cascade tracks to physical `SE1` (`generation == 1` and `<= 5 nm` birth depth) or `SE2` (`generation > 1` or `> 5 nm` birth depth) with `fate="absorbed_specimen"` / `"trapped"` (`fate_group="absorbed_specimen"`) so `"ABSORBED"` never leaks as a fake particle species.
11. **Dense Scan Point `#0` Placement for Textbook 5-Zone Thermo Fisher Interaction Volume**:
    - Place Scan Point `#0` (`scan_points_xy[0]`) on a **planar / wide mesa region** (`>= 45 nm` clear of tall narrow pillar sidewalls) and choose `point_energy_eV` above key K/L ionization edges (`>= 2.1 kV` for `Si_K = 1839 eV`) while keeping `R_KO(E_0) < |specimen.bottom_z_nm|`. This guarantees `>= 450–750` stored tracks populate all 5 zones in strict theoretical depth order (`Auger (~0.5–3 nm) ≲ SE (~1–10 nm) < BSE < Char X-ray <= Continuum Teardrop (<= R_KO)`) without stage punch-through.
12. **Repository Security, `.gitignore` Invariants & `< 6 MB` Standalone HTML Budget**:
    - **NEVER remove `.agents/` from `.gitignore`** (enforced by unit & e2e security tests!); commit reusable skills under [`skills/`](skills/) at repository root.
    - **NEVER** create filenames matching `*token*`, `*secret*`, `*cookie*`, or `*credential*`, and never write internal runtime credential directory paths in docs or code; always run `python scripts/check_secrets.py`.
    - Keep `SEMVision_G10e_Atlas_Viewer.html` **`< 6,000,000` bytes** by combining co-material static meshes, encoding views as WebP (`quality=88–90`), rounding stored polyline vertices to `0.1 nm`, and setting `compress_cases=True` (`window.VSEM_G10E_DATA.cases_gz_b64` + browser `DecompressionStream('gzip')`).
13. **Eliminating Multi-Layer Periodic Mosaic Blocks (`馬賽克方塊化`) & Nyquist Moiré Contrast Flips**:
    - Sampling dense periodic interconnects (e.g. `36–42 nm` M0 pitch) below Shannon–Nyquist (`mc_px > 0.5 * pitch`) or omitting immersion extraction field (`extractor_V_nm = 0.0` under `0.042 T` magnetic lens) causes Moiré contrast flips and dead `ETD` SE1 channels, while projecting orthogonal buried Manhattan boxes (`M0 × Via × MD × RMG`) with `0 nm` lateral scattering blur + raw `np.gradient(z_depth)` spikes carves `2×3 px` QR-code mosaic squares at `3.2–10 kV`.
    - **Mandatory fix**: Keep `mc_px <= 14.2 nm` (`<= 0.34 * pitch`, `mc_n >= 38` at LV) with active immersion extraction (`extractor_V_nm ≈ -0.012 V/nm`), embed sub-layers inside single parent ILD slabs (`_tile_z_layer_contained` + analytical `Tube` vias) to cut BVH GeoNodes ~4×, apply depth-dependent Rutherford multiple-scattering Gaussian lateral spread ($\sigma_{\text{lat}} = 0\text{ nm}$ on top surface, `~6.6 nm` at via depth, `~11.5–16.5 nm` at deep `MEOL/RMG`), never overwrite surface slope magnitude `g5` with subsurface gradients, attenuate pure-surface guide channels (`surf_w <= 0.06`) on `>= 3 kV` multilayer BSE so trench-shadowed vias (`Unlanded VD`) never form dark bullseye holes, vectorize non-local distance matrices via BLAS `sgemm` (`||x||^2 + ||y||^2 - 2 x @ y.T`), and use macro flat-fielding `sigma >= 135 nm` so periodic lines never beat against local vignette normalization.
14. **3D Specimen-to-2D SEM 1:1 Visual Alignment, Sculptural `ILD_SHELL` Exemptions & Mandatory Multimodal Self-Inspection (`view_file`)**:
    - Subdivided `_tile_z_layer_boxes` `*_BG_*` `SiO2` filler tiles create thousands of internal wireframe partition walls, and `depthWrite: effOp > 0.62` at `opacityScale = 0.68` disables Z-buffering on all solid metals (`0.88 * 0.68 = 0.598 <= 0.62`), rendering deep `-170 nm` substrates over `+9 nm` top copper lines.
    - **Mandatory fix**:
      - Collapse `_BG_` dielectric tiles into 1 outer `ILD_SHELL` bounding box (`opacity=0.07`, no internal wireframes), **except** in Case 3 (`03_feol_har`) where `H2_/H3_/H4_` slices **must be exempted** from `ILD_SHELL` collapse so all 25 perforated HAR hole shafts (`H3_HAR_SiO2_25Hole_Matrix`, `opacity=0.36`) and chamfered `Si3N4` rims (`H4_Si3N4_Chamfer_Rim`, `opacity=0.80`) remain visible in 3D.
      - Keep Case 8 (`08_beol_cdsem`) `BCD3_3D_LowK_Damascene_Trenches` Low-k heightfield at `opacity=0.84` so `depthWrite` stays active (`effOp = 0.84 * 0.68 = 0.571 > 0.36`) across the sculptural 3D damascene trenches and dog-bone T2T ends.
      - Sync `depthWrite: !isVac && !isShell && effOp > 0.36` and the high-contrast semantic per-layer color palette (`#ff5d73` floating PVC across all 8 cases, tiered `Cu` lines/vias, 3-tier `W` vias/MEOL-MD/FEOL-RMG, `#f4b942` `TiN` bars on `#355070` STI floor, `#39c5cf` `Si0.75Ge0.25`, `#3fb950` active `Si` vs `#2b3a4a` `Si` bulk) identically across **`VSEM_NanoSpecimen_Stage` (`晶圓疊圖 / 模型結構`)** and **`Sample-Only 1:1 nm`** + `1:1 俯視對齊 SEM` (`+X` Right, `+Y` Up), and **always inspect every generated SEM micrograph & 3D screenshot directly via `view_file` (multimodal vision)** before delivery.
15. **2-vCPU Remote VM Healthcheck Stability & `/swarm` Disjoint File Ownership**:
    - Running uncapped multi-threaded Numba MC kernels simultaneously on a 2-vCPU remote devbox pegs 100% CPU across all cores and can starve the container healthcheck/heartbeat daemon.
    - **Mandatory fix**: Always prefix heavy Numba MC commands with `NUMBA_NUM_THREADS=1 nice -n 15`, schedule **at most 2 concurrent MC workers per wave**, and enforce strict `/swarm` / subagent **disjoint file ownership** (freeze shared `src/` & `scripts/` before launching waves; each worker writes exclusively to its assigned `<idx>_<case>.json` or explicitly owned doc/test slice).

---

## 4. Mandatory Pre-Commit & Peer-Review Consensus Gate

Before committing or pushing any changes to `https://github.com/zerovirgo/VSEM_EB_SS`:

1. **Automated Linting, Unit Tests, 10-Gate Workbench Audit & Secret Scan**:
   ```bash
   .venv/bin/ruff check src tests scripts
   NUMBA_NUM_THREADS=1 nice -n 15 .venv/bin/pytest -q tests/unit/test_cd_metrology_cases.py tests/unit/test_sram_cases.py tests/unit/test_g10e_chamber_and_viewer.py tests/unit/test_m1_foundation_materials.py
   .venv/bin/python scripts/verify_g10e_workbench_quality.py --html outputs/SEMVision_G10e_Atlas_Viewer.html --expected-cases 8
   .venv/bin/python scripts/check_secrets.py
   ```
2. **Independent Reviewer Subagent Consensus**:
   - Spawn a separate Reviewer subagent (`self`, `Workspace: "inherit"`) to audit new geometry/physics modules, skills, and `AGENTS.md`.
   - Discuss findings via `send_message`, apply agreed improvements, re-run the verification commands above, and only commit & push after explicit consensus is reached.
3. **Git & GitHub CLI Discipline**:
   - Run `git` and `gh` as **separate** commands (never chain `gh ... && git ...` on one shell line).
   - Verify `git status` so ignored large outputs (`outputs/`, `*.zip`) or scratch files are never staged.
