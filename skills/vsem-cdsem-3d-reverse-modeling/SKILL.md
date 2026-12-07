---
name: vsem-cdsem-3d-reverse-modeling
description: Reverse-engineer realistic non-ideal 3D FEOL and BEOL CD-SEM semiconductor specimens from published SEM micrographs and GDS layouts for VSEM_EB_SS Monte Carlo simulation, incorporating 2D/3D corner rounding, dog-bone end-bulging, trapezoidal sidewall angles (SWA), ARDE RIE-lag, and correlated Palasantzas LER/LWR & surface micro-roughness.
---

# VSEM CD-SEM 3D Non-Ideal Reverse Modeling Skill

Use this skill whenever building or calibrating **FEOL** or **BEOL Critical-Dimension SEM (`CD-SEM`)** 3D specimen models in `VSEM_EB_SS` (`src/vsem_eb_ss/geometry/cd_metrology_cases.py`), especially when matching real published wafer CD-SEM micrographs or extending the Li & Ding (*Scanning* **35**(2):127–139, 2013, `doi:10.1002/sca.21042`) trapezoidal/LER physics benchmark.

## 1. Why Manhattan Rectangular `Box` Primitives Fail for CD-SEM

Ideal GDS design layouts are sharp `90°` Manhattan rectangles (`方方正正`), whereas real lithography + RIE plasma etching produce three mandatory classes of 3D non-ideality that dominate `300 V – 2.0 kV` secondary-electron (`SE1 + SE2`) CD-SEM images:

1. **2D & 3D Corner Rounding (`邊緣 Rounding`)**:
   - **In-plane (`XY`)**: Optical/EUV proximity causes line-end shortening (`ΔL_pullback ~ 5–8 nm`), semicircular capsule tips (`R_tip ≈ 0.5 * CD`), or **BEOL damascene dog-bone / spoon-shaped bulbous trench ends** (`CD_bulb ≈ 1.35–1.55 * CD_waist`).
   - **Cross-sectional (`Z`)**: Top-corner shoulder rounding (`R_top ~ 4–6 nm`) broadens and smooths the SE edge-bloom peak, while bottom concave footing/fillet (`R_foot ~ 3–5 nm`) creates the asymmetric base flare and shadow trough next to the line foot.
2. **Imperfect Etch Aspect Ratio & Trapezoidal Sidewalls (`蝕刻深寬比不完美 / SWA / ARDE`)**:
   - **Sidewall Angle (`SWA < 90°`, typically `82.0°–85.5°`)**: Secondary electron yield scales approximately as $\delta(\theta) \propto \sec\theta$, making sloped sidewalls (`w_slope = H * cot(SWA)`) glow as bright edge-bloom bands whose width directly encodes `SWA` and `R_top`.
   - **Aspect-Ratio-Dependent Etch Lag (`ARDE` / `RIE Lag`) & Microloading**: Neutral/ion Knudsen transport into confined high-aspect-ratio openings causes short or narrow BEOL trenches/slots to etch shallower (`~38.5 nm`) than long open trenches (`~55.2 nm`), producing distinct trench-bottom gray levels due to geometric solid-angle SE wall reabsorption.
3. **Correlated Line-Edge / Line-Width & Surface Roughness (`LER / LWR & Surface Grain`)**:
   - Real sidewalls follow a 1D **Palasantzas power spectral density (`PSD`)** with RMS $\sigma_{\text{LER}} \approx 0.6\text{–}0.85\text{ nm}$ ($3\sigma \approx 1.8\text{–}2.5\text{ nm}$), correlation length $\xi \approx 16\text{–}24\text{ nm}$, and Hurst exponent $H \approx 0.75\text{–}0.80$:
     $$\text{PSD}_{1\text{D}}(k) \propto \frac{1}{\left(1 + k^2 \xi^2\right)^{1/2 + H}}, \qquad \text{PSD}_{2\text{D}}(k_x, k_y) \propto \frac{1}{\left(1 + (k_x^2 + k_y^2)\xi^2\right)^{1 + H}}$$

---

## 2. Canonical Watertight 3D Builders in `cd_metrology_cases.py`

Never construct non-ideal CD-SEM features out of overlapping boxes or open triangle sheets. Every volume passed to `VSEM_EB_SS`'s BVH ray navigator **must pass `trimesh.is_watertight == True` and `geo.check_overlaps() == []`**:

- **Protruding FEOL Gate / Fin / Mandrel Bars**: Use `build_nonideal_cd_bar_mesh(...)`:
  - Lofts **7 strictly increasing Z-rings** (`z = 0 -> 0.45 R_foot -> R_foot -> 0.5 H -> H - R_top -> H - 0.36 R_top -> H + grain_1d`) around a `CCW` capsule stadium perimeter perturbed by independent left/right `generate_correlated_ler_1d(...)` profiles.
  - Caps bottom (`-Z` winding) and top (`+Z` winding) via `_triangulate_polygon_2d` so the `TessellatedMesh` is 100% manifold and watertight.
  - Leave a **`>= 0.05 nm` vertical clearance** above the underlying substrate floor (`z_floor_top = -0.05 nm`, bar `z >= 0.0 nm`) to guarantee zero coplanar face-overlap false positives.
- **Etched BEOL Damascene Dielectric Trenches / Slots / Dual-Damascene Relief**: Use `evaluate_beol_damascene_heightfield(...)` + `build_heightfield_slab_mesh(xs, ys, z_top, z_bot_nm=-58.0)`:
  - Evaluates a $C^2$-continuous signed-distance S-profile (`0.5 * (1 - cos(pi * u^1.08))`) combining capsule/dog-bone XY contours, correlated LER along each trench wall, ARDE depth per feature class, and 2D Palasantzas fluorocarbon plasma micro-roughness.
  - `build_heightfield_slab_mesh` closes the perimeter walls and bottom fan without T-junctions (`validate=True`) and sits `0.08 nm` above the `Si3N4` etch-stop liner (`z in [-66.0, -58.08]`).

---

## 3. Critical Material & Rasterization Pitfalls (`避坑重點`)

1. **FEOL Material `eh_pair_energy_eV` & Polaron-Trapping SE Yield Check**:
   - In `src/vsem_eb_ss/materials/library.py`, `550 V` planar SE yields `δ` follow `Si (1.90) > Al (1.83) > TiN (1.67) > Cu (1.40) > Au (1.23) > W (1.06) > Si3N4 (0.91) > HfO2 (0.87) > C (0.85) > SiO2 (0.67) > PMMA (0.24)` (because `SiO2` has `eh_pair_energy_eV = 18.0 eV` + `polaron_C_nm_inv = 1.0 nm⁻¹`, whereas `Si` has `3.6 eV` and `0.0` trapping).
   - For FEOL bright-bar-on-dark-floor CD-SEM (e.g. Case 07, *Electronics* 14:2973 Fig. 2), place protruding `TiN` (`δ=1.67` + `sec(θ)` sidewall bloom) or `Si` fin/gate bars over an **`SiO2` STI / gate-oxide floor (`δ=0.67`)**, NEVER `TiN` (`1.67`) on bare `Si` (`1.90`)!
2. **Never Use `node.world_bounding_box()` for `TessellatedMesh` Surface Height or Guides**:
   - A heightfield slab's AABB covers the entire `580 × 580 nm` XY domain at `z_max ≈ +1 nm`, completely erasing trenches!
   - Always use:
     - **3D triangle barycentric rasterization** (`_rasterize_mesh_node_z` in `scripts/run_g10e_wide_case_worker.py`) when building 2D depth-aware bilateral guides and PVC potential barrier maps.
     - **Vertical downward ray-triangle intersection** (`_ray_intersect_faces` in `src/vsem_eb_ss/viz/g10e_viewer.py` `_infer_point_surface_info`) when computing local surface `z_surf_nm` for Interaction Volume depth histograms.
3. **Log-Sum-Exp Bilateral Stability on Steep `82°–85°` Sidewalls**:
   - Compute guide slopes in physical `nm/nm` units (`np.arcsinh(2.5 * np.gradient(z_surf, dx_nm))`) and subtract `np.min(d2)` across bilateral taps before `np.exp(-d2)` so steep curved sidewalls never underflow to zero.

---

## 4. Reference CD-SEM Alignment & Validation Workflow

1. Crop reference wafer SEM micrograph (and GDS design layout if available) to the exact physical `FOV` (`540 × 540 nm`), store under `assets/ref_cd_sem/` with open-access license provenance in `assets/ref_cd_sem/ATTRIBUTION.md`, and remember `serialize_sem_condition` uses `flip_y=True` (**image row `0` = world `+Y = +270 nm`**).
2. Populate `reference_comparison` (`layout_b64`, `ref_sem_b64`, `match_badge`, `citation`, `nonideal_tags`) in `serialize_g10e_case(...)` so Section `1B. 論文實測參考 CD-SEM · 逆向非理想 3D 對照` renders live side-by-side in the workbench UI.
3. Verify quantitative agreement (`Pearson r >= 0.70`, `SSIM`, and 1D cross-sectional CD-SEM line-scan profile overlay) via `scripts/merge_g10e_wide_atlas.py` and `scripts/verify_g10e_workbench_quality.py`.
