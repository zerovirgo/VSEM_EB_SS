---
name: vsem-g10e-workbench-and-iv-audit
description: Build, upgrade, and audit wide-FOV (>=500x500 nm) SEMVision G10e multi-condition, energy-filtered, speckle-free 2D SEM images and Sample-Only 1:1 nm 3D specimen-electron interaction workbenches with dense Scan Point #0 Thermo Fisher 5-zone Interaction Volume verification and <6 MB standalone HTML bundling.
---

# VSEM SEMVision G10e Wide-FOV Workbench & Interaction Volume Audit Skill

Use this skill whenever adding benchmark cases, tuning SEM imaging SNR/contrast, modifying `src/vsem_eb_ss/viz/g10e_viewer.py` or `src/vsem_eb_ss/viz/g10e_assets/{viewer.js,engine.js,viewer.css}`, or auditing 3D electron–matter Interaction Volumes in `VSEM_EB_SS`.

## 1. Mandatory Feature Contract Across Every G10e Case

Every case in the `SEMVision_G10e_Atlas_Viewer.html` bundle must simultaneously satisfy **all 10 gates** enforced by `scripts/verify_g10e_workbench_quality.py`:

1. **Wide-FOV Periodic / Multi-Feature Specimen (`>= 500 × 500 nm`, standard `540 × 540 nm` over `580–600 nm` physical die patch)**:
   - Scale `SEMVisionG10ChamberBuilder` so `pole_piece_inner_radius_nm >= 440 nm > 0.5 * hypot(Lx, Ly)` (`410.1 nm`), `stage_radius_nm >= 455 nm`, and `chamber_radius_nm >= 1520 nm` (`0` volume overlaps).
2. **4 SEM Operating Conditions × 4 In-Lens Energy Filters × 8 Directional Views**:
   - Typically: (1) Low-kV surface topography / CD-SEM (`500–900 V`), (2) Pre-charge Passive Voltage Contrast (`PVC / ACC`, `550–900 V`), (3) Medium-kV Z-contrast / sidewall / ARDE (`1.8–3.2 kV`), (4) High-kV Elluminator deep see-through (`5.5–10.0 kV`).
   - Digitize `InLens` (`Full SE+BSE`), `InLens_WienSE1` (`Wien E×B 0–12 eV pure SE1`), `InLens_Ret15V` (`>15 eV`), and `InLens_LLBSE50V` (`>50 eV Low-Loss BSE`) from the **exact same saved Stage-3 `DetectorSimHit` list** (zero extra MC runs!).
   - Expose all 8 checkable views (`InLens`, `ETD`, `BSE_Sector_A..D`, `BSE_Low_Front`, `BSE_Low_Rear`) with `+ / −` polarity toggles for topographic differential imaging (`A − C`, `Front − Rear`) and **Auto Re-Normalize** (`P0.6–P99.4` -> human-eye SEM grayscale `[9, 248]`, `μ ≈ 115–135`, `σ ≈ 42–55`).
3. **Speckle-Free High-SNR Micrographs (Zero Polka-Dot Artifacts)**:
   - Configure detectors with `excess_noise_factor=1.0`, `pmt_excess_noise_factor=1.0`, `adc_v_max_V=500.0`, `thermal_noise_enabled=False`.
   - Apply `3×3` local `MAD` outlier clamping (`±2.8 * 1.4826 * MAD`), Kanaya–Okayama depth-attenuated (`exp(-d/λ_E)`) log-sum-exp Joint Bilateral Variance Stabilization + Kopf upsampling (`0%` raw spike re-injection), Gaussian probe PSF, and `np.flipud(guide_hi)` Y-aligned batch non-local iso-guide homogenization.
4. **Dual 3D Modes (`Full G10e Chamber` vs. `Sample-Only 1:1 nm`)**:
   - Keep full chamber view clearly labeled schematic (`300 mm` wafer vs `540 nm` specimen = `600,000 : 1`) and provide one-click **`Sample-Only 1:1 nm`** (`sampleOnlyView`) mode with true nanometer axes, scan-point pins `#0..#11`, render sampling slider (`1%–100%`), `Detected-Only` filter, and physics vertex table.
5. **12 Scan Points with `48/48` Detector Coverage & `>= 1,200` Audited Tracks (`100.0%` Pass Rate)**:
   - Every scan point `#0..#11` must have `>= 1` stored track hitting each of `det_inlens`, `det_etd`, `det_bse_annular`, and `det_bse_low`.
   - **Deep HAR Hole / East–West Trench `BSE_LOW` Shadowing Safeguard**: `BSE_LOW_FRONT` and `BSE_LOW_REAR` sit along `±Y` at grazing `~6.2°` takeoff (`z ≈ 95 nm`, `|y| ≈ 885 nm`). Scan points at the bottom of `>35 nm` deep contact holes or East–West horizontal trenches (`hw + rounded rim ≈ 24–27 nm`) are geometrically shadowed in `±Y`; set adaptive top-up `probe_sigma_nm >= 28–38 nm` (and `review_energy_eV >= 5.5 kV`) on `round_idx >= 1` so halo electrons graze the adjacent ridge crest and achieve `48/48` coverage in 2–3 rounds.
   - Normalize absorbed specimen cascade electrons (`TrackFlag` / raw `ABSORBED`) to `SE1` (`generation == 1` and `<= 5 nm` birth depth) or `SE2` (`generation > 1` or `> 5 nm` birth depth) with `fate="absorbed_specimen"` / `"trapped"` (`fate_group="absorbed_specimen"`).
6. **Dense Scan Point `#0` (`>= 450`, target `~700+` stored tracks) & Thermo Fisher 5-Zone Interaction Volume Teardrop**:
   - Fire an extra `130 PE` full-cascade (`1 eV` cutoff, `max_generation=6`, `enable_auger=True`, `enable_xray=True`, `enable_brem=True`) burst on Scan Point `#0`.
   - Choose Point `#0` `(x, y)` on a wide planar region (`>= 45 nm` from tall pillar edges) and `point_energy_eV` above K/L edges (`2.1–4.5 kV`) with `R_KO < |bottom_z_nm|` so `_compute_interaction_volume_profile` confirms `depth_order_valid == True`:
     $$\text{Auger } (\sim 0.5\text{–}3\text{ nm}) \lesssim \text{SE } (\sim 1\text{–}10\text{ nm}) < \text{BSE} < \text{Characteristic X-ray} \le \text{Continuum Bremsstrahlung Teardrop } (\le R_{\text{KO}})$$

---

## 2. Keeping Multi-Case Standalone HTML `< 6 MB`

1. **Co-Material Static Mesh Merging** (`_merge_case_meshes`): Merge non-DOI `Box` tiles sharing `(layer, material, role, color, opacity)` into a single indexed mesh while keeping `DOI_*` defect volumes separate and rounding vertices to `0.1 nm`.
2. **8-Bit WebP Data URLs** (`quality=88–90`): Cuts 2D view size `~7.5×` vs PNG (`~550 B` per `160×160` view at `> 48.5 dB` PSNR; browsers decode `data:image/webp;base64,...` natively via `new Image()`).
3. **Polyline & Vertex Compaction + Gzip (`compress_cases=True`)**: Decimate Point `#0` polylines to `11` points (`8` points on `#1..#11`) rounded to `0.1 nm`, keep 3 key physics audit vertices (`birth`, `mid-scatter`, `termination`) per track, and embed `window.VSEM_G10E_DATA.cases_gz_b64` decompressed client-side via `DecompressionStream('gzip')`.

---

## 3. End-to-End Build & Verification Commands

```bash
# 1. Run single wide-FOV case worker (CPU or Colab CUDA via --backend auto)
.venv/bin/python scripts/run_g10e_wide_case_worker.py --case feol_cdsem --out-json outputs/wide_cases/07_feol_cdsem.json

# 2. Merge all 8 case JSONs into standalone <6 MB HTML + SEM_3D_Project_G10e + diagnostic PNG sheets
.venv/bin/python scripts/merge_g10e_wide_atlas.py --in-dir outputs/wide_cases --out-html outputs/SEMVision_G10e_Atlas_Viewer.html

# 3. Validate JS syntax and run automated 10-gate workbench quality audit
node --check src/vsem_eb_ss/viz/g10e_assets/viewer.js
node --check src/vsem_eb_ss/viz/g10e_assets/engine.js
.venv/bin/python scripts/verify_g10e_workbench_quality.py --html outputs/SEMVision_G10e_Atlas_Viewer.html --expected-cases 8
```
