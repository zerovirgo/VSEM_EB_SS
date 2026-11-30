# VSEM_EB_SS — E2E Test Infrastructure & Coverage Plan (`TEST_INFRA.md`)

## 1. Overview & Opaque-Box Contract
The `tests/e2e/` test suite is an **opaque-box, requirement-driven** end-to-end verification suite for **VSEM_EB_SS**. Every test is authored strictly against:
- The user requirements in `.agents/teamwork/ORIGINAL_REQUEST.md`
- The global architecture, 30-feature inventory, unit system (`nm`, `eV`, `ns`, `V`, `V/nm`, `T`, `K`, `pA`, `nA`), interface contracts, and security rules in `PROJECT.md`

### Key Design Guarantees
- **Clean Collection Before Full Build**: All `vsem_eb_ss.*` and scientific third-party imports (`numpy`, `uproot`, `trimesh`, `plotly`, `h5py`, `pyarrow`, `PIL`) are deferred inside test functions, fixtures, and `tests/e2e/helpers.py`. Consequently, `pytest tests/e2e --collect-only` always succeeds with `0` collection errors.
- **No Silent Core Skips**: Core E2E tests never wrap `vsem_eb_ss` imports in `pytest.importorskip` or `try/except ImportError: pytest.skip`. If a required module or interface is missing at execution time, tests fail loudly.
- **Headless & Isolated Artifacts**: `tests/e2e/conftest.py` sets `MPLBACKEND=Agg` and isolates all generated `.root`, `.h5`, `.parquet`, `.html`, `.stl`, `.obj`, `.glb`, `.vtp`, `.tiff`, and `.png` files under `tmp_path / "e2e_artifacts"`.
- **Zero Credential Literals**: Security tests assemble synthetic token strings dynamically via concatenation inside `tmp_path` so static scanners never flag test files.

---

## 2. Environment & Hardware Assumptions
| Environment | Compute | Execution Notes |
|---|---|---|
| **Local VM / CI (CPU-only)** | 2 vCPU, 7.8 GiB RAM, Python 3.10–3.12 | Uses `.venv/bin/pytest` (or `/opt/pipx/bin/pytest` for collection), Numba `@njit` CPU backend, deterministic RNG (`np.random.default_rng(20261129)`). |
| **CUDASIM Verification (No GPU)** | Local CPU with `NUMBA_ENABLE_CUDASIM=1` | `test_t3_cpu_vs_cudasim_transport_parity` launches an isolated Python subprocess with `NUMBA_ENABLE_CUDASIM=1` set before `numba.cuda` import so CUDA kernels execute genuinely on CPU. |
| **Google Colab GPU (T4 / L4 / A100)** | CUDA GPU + optional CuPy | Auto-detected via `vsem_eb_ss.core.backend`. GPU-specific tests use `@pytest.mark.gpu_optional`. |

---

## 3. Pytest Marker Registration
Markers are registered programmatically in `tests/e2e/conftest.py::pytest_configure`:
- `tier1`: Feature coverage — isolated happy-path tests across all 30 features (6 modules, 38 tests)
- `tier2`: Boundary, corner, numerical stability, and negative input tests (6 modules, 36 tests)
- `tier3`: Cross-feature pairwise interaction tests (3 modules, 12 tests)
- `tier4`: End-to-end real-world semiconductor SEM/EBI application scenarios (6 modules, 7 tests)
- `gpu_optional`: Tests validating native CUDA acceleration when a hardware GPU is available

---

## 4. Runner Commands
```bash
# Collect all E2E tests (verifies syntax & marker registration without executing MC)
.venv/bin/pytest tests/e2e --collect-only -q

# Run the complete Tiers 1–4 E2E suite
.venv/bin/pytest tests/e2e -v

# Run individual tiers
.venv/bin/pytest tests/e2e -m tier1 -v
.venv/bin/pytest tests/e2e -m tier2 -v
.venv/bin/pytest tests/e2e -m tier3 -v
.venv/bin/pytest tests/e2e -m tier4 -v

# Run a single feature area or scenario
.venv/bin/pytest tests/e2e/test_tier1_detectors_pipeline.py -v
.venv/bin/pytest tests/e2e/test_tier4_pvc_via_inspection.py -v

# Verify CPU vs CUDASIM transport parity explicitly
.venv/bin/pytest tests/e2e/test_tier3_pipeline_optics_parity.py -k cudasim -v

# Profile test durations against the < 2–3 min CPU budget
.venv/bin/pytest tests/e2e --durations=15 -v
```

---

## 5. Runtime Budget (< 2–3 min on 2-Core CPU VM)
Compact geometries (`200–400 nm` lateral domains, `12^3–20^3` 3D Poisson grids), compact scan ROIs (`6×6` to `60×4` px), and statistically calibrated primary-electron (PE) budgets (`~18,322` PEs total across all Tiers 1–4, strictly `<= 25,000` PEs) preserve genuine physics while keeping total CPU execution under 2.5 minutes:

| Tier | Modules | Test Count | Calibrated PE Load | Est. CPU Runtime |
|---|---|---|---|---|
| **Tier 1** (Happy Path) | 6 (`test_tier1_*.py`) | 38 | ~2,058 PEs | ~18 s |
| **Tier 2** (Boundary / Negative) | 6 (`test_tier2_*.py`) | 36 | ~405 PEs | ~15 s |
| **Tier 3** (Cross-Feature Interactions) | 3 (`test_tier3_*.py`) | 12 | ~7,934 PEs | ~35 s |
| **Tier 4** (Real-World SEM/EBI Scenarios) | 6 (`test_tier4_*.py`) | 7 | ~7,925 PEs | ~45 s |
| **Total (incl. Numba JIT warmup)** | **21 test modules** | **93 tests** | **~18,322 PEs (<= 25,000)** | **~113 s (< 2.5 min)** |

---

## 6. Complete 30-Feature Traceability Matrix (`PROJECT.md` #1–#30)

| # | Feature (`PROJECT.md`) | Tier 1 Test(s) | Tier 2 Test(s) | Tier 3 Test(s) | Tier 4 Test(s) |
|---|---|---|---|---|---|
| 1 | Public Repo `.gitignore` & Secret Scanner | `test_tier1_foundation_materials.py::test_t1_gitignore_and_secret_scanner_clean`, `test_tier1_viz_colab_cli.py::test_t1_colab_notebooks_valid_json_public_url_zero_secrets` | `test_tier2_viz_cli_security_boundaries.py::test_t2_secret_scanner_detects_synthetic_token_patterns` | — | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_cli_secrets_and_colab_notebook_hygiene` |
| 2 | Dual-Backend Compute Layer | `test_tier1_foundation_materials.py::test_t1_backend_detection_cpu_and_cudasim` | `test_tier2_beam_transport_boundaries.py::test_t2_empty_beam_events_and_zero_electrons_handled_gracefully` | `test_tier3_pipeline_optics_parity.py::test_t3_cpu_vs_cudasim_transport_parity` | All Tier 4 scenarios |
| 3 | TGeo Element/Material/Medium Hierarchy | `test_tier1_foundation_materials.py::test_t1_tgeo_element_material_mixture_medium_hierarchy` | `test_tier2_materials_temperature_boundaries.py::test_t2_invalid_mixture_fractions_and_nonpositive_density_rejected` | `test_tier3_fields_detectors.py::test_t3_chamber_polepiece_se3_generation_and_etd_grid_bias` | `test_tier4_bse_comp_topo.py::test_t4_scenario4_multilayer_bse_comp_vs_topo` |
| 4 | Extended 11-Material Semiconductor Library | `test_tier1_foundation_materials.py::test_t1_eleven_semiconductor_materials_library_loaded` | `test_tier2_materials_temperature_boundaries.py::test_t2_invalid_material_name_raises_error` | `test_tier3_charging_interactions.py::test_t3_temperature_77k_300k_500k_charging_trend` | `test_tier4_pvc_via_inspection.py::test_t4_scenario1_grounded_vs_floating_via_pvc_ebi`, `test_tier4_bse_comp_topo.py::test_t4_scenario4_multilayer_bse_comp_vs_topo`, `test_tier4_cryo_vs_ht_charging.py::test_t4_scenario5_cryo_77k_300k_500k_pmma_sio2_charging` |
| 5 | Elastic Mott & Acoustic/LO Phonon + Polaron | `test_tier1_foundation_materials.py::test_t1_elastic_mott_acoustic_lo_phonon_and_polaron_mfp` | `test_tier2_materials_temperature_boundaries.py::test_t2_frohlich_lo_phonon_threshold_no_nan_or_domain_error`, `::test_t2_polaron_trapping_insulator_vs_metal_cutoff` | `test_tier3_charging_interactions.py::test_t3_temperature_77k_300k_500k_charging_trend` | `test_tier4_bse_comp_topo.py::test_t4_scenario4_multilayer_bse_comp_vs_topo`, `test_tier4_cryo_vs_ht_charging.py::test_t4_scenario5_cryo_77k_300k_500k_pmma_sio2_charging` |
| 6 | Inelastic FPA/Mermin & Inner-Shell Tables | `test_tier1_foundation_materials.py::test_t1_inelastic_fpa_mermin_and_innershell_sampling` | `test_tier2_materials_temperature_boundaries.py::test_t2_negative_energy_and_temperature_rejected` | `test_tier3_pipeline_optics_parity.py::test_t3_cpu_deterministic_seed_and_genealogy_integrity` | `test_tier4_finfet_cd_sem.py::test_t4_scenario3_finfet_cd_sem_0p5nm_dual_channels` |
| 7 | Dynamic Temperature Physics (77–600 K) | `test_tier1_foundation_materials.py::test_t1_dynamic_temperature_physics_77k_to_600k` | `test_tier2_materials_temperature_boundaries.py::test_t2_cryo_77k_bose_einstein_and_arrhenius_underflow_guard`, `::test_t2_negative_energy_and_temperature_rejected` | `test_tier3_charging_interactions.py::test_t3_temperature_77k_300k_500k_charging_trend` | `test_tier4_cryo_vs_ht_charging.py::test_t4_scenario5_cryo_77k_300k_500k_pmma_sio2_charging` |
| 8 | CMSSW Shared Data Tier Schemas | `test_tier1_foundation_materials.py::test_t1_cmssw_schema_dataclasses_and_enums` | `test_tier2_beam_transport_boundaries.py::test_t2_empty_beam_events_and_zero_electrons_handled_gracefully` | `test_tier3_pipeline_optics_parity.py::test_t3_cmssw_hit_persistence_and_instant_redigitization_sweep` | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 9 | ROOT TGeo Hierarchical Volume & Node Tree | `test_tier1_geometry_tgeo.py::test_t1_geomanager_volume_node_hierarchy_and_divide` | `test_tier2_geometry_boundaries.py::test_t2_overlapping_volumes_detected_by_check_overlaps`, `::test_t2_cyclic_volume_hierarchy_rejected` | `test_tier3_fields_detectors.py::test_t3_chamber_polepiece_se3_generation_and_etd_grid_bias` | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 10 | Hybrid CSG + Boolean + Tessellated Shapes | `test_tier1_geometry_tgeo.py::test_t1_csg_primitives_boolean_composite_and_tessellated_mesh`, `::test_t1_geometry_export_meshes_watertight_trimesh` | `test_tier2_geometry_boundaries.py::test_t2_nonpositive_shape_dimensions_rejected` | — | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 11 | Parametric Semiconductor Structure Macros | `test_tier1_geometry_tgeo.py::test_t1_parametric_semiconductor_macros_build_cleanly` | `test_tier2_geometry_boundaries.py::test_t2_semiconductor_macro_invalid_cd_exceeding_pitch_rejected` | `test_tier3_pipeline_optics_parity.py::test_t3_pixel_resolution_0p1_to_10nm_vs_aberrated_psf_edge_sharpness` | `test_tier4_pvc_via_inspection.py`, `test_tier4_har_contact_hole_acc.py`, `test_tier4_finfet_cd_sem.py`, `test_tier4_bse_comp_topo.py` |
| 12 | Physical Chamber, Pole Piece & Detector Volumes | `test_tier1_geometry_tgeo.py::test_t1_physical_chamber_polepiece_and_detector_volumes` | `test_tier2_geometry_boundaries.py::test_t2_domain_exit_terminates_cleanly_without_crash` | `test_tier3_fields_detectors.py::test_t3_chamber_polepiece_se3_generation_and_etd_grid_bias` | `test_tier4_finfet_cd_sem.py::test_t4_scenario3_finfet_cd_sem_0p5nm_dual_channels`, `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 13 | GPU/CPU BVH Ray-Triangle & Boundary Navigator | `test_tier1_geometry_tgeo.py::test_t1_compiled_bvh_locate_find_boundary_and_safety_distance`, `::test_t1_geometry_export_meshes_watertight_trimesh` | `test_tier2_geometry_boundaries.py::test_t2_grazing_incidence_and_coplanar_boundary_push_tolerance`, `::test_t2_domain_exit_terminates_cleanly_without_crash` | `test_tier3_pipeline_optics_parity.py::test_t3_cpu_deterministic_seed_and_genealogy_integrity` | `test_tier4_har_contact_hole_acc.py::test_t4_scenario2_har_sio2_contact_hole_charging_and_acc` |
| 14 | 3D EM Field Superposition | `test_tier1_fields_charging_acc.py::test_t1_composite_em_field_superposition_and_wien_balance` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_zero_magnetic_field_wien_mode_rejected`, `::test_t2_wien_filter_extreme_velocity_ratio_adaptive_dt` | `test_tier3_fields_detectors.py::test_t3_immersion_inlens_retarding_filter_voltage_contrast`, `::test_t3_wien_bandpass_filter_separates_shifted_se_spectra` | `test_tier4_pvc_via_inspection.py::test_t4_scenario1_grounded_vs_floating_via_pvc_ebi` |
| 15 | Relativistic Boris & Adaptive RK45 Lorentz Pusher | `test_tier1_fields_charging_acc.py::test_t1_boris_energy_conservation_and_rk45_electrostatic_push` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_electron_mirror_reflection_vs_leq_minus_e0`, `::test_t2_wien_filter_extreme_velocity_ratio_adaptive_dt` | `test_tier3_fields_detectors.py::test_t3_immersion_inlens_retarding_filter_voltage_contrast`, `test_tier3_pipeline_optics_parity.py::test_t3_cpu_deterministic_seed_and_genealogy_integrity` | `test_tier4_har_contact_hole_acc.py::test_t4_scenario2_har_sio2_contact_hole_charging_and_acc` |
| 16 | 3D Self-Consistent Heterogeneous Poisson Solver | `test_tier1_fields_charging_acc.py::test_t1_poisson_3d_heterogeneous_dirichlet_and_floating_conductor` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_charging_solver_stability_under_large_charge_chunk` | `test_tier3_charging_interactions.py::test_t3_charging_acc_interleaved_reduces_surface_potential`, `::test_t3_scan_pattern_leapfrog_vs_raster_dynamic_charging` | `test_tier4_pvc_via_inspection.py`, `test_tier4_har_contact_hole_acc.py`, `test_tier4_cryo_vs_ht_charging.py` |
| 17 | Charge Transport: RIC, PF, FN, SRH & Breakdown | `test_tier1_fields_charging_acc.py::test_t1_charge_transport_ric_poole_frenkel_fn_srh_conductivity` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_dielectric_breakdown_clamp_prevents_kv_divergence`, `test_tier2_materials_temperature_boundaries.py::test_t2_polaron_trapping_insulator_vs_metal_cutoff` | `test_tier3_charging_interactions.py::test_t3_temperature_77k_300k_500k_charging_trend` | `test_tier4_har_contact_hole_acc.py`, `test_tier4_cryo_vs_ht_charging.py` |
| 18 | Passive, Active & Transient Capacitive VC | `test_tier1_fields_charging_acc.py::test_t1_voltage_contrast_pvc_avc_and_transient_ccvc` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_electron_mirror_reflection_vs_leq_minus_e0` | `test_tier3_fields_detectors.py::test_t3_immersion_inlens_retarding_filter_voltage_contrast` | `test_tier4_pvc_via_inspection.py::test_t4_scenario1_grounded_vs_floating_via_pvc_ebi` |
| 19 | Auto Charge Control (ACC) | `test_tier1_fields_charging_acc.py::test_t1_acc_controller_flood_interleaved_bias_and_pid` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_acc_controller_overflood_bounds_and_invalid_setpoint` | `test_tier3_charging_interactions.py::test_t3_charging_acc_interleaved_reduces_surface_potential`, `::test_t3_charging_acc_pid_and_flood_stabilize_se_signal` | `test_tier4_har_contact_hole_acc.py::test_t4_scenario2_har_sio2_contact_hole_charging_and_acc` |
| 20 | Aberrated 3D Beam Optics & PSF | `test_tier1_beam_transport.py::test_t1_aberrated_3d_beam_psf_quadrature_and_envelope` | `test_tier2_beam_transport_boundaries.py::test_t2_extreme_stage_tilt_70deg_yield_enhancement`, `::test_t2_invalid_pixel_size_energy_and_scan_rate_rejected` | `test_tier3_pipeline_optics_parity.py::test_t3_pixel_resolution_0p1_to_10nm_vs_aberrated_psf_edge_sharpness` | `test_tier4_finfet_cd_sem.py::test_t4_scenario3_finfet_cd_sem_0p5nm_dual_channels` |
| 21 | 0.1–10 nm/px Scan Patterns & Scan-Rate Coupling | `test_tier1_beam_transport.py::test_t1_scan_patterns_all_modes_and_0p1_to_10nm_px`, `::test_t1_scan_rate_dwell_time_and_poisson_np_sampling` | `test_tier2_beam_transport_boundaries.py::test_t2_pixel_size_extremes_0p1nm_vs_10nm_oversampling_dose`, `::test_t2_high_speed_ebi_800mhz_low_current_poisson_zero_pixels`, `::test_t2_invalid_pixel_size_energy_and_scan_rate_rejected` | `test_tier3_charging_interactions.py::test_t3_scan_pattern_leapfrog_vs_raster_dynamic_charging`, `::test_t3_scan_pattern_interlaced_vs_raster_local_peak_potential`, `test_tier3_pipeline_optics_parity.py::test_t3_pixel_resolution_0p1_to_10nm_vs_aberrated_psf_edge_sharpness` | `test_tier4_pvc_via_inspection.py`, `test_tier4_finfet_cd_sem.py` |
| 22 | Split-Kernel CPU/CUDA Wavefront MC Engine | `test_tier1_beam_transport.py::test_t1_wavefront_mc_cpu_si_yield_and_barrier_refraction`, `::test_t1_transport_trajectory_recording_and_deterministic_seed` | `test_tier2_beam_transport_boundaries.py::test_t2_quantum_barrier_grazing_total_internal_reflection`, `::test_t2_extreme_stage_tilt_70deg_yield_enhancement` | `test_tier3_pipeline_optics_parity.py::test_t3_cpu_deterministic_seed_and_genealogy_integrity`, `::test_t3_cpu_vs_cudasim_transport_parity` | All Tier 4 scenarios |
| 23 | Full Particle Cascades & Unambiguous Genealogy | `test_tier1_beam_transport.py::test_t1_particle_cascade_genealogy_pe_bse_se1_se2_auger_xray`, `::test_t1_transport_trajectory_recording_and_deterministic_seed` | `test_tier2_beam_transport_boundaries.py::test_t2_empty_beam_events_and_zero_electrons_handled_gracefully` | `test_tier3_fields_detectors.py::test_t3_chamber_polepiece_se3_generation_and_etd_grid_bias`, `test_tier3_pipeline_optics_parity.py::test_t3_cpu_deterministic_seed_and_genealogy_integrity` | `test_tier4_finfet_cd_sem.py`, `test_tier4_cmssw_production_and_security.py` |
| 24 | Everhart-Thornley Detector (ETD) Physics | `test_tier1_detectors_pipeline.py::test_t1_etd_positive_grid_scintillator_pmt_and_adc_digitization` | `test_tier2_detectors_pipeline_boundaries.py::test_t2_etd_al_dead_layer_cutoff_zero_photons`, `::test_t2_etd_negative_grid_bias_repels_se_passes_bse`, `::test_t2_high_scan_rate_rc_bandwidth_streaking_tail`, `::test_t2_adc_saturation_flag_and_uint16_clamping`, `::test_t2_invalid_detector_configs_rejected` | `test_tier3_fields_detectors.py::test_t3_chamber_polepiece_se3_generation_and_etd_grid_bias`, `test_tier3_pipeline_optics_parity.py::test_t3_cmssw_hit_persistence_and_instant_redigitization_sweep` | `test_tier4_pvc_via_inspection.py`, `test_tier4_har_contact_hole_acc.py`, `test_tier4_finfet_cd_sem.py` |
| 25 | In-Lens / TTL SE Detector with Energy Filter | `test_tier1_detectors_pipeline.py::test_t1_inlens_ttl_immersion_extraction_and_energy_filters` | `test_tier2_fields_charging_acc_boundaries.py::test_t2_zero_magnetic_field_wien_mode_rejected`, `test_tier2_detectors_pipeline_boundaries.py::test_t2_invalid_detector_configs_rejected` | `test_tier3_fields_detectors.py::test_t3_immersion_inlens_retarding_filter_voltage_contrast`, `::test_t3_wien_bandpass_filter_separates_shifted_se_spectra` | `test_tier4_finfet_cd_sem.py::test_t4_scenario3_finfet_cd_sem_0p5nm_dual_channels` |
| 26 | Segmented Annular Solid-State BSE Detector | `test_tier1_detectors_pipeline.py::test_t1_segmented_ssd_bse_4quadrant_fano_and_ab_channels` | `test_tier2_detectors_pipeline_boundaries.py::test_t2_ssd_bse_low_kv_dead_layer_cutoff`, `::test_t2_ssd_bse_flat_wafer_a_minus_b_zero_mean_symmetry`, `::test_t2_high_scan_rate_rc_bandwidth_streaking_tail` | — | `test_tier4_bse_comp_topo.py::test_t4_scenario4_multilayer_bse_comp_vs_topo`, `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 27 | CMSSW 5-Stage Decoupled Pipeline & Imaging | `test_tier1_detectors_pipeline.py::test_t1_cmssw_5stage_pipeline_run_all_and_snr_dqe`, `::test_t1_pipeline_fast_redigitize_without_rerunning_mc` | `test_tier2_detectors_pipeline_boundaries.py::test_t2_invalid_detector_configs_rejected` | `test_tier3_pipeline_optics_parity.py::test_t3_cmssw_hit_persistence_and_instant_redigitization_sweep` | All Tier 4 scenarios |
| 28 | ROOT / HDF5 / Parquet Columnar I/O | `test_tier1_detectors_pipeline.py::test_t1_columnar_io_roundtrip_root_hdf5_and_parquet` | `test_tier2_detectors_pipeline_boundaries.py::test_t2_invalid_detector_configs_rejected` | `test_tier3_pipeline_optics_parity.py::test_t3_cmssw_hit_persistence_and_instant_redigitization_sweep` | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 29 | Colab-Native 3D/2D Visualization & Mesh Export | `test_tier1_viz_colab_cli.py::test_t1_plotly_3d_scene_geometry_trajectories_and_field_slices`, `::test_t1_mesh_and_trajectory_export_stl_obj_glb_vtp_html`, `::test_t1_2d_calibrated_sem_viewer_and_16bit_tiff_png_export` | `test_tier2_viz_cli_security_boundaries.py::test_t2_plotly_3d_lod_subsampling_large_trajectory_set`, `::test_t2_viz_missing_trajectories_warns_or_handles_gracefully`, `::test_t2_2d_image_viewer_handles_all_zero_and_saturated_channels` | — | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_full_cmssw_production_and_exports` |
| 30 | CLI & Google Colab GPU Notebooks | `test_tier1_viz_colab_cli.py::test_t1_cli_vsem_sim_help_and_minimal_run`, `::test_t1_colab_notebooks_valid_json_public_url_zero_secrets`, `::test_t1_readme_and_colab_badges_present` | `test_tier2_viz_cli_security_boundaries.py::test_t2_cli_invalid_arguments_and_missing_config_nonzero_exit` | — | `test_tier4_cmssw_production_and_security.py::test_t4_scenario6_cli_secrets_and_colab_notebook_hygiene` |
