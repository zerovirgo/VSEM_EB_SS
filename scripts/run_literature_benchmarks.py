"""Literature-Reconstructed Semiconductor SEM/EBI Benchmark Suite for VSEM_EB_SS.

Reconstructs 4 peer-reviewed / conference semiconductor device structures in 3D,
infers their SEM/EBI machine configurations, executes full-physics Monte Carlo +
EM + Charging simulations using VSEM_EB_SS, and exports publication-grade 2D SEM
micrographs, multi-channel comparison dashboards, interactive 3D HTML scenes,
3D CAD meshes (.glb), lossless 16-bit TIFFs, and quantitative metrics JSON.

Cases:
  1. finfet   — FEOL N7/N5 3-Fin HKMG FinFET Top-Down CD-SEM (Orji et al., Nature Electronics 2018;
                Kim et al., Electronics 2020; Villarrubia et al., NIST 2021)
  2. gaa      — FEOL 6-Stack Si/Si0.75Ge0.25 GAA Nanosheet Inner-Spacer Cavity Cross-Section SEM
                (Wang et al., Nanomaterials 16(2), 145, 2026 — 5 kV FE-SEM)
  3. feol_har — FEOL High-Aspect-Ratio (HAR) 30 nm Contact Hole Pre-Charge Voltage Contrast EBI
                (Babin et al., Proc. SPIE 8324, 832425, 2012 — 500 eV + 3.5 kV extractor + flood pre-charge)
  4. beol     — BEOL Dual-Damascene Cu/SiO2 Metal Lines + Open-Via PVC + EUV Micro-Bridge Defect
                (Yu et al., JVST B 40, 023207, 2022; Das et al., Proc. SPIE 10959, 2019)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from vsem_eb_ss.acc.controller import ACCConfig, ACCController, ACCMode
from vsem_eb_ss.beam.optics import BeamConfig
from vsem_eb_ss.charging.poisson import ChargingSolver
from vsem_eb_ss.core.constants import electrons_per_pixel
from vsem_eb_ss.core.schema import ParticleSpecies, ScanConfig, SEMImage
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.fields.em_fields import (
    ExtractorField,
)
from vsem_eb_ss.geometry.semiconductor import (
    ChamberBuilder,
    SEMVisionG10ChamberBuilder,
    VolumeRole,
)
from vsem_eb_ss.geometry.shapes import BoolOp, Box, CompositeShape, Tube
from vsem_eb_ss.geometry.sram_cases import (
    SRAMBEOLM0Specimen,
    SRAMMEOLSpecimen,
    WideSRAMM0NonIdeal3DSpecimen,
    build_sram_chamber_geometry,
)
from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume, translation_matrix
from vsem_eb_ss.materials.library import get_material
from vsem_eb_ss.materials.material import GeoMaterial, GeoMixture, MaterialCategory
from vsem_eb_ss.pipeline.chunked import VRAMBudgetConfig, run_chunked_pipeline
from vsem_eb_ss.pipeline.runner import PipelineConfig
from vsem_eb_ss.viz.exporters import export_glb, export_html
from vsem_eb_ss.viz.g10e_viewer import (
    build_g10e_viewer_html,
    export_g10e_project_dir,
    serialize_g10e_case,
)
from vsem_eb_ss.viz.image2d import plot_sem_image, save_figure, save_tiff16
from vsem_eb_ss.viz.scene3d import build_3d_scene

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_sige25_material() -> GeoMaterial:
    """Create physical epitaxial Si_0.75 Ge_0.25 alloy via ROOT-style GeoMixture."""
    return GeoMixture.from_atom_counts(
        name="Si0.75Ge0.25",
        density_g_cm3=3.07,
        atom_counts={"Si": 0.75, "Ge": 0.25},
        category=MaterialCategory.SEMICONDUCTOR,
        band_gap_eV=0.98,
        electron_affinity_eV=4.03,
        work_function_eV=4.75,
        fermi_energy_eV=4.50,
        eps_r_static=12.8,
        eps_r_inf=12.8,
        plasmon_energy_eV=16.5,
        plasmon_damping_eV=3.4,
        sigma_0_S_m=1.0e3,
        mobility_cm2_Vs=900.0,
        eh_pair_energy_eV=3.45,
        sound_velocity_m_s=7600.0,
    )


def add_disjoint_box(
    mgr: GeoManager,
    parent: GeoVolume,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    medium: Any,
    role: VolumeRole = VolumeRole.SPECIMEN,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Place an axis-aligned box spanning [x0,x1] x [y0,y1] x [z0,z1] into parent."""
    lx = float(x1 - x0)
    ly = float(y1 - y0)
    lz = float(z1 - z0)
    if lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
        return
    meta: dict[str, Any] = {"role": int(role)}
    if extra_meta:
        meta.update(extra_meta)
    vol = GeoVolume(name=name, shape=Box(lx, ly, lz), medium=medium, metadata=meta)
    parent.add_node(
        vol,
        copy_id=0,
        transform_4x4=translation_matrix(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)),
        metadata=meta,
    )


def build_compact_chamber(
    specimen: Any,
    *,
    wd_nm: float = 105.0,
    chamber_r_nm: float = 420.0,
    pole_r_in_nm: float = 115.0,
    pole_r_out_nm: float = 320.0,
    pole_h_nm: float = 18.0,
    inlens_r_min_frac: float = 0.02,
    inlens_r_max_frac: float = 0.98,
    chamber_model: str | None = None,
) -> GeoManager:
    """Wrap any custom specimen in a zero-overlap SEMVision G10e or compact SEM/EBI chamber."""
    model = (chamber_model or _OVERRIDES.chamber_model).strip().lower()
    is_wide_ch = float(chamber_r_nm) > 900.0
    stage_r = min(840.0, 0.56 * float(chamber_r_nm)) if float(chamber_r_nm) > 600.0 else min(280.0, 0.56 * float(chamber_r_nm))
    if model in ("g10", "g10e"):
        eff_h = max(34.0 if is_wide_ch else 24.0, float(pole_h_nm))
        eff_r_out = min(float(pole_r_out_nm), (0.53 if is_wide_ch else 0.78) * float(chamber_r_nm))
        eff_r_in = min(float(pole_r_in_nm), eff_r_out - 40.0)
        g10 = SEMVisionG10ChamberBuilder(
            working_distance_nm=wd_nm,
            chamber_radius_nm=chamber_r_nm,
            wall_thickness_nm=30.0,
            chamber_bottom_z_nm=specimen.bottom_z_nm - 75.0,
            chamber_top_z_nm=wd_nm + eff_h + (180.0 if is_wide_ch else 120.0),
            stage_radius_nm=stage_r,
            stage_thickness_nm=36.0,
            wafer_bottom_z_nm=specimen.bottom_z_nm,
            pole_piece_inner_radius_nm=eff_r_in,
            pole_piece_outer_radius_nm=eff_r_out,
            pole_piece_height_nm=eff_h,
            inlens_r_min_frac=max(0.03 if is_wide_ch else 0.04, inlens_r_min_frac),
            inlens_r_max_frac=min(0.92 if is_wide_ch else 0.90, inlens_r_max_frac),
            bse_n_quadrants=4,
            bse_n_rings=1,
            etd_grid_bias_V=300.0,
            etd_radius_scale=2.8 if is_wide_ch else 2.5,
            low_angle_bse_scale=3.0 if is_wide_ch else 2.8,
            low_angle_bse_radial_frac=0.58 if is_wide_ch else 0.54,
        )
        geo = g10.build(specimen=specimen)
    else:
        chamber = ChamberBuilder(
            working_distance_nm=wd_nm,
            chamber_radius_nm=chamber_r_nm,
            wall_thickness_nm=30.0,
            chamber_bottom_z_nm=specimen.bottom_z_nm - 60.0,
            chamber_top_z_nm=wd_nm + pole_h_nm + 120.0,
            stage_radius_nm=stage_r,
            stage_thickness_nm=30.0,
            wafer_bottom_z_nm=specimen.bottom_z_nm,
            pole_piece_inner_radius_nm=pole_r_in_nm,
            pole_piece_outer_radius_nm=pole_r_out_nm,
            pole_piece_height_nm=pole_h_nm,
            inlens_r_min_frac=inlens_r_min_frac,
            inlens_r_max_frac=inlens_r_max_frac,
            bse_n_quadrants=4,
            bse_n_rings=1,
            etd_grid_bias_V=300.0,
        )
        geo = chamber.build(specimen=specimen)
    overlaps = geo.check_overlaps()
    if overlaps:
        raise RuntimeError(f"Geometry overlaps detected ({len(overlaps)}): {overlaps[:3]}")
    return geo


def make_inlens_detector(*, retarding_grid_V: float = 0.0) -> InLensDetector:
    """Create speckle-free, unclipped In-Lens SE/LL-BSE detector (`adc_v_max_V=500 V`, `F=1.0`)."""
    return InLensDetector(
        InLensConfig(
            detector_id=1,
            name="InLens",
            retarding_grid_V=retarding_grid_V,
            dead_time_ns=0.0,
            bandwidth_MHz=50.0,
            excess_noise_factor=1.0,
            adc_v_max_V=500.0,
            thermal_noise_enabled=False,
        )
    )


def make_etd_detector(*, grid_bias_V: float = 300.0) -> EverhartThornleyDetector:
    """Create speckle-free, unclipped Everhart-Thornley detector (`adc_v_max_V=500 V`, `F=1.0`)."""
    return EverhartThornleyDetector(
        ETDConfig(
            detector_id=0,
            name="ETD",
            grid_bias_V=grid_bias_V,
            scintillator="P47",
            dead_time_ns=0.0,
            bandwidth_MHz=50.0,
            excess_noise_factor=1.0,
            pmt_excess_noise_factor=1.0,
            adc_v_max_V=500.0,
            thermal_noise_enabled=False,
        )
    )


def make_bse_detector() -> SegmentedBSEDetector:
    """Create 4-sector + optional G10e 2-grazing-diode BSE detector matching active chamber model."""
    n_low = 2 if _OVERRIDES.chamber_model.strip().lower() in ("g10", "g10e") else 0
    return SegmentedBSEDetector(
        BSESSDConfig(
            detector_id=2,
            name="BSE_SSD",
            dead_layer_nm=5.0,
            dead_time_ns=0.0,
            bandwidth_MHz=50.0,
            n_low_angle=n_low,
            adc_v_max_V=500.0,
            thermal_noise_enabled=False,
        )
    )


def _merge_extra_channels(img: SEMImage, tag: str) -> dict[str, np.ndarray]:
    """Extract non-raw-segment channels from a secondary SEMImage mode with a descriptive suffix."""
    extra: dict[str, np.ndarray] = {}
    for ch_name, arr in img.channels.items():
        if ch_name.startswith("BSE_SEG_"):
            continue
        extra[f"{ch_name}_{tag}"] = np.asarray(arr, dtype=np.float64)
    return extra


def get_ch(img: SEMImage, name: str) -> np.ndarray:
    """Case-insensitive channel extraction."""
    if name in img.channels:
        return np.asarray(img.channels[name], dtype=np.float64)
    low = name.lower()
    for k, v in img.channels.items():
        if k.lower() == low or low in k.lower():
            return np.asarray(v, dtype=np.float64)
    raise KeyError(f"Channel {name!r} not found in {list(img.channels.keys())}")


@dataclass
class RecipeOverrides:
    """SEMVision G10e-style recipe & L4 24GB VRAM budget overrides."""

    beam_current_pA: float | None = None
    data_rate_MHz: float | None = None
    dwell_time_ns: float | None = None
    frames: int | None = None
    dose_scale: float = 1.0
    gamma: float = 1.0
    vram_limit_gb: float = 24.0
    max_pe_per_batch: int | None = None
    chamber_model: str = "g10e"


_OVERRIDES = RecipeOverrides()
_G10E_CASES: list[dict[str, Any]] = []


def norm_gray(arr: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.5) -> np.ndarray:
    """Robust percentile stretch + optional gamma to [0, 1] for SEM micrograph display."""
    a = np.asarray(arr, dtype=np.float64)
    lo, hi = np.percentile(a, [p_lo, p_hi])
    if hi <= lo + 1e-12:
        lo, hi = float(np.min(a)), float(np.max(a))
    if hi <= lo + 1e-12:
        return np.zeros_like(a)
    out = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    if _OVERRIDES.gamma != 1.0 and _OVERRIDES.gamma > 0.0:
        out = np.power(out, _OVERRIDES.gamma)
    return out


def hit_count(sim_result: Any) -> int:
    """Return accumulated detector hit count across chunked batches or direct runs."""
    meta = getattr(sim_result, "metadata", None)
    if isinstance(meta, dict) and "n_detector_hits_accumulated" in meta:
        return int(meta["n_detector_hits_accumulated"])
    return len(sim_result.detector_hits)


def species_counts(sim_result: Any) -> dict[str, int]:
    meta = getattr(sim_result, "metadata", None)
    if isinstance(meta, dict) and isinstance(meta.get("species_hit_counts"), dict):
        return {str(k): int(v) for k, v in meta["species_hit_counts"].items()}
    counts: dict[str, int] = {}
    for h in sim_result.detector_hits:
        sp = h.species.name if isinstance(h.species, ParticleSpecies) else str(h.species)
        counts[sp] = counts.get(sp, 0) + 1
    return counts


def save_sem_micrograph(
    img: SEMImage,
    channel: str,
    out_png: Path,
    title: str,
    subtitle: str,
) -> None:
    """Render a calibrated authentic grayscale SEM micrograph PNG with scale & data bar."""
    fig = plot_sem_image(
        img,
        channel=channel,
        cmap="gray",
        gamma=_OVERRIDES.gamma,
        show_scale_bar=True,
        show_metadata=True,
        title=f"{title}\n{subtitle}",
    )
    save_figure(fig, out_png, dpi=220)


def export_3d_artifacts(
    geo: GeoManager,
    traj_result: Any,
    out_html: Path,
    out_glb: Path,
    title: str,
    *,
    show_chamber: bool = False,
    sem_image: SEMImage | None = None,
    extra_channels: dict[str, np.ndarray] | None = None,
    field_source: Any = None,
    recipe: dict[str, Any] | None = None,
    beam_events: Any = None,
) -> None:
    """Export interactive Plotly 3D HTML, GLB CAD mesh, and SEMVision G10e 3D Atlas payload."""
    excl = () if show_chamber else (
        VolumeRole.CHAMBER_WALL,
        VolumeRole.STAGE,
        VolumeRole.POLE_PIECE,
        VolumeRole.APERTURE,
        VolumeRole.DETECTOR_HOUSING,
        VolumeRole.DETECTOR,
    )
    fig3d = build_3d_scene(
        geometry=geo,
        tracks=traj_result.tracks,
        vertices=traj_result.vertices,
        exclude_roles=excl,
        max_tracks=180,
        title=title,
    )
    export_html(fig3d, out_html)
    export_glb(geo, out_glb, resolution=24)

    case_dict = serialize_g10e_case(
        out_html.stem.replace("_scene3d", ""),
        title.split("(")[0].strip(),
        subtitle=title,
        geometry=geo,
        tracks=traj_result.tracks,
        beam_events=beam_events,
        vertices=traj_result.vertices,
        detector_hits=traj_result.detector_hits,
        sem_image=sem_image,
        extra_channels=extra_channels,
        field_source=field_source,
        recipe=recipe,
    )
    _G10E_CASES.append(case_dict)
    g10e_html = out_html.with_name(out_html.stem.replace("_scene3d", "_g10e_atlas") + ".html")
    build_g10e_viewer_html(g10e_html, cases=[case_dict], default_tab="interact")


_ACTIVE_BACKEND: str = "auto"


def _apply_recipe_overrides(cfg: PipelineConfig) -> None:
    """Apply G10e-style recipe overrides (Current, Data Rate / Dwell, Frames, Dose Scale) to imaging scans."""
    if cfg.record_trajectories:
        return

    sc = cfg.scan_config
    if _OVERRIDES.data_rate_MHz is not None:
        dwell_ns = 1000.0 / float(_OVERRIDES.data_rate_MHz)
    elif _OVERRIDES.dwell_time_ns is not None:
        dwell_ns = float(_OVERRIDES.dwell_time_ns)
    else:
        dwell_ns = float(sc.dwell_time_ns)

    data_rate_MHz = 1000.0 / dwell_ns
    base_cur_pA = (
        float(_OVERRIDES.beam_current_pA)
        if _OVERRIDES.beam_current_pA is not None
        else float(sc.beam_current_pA)
    )
    cur_pA = base_cur_pA * float(_OVERRIDES.dose_scale)
    frames = int(_OVERRIDES.frames) if _OVERRIDES.frames is not None else int(sc.n_frames)

    cfg.scan_config = replace(
        sc,
        dwell_time_ns=dwell_ns,
        beam_current_pA=cur_pA,
        n_frames=frames,
    )
    if isinstance(cfg.beam_config, BeamConfig):
        cfg.beam_config = replace(cfg.beam_config, beam_current_pA=cur_pA)

    # Auto-widen TIA preamplifier bandwidth so high Data Rates (e.g. 50-400 MHz) are not RC-smeared
    min_bw_MHz = max(50.0, 2.0 * data_rate_MHz)
    updated_dets = []
    for det in cfg.detectors:
        d_cfg = getattr(det, "config", None)
        if d_cfg is not None and hasattr(d_cfg, "bandwidth_MHz") and float(d_cfg.bandwidth_MHz) < min_bw_MHz:
            updated_dets.append(type(det)(replace(d_cfg, bandwidth_MHz=min_bw_MHz)))
        else:
            updated_dets.append(det)
    cfg.detectors = updated_dets

    e_per_frame = electrons_per_pixel(cur_pA, dwell_ns)
    e_total = e_per_frame * frames
    total_pes = int(round(e_total * cfg.scan_config.nx * cfg.scan_config.ny))
    print(
        f"  [Recipe] E0={cfg.beam_energy_eV:.0f} eV | I_beam={cur_pA:.2f} pA | "
        f"DataRate={data_rate_MHz:.2f} MHz (dwell={dwell_ns:.1f} ns) | Frames={frames} "
        f"=> {e_per_frame:.1f} e-/px/frame, {e_total:.1f} total e-/px (~{total_pes:,} PEs)",
        flush=True,
    )


def run_safe_pipeline(cfg: PipelineConfig) -> Any:
    """Execute VRAM-budgeted chunked pipeline with automatic multi-batch signal merging & GPU->CPU fallback."""
    global _ACTIVE_BACKEND
    _apply_recipe_overrides(cfg)
    eff_backend = _ACTIVE_BACKEND if cfg.backend == "auto" else cfg.backend
    cfg.backend = eff_backend
    budget = VRAMBudgetConfig(
        vram_limit_gb=_OVERRIDES.vram_limit_gb,
        max_pe_per_subbatch=_OVERRIDES.max_pe_per_batch,
        verbose=not cfg.record_trajectories,
    )
    chunked_out = run_chunked_pipeline(cfg, budget=budget)
    return chunked_out.pipeline_output


# ---------------------------------------------------------------------------
# CASE 1: FEOL 3-Fin HKMG FinFET Top-Down CD-SEM
# Ref: Orji et al. (NIST), Nature Electronics 1, 532 (2018) Fig. 2a;
#      Kim et al., Electronics 9(8), 1283 (2020) Fig. 1a;
#      Villarrubia et al. (NIST), PMC8168440 (2021)
# ---------------------------------------------------------------------------


@dataclass
class FinFET3FinSpecimen:
    """3-fin HKMG FinFET matching sub-10nm/N7-N5 top-down CD-SEM structure (0 overlaps)."""

    fin_width_nm: float = 10.0
    fin_height_nm: float = 35.0
    fin_pitch_nm: float = 34.0
    fin_length_nm: float = 120.0
    gate_length_nm: float = 18.0
    gate_height_nm: float = 48.0
    spacer_thick_nm: float = 6.0
    hk_thick_nm: float = 2.0
    sti_thick_nm: float = 25.0
    sub_thick_nm: float = 85.0
    wafer_lx_nm: float = 180.0
    wafer_ly_nm: float = 150.0

    @property
    def bottom_z_nm(self) -> float:
        return -(self.sti_thick_nm + self.sub_thick_nm)

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("FinFET_Si_Sub", get_material("Si"), is_floating_conductor=False, bias_voltage_V=0.0)
        sti_med = manager.create_medium("FinFET_SiO2_STI", get_material("SiO2"))
        hk_med = manager.create_medium("FinFET_HfO2_HK", get_material("HfO2"))
        mg_med = manager.create_medium("FinFET_TiN_Gate", get_material("TiN"), is_floating_conductor=False, bias_voltage_V=0.0)
        sp_med = manager.create_medium("FinFET_Si3N4_Spacer", get_material("Si3N4"))

        hx = 0.5 * self.wafer_lx_nm
        hy = 0.5 * self.wafer_ly_nm
        # 1. Grounded Si substrate + SiO2 STI
        add_disjoint_box(manager, parent, "FinFET_Si_Substrate", -hx, hx, -hy, hy, self.bottom_z_nm, -self.sti_thick_nm, si_med)
        add_disjoint_box(manager, parent, "FinFET_SiO2_STI", -hx, hx, -hy, hy, -self.sti_thick_nm, 0.0, sti_med)

        # 2. Three parallel Si fins along Y at x = -pitch, 0, +pitch
        wf = self.fin_width_nm
        hf = self.fin_height_nm
        lf = self.fin_length_nm
        lg = self.gate_length_nm
        hg = self.gate_height_nm
        tsp = self.spacer_thick_nm
        thk = self.hk_thick_nm
        fin_xs = (-self.fin_pitch_nm, 0.0, self.fin_pitch_nm)

        for idx, fx in enumerate(fin_xs):
            add_disjoint_box(
                manager, parent, f"FinFET_Si_Fin_{idx}",
                fx - 0.5 * wf, fx + 0.5 * wf, -0.5 * lf, 0.5 * lf, 0.0, hf, si_med,
            )

        # 3. Partition X intervals across gate span [-62, +62] so gate & spacers never overlap fins
        gx0, gx1 = -62.0, 62.0
        # Gap intervals in X (between fins and outside fins)
        x_gaps = [
            ("FarLeft", gx0, fin_xs[0] - 0.5 * wf - thk),
            ("MidLeft", fin_xs[0] + 0.5 * wf + thk, fin_xs[1] - 0.5 * wf - thk),
            ("MidRight", fin_xs[1] + 0.5 * wf + thk, fin_xs[2] - 0.5 * wf - thk),
            ("FarRight", fin_xs[2] + 0.5 * wf + thk, gx1),
        ]
        # High-k HfO2 conformal wraps around each fin inside gate region y in [-lg/2, +lg/2]
        for idx, fx in enumerate(fin_xs):
            add_disjoint_box(manager, parent, f"FinFET_HfO2_L_{idx}", fx - 0.5 * wf - thk, fx - 0.5 * wf, -0.5 * lg, 0.5 * lg, 0.0, hf + thk, hk_med)
            add_disjoint_box(manager, parent, f"FinFET_HfO2_R_{idx}", fx + 0.5 * wf, fx + 0.5 * wf + thk, -0.5 * lg, 0.5 * lg, 0.0, hf + thk, hk_med)
            add_disjoint_box(manager, parent, f"FinFET_HfO2_Top_{idx}", fx - 0.5 * wf, fx + 0.5 * wf, -0.5 * lg, 0.5 * lg, hf, hf + thk, hk_med)
            # TiN metal gate cap directly over HfO2 top of fin
            add_disjoint_box(manager, parent, f"FinFET_TiN_Cap_{idx}", fx - 0.5 * wf - thk, fx + 0.5 * wf + thk, -0.5 * lg, 0.5 * lg, hf + thk, hg, mg_med)

        # TiN metal gate filling X gaps between fins from z=0 to hg
        for tag, x0, x1 in x_gaps:
            add_disjoint_box(manager, parent, f"FinFET_TiN_Gap_{tag}", x0, x1, -0.5 * lg, 0.5 * lg, 0.0, hg, mg_med)

        # 4. Conformal Si3N4 gate spacers on +Y and -Y sides (disjoint from fins!)
        sp_gaps = [
            ("FarLeft", gx0, fin_xs[0] - 0.5 * wf),
            ("MidLeft", fin_xs[0] + 0.5 * wf, fin_xs[1] - 0.5 * wf),
            ("MidRight", fin_xs[1] + 0.5 * wf, fin_xs[2] - 0.5 * wf),
            ("FarRight", fin_xs[2] + 0.5 * wf, gx1),
        ]
        for ytag, y0, y1 in (("Pos", 0.5 * lg, 0.5 * lg + tsp), ("Neg", -0.5 * lg - tsp, -0.5 * lg)):
            for xtag, x0, x1 in sp_gaps:
                add_disjoint_box(manager, parent, f"FinFET_Spacer_{ytag}_{xtag}", x0, x1, y0, y1, 0.0, hg, sp_med)
            for idx, fx in enumerate(fin_xs):
                add_disjoint_box(manager, parent, f"FinFET_Spacer_{ytag}_Top_{idx}", fx - 0.5 * wf, fx + 0.5 * wf, y0, y1, hf, hg, sp_med)

        return manager


def run_case1_finfet(out_dir: Path, *, high_res: bool = False) -> dict[str, Any]:
    print("\n=== Running Case 1: FEOL 3-Fin HKMG FinFET CD-SEM ===", flush=True)
    t0 = time.perf_counter()
    spec = FinFET3FinSpecimen()
    geo = build_compact_chamber(spec)

    detectors = [
        make_inlens_detector(),
        make_etd_detector(),
        make_bse_detector(),
    ]

    nx, ny, px = (64, 48, 1.875) if high_res else (32, 22, 3.75)
    dwell_a = 300.0
    cur_a = 15.0 if high_res else 5.0   # 9.4 PE/px (~6,600 PEs on CPU -> ~11.5 hits/px!)
    dwell_b = 300.0
    cur_b = 12.0 if high_res else 2.6   # 4.9 PE/px @ 2.0 keV (~3,430 PEs on CPU)

    # Mode A: 800 eV LV CD-SEM (120 x 82.5 nm FOV capturing all 3 fins + gate + spacers)
    scan_a = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_a, beam_current_pA=cur_a, frame_count=1)
    beam_a = BeamConfig(energy_eV=800.0, beam_current_pA=cur_a, probe_diameter_nm=1.0)
    out_a = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_a,
            beam_z_nm=90.0,
            scan_config=scan_a,
            detectors=detectors,
            em_field=None,
            backend="auto",
            seed=1001,
        )
    )
    print(f"  Mode A (800 eV) done in {time.perf_counter()-t0:.1f}s | hits={hit_count(out_a.sim_result)}", flush=True)

    # Mode B: 2.0 keV BSE-rich compositional + topographic mode (optimal interaction volume for 18 nm HKMG gate)
    t_b = time.perf_counter()
    scan_b = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_b, beam_current_pA=cur_b, frame_count=1)
    beam_b = BeamConfig(energy_eV=2000.0, beam_current_pA=cur_b, probe_diameter_nm=1.2)
    out_b = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_b,
            beam_z_nm=90.0,
            scan_config=scan_b,
            detectors=detectors,
            em_field=None,
            backend="auto",
            seed=1002,
        )
    )
    print(f"  Mode B (2 keV) done in {time.perf_counter()-t_b:.1f}s | hits={hit_count(out_b.sim_result)}", flush=True)

    # Trajectory mini-pass across the center fin & gate for interactive 3D visualization
    scan_traj = ScanConfig(nx=8, ny=2, pixel_size_nm=12.0, dwell_time_ns=100.0, beam_current_pA=3.5, frame_count=1)
    out_traj = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=1500.0, beam_current_pA=3.5, probe_diameter_nm=1.0),
            beam_z_nm=90.0,
            scan_config=scan_traj,
            detectors=detectors,
            em_field=None,
            record_trajectories=True,
            backend="auto",
            seed=1003,
        )
    )

    cur_pA = cur_a
    dwell_ns = dwell_a

    # Extract channels & quantitative CD metrics
    inlens_800 = get_ch(out_a.sem_image, "InLens")
    etd_800 = get_ch(out_a.sem_image, "ETD")
    bse_ab_2k = get_ch(out_b.sem_image, "BSE_A_plus_B")
    bse_topo_2k = get_ch(out_b.sem_image, "BSE_A_minus_B")

    xs_nm = (np.arange(nx) - 0.5 * (nx - 1)) * px
    ys_nm = (np.arange(ny) - 0.5 * (ny - 1)) * px

    # 1D fin profile (rows outside the gate: |y| > 18 nm)
    fin_y_mask = np.abs(ys_nm) > 18.0
    gate_y_mask = np.abs(ys_nm) <= 9.0
    fin_prof = inlens_800[fin_y_mask, :].mean(axis=0)
    gate_prof = inlens_800[gate_y_mask, :].mean(axis=0)

    sti_mask = np.abs(xs_nm) > 48.0
    fin_baseline = float(np.mean(fin_prof[sti_mask]))
    fin_peak = float(np.max(fin_prof))
    edge_bloom_ratio = fin_peak / max(fin_baseline, 1e-9)

    gate_bse = float(np.mean(bse_ab_2k[np.ix_(gate_y_mask, np.abs(xs_nm) <= 50.0)]))
    sti_bse = float(np.mean(bse_ab_2k[np.ix_(fin_y_mask, sti_mask)]))
    gate_z_ratio = gate_bse / max(sti_bse, 1e-9)

    # Save standalone micrographs + 16-bit TIFF + 3D HTML/GLB
    save_sem_micrograph(
        out_a.sem_image, "InLens",
        out_dir / "01_finfet_inlens_800eV_micrograph.png",
        "Case 1: 3-Fin HKMG FinFET — Top-Down CD-SEM (In-Lens SE)",
        f"Inferred Tool: 800 eV | {cur_pA:.1f} pA | 300 ns/px | 1.0 nm probe | {px:.2f} nm/px | High-NA Immersion",
    )
    save_tiff16(out_a.sem_image, out_dir / "01_finfet_inlens_800eV.tif", channel="InLens")
    save_sem_micrograph(
        out_b.sem_image, "BSE_A_plus_B",
        out_dir / "01_finfet_bse_2keV_micrograph.png",
        "Case 1: 3-Fin HKMG FinFET — Compositional BSE (A+B)",
        "Inferred Tool: 2.0 keV | 4-Quadrant SSD-BSE (5 nm dead layer) | TiN/HfO2 vs Si/SiO2",
    )
    export_3d_artifacts(
        geo, out_traj.sim_result,
        out_dir / "01_finfet_scene3d.html",
        out_dir / "01_finfet_model.glb",
        "Case 1: Reconstructed 3-Fin HKMG FinFET + Electron Cascades (1.5 keV)",
        sem_image=out_a.sem_image,
        extra_channels=_merge_extra_channels(out_b.sem_image, "2keV"),
        beam_events=out_traj.beam_events,
        recipe={
            "energy_label": "800 V / 2.0 kV",
            "current_pA": round(float(cur_a * _OVERRIDES.dose_scale), 1),
            "data_rate_MHz": round(1000.0 / float(dwell_a), 1),
            "frames": int(_OVERRIDES.frames or 1),
            "acc_mode": "OFF",
        },
    )

    # Composite 6-panel publication dashboard
    fig = Figure(figsize=(15.5, 9.8), dpi=200)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.suptitle(
        "Case 1 (FEOL — FinFET): Reverse-Engineered 3-Fin HKMG FinFET CD-SEM Benchmark\n"
        "Ref: Orji et al., Nature Electronics 1, 532 (2018) Fig. 2a | Kim et al., Electronics 9, 1283 (2020) | Villarrubia et al. (NIST, 2021)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel 1: Top-down structural map of reconstructed 3D model
    ax = axes[0, 0]
    mat_map = np.zeros((ny, nx), dtype=np.int32)
    XX, YY = np.meshgrid(xs_nm, ys_nm)
    for fx in (-34.0, 0.0, 34.0):
        mat_map[np.abs(XX - fx) <= 5.0] = 1  # Si Fin
    mat_map[(np.abs(YY) <= 15.0) & (np.abs(XX) <= 62.0)] = 2  # Si3N4 Spacer
    mat_map[(np.abs(YY) <= 9.0) & (np.abs(XX) <= 62.0)] = 3   # TiN/HfO2 HKMG Gate
    cmap = matplotlib.colors.ListedColormap(["#455A64", "#29B6F6", "#FFA726", "#EF5350"])
    ax.imshow(mat_map, cmap=cmap, extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower")
    ax.set_title("Reconstructed 3D Model (Top-Down)\nSiO2 STI | 3x Si Fin (10 nm, P=34) | TiN Gate (18 nm) | Si3N4 Sp", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    # Panel 2: 800 eV In-Lens SE
    ax = axes[0, 1]
    ax.imshow(norm_gray(inlens_800), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower")
    ax.set_title(f"Simulated In-Lens SE @ 800 eV (LV CD-SEM)\nEdge Bloom = {edge_bloom_ratio:.2f}x | Hits = {hit_count(out_a.sim_result)}", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    # Panel 3: 800 eV ETD SE
    ax = axes[0, 2]
    ax.imshow(norm_gray(etd_800), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower")
    ax.set_title(f"Simulated ETD (+300V, P47) SE @ 800 eV\n3D Directional Shadowing | SNR = {out_a.sem_image.snr_by_channel.get('ETD', 0.0):.2f}", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    # Panel 4: 2 keV BSE A+B Compositional
    ax = axes[1, 0]
    ax.imshow(norm_gray(bse_ab_2k), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower")
    ax.set_title(f"Simulated SSD-BSE (A+B) @ 2.0 keV\nTiN/HfO2 Gate Z-Contrast = {gate_z_ratio:.2f}x vs SiO2 STI", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    # Panel 5: 2 keV BSE A-B Topographic
    ax = axes[1, 1]
    ax.imshow(norm_gray(bse_topo_2k), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower")
    ax.set_title("Simulated SSD-BSE (A-B) @ 2.0 keV\nDirectional Sidewall Slope Contrast", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    # Panel 6: 1D CD-SEM Line-Scan Profile across 3 Fins
    ax = axes[1, 2]
    ax.plot(xs_nm, fin_prof, color="#1565C0", lw=1.8, label="In-Lens SE (800 eV, fin region)")
    ax.plot(xs_nm, gate_prof, color="#D84315", lw=1.5, ls="--", label="In-Lens SE (800 eV, gate region)")
    for fx in (-34.0, 0.0, 34.0):
        ax.axvspan(fx - 5.0, fx + 5.0, color="#29B6F6", alpha=0.15)
    ax.set_title("1D CD-SEM Line-Scan Profile (3 Parallel Fins)\nShaded = Nominal 10 nm Si Fins (Pitch 34 nm)", fontsize=9.2)
    ax.set_xlabel("X Position (nm)")
    ax.set_ylabel("ADC Intensity (counts)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], h_pad=2.2, w_pad=1.5)
    save_figure(fig, out_dir / "01_finfet_comparison_dashboard.png", dpi=200)

    dt = time.perf_counter() - t0
    metrics = {
        "case": "01_FinFET_FEOL_CDSEM",
        "elapsed_s": round(dt, 2),
        "reference": "Orji et al., Nature Electronics 1, 532-547 (2018) Fig. 2a; Kim et al., Electronics 9(8), 1283 (2020) Fig. 1a; Villarrubia et al. (NIST), PMC8168440 (2021)",
        "specimen_nm": {
            "n_fins": 3, "fin_width": 10.0, "fin_height": 35.0, "fin_pitch": 34.0,
            "gate_length": 18.0, "gate_height": 48.0, "hfo2_thick": 2.0, "si3n4_spacer": 6.0, "sti_thick": 25.0,
        },
        "inferred_sem_settings": {
            "mode_a_cdsem": {
                "landing_energy_eV": 800.0, "beam_current_pA": cur_pA, "probe_fwhm_nm": 1.0,
                "pixel_size_nm": px, "fov_nm": [round(nx * px, 1), round(ny * px, 1)], "dwell_time_ns": dwell_ns,
                "frames": 1, "primary_detector": "In-Lens SE (SE3 rejection) + ETD (+300V, P47)", "working_distance_nm": 105.0,
            },
            "mode_b_bse": {
                "landing_energy_eV": 2000.0, "beam_current_pA": cur_b, "dwell_time_ns": dwell_b, "probe_fwhm_nm": 1.2,
                "primary_detector": "4-Quadrant SSD-BSE (5 nm dead layer, A+B & A-B)",
            },
        },
        "results": {
            "fin_edge_bloom_ratio_800eV": round(edge_bloom_ratio, 3),
            "gate_to_sti_bse_z_ratio_2keV": round(gate_z_ratio, 3),
            "snr_800eV": {k: round(float(v), 2) for k, v in out_a.sem_image.snr_by_channel.items()},
            "snr_2keV": {k: round(float(v), 2) for k, v in out_b.sem_image.snr_by_channel.items()},
            "species_800eV": species_counts(out_a.sim_result),
            "species_2keV": species_counts(out_b.sim_result),
        },
    }
    (out_dir / "01_finfet_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Case 1 DONE in {dt:.1f}s | edge_bloom={edge_bloom_ratio:.2f}x | gate_Z={gate_z_ratio:.2f}x")
    return metrics


# ---------------------------------------------------------------------------
# CASE 2: FEOL GAA Nanosheet 6-Stack Si/Si0.75Ge0.25 Inner-Spacer Cavity Cross-Section SEM
# Ref: Wang et al. (Fudan Univ.), Nanomaterials 16(2), 145 (2026), Fig. 1g, 2e-f, 6c (5 kV SEM)
# ---------------------------------------------------------------------------


@dataclass
class GAANanosheetCrossSectionSpecimen:
    """Cleaved cross-section of 6-pair Si/Si0.75Ge0.25 GAA Nanosheet fin + ONO hard mask (0 overlaps).

    Coordinate convention (90-deg cleaved sample mounted facing +Z electron beam):
      X: Lateral fin width (fin centered at x=0, width 64 nm; SiGe recessed 11.25 nm on both sides)
      Y: Epitaxial stack growth direction (Si substrate -> 6x [10 nm SiGe + 10 nm Si] -> ONO HM)
      Z: Depth into cleaved cross-section (top cleaved face at z=0; deep background trench at z=-35 nm)
    """

    fin_width_nm: float = 64.0
    layer_thick_nm: float = 10.0
    n_pairs: int = 6
    sige_recess_nm: float = 11.25
    cleave_depth_nm: float = 40.0
    back_sub_depth_nm: float = 80.0
    wafer_lx_nm: float = 160.0
    wafer_ly_nm: float = 210.0

    @property
    def bottom_z_nm(self) -> float:
        return -(self.cleave_depth_nm + self.back_sub_depth_nm)

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("GAA_Si", get_material("Si"), is_floating_conductor=False, bias_voltage_V=0.0)
        sige_med = manager.create_medium("GAA_Si075Ge025", make_sige25_material(), is_floating_conductor=False, bias_voltage_V=0.0)
        ox_med = manager.create_medium("GAA_SiO2_HM", get_material("SiO2"))
        sin_med = manager.create_medium("GAA_Si3N4_HM", get_material("Si3N4"))

        hx = 0.5 * self.wafer_lx_nm
        hy = 0.5 * self.wafer_ly_nm
        z_trench = -self.cleave_depth_nm

        # Deep cleaved wafer backing slab (below trench floor z = -40 nm)
        add_disjoint_box(manager, parent, "GAA_Cleaved_Backing", -hx, hx, -hy, hy, self.bottom_z_nm, z_trench, si_med)

        # Bottom Si(100) substrate section below the 6-pair stack: y in [-105, -60] nm, full X width at z in [-40, 0]
        y_stack_bot = -60.0
        add_disjoint_box(manager, parent, "GAA_Si_Substrate", -hx, hx, -hy, y_stack_bot, z_trench, 0.0, si_med)

        # 6 alternating pairs of [10 nm Si0.75Ge0.25 (laterally recessed by 11.25 nm) + 10 nm Si (full fin width)]
        half_fin = 0.5 * self.fin_width_nm
        half_sige = half_fin - self.sige_recess_nm
        y_cur = y_stack_bot
        for i in range(self.n_pairs):
            # Sacrificial Si0.75Ge0.25 layer (recessed by 11.25 nm on both left & right sides -> inner-spacer cavities!)
            add_disjoint_box(
                manager, parent, f"GAA_SiGe_Layer_{i}",
                -half_sige, half_sige, y_cur, y_cur + self.layer_thick_nm, z_trench, 0.0, sige_med,
            )
            y_cur += self.layer_thick_nm
            # Si nanosheet channel (square ends, full 64 nm fin width)
            add_disjoint_box(
                manager, parent, f"GAA_Si_Nanosheet_{i}",
                -half_fin, half_fin, y_cur, y_cur + self.layer_thick_nm, z_trench, 0.0, si_med,
            )
            y_cur += self.layer_thick_nm

        # Top ONO Hard Mask (8 nm SiO2 pad + 16 nm Si3N4 + 10 nm SiO2 cap) per Wang et al. Fig. 1g
        add_disjoint_box(manager, parent, "GAA_HM_PadOxide", -half_fin, half_fin, y_cur, y_cur + 8.0, z_trench, 0.0, ox_med)
        y_cur += 8.0
        add_disjoint_box(manager, parent, "GAA_HM_Si3N4", -half_fin, half_fin, y_cur, y_cur + 16.0, z_trench, 0.0, sin_med)
        y_cur += 16.0
        add_disjoint_box(manager, parent, "GAA_HM_TopOxide", -half_fin, half_fin, y_cur, y_cur + 10.0, z_trench, 0.0, ox_med)

        return manager


def run_case2_gaa(out_dir: Path, *, high_res: bool = False) -> dict[str, Any]:
    print("\n=== Running Case 2: FEOL 6-Stack Si/SiGe GAA Nanosheet Cross-Section SEM ===", flush=True)
    t0 = time.perf_counter()
    spec = GAANanosheetCrossSectionSpecimen()
    geo = build_compact_chamber(spec)

    detectors = [
        make_inlens_detector(),
        make_etd_detector(),
        make_bse_detector(),
    ]

    # Tight FOV framing the 64 nm fin, all 6 Si/SiGe pairs, 11.25 nm recessed cavities, and ONO hard mask
    nx, ny, px = (44, 72, 2.1) if high_res else (22, 36, 4.2)
    ox = -0.5 * (nx - 1) * px
    oy = -65.0
    dwell_ns = 300.0
    cur_5k = 6.0 if high_res else 1.4    # 2.6 PE/px @ 5.0 kV (exact voltage in Wang et al. 2026)
    cur_1k5 = 12.0 if high_res else 2.8  # 5.2 PE/px @ 1.5 kV (shallow ~35 nm volume resolves 10 nm Si/SiGe bands!)

    # Mode A: Exact 5.0 kV FE-SEM from Wang et al. (2026) Section 2
    scan_5k = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, origin_nm=(ox, oy), dwell_time_ns=dwell_ns, beam_current_pA=cur_5k, frame_count=1)
    out_5k = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=5000.0, beam_current_pA=cur_5k, probe_diameter_nm=1.5),
            beam_z_nm=90.0,
            scan_config=scan_5k,
            detectors=detectors,
            em_field=None,
            backend="auto",
            seed=2001,
        )
    )
    print(f"  Mode A (5.0 kV FE-SEM) done in {time.perf_counter()-t0:.1f}s | hits={hit_count(out_5k.sim_result)}", flush=True)

    # Mode B: 1.5 kV LV-SEM / LV-BSE (shallow escape depth ideal for 10 nm Si/Si0.75Ge0.25 superlattice Z-contrast)
    t_b = time.perf_counter()
    scan_1k5 = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, origin_nm=(ox, oy), dwell_time_ns=dwell_ns, beam_current_pA=cur_1k5, frame_count=1)
    out_1k5 = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=1500.0, beam_current_pA=cur_1k5, probe_diameter_nm=1.2),
            beam_z_nm=90.0,
            scan_config=scan_1k5,
            detectors=detectors,
            em_field=None,
            backend="auto",
            seed=2003,
        )
    )
    print(f"  Mode B (1.5 kV LV-BSE/SE) done in {time.perf_counter()-t_b:.1f}s | hits={hit_count(out_1k5.sim_result)}", flush=True)

    # Trajectory mini-pass across the recessed cavities and Si/SiGe stack
    scan_traj = ScanConfig(nx=5, ny=4, pixel_size_nm=14.0, origin_nm=(-28.0, -35.0), dwell_time_ns=100.0, beam_current_pA=2.5, frame_count=1)
    out_traj = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=3000.0, beam_current_pA=2.5, probe_diameter_nm=1.5),
            beam_z_nm=90.0,
            scan_config=scan_traj,
            detectors=detectors,
            em_field=None,
            record_trajectories=True,
            backend="auto",
            seed=2002,
        )
    )

    inlens_5k = get_ch(out_5k.sem_image, "InLens")
    inlens_1k5 = get_ch(out_1k5.sem_image, "InLens")
    bse_ab_1k5 = get_ch(out_1k5.sem_image, "BSE_A_plus_B")
    bse_topo_1k5 = get_ch(out_1k5.sem_image, "BSE_A_minus_B")

    xs_nm = ox + np.arange(nx) * px
    ys_nm = oy + np.arange(ny) * px

    core_mask_x = np.abs(xs_nm) <= 16.0
    cav_mask_x = (np.abs(xs_nm) >= 21.5) & (np.abs(xs_nm) <= 31.0)
    sige_vals, si_vals = [], []
    cav_vals, sheet_tip_vals = [], []
    cav_vals_5k, tip_vals_5k = [], []
    for i in range(6):
        y_sg0, y_sg1 = -60.0 + i * 20.0, -50.0 + i * 20.0
        y_si0, y_si1 = y_sg1, y_sg1 + 10.0
        m_sg = (ys_nm >= y_sg0 + 0.5) & (ys_nm <= y_sg1 - 0.5)
        m_si = (ys_nm >= y_si0 + 0.5) & (ys_nm <= y_si1 - 0.5)
        if np.any(m_sg) and np.any(m_si):
            sige_vals.append(float(np.mean(bse_ab_1k5[np.ix_(m_sg, core_mask_x)])))
            si_vals.append(float(np.mean(bse_ab_1k5[np.ix_(m_si, core_mask_x)])))
            cav_vals.append(float(np.mean(inlens_1k5[np.ix_(m_sg, cav_mask_x)])))
            sheet_tip_vals.append(float(np.mean(inlens_1k5[np.ix_(m_si, cav_mask_x)])))
            cav_vals_5k.append(float(np.mean(inlens_5k[np.ix_(m_sg, cav_mask_x)])))
            tip_vals_5k.append(float(np.mean(inlens_5k[np.ix_(m_si, cav_mask_x)])))

    sige_si_bse_ratio = float(np.mean(sige_vals)) / max(float(np.mean(si_vals)), 1e-9)
    tip_to_cavity_1k5 = float(np.mean(sheet_tip_vals)) / max(float(np.mean(cav_vals)), 1e-9)
    tip_to_cavity_5k = float(np.mean(tip_vals_5k)) / max(float(np.mean(cav_vals_5k)), 1e-9)

    save_sem_micrograph(
        out_5k.sem_image, "InLens",
        out_dir / "02_gaa_inlens_5kV_micrograph.png",
        "Case 2: 6-Stack Si/Si0.75Ge0.25 GAA Nanosheet — 5.0 kV Cross-Section SEM",
        f"Wang et al., Nanomaterials 16(2), 145 (2026) | 5.0 kV | {cur_5k:.1f} pA | {px:.1f} nm/px | 11.25 nm Cavity",
    )
    save_tiff16(out_5k.sem_image, out_dir / "02_gaa_inlens_5kV.tif", channel="InLens")
    save_sem_micrograph(
        out_1k5.sem_image, "InLens",
        out_dir / "02_gaa_inlens_1p5kV_micrograph.png",
        "Case 2: 6-Stack Si/Si0.75Ge0.25 GAA Nanosheet — 1.5 kV High-Res In-Lens SE",
        "Shallow Interaction Volume: Sharp Si Nanosheet Tips, 11.25 nm Recessed Cavities & ONO HM",
    )
    save_sem_micrograph(
        out_1k5.sem_image, "BSE_A_plus_B",
        out_dir / "02_gaa_bse_1p5kV_micrograph.png",
        "Case 2: 6-Stack Si/Si0.75Ge0.25 GAA Nanosheet — 1.5 kV LV-BSE (A+B Z-Contrast)",
        "Higher-Z Si0.75Ge0.25 (Z_eff=22.3) Bright Bands vs Si Nanosheets (Z=14) & ONO Hard Mask",
    )
    export_3d_artifacts(
        geo, out_traj.sim_result,
        out_dir / "02_gaa_scene3d.html",
        out_dir / "02_gaa_model.glb",
        "Case 2: Reconstructed 6-Stack Si/SiGe GAA Nanosheet + 3 keV Electron Cascades",
        sem_image=out_1k5.sem_image,
        extra_channels=_merge_extra_channels(out_5k.sem_image, "5kV"),
        beam_events=out_traj.beam_events,
        recipe={
            "energy_label": "1.5 kV / 5.0 kV",
            "current_pA": round(float(cur_1k5 * _OVERRIDES.dose_scale), 1),
            "data_rate_MHz": round(1000.0 / float(dwell_ns), 1),
            "frames": int(_OVERRIDES.frames or 1),
            "acc_mode": "OFF",
        },
    )

    # Composite 6-panel publication dashboard
    fig = Figure(figsize=(15.5, 10.4), dpi=200)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.suptitle(
        "Case 2 (FEOL — GAA Nanosheet): Reverse-Engineered 6-Stack Si/Si0.75Ge0.25 Inner-Spacer Cavity Cross-Section SEM\n"
        "Ref: Meng Wang et al. (Fudan Univ.), Nanomaterials 16(2), 145 (2026), Fig. 1(g), Fig. 2(e-f), Fig. 6(c) — 5.0 kV FE-SEM + 1.5 kV LV-BSE",
        fontsize=12.0, fontweight="bold", y=0.98,
    )

    ax = axes[0, 0]
    XX, YY = np.meshgrid(xs_nm, ys_nm)
    mat_map = np.zeros_like(XX, dtype=np.int32)
    mat_map[YY < -60.0] = 1
    for i in range(6):
        y0 = -60.0 + i * 20.0
        mat_map[(YY >= y0) & (YY < y0 + 10.0) & (np.abs(XX) <= 20.75)] = 2
        mat_map[(YY >= y0 + 10.0) & (YY < y0 + 20.0) & (np.abs(XX) <= 32.0)] = 1
    mat_map[(YY >= 60.0) & (YY < 68.0) & (np.abs(XX) <= 32.0)] = 3
    mat_map[(YY >= 68.0) & (YY < 84.0) & (np.abs(XX) <= 32.0)] = 4
    mat_map[(YY >= 84.0) & (YY < 94.0) & (np.abs(XX) <= 32.0)] = 3
    cmap = matplotlib.colors.ListedColormap(["#1E272E", "#29B6F6", "#AB47BC", "#66BB6A", "#FFA726"])
    ax.imshow(mat_map, cmap=cmap, extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title("Reconstructed Cross-Section Model\n6x (10 nm Si + 10 nm SiGe, 11.25 nm Cavity) + ONO HM", fontsize=9.2)
    ax.set_xlabel("Fin Width X (nm)")
    ax.set_ylabel("Stack Height Y (nm)")

    ax = axes[0, 1]
    ax.imshow(norm_gray(inlens_5k), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode A: In-Lens SE @ 5.0 kV (Exact Paper kV)\nSi Tip / Cavity = {tip_to_cavity_5k:.2f}x | Hits = {hit_count(out_5k.sim_result)}", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[0, 2]
    ax.imshow(norm_gray(inlens_1k5), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode B: In-Lens SE @ 1.5 kV (High-Res Surface)\nSi Tip / Cavity = {tip_to_cavity_1k5:.2f}x | Hits = {hit_count(out_1k5.sim_result)}", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 0]
    ax.imshow(norm_gray(bse_ab_1k5), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode B: SSD-BSE (A+B) @ 1.5 kV (Shallow LV-BSE)\nSi0.75Ge0.25 / Si Z-Contrast = {sige_si_bse_ratio:.2f}x", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 1]
    ax.imshow(norm_gray(bse_topo_1k5), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title("Mode B: SSD-BSE (A-B) @ 1.5 kV\nLeft vs Right Sidewall & Cavity Relief", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 2]
    bse_core_prof = bse_ab_1k5[:, core_mask_x].mean(axis=1)
    cav_edge_prof = inlens_1k5[:, cav_mask_x].mean(axis=1)
    ax.plot(ys_nm, norm_gray(bse_core_prof), color="#7B1FA2", lw=1.8, label="Core 1.5 kV BSE A+B (SiGe vs Si)")
    ax.plot(ys_nm, norm_gray(cav_edge_prof), color="#0277BD", lw=1.6, ls="--", label="Sidewall 1.5 kV In-Lens (Si tips vs Cavities)")
    for i in range(6):
        ax.axvspan(-60.0 + i * 20.0, -50.0 + i * 20.0, color="#AB47BC", alpha=0.14)
    ax.set_title("Vertical Stack Profiles (20 nm Superlattice Period)\nShaded = 10 nm Recessed Si0.75Ge0.25 Layers", fontsize=9.2)
    ax.set_xlabel("Stack Height Y (nm)")
    ax.set_ylabel("Normalized Signal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], h_pad=2.2, w_pad=1.5)
    save_figure(fig, out_dir / "02_gaa_comparison_dashboard.png", dpi=200)

    dt = time.perf_counter() - t0
    metrics = {
        "case": "02_GAA_Nanosheet_CrossSection",
        "elapsed_s": round(dt, 2),
        "reference": "Meng Wang, Xinlong Guo, Ziqiang Huang, Meicheng Liao, Tao Liu, Min Xu, Nanomaterials 16(2), 145 (2026), DOI: 10.3390/nano16020145, Fig. 1(g), Fig. 2(e-f), Fig. 6(c)",
        "specimen_nm": {
            "n_stack_pairs": 6, "si_layer_thick": 10.0, "sige25_layer_thick": 10.0,
            "fin_width": 64.0, "sige_lateral_recess": 11.25, "ono_hm_layers": [8.0, 16.0, 10.0],
        },
        "inferred_sem_settings": {
            "mode_a_paper_fesem": {
                "landing_energy_eV": 5000.0, "beam_current_pA": cur_5k, "dwell_time_ns": dwell_ns, "probe_fwhm_nm": 1.5,
                "pixel_size_nm": px, "fov_nm": [round(nx * px, 1), round(ny * px, 1)], "frames": 1,
            },
            "mode_b_lvbse_superlattice": {
                "landing_energy_eV": 1500.0, "beam_current_pA": cur_1k5, "dwell_time_ns": dwell_ns, "probe_fwhm_nm": 1.2,
                "rationale": "Shallow ~35 nm interaction volume resolves 10 nm Si0.75Ge0.25 vs Si compositional bands",
            },
            "viewing_geometry": "90-degree cleaved cross-section facing +Z column",
            "detectors": ["In-Lens SE (sharp nanosheet tip & cavity edge)", "ETD +300V P47", "4Q SSD-BSE (SiGe vs Si Z-contrast)"],
        },
        "results": {
            "sige_to_si_bse_z_ratio_1p5kV": round(sige_si_bse_ratio, 3),
            "si_tip_to_cavity_inlens_ratio_5kV": round(tip_to_cavity_5k, 3),
            "si_tip_to_cavity_inlens_ratio_1p5kV": round(tip_to_cavity_1k5, 3),
            "snr_5keV": {k: round(float(v), 2) for k, v in out_5k.sem_image.snr_by_channel.items()},
            "snr_1p5keV": {k: round(float(v), 2) for k, v in out_1k5.sem_image.snr_by_channel.items()},
            "species_5keV": species_counts(out_5k.sim_result),
            "species_1p5keV": species_counts(out_1k5.sim_result),
        },
    }
    (out_dir / "02_gaa_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Case 2 DONE in {dt:.1f}s | SiGe/Si 1.5kV BSE={sige_si_bse_ratio:.2f}x | Tip/Cav 5kV={tip_to_cavity_5k:.2f}x, 1.5kV={tip_to_cavity_1k5:.2f}x")
    return metrics


# ---------------------------------------------------------------------------
# CASE 3: FEOL High-Aspect-Ratio (HAR) 30 nm Contact Hole Pre-Charge EBI
# Ref: S. Babin, S. S. Borisov, A. Ivanchikov, I. Ruzavin, Proc. SPIE 8324, 832425 (2012)
#      Figs. 3-4, 9-10: 30 nm contact holes, 15 nm bottom under-etch defect, 500 eV + 3.5 kV extractor
# ---------------------------------------------------------------------------


@dataclass
class FEOLHARContactArraySpecimen:
    """3-hole FEOL 30 nm HAR contact array in SiO2 over grounded Si (0 overlaps).

    - Left (x=-60 nm) & Right (x=+60 nm): Defect-free contact holes open to grounded Si substrate.
    - Center (x=0 nm): Defective under-etched hole with a 15 nm SiO2 insulating residue at the bottom.
    """

    hole_diameter_nm: float = 30.0
    hole_pitch_nm: float = 60.0
    ild_thick_nm: float = 120.0
    defect_residue_nm: float = 15.0
    sub_thick_nm: float = 80.0
    wafer_lx_nm: float = 260.0
    wafer_ly_nm: float = 160.0

    @property
    def bottom_z_nm(self) -> float:
        return -(self.ild_thick_nm + self.sub_thick_nm)

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("HAR_Si_Sub", get_material("Si"), is_floating_conductor=False, bias_voltage_V=0.0)
        ox_med = manager.create_medium("HAR_SiO2_ILD", get_material("SiO2"))
        def_med = manager.create_medium("HAR_SiO2_DefectResidue", get_material("SiO2"))

        hx = 0.5 * self.wafer_lx_nm
        hy = 0.5 * self.wafer_ly_nm
        r_hole = 0.5 * self.hole_diameter_nm

        add_disjoint_box(manager, parent, "HAR_Si_Substrate", -hx, hx, -hy, hy, self.bottom_z_nm, -self.ild_thick_nm, si_med)

        ild_slab = Box(self.wafer_lx_nm, self.wafer_ly_nm, self.ild_thick_nm)
        hole_cyl = Tube(r_max=r_hole, r_min=0.0, dz=self.ild_thick_nm + 4.0)
        shape: Any = ild_slab
        for x_c in (-self.hole_pitch_nm, 0.0, self.hole_pitch_nm):
            shape = CompositeShape(
                left=shape,
                right=hole_cyl,
                op=BoolOp.SUBTRACTION,
                right_transform=translation_matrix(x_c, 0.0, 0.0),
            )
        ild_vol = GeoVolume(
            name="HAR_SiO2_ILD",
            shape=shape,
            medium=ox_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )
        parent.add_node(
            ild_vol,
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, -0.5 * self.ild_thick_nm),
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )

        def_vol = GeoVolume(
            name="HAR_Center_UnderEtch_SiO2_Defect",
            shape=Tube(r_max=r_hole - 0.4, r_min=0.0, dz=self.defect_residue_nm),
            medium=def_med,
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )
        parent.add_node(
            def_vol,
            copy_id=0,
            transform_4x4=translation_matrix(0.0, 0.0, -self.ild_thick_nm + 0.5 * self.defect_residue_nm),
            metadata={"role": int(VolumeRole.SPECIMEN)},
        )
        return manager


def run_case3_feol_har(out_dir: Path, *, high_res: bool = False) -> dict[str, Any]:
    print("\n=== Running Case 3: FEOL 30 nm HAR Contact Hole Pre-Charge EBI ===", flush=True)
    t0 = time.perf_counter()
    spec = FEOLHARContactArraySpecimen()
    geo = build_compact_chamber(spec)

    detectors = [
        make_inlens_detector(),
        make_etd_detector(),
        make_bse_detector(),
    ]

    nx, ny, px = (60, 24, 3.0) if high_res else (30, 12, 6.0)
    dwell_ns = 300.0
    cur_a = 12.0 if high_res else 5.0    # 9.4 PE/px @ 500 eV (~3,370 PEs -> ~75s, crisp!)
    cur_b = 6.0 if high_res else 1.2     # 2.25 PE/px x 2 frames = 4.5 PE/px (~1,620 PEs w/ Extractor+Charging -> ~235s)

    # Mode A: Standard 500 eV SEM (NO extractor field, NO pre-charge) — deep hole bottoms dark
    scan_a = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_a, frame_count=1)
    out_a = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=500.0, beam_current_pA=cur_a, probe_diameter_nm=1.5),
            beam_z_nm=90.0,
            scan_config=scan_a,
            detectors=detectors,
            em_field=None,
            backend="auto",
            seed=3001,
        )
    )
    print(f"  Mode A (no extractor) done in {time.perf_counter()-t0:.1f}s | hits={hit_count(out_a.sim_result)}", flush=True)

    # Mode B: Babin et al. (SPIE 2012) Pre-Charge Voltage Contrast EBI @ 500 eV + Extractor + Flood Gun ACC
    t_b = time.perf_counter()
    em_ebi = ExtractorField(E_ext_V_nm=-0.025, z_min_nm=-130.0, z_max_nm=125.0)
    solver = ChargingSolver(
        grid_shape=(20, 8, 12),
        domain_min_nm=(-105.0, -38.0, -135.0),
        domain_max_nm=(105.0, 38.0, 30.0),
    )
    acc = ACCController(
        ACCConfig(
            mode=ACCMode.FLOOD_GUN,
            electron_flood_energy_eV=400.0,
            flood_current_pA=200.0,
            pre_scan_flood_duration_ns=50.0,
            target_surface_potential_V=2.0,
        )
    )
    scan_b = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_b, frame_count=2)
    out_b = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=500.0, beam_current_pA=cur_b, probe_diameter_nm=1.5),
            beam_z_nm=90.0,
            scan_config=scan_b,
            detectors=detectors,
            em_field=em_ebi,
            charging_solver=solver,
            acc_controller=acc,
            backend="auto",
            seed=3002,
        )
    )
    print(f"  Mode B (500 eV EBI + extractor + charging) done in {time.perf_counter()-t_b:.1f}s | hits={hit_count(out_b.sim_result)}", flush=True)

    # Trajectory pass across the 3 contact holes showing SE extraction
    scan_traj = ScanConfig(nx=9, ny=1, pixel_size_nm=16.0, dwell_time_ns=150.0, beam_current_pA=2.0, frame_count=1)
    out_traj = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=500.0, beam_current_pA=2.0, probe_diameter_nm=1.5),
            beam_z_nm=90.0,
            scan_config=scan_traj,
            detectors=detectors,
            em_field=em_ebi,
            record_trajectories=True,
            backend="auto",
            seed=3003,
        )
    )

    inlens_a = get_ch(out_a.sem_image, "InLens")
    inlens_b = get_ch(out_b.sem_image, "InLens")
    etd_b = get_ch(out_b.sem_image, "ETD")

    xs_nm = (np.arange(nx) - 0.5 * (nx - 1)) * px
    ys_nm = (np.arange(ny) - 0.5 * (ny - 1)) * px

    y_mid = np.abs(ys_nm) <= 10.0
    m_left = np.abs(xs_nm + 60.0) <= 10.0
    m_ctr = np.abs(xs_nm) <= 10.0
    m_right = np.abs(xs_nm - 60.0) <= 10.0

    # Normalize Mode A and Mode B by PE/px dose so Extraction Gain reflects true per-electron yield boost!
    dose_ratio = (cur_a * 1.0) / max(cur_b * 2.0, 1e-9)
    open_a = 0.5 * (float(np.mean(inlens_a[np.ix_(y_mid, m_left)])) + float(np.mean(inlens_a[np.ix_(y_mid, m_right)])))
    def_a = float(np.mean(inlens_a[np.ix_(y_mid, m_ctr)]))
    open_b = 0.5 * (float(np.mean(inlens_b[np.ix_(y_mid, m_left)])) + float(np.mean(inlens_b[np.ix_(y_mid, m_right)])))
    def_b = float(np.mean(inlens_b[np.ix_(y_mid, m_ctr)]))
    extraction_gain = (open_b * dose_ratio) / max(open_a, 1e-9)
    defect_delta_pct = 100.0 * (def_b - open_b) / max(open_b, 1e-9)

    vs_map = None
    cs = out_b.sim_result.charging_state
    if isinstance(cs, dict) and cs.get("surface_potential_V") is not None:
        vs_map = np.asarray(cs["surface_potential_V"], dtype=np.float64)

    save_sem_micrograph(
        out_b.sem_image, "InLens",
        out_dir / "03_feol_har_ebi_500eV_micrograph.png",
        "Case 3: FEOL 30 nm HAR Contact Holes — 500 eV Pre-Charge EBI (In-Lens SE)",
        "Babin et al., SPIE 8324 (2012) | 500 eV | Extractor Field + Flood Pre-Charge | Center = 15 nm Oxide Residue",
    )
    save_tiff16(out_b.sem_image, out_dir / "03_feol_har_ebi_500eV.tif", channel="InLens")
    export_3d_artifacts(
        geo, out_traj.sim_result,
        out_dir / "03_feol_har_scene3d.html",
        out_dir / "03_feol_har_model.glb",
        "Case 3: Reconstructed FEOL 30 nm HAR Contact Holes + 500 eV Extractor Trajectories",
        sem_image=out_b.sem_image,
        extra_channels=_merge_extra_channels(out_a.sem_image, "NoExt"),
        field_source=solver,
        beam_events=out_traj.beam_events,
        recipe={
            "energy_label": "500 V + Ext",
            "current_pA": round(float(cur_b * _OVERRIDES.dose_scale), 1),
            "data_rate_MHz": round(1000.0 / float(dwell_ns), 1),
            "frames": int(_OVERRIDES.frames or 2),
            "acc_mode": "FLOOD 400 eV",
        },
    )

    fig = Figure(figsize=(15.5, 9.6), dpi=200)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.suptitle(
        "Case 3 (FEOL — HAR Contact Hole EBI): Reverse-Engineered 30 nm Contact Array with 15 nm Under-Etch Residue\n"
        "Ref: S. Babin, S. S. Borisov, A. Ivanchikov, I. Ruzavin, Proc. SPIE 8324, 832425 (2012), Figs. 3-4 & 9-10 — 500 eV + Pre-Charge + Extractor",
        fontsize=12.0, fontweight="bold", y=0.98,
    )

    ax = axes[0, 0]
    zx = np.linspace(-100, 100, 200)
    zz = np.linspace(-150, 10, 160)
    ZX, ZZ = np.meshgrid(zx, zz)
    cs_map = np.zeros_like(ZX, dtype=np.int32)
    cs_map[ZZ < -120.0] = 1
    cs_map[(ZZ >= -120.0) & (ZZ <= 0.0)] = 2
    for xc in (-60.0, 0.0, 60.0):
        cs_map[(np.abs(ZX - xc) <= 15.0) & (ZZ >= -120.0) & (ZZ <= 0.0)] = 0
    cs_map[(np.abs(ZX) <= 15.0) & (ZZ >= -120.0) & (ZZ <= -105.0)] = 3
    cmap = matplotlib.colors.ListedColormap(["#1C2833", "#29B6F6", "#78909C", "#EF5350"])
    ax.imshow(cs_map, cmap=cmap, extent=[-100, 100, -150, 10], origin="lower", aspect="auto")
    ax.set_title("Reconstructed X-Z Cross-Section\nOpen Holes (±60 nm) vs Center 15 nm Oxide Defect", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Depth Z (nm)")

    ax = axes[0, 1]
    ax.imshow(norm_gray(inlens_a), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode A: Standard 500 eV SEM (No Extractor)\nDeep Bottoms Dark | Hits = {hit_count(out_a.sim_result)}", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[0, 2]
    ax.imshow(norm_gray(inlens_b), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode B: 500 eV Pre-Charge + Extractor EBI (In-Lens)\nPer-PE Gain={extraction_gain:.2f}x | Center vs Open={defect_delta_pct:+.1f}%", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 0]
    ax.imshow(norm_gray(etd_b), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title("Mode B: 500 eV Pre-Charge EBI (ETD +300V, P47)\nRim Bloom + Directional Hole Contrast", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 1]
    if vs_map is not None:
        im_v = ax.imshow(vs_map.T, cmap="coolwarm", extent=[-105, 105, -38, 38], origin="lower", aspect="auto")
        fig.colorbar(im_v, ax=ax, label="Surface Potential V_s (V)")
        ax.set_title(f"3D Poisson Charging Surface Potential V_s\nRange: [{float(np.min(vs_map)):+.2f}, {float(np.max(vs_map)):+.2f}] V", fontsize=9.2)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 2]
    prof_a = norm_gray(inlens_a[y_mid, :].mean(axis=0))
    prof_b = norm_gray(inlens_b[y_mid, :].mean(axis=0))
    ax.plot(xs_nm, prof_a, color="#78909C", lw=1.6, ls="--", label="Mode A: No Extractor (500 eV)")
    ax.plot(xs_nm, prof_b, color="#1565C0", lw=1.9, label="Mode B: Pre-Charge + Extractor EBI")
    for xc, lbl, col in ((-60.0, "Open", "#2E7D32"), (0.0, "15 nm Defect", "#C62828"), (60.0, "Open", "#2E7D32")):
        ax.axvspan(xc - 15.0, xc + 15.0, color=col, alpha=0.12)
        ax.text(xc, 0.92, lbl, ha="center", fontsize=8, color=col, fontweight="bold")
    ax.set_title("1D Normalized Line-Scan Across 3 Contact Holes\nExtractor + Pre-Charge Separates Center Defect", fontsize=9.2)
    ax.set_xlabel("X Position (nm)")
    ax.set_ylabel("Normalized In-Lens Signal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], h_pad=2.2, w_pad=1.5)
    save_figure(fig, out_dir / "03_feol_har_comparison_dashboard.png", dpi=200)

    dt = time.perf_counter() - t0
    metrics = {
        "case": "03_FEOL_HAR_Contact_EBI",
        "elapsed_s": round(dt, 2),
        "reference": "S. Babin, S. S. Borisov, A. Ivanchikov, I. Ruzavin, Proc. SPIE 8324, 832425 (2012), Figs. 3-4 & 9-10",
        "specimen_nm": {
            "n_holes": 3, "hole_diameter": 30.0, "hole_pitch": 60.0,
            "ild_thickness": 120.0, "center_defect_sio2_residue": 15.0,
        },
        "inferred_sem_settings": {
            "landing_energy_eV": 500.0, "mode_a_beam_current_pA": cur_a, "mode_b_beam_current_pA": cur_b,
            "probe_fwhm_nm": 1.5, "pixel_size_nm": px, "fov_nm": [round(nx * px, 1), round(ny * px, 1)],
            "dwell_time_ns": dwell_ns, "frames_mode_b": 2,
            "extractor_field_V_nm": -0.025, "acc_precharge_mode": "FLOOD_GUN (400 eV, 200 pA, 50 ns)",
            "detectors": ["In-Lens SE", "ETD +300V P47", "4Q SSD-BSE"],
        },
        "results": {
            "open_hole_signal_mode_a": round(open_a, 4),
            "defect_hole_signal_mode_a": round(def_a, 4),
            "open_hole_signal_mode_b_ebi": round(open_b, 4),
            "defect_hole_signal_mode_b_ebi": round(def_b, 4),
            "extractor_bottom_gain_per_pe": round(extraction_gain, 3),
            "center_defect_vs_open_pct": round(defect_delta_pct, 2),
            "surface_potential_range_V": [round(float(np.min(vs_map)), 3), round(float(np.max(vs_map)), 3)] if vs_map is not None else None,
            "species_mode_b": species_counts(out_b.sim_result),
        },
    }
    (out_dir / "03_feol_har_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Case 3 DONE in {dt:.1f}s | gain={extraction_gain:.2f}x | defect_delta={defect_delta_pct:+.1f}%")
    return metrics


# ---------------------------------------------------------------------------
# CASE 4: BEOL Dual-Damascene Cu/SiO2 Metal Lines + Open-Via PVC + EUV Micro-Bridge
# Ref: Yu et al. (TEL/imec), JVST B 40(2), 023207 (2022) Fig. 11;
#      Das et al., Proc. SPIE 10959 (2019); imec IEEE (2021-2024) LV/HV BEOL Inspection
# ---------------------------------------------------------------------------


@dataclass
class BEOLCuDamasceneLinesSpecimen:
    """4-line BEOL Cu dual-damascene interconnect in SiO2 ILD with open-via PVC & EUV Cu bridge (0 overlaps).

    - Line 1 (x=-48 nm): Grounded Cu line connected via Cu via to grounded Si substrate.
    - Line 2 (x=-16 nm): Floating / Open-Via Cu line (isolated by 65 nm SiO2) -> Dark PVC!
    - Lines 3 & 4 (x=+16, +48 nm): Grounded Cu lines with a 12x16 nm Cu micro-bridge (y in [-6, +6] nm)
      and a 12 nm edge notch/void on Line 4 (y in [+20, +32] nm).
    """

    line_width_nm: float = 16.0
    line_pitch_nm: float = 32.0
    line_height_nm: float = 35.0
    line_length_nm: float = 120.0
    ild_thick_nm: float = 100.0
    sub_thick_nm: float = 80.0
    wafer_lx_nm: float = 220.0
    wafer_ly_nm: float = 160.0

    @property
    def bottom_z_nm(self) -> float:
        return -(self.ild_thick_nm + self.sub_thick_nm)

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("BEOL_Si_Sub", get_material("Si"), is_floating_conductor=False, bias_voltage_V=0.0)
        ild_med = manager.create_medium("BEOL_SiO2_ILD", get_material("SiO2"))
        cu_gnd = manager.create_medium("BEOL_Cu_Grounded", get_material("Cu"), is_floating_conductor=False, bias_voltage_V=0.0)
        cu_flt = manager.create_medium(
            "BEOL_Cu_OpenVia_Floating", get_material("Cu"),
            is_floating_conductor=True,
        )

        hx = 0.5 * self.wafer_lx_nm
        hy = 0.5 * self.wafer_ly_nm
        z_sub_top = -self.ild_thick_nm
        z_line_bot = -self.line_height_nm
        half_l = 0.5 * self.line_length_nm

        add_disjoint_box(manager, parent, "BEOL_Si_Substrate", -hx, hx, -hy, hy, self.bottom_z_nm, z_sub_top, si_med)

        via_xs = (-48.0, 16.0, 48.0)
        add_disjoint_box(manager, parent, "BEOL_LowerILD_NegY", -hx, hx, -hy, -6.0, z_sub_top, z_line_bot, ild_med)
        add_disjoint_box(manager, parent, "BEOL_LowerILD_PosY", -hx, hx, 6.0, hy, z_sub_top, z_line_bot, ild_med)
        x_cursor = -hx
        for idx, vx in enumerate(via_xs):
            add_disjoint_box(manager, parent, f"BEOL_LowerILD_Strip_{idx}", x_cursor, vx - 6.0, -6.0, 6.0, z_sub_top, z_line_bot, ild_med)
            add_disjoint_box(manager, parent, f"BEOL_Cu_Via_Gnd_{idx}", vx - 6.0, vx + 6.0, -6.0, 6.0, z_sub_top, z_line_bot, cu_gnd)
            x_cursor = vx + 6.0
        add_disjoint_box(manager, parent, "BEOL_LowerILD_Strip_End", x_cursor, hx, -6.0, 6.0, z_sub_top, z_line_bot, ild_med)

        add_disjoint_box(manager, parent, "BEOL_UpperILD_NegY", -hx, hx, -hy, -half_l, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_UpperILD_PosY", -hx, hx, half_l, hy, z_line_bot, 0.0, ild_med)

        add_disjoint_box(manager, parent, "BEOL_UpperILD_OuterL", -hx, -56.0, -half_l, half_l, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_Cu_Line1_Grounded", -56.0, -40.0, -half_l, half_l, z_line_bot, 0.0, cu_gnd)
        add_disjoint_box(manager, parent, "BEOL_UpperILD_Space12", -40.0, -24.0, -half_l, half_l, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_Cu_Line2_OpenVia_Floating", -24.0, -8.0, -half_l, half_l, z_line_bot, 0.0, cu_flt)
        add_disjoint_box(manager, parent, "BEOL_UpperILD_Space23", -8.0, 8.0, -half_l, half_l, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_Cu_Line3_Grounded", 8.0, 24.0, -half_l, half_l, z_line_bot, 0.0, cu_gnd)
        add_disjoint_box(manager, parent, "BEOL_UpperILD_Space34_Bot", 24.0, 40.0, -half_l, -6.0, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_Cu_MicroBridge_Defect", 24.0, 40.0, -6.0, 6.0, z_line_bot, 0.0, cu_gnd)
        add_disjoint_box(manager, parent, "BEOL_UpperILD_Space34_Top", 24.0, 40.0, 6.0, half_l, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_Cu_Line4_Bot", 40.0, 56.0, -half_l, 20.0, z_line_bot, 0.0, cu_gnd)
        add_disjoint_box(manager, parent, "BEOL_Cu_Line4_NotchLeft", 40.0, 46.0, 20.0, 32.0, z_line_bot, 0.0, cu_gnd)
        add_disjoint_box(manager, parent, "BEOL_ILD_NotchDefect", 46.0, 56.0, 20.0, 32.0, z_line_bot, 0.0, ild_med)
        add_disjoint_box(manager, parent, "BEOL_Cu_Line4_Top", 40.0, 56.0, 32.0, half_l, z_line_bot, 0.0, cu_gnd)
        add_disjoint_box(manager, parent, "BEOL_UpperILD_OuterR", 56.0, hx, -half_l, half_l, z_line_bot, 0.0, ild_med)

        return manager


def run_case4_beol(out_dir: Path, *, high_res: bool = False) -> dict[str, Any]:
    print("\n=== Running Case 4: BEOL Dual-Damascene Cu Metal Lines (PVC EBI + 1.2 keV LV-BSE) ===", flush=True)
    t0 = time.perf_counter()
    spec = BEOLCuDamasceneLinesSpecimen()
    geo = build_compact_chamber(spec)

    detectors_ebi = [
        make_etd_detector(),
        make_inlens_detector(retarding_grid_V=0.5),
        make_bse_detector(),
    ]

    nx, ny, px = (56, 36, 2.75) if high_res else (32, 18, 4.8)
    dwell_ns = 300.0
    cur_pvc = 5.0 if high_res else 1.25   # 2.34 PE/px/frame x 3 frames = 7.0 PE/px (~4,040 PEs -> ~290s)
    cur_bse = 10.0 if high_res else 4.2   # 7.9 PE/px @ 1.2 keV (~4,530 PEs -> ~150s, razor-sharp 16 nm Cu Z-contrast!)

    # Mode A: 900 eV Passive Voltage Contrast (PVC) EBI, 3 frames with 3D Poisson ChargingSolver + Flood-Gun pre-charge
    solver = ChargingSolver(
        grid_shape=(20, 10, 12),
        domain_min_nm=(-80.0, -52.0, -110.0),
        domain_max_nm=(80.0, 52.0, 30.0),
    )
    acc_pvc = ACCController(
        ACCConfig(
            mode=ACCMode.FLOOD_GUN,
            electron_flood_energy_eV=400.0,
            flood_current_pA=300.0,
            pre_scan_flood_duration_ns=80.0,
            target_surface_potential_V=4.0,
        )
    )
    scan_a = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_pvc, frame_count=3)
    beam_a = BeamConfig(energy_eV=900.0, beam_current_pA=cur_pvc, probe_diameter_nm=1.2)
    out_a = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_a,
            beam_z_nm=90.0,
            scan_config=scan_a,
            detectors=detectors_ebi,
            em_field=None,
            charging_solver=solver,
            acc_controller=acc_pvc,
            backend="auto",
            seed=4001,
        )
    )
    print(f"  Mode A (900 eV PVC EBI, 3 frames + Flood) done in {time.perf_counter()-t0:.1f}s | hits={hit_count(out_a.sim_result)}", flush=True)

    # Mode B: 1.2 keV LV-SEM Compositional BSE (range ~15 nm < 16 nm half-pitch -> resolves Cu lines, bridge & notch!)
    t_b = time.perf_counter()
    detectors_lvbse = [
        make_etd_detector(),
        make_inlens_detector(),
        make_bse_detector(),
    ]
    scan_b = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_bse, frame_count=1)
    beam_b = BeamConfig(energy_eV=1200.0, beam_current_pA=cur_bse, probe_diameter_nm=1.2)
    out_b = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=beam_b,
            beam_z_nm=90.0,
            scan_config=scan_b,
            detectors=detectors_lvbse,
            em_field=None,
            backend="auto",
            seed=4002,
        )
    )
    print(f"  Mode B (1.2 keV LV-BSE/SE) done in {time.perf_counter()-t_b:.1f}s | hits={hit_count(out_b.sim_result)}", flush=True)

    # Trajectory pass across grounded vs floating lines & micro-bridge
    scan_traj = ScanConfig(nx=10, ny=2, pixel_size_nm=11.0, dwell_time_ns=100.0, beam_current_pA=3.0, frame_count=1)
    out_traj = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=1500.0, beam_current_pA=3.0, probe_diameter_nm=1.0),
            beam_z_nm=90.0,
            scan_config=scan_traj,
            detectors=detectors_lvbse,
            em_field=None,
            record_trajectories=True,
            backend="auto",
            seed=4003,
        )
    )

    inlens_pvc = get_ch(out_a.sem_image, "InLens")
    inlens_1k2 = get_ch(out_b.sem_image, "InLens")
    bse_1k2 = get_ch(out_b.sem_image, "BSE_A_plus_B")

    xs_nm = (np.arange(nx) - 0.5 * (nx - 1)) * px
    ys_nm = (np.arange(ny) - 0.5 * (ny - 1)) * px

    y_clean = (ys_nm >= -36.0) & (ys_nm <= -12.0)
    m_l1 = np.abs(xs_nm + 48.0) <= 6.5
    m_l2 = np.abs(xs_nm + 16.0) <= 6.5
    m_ild = np.abs(xs_nm + 32.0) <= 6.0
    m_bridge_y = np.abs(ys_nm) <= 5.5
    m_bridge_x = (xs_nm >= 25.0) & (xs_nm <= 39.0)

    mu_gnd_l1 = float(np.mean(inlens_pvc[np.ix_(y_clean, m_l1)]))
    mu_flt_l2 = float(np.mean(inlens_pvc[np.ix_(y_clean, m_l2)]))
    pvc_michelson = (mu_gnd_l1 - mu_flt_l2) / max(mu_gnd_l1 + mu_flt_l2, 1e-12)

    cu_bse = float(np.mean(bse_1k2[np.ix_(y_clean, m_l1)]))
    ild_bse = float(np.mean(bse_1k2[np.ix_(y_clean, m_ild)]))
    bridge_bse = float(np.mean(bse_1k2[np.ix_(m_bridge_y, m_bridge_x)]))
    cu_ild_z_ratio = cu_bse / max(ild_bse, 1e-9)
    bridge_ild_ratio = bridge_bse / max(ild_bse, 1e-9)

    vs_map = None
    flt_pots: dict[str, float] = {}
    cs = out_a.sim_result.charging_state
    if isinstance(cs, dict):
        if cs.get("surface_potential_V") is not None:
            vs_map = np.asarray(cs["surface_potential_V"], dtype=np.float64)
        if isinstance(cs.get("floating_potentials_V"), dict):
            flt_pots = {str(k): round(float(v), 4) for k, v in cs["floating_potentials_V"].items()}

    save_sem_micrograph(
        out_a.sem_image, "InLens",
        out_dir / "04_beol_pvc_900eV_micrograph.png",
        "Case 4: BEOL Cu Damascene Lines — 900 eV PVC EBI (In-Lens SE)",
        "Yu et al., JVST B (2022) | 900 eV | 3-Frame Charging + Flood | Open-Via L2",
    )
    save_tiff16(out_a.sem_image, out_dir / "04_beol_pvc_900eV.tif", channel="InLens")
    save_sem_micrograph(
        out_b.sem_image, "BSE_A_plus_B",
        out_dir / "04_beol_bse_1p2kV_micrograph.png",
        "Case 4: BEOL Cu Damascene Lines — 1.2 keV LV-SEM BSE (A+B)",
        "Pure Z-Contrast: Bright 16 nm Cu Lines & Micro-Bridge vs Dark SiO2 ILD",
    )
    export_3d_artifacts(
        geo, out_traj.sim_result,
        out_dir / "04_beol_scene3d.html",
        out_dir / "04_beol_model.glb",
        "Case 4: Reconstructed BEOL Cu Damascene Lines + Open-Via + Micro-Bridge + Electron Cascades",
        sem_image=out_a.sem_image,
        extra_channels=_merge_extra_channels(out_b.sem_image, "1p2kV"),
        field_source=solver,
        beam_events=out_traj.beam_events,
        recipe={
            "energy_label": "900 V PVC / 1.2 kV",
            "current_pA": round(float(cur_pvc * _OVERRIDES.dose_scale), 1),
            "data_rate_MHz": round(1000.0 / float(dwell_ns), 1),
            "frames": int(_OVERRIDES.frames or 3),
            "acc_mode": "FLOOD 400 eV",
        },
    )

    fig = Figure(figsize=(15.5, 9.8), dpi=200)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.suptitle(
        "Case 4 (BEOL — Cu Dual-Damascene Metal Lines): Open-Via Passive Voltage Contrast & EUV Micro-Bridge Inspection\n"
        "Ref: K. Yu et al., JVST B 40, 023207 (2022) Fig. 11 | S. Das et al., Proc. SPIE 10959 (2019) | imec LV-SEM BEOL Metrology",
        fontsize=12.0, fontweight="bold", y=0.98,
    )

    ax = axes[0, 0]
    XX, YY = np.meshgrid(xs_nm, ys_nm)
    layout = np.zeros_like(XX, dtype=np.int32)
    layout[(XX >= -56) & (XX <= -40)] = 1
    layout[(XX >= -24) & (XX <= -8)] = 2
    layout[(XX >= 8) & (XX <= 24)] = 1
    layout[(XX >= 40) & (XX <= 56)] = 1
    layout[(XX >= 24) & (XX <= 40) & (np.abs(YY) <= 6)] = 3
    layout[(XX >= 46) & (XX <= 56) & (YY >= 20) & (YY <= 32)] = 0
    cmap = matplotlib.colors.ListedColormap(["#37474F", "#FF8F00", "#42A5F5", "#EF5350"])
    ax.imshow(layout, cmap=cmap, extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title("Reconstructed BEOL M2 Layout (P=32 nm, W=16 nm)\nOrange=Gnd Cu | Blue=Open-Via Cu | Red=Bridge | Notch", fontsize=9.0)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[0, 1]
    ax.imshow(norm_gray(inlens_pvc), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode A: 900 eV PVC EBI (In-Lens SE, 3F + Flood)\nOpen-Via L2 PVC | Michelson = {pvc_michelson:+.3f}", fontsize=9.0)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[0, 2]
    ax.imshow(norm_gray(inlens_1k2), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode B: 1.2 keV LV-SEM In-Lens SE (Uncharged)\n4 Cu Lines + Bridge + Notch | Hits = {hit_count(out_b.sim_result)}", fontsize=9.0)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 0]
    ax.imshow(norm_gray(bse_1k2), cmap="gray", extent=[xs_nm[0], xs_nm[-1], ys_nm[0], ys_nm[-1]], origin="lower", aspect="auto")
    ax.set_title(f"Mode B: 1.2 keV LV-SEM SSD-BSE (A+B Z-Contrast)\nCu/ILD = {cu_ild_z_ratio:.2f}x | Bridge/ILD = {bridge_ild_ratio:.2f}x", fontsize=9.0)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 1]
    if vs_map is not None:
        im_v = ax.imshow(vs_map.T, cmap="coolwarm", extent=[-80, 80, -52, 52], origin="lower", aspect="auto")
        fig.colorbar(im_v, ax=ax, label="Surface Potential V_s (V)")
        flt_v = next(iter(flt_pots.values()), 0.0)
        ax.set_title(f"900 eV Charging Surface Potential V_s(x,y)\nFloating L2 V_flt={flt_v:+.2f} V | Range [{float(np.min(vs_map)):+.2f}, {float(np.max(vs_map)):+.2f}] V", fontsize=8.8)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    ax = axes[1, 2]
    ax.plot(xs_nm, norm_gray(inlens_pvc[y_clean, :].mean(axis=0)), color="#1565C0", lw=1.8, label="900 eV PVC In-Lens (L2 floating)")
    ax.plot(xs_nm, norm_gray(bse_1k2[y_clean, :].mean(axis=0)), color="#E65100", lw=1.6, ls="--", label="1.2 keV LV-BSE A+B (4 Cu lines)")
    for xc, col in ((-48, "#FF8F00"), (-16, "#42A5F5"), (16, "#FF8F00"), (48, "#FF8F00")):
        ax.axvspan(xc - 8, xc + 8, color=col, alpha=0.14)
    ax.set_title("Horizontal Line-Scan: PVC vs 1.2 keV LV-BSE\nBlue Shaded = Floating Open-Via Cu Line 2", fontsize=9.0)
    ax.set_xlabel("X Position (nm)")
    ax.set_ylabel("Normalized Signal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], h_pad=2.2, w_pad=1.5)
    save_figure(fig, out_dir / "04_beol_comparison_dashboard.png", dpi=200)

    dt = time.perf_counter() - t0
    metrics = {
        "case": "04_BEOL_Cu_Damascene_Lines",
        "elapsed_s": round(dt, 2),
        "reference": "K. Yu et al., JVST B 40(2), 023207 (2022) Fig. 11; S. Das et al., Proc. SPIE 10959 (2019); imec IEEE (2021-2024)",
        "specimen_nm": {
            "n_lines": 4, "line_width": 16.0, "line_pitch": 32.0, "line_height": 35.0,
            "ild_thick": 100.0, "defects": ["Line 2 open-via floating Cu", "Line 3-4 12x16 nm Cu micro-bridge", "Line 4 10x12 nm edge notch"],
        },
        "inferred_sem_settings": {
            "mode_a_pvc_ebi": {
                "landing_energy_eV": 900.0, "beam_current_pA": cur_pvc, "dwell_time_ns": dwell_ns, "probe_fwhm_nm": 1.2,
                "pixel_size_nm": px, "fov_nm": [round(nx * px, 1), round(ny * px, 1)], "frames": 3,
                "charging_enabled": True, "acc_precharge": "FLOOD_GUN (400 eV, 300 pA, 80 ns)",
                "inlens_retarding_grid_V": 0.5, "primary_detector": "In-Lens SE (0.5V Energy Filter) + ETD (+300V, P47)",
            },
            "mode_b_lv_bse": {
                "landing_energy_eV": 1200.0, "beam_current_pA": cur_bse, "dwell_time_ns": dwell_ns, "probe_fwhm_nm": 1.2,
                "rationale": "1.2 keV interaction range (~15 nm) matches 16 nm Cu half-pitch without lateral bleed into adjacent lines",
                "primary_detector": "4-Quadrant SSD-BSE (A+B Compositional Z-Contrast) + In-Lens SE",
            },
        },
        "results": {
            "pvc_gnd_line1_signal": round(mu_gnd_l1, 4),
            "pvc_flt_line2_signal": round(mu_flt_l2, 4),
            "pvc_michelson_contrast": round(pvc_michelson, 4),
            "floating_conductor_potentials_V": flt_pots,
            "bse_cu_to_ild_ratio": round(cu_ild_z_ratio, 3),
            "bse_bridge_to_ild_ratio": round(bridge_ild_ratio, 3),
            "surface_potential_range_V": [round(float(np.min(vs_map)), 3), round(float(np.max(vs_map)), 3)] if vs_map is not None else None,
            "snr_pvc_900eV": {k: round(float(v), 2) for k, v in out_a.sem_image.snr_by_channel.items()},
            "snr_lvbse_1p2keV": {k: round(float(v), 2) for k, v in out_b.sem_image.snr_by_channel.items()},
        },
    }
    (out_dir / "04_beol_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Case 4 DONE in {dt:.1f}s | PVC Michelson={pvc_michelson:+.3f} | Flt={flt_pots} | Cu/ILD BSE={cu_ild_z_ratio:.2f}x | Bridge/ILD={bridge_ild_ratio:.2f}x")
    return metrics


def run_case5_sram_meol(out_dir: Path, *, high_res: bool = False) -> dict[str, Any]:
    """Case 5 (MEOL): 6T-SRAM Post-Metal-Gate MEOL LV (600 eV) & HV See-Through (7.5 keV) Inspection."""
    print("\n=== Running Case 5: 6T-SRAM MEOL (Post-Metal-Gate MD/CMD/VG) LV & HV See-Through ===", flush=True)
    t0 = time.perf_counter()
    spec = SRAMMEOLSpecimen()
    geo = build_sram_chamber_geometry(spec, chamber_model=_OVERRIDES.chamber_model)

    detectors = [
        make_inlens_detector(),
        make_etd_detector(),
        make_bse_detector(),
    ]

    nx, ny, px = (60, 56, 3.8) if high_res else (36, 32, 6.2)
    dwell_ns = 40.0
    cur_lv = 50.0 if high_res else 30.0
    cur_hv = 90.0 if high_res else 45.0
    n_fr = 8 if high_res else 4

    # Mode A: 600 eV LV Surface Inspection + Floating Open-MD PVC
    ext_meol = ExtractorField(E_ext_V_nm=0.010, z_min_nm=-10.0, z_max_nm=250.0)
    solver = ChargingSolver(grid_shape=(20, 20, 12), domain_min_nm=(-120.0, -110.0, -75.0), domain_max_nm=(120.0, 110.0, 25.0))
    scan_lv = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_lv, n_frames=n_fr)
    out_lv = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=600.0, beam_current_pA=cur_lv, probe_diameter_nm=1.0),
            beam_z_nm=180.0,
            scan_config=scan_lv,
            detectors=detectors,
            em_field=ext_meol,
            charging_solver=solver,
            backend="auto",
            seed=5101,
        )
    )

    # Mode B: 7.5 keV HV See-Through BSE (reveals buried RMG W gates + buried SAC-chamfer MD-to-Gate short!)
    scan_hv = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_hv, n_frames=n_fr)
    out_hv = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=7500.0, beam_current_pA=cur_hv, probe_diameter_nm=0.9),
            beam_z_nm=180.0,
            scan_config=scan_hv,
            detectors=detectors,
            em_field=ext_meol,
            backend="auto",
            seed=5102,
        )
    )

    # Trajectory pass for 3D scene
    scan_traj = ScanConfig(nx=8, ny=2, pixel_size_nm=24.0, dwell_time_ns=80.0, beam_current_pA=2.0, n_frames=1)
    out_traj = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=7500.0, beam_current_pA=2.0, probe_diameter_nm=1.0),
            beam_z_nm=180.0,
            scan_config=scan_traj,
            detectors=detectors,
            em_field=ext_meol,
            record_trajectories=True,
            backend="auto",
            seed=5103,
        )
    )

    save_sem_micrograph(
        out_lv.sem_image, "InLens",
        out_dir / "05_sram_meol_lv_600eV_inlens.png",
        "Case 5 (SRAM MEOL): 600 eV LV Top-Down In-Lens SE (MD/CMD/VG CD + Open-MD PVC)",
        "Yeap et al., IEDM 2019 | Surface MD/VG Contacts, CMD Bridge & Open-MD PVC (Buried SAC Short Hidden)",
    )
    save_sem_micrograph(
        out_hv.sem_image, "BSE_A_plus_B",
        out_dir / "05_sram_meol_hv_7p5keV_seethrough_bse.png",
        "Case 5 (SRAM MEOL): 7.5 keV HV See-Through BSE (Buried RMG Gates + SAC-Chamfer Short)",
        "Kang et al., SPIE 12496 (2023) | Penetrates 24 nm Si3N4 SAC Cap -> Buried RMG + SAC Short Revealed!",
    )
    save_tiff16(out_lv.sem_image, out_dir / "05_sram_meol_lv_600eV.tif", channel="InLens")
    save_tiff16(out_hv.sem_image, out_dir / "05_sram_meol_hv_7p5keV.tif", channel="BSE_A_plus_B")
    export_3d_artifacts(
        geo, out_traj.sim_result,
        out_dir / "05_sram_meol_scene3d.html",
        out_dir / "05_sram_meol_model.glb",
        "Case 5: 3D 6T-SRAM MEOL Stack (Fins + Epi + Buried RMG + SAC + MD/VG + 7.5 keV Cascades)",
        sem_image=out_lv.sem_image,
        extra_channels=_merge_extra_channels(out_hv.sem_image, "7p5keV"),
        field_source=solver,
        beam_events=out_traj.beam_events,
        recipe={
            "energy_label": "600 V LV / 7.5 kV HV",
            "current_pA": round(float(cur_lv * _OVERRIDES.dose_scale), 1),
            "data_rate_MHz": round(1000.0 / float(dwell_ns), 1),
            "frames": int(_OVERRIDES.frames or n_fr),
            "acc_mode": "PVC",
        },
    )

    dt = time.perf_counter() - t0
    metrics = {
        "case": "05_SRAM_MEOL_PostMG",
        "elapsed_s": round(dt, 2),
        "reference": "Yeap et al. (TSMC N5 SRAM), IEDM 2019; De Keersgieter et al. (imec MEOL SAC); Kang et al., SPIE 12496 (2023)",
        "snr_lv_600eV": {k: round(float(v), 2) for k, v in out_lv.sem_image.snr_by_channel.items()},
        "snr_hv_7p5keV": {k: round(float(v), 2) for k, v in out_hv.sem_image.snr_by_channel.items()},
    }
    (out_dir / "05_sram_meol_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Case 5 (SRAM MEOL) DONE in {dt:.1f}s")
    return metrics


def run_case6_sram_m0(out_dir: Path, *, high_res: bool = False) -> dict[str, Any]:
    """Case 6 (SRAM BEOL M0): Non-Ideal 3D 6-Track M0 over Tube Via/MD/RMG/Fin Stack — LV (700 eV) & HV (10 keV)."""
    print("\n=== Running Case 6: Non-Ideal 3D 6T-SRAM BEOL M0 (Capsule Tips + Tube Vias + LER) LV & HV ===", flush=True)
    t0 = time.perf_counter()
    spec = WideSRAMM0NonIdeal3DSpecimen()
    geo = build_sram_chamber_geometry(spec, chamber_model=_OVERRIDES.chamber_model)
    ext_m0 = ExtractorField(E_ext_V_nm=0.012, z_min_nm=-10.0, z_max_nm=250.0)

    detectors = [
        make_inlens_detector(),
        make_etd_detector(),
        make_bse_detector(),
    ]

    nx, ny, px = (72, 72, 3.8) if high_res else (44, 44, 6.2)
    dwell_ns = 40.0
    cur_lv = 50.0 if high_res else 30.0
    cur_hv = 100.0 if high_res else 50.0
    n_fr = 8 if high_res else 4

    solver = ChargingSolver(grid_shape=(20, 20, 12), domain_min_nm=(-145.0, -100.0, -55.0), domain_max_nm=(145.0, 190.0, 25.0))
    scan_lv = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_lv, n_frames=n_fr, origin_nm=(-136.4, -92.4))
    out_lv = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=700.0, beam_current_pA=cur_lv, probe_diameter_nm=1.0),
            beam_z_nm=180.0,
            scan_config=scan_lv,
            detectors=detectors,
            em_field=ext_m0,
            charging_solver=solver,
            backend="auto",
            seed=6101,
        )
    )

    scan_hv = ScanConfig(nx=nx, ny=ny, pixel_size_nm=px, dwell_time_ns=dwell_ns, beam_current_pA=cur_hv, n_frames=n_fr, origin_nm=(-136.4, -92.4))
    out_hv = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=10000.0, beam_current_pA=cur_hv, probe_diameter_nm=0.9),
            beam_z_nm=180.0,
            scan_config=scan_hv,
            detectors=detectors,
            em_field=ext_m0,
            backend="auto",
            seed=6102,
        )
    )

    scan_traj = ScanConfig(nx=8, ny=2, pixel_size_nm=24.0, dwell_time_ns=80.0, beam_current_pA=2.0, n_frames=1)
    out_traj = run_safe_pipeline(
        PipelineConfig(
            geometry=geo,
            beam_config=BeamConfig(energy_eV=10000.0, beam_current_pA=2.0, probe_diameter_nm=1.0),
            beam_z_nm=180.0,
            scan_config=scan_traj,
            detectors=detectors,
            em_field=ext_m0,
            record_trajectories=True,
            backend="auto",
            seed=6103,
        )
    )

    save_sem_micrograph(
        out_lv.sem_image, "InLens",
        out_dir / "06_sram_m0_lv_700eV_inlens.png",
        "Case 6 (SRAM BEOL M0): 700 eV LV Top-Down In-Lens SE (Non-Ideal 3D M0 CD/T2T + Floating QB PVC)",
        "De Bisschop, SPIE 10583 | Capsule-Rounded M0 Lines, 81.5° Bevel, LER, T2T Bridge & Floating QB PVC",
    )
    save_sem_micrograph(
        out_hv.sem_image, "BSE_A_plus_B",
        out_dir / "06_sram_m0_hv_10keV_seethrough_bse.png",
        "Case 6 (SRAM BEOL M0): 10.0 keV Deep-HV 5-Layer See-Through BSE (M0 + Tube Via + MD + RMG)",
        "Kang et al., SPIE 12496 (2023) | Resolves Cylindrical Tube VD/VG Vias, Missing Open VD & Orthogonal MD/RMG!",
    )
    save_tiff16(out_lv.sem_image, out_dir / "06_sram_m0_lv_700eV.tif", channel="InLens")
    save_tiff16(out_hv.sem_image, out_dir / "06_sram_m0_hv_10keV.tif", channel="BSE_A_plus_B")
    export_3d_artifacts(
        geo, out_traj.sim_result,
        out_dir / "06_sram_m0_scene3d.html",
        out_dir / "06_sram_m0_model.glb",
        "Case 6: Non-Ideal 3D 6T-SRAM 5-Layer M0 Stack (Capsule M0 Cu + Tube Vias + MD + RMG + Fins + 10 keV Cascades)",
        sem_image=out_lv.sem_image,
        extra_channels=_merge_extra_channels(out_hv.sem_image, "10keV"),
        field_source=solver,
        beam_events=out_traj.beam_events,
        recipe={
            "energy_label": "700 V LV / 10.0 kV HV",
            "current_pA": round(float(cur_lv * _OVERRIDES.dose_scale), 1),
            "data_rate_MHz": round(1000.0 / float(dwell_ns), 1),
            "frames": int(_OVERRIDES.frames or n_fr),
            "acc_mode": "PVC",
        },
    )

    dt = time.perf_counter() - t0
    metrics = {
        "case": "06_SRAM_BEOL_M0_Stack_NonIdeal_3D",
        "elapsed_s": round(dt, 2),
        "reference": "Yeap et al., IEDM 2019; Kang et al., SPIE 12496 (2023); De Bisschop, SPIE 10583",
        "snr_lv_700eV": {k: round(float(v), 2) for k, v in out_lv.sem_image.snr_by_channel.items()},
        "snr_hv_10keV": {k: round(float(v), 2) for k, v in out_hv.sem_image.snr_by_channel.items()},
    }
    (out_dir / "06_sram_m0_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Case 6 (SRAM BEOL M0 Non-Ideal 3D) DONE in {dt:.1f}s")
    return metrics


def check_all_geometries() -> None:
    """Fast 0-overlap verification for all reconstructed 3D semiconductor models across compact & G10e chambers."""
    cases = [
        ("Case 1 FinFET", FinFET3FinSpecimen(), 240.0, 520.0, False),
        ("Case 2 GAA Nanosheet", GAANanosheetCrossSectionSpecimen(), 260.0, 560.0, False),
        ("Case 3 FEOL HAR Contact", FEOLHARContactArraySpecimen(), 240.0, 520.0, False),
        ("Case 4 BEOL Cu Damascene", BEOLCuDamasceneLinesSpecimen(), 240.0, 520.0, False),
        ("Case 5 6T-SRAM MEOL (Post-MG)", SRAMMEOLSpecimen(), 120.0, 520.0, True),
        ("Case 6 6T-SRAM BEOL M0 (Legacy Box)", SRAMBEOLM0Specimen(), 120.0, 520.0, True),
        ("Case 6 6T-SRAM BEOL M0 (Non-Ideal 3D)", WideSRAMM0NonIdeal3DSpecimen(), 120.0, 520.0, True),
    ]
    for ch_model in ("compact", "g10e"):
        for label, spec, wd, r_ch, is_sram in cases:
            if is_sram:
                geo = build_sram_chamber_geometry(spec, chamber_model=ch_model)
                overlaps = geo.check_overlaps()
                if overlaps:
                    raise RuntimeError(f"[{ch_model}] {label} overlaps: {overlaps[:3]}")
            else:
                geo = build_compact_chamber(spec, wd_nm=wd, chamber_r_nm=r_ch, chamber_model=ch_model)
            print(f"[GEO OK][{ch_model}] {label}: {len(geo.get_all_nodes())} nodes, 0 overlaps")


def main() -> None:
    global _ACTIVE_BACKEND, _OVERRIDES
    parser = argparse.ArgumentParser(
        description="VSEM_EB_SS Literature SEM/EBI Benchmark Runner with SEMVision G10e-style Recipe Controls",
    )
    parser.add_argument(
        "--case",
        choices=["finfet", "gaa", "feol_har", "beol", "sram_meol", "sram_m0", "all", "check-geo"],
        required=True,
    )
    parser.add_argument("--out-root", type=Path, default=Path("."))
    parser.add_argument("--high-res", action="store_true", help="Higher pixel density grid")
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "cudasim"], default="auto")
    parser.add_argument(
        "--chamber-model",
        choices=["g10e", "compact"],
        default="g10e",
        help="3D physical SEM chamber assembly model (default: g10e = SEMVision G10e 33-node chamber)",
    )
    parser.add_argument(
        "--beam-current-pA",
        "--current-pA",
        dest="beam_current_pA",
        type=float,
        default=None,
        help="Override primary beam current I_beam in pA (e.g. 50.0, 100.0 on SEMVision G10e)",
    )
    rate_group = parser.add_mutually_exclusive_group()
    rate_group.add_argument(
        "--data-rate-mhz",
        "--datarate-mhz",
        dest="data_rate_MHz",
        type=float,
        default=None,
        help="Override pixel Data Rate in MHz (e.g. 10, 25, 50, 100 MHz => dwell = 1000 / rate ns)",
    )
    rate_group.add_argument(
        "--dwell-ns",
        dest="dwell_time_ns",
        type=float,
        default=None,
        help="Override pixel dwell time directly in ns (mutually exclusive with --data-rate-mhz)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Override frame integration / averaging count (e.g. 8, 16, 32, 64 frames on SEMVision G10e)",
    )
    parser.add_argument(
        "--dose-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to beam current across all modes (e.g. 8.0 => 8x more electrons/pixel)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Display LUT gamma (e.g. 0.85 lifts dark floor/trench contrast against bright edge bloom)",
    )
    parser.add_argument(
        "--vram-limit-gb",
        type=float,
        default=24.0,
        help="GPU VRAM ceiling in GB for automatic OOM-safe batch splitting (default 24.0 for NVIDIA L4)",
    )
    parser.add_argument(
        "--max-pe-per-batch",
        type=int,
        default=None,
        help="Optional explicit cap on primary electrons per GPU/CPU sub-batch",
    )
    args = parser.parse_args()

    if args.beam_current_pA is not None and args.beam_current_pA <= 0.0:
        parser.error("--beam-current-pA must be > 0")
    if args.data_rate_MHz is not None and args.data_rate_MHz <= 0.0:
        parser.error("--data-rate-mhz must be > 0")
    if args.dwell_time_ns is not None and args.dwell_time_ns <= 0.0:
        parser.error("--dwell-ns must be > 0")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be >= 1")
    if args.dose_scale <= 0.0:
        parser.error("--dose-scale must be > 0")
    if args.gamma <= 0.0:
        parser.error("--gamma must be > 0")
    if args.vram_limit_gb <= 0.0:
        parser.error("--vram-limit-gb must be > 0")
    if args.max_pe_per_batch is not None and args.max_pe_per_batch < 1:
        parser.error("--max-pe-per-batch must be >= 1")

    _ACTIVE_BACKEND = args.backend
    _OVERRIDES = RecipeOverrides(
        beam_current_pA=args.beam_current_pA,
        data_rate_MHz=args.data_rate_MHz,
        dwell_time_ns=args.dwell_time_ns,
        frames=args.frames,
        dose_scale=args.dose_scale,
        gamma=args.gamma,
        vram_limit_gb=args.vram_limit_gb,
        max_pe_per_batch=args.max_pe_per_batch,
        chamber_model=args.chamber_model,
    )
    _G10E_CASES.clear()
    if args.case == "check-geo":
        check_all_geometries()
        return

    dispatch = {
        "finfet": ("01_FinFET_FEOL_CDSEM", run_case1_finfet),
        "gaa": ("02_GAA_Nanosheet_CrossSection", run_case2_gaa),
        "feol_har": ("03_FEOL_HAR_Contact_EBI", run_case3_feol_har),
        "beol": ("04_BEOL_Cu_Damascene_Lines", run_case4_beol),
        "sram_meol": ("05_SRAM_MEOL_PostMG", run_case5_sram_meol),
        "sram_m0": ("06_SRAM_BEOL_M0_Stack", run_case6_sram_m0),
    }
    selected = list(dispatch.keys()) if args.case == "all" else [args.case]
    for key in selected:
        sub, fn = dispatch[key]
        out_dir = args.out_root / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        fn(out_dir, high_res=args.high_res)

    if _G10E_CASES:
        atlas_html = args.out_root / "SEMVision_G10e_Atlas_Viewer.html"
        build_g10e_viewer_html(atlas_html, cases=_G10E_CASES, default_tab="interact")
        proj_dir = args.out_root / "SEM_3D_Project_G10e"
        export_g10e_project_dir(proj_dir, cases=_G10E_CASES, default_tab="interact")
        print(f"\n[G10e Atlas] Exported combined 3D machine + simulation viewer -> {atlas_html}")
        print(f"[G10e Project] Exported upgraded SEM_3D_Project_G10e directory -> {proj_dir}")


if __name__ == "__main__":
    main()
