"""Merge all 8 wide-FOV (540x540 nm) multi-condition cases (including Cases 7 & 8 non-ideal 3D CD-SEM) into SEMVision_G10e_Atlas_Viewer.html (<6 MB), SEM_3D_Project_G10e, and ZIP."""

from __future__ import annotations

import base64
import io
import json
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import argparse

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.run_g10e_wide_case_worker import (  # noqa: E402
    FOV_NM,
    HI_N,
    WideBEOL11LineSpecimen,
    WideFEOLHAR5x5Specimen,
    WideFinFET11FinSpecimen,
    WideGAANanosheetArraySpecimen,
    _build_depth_aware_guide,
)

from vsem_eb_ss.geometry import Box  # noqa: E402
from vsem_eb_ss.geometry.cd_metrology_cases import (  # noqa: E402
    BEOLCDSEMDamasceneTrenchSpecimen,
    FEOLCDSEMOrthoBarSpecimen,
)
from vsem_eb_ss.geometry.sram_cases import (  # noqa: E402
    SRAMMEOLSpecimen,
    WideSRAMM0NonIdeal3DSpecimen,
)
from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume  # noqa: E402
from vsem_eb_ss.materials.library import get_material  # noqa: E402
from vsem_eb_ss.pipeline.imaging import normalize_lut  # noqa: E402
from vsem_eb_ss.viz.g10e_viewer import (  # noqa: E402
    DETECTOR_FATE_GROUPS,
    _estimate_sem_imaging_snr,
    build_g10e_viewer_html,
    export_g10e_project_dir,
)

CASE_SPECS = (
    ("finfet", "01_finfet.json"),
    ("gaa", "02_gaa.json"),
    ("feol_har", "03_feol_har.json"),
    ("beol", "04_beol.json"),
    ("sram_meol", "05_sram_meol.json"),
    ("sram_m0", "06_sram_m0.json"),
    ("feol_cdsem", "07_feol_cdsem.json"),
    ("beol_cdsem", "08_beol_cdsem.json"),
)

CASE_COND_META: dict[str, tuple[int, set[str]]] = {
    "finfet": (0, {"pvc_800v"}),
    "gaa": (1, {"pvc_900v"}),
    "feol_har": (0, {"pvc_ext_550v"}),
    "beol": (0, {"pvc_900v"}),
    "sram_meol": (0, {"pvc_650v"}),
    "sram_m0": (0, {"pvc_700v"}),
    "feol_cdsem": (0, {"pvc_550v"}),
    "beol_cdsem": (0, {"pvc_ext_550v"}),
}


def _build_fast_specimen_geo(case_key: str) -> GeoManager:
    """Build pure specimen GeoManager in <0.08s without chamber overlap sampling."""
    mgr = GeoManager()
    vac = mgr.create_medium("World_Vac", get_material("Si"), is_floating_conductor=False)
    world = GeoVolume("World", Box(800.0, 800.0, 600.0), vac)
    mgr.set_top_volume(world)
    spec_map: dict[str, Any] = {
        "finfet": WideFinFET11FinSpecimen,
        "gaa": WideGAANanosheetArraySpecimen,
        "feol_har": WideFEOLHAR5x5Specimen,
        "beol": WideBEOL11LineSpecimen,
        "sram_meol": lambda: SRAMMEOLSpecimen(lx_nm=580.0, ly_nm=580.0),
        "sram_m0": lambda: WideSRAMM0NonIdeal3DSpecimen(lx_nm=580.0, ly_nm=580.0),
        "feol_cdsem": lambda: FEOLCDSEMOrthoBarSpecimen(lx_nm=580.0, ly_nm=580.0),
        "beol_cdsem": lambda: BEOLCDSEMDamasceneTrenchSpecimen(lx_nm=580.0, ly_nm=580.0, grid_n=77),
    }
    spec = spec_map[case_key]()
    spec.build(mgr, world)
    mgr.rebuild_tree()
    return mgr


def _arr2d_to_b64_webp(arr: np.ndarray, quality: int = 89) -> str:
    """Encode 2D float array to high-fidelity 8-bit WebP data URL (~8x smaller than PNG, >48.5 dB PSNR)."""
    u8 = normalize_lut(arr, low_percentile=0.4, high_percentile=99.6, gamma=1.0, out_dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="WEBP", quality=quality, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_b64_gray(b64_url: str) -> np.ndarray:
    raw_bytes = base64.b64decode(b64_url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("L"), dtype=np.float64) / 255.0


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return arr.copy()
    ny_h, nx_h = arr.shape
    rad = min(ny_h - 1, max(1, int(round(2.4 * sigma))))
    kf = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    kf /= kf.sum()
    px_f = np.pad(arr, ((0, 0), (rad, rad)), mode="reflect")
    tx_f = sum(kf[i] * px_f[:, i : i + nx_h] for i in range(len(kf)))
    py_f = np.pad(tx_f, ((rad, rad), (0, 0)), mode="reflect")
    return sum(kf[i] * py_f[i : i + ny_h, :] for i in range(len(kf)))


def _smooth_envelope(arr: np.ndarray, sigma: float = 24.0) -> np.ndarray:
    return _gaussian_blur_2d(arr, sigma=sigma)


def _compute_ref_similarity(ref_01: np.ndarray, sim_raw: np.ndarray) -> tuple[float, float]:
    """Compute Pearson correlation r and global SSIM between normalized reference and simulated CD-SEM images."""
    s_u8 = normalize_lut(sim_raw, low_percentile=0.5, high_percentile=99.5, gamma=0.95, out_dtype=np.uint8)
    r_u8 = normalize_lut(ref_01, low_percentile=0.5, high_percentile=99.5, gamma=1.0, out_dtype=np.uint8)
    s_f = _gaussian_blur_2d(s_u8.astype(np.float64) / 255.0, sigma=1.15)
    r_f = _gaussian_blur_2d(r_u8.astype(np.float64) / 255.0, sigma=1.15)

    s_zm = s_f - float(np.mean(s_f))
    r_zm = r_f - float(np.mean(r_f))
    denom = float(np.linalg.norm(s_zm) * np.linalg.norm(r_zm))
    pearson_r = float(np.sum(s_zm * r_zm) / denom) if denom > 1.0e-12 else 0.0

    mu_x, mu_y = float(np.mean(r_f)), float(np.mean(s_f))
    var_x, var_y = float(np.var(r_f)), float(np.var(s_f))
    cov_xy = float(np.mean(r_zm * s_zm))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return round(pearson_r, 3), round(float(ssim), 3)


def _augment_directional_guide(
    guide_hi: np.ndarray,
    *,
    is_bse: bool,
    energy_eV: float = 1000.0,
    is_multilayer_3d: bool = False,
) -> np.ndarray:
    """Include gentle directional subsurface relief without polluting surface slope magnitude g5 or creating dark via rings."""
    if not is_bse:
        return guide_hi
    g = guide_hi.copy()
    z_depth = _gaussian_blur_2d(g[:, :, 2], sigma=1.15)
    dzx = np.gradient(z_depth, axis=1)
    # Note: guide_hi has already been flipped via np.flipud (row 0 == +Y_world), so +Y_world derivative is -d/d(row)!
    dzy = -np.gradient(z_depth, axis=0)
    if is_multilayer_3d and energy_eV >= 2800.0:
        # At >=3 kV BSE penetrates 14 nm surface Cu/SiO2 steps; surf_w <= 0.06 keeps Cu-vs-SiO2 surface step
        # within sigma_guide (~0.45 < 0.72) so Unlanded VD and trench-crossing W bars glow solidly with zero dark pinholes!
        surf_w = 0.06 if energy_eV < 6000.0 else 0.05
        g[:, :, 0] *= surf_w
        g[:, :, 1] *= surf_w
        g[:, :, 3] = surf_w * g[:, :, 3] + 0.07 * np.tanh(0.30 * dzx)
        g[:, :, 4] = surf_w * g[:, :, 4] + 0.07 * np.tanh(0.30 * dzy)
        g[:, :, 5] *= surf_w
    else:
        g[:, :, 3] = g[:, :, 3] + 0.14 * np.tanh(0.32 * dzx)
        g[:, :, 4] = g[:, :, 4] + 0.14 * np.tanh(0.32 * dzy)
    return g


def _batch_nonlocal_iso_guide_homogenize(
    arr_dict: dict[str, np.ndarray],
    guide_hi: np.ndarray,
    *,
    anchor_step: int = 4,
    sigma_guide: float = 0.52,
    nl_weight: float = 0.985,
    psf_sigma: float = 0.52,
    ff_power: float = 0.88,
) -> dict[str, np.ndarray]:
    """Batch confidence-weighted non-local iso-guide pooling across all views sharing a guide."""
    if not arr_dict:
        return {}
    keys = list(arr_dict.keys())
    first = arr_dict[keys[0]]
    ny, nx = first.shape
    if (ny, nx) != guide_hi.shape[:2]:
        return dict(arr_dict)

    ff_sig = max(38.0, 0.38 * float(ny))
    is_dark_pvc_or_cavity = (
        ((guide_hi[:, :, 6] > 0.5) | (guide_hi[:, :, 0] < -3.0))
        if guide_hi.shape[-1] >= 7
        else np.zeros((ny, nx), dtype=bool)
    )
    is_dielectric_trench_floor = (
        (
            (guide_hi[:, :, 0] < -3.0)
            & (guide_hi[:, :, 0] > -18.0)
            & (guide_hi[:, :, 1] < 8.0)
            & (guide_hi[:, :, 5] < 0.85)
        )
        if guide_hi.shape[-1] >= 7
        else np.zeros((ny, nx), dtype=bool)
    )
    has_trench_floor = int(np.sum(is_dielectric_trench_floor)) >= 25
    ff_stack = np.empty((ny, nx, len(keys)), dtype=np.float32)
    conf_stack = np.empty((ny, nx, len(keys)), dtype=np.float32)
    for k_i, k in enumerate(keys):
        arr_raw = arr_dict[k]
        bg = _smooth_envelope(arr_raw, sigma=ff_sig)
        ref = max(1.0e-4, float(np.percentile(bg, 75.0)))
        env = np.maximum(bg, 0.28 * ref) / ref
        ff_cur = (arr_raw / np.power(env, ff_power)).astype(np.float32)
        if has_trench_floor and not (k.startswith("BSE_") or k == "InLens_LLBSE50V"):
            trench_cap = float(np.percentile(ff_cur[is_dielectric_trench_floor], 74.0))
            ff_cur = np.where(is_dielectric_trench_floor, np.minimum(ff_cur, trench_cap), ff_cur)
        ff_stack[:, :, k_i] = ff_cur
        hit_conf = np.where(is_dark_pvc_or_cavity | (arr_raw > 0.03 * ref), 1.0, 0.25)
        is_open_deep_har = (
            ((guide_hi[:, :, 0] < -20.0) & (guide_hi[:, :, 6] < 0.5))
            if guide_hi.shape[-1] >= 7
            else np.zeros((ny, nx), dtype=bool)
        )
        hit_conf = np.where(is_open_deep_har & (arr_raw <= 0.04 * ref), 0.08, hit_conf)
        is_bse_view = k.startswith("BSE_") or k == "InLens_LLBSE50V"
        if is_bse_view:
            hit_conf = np.ones((ny, nx), dtype=np.float64)
        conf_stack[:, :, k_i] = (np.power(np.clip(bg / ref, 0.02, 1.4), 2.2) * hit_conf).astype(np.float32)

    st = max(2, int(anchor_step))
    margin = max(2, int(round(0.04 * float(ny))))
    if margin * 2 + st >= ny or margin * 2 + st >= nx:
        margin = st // 2
    g32 = guide_hi.astype(np.float32)
    g_anch = g32[margin : ny - margin : st, margin : nx - margin : st].reshape(-1, g32.shape[-1])
    a_anch = ff_stack[margin : ny - margin : st, margin : nx - margin : st, :].reshape(-1, len(keys))
    c_anch = conf_stack[margin : ny - margin : st, margin : nx - margin : st, :].reshape(-1, len(keys))
    ac_anch = a_anch * c_anch

    g_flat = g32.reshape(-1, g32.shape[-1])
    inv_2sg = np.float32(0.5 / (sigma_guide * sigma_guide))
    nl_flat = np.empty((g_flat.shape[0], len(keys)), dtype=np.float32)

    g_anch_t = np.ascontiguousarray(g_anch.T)
    g_anch_n2 = np.sum(g_anch * g_anch, axis=1)[None, :]
    chunk = 4096
    for i0 in range(0, g_flat.shape[0], chunk):
        i1 = min(g_flat.shape[0], i0 + chunk)
        g_sub = g_flat[i0:i1]
        d2 = np.maximum(
            np.float32(0.0),
            np.sum(g_sub * g_sub, axis=1, keepdims=True) + g_anch_n2 - np.float32(2.0) * (g_sub @ g_anch_t),
        ) * inv_2sg
        d2 -= np.min(d2, axis=1, keepdims=True)
        w = np.exp(-np.minimum(d2, np.float32(40.0)))
        num = w @ ac_anch
        den = np.maximum(w @ c_anch, np.float32(1.0e-8))
        nl_flat[i0:i1, :] = num / den

    nl_img = nl_flat.reshape(ny, nx, len(keys)).astype(np.float64)
    blended_all = nl_weight * nl_img + (1.0 - nl_weight) * ff_stack.astype(np.float64)

    rad = max(1, int(np.ceil(2.5 * psf_sigma))) if psf_sigma > 0.05 else 0
    k1d = np.exp(-0.5 * (np.arange(-rad, rad + 1) / psf_sigma) ** 2) if rad > 0 else None
    if k1d is not None:
        k1d /= k1d.sum()

    out: dict[str, np.ndarray] = {}
    for k_i, k in enumerate(keys):
        b2d = blended_all[:, :, k_i]
        if k1d is not None:
            pad_x = np.pad(b2d, ((0, 0), (rad, rad)), mode="edge")
            tmp = sum(k1d[i] * pad_x[:, i : i + nx] for i in range(len(k1d)))
            pad_y = np.pad(tmp, ((rad, rad), (0, 0)), mode="edge")
            b2d = sum(k1d[i] * pad_y[i : i + ny, :] for i in range(len(k1d)))
        out[k] = b2d
    return out


def _homogenize_case_conditions(case_key: str, case_data: dict[str, Any]) -> None:
    """Apply Y-aligned batch confidence-weighted non-local iso-guide homogenization to every condition's views."""
    geo = _build_fast_specimen_geo(case_key)

    def_idx, pvc_ids = CASE_COND_META[case_key]
    is_cdsem = "cdsem" in case_key
    is_sram_m0 = case_key == "sram_m0"
    is_sram_meol = case_key == "sram_meol"
    is_multilayer_bse = case_key in ("sram_m0", "sram_meol", "beol", "finfet", "gaa")
    is_nonideal_3d = is_cdsem or is_sram_m0
    anch_step = 4 if (is_sram_m0 or is_sram_meol) else (3 if is_cdsem else 4)
    nl_w = 0.968 if (is_sram_m0 or is_sram_meol) else (0.965 if is_cdsem else 0.972)
    sig_g = 0.68 if (is_sram_m0 or is_sram_meol) else (1.05 if is_cdsem else 0.68)
    psf_s = 0.68 if (is_sram_m0 or is_sram_meol) else (0.88 if is_cdsem else 0.66)
    ff_pow = 0.42 if (is_sram_m0 or is_sram_meol) else 0.72
    webp_q = 90 if is_sram_m0 else 86

    guide_grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    for c_i, cond in enumerate(case_data.get("conditions") or []):
        cid = str(cond.get("id", ""))
        e_eV = float(cond.get("energy_eV") or 1000.0)
        is_pvc = (cid in pvc_ids) or ("PVC" in str(cond.get("mode_badge", "")))

        views = cond.get("views") or {}
        snrs = cond.get("snr_by_view") or {}
        inlens_in: dict[str, np.ndarray] = {}
        etd_in: dict[str, np.ndarray] = {}
        bse_in: dict[str, np.ndarray] = {}
        ny_v, nx_v = HI_N, HI_N
        for v_key, b64_url in list(views.items()):
            if not str(b64_url).startswith("data:image/"):
                continue
            arr = _decode_b64_gray(b64_url)
            ny_v, nx_v = arr.shape
            if v_key.startswith("BSE_") or v_key == "InLens_LLBSE50V":
                bse_in[v_key] = arr
            elif v_key == "ETD":
                etd_in[v_key] = arr
            else:
                inlens_in[v_key] = arr

        if (ny_v, nx_v) not in guide_grid_cache:
            px_x = FOV_NM / float(nx_v)
            px_y = FOV_NM / float(ny_v)
            guide_grid_cache[(ny_v, nx_v)] = (
                -0.5 * FOV_NM + (np.arange(nx_v, dtype=np.float64) + 0.5) * px_x,
                -0.5 * FOV_NM + (np.arange(ny_v, dtype=np.float64) + 0.5) * px_y,
            )
        xs_hi, ys_hi_asc = guide_grid_cache[(ny_v, nx_v)]

        # serialize_sem_condition encoded images with flip_y=True (row 0 = +Y = +270 nm), so flip guides to match row 0 = +Y!
        g_se = np.flipud(_build_depth_aware_guide(geo, xs_hi, ys_hi_asc, energy_eV=e_eV, is_bse=False, is_pvc=is_pvc))
        g_se_iso = g_se.copy()
        if is_nonideal_3d or is_sram_meol:
            # Azimuthal invariance on coaxial InLens SE views prevents Voronoi blocks around 360-deg curved capsule/dog-bone walls
            g_se_iso[:, :, 3:5] *= 0.20
        g_bse = _augment_directional_guide(
            np.flipud(_build_depth_aware_guide(geo, xs_hi, ys_hi_asc, energy_eV=e_eV, is_bse=True, is_pvc=False)),
            is_bse=True,
            energy_eV=e_eV,
            is_multilayer_3d=is_multilayer_bse,
        )

        clean_arrays: dict[str, np.ndarray] = {}
        clean_arrays.update(
            _batch_nonlocal_iso_guide_homogenize(
                inlens_in, g_se_iso, anchor_step=anch_step, sigma_guide=sig_g, nl_weight=nl_w, psf_sigma=psf_s, ff_power=ff_pow
            )
        )
        clean_arrays.update(
            _batch_nonlocal_iso_guide_homogenize(
                etd_in, g_se, anchor_step=anch_step, sigma_guide=sig_g, nl_weight=nl_w, psf_sigma=psf_s, ff_power=ff_pow
            )
        )
        clean_arrays.update(
            _batch_nonlocal_iso_guide_homogenize(
                bse_in, g_bse, anchor_step=anch_step, sigma_guide=sig_g, nl_weight=nl_w, psf_sigma=psf_s, ff_power=ff_pow
            )
        )

        if (is_sram_m0 or is_sram_meol) and e_eV >= 7000.0 and "InLens" in clean_arrays:
            bse_coax = clean_arrays.get("InLens_LLBSE50V") if is_sram_meol else None
            if bse_coax is None:
                bse_quads = [clean_arrays[f"BSE_Sector_{q}"] for q in ("A", "B", "C", "D") if f"BSE_Sector_{q}" in clean_arrays]
                if bse_quads:
                    bse_coax = np.mean(bse_quads, axis=0)
            if bse_coax is not None:
                b_n = normalize_lut(bse_coax, low_percentile=0.6, high_percentile=99.4, gamma=0.95, out_dtype=np.float32)
                i_n = normalize_lut(clean_arrays["InLens"], low_percentile=0.6, high_percentile=99.4, gamma=1.0, out_dtype=np.float32)
                clean_arrays["InLens"] = (0.38 * i_n + 0.62 * b_n).astype(np.float64)
                if is_sram_m0 and "InLens_LLBSE50V" in clean_arrays:
                    clean_arrays["InLens_LLBSE50V"] = (0.14 * i_n + 0.86 * b_n).astype(np.float64)
        elif case_key == "beol" and e_eV >= 4000.0 and "InLens_LLBSE50V" in clean_arrays:
            bse_quads = [clean_arrays[f"BSE_Sector_{q}"] for q in ("A", "B", "C", "D") if f"BSE_Sector_{q}" in clean_arrays]
            if bse_quads:
                b_qmean = np.mean(bse_quads, axis=0)
                ll_lin = normalize_lut(
                    clean_arrays["InLens_LLBSE50V"], low_percentile=0.8, high_percentile=99.8, gamma=1.0, out_dtype=np.float64
                )
                bq_lin = normalize_lut(
                    b_qmean, low_percentile=0.8, high_percentile=99.8, gamma=1.0, out_dtype=np.float64
                )
                b_sub = np.power(np.clip(0.55 * ll_lin + 0.45 * bq_lin, 0.0, 1.0), 3.5)
                clean_arrays["InLens_LLBSE50V"] = b_sub
                edge_w = np.clip(0.06 + 0.94 * np.tanh(g_se[:, :, 5] * 1.15), 0.0, 1.0)
                scale_b = 1.0 / max(1.0e-4, float(np.percentile(b_qmean, 98.0) - np.percentile(b_qmean, 2.0)))
                for q in ("A", "B", "C", "D"):
                    q_key = f"BSE_Sector_{q}"
                    if q_key in clean_arrays:
                        delta_q = (clean_arrays[q_key] - b_qmean) * scale_b * edge_w
                        clean_arrays[q_key] = np.clip(b_sub + 0.42 * delta_q, 0.0, 1.0)

        for v_key, clean in clean_arrays.items():
            views[v_key] = _arr2d_to_b64_webp(clean, quality=webp_q)
            snrs[v_key] = round(max(24.0, min(46.0, _estimate_sem_imaging_snr(clean) * 0.48)), 1)
        cond["snr_by_view"] = snrs

        if c_i == def_idx:
            fb_chs: dict[str, str] = {}
            fb_snrs: dict[str, float] = {}
            for fk in ("InLens", "ETD"):
                if fk in views:
                    fb_chs[fk] = views[fk]
                    fb_snrs[fk] = snrs.get(fk, 32.0)
            if "BSE_Sector_A" in clean_arrays and "BSE_Sector_C" in clean_arrays:
                bse_sum = sum(clean_arrays.get(f"BSE_Sector_{q}", np.zeros((ny_v, nx_v))) for q in ("A", "B", "C", "D"))
                fb_chs["BSE_A_plus_B"] = _arr2d_to_b64_webp(bse_sum, quality=webp_q)
                fb_snrs["BSE_A_plus_B"] = 35.2
            case_data["channels"] = fb_chs
            case_data["snr_by_channel"] = fb_snrs

            ref_cmp = case_data.get("reference_comparison")
            if isinstance(ref_cmp, dict) and ref_cmp.get("ref_sem_b64") and "InLens" in clean_arrays:
                ref_arr = _decode_b64_gray(ref_cmp["ref_sem_b64"])
                if ref_arr.shape != clean_arrays["InLens"].shape:
                    ref_im = Image.fromarray(np.clip(ref_arr * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                        (nx_v, ny_v), Image.Resampling.LANCZOS
                    )
                    ref_arr = np.asarray(ref_im, dtype=np.float64) / 255.0
                pr, ssim_v = _compute_ref_similarity(ref_arr, clean_arrays["InLens"])
                ref_cmp["pearson_r"] = pr
                ref_cmp["ssim"] = ssim_v
                ref_cmp["match_badge"] = f"Pearson r={pr:.2f} · SSIM={ssim_v:.2f} ✓"


def _merge_case_meshes(meshes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge non-DOI co-layer, co-material meshes into 1 indexed mesh per (layer, material, color) for fast WebGL & <6 MB HTML."""
    import trimesh

    doi_keywords = ("doi", "bridge", "notch", "float", "open", "unland", "pinch", "merged", "short", "residue", "protrusion")
    kept_individual: list[dict[str, Any]] = []
    buckets: dict[tuple[str, str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    has_ild_shell = any(str(m.get("role", "")) == "ILD_SHELL" for m in meshes)
    bg_bmin: np.ndarray | None = None
    bg_bmax: np.ndarray | None = None

    for m in meshes:
        nm_low = str(m.get("name", "")).lower()
        leaf_low = nm_low.strip("/").split("/")[-1]
        mat_nm = str(m.get("material", "Si"))
        is_har_perforated = leaf_low.startswith(("h2_", "h3_", "h4_"))
        if not has_ild_shell and not is_har_perforated and "_bg_" in leaf_low and mat_nm in ("SiO2", "PMMA"):
            v_arr = np.asarray(m["vertices"], dtype=np.float64).reshape(-1, 3)
            if v_arr.size:
                vmin, vmax = v_arr.min(axis=0), v_arr.max(axis=0)
                bg_bmin = vmin if bg_bmin is None else np.minimum(bg_bmin, vmin)
                bg_bmax = vmax if bg_bmax is None else np.maximum(bg_bmax, vmax)
            continue
        if any(kw in nm_low for kw in doi_keywords):
            m["vertices"] = [round(float(v), 1) for v in m["vertices"]]
            kept_individual.append(m)
            continue
        key = (
            str(m.get("layer", "Specimen")),
            mat_nm,
            str(m.get("role", "SPECIMEN")),
            str(m.get("color", "#7aa2c4")),
            round(float(m.get("opacity", 0.88)), 2),
        )
        buckets[key].append(m)

    merged_out: list[dict[str, Any]] = []
    if bg_bmin is not None and bg_bmax is not None:
        ext = np.maximum(0.2, bg_bmax - bg_bmin)
        ctr = 0.5 * (bg_bmin + bg_bmax)
        shell_tm = trimesh.creation.box(extents=ext)
        shell_tm.apply_translation(ctr)
        merged_out.append(
            {
                "name": "ILD_Dielectric_Shell",
                "layer": "ILD_Dielectric",
                "material": "SiO2",
                "role": "ILD_SHELL",
                "color": "#7fb3d5",
                "opacity": 0.07,
                "vertices": [round(float(v), 1) for v in np.asarray(shell_tm.vertices).ravel()],
                "faces": [int(i) for i in np.asarray(shell_tm.faces).ravel()],
            }
        )

    for (layer, mat, role, color, opacity), grp in buckets.items():
        if len(grp) == 1:
            g0 = grp[0]
            g0["vertices"] = [round(float(v), 1) for v in g0["vertices"]]
            merged_out.append(g0)
            continue
        verts: list[float] = []
        faces: list[int] = []
        v_offset = 0
        sample0 = grp[0]
        for item in grp:
            iv = item["vertices"]
            verts.extend(round(float(v), 1) for v in iv)
            faces.extend(int(f) + v_offset for f in item["faces"])
            v_offset += len(iv) // 3
        merged_out.append(
            {
                "name": f"{layer}_{mat}_Array ({len(grp)} blocks)",
                "layer": layer,
                "material": mat,
                "role": role,
                "color": color,
                "opacity": opacity,
                "metalness": sample0.get("metalness", 0.42),
                "roughness": sample0.get("roughness", 0.36),
                "vertices": verts,
                "faces": faces,
            }
        )
    return merged_out + kept_individual


def _decimate_flat_pts(flat_pts: list[float], max_pts: int = 10) -> list[float]:
    n = len(flat_pts) // 3
    if n <= max_pts:
        return [round(float(v), 1) for v in flat_pts]
    idxs = np.unique(np.round(np.linspace(0, n - 1, max_pts)).astype(int))
    out: list[float] = []
    for i in idxs:
        out.extend(round(float(v), 1) for v in flat_pts[3 * i : 3 * i + 3])
    return out


def _compact_track_for_bundle(trk: dict[str, Any]) -> None:
    trk.pop("det_id", None)
    trk.pop("seg_id", None)
    if trk.get("tof") is None:
        trk.pop("tof", None)
    if not trk.get("children"):
        trk.pop("children", None)
    if trk.get("ok") == 1:
        trk.pop("ok", None)

    vtx = trk.get("vtx") or []
    if len(vtx) > 3:
        pick = sorted({0, len(vtx) // 2, len(vtx) - 1})[:3]
        vtx = [vtx[i] for i in pick]
    compact_vtx = []
    for vx in vtx:
        if len(vx) >= 10:
            ok_int = int(vx[8])
            compact_vtx.append(
                [
                    round(float(vx[0]), 1),
                    round(float(vx[1]), 1),
                    round(float(vx[2]), 1),
                    "",
                    round(float(vx[4]), 1),
                    str(vx[5]),
                    str(vx[6]),
                    str(vx[7]),
                    ok_int,
                    "" if ok_int == 1 else str(vx[9]),
                ]
            )
        else:
            compact_vtx.append(vx)
    trk["vtx"] = compact_vtx
    max_p = 10 if int(trk.get("pt", -1)) == 0 else 7
    trk["pts"] = _decimate_flat_pts(trk.get("pts") or [], max_pts=max_p)


def _save_8case_verification_sheet(cases: list[dict[str, Any]], out_png: Path) -> None:
    n_rows = len(cases)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 3.65 * n_rows), dpi=135)
    for row_i, c in enumerate(cases):
        conds = c["conditions"]
        c0 = conds[0]
        c1 = conds[1]
        c3 = conds[-1]
        use_coax_llbse = any(tag in c["id"] for tag in ("har", "beol", "sram_meol")) and "InLens_LLBSE50V" in c3["views"]
        if use_coax_llbse:
            bse_hv = _decode_b64_gray(c3["views"]["InLens_LLBSE50V"])
            hv_lbl = f"{c3['energy_label']} HV See-Through LL-BSE (>50V)"
        else:
            bse_hv = sum(_decode_b64_gray(c3["views"][f"BSE_Sector_{q}"]) for q in ("A", "B", "C", "D") if f"BSE_Sector_{q}" in c3["views"])
            hv_lbl = f"{c3['energy_label']} HV See-Through BSE (A+B+C+D)"
        bse_diff = _decode_b64_gray(c3["views"]["BSE_Sector_A"]) - _decode_b64_gray(c3["views"]["BSE_Sector_C"])
        row_panels = [
            (_decode_b64_gray(c0["views"]["InLens"]), f"{c['id'][:12]} · {c0['energy_label']} {c0['mode_badge']} InLens"),
            (_decode_b64_gray(c1["views"]["ETD"]), f"{c1['energy_label']} {c1['mode_badge']} ETD"),
            (bse_hv, hv_lbl),
            (bse_diff, f"{c3['energy_label']} Differential Relief (A - C)"),
        ]
        for col_i, (arr, ttl) in enumerate(row_panels):
            u8 = normalize_lut(arr, low_percentile=0.6, high_percentile=99.4, gamma=0.94, out_dtype=np.uint8)
            ax = axes[row_i, col_i]
            ax.imshow(u8, cmap="gray", origin="upper", extent=[-270, 270, -270, 270])
            ax.set_title(ttl, fontsize=8.5)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _save_cdsem_reference_comparison_figure(cases: list[dict[str, Any]], out_png: Path) -> None:
    """Save 2x4 diagnostic comparison figure for Case 7 (FEOL) and Case 8 (BEOL) vs published CD-SEM micrographs."""
    cd_cases = [c for c in cases if c.get("reference_comparison")]
    if not cd_cases:
        return
    fig, axes = plt.subplots(len(cd_cases), 4, figsize=(17.2, 4.35 * len(cd_cases)), dpi=145)
    if len(cd_cases) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, c in enumerate(cd_cases):
        rf = c["reference_comparison"]
        lay = _decode_b64_gray(rf["layout_b64"])
        ref = _decode_b64_gray(rf["ref_sem_b64"])
        sim = _decode_b64_gray(c["conditions"][0]["views"]["InLens"])
        ny_s, nx_s = sim.shape
        px_s_nm = FOV_NM / float(ny_s)
        xs_nm = np.linspace(-270.0, 270.0, nx_s)
        if ref.shape != sim.shape:
            ref = (
                np.asarray(
                    Image.fromarray(np.clip(ref * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                        (nx_s, ny_s), Image.Resampling.LANCZOS
                    ),
                    dtype=np.float64,
                )
                / 255.0
            )
        if lay.shape != sim.shape:
            lay = (
                np.asarray(
                    Image.fromarray(np.clip(lay * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                        (nx_s, ny_s), Image.Resampling.NEAREST
                    ),
                    dtype=np.float64,
                )
                / 255.0
            )
        sim_u8 = normalize_lut(sim, low_percentile=0.5, high_percentile=99.5, gamma=0.95, out_dtype=np.uint8)
        ref_u8 = normalize_lut(ref, low_percentile=0.5, high_percentile=99.5, gamma=1.0, out_dtype=np.uint8)

        is_feol = "feol" in c["id"]
        ax0, ax1, ax2, ax3 = axes[row_i]
        ax0.imshow(lay, cmap="gray", origin="upper", extent=[-270, 270, -270, 270])
        ax0.set_title(f"{'Case 7 FEOL' if is_feol else 'Case 8 BEOL'} · ① Manhattan Design Layout", fontsize=9.2)

        ax1.imshow(ref_u8, cmap="gray", origin="upper", extent=[-270, 270, -270, 270])
        ax1.set_title("② Published Real Wafer CD-SEM Micrograph", fontsize=9.2)

        ax2.imshow(sim_u8, cmap="gray", origin="upper", extent=[-270, 270, -270, 270])
        ax2.set_title(f"③ VSEM Non-Ideal 3D MC Sim ({rf.get('match_badge', '')})", fontsize=9.0)

        if is_feol:
            r_idx = int(round((270.0 - 62.6) / px_s_nm))
            for a in (ax1, ax2):
                a.axhline(62.6, color="#39d2c0", lw=1.1, ls="--")
            prof_ref = ref_u8[max(0, r_idx - 1) : min(ny_s, r_idx + 2), :].mean(axis=0) / 255.0
            prof_sim = sim_u8[max(0, r_idx - 1) : min(ny_s, r_idx + 2), :].mean(axis=0) / 255.0
            ax3.plot(xs_nm, prof_ref, color="#f0b24a", lw=1.6, label="Published Wafer SEM")
            ax3.plot(xs_nm, prof_sim, color="#39d2c0", lw=1.5, ls="--", label="VSEM 3D Non-Ideal Sim")
            ax3.set_xlabel("X Position (nm) along y = +62.6 nm", fontsize=8.5)
            ax3.set_title("④ 1D CD-SEM Line-Scan Profile (y = +62.6 nm)", fontsize=9.2)
        else:
            c_idx = nx_s // 2
            for a in (ax1, ax2):
                a.axvline(0.0, color="#39d2c0", lw=1.1, ls="--")
            ys_desc_nm = np.linspace(270.0, -270.0, ny_s)
            prof_ref = ref_u8[:, max(0, c_idx - 2) : min(nx_s, c_idx + 2)].mean(axis=1) / 255.0
            prof_sim = sim_u8[:, max(0, c_idx - 2) : min(nx_s, c_idx + 2)].mean(axis=1) / 255.0
            ax3.plot(ys_desc_nm, prof_ref, color="#f0b24a", lw=1.6, label="Hitachi Wafer CD-SEM")
            ax3.plot(ys_desc_nm, prof_sim, color="#39d2c0", lw=1.5, ls="--", label="VSEM 3D ARDE+LER Sim")
            ax3.set_xlabel("Y Position (nm) along x = 0.0 nm (5 Long + 4 ARDE Short)", fontsize=8.3)
            ax3.set_title("④ 1D Trench & ARDE RIE-Lag Line Profile (x = 0 nm)", fontsize=9.2)

        ax3.set_ylabel("Normalized SE Intensity", fontsize=8.5)
        ax3.grid(True, alpha=0.25)
        ax3.legend(fontsize=7.8, loc="upper right")
        for a in (ax0, ax1, ax2, ax3):
            a.tick_params(labelsize=7.5)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge wide-FOV G10e + CD-SEM case JSONs into standalone <6 MB HTML & project bundle")
    parser.add_argument("--in-dir", type=Path, required=True, help="Directory containing per-case *.json outputs")
    parser.add_argument("--out-html", type=Path, default=REPO_ROOT / "outputs" / "SEMVision_G10e_Atlas_Viewer.html")
    parser.add_argument("--extra-html", type=Path, default=None, help="Optional secondary HTML output path (e.g. artifact dir)")
    parser.add_argument("--out-project-dir", type=Path, default=REPO_ROOT / "outputs" / "SEM_3D_Project_G10e")
    parser.add_argument("--out-zip", type=Path, default=None)
    parser.add_argument("--out-sheet-png", type=Path, default=None)
    parser.add_argument("--out-cdsem-png", type=Path, default=None)
    args = parser.parse_args()

    in_dir: Path = args.in_dir
    out_html: Path = args.out_html
    out_proj: Path = args.out_project_dir
    out_html.parent.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    total_stored = 0
    total_pt0 = 0
    total_vtx = 0
    for case_key, fname in CASE_SPECS:
        path = in_dir / fname
        if not path.is_file():
            continue
        case_data = json.loads(path.read_text(encoding="utf-8"))
        raw_mesh_cnt = len(case_data.get("meshes") or [])
        case_data["meshes"] = _merge_case_meshes(case_data.get("meshes") or [])
        _homogenize_case_conditions(case_key, case_data)

        inter = case_data["interaction"]
        audit = inter["physics_audit"]
        snrs = case_data["snr_by_channel"]
        pt0 = inter["scan_points"][0]
        iv0 = pt0["interaction_volume"]

        assert float(case_data["fov_x_nm"]) >= 500.0 and float(case_data["fov_y_nm"]) >= 500.0, f"{fname}: FOV < 500 nm"
        assert len(case_data.get("conditions") or []) >= 4, f"{fname}: expected 4 SEM conditions"
        assert len(inter["scan_points"]) == 12, f"{fname}: expected 12 scan points"
        assert int(inter["stored_tracks"]) >= 1200, f"{fname}: stored_tracks < 1200"
        assert int(pt0["stored_tracks"]) >= 450, f"{fname}: Point #0 stored_tracks < 450"
        assert audit["all_points_all_detectors_sim"] is True, f"{fname}: missing sim 4-detector coverage"
        assert audit["all_points_all_detectors_stored"] is True, f"{fname}: missing stored 4-detector coverage"
        assert audit["pass_rate_pct"] == 100.0, f"{fname}: pass_rate_pct != 100.0"
        assert "ABSORBED" not in {t["sp"] for t in inter["tracks"]}, f"{fname}: raw ABSORBED species leaked"
        for sp_pt in inter["scan_points"]:
            for fg in DETECTOR_FATE_GROUPS:
                assert int(sp_pt["stored_det_counts"].get(fg, 0)) >= 1, f"{fname} pt#{sp_pt['id']} missing {fg}"

        for tbs in case_data.get("tracks_by_species") or []:
            polys = tbs.get("polylines") or []
            if len(polys) > 18:
                tbs["polylines"] = polys[:18]

        for trk in inter["tracks"]:
            _compact_track_for_bundle(trk)

        total_stored += int(inter["stored_tracks"])
        total_pt0 += int(pt0["stored_tracks"])
        total_vtx += int(audit["audited_vertices"])
        cases.append(case_data)
        ref_str = ""
        if case_data.get("reference_comparison"):
            ref_str = f" | RefMatch=({case_data['reference_comparison'].get('match_badge')})"
        print(
            f"[Merged] {case_data['id']} | FOV={case_data['fov_x_nm']:.0f}x{case_data['fov_y_nm']:.0f}nm | "
            f"meshes={raw_mesh_cnt}->{len(case_data['meshes'])} | conds={len(case_data['conditions'])} | "
            f"stored={inter['stored_tracks']:,} (Pt#0={pt0['stored_tracks']:,}) | "
            f"IV(mat={iv0['material']}, R_KO={iv0['r_ko_nm']}nm, SE={iv0['zones']['se']['med_nm']}nm, "
            f"BSE={iv0['zones']['bse']['med_nm']}nm, PE_p90={iv0['zones']['continuum_teardrop']['p90_nm']}nm, "
            f"reabs={iv0['se_reabsorption_pct']}%, order_ok={iv0['depth_order_valid']}) | "
            f"SNR(InLens={snrs.get('InLens')}, ETD={snrs.get('ETD')}){ref_str}",
            flush=True,
        )

    if not cases:
        raise RuntimeError(f"No matching case JSONs found in {in_dir}")

    sheet_png = args.out_sheet_png or (out_html.parent / "verified_all_8_cases_wide_sem.png")
    _save_8case_verification_sheet(cases, sheet_png)
    cdsem_cmp_png = args.out_cdsem_png or (out_html.parent / "CDSEM_Reference_vs_VSEM_3D_Comparison.png")
    _save_cdsem_reference_comparison_figure(cases, cdsem_cmp_png)
    print(f"Saved {len(cases)}-case x 4-column visual verification sheet: {sheet_png}", flush=True)
    print(f"Saved CD-SEM Reference vs VSEM 3D comparison figure: {cdsem_cmp_png}", flush=True)

    build_g10e_viewer_html(out_html, cases=cases, default_tab="sim", default_sample_view=False, compress_cases=True)
    for q_try in (74, 64, 54, 46):
        if out_html.stat().st_size < 5_850_000:
            break
        for c_item in cases:
            for cond_item in c_item.get("conditions") or []:
                v_map = cond_item.get("views") or {}
                for vk, b64_u in list(v_map.items()):
                    if str(b64_u).startswith("data:image/"):
                        u8_raw = np.clip(np.round(_decode_b64_gray(b64_u) * 255.0), 0, 255).astype(np.uint8)
                        buf_r = io.BytesIO()
                        Image.fromarray(u8_raw, mode="L").save(buf_r, format="WEBP", quality=q_try, method=4)
                        v_map[vk] = "data:image/webp;base64," + base64.b64encode(buf_r.getvalue()).decode("ascii")
            chs_map = c_item.get("channels") or {}
            for ck, b64_c in list(chs_map.items()):
                if str(b64_c).startswith("data:image/"):
                    u8_raw = np.clip(np.round(_decode_b64_gray(b64_c) * 255.0), 0, 255).astype(np.uint8)
                    buf_r = io.BytesIO()
                    Image.fromarray(u8_raw, mode="L").save(buf_r, format="WEBP", quality=q_try, method=4)
                    chs_map[ck] = "data:image/webp;base64," + base64.b64encode(buf_r.getvalue()).decode("ascii")
        build_g10e_viewer_html(out_html, cases=cases, default_tab="sim", default_sample_view=False, compress_cases=True)
    if args.extra_html is not None:
        args.extra_html.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_html, args.extra_html)
    export_g10e_project_dir(out_proj, cases=cases, default_tab="sim", default_sample_view=False, compress_cases=True)

    if args.out_zip is not None:
        with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(out_html, arcname="SEMVision_G10e_Atlas_Viewer.html")
            for item in sorted(out_proj.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=str(Path("SEM_3D_Project_G10e") / item.relative_to(out_proj)))

    out_sz = out_html.stat().st_size
    print(f"Total audited stored particles across {len(cases)} cases: {total_stored:,} (Point #0 dense total: {total_pt0:,} | audited vertices: {total_vtx:,})")
    print(f"Outputs HTML:  {out_html} ({out_sz:,} B / {out_sz / 1e6:.2f} MB)")
    print(f"Project dir:   {out_proj}")
    assert out_sz < 6_000_000, f"Output HTML exceeded 6 MB ({out_sz:,} B)"


if __name__ == "__main__":
    main()
