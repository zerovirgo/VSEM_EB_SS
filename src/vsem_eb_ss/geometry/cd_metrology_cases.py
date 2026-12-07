"""Non-Ideal Reverse-Engineered 3D FEOL & BEOL CD-SEM Metrology Specimens for VSEM_EB_SS.

Models realistic lithography and plasma-etch 3D non-idealities that govern CD-SEM edge-bloom
line profiles and 2D contour metrology (rather than idealized Manhattan rectangular GDS blocks):
  1. **2D & 3D Corner Rounding**:
     - In-plane line-end pull-back, capsule/stadium tip rounding, and BEOL trench-end dog-bone /
       spoon-shaped optical/plasma end-bulging.
     - Cross-sectional top-corner shoulder rounding (``R_top``) and bottom footing / fillet (``R_foot``).
  2. **Imperfect Etch Aspect Ratio & Trapezoidal Sidewalls**:
     - Non-vertical sidewall angles (``SWA ~ 82.5°–85.0°``) producing asymmetric top vs. bottom CD
       and physical ``sec(theta)`` secondary-electron sidewall bloom + base-trench footing shadow dips.
     - Aspect-Ratio-Dependent Etch Lag (``ARDE`` / ``RIE Lag``) where narrower or shorter confined
       trenches/slots etch shallower than wide/long features, and microloading height variations.
  3. **Correlated Line-Edge / Line-Width & Surface Micro-Roughness**:
     - Palasantzas power-spectral-density (PSD) correlated 1D Line-Edge Roughness (``LER``) &
       Line-Width Roughness (``LWR``) along sidewalls plus 2D grain / fluorocarbon plasma surface
       micro-roughness.

Literature & Open-Access Reference SEM Benchmarks:
  - C.G. Li, S.F. Mao, Y.B. Zou, Y.G. Li, P. Zhang, H.M. Li, Z.J. Ding, "Monte Carlo simulation of
    CD-SEM images for linewidth and critical dimension metrology", *Scanning* 35(2):127–139 (2013),
    doi:10.1002/sca.21042.
  - V.N. Tondare, J.S. Villarrubia, A.E. Vladár (NIST), "Three-Dimensional (3D) Nanometrology Based
    on Scanning Electron Microscope (SEM) Stereophotogrammetry", *Microsc. Microanal.* 23(5):967–977
    (2017), PMC8168440.
  - Case 07 (FEOL): J. Chien et al., *Electronics* 14(15):2973 (2025), Fig. 2 (4x4 orthogonal
    design layout + real wafer SEM image) & *Electronics* 15(12):2690 (2026), Fig. 6 (gate CD-SEM
    edge-bloom profile + FIB-TEM tapered sidewall & footing).
  - Case 08 (BEOL): *Electronics* 15(4):803 (2026), Fig. 5 Type-1 Original (foundry Hitachi CD-SEM
    BEOL damascene trench & tip-to-tip slot module) & Y. Gong et al., *Micromachines* 16(12):1410
    (2025) (Hitachi CG6300 BEOL metal AEI contour extraction).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vsem_eb_ss.geometry.semiconductor import ChamberBuilder, SEMVisionG10ChamberBuilder, VolumeRole
from vsem_eb_ss.geometry.shapes import TessellatedMesh, _triangulate_polygon_2d
from vsem_eb_ss.geometry.sram_cases import RectFeature, _tile_z_layer_boxes
from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume, translation_matrix
from vsem_eb_ss.materials.library import get_material


def generate_correlated_ler_1d(
    n_pts: int,
    length_nm: float,
    *,
    sigma_nm: float = 0.65,
    corr_len_nm: float = 18.0,
    hurst: float = 0.75,
    seed: int = 101,
    clamp_sigma: float = 2.5,
) -> np.ndarray:
    """Generate zero-mean 1D Palasantzas PSD correlated Line-Edge Roughness (LER) profile in nm."""
    if n_pts <= 1 or sigma_nm <= 1.0e-6:
        return np.zeros(max(1, n_pts), dtype=np.float64)
    rng = np.random.default_rng(seed)
    dx = max(0.25, float(length_nm) / max(1, n_pts))
    freqs = np.fft.rfftfreq(n_pts, d=dx)
    k = 2.0 * math.pi * freqs
    psd = 1.0 / np.power(1.0 + np.square(k * float(corr_len_nm)), 0.5 + float(hurst))
    psd[0] = 0.0
    phases = rng.uniform(0.0, 2.0 * math.pi, size=freqs.shape[0])
    amps = np.sqrt(psd) * (np.cos(phases) + 1j * np.sin(phases))
    raw = np.fft.irfft(amps, n=n_pts)
    raw -= float(np.mean(raw))
    std = float(np.std(raw))
    if std <= 1.0e-12:
        return np.zeros(n_pts, dtype=np.float64)
    scaled = raw * (float(sigma_nm) / std)
    lim = float(clamp_sigma) * float(sigma_nm)
    return np.clip(scaled, -lim, lim)


def generate_correlated_roughness_2d(
    ny: int,
    nx: int,
    fov_y_nm: float,
    fov_x_nm: float,
    *,
    sigma_nm: float = 0.55,
    corr_len_nm: float = 11.0,
    hurst: float = 0.8,
    seed: int = 202,
) -> np.ndarray:
    """Generate zero-mean 2D isotropic Palasantzas surface micro-roughness field in nm."""
    if sigma_nm <= 1.0e-6:
        return np.zeros((ny, nx), dtype=np.float64)
    rng = np.random.default_rng(seed)
    dy = float(fov_y_nm) / max(1, ny)
    dx = float(fov_x_nm) / max(1, nx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=dy)[:, None]
    kx = 2.0 * math.pi * np.fft.rfftfreq(nx, d=dx)[None, :]
    k2 = kx * kx + ky * ky
    psd = 1.0 / np.power(1.0 + k2 * (float(corr_len_nm) ** 2), 1.0 + float(hurst))
    psd[0, 0] = 0.0
    phases = rng.uniform(0.0, 2.0 * math.pi, size=psd.shape)
    spec = np.sqrt(psd) * (np.cos(phases) + 1j * np.sin(phases))
    surf = np.fft.irfft2(spec, s=(ny, nx))
    surf -= float(np.mean(surf))
    std = float(np.std(surf))
    if std <= 1.0e-12:
        return np.zeros((ny, nx), dtype=np.float64)
    scaled = surf * (float(sigma_nm) / std)
    return np.clip(scaled, -2.6 * sigma_nm, 2.6 * sigma_nm)


def build_nonideal_cd_bar_mesh(
    *,
    length_nm: float,
    mid_cd_nm: float,
    height_nm: float,
    swa_deg: float = 84.6,
    r_top_nm: float = 4.8,
    r_foot_nm: float = 3.6,
    ler_sigma_nm: float = 0.64,
    ler_corr_nm: float = 18.0,
    top_rough_sigma_nm: float = 0.55,
    orientation: str = "V",
    seed: int = 42,
    n_side_pts: int = 10,
    n_cap_arc_pts: int = 7,
) -> TessellatedMesh:
    """Build a watertight 3D lofted non-ideal metrology bar (capsule rounded tips + SWA + R_top/R_foot + LER).

    Follows the trapezoidal + corner/foot-rounded + LER parameterization of Li & Ding,
    *Scanning* 35(2):127–139 (2013), doi:10.1002/sca.21042. Centered locally at ``(0, 0)`` in XY
    and spanning ``z in [0, height_nm]``.
    """
    hw_mid = max(4.5, 0.5 * float(mid_cd_nm))
    r_tip = hw_mid
    straight_half = max(3.0, 0.5 * float(length_nm) - r_tip)
    h_tot = max(14.0, float(height_nm))
    cot_swa = 1.0 / math.tan(math.radians(max(74.0, min(89.6, float(swa_deg)))))
    r_foot = min(float(r_foot_nm), 0.22 * h_tot)
    r_top = min(float(r_top_nm), 0.24 * h_tot, 0.62 * hw_mid)

    # Construct 2D CCW stadium perimeter (u along bar major axis, v across bar minor axis) + outward normals
    u_right = np.linspace(-straight_half, straight_half, n_side_pts, endpoint=False)
    ler_r = generate_correlated_ler_1d(
        n_side_pts, 2.0 * straight_half, sigma_nm=ler_sigma_nm, corr_len_nm=ler_corr_nm, seed=seed
    )
    ler_l = generate_correlated_ler_1d(
        n_side_pts, 2.0 * straight_half, sigma_nm=ler_sigma_nm, corr_len_nm=ler_corr_nm, seed=seed + 17
    )
    tip_jit_pos = float(generate_correlated_ler_1d(4, 20.0, sigma_nm=0.45 * ler_sigma_nm, seed=seed + 31)[0])
    tip_jit_neg = float(generate_correlated_ler_1d(4, 20.0, sigma_nm=0.45 * ler_sigma_nm, seed=seed + 47)[0])

    base_uv: list[tuple[float, float]] = []
    out_n: list[tuple[float, float]] = []

    # 1. Right/bottom flank (+v): u from -straight_half -> +straight_half
    for idx, u_val in enumerate(u_right):
        base_uv.append((float(u_val), hw_mid + float(ler_r[idx])))
        out_n.append((0.0, 1.0))

    # 2. +u semicircular rounded tip: angle from -pi/2 .. +pi/2 rotated so (-sin -> +v to -v)
    # Wait: keep CCW orientation in (u, v)!
    # If right flank is at v = -hw_mid (u: -L -> +L), +u cap goes v: -hw -> +hw (phi: -pi/2 -> +pi/2),
    # left flank is at v = +hw_mid (u: +L -> -L), -u cap goes v: +hw -> -hw (phi: +pi/2 -> 3*pi/2)!
    base_uv.clear()
    out_n.clear()

    for idx, u_val in enumerate(u_right):
        base_uv.append((float(u_val), -(hw_mid + float(ler_r[idx]))))
        out_n.append((0.0, -1.0))

    phis_pos = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_cap_arc_pts, endpoint=False)
    for phi in phis_pos:
        c_p, s_p = math.cos(float(phi)), math.sin(float(phi))
        rad = r_tip + tip_jit_pos * c_p
        base_uv.append((straight_half + rad * c_p, rad * s_p))
        out_n.append((c_p, s_p))

    u_left = np.linspace(straight_half, -straight_half, n_side_pts, endpoint=False)
    for idx, u_val in enumerate(u_left):
        base_uv.append((float(u_val), hw_mid + float(ler_l[idx])))
        out_n.append((0.0, 1.0))

    phis_neg = np.linspace(0.5 * math.pi, 1.5 * math.pi, n_cap_arc_pts, endpoint=False)
    for phi in phis_neg:
        c_p, s_p = math.cos(float(phi)), math.sin(float(phi))
        rad = r_tip + tip_jit_neg * (-c_p)
        base_uv.append((-straight_half + rad * c_p, rad * s_p))
        out_n.append((c_p, s_p))

    uv_arr = np.asarray(base_uv, dtype=np.float64)
    n_arr = np.asarray(out_n, dtype=np.float64)
    m_ring = int(uv_arr.shape[0])

    # 7 Z-levels: bottom footing flare -> trapezoidal slope -> rounded top corner shoulder -> rough plateau
    z_mid = 0.5 * h_tot
    z_levels = [
        0.0,
        max(0.7, 0.45 * r_foot),
        max(1.5, r_foot),
        z_mid,
        min(h_tot - 1.6, h_tot - r_top),
        min(h_tot - 0.7, h_tot - 0.36 * r_top),
        h_tot,
    ]
    # Ensure strictly increasing Z levels
    for k in range(1, len(z_levels)):
        if z_levels[k] <= z_levels[k - 1] + 0.35:
            z_levels[k] = z_levels[k - 1] + 0.35
    h_eff = z_levels[-1]

    def _radial_offset_at_z(z_val: float) -> float:
        # Linear trapezoidal taper referenced to mid-height z_mid
        taper = (z_mid - z_val) * cot_swa
        # Bottom concave poly-footing fillet in [0, r_foot]
        foot = 0.0
        if r_foot > 0.2 and z_val < r_foot:
            q = 1.0 - z_val / r_foot
            foot = 0.65 * r_foot * (1.0 - math.sqrt(max(0.0, 1.0 - q * q)))
        # Top convex corner-rounding shoulder in [h_eff - r_top, h_eff]
        shld = 0.0
        if r_top > 0.2 and z_val > h_eff - r_top:
            q = min(1.0, (z_val - (h_eff - r_top)) / r_top)
            shld = -0.78 * r_top * (1.0 - math.sqrt(max(0.04, 1.0 - 0.92 * q * q)))
        return taper + foot + shld

    top_grain = generate_correlated_ler_1d(
        m_ring, 2.0 * (2.0 * straight_half + math.pi * r_tip), sigma_nm=top_rough_sigma_nm, corr_len_nm=14.0, seed=seed + 83
    )

    is_horiz = str(orientation).upper().startswith("H")
    min_half_nm = 1.5
    i_pos_end = n_side_pts + n_cap_arc_pts
    i_left_end = i_pos_end + n_side_pts
    rings_3d: list[np.ndarray] = []
    for k_idx, zv in enumerate(z_levels):
        dr = _radial_offset_at_z(zv)
        # Prevent inward pinch + negative LER excursion from ever crossing v=0 on narrow sub-12 nm fins/bars
        max_inward = -0.58 * hw_mid
        dr_clamped = max(max_inward, dr)
        ring_uv = (uv_arr + dr_clamped * n_arr).copy()
        ring_uv[:n_side_pts, 1] = np.minimum(ring_uv[:n_side_pts, 1], -min_half_nm)
        ring_uv[i_pos_end:i_left_end, 1] = np.maximum(ring_uv[i_pos_end:i_left_end, 1], min_half_nm)
        for s0, s1, u_ctr in ((n_side_pts, i_pos_end, straight_half), (i_left_end, m_ring, -straight_half)):
            du = ring_uv[s0:s1, 0] - u_ctr
            dv = ring_uv[s0:s1, 1]
            r_cur = np.hypot(du, dv)
            too_small = r_cur < min_half_nm
            if np.any(too_small):
                ring_uv[s0:s1, 0][too_small] = u_ctr + min_half_nm * n_arr[s0:s1, 0][too_small]
                ring_uv[s0:s1, 1][too_small] = min_half_nm * n_arr[s0:s1, 1][too_small]
        if is_horiz:
            xs_r = ring_uv[:, 0]
            ys_r = ring_uv[:, 1]
        else:
            # Rotate +90 deg CCW: (x, y) = (-v, u) preserves CCW winding!
            xs_r = -ring_uv[:, 1]
            ys_r = ring_uv[:, 0]
        if k_idx == len(z_levels) - 1:
            zs_r = np.maximum(z_levels[-2] + 0.25, zv + top_grain)
        else:
            zs_r = np.full(m_ring, zv, dtype=np.float64)
        rings_3d.append(np.column_stack([xs_r, ys_r, zs_r]))

    vertices = np.vstack(rings_3d)
    faces: list[list[int]] = []

    # Sidewall quads between consecutive Z-rings (CCW rings -> outward normal)
    n_rings = len(rings_3d)
    for r_i in range(n_rings - 1):
        b0 = r_i * m_ring
        b1 = (r_i + 1) * m_ring
        for j in range(m_ring):
            jn = (j + 1) % m_ring
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])

    # Bottom cap at ring 0 (outward normal -Z -> reverse CCW 2D triangulation)
    bot_tris = _triangulate_polygon_2d(rings_3d[0][:, :2])
    for tri in bot_tris:
        faces.append([int(tri[0]), int(tri[2]), int(tri[1])])

    # Top cap at final ring (outward normal +Z -> keep CCW 2D triangulation)
    top_off = (n_rings - 1) * m_ring
    top_tris = _triangulate_polygon_2d(rings_3d[-1][:, :2])
    for tri in top_tris:
        faces.append([top_off + int(tri[0]), top_off + int(tri[1]), top_off + int(tri[2])])

    return TessellatedMesh(vertices, np.asarray(faces, dtype=np.int64), validate=True)


def build_heightfield_slab_mesh(
    xs_nm: np.ndarray,
    ys_nm: np.ndarray,
    z_top_nm: np.ndarray,
    *,
    z_bot_nm: float,
) -> TessellatedMesh:
    """Build a 100% manifold, zero-T-junction watertight 3D slab mesh between ``z_bot_nm`` and ``z_top_nm(y, x)``."""
    xs = np.asarray(xs_nm, dtype=np.float64)
    ys = np.asarray(ys_nm, dtype=np.float64)
    zt = np.asarray(z_top_nm, dtype=np.float64)
    ny, nx = zt.shape
    if xs.shape != (nx,) or ys.shape != (ny,):
        raise ValueError(f"Grid mismatch: xs={xs.shape}, ys={ys.shape}, z_top={zt.shape}")
    if float(np.min(zt)) <= float(z_bot_nm) + 0.25:
        raise ValueError(f"min(z_top)={float(np.min(zt)):.3f} must exceed z_bot_nm={z_bot_nm:.3f} + 0.25 nm")

    xx, yy = np.meshgrid(xs, ys)
    top_verts = np.column_stack([xx.ravel(), yy.ravel(), zt.ravel()])
    n_top = ny * nx

    # CCW perimeter of top grid: bottom row (L->R), right col (B->T), top row (R->L), left col (T->B)
    perim_top_idx: list[int] = []
    for ix in range(nx - 1):
        perim_top_idx.append(0 * nx + ix)
    for iy in range(ny - 1):
        perim_top_idx.append(iy * nx + (nx - 1))
    for ix in range(nx - 1, 0, -1):
        perim_top_idx.append((ny - 1) * nx + ix)
    for iy in range(ny - 1, 0, -1):
        perim_top_idx.append(iy * nx + 0)

    n_perim = len(perim_top_idx)
    perim_xy = top_verts[perim_top_idx, :2]
    bot_perim_verts = np.column_stack([perim_xy, np.full(n_perim, float(z_bot_nm), dtype=np.float64)])
    bot_center_vert = np.array(
        [[0.5 * float(xs[0] + xs[-1]), 0.5 * float(ys[0] + ys[-1]), float(z_bot_nm)]],
        dtype=np.float64,
    )

    all_verts = np.vstack([top_verts, bot_perim_verts, bot_center_vert])
    bot_base = n_top
    bot_ctr_idx = n_top + n_perim

    # Vectorized top surface triangles (+Z outward normal)
    iy_g, ix_g = np.meshgrid(np.arange(ny - 1, dtype=np.int64), np.arange(nx - 1, dtype=np.int64), indexing="ij")
    v00 = (iy_g * nx + ix_g).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1
    top_f1 = np.column_stack([v00, v10, v11])
    top_f2 = np.column_stack([v00, v11, v01])

    side_and_bot: list[list[int]] = []
    for k in range(n_perim):
        kn = (k + 1) % n_perim
        t_cur = perim_top_idx[k]
        t_nxt = perim_top_idx[kn]
        b_cur = bot_base + k
        b_nxt = bot_base + kn
        # Outer wall quad (CCW perimeter -> outward horizontal normal)
        side_and_bot.append([b_cur, b_nxt, t_nxt])
        side_and_bot.append([b_cur, t_nxt, t_cur])
        # Bottom fan triangle (-Z outward normal)
        side_and_bot.append([bot_ctr_idx, b_nxt, b_cur])

    all_faces = np.vstack([top_f1, top_f2, np.asarray(side_and_bot, dtype=np.int64)])
    return TessellatedMesh(all_verts, all_faces, validate=True)


# ---------------------------------------------------------------------------
# Case 07: FEOL CD-SEM 4x4 Orthogonal Non-Ideal Poly-Si / Fin-Gate Bar Array
# ---------------------------------------------------------------------------

FEOL_ORTHO_BAR_SPECS: tuple[tuple[float, float, str, float, float], ...] = (
    # (cx_nm, cy_nm, orientation, design_len_nm, mid_cd_nm) calibrated from Electronics 14(15):2973 Fig. 2
    (-185.0, 178.9, "V", 86.5, 20.4),
    (-58.1, 178.9, "H", 90.0, 19.6),
    (68.8, 178.9, "V", 86.5, 19.4),
    (193.0, 178.9, "H", 90.0, 19.8),
    (-184.9, 62.6, "H", 90.0, 20.2),
    (-58.1, 62.6, "V", 86.5, 20.8),
    (68.8, 62.6, "H", 90.0, 20.6),
    (192.8, 62.6, "V", 86.5, 20.2),
    (-185.2, -51.9, "V", 86.5, 19.8),
    (-58.1, -51.9, "H", 90.0, 21.0),
    (68.8, -51.9, "V", 86.5, 20.4),   # Floating gate bar DOI for LV PVC comparison
    (193.1, -51.9, "H", 90.0, 19.8),
    (-184.8, -167.1, "H", 90.0, 19.6),
    (-58.1, -167.1, "V", 86.5, 19.8),
    (68.8, -167.1, "H", 90.0, 20.0),
    (192.8, -167.1, "V", 86.5, 20.6),
)


@dataclass
class FEOLCDSEMOrthoBarSpecimen:
    """Reverse-engineered non-ideal 3D FEOL 4x4 orthogonal gate/fin bar specimen (580 x 580 nm).

    Incorporates capsule line-end corner rounding + pull-back, ``84.6°`` trapezoidal sidewall taper,
    ``R_top = 4.9 nm`` top shoulder rounding, ``R_foot = 3.8 nm`` bottom poly-footing, microloading
    height variation, and correlated Palasantzas LER/LWR (``3*sigma_LER = 1.95 nm``).
    """

    lx_nm: float = 580.0
    ly_nm: float = 580.0
    swa_deg: float = 84.6
    line_end_pullback_nm: float = 6.2
    ler_3sigma_nm: float = 1.95

    @property
    def bottom_z_nm(self) -> float:
        return -125.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_sub = manager.create_medium("FEOL_CD_SiSub", get_material("Si"), is_floating_conductor=False)
        ox_floor = manager.create_medium("FEOL_CD_STI_SiO2", get_material("SiO2"))
        tin_gnd = manager.create_medium("FEOL_CD_TiNGate_Gnd", get_material("TiN"), is_floating_conductor=False)
        tin_flt = manager.create_medium("FEOL_CD_TiNGate_Floating", get_material("TiN"), is_floating_conductor=True)
        w_marker = manager.create_medium("FEOL_CD_BuriedW_Strap", get_material("W"), is_floating_conductor=False)

        hx, hy = 0.5 * float(self.lx_nm), 0.5 * float(self.ly_nm)
        dom = (-hx, hx, -hy, hy)

        # Layer 0: Bulk Si substrate [-125, -42]
        _tile_z_layer_boxes(parent, "FCD0_BulkSi", dom, -125.0, -42.0, si_sub, [])

        # Layer 1: Buried W metrology/ground reference rails [-42, -16] (visible only in HV >= 5 kV BSE!)
        buried_w: list[RectFeature] = [
            (-240.0, 240.0, 54.0, 71.0, w_marker, "Buried_W_Strap_N"),
            (-240.0, 240.0, -176.0, -159.0, w_marker, "Buried_W_Strap_S"),
        ]
        _tile_z_layer_boxes(parent, "FCD1_BuriedRef", dom, -42.0, -16.0, si_sub, buried_w)

        # Layer 2: STI / gate-oxide SiO2 floor [-16.0, -0.05] (low SE_delta=0.67 vs TiN bar SE_delta=1.67+bloom; 0.05 nm clearance)
        _tile_z_layer_boxes(parent, "FCD2_OxideFloor", dom, -16.0, -0.05, ox_floor, [])

        # Layer 3: 16 non-ideal 3D lofted TessellatedMesh FEOL TiN Metal-Gate / Hardmask bars [0.0, H_i]
        meta = {"role": int(VolumeRole.SPECIMEN)}
        sigma_1 = float(self.ler_3sigma_nm) / 3.0
        for idx, (cx, cy, orient, d_len, mid_cd) in enumerate(FEOL_ORTHO_BAR_SPECS):
            # Subtle radial RIE microloading: central 4 bars etch ~3.4 nm taller with slightly steeper SWA
            r_norm = math.hypot(cx, cy) / 265.0
            h_bar = 44.5 - 3.4 * r_norm
            swa_local = float(self.swa_deg) + 0.7 * (1.0 - r_norm)
            eff_len = max(48.0, float(d_len) - float(self.line_end_pullback_nm))
            mesh_shape = build_nonideal_cd_bar_mesh(
                length_nm=eff_len,
                mid_cd_nm=mid_cd,
                height_nm=h_bar,
                swa_deg=swa_local,
                r_top_nm=4.9,
                r_foot_nm=3.8,
                ler_sigma_nm=sigma_1,
                ler_corr_nm=18.5,
                top_rough_sigma_nm=0.52,
                orientation=orient,
                seed=500 + idx * 29,
            )
            is_flt = idx == 10
            tag = f"DOI_FloatingBar_{idx}" if is_flt else f"TiNGateBar_{orient}_{idx:02d}"
            vol = GeoVolume(
                name=f"FCD3_{tag}",
                shape=mesh_shape,
                medium=tin_flt if is_flt else tin_gnd,
                metadata=meta,
            )
            parent.add_node(
                vol,
                copy_id=100 + idx,
                transform_4x4=translation_matrix(cx, cy, 0.0),
                metadata=meta,
            )
        return manager


# ---------------------------------------------------------------------------
# Case 08: BEOL CD-SEM Non-Ideal Damascene Trench & Tip-to-Tip Slot Array
# ---------------------------------------------------------------------------


def evaluate_beol_damascene_heightfield(
    xs_nm: np.ndarray,
    ys_nm: np.ndarray,
    *,
    ler_3sigma_nm: float = 2.35,
    surf_rough_sigma_nm: float = 0.58,
    seed: int = 808,
) -> np.ndarray:
    """Evaluate continuous 2D etched surface ``z_top(y, x) in [-55.8, +0.9] nm`` for Case 08 BEOL trenches.

    Reverse-engineered from the real Hitachi CD-SEM micrograph (*Electronics* 15(4):803, Fig. 5
    Type-1 Original):
      - 5 long horizontal trenches (``y = +243.5, +122.3, +0.7, -120.5, -242.0 nm``) with
        **dog-bone / spoon-shaped bulbous rounded ends**, ``55.5 nm`` full depth, ``83.5°`` sloped
        sidewalls, and ``5.0 nm`` rounded top rim shoulders.
      - 4 short inner horizontal trenches (``y = +182.3, +61.2, -60.1, -181.4 nm``) with rounded
        capsule ends and **ARDE / RIE-lagged shallower ``38.5 nm`` etch depth**.
      - 4 flanking vertical bus-slot trenches (``x = ±239.5 nm, y = ±122.0 nm``) with capsule
        corner rounding and **intermediate ``46.5 nm`` RIE-lagged depth**.
    """
    xs = np.asarray(xs_nm, dtype=np.float64)
    ys = np.asarray(ys_nm, dtype=np.float64)
    ny, nx = len(ys), len(xs)
    xx, yy = np.meshgrid(xs, ys)

    z_surf = generate_correlated_roughness_2d(
        ny,
        nx,
        float(abs(ys[-1] - ys[0]) + 6.0),
        float(abs(xs[-1] - xs[0]) + 6.0),
        sigma_nm=surf_rough_sigma_nm,
        corr_len_nm=11.5,
        seed=seed,
    ) * 0.75

    sigma_ler = float(ler_3sigma_nm) / 3.0

    def _carve_trench_band(
        dist_outside_nm: np.ndarray,
        depth_nm: float,
        swa_deg: float,
        r_top_nm: float = 5.0,
        r_bot_nm: float = 4.2,
    ) -> np.ndarray:
        """Convert signed 2D distance from trench rim (``< 0`` inside trench) into smooth 3D etched Z."""
        tan_swa = math.tan(math.radians(swa_deg))
        w_slope = max(3.5, float(depth_nm) / tan_swa)
        # Smooth top corner lip transition over [0, r_top_nm] outside nominal rim + sloped wall inside
        # Normalize penetration u in [0, 1] across (r_top_nm + w_slope + r_bot_nm)
        span = float(r_top_nm) + w_slope + 0.5 * float(r_bot_nm)
        u = np.clip((float(r_top_nm) - dist_outside_nm) / span, 0.0, 1.0)
        # C2-smooth quintic/cosine S-profile capturing top corner rounding, sloped sidewall & U-fillet bottom
        prof = 0.5 * (1.0 - np.cos(math.pi * np.power(u, 1.08)))
        return -float(depth_nm) * prof

    # 1. Five long horizontal trenches with dog-bone / spoon-shaped bulbous rounded tips
    long_ys = (243.5, 122.3, 0.7, -120.5, -242.0)
    for idx, cy in enumerate(long_ys):
        ler_up = np.interp(
            xs,
            np.linspace(-285.0, 285.0, 96),
            generate_correlated_ler_1d(96, 570.0, sigma_nm=sigma_ler, corr_len_nm=22.0, seed=seed + 11 * idx + 1),
        )[None, :]
        ler_dn = np.interp(
            xs,
            np.linspace(-285.0, 285.0, 96),
            generate_correlated_ler_1d(96, 570.0, sigma_nm=sigma_ler, corr_len_nm=22.0, seed=seed + 11 * idx + 2),
        )[None, :]
        center_shift = 0.5 * (ler_up + ler_dn)
        width_jit = 0.5 * (ler_up - ler_dn)

        # Capsule spine x in [-161, +161] + dog-bone bulb expansion near |x| in [115, 168]
        x_clamped = np.clip(xx, -161.5, 161.5)
        dx_spine = xx - x_clamped
        dy_spine = yy - (cy + center_shift)
        d_caps = np.hypot(dx_spine, dy_spine)

        bulb_L = np.exp(-0.5 * np.square((xx + 148.0) / 26.0))
        bulb_R = np.exp(-0.5 * np.square((xx - 148.0) / 26.0))
        hw_local = 14.8 + 7.4 * (bulb_L + bulb_R) + width_jit
        d_signed = d_caps - hw_local
        z_tr = _carve_trench_band(d_signed, depth_nm=55.2, swa_deg=83.4, r_top_nm=5.2, r_bot_nm=4.4)
        z_surf = np.minimum(z_surf, z_tr)

    # 2. Four short inner horizontal trenches (ARDE / RIE-lagged shallower 38.5 nm depth!)
    short_ys = (182.3, 61.2, -60.1, -181.4)
    for idx, cy in enumerate(short_ys):
        ler_s = np.interp(
            xs,
            np.linspace(-285.0, 285.0, 96),
            generate_correlated_ler_1d(96, 570.0, sigma_nm=sigma_ler, corr_len_nm=19.0, seed=seed + 41 + 7 * idx),
        )[None, :]
        w_jit = np.interp(
            xs,
            np.linspace(-285.0, 285.0, 96),
            generate_correlated_ler_1d(96, 570.0, sigma_nm=0.75 * sigma_ler, corr_len_nm=17.0, seed=seed + 71 + 7 * idx),
        )[None, :]
        # Programmed local CD pinch (+3.5 nm narrower waist near x=-14 nm on row y=-60.1 nm, matching subtle stochastic pinch)
        pinch = -2.6 * np.exp(-0.5 * np.square((xx + 14.0) / 16.0)) if idx == 2 else 0.0
        x_clamped = np.clip(xx, -72.0, 72.0)
        d_caps = np.hypot(xx - x_clamped, yy - (cy + ler_s))
        hw_local = np.maximum(8.5, 13.0 + w_jit + pinch)
        z_tr = _carve_trench_band(d_caps - hw_local, depth_nm=38.5, swa_deg=82.2, r_top_nm=4.6, r_bot_nm=4.8)
        z_surf = np.minimum(z_surf, z_tr)

    # 3. Four vertical flanking bus-slot trenches (intermediate 46.5 nm RIE-lagged depth)
    v_slots = (
        (-239.8, 123.0),
        (239.2, 122.3),
        (-240.8, -120.2),
        (238.6, -121.2),
    )
    for idx, (cx, cy) in enumerate(v_slots):
        ler_v = np.interp(
            ys,
            np.linspace(-285.0, 285.0, 96),
            generate_correlated_ler_1d(96, 570.0, sigma_nm=sigma_ler, corr_len_nm=20.0, seed=seed + 121 + 9 * idx),
        )[:, None]
        y_clamped = np.clip(yy, cy - 61.5, cy + 61.5)
        d_caps = np.hypot(xx - (cx + ler_v), yy - y_clamped)
        hw_local = 17.6
        z_tr = _carve_trench_band(d_caps - hw_local, depth_nm=46.8, swa_deg=83.0, r_top_nm=5.0, r_bot_nm=4.5)
        z_surf = np.minimum(z_surf, z_tr)

    return np.clip(z_surf, -56.0, 1.2)


@dataclass
class BEOLCDSEMDamasceneTrenchSpecimen:
    """Reverse-engineered non-ideal 3D BEOL dual-damascene M1 trench & T2T slot specimen (580 x 580 nm).

    Reverse-engineered from the real Hitachi CD-SEM micrograph (*Electronics* 15(4):803, Fig. 5
    Type-1 Original) with dog-bone bulbous trench-end rounding, ``82.2°–83.4°`` sloped sidewalls,
    ARDE / RIE-lagged etch depths (``55.2 nm`` long trenches vs ``46.8 nm`` vertical slots vs
    ``38.5 nm`` short inner trenches), ``3*sigma_LER = 2.35 nm`` correlated LER, and fluorocarbon
    plasma dielectric surface micro-roughness over buried ``Si3N4`` etch-stop and ``Cu`` M0 rails.
    """

    lx_nm: float = 580.0
    ly_nm: float = 580.0
    grid_n: int = 81
    ler_3sigma_nm: float = 2.35

    @property
    def bottom_z_nm(self) -> float:
        return -155.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_sub = manager.create_medium("BEOL_CD_SiSub", get_material("Si"), is_floating_conductor=False)
        ild_med = manager.create_medium("BEOL_CD_LowK_SiO2", get_material("SiO2"))
        esl_med = manager.create_medium("BEOL_CD_Si3N4_ESL", get_material("Si3N4"))
        cu_gnd = manager.create_medium("BEOL_CD_BuriedCu_Gnd", get_material("Cu"), is_floating_conductor=False)
        cu_flt = manager.create_medium("BEOL_CD_BuriedCu_Flt", get_material("Cu"), is_floating_conductor=True)

        hx, hy = 0.5 * float(self.lx_nm), 0.5 * float(self.ly_nm)
        dom = (-hx, hx, -hy, hy)

        # Layer 0: Bulk Si substrate [-155, -104]
        _tile_z_layer_boxes(parent, "BCD0_BulkSi", dom, -155.0, -104.0, si_sub, [])

        # Layer 1: Buried M0 / V0 Cu landing rails beneath long trenches [-104, -66] (revealed in 6 kV HV See-Through!)
        buried_cu: list[RectFeature] = [
            (-164.0, -132.0, -256.0, 256.0, cu_gnd, "Buried_M0_Rail_L"),
            (-16.0, 16.0, -256.0, 256.0, cu_gnd, "Buried_M0_Rail_C"),
            (132.0, 164.0, -256.0, 20.0, cu_gnd, "Buried_M0_Rail_R_S"),
            (132.0, 164.0, 44.0, 256.0, cu_flt, "DOI_Floating_Buried_M0_R_N"),
        ]
        _tile_z_layer_boxes(parent, "BCD1_BuriedM0", dom, -104.0, -66.0, ild_med, buried_cu)

        # Layer 2: Si3N4 plasma etch-stop liner [-66.0, -58.08] (0.08 nm clearance below z_bot=-58.0 mesh)
        _tile_z_layer_boxes(parent, "BCD2_EtchStopSiN", dom, -66.0, -58.08, esl_med, [])

        # Layer 3: Watertight curvilinear 3D Low-k dielectric damascene trench heightfield slab [-58.0, z_top(x,y)]
        n_g = max(49, int(self.grid_n))
        xs = np.linspace(-hx + 2.0, hx - 2.0, n_g)
        ys = np.linspace(-hy + 2.0, hy - 2.0, n_g)
        z_top = evaluate_beol_damascene_heightfield(
            xs, ys, ler_3sigma_nm=self.ler_3sigma_nm, surf_rough_sigma_nm=0.58, seed=808
        )
        slab_mesh = build_heightfield_slab_mesh(xs, ys, z_top, z_bot_nm=-58.0)

        meta = {"role": int(VolumeRole.SPECIMEN)}
        vol = GeoVolume(
            name="BCD3_EtchedLowK_DamasceneTrenches",
            shape=slab_mesh,
            medium=ild_med,
            metadata=meta,
        )
        parent.add_node(vol, copy_id=300, transform_4x4=translation_matrix(0.0, 0.0, 0.0), metadata=meta)
        return manager


def build_cd_metrology_chamber_geometry(
    specimen: FEOLCDSEMOrthoBarSpecimen | BEOLCDSEMDamasceneTrenchSpecimen,
    *,
    wd_nm: float = 265.0,
    chamber_r_nm: float = 1525.0,
    chamber_model: str = "g10e",
    verify_overlaps: bool = True,
) -> GeoManager:
    """Wrap a non-ideal 3D FEOL or BEOL CD-SEM specimen in a zero-overlap wide-FOV G10e/compact chamber."""
    diag_half = 0.5 * math.hypot(float(specimen.lx_nm), float(specimen.ly_nm))
    eff_wd = max(float(wd_nm), 260.0)
    eff_r_ch = max(float(chamber_r_nm), diag_half * 3.0 + 300.0)
    eff_stage_r = min(0.62 * eff_r_ch, max(300.0, diag_half + 45.0))
    eff_pp_in = max(440.0, diag_half + 28.0)
    eff_pp_out = min(0.52 * eff_r_ch, max(eff_pp_in + 260.0, 0.50 * eff_r_ch))

    model_key = chamber_model.strip().lower()
    if model_key in ("g10", "g10e", "semvision_g10", "semvision_g10e"):
        pole_h_nm = 34.0
        builder: Any = SEMVisionG10ChamberBuilder(
            working_distance_nm=eff_wd,
            chamber_radius_nm=eff_r_ch,
            wall_thickness_nm=30.0,
            chamber_bottom_z_nm=specimen.bottom_z_nm - 75.0,
            chamber_top_z_nm=eff_wd + pole_h_nm + 180.0,
            stage_radius_nm=eff_stage_r,
            stage_thickness_nm=36.0,
            wafer_bottom_z_nm=specimen.bottom_z_nm,
            pole_piece_inner_radius_nm=eff_pp_in,
            pole_piece_outer_radius_nm=eff_pp_out,
            pole_piece_height_nm=pole_h_nm,
            inlens_r_min_frac=0.03,
            inlens_r_max_frac=0.92,
            bse_n_quadrants=4,
            bse_n_rings=1,
            etd_grid_bias_V=300.0,
            etd_radius_scale=2.8,
            low_angle_bse_scale=3.0,
            low_angle_bse_radial_frac=0.58,
        )
    else:
        pole_h_nm = 18.0
        builder = ChamberBuilder(
            working_distance_nm=eff_wd,
            chamber_radius_nm=eff_r_ch,
            wall_thickness_nm=30.0,
            chamber_bottom_z_nm=specimen.bottom_z_nm - 60.0,
            chamber_top_z_nm=eff_wd + pole_h_nm + 120.0,
            stage_radius_nm=eff_stage_r,
            stage_thickness_nm=30.0,
            wafer_bottom_z_nm=specimen.bottom_z_nm,
            pole_piece_inner_radius_nm=eff_pp_in,
            pole_piece_outer_radius_nm=min(0.80 * eff_r_ch, max(eff_pp_in + 220.0, 0.65 * eff_r_ch)),
            pole_piece_height_nm=pole_h_nm,
            inlens_r_min_frac=0.02,
            inlens_r_max_frac=0.98,
            bse_n_quadrants=4,
            bse_n_rings=1,
            etd_grid_bias_V=300.0,
        )
    geo = builder.build(specimen=specimen)
    if verify_overlaps:
        overlaps = geo.check_overlaps(n_samples=96)
        if overlaps:
            raise RuntimeError(f"CD metrology geometry overlaps detected ({len(overlaps)}): {overlaps[:3]}")
    return geo


__all__ = [
    "BEOLCDSEMDamasceneTrenchSpecimen",
    "FEOLCDSEMOrthoBarSpecimen",
    "FEOL_ORTHO_BAR_SPECS",
    "build_cd_metrology_chamber_geometry",
    "build_heightfield_slab_mesh",
    "build_nonideal_cd_bar_mesh",
    "evaluate_beol_damascene_heightfield",
    "generate_correlated_ler_1d",
    "generate_correlated_roughness_2d",
]
