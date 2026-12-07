"""Zero-Overlap 3D 6T-SRAM MEOL (Post-Metal-Gate) & BEOL M0 Specimens for VSEM_EB_SS.

Provides production-ready, zero-overlap (`GeoManager.check_overlaps() == []`) 3D multi-layer
6T-SRAM specimens built exclusively from fast native `Box` primitives via exact 2D Manhattan
slab partitioning (optimal for GPU CUDA / Numba wavefront raytracing and `run_chunked_pipeline`):

  1. `SRAMMEOLSpecimen` — Post-RMG Middle-End-of-Line (`MEOL_CMP`) 6T-SRAM cell array:
       - Layer 0 (`Si` Substrate)
       - Layer 1 (`SiO2` STI + 4 Horizontal `Si` Active Fins: nMOS / pMOS / pMOS / nMOS)
       - Layer 2 (FEOL `Si` Fins + `Si0.75Ge0.25` S/D Epitaxy + Vertical `HfO2`/`W` RMG Gates + `CMG` Cuts)
       - Layer 3 (Subsurface `Si3N4` `SAC` Gate Cap + `MD` Trench Contacts + `VG` Gate Contacts +
                  **Buried `SAC`-Chamfer `MD`-to-Gate `W` Short** invisible at LV, bright in HV See-Through!)
       - Layer 4 (Top `MEOL_CMP` Surface: `MD` Bars w/ `20 nm CMD` `T2T` Cut, **Surface `CMD` Bridge**,
                  **Floating Open-`MD` Contact (`is_floating_conductor=True` for LV PVC)**,
                  **Pinched `MD` Void**, and **Shifted / Unlanded `VG` Gate Contacts**)

  2. `SRAMBEOLM0Specimen` — Post-`M0_CMP` 6-Track EUV Local Interconnect over Full FEOL+MEOL Stack:
       - Layers 0–3: Complete buried `Si` Sub -> `Si` Fins/`SiGe` Epi/`W` RMG Gates/`CMG`/`SAC` -> Buried `MD` Bars
       - Layer 4: MEOL-to-BEOL `VD` & `VG` `W` Via Layer (`+4.2/-2.6 nm` overlay shift + **Open `VD` Via** +
                  **Unlanded `-10.5 nm` `VD` Via Excursion**)
       - Layer 5: Top `M0_CMP` 6-Track Horizontal `Cu` Interconnects (`VSS`, `BL`, `Q`, `VDD`, `QB`, `BLB`)
                  with `18 nm` EUV `M0` Tip-to-Tip (`T2T`) Cuts, **EUV `T2T` Bridge**, **EUV `L2L` Micro-Bridge**,
                  **`M0` Line-Break Open**, and **Floating `M0_QB` Island (`is_floating_conductor=True`)**!

Literature References:
  - G. Yeap et al. (TSMC), IEEE IEDM 2019, Paper 36.7 (N5 0.021 um^2 1-1-1 FinFET 6T-SRAM).
  - S. Kang et al. (TASMIT & imec), Proc. SPIE 12496, 124960X (2023) (HV-SEM Multi-Layer See-Through Overlay).
  - P. De Bisschop & E. Hendrickx (imec), Proc. SPIE 10583 / 10957 (EUV M0 T2T Bridge & Line-Break Stochastics).
  - A. De Keersgieter et al. (imec), MEOL Self-Aligned Contact (SAC) Cap Erosion & Gate-to-Contact Short.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vsem_eb_ss.geometry.semiconductor import ChamberBuilder, VolumeRole
from vsem_eb_ss.geometry.shapes import Box
from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume, translation_matrix
from vsem_eb_ss.materials.library import get_material
from vsem_eb_ss.materials.material import GeoMaterial, GeoMixture, MaterialCategory

# Feature tuple: (x0, x1, y0, y1, GeoMedium | None (None => Vacuum gap!), label)
RectFeature = tuple[float, float, float, float, Any, str]


def make_sige25_material() -> GeoMaterial:
    """Epitaxial Si_0.75 Ge_0.25 pMOS S/D alloy."""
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
    )


def _tile_z_layer_boxes(
    parent: GeoVolume,
    layer_prefix: str,
    domain_xy: tuple[float, float, float, float],
    z0: float,
    z1: float,
    bg_med: Any,
    features: list[RectFeature],
) -> int:
    """Partition `[x_min, x_max] x [y_min, y_max] x [z0, z1]` into exact 0-overlap `Box` volumes.

    Later entries in `features` take priority over earlier entries (painter's override),
    and adjacent horizontal cells sharing the exact same `GeoMedium` are merged along X
    to keep the total `Box` count minimal for fast GPU raytracing.
    """
    if z1 <= z0:
        return 0
    xmin, xmax, ymin, ymax = domain_xy
    xs_set = {float(xmin), float(xmax)}
    ys_set = {float(ymin), float(ymax)}
    clipped: list[RectFeature] = []
    for fx0, fx1, fy0, fy1, med, tag in features:
        cx0 = max(xmin, min(xmax, float(fx0)))
        cx1 = max(xmin, min(xmax, float(fx1)))
        cy0 = max(ymin, min(ymax, float(fy0)))
        cy1 = max(ymin, min(ymax, float(fy1)))
        if cx1 - cx0 > 1e-6 and cy1 - cy0 > 1e-6:
            xs_set.add(round(cx0, 5))
            xs_set.add(round(cx1, 5))
            ys_set.add(round(cy0, 5))
            ys_set.add(round(cy1, 5))
            clipped.append((cx0, cx1, cy0, cy1, med, tag))

    xs = sorted(xs_set)
    ys = sorted(ys_set)
    nx_g = len(xs) - 1
    ny_g = len(ys) - 1

    # Assign medium & label per 2D cell (painter's order)
    grid_med: list[list[Any]] = [[bg_med for _ in range(nx_g)] for _ in range(ny_g)]
    grid_tag: list[list[str]] = [["BG" for _ in range(nx_g)] for _ in range(ny_g)]
    for fx0, fx1, fy0, fy1, med, tag in clipped:
        for jy in range(ny_g):
            ym = 0.5 * (ys[jy] + ys[jy + 1])
            if fy0 <= ym <= fy1:
                for ix in range(nx_g):
                    xm = 0.5 * (xs[ix] + xs[ix + 1])
                    if fx0 <= xm <= fx1:
                        grid_med[jy][ix] = med
                        grid_tag[jy][ix] = tag

    # Merge identical horizontal runs first, then merge identical vertical strips across rows!
    row_runs: list[list[tuple[float, float, Any, str]]] = []
    for jy in range(ny_g):
        runs: list[tuple[float, float, Any, str]] = []
        ix = 0
        while ix < nx_g:
            m_cur = grid_med[jy][ix]
            t_cur = grid_tag[jy][ix]
            ix_end = ix + 1
            while ix_end < nx_g and grid_med[jy][ix_end] is m_cur and grid_tag[jy][ix_end] == t_cur:
                ix_end += 1
            runs.append((xs[ix], xs[ix_end], m_cur, t_cur))
            ix = ix_end
        row_runs.append(runs)

    # Merge vertically identical runs `(x0, x1, med, tag)` across consecutive `jy` rows
    active: dict[tuple[float, float, int, str], tuple[float, float, Any, str]] = {}
    boxes_out: list[tuple[float, float, float, float, Any, str]] = []
    for jy in range(ny_g):
        y0_r, y1_r = ys[jy], ys[jy + 1]
        next_active: dict[tuple[float, float, int, str], tuple[float, float, Any, str]] = {}
        current_keys = set()
        for x0_r, x1_r, m_cur, t_cur in row_runs[jy]:
            if m_cur is None:
                continue  # Leave open vacuum pit/void empty!
            key = (x0_r, x1_r, id(m_cur), t_cur)
            current_keys.add(key)
            if key in active:
                prev_y0, _, _, _ = active[key]
                next_active[key] = (prev_y0, y1_r, m_cur, t_cur)
            else:
                next_active[key] = (y0_r, y1_r, m_cur, t_cur)
        for key, (ay0, ay1, amed, atag) in active.items():
            if key not in current_keys:
                boxes_out.append((key[0], key[1], ay0, ay1, amed, atag))
        active = next_active
    for key, (ay0, ay1, amed, atag) in active.items():
        boxes_out.append((key[0], key[1], ay0, ay1, amed, atag))

    meta = {"role": int(VolumeRole.SPECIMEN)}
    for idx, (bx0, bx1, by0, by1, bmed, btag) in enumerate(boxes_out):
        vol = GeoVolume(
            name=f"{layer_prefix}_{btag}_{idx}",
            shape=Box(bx1 - bx0, by1 - by0, z1 - z0),
            medium=bmed,
            metadata=meta,
        )
        parent.add_node(
            vol,
            copy_id=idx,
            transform_4x4=translation_matrix(0.5 * (bx0 + bx1), 0.5 * (by0 + by1), 0.5 * (z0 + z1)),
            metadata=meta,
        )
    return len(boxes_out)


@dataclass
class SRAMMEOLSpecimen:
    """Zero-overlap 3D 6T-SRAM MEOL (Post-Metal-Gate MD + CMD + VG) Specimen (`240 x 220 nm` array)."""

    lx_nm: float = 240.0
    ly_nm: float = 220.0

    @property
    def bottom_z_nm(self) -> float:
        return -145.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("MEOL_Si", get_material("Si"), is_floating_conductor=False)
        sige_med = manager.create_medium("MEOL_SiGe25", make_sige25_material(), is_floating_conductor=False)
        ox_med = manager.create_medium("MEOL_SiO2", get_material("SiO2"))
        sin_med = manager.create_medium("MEOL_Si3N4", get_material("Si3N4"))
        hk_med = manager.create_medium("MEOL_HfO2", get_material("HfO2"))
        w_gnd = manager.create_medium("MEOL_W_Gnd", get_material("W"), is_floating_conductor=False)
        w_flt = manager.create_medium("MEOL_W_FloatingOpenMD", get_material("W"), is_floating_conductor=True)

        hx = 0.5 * self.lx_nm
        hy = 0.5 * self.ly_nm
        dom = (-hx, hx, -hy, hy)
        is_wide = self.lx_nm > 250.0 or self.ly_nm > 240.0
        cell_cxs = [-200.0, 0.0, 200.0] if is_wide else [0.0]
        cell_cys = [-204.0, 0.0, 204.0] if is_wide else [0.0]

        base_fins = [(-76.0, "nMOS"), (-26.0, "pMOS"), (26.0, "pMOS"), (76.0, "nMOS")]
        fin_ys: list[tuple[float, str]] = [
            (cy + yf, mtype) for cy in cell_cys for yf, mtype in base_fins if -hy - 12.0 <= cy + yf <= hy + 12.0
        ]
        gate_xs = sorted({cx + xg for cx in cell_cxs for xg in (-75.0, -25.0, 25.0, 75.0) if -hx - 15.0 <= cx + xg <= hx + 15.0})
        md_xs = sorted({cx + xm for cx in cell_cxs for xm in (-100.0, -50.0, 0.0, 50.0, 100.0) if -hx - 15.0 <= cx + xm <= hx + 15.0})

        # Layer 0: Si Substrate [-145, -95]
        _tile_z_layer_boxes(parent, "L0_Sub", dom, -145.0, -95.0, si_med, [])

        # Layer 1: SiO2 STI + Lower Si Fins [-95, -68]
        f_l1: list[RectFeature] = [(-hx, hx, yf - 4.5, yf + 4.5, si_med, f"Fin_{i}") for i, (yf, _) in enumerate(fin_ys)]
        _tile_z_layer_boxes(parent, "L1_STI", dom, -95.0, -68.0, ox_med, f_l1)

        # Layer 2: FEOL Active Fins + S/D Epi + HKMG W Gates + Staggered CMG Cuts [-68, -24]
        f_l2: list[RectFeature] = []
        for i, (yf, mtype) in enumerate(fin_ys):
            f_l2.append((-hx, hx, yf - 4.5, yf + 4.5, si_med, f"Fin_{i}"))
            epi_m = sige_med if mtype == "pMOS" else si_med
            for xm in md_xs:
                f_l2.append((xm - 10.5, xm + 10.5, yf - 9.5, yf + 9.5, epi_m, "Epi"))
        for xg in gate_xs:
            f_l2.append((xg - 12.5, xg + 12.5, -hy, hy, sin_med, "Spacer"))
            f_l2.append((xg - 8.0, xg + 8.0, -hy, hy, hk_med, "HfO2"))
            f_l2.append((xg - 5.5, xg + 5.5, -hy, hy, w_gnd, "RMG_W"))
        # Staggered 6T-SRAM CMG dielectric cuts across tiled cells
        for cx in cell_cxs:
            for cy in cell_cys:
                for xg_c, cy0, cy1 in [(-75.0, 10.0, 52.0), (-25.0, -52.0, -10.0), (25.0, 10.0, 52.0), (75.0, -52.0, -10.0)]:
                    f_l2.append((cx + xg_c - 8.5, cx + xg_c + 8.5, cy + cy0, cy + cy1, sin_med, "CMG"))

        # MEOL MD lower trench stems landing on S/D Epi (Open-MD DOI #3 at central (0, +76) & peripheral (-200, -128))
        def _md_rects(use_floating_open: bool) -> list[RectFeature]:
            out: list[RectFeature] = []
            for cy in cell_cys:
                for xm in md_xs:
                    rel_x = ((xm + 100.0) % 200.0) - 100.0
                    if abs(abs(rel_x) - 50.0) < 1.0:
                        out.append((xm - 9.0, xm + 9.0, cy - 92.0, cy - 10.0, w_gnd, "MD_Q"))
                        out.append((xm - 9.0, xm + 9.0, cy + 10.0, cy + 92.0, w_gnd, "MD_QB"))
                    else:
                        out.append((xm - 9.0, xm + 9.0, cy - 95.0, cy - 60.0, w_gnd, "MD_BL"))
                        out.append((xm - 9.0, xm + 9.0, cy - 36.0, cy + 36.0, w_gnd, "MD_VDD"))
                        is_open_md = (abs(xm) < 1.0 and abs(cy) < 1.0) or (is_wide and abs(xm + 200.0) < 1.0 and abs(cy + 204.0) < 1.0)
                        if is_open_md:
                            out.append((xm - 9.0, xm + 9.0, cy + 60.0, cy + 95.0, w_flt if use_floating_open else ox_med, "DOI3_OpenMD"))
                        else:
                            out.append((xm - 9.0, xm + 9.0, cy + 60.0, cy + 95.0, w_gnd, "MD_VSS"))
            return out

        f_l2.extend(_md_rects(use_floating_open=False))
        _tile_z_layer_boxes(parent, "L2_FEOL", dom, -68.0, -24.0, ox_med, f_l2)

        # VG Gate Contacts across tiled cells (DOI #5 unlanded excursion at central xg=+25, y=-6)
        vg_specs: list[tuple[float, float, str]] = []
        for cx in cell_cxs:
            for cy in cell_cys:
                is_ctr = abs(cx) < 1.0 and abs(cy) < 1.0
                vg_specs.extend(
                    [
                        (cx - 75.0 + 4.8, cy - 6.0, "VG"),
                        (cx - 25.0 + 4.8, cy + 6.0, "VG"),
                        (cx + 25.0 + (9.8 if is_ctr else 4.8), cy - 6.0, "DOI5_UnlandVG" if is_ctr else "VG"),
                        (cx + 75.0 + 4.8, cy + 6.0, "VG"),
                    ]
                )

        # Layer 3: Subsurface SAC Cap + Buried SAC-Chamfer MD-to-Gate W Short (z = -24..-10 nm)
        f_l3: list[RectFeature] = []
        for xg in gate_xs:
            f_l3.append((xg - 12.5, xg + 12.5, -hy, hy, sin_med, "SAC_Cap"))
        f_l3.extend(_md_rects(use_floating_open=True))
        for vx, vy, vtag in vg_specs:
            f_l3.append((vx - 8.0, vx + 8.0, vy - 8.0, vy + 8.0, w_gnd, vtag))
        # DOI #1: BURIED SAC-Chamfer W Short between MD (+50) and RMG (+75) at y = [-68, -46] nm (plus 2nd buried short in wide FOV)
        f_l3.append((58.0, 74.0, -68.0, -46.0, w_gnd, "DOI1_Buried_SAC_Short"))
        if is_wide:
            f_l3.append((-142.0, -126.0, 136.0, 158.0, w_gnd, "DOI1b_Buried_SAC_Short"))
        # DOI #2: Surface CMD T2T Bridge at x = -50, y = [-11, +11]
        f_l3.append((-58.0, -42.0, -11.0, 11.0, w_gnd, "DOI2_CMD_Bridge"))
        # DOI #4: Pinched MD at x = +50, y = [+36, +66]
        f_l3.append((40.5, 50.5, 36.0, 66.0, ox_med, "DOI4_MD_Pinch"))
        _tile_z_layer_boxes(parent, "L3_SAC_Sub", dom, -24.0, -10.0, ox_med, f_l3)

        # Layer 4: Top MEOL_CMP Surface (z = -10..0 nm — DOI #1 Buried SAC Short is ABSENT at surface!)
        f_l4: list[RectFeature] = []
        for xg in gate_xs:
            f_l4.append((xg - 12.5, xg + 12.5, -hy, hy, sin_med, "SAC_Cap"))
        f_l4.extend(_md_rects(use_floating_open=True))
        for vx, vy, vtag in vg_specs:
            f_l4.append((vx - 8.0, vx + 8.0, vy - 8.0, vy + 8.0, w_gnd, vtag))
        f_l4.append((-58.0, -42.0, -11.0, 11.0, w_gnd, "DOI2_CMD_Bridge"))
        f_l4.append((40.5, 50.5, 36.0, 66.0, ox_med, "DOI4_MD_Pinch"))
        f_l4.append((51.5, 56.5, 40.0, 62.0, None, "DOI4_MD_SeamVoid"))
        _tile_z_layer_boxes(parent, "L4_MEOL_Top", dom, -10.0, 0.0, ox_med, f_l4)
        return manager


@dataclass
class SRAMBEOLM0Specimen:
    """Zero-overlap 3D 6T-SRAM BEOL M0 (6-Track Cu Interconnect over Via + MD + RMG + Fin Stack) Specimen."""

    lx_nm: float = 240.0
    ly_nm: float = 224.0

    @property
    def bottom_z_nm(self) -> float:
        return -170.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("M0_Si", get_material("Si"), is_floating_conductor=False)
        sige_med = manager.create_medium("M0_SiGe25", make_sige25_material(), is_floating_conductor=False)
        ox_med = manager.create_medium("M0_SiO2_ILD", get_material("SiO2"))
        sin_med = manager.create_medium("M0_Si3N4_SAC", get_material("Si3N4"))
        hk_med = manager.create_medium("M0_HfO2", get_material("HfO2"))
        w_gnd = manager.create_medium("M0_W_ViaMDGate", get_material("W"), is_floating_conductor=False)
        cu_gnd = manager.create_medium("M0_Cu_Gnd", get_material("Cu"), is_floating_conductor=False)
        cu_flt = manager.create_medium("M0_Cu_FloatingQB", get_material("Cu"), is_floating_conductor=True)

        hx = 0.5 * self.lx_nm
        hy = 0.5 * self.ly_nm
        dom = (-hx, hx, -hy, hy)
        is_wide = self.lx_nm > 250.0 or self.ly_nm > 240.0
        cell_cxs = [-200.0, 0.0, 200.0] if is_wide else [0.0]
        cell_cys = [-216.0, 0.0, 216.0] if is_wide else [0.0]

        base_fins = [(-76.0, "nMOS"), (-26.0, "pMOS"), (26.0, "pMOS"), (76.0, "nMOS")]
        fin_ys: list[tuple[float, str]] = [
            (cy + yf, mtype) for cy in cell_cys for yf, mtype in base_fins if -hy - 12.0 <= cy + yf <= hy + 12.0
        ]
        gate_xs = sorted({cx + xg for cx in cell_cxs for xg in (-75.0, -25.0, 25.0, 75.0) if -hx - 15.0 <= cx + xg <= hx + 15.0})
        md_xs = sorted({cx + xm for cx in cell_cxs for xm in (-100.0, -50.0, 0.0, 50.0, 100.0) if -hx - 15.0 <= cx + xm <= hx + 15.0})

        # Layer 0: Si Substrate [-170, -130]
        _tile_z_layer_boxes(parent, "S0_Sub", dom, -170.0, -130.0, si_med, [])

        # Layer 1: SiO2 STI + Active Si Fins [-130, -104]
        f_s1: list[RectFeature] = [(-hx, hx, yf - 4.5, yf + 4.5, si_med, f"Fin_{i}") for i, (yf, _) in enumerate(fin_ys)]
        _tile_z_layer_boxes(parent, "S1_STI", dom, -130.0, -104.0, ox_med, f_s1)

        # Layer 2: FEOL Fins + S/D Epi + Vertical RMG W Gates + CMG + Lower MD [-104, -66]
        f_s2: list[RectFeature] = []
        for i, (yf, mtype) in enumerate(fin_ys):
            f_s2.append((-hx, hx, yf - 4.5, yf + 4.5, si_med, f"Fin_{i}"))
            epi_m = sige_med if mtype == "pMOS" else si_med
            for xm in md_xs:
                f_s2.append((xm - 10.5, xm + 10.5, yf - 9.5, yf + 9.5, epi_m, "Epi"))
        for xg in gate_xs:
            f_s2.append((xg - 12.0, xg + 12.0, -hy, hy, sin_med, "Spacer"))
            f_s2.append((xg - 8.0, xg + 8.0, -hy, hy, hk_med, "HfO2"))
            f_s2.append((xg - 5.5, xg + 5.5, -hy, hy, w_gnd, "RMG_W"))
        for cx in cell_cxs:
            for cy in cell_cys:
                for xg_c, cy0, cy1 in [(-75.0, 8.0, 50.0), (-25.0, -50.0, -8.0), (25.0, 8.0, 50.0), (75.0, -50.0, -8.0)]:
                    f_s2.append((cx + xg_c - 8.5, cx + xg_c + 8.5, cy + cy0, cy + cy1, sin_med, "CMG"))

        md_bars: list[RectFeature] = []
        for cy in cell_cys:
            for xm in md_xs:
                rel_x = ((xm + 100.0) % 200.0) - 100.0
                if abs(abs(rel_x) - 50.0) < 1.0:
                    md_bars.append((xm - 9.0, xm + 9.0, cy - 92.0, cy - 10.0, w_gnd, "MD_Q"))
                    md_bars.append((xm - 9.0, xm + 9.0, cy + 10.0, cy + 92.0, w_gnd, "MD_QB"))
                else:
                    md_bars.append((xm - 9.0, xm + 9.0, cy - 108.0, cy - 64.0, w_gnd, "MD_BL"))
                    md_bars.append((xm - 9.0, xm + 9.0, cy - 26.0, cy + 26.0, w_gnd, "MD_VDD"))
                    md_bars.append((xm - 9.0, xm + 9.0, cy + 64.0, cy + 108.0, w_gnd, "MD_BLB"))
        f_s2.extend(md_bars)
        _tile_z_layer_boxes(parent, "S2_FEOL", dom, -104.0, -66.0, ox_med, f_s2)

        # Layer 3: Buried MEOL MD Tops + SAC Cap + Deep VG Via Stems [-66, -46]
        f_s3: list[RectFeature] = []
        for xg in gate_xs:
            f_s3.append((xg - 12.0, xg + 12.0, -hy, hy, sin_med, "SAC"))
        f_s3.extend(md_bars)
        vg_vias: list[tuple[float, float]] = []
        for cx in cell_cxs:
            for cy in cell_cys:
                is_ctr = abs(cx) < 1.0 and abs(cy) < 1.0
                vg_vias.extend([(cx - 75.0 + 4.2, cy - 36.0 - 2.6), (cx - 25.0 + 4.2, cy + 36.0 - 2.6), (cx + 25.0 + 4.2, cy - 36.0 - 2.6)])
                if not is_ctr and not (is_wide and abs(cx + 200.0) < 1.0 and abs(cy - 216.0) < 1.0):
                    vg_vias.append((cx + 75.0 + 4.2, cy + 36.0 - 2.6))
        for vx, vy in vg_vias:
            f_s3.append((vx - 7.5, vx + 7.5, vy - 7.5, vy + 7.5, w_gnd, "VG_Stem"))
        _tile_z_layer_boxes(parent, "S3_MEOL_MD", dom, -66.0, -46.0, ox_med, f_s3)

        # Layer 4: MEOL-to-BEOL VD & VG Via Layer [-46, -22] (with +4.2/-2.6 nm overlay, Open VD DOI #4 & Unlanded VD DOI #5!)
        f_s4: list[RectFeature] = []
        for vx, vy in vg_vias:
            f_s4.append((vx - 7.5, vx + 7.5, vy - 7.5, vy + 7.5, w_gnd, "VG"))
        seen_vd: set[tuple[int, int]] = set()
        for cx in cell_cxs:
            for cy in cell_cys:
                is_ctr = abs(cx) < 1.0 and abs(cy) < 1.0
                is_sec_flt = is_wide and abs(cx + 200.0) < 1.0 and abs(cy - 216.0) < 1.0
                cell_vds = [
                    (-100.0, -108.0, False), (0.0, -108.0, False), (100.0, -108.0, False),
                    (-100.0,  -72.0, False), (0.0,  -72.0, False), (100.0,  -72.0, False),
                    (-50.0,   -36.0, False), (50.0, -36.0, False),
                    (-100.0,    0.0, False), (0.0,    0.0, False), (100.0,    0.0, False),
                    (-50.0,    36.0, False),
                    (-100.0,   72.0, is_ctr),
                    (0.0,      72.0, False), (100.0, 72.0, False),
                    (-100.0,  108.0, False), (0.0,  108.0, False), (100.0,  108.0, False),
                ]
                if not is_ctr and not is_sec_flt:
                    cell_vds.append((50.0, 36.0, False))
                if is_ctr:
                    # Keep exact original single-cell VD set where (+100, -72) was omitted
                    cell_vds = [v for v in cell_vds if not (abs(v[0] - 100.0) < 1.0 and abs(v[1] + 72.0) < 1.0)]
                for xn, yn, is_unland in cell_vds:
                    gx_n, gy_n = cx + xn, cy + yn
                    key_vd = (int(round(gx_n)), int(round(gy_n)))
                    if key_vd in seen_vd:
                        continue
                    seen_vd.add(key_vd)
                    vx = gx_n + 4.2
                    vy = gy_n + (10.5 if is_unland else -2.6)
                    f_s4.append((vx - 7.5, vx + 7.5, vy - 7.5, vy + 7.5, w_gnd, "DOI5_UnlandVD" if is_unland else "VD"))
        _tile_z_layer_boxes(parent, "S4_Vias", dom, -46.0, -22.0, ox_med, f_s4)

        # Layer 5: Top BEOL M0_CMP Horizontal Cu Interconnects [-22, 0] (Pitch = 36 nm, CD = 18 nm, T2T = 18 nm)
        f_s5: list[RectFeature] = []
        seen_rails: set[int] = set()
        for cy in cell_cys:
            for yc_rel, rname in [(-108.0, "M0_VSS"), (-72.0, "M0_BL"), (0.0, "M0_VDD"), (72.0, "M0_BLB"), (108.0, "M0_VSS")]:
                yc = cy + yc_rel
                rk = int(round(yc))
                if rk in seen_rails or yc + 9.0 < -hy or yc - 9.0 > hy:
                    continue
                seen_rails.add(rk)
                f_s5.append((-hx, hx, max(-hy, yc - 9.0), min(hy, yc + 9.0), cu_gnd, rname))

            # Segmented Q track (y = cy - 36 nm) & QB track (y = cy + 36 nm) across cell_cxs
            yq = cy - 36.0
            yqb = cy + 36.0
            for cx in cell_cxs:
                is_ctr = abs(cx) < 1.0 and abs(cy) < 1.0
                is_sec_flt = is_wide and abs(cx + 200.0) < 1.0 and abs(cy - 216.0) < 1.0
                # Q islands: [-112.5+9, -12.5-9] = [-103.5, -21.5] and [-12.5+9, 87.5-9] = [-3.5, 78.5]
                if yq + 9.0 >= -hy and yq - 9.0 <= hy:
                    f_s5.append((cx - 103.5, cx - 21.5, yq - 9.0, yq + 9.0, cu_gnd, "M0_Q"))
                    f_s5.append((cx - 3.5, cx + 78.5, yq - 9.0, yq + 9.0, cu_gnd, "M0_Q"))
                    if not is_wide:
                        f_s5.append((-120.0, -121.5, yq - 9.0, yq + 9.0, cu_gnd, "M0_Q"))
                        f_s5.append((96.5, 120.0, yq - 9.0, yq + 9.0, cu_gnd, "M0_Q"))
                # QB islands: [-78.5, +3.5] and [+21.5, +103.5]
                if yqb + 9.0 >= -hy and yqb - 9.0 <= hy:
                    if not is_wide:
                        f_s5.append((-120.0, -96.5, yqb - 9.0, yqb + 9.0, cu_gnd, "M0_QB_L"))
                    f_s5.append((cx - 78.5, cx + 3.5, yqb - 9.0, yqb + 9.0, cu_gnd, "M0_QB_0"))
                    qb_med = cu_flt if (is_ctr or is_sec_flt) else cu_gnd
                    qb_tag = "DOI4_Floating_M0_QB" if (is_ctr or is_sec_flt) else "M0_QB_1"
                    f_s5.append((cx + 21.5, cx + 103.5, yqb - 9.0, yqb + 9.0, qb_med, qb_tag))
            if is_wide and yq + 9.0 >= -hy and yq - 9.0 <= hy:
                # Boundary end-cap Q/QB segments at ±300 nm
                f_s5.append((296.5, hx, yq - 9.0, yq + 9.0, cu_gnd, "M0_Q_Edge"))
            if is_wide and yqb + 9.0 >= -hy and yqb - 9.0 <= hy:
                f_s5.append((-hx, -296.5, yqb - 9.0, yqb + 9.0, cu_gnd, "M0_QB_Edge"))

        # DOI #1: EUV Stochastic M0 T2T Bridge across cut at x = -112.5, y = -36 nm
        f_s5.append((-122.5, -102.5, -45.0, -27.0, cu_gnd, "DOI1_M0_T2T_Bridge"))
        # DOI #2: EUV Stochastic M0 Line-to-Line Micro-Bridge between VDD (0) & QB (+36) at x = [-62, -46]
        f_s5.append((-62.0, -46.0, 9.0, 27.0, cu_gnd, "DOI2_M0_L2L_Bridge"))
        # DOI #3: EUV M0 Line-Break Open on BL (y = -72 nm) at x = [+14, +38]
        f_s5.append((14.0, 38.0, -81.0, -63.0, ox_med, "DOI3_M0_LineBreak"))

        _tile_z_layer_boxes(parent, "S5_M0_Top", dom, -22.0, 0.0, ox_med, f_s5)
        return manager


def build_sram_chamber_geometry(
    specimen: SRAMMEOLSpecimen | SRAMBEOLM0Specimen,
    *,
    wd_nm: float = 120.0,
    chamber_r_nm: float = 520.0,
    chamber_model: str = "compact",
    verify_overlaps: bool = True,
) -> GeoManager:
    """Wrap `SRAMMEOLSpecimen` or `SRAMBEOLM0Specimen` in a 0-overlap SEM/EBI chamber."""
    import math

    from vsem_eb_ss.geometry.semiconductor import SEMVisionG10ChamberBuilder

    diag_half = 0.5 * math.hypot(float(specimen.lx_nm), float(specimen.ly_nm))
    is_wide = diag_half > 200.0
    eff_wd = max(float(wd_nm), 260.0) if is_wide else float(wd_nm)
    eff_r_ch = max(float(chamber_r_nm), diag_half * 3.0 + 300.0 if is_wide else diag_half * 1.62 + 260.0)
    eff_stage_r = min(0.62 * eff_r_ch, max(300.0, diag_half + 45.0))
    eff_pp_in = max(440.0, diag_half + 28.0) if is_wide else 135.0
    eff_pp_out = min(0.52 * eff_r_ch, max(eff_pp_in + 260.0, 0.50 * eff_r_ch)) if is_wide else min(0.76 * eff_r_ch, max(340.0, 0.65 * eff_r_ch))

    model_key = chamber_model.strip().lower()
    if model_key in ("g10", "g10e", "semvision_g10", "semvision_g10e"):
        pole_h_nm = 34.0 if is_wide else 28.0
        g10 = SEMVisionG10ChamberBuilder(
            working_distance_nm=eff_wd,
            chamber_radius_nm=eff_r_ch,
            wall_thickness_nm=30.0,
            chamber_bottom_z_nm=specimen.bottom_z_nm - 75.0,
            chamber_top_z_nm=eff_wd + pole_h_nm + (180.0 if is_wide else 120.0),
            stage_radius_nm=eff_stage_r,
            stage_thickness_nm=36.0,
            wafer_bottom_z_nm=specimen.bottom_z_nm,
            pole_piece_inner_radius_nm=eff_pp_in,
            pole_piece_outer_radius_nm=eff_pp_out,
            pole_piece_height_nm=pole_h_nm,
            inlens_r_min_frac=0.03 if is_wide else 0.05,
            inlens_r_max_frac=0.92 if is_wide else 0.90,
            bse_n_quadrants=4,
            bse_n_rings=1,
            etd_grid_bias_V=300.0,
            etd_radius_scale=2.8 if is_wide else 2.5,
            low_angle_bse_scale=3.0 if is_wide else 2.8,
            low_angle_bse_radial_frac=0.58 if is_wide else 0.56,
        )
        geo = g10.build(specimen=specimen)
    else:
        pole_h_nm = 18.0
        chamber = ChamberBuilder(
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
        geo = chamber.build(specimen=specimen)
    if verify_overlaps:
        overlaps = geo.check_overlaps()
        if overlaps:
            raise RuntimeError(f"SRAM geometry overlaps detected ({len(overlaps)}): {overlaps[:3]}")
    return geo
