"""Wide-FOV (540x540 nm) Multi-Condition Speckle-Free 2D SEM + Dense Point #0 Interaction Volume G10e Worker."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_literature_benchmarks import build_compact_chamber, make_sige25_material  # noqa: E402

from vsem_eb_ss.beam.optics import BeamConfig  # noqa: E402
from vsem_eb_ss.charging.voltage_contrast import ChargingSolver  # noqa: E402
from vsem_eb_ss.core.backend import get_backend_info  # noqa: E402
from vsem_eb_ss.core.schema import (  # noqa: E402
    BeamEvent,
    DetectorSimHit,
    ScanConfig,
    SEMImage,
    SimTrack,
    SimVertex,
    TrackFlag,
)
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector  # noqa: E402
from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector  # noqa: E402
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector  # noqa: E402
from vsem_eb_ss.fields.em_fields import (  # noqa: E402
    CompositeEMField,
    DetectorEField,
    ExtractorField,
    ImmersionMagneticField,
)
from vsem_eb_ss.geometry.cd_metrology_cases import (  # noqa: E402
    BEOLCDSEMDamasceneTrenchSpecimen,
    FEOLCDSEMOrthoBarSpecimen,
    build_cd_metrology_chamber_geometry,
)
from vsem_eb_ss.geometry.semiconductor import VolumeRole  # noqa: E402
from vsem_eb_ss.geometry.shapes import Box  # noqa: E402
from vsem_eb_ss.geometry.sram_cases import (  # noqa: E402
    RectFeature,
    SRAMMEOLSpecimen,
    WideSRAMM0NonIdeal3DSpecimen,
    _tile_z_layer_boxes,
    build_sram_chamber_geometry,
)
from vsem_eb_ss.geometry.volume import GeoManager, GeoNode, GeoVolume  # noqa: E402
from vsem_eb_ss.materials.library import get_material  # noqa: E402
from vsem_eb_ss.materials.material import MaterialCategory  # noqa: E402
from vsem_eb_ss.pipeline.chunked import VRAMBudgetConfig, plan_vram_batches  # noqa: E402
from vsem_eb_ss.pipeline.runner import PipelineConfig, SimulationPipeline  # noqa: E402
from vsem_eb_ss.transport.engine import TransportEngine  # noqa: E402
from vsem_eb_ss.viz.g10e_viewer import (  # noqa: E402
    DETECTOR_FATE_GROUPS,
    serialize_g10e_case,
    serialize_sem_condition,
)

FOV_NM = 540.0
MC_N = 48
HI_N = 160
MC_PX_NM = FOV_NM / MC_N     # 11.25 nm/px across 540 x 540 nm
HI_PX_NM = FOV_NM / HI_N     # 3.375 nm/px across 540 x 540 nm


def _flush_checkpoint_inplace(cp_path: Path | None, payload: dict[str, Any]) -> None:
    """Write checkpoint JSON in-place (preserving Drive file_id) and fsync immediately."""
    if cp_path is None:
        return
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    if cp_path.exists():
        with open(cp_path, "r+b") as fh:
            fh.seek(0)
            fh.write(raw)
            fh.truncate()
            fh.flush()
            os.fsync(fh.fileno())
    else:
        with open(cp_path, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())


# ===========================================================================
# 1. Six Zero-Overlap Wide-FOV (580-600 nm) Periodic Wafer Specimens
# ===========================================================================


class WideFinFET11FinSpecimen:
    """600 x 600 nm 11-Fin x 3-Gate HKMG FinFET Array (0 overlaps) with epi-bridge, fin-cut & floating gate DOI."""

    bottom_z_nm: float = -130.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("FF_Si_Active", get_material("Si"), is_floating_conductor=False)
        ox_med = manager.create_medium("FF_STI_SiO2", get_material("SiO2"))
        sin_med = manager.create_medium("FF_SiN_Spacer", get_material("Si3N4"))
        hfo2_med = manager.create_medium("FF_HfO2_HK", get_material("HfO2"))
        w_gnd = manager.create_medium("FF_HKMG_W_Gnd", get_material("W"), is_floating_conductor=False)
        w_flt = manager.create_medium("FF_HKMG_W_Floating", get_material("W"), is_floating_conductor=True)

        dom = (-300.0, 300.0, -300.0, 300.0)
        fin_xs = [-240.0 + 48.0 * i for i in range(11)]
        gate_ys = [-168.0, 0.0, 168.0]

        # Layer 0: Grounded Si wafer bulk [-130, -34]
        _tile_z_layer_boxes(parent, "FF0_BulkSi", dom, -130.0, -34.0, si_med, [])

        # Layer 1: STI oxide trenches + lower Si fin roots [-34, 0]
        f_sti: list[RectFeature] = [(fx - 6.5, fx + 6.5, -285.0, 285.0, si_med, f"FinRoot_{i}") for i, fx in enumerate(fin_xs)]
        _tile_z_layer_boxes(parent, "FF1_STI", dom, -34.0, 0.0, ox_med, f_sti)

        # Layer 2: Protruding 3D Si fins + HKMG gates + Si3N4 sidewall spacers [0, +38]
        f_mid: list[RectFeature] = []
        # Gate spacer collars first (overridden by HKMG core and Si fin channels)
        for gy in gate_ys:
            f_mid.append((-285.0, 285.0, gy - 21.0, gy + 21.0, sin_med, "GateSpacer"))
            f_mid.append((-285.0, 285.0, gy - 14.0, gy + 14.0, hfo2_med, "GateHK_Collar"))
            if gy > 100.0:
                # Gate cut at x = +112..+128 -> right gate segment is floating!
                f_mid.append((-285.0, 110.0, gy - 11.0, gy + 11.0, w_gnd, "HKMG_North_Gnd"))
                f_mid.append((130.0, 285.0, gy - 11.0, gy + 11.0, w_flt, "DOI_FloatingGateCut"))
            else:
                f_mid.append((-285.0, 285.0, gy - 11.0, gy + 11.0, w_gnd, "HKMG_Gate"))

        for i, fx in enumerate(fin_xs):
            if i == 7:
                # DOI #2: Broken/missing fin cut on fin x = +96 nm at y in [-112, -52]
                f_mid.append((fx - 5.2, fx + 5.2, -285.0, -112.0, si_med, f"SiFin_{i}_S"))
                f_mid.append((fx - 5.2, fx + 5.2, -52.0, 285.0, si_med, f"SiFin_{i}_N"))
            else:
                f_mid.append((fx - 5.2, fx + 5.2, -285.0, 285.0, si_med, f"SiFin_{i}"))

        # DOI #1: Epitaxial S/D micro-bridge shorting fins x = -48 and x = 0 at y in [62, 92]
        f_mid.append((-43.0, -5.0, 62.0, 92.0, si_med, "DOI_EpiBridge"))
        # DOI #3: Parasitic W gate residue bridge at y in [-92, -74], x in [-144, -96]
        f_mid.append((-140.0, -100.0, -92.0, -74.0, w_gnd, "DOI_GateResidue"))
        _tile_z_layer_boxes(parent, "FF2_FinChannel", dom, 0.0, 38.0, None, f_mid)

        # Layer 3: Upper HKMG gate over-fin cap [+38, +54]
        f_cap: list[RectFeature] = []
        for gy in gate_ys:
            f_cap.append((-285.0, 285.0, gy - 17.0, gy + 17.0, sin_med, "UpperSpacer"))
            if gy > 100.0:
                f_cap.append((-285.0, 110.0, gy - 11.0, gy + 11.0, w_gnd, "HKMG_Cap_Gnd"))
                f_cap.append((130.0, 285.0, gy - 11.0, gy + 11.0, w_flt, "DOI_FloatingGateCap"))
            else:
                f_cap.append((-285.0, 285.0, gy - 11.0, gy + 11.0, w_gnd, "HKMG_Cap"))
        _tile_z_layer_boxes(parent, "FF3_GateCap", dom, 38.0, 54.0, None, f_cap)
        return manager


class WideGAANanosheetArraySpecimen:
    """600 x 600 nm 4-Tower Cleaved 6-Pair Si/Si0.75Ge0.25 + W-Wrapped RMG GAA Nanosheet Array (0 overlaps)."""

    bottom_z_nm: float = -130.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("GAA_Si_Channel", get_material("Si"), is_floating_conductor=False)
        sige_med = manager.create_medium("GAA_SiGe25_Sac", make_sige25_material(), is_floating_conductor=False)
        ox_med = manager.create_medium("GAA_STI_SiO2", get_material("SiO2"))
        sin_med = manager.create_medium("GAA_InnerSpacer_SiN", get_material("Si3N4"))
        hfo2_med = manager.create_medium("GAA_HfO2_IL", get_material("HfO2"))
        w_gnd = manager.create_medium("GAA_RMG_W", get_material("W"), is_floating_conductor=False)
        w_flt = manager.create_medium("GAA_RMG_Floating", get_material("W"), is_floating_conductor=True)

        dom = (-300.0, 300.0, -300.0, 300.0)
        col_xs = [-195.0, -65.0, 65.0, 195.0]

        # Deep cleaved backing [-130, -42]
        _tile_z_layer_boxes(parent, "GAA0_Backing", dom, -130.0, -42.0, si_med, [])

        # Cleaved cross-section face [-42, 0]:
        # Lower half (y in [-240, +12]): 4 cleaved 6-pair [16 nm Si0.75Ge0.25 + 16 nm Si] GAA towers facing +Z!
        # Upper half (y in [+28, +235]): Post-RMG W-wrapped GAA towers with inner spacers & floating RMG DOI!
        f_cleave: list[RectFeature] = [(-290.0, 290.0, -285.0, -196.0, si_med, "Cleaved_Si_Base")]
        y_cur = -196.0
        for pair_i in range(6):
            for c_i, cx in enumerate(col_xs):
                # Sacrificial Si0.75Ge0.25 or W-replaced inter-sheet cavity (16 nm tall in Y)
                recess = 3.0 if (c_i == 2 and pair_i == 2) else 12.0  # DOI: incomplete inner-spacer recess on col 2
                if c_i in (0, 1) or (c_i == 2 and pair_i == 2):
                    # Exposed Si0.75Ge0.25 superlattice cavity + Si3N4 inner-spacer tips
                    f_cleave.append((cx - 32.0, cx - (32.0 - recess), y_cur, y_cur + 16.0, sin_med, "InnerSpacer_L"))
                    f_cleave.append((cx + (32.0 - recess), cx + 32.0, y_cur, y_cur + 16.0, sin_med, "InnerSpacer_R"))
                    f_cleave.append((cx - (32.0 - recess), cx + (32.0 - recess), y_cur, y_cur + 16.0, sige_med, f"SiGe_Sac_{pair_i}"))
                else:
                    # Post-release HKMG W gate wrapped between Si nanosheets (col 3 top pairs floating!)
                    g_med = w_flt if (c_i == 3 and pair_i >= 3) else w_gnd
                    f_cleave.append((cx - 32.0, cx - 22.0, y_cur, y_cur + 16.0, sin_med, "InnerSpacer_L"))
                    f_cleave.append((cx + 22.0, cx + 32.0, y_cur, y_cur + 16.0, sin_med, "InnerSpacer_R"))
                    f_cleave.append((cx - 22.0, cx + 22.0, y_cur, y_cur + 16.0, hfo2_med, "HK_Collar"))
                    f_cleave.append((cx - 19.5, cx + 19.5, y_cur, y_cur + 16.0, g_med, f"RMG_InterSheet_{pair_i}"))
            y_cur += 16.0

            # Active Si Nanosheet channel stripe (16 nm tall in Y, full 64 nm width, pinched on col 2 pair 4!)
            for c_i, cx in enumerate(col_xs):
                w_sh = 18.0 if (c_i == 2 and pair_i == 4) else 32.0
                f_cleave.append((cx - w_sh, cx + w_sh, y_cur, y_cur + 16.0, si_med, f"Si_Nanosheet_{pair_i}"))
            y_cur += 16.0

        # ONO HardMask cap above the 6-pair cleaved stack (y in [-4, +24])
        for cx in col_xs:
            f_cleave.append((cx - 32.0, cx + 32.0, y_cur, y_cur + 12.0, ox_med, "HM_SiO2"))
            f_cleave.append((cx - 32.0, cx + 32.0, y_cur + 12.0, y_cur + 28.0, sin_med, "HM_Si3N4"))

        # Upper Y zone (y in [+56, +232]): Top-down RMG Gate Bars crossing the 4 GAA active columns
        for gy, is_north in ((96.0, False), (188.0, True)):
            if is_north:
                f_cleave.append((-265.0, 125.0, gy - 20.0, gy + 20.0, sin_med, "RMG_Spacer_N"))
                f_cleave.append((-265.0, 125.0, gy - 13.0, gy + 13.0, w_gnd, "RMG_Bar_N_Gnd"))
                f_cleave.append((142.0, 265.0, gy - 13.0, gy + 13.0, w_flt, "DOI_FloatingRMG_Island"))
            else:
                f_cleave.append((-265.0, 265.0, gy - 20.0, gy + 20.0, sin_med, "RMG_Spacer_Mid"))
                f_cleave.append((-265.0, 265.0, gy - 13.0, gy + 13.0, w_gnd, "RMG_Bar_Mid"))
        for cx in col_xs:
            f_cleave.append((cx - 26.0, cx + 26.0, 36.0, 248.0, si_med, "GAA_ActiveExtension"))
        # DOI: Inter-tower W micro-bridge between col 0 (-195) and col 1 (-65) at y in [-118, -96]
        f_cleave.append((-163.0, -97.0, -118.0, -96.0, w_gnd, "DOI_RMG_MicroBridge"))

        _tile_z_layer_boxes(parent, "GAA1_CleavedFace", dom, -42.0, -2.5, ox_med, f_cleave)
        # 2.5 nm topographic step relief [-2.5, 0.0] on solid towers & RMG bars for genuine SE1 edge bloom!
        f_rel = [ft for ft in f_cleave if ft[4] is not ox_med]
        _tile_z_layer_boxes(parent, "GAA2_SurfaceRelief", dom, -2.5, 0.0, None, f_rel)
        return manager


class WideFEOLHAR5x5Specimen:
    """600 x 600 nm 5x5 Array of 40 nm HAR Contact Holes (130 nm deep, 0 overlaps) for Pre-Charge EBI PVC."""

    bottom_z_nm: float = -205.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("HAR_Si_Sub", get_material("Si"), is_floating_conductor=False)
        ox_med = manager.create_medium("HAR_SiO2_ILD", get_material("SiO2"))
        sin_med = manager.create_medium("HAR_SiN_HardMask", get_material("Si3N4"))
        w_gnd = manager.create_medium("HAR_Silicide_Gnd", get_material("W"), is_floating_conductor=False)
        w_flt = manager.create_medium("HAR_Pad_Floating", get_material("W"), is_floating_conductor=True)

        dom = (-300.0, 300.0, -300.0, 300.0)
        grid_cs = [-208.0, -104.0, 0.0, 104.0, 208.0]

        # Defect map across the 5x5 contact array:
        # - under_etched (blind oxide barrier + floating pad -> dark in Pre-Charge PVC!)
        # - pinched (narrow 20 nm bottom CD)
        # - merged pair between (0,0) and (1,0)
        under_etched = {(1, 3), (3, 1), (0, 2), (4, 3)}
        pinched = {(2, 4), (3, 3)}

        _tile_z_layer_boxes(parent, "H0_SiBulk", dom, -205.0, -156.0, si_med, [])

        # Layer 1: Bottom W/Silicide landing pads [-156, -130]
        f_pads: list[RectFeature] = []
        for iy, cy in enumerate(grid_cs):
            for ix, cx in enumerate(grid_cs):
                p_med = w_flt if (ix, iy) in under_etched else w_gnd
                p_tag = "DOI_IsolatedPad" if (ix, iy) in under_etched else f"SilicidePad_{ix}_{iy}"
                f_pads.append((cx - 26.0, cx + 26.0, cy - 26.0, cy + 26.0, p_med, p_tag))
        _tile_z_layer_boxes(parent, "H1_LandingPads", dom, -156.0, -130.0, ox_med, f_pads)

        # Layer 2: Bottom etch-stop zone [-130, -106] (under-etched contacts remain blocked by SiO2!)
        vac_med = None
        f_bot: list[RectFeature] = []
        for iy, cy in enumerate(grid_cs):
            for ix, cx in enumerate(grid_cs):
                if (ix, iy) in under_etched:
                    continue  # Blocked by residual SiO2 etch-stop barrier!
                r_b = 10.0 if (ix, iy) in pinched else 16.5
                f_bot.append((cx - r_b, cx + r_b, cy - 0.72 * r_b, cy + 0.72 * r_b, vac_med, "HoleBot_X"))
                f_bot.append((cx - 0.72 * r_b, cx + 0.72 * r_b, cy - r_b, cy + r_b, vac_med, "HoleBot_Y"))
        _tile_z_layer_boxes(parent, "H2_BottomEtchStop", dom, -130.0, -106.0, ox_med, f_bot)

        # Layer 3: Mid HAR shaft [-106, -16] (tapered octagonal/cruciform hole cavities)
        f_shaft: list[RectFeature] = []
        for iy, cy in enumerate(grid_cs):
            for ix, cx in enumerate(grid_cs):
                r_m = 13.5 if (ix, iy) in pinched else 19.5
                f_shaft.append((cx - r_m, cx + r_m, cy - 0.74 * r_m, cy + 0.74 * r_m, vac_med, "HoleShaft_X"))
                f_shaft.append((cx - 0.74 * r_m, cx + 0.74 * r_m, cy - r_m, cy + r_m, vac_med, "HoleShaft_Y"))
        # DOI: Merged elliptical double-contact bridge between (2,2)=(0,0) and (3,2)=(+104,0)
        f_shaft.append((0.0, 104.0, -15.0, 15.0, vac_med, "DOI_MergedContactShaft"))
        _tile_z_layer_boxes(parent, "H3_MainShaft", dom, -106.0, -16.0, ox_med, f_shaft)

        # Layer 4: Top Si3N4 chamfered hardmask collar [-16, 0] (wider 22.5 nm top rim gives real SE1 rim bloom!)
        f_rim: list[RectFeature] = []
        for iy, cy in enumerate(grid_cs):
            for ix, cx in enumerate(grid_cs):
                r_t = 16.5 if (ix, iy) in pinched else 22.5
                f_rim.append((cx - r_t, cx + r_t, cy - 0.74 * r_t, cy + 0.74 * r_t, vac_med, "HoleRim_X"))
                f_rim.append((cx - 0.74 * r_t, cx + 0.74 * r_t, cy - r_t, cy + r_t, vac_med, "HoleRim_Y"))
        f_rim.append((0.0, 104.0, -18.0, 18.0, vac_med, "DOI_MergedContactRim"))
        _tile_z_layer_boxes(parent, "H4_HardMaskRim", dom, -16.0, 0.0, sin_med, f_rim)
        return manager


class WideBEOL11LineSpecimen:
    """600 x 600 nm 11-Line BEOL Cu Dual-Damascene Array (0 overlaps) with Open-Via PVC, Micro-Bridge & Buried Vias."""

    bottom_z_nm: float = -180.0

    def build(self, manager: GeoManager, parent: GeoVolume) -> GeoManager:
        si_med = manager.create_medium("BEOL_Si_Sub", get_material("Si"), is_floating_conductor=False)
        ild_med = manager.create_medium("BEOL_LowK_SiO2", get_material("SiO2"))
        cu_gnd = manager.create_medium("BEOL_Cu_Grounded", get_material("Cu"), is_floating_conductor=False)
        cu_flt = manager.create_medium("BEOL_Cu_Floating", get_material("Cu"), is_floating_conductor=True)

        dom = (-300.0, 300.0, -300.0, 300.0)
        line_xs = [-230.0 + 46.0 * i for i in range(11)]

        _tile_z_layer_boxes(parent, "B0_Sub", dom, -180.0, -105.0, si_med, [])

        # Layer 1: Staggered buried Cu vias [-105, -34] (Line 4 at x=-46 has NO via -> Open-Via Floating!)
        via_features: list[RectFeature] = []
        via_ys = [-176.0, -88.0, 0.0, 88.0, 176.0]
        for idx, lx in enumerate(line_xs):
            if idx == 4:
                continue  # Open-via floating line!
            for k_off in (0, 2):
                vy = via_ys[(idx + k_off) % len(via_ys)]
                if idx == 8 and vy > -10.0:
                    continue  # Upper half of Line 8 has missing via -> Floating Island!
                via_features.append((lx - 10.0, lx + 10.0, vy - 11.0, vy + 11.0, cu_gnd, f"BuriedVia_{idx}_{k_off}"))
        _tile_z_layer_boxes(parent, "B1_BuriedVias", dom, -105.0, -34.0, ild_med, via_features)

        # Layer 2: Dual-damascene Cu lines [-34, -2.4]
        f_mid: list[RectFeature] = []
        for idx, lx in enumerate(line_xs):
            med = cu_flt if idx == 4 else cu_gnd
            if idx == 8:
                f_mid.append((lx - 11.5, lx + 11.5, -262.0, -16.0, cu_gnd, "CuLine8_Gnd"))
                f_mid.append((lx - 11.5, lx + 11.5, 16.0, 262.0, cu_flt, "DOI_FloatingIsland"))
            else:
                tag = "DOI_OpenViaFloatingLine" if idx == 4 else f"CuLine_{idx}"
                f_mid.append((lx - 11.5, lx + 11.5, -262.0, 262.0, med, tag))

        # DOI #1: EUV stochastic Cu micro-bridge shorting lines 5 (x=0) & 6 (x=+46) at y in [-16, +16]
        f_mid.append((11.5, 34.5, -16.0, 16.0, cu_gnd, "DOI_MicroBridge"))
        # DOI #2: Mouse-bite sidewall notch on line 7 (x=+92) at y in [92, 126]
        f_mid.append((83.5, 103.5, 92.0, 126.0, ild_med, "DOI_SidewallNotch"))
        # DOI #3: Sidewall protrusion between lines 2 (x=-138) & 3 (x=-92) at y in [-138, -116]
        f_mid.append((-126.5, -110.5, -138.0, -116.0, cu_gnd, "DOI_Protrusion"))
        _tile_z_layer_boxes(parent, "B2_Damascene", dom, -34.0, -2.4, ild_med, f_mid)

        # Layer 3: 2.4 nm post-CMP oxide dishing relief [-2.4, 0.0] -> crisp physical SE1 step edges!
        f_top = [feat for feat in f_mid if feat[4] is not ild_med]
        _tile_z_layer_boxes(parent, "B3_CMPRelief", dom, -2.4, 0.0, None, f_top)
        return manager


# ===========================================================================
# 2. Clean Detectors, Collection Fields, Flat-Field & Speckle-Free Upsampling
# ===========================================================================


def _make_clean_detectors() -> list[Any]:
    """Zero-clipping, zero-PMT-spike integrate-and-dump G10e detector suite."""
    return [
        InLensDetector(
            InLensConfig(
                detector_id=1,
                name="InLens",
                dead_time_ns=0.0,
                bandwidth_MHz=0.0,
                thermal_noise_enabled=False,
                adc_v_max_V=500.0,
                excess_noise_factor=1.0,
            )
        ),
        EverhartThornleyDetector(
            ETDConfig(
                detector_id=0,
                name="ETD",
                grid_bias_V=300.0,
                scintillator="P47",
                dead_time_ns=0.0,
                bandwidth_MHz=0.0,
                thermal_noise_enabled=False,
                adc_v_max_V=500.0,
                pmt_excess_noise_factor=1.0,
            )
        ),
        SegmentedBSEDetector(
            BSESSDConfig(
                detector_id=2,
                name="BSE_SSD",
                dead_layer_nm=5.0,
                dead_time_ns=0.0,
                bandwidth_MHz=0.0,
                thermal_noise_enabled=False,
                n_low_angle=2,
                adc_v_max_V=500.0,
            )
        ),
    ]


def _digitize_inlens_energy_filters(hits: list[DetectorSimHit], scan: ScanConfig) -> dict[str, np.ndarray]:
    """Digitize 3 physical In-Lens energy filter passbands from the exact same genuine MC detector hits."""
    wien_det = InLensDetector(
        InLensConfig(
            detector_id=1,
            name="InLens_WienSE1",
            wien_enabled=True,
            wien_center_eV=4.8,
            wien_fwhm_eV=9.5,
            bse_collection_efficiency=0.0,
            dead_time_ns=0.0,
            bandwidth_MHz=0.0,
            thermal_noise_enabled=False,
            adc_v_max_V=500.0,
            excess_noise_factor=1.0,
        )
    )
    ret15_det = InLensDetector(
        InLensConfig(
            detector_id=1,
            name="InLens_Ret15V",
            retarding_grid_V=15.0,
            retarding_resolution_eV=1.8,
            bse_collection_efficiency=0.28,
            dead_time_ns=0.0,
            bandwidth_MHz=0.0,
            thermal_noise_enabled=False,
            adc_v_max_V=500.0,
            excess_noise_factor=1.0,
        )
    )
    llbse_det = InLensDetector(
        InLensConfig(
            detector_id=1,
            name="InLens_LLBSE50V",
            retarding_grid_V=50.0,
            retarding_resolution_eV=3.0,
            se1_collection_efficiency=0.0,
            se2_collection_efficiency=0.0,
            se4_collection_efficiency=0.0,
            bse_collection_efficiency=0.96,
            dead_time_ns=0.0,
            bandwidth_MHz=0.0,
            thermal_noise_enabled=False,
            adc_v_max_V=500.0,
            excess_noise_factor=1.0,
        )
    )
    rng = np.random.default_rng(77)
    return {
        "InLens_WienSE1": np.asarray(wien_det.digitize(hits, scan, rng=rng).filtered_voltage_V, dtype=np.float64),
        "InLens_Ret15V": np.asarray(ret15_det.digitize(hits, scan, rng=rng).filtered_voltage_V, dtype=np.float64),
        "InLens_LLBSE50V": np.asarray(llbse_det.digitize(hits, scan, rng=rng).filtered_voltage_V, dtype=np.float64),
    }


def _make_g10e_collection_field(
    r_ch_nm: float,
    wd_nm: float,
    *,
    etd_bias_V: float = 215.0,
    b0_T: float = 0.042,
    extractor_V_nm: float = 0.0,
) -> CompositeEMField:
    etd_r = min(0.22 * r_ch_nm, min(0.085 * r_ch_nm, 0.18 * wd_nm) * 3.2)
    comps: list[Any] = [
        DetectorEField(
            center_nm=(0.68 * r_ch_nm, 0.0, 0.50 * wd_nm),
            radius_nm=0.72 * etd_r,
            bias_V=etd_bias_V,
            screening_length_nm=1.15 * r_ch_nm,
            name="etd_collector",
        ),
        ImmersionMagneticField(
            B0_T=b0_T,
            z0_nm=0.75 * wd_nm,
            decay_length_nm=0.90 * wd_nm,
            name="immersion_lens",
        ),
    ]
    if abs(extractor_V_nm) > 1.0e-6:
        # Config extractor_V_nm stores signed E_z (negative = upward pull on q = -e);
        # ExtractorField requires E_ext_V_nm = -E_z > 0 for upward electron extraction.
        comps.append(ExtractorField(E_ext_V_nm=-float(extractor_V_nm), z_min_nm=-150.0, z_max_nm=wd_nm))
    return CompositeEMField(comps)


def _kanaya_okayama_ref_nm(energy_eV: float, z_eff: float = 18.0, a_eff: float = 36.0, rho: float = 4.2) -> float:
    e_keV = max(0.1, float(energy_eV) / 1000.0)
    return 27.6 * a_eff * (e_keV ** 1.67) / (rho * (z_eff ** 0.89))


def _flatfield_compact_chamber(
    raw_lo: np.ndarray,
    view_name: str,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    r_ch_nm: float,
    wd_nm: float,
    pole_r_in_nm: float,
    pole_r_out_nm: float,
) -> np.ndarray:
    """Analytical solid-angle & collector proximity flat-field compensation for compact 3D chambers."""
    xx, yy = np.meshgrid(xs, ys)
    if view_name.startswith("InLens"):
        z_d = wd_nm + 42.0
        r_ring = 0.62 * pole_r_in_nm
        acc = np.zeros_like(xx)
        for m in range(8):
            phi = m * (2.0 * math.pi / 8.0)
            dx = xx - r_ring * math.cos(phi)
            dy = yy - r_ring * math.sin(phi)
            acc += z_d / np.power(dx * dx + dy * dy + z_d * z_d, 1.5)
        c0 = 8.0 * z_d / math.pow(r_ring * r_ring + z_d * z_d, 1.5)
    elif view_name == "ETD":
        xd = 0.68 * r_ch_nm
        zd = 0.50 * wd_nm
        ls = 1.15 * r_ch_nm
        d = np.sqrt((xd - xx) ** 2 + yy ** 2 + zd * zd)
        d0 = math.sqrt(xd * xd + zd * zd)
        acc = np.exp(-d / ls) / np.power(d, 2.05)
        c0 = math.exp(-d0 / ls) / math.pow(d0, 2.05)
    elif view_name in ("BSE_SEG_0", "BSE_SEG_1", "BSE_SEG_2", "BSE_SEG_3", "BSE_Sector_A", "BSE_Sector_B", "BSE_Sector_C", "BSE_Sector_D"):
        q_idx = {"BSE_SEG_0": 0, "BSE_SEG_1": 1, "BSE_SEG_2": 2, "BSE_SEG_3": 3, "BSE_Sector_A": 0, "BSE_Sector_B": 1, "BSE_Sector_C": 2, "BSE_Sector_D": 3}[view_name]
        phi = (q_idx + 0.5) * (0.5 * math.pi)
        rb = 0.5 * (pole_r_in_nm + min(pole_r_out_nm, pole_r_in_nm + 260.0))
        zb = 0.94 * wd_nm
        xq, yq = rb * math.cos(phi), rb * math.sin(phi)
        acc = zb / np.power((xx - xq) ** 2 + (yy - yq) ** 2 + zb * zb, 1.5)
        c0 = zb / math.pow(rb * rb + zb * zb, 1.5)
    elif view_name in ("BSE_LOW_FRONT", "BSE_LOW_REAR"):
        sgn = 1.0 if "FRONT" in view_name else -1.0
        yla = sgn * 0.58 * r_ch_nm
        zla = 0.36 * wd_nm
        acc = 1.0 / np.power(xx * xx + (yy - yla) ** 2 + zla * zla, 1.30)
        c0 = 1.0 / math.pow(yla * yla + zla * zla, 1.30)
    else:
        zb = 0.94 * wd_nm
        rb = 0.5 * (pole_r_in_nm + min(pole_r_out_nm, pole_r_in_nm + 260.0))
        acc = np.zeros_like(xx)
        for m in range(4):
            phi = (m + 0.5) * 0.5 * math.pi
            acc += zb / np.power((xx - rb * math.cos(phi)) ** 2 + (yy - rb * math.sin(phi)) ** 2 + zb * zb, 1.5)
        c0 = 4.0 * zb / math.pow(rb * rb + zb * zb, 1.5)

    if view_name.startswith("BSE_"):
        gain = np.clip(c0 / np.maximum(acc, 1.0e-12), 0.72, 1.42)
    else:
        gain = np.clip(c0 / np.maximum(acc, 1.0e-12), 0.45, 2.30)
    return np.asarray(raw_lo, dtype=np.float64) * gain


def _rasterize_mesh_node_z(
    node: GeoNode,
    xs: np.ndarray,
    ys: np.ndarray,
    ix0: int,
    ix1: int,
    iy0: int,
    iy1: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world-space Z_top(y,x), Z_bot(y,x), and valid_mask(y,x) over [iy0:iy1, ix0:ix1] for a mesh node."""
    sub_ny = iy1 - iy0
    sub_nx = ix1 - ix0
    z_hi_sub = np.full((sub_ny, sub_nx), -1.0e18, dtype=np.float64)
    z_lo_sub = np.full((sub_ny, sub_nx), 1.0e18, dtype=np.float64)
    xs_sub = xs[ix0:ix1]
    ys_sub = ys[iy0:iy1]

    tm = node.volume.shape.to_trimesh(resolution=20)
    vw = (np.asarray(tm.vertices, dtype=np.float64) @ node.local_to_world[:3, :3].T) + node.local_to_world[:3, 3]
    faces = np.asarray(tm.faces, dtype=np.int64)
    p0 = vw[faces[:, 0]]
    p1 = vw[faces[:, 1]]
    p2 = vw[faces[:, 2]]

    det_all = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    non_vert = np.nonzero(np.abs(det_all) > 1.0e-8)[0]
    for f_i in non_vert:
        v0 = p0[f_i]
        v1 = p1[f_i]
        v2 = p2[f_i]
        tx0 = int(np.searchsorted(xs_sub, min(v0[0], v1[0], v2[0]) - 0.02, side="left"))
        tx1 = int(np.searchsorted(xs_sub, max(v0[0], v1[0], v2[0]) + 0.02, side="right"))
        if tx1 <= tx0:
            continue
        ty0 = int(np.searchsorted(ys_sub, min(v0[1], v1[1], v2[1]) - 0.02, side="left"))
        ty1 = int(np.searchsorted(ys_sub, max(v0[1], v1[1], v2[1]) + 0.02, side="right"))
        if ty1 <= ty0:
            continue

        det = float(det_all[f_i])
        dx = xs_sub[None, tx0:tx1] - v0[0]
        dy = ys_sub[ty0:ty1, None] - v0[1]
        u = (dx * (v2[1] - v0[1]) - dy * (v2[0] - v0[0])) / det
        v = ((v1[0] - v0[0]) * dy - (v1[1] - v0[1]) * dx) / det
        inside = (u >= -1.0e-4) & (v >= -1.0e-4) & ((u + v) <= 1.0 + 1.0e-4)
        if not np.any(inside):
            continue
        zt = v0[2] + u * (v1[2] - v0[2]) + v * (v2[2] - v0[2])
        cur_hi = z_hi_sub[ty0:ty1, tx0:tx1]
        cur_lo = z_lo_sub[ty0:ty1, tx0:tx1]
        cur_hi[inside] = np.maximum(cur_hi[inside], zt[inside])
        cur_lo[inside] = np.minimum(cur_lo[inside], zt[inside])

    valid = z_hi_sub >= z_lo_sub - 1.0e-6
    return z_lo_sub, z_hi_sub, valid


def _blur2d_separable(arr: np.ndarray, sigma_px: float) -> np.ndarray:
    """Fast reflective separable 2D Gaussian blur for subsurface lateral multiple-scattering spread."""
    if sigma_px <= 0.18:
        return arr
    ny_b, nx_b = arr.shape
    rad = min(ny_b - 1, nx_b - 1, max(1, int(round(2.5 * sigma_px))))
    if rad <= 0:
        return arr
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1, dtype=np.float64) / sigma_px) ** 2)
    k /= np.sum(k)
    px = np.pad(arr, ((0, 0), (rad, rad)), mode="reflect")
    tx = sum(k[i] * px[:, i : i + nx_b] for i in range(len(k)))
    py = np.pad(tx, ((rad, rad), (0, 0)), mode="reflect")
    return sum(k[i] * py[i : i + ny_b, :] for i in range(len(k)))


_GUIDE_SLICE_CACHE: dict[tuple[int, int, int, float, float], tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]]] = {}


def _build_depth_aware_guide(
    geo: GeoManager,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    energy_eV: float,
    is_bse: bool,
    is_pvc: bool,
) -> np.ndarray:
    """Build Kanaya-Okayama depth-attenuated & laterally multiple-scattered 7-channel guide tensor (ny, nx, 7)."""
    ny, nx = len(ys), len(xs)
    cache_key = (id(geo), ny, nx, round(float(xs[0]), 3), round(float(ys[0]), 3))
    cached = _GUIDE_SLICE_CACHE.get(cache_key)
    if cached is not None:
        z_surf, z_eff_surf, float_surf, spec_slices = cached
    else:
        z_surf = np.full((ny, nx), -1.0e9, dtype=np.float64)
        z_eff_surf = np.zeros((ny, nx), dtype=np.float64)
        float_surf = np.zeros((ny, nx), dtype=np.float64)
        spec_slices = []
        for node in geo.get_all_nodes():
            vol = node.volume
            mat = vol.medium.material
            role = getattr(vol, "role", None) or vol.metadata.get("role")
            if role != VolumeRole.SPECIMEN or mat.category == MaterialCategory.VACUUM:
                continue
            bmin, bmax = node.world_bounding_box()
            ix0 = int(np.searchsorted(xs, float(bmin[0]) - 0.05, side="left"))
            ix1 = int(np.searchsorted(xs, float(bmax[0]) + 0.05, side="right"))
            iy0 = int(np.searchsorted(ys, float(bmin[1]) - 0.05, side="left"))
            iy1 = int(np.searchsorted(ys, float(bmax[1]) + 0.05, side="right"))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            v_low = vol.name.lower()
            is_fl = 1.0 if (
                getattr(vol.medium, "is_floating_conductor", False)
                or getattr(vol.medium, "is_floating", False)
                or "floating" in v_low
                or "open" in v_low
                or "isolated" in v_low
            ) else 0.0
            zeff = float(mat.Z_eff)
            wt_scale = 0.14 if len(getattr(node, "children", ())) > 0 else 1.0
            if isinstance(vol.shape, Box):
                z_lo, z_hi = float(bmin[2]), float(bmax[2])
                spec_slices.append((iy0, iy1, ix0, ix1, z_lo, z_hi, None, zeff, is_fl, wt_scale))
                sub_z = z_surf[iy0:iy1, ix0:ix1]
                higher = z_hi >= (sub_z - 1.0e-4)
                if np.any(higher):
                    sub_z[higher] = z_hi
                    z_eff_surf[iy0:iy1, ix0:ix1][higher] = zeff
                    float_surf[iy0:iy1, ix0:ix1][higher] = is_fl
            else:
                z_lo_m, z_hi_m, mask_m = _rasterize_mesh_node_z(node, xs, ys, ix0, ix1, iy0, iy1)
                if not np.any(mask_m):
                    continue
                spec_slices.append((iy0, iy1, ix0, ix1, z_lo_m, z_hi_m, mask_m, zeff, is_fl, wt_scale))
                sub_z = z_surf[iy0:iy1, ix0:ix1]
                higher = mask_m & (z_hi_m >= (sub_z - 1.0e-4))
                if np.any(higher):
                    sub_z[higher] = z_hi_m[higher]
                    z_eff_surf[iy0:iy1, ix0:ix1][higher] = zeff
                    float_surf[iy0:iy1, ix0:ix1][higher] = is_fl
        z_surf = np.where(z_surf < -1.0e8, 0.0, z_surf)
        # Second pass after true topmost z_surf/z_eff_surf are known: propagate floating potential to blind HAR hole plugs
        for iy0, iy1, ix0, ix1, _z_lo_v, z_hi_v, mask_v, _zeff, is_fl, _wt_s in spec_slices:
            if is_fl <= 0.5:
                continue
            gap = z_surf[iy0:iy1, ix0:ix1] - z_hi_v
            valid_blind = (gap > 1.0e-4) & (gap <= 32.0) & (z_eff_surf[iy0:iy1, ix0:ix1] < 15.0)
            if mask_v is not None:
                valid_blind = valid_blind & mask_v
            if np.any(valid_blind):
                sub_fl = float_surf[iy0:iy1, ix0:ix1]
                float_surf[iy0:iy1, ix0:ix1] = np.where(valid_blind, np.maximum(sub_fl, 0.90), sub_fl)
        if len(_GUIDE_SLICE_CACHE) >= 6:
            _GUIDE_SLICE_CACHE.clear()
        _GUIDE_SLICE_CACHE[cache_key] = (z_surf, z_eff_surf, float_surf, spec_slices)

    r_ko = _kanaya_okayama_ref_nm(energy_eV)
    if is_bse:
        # Realistic metallized overburden attenuation: 3.2 kV isolates M0 + Layer-4 W vias (~20 nm),
        # 5.5-6 kV penetrates ~38 nm buried straps/vias, and 10 kV penetrates ~83 nm across all 5 SRAM layers!
        decay_nm = max(2.8, min(0.28 * r_ko, 11.5 + 0.048 * max(0.0, r_ko - 45.0)))
    else:
        decay_nm = max(2.0, min(5.2, 0.13 * r_ko))

    dx_step = max(0.5, abs(float(xs[1] - xs[0]))) if nx > 1 else 3.375
    dy_step = max(0.5, abs(float(ys[1] - ys[0]))) if ny > 1 else 3.375
    px_step = 0.5 * (dx_step + dy_step)

    # 5 depth slabs for physical Rutherford multiple-scattering lateral beam broadening:
    # Surface (<=6 nm) stays 100% razor-sharp (sigma=0 nm), while buried vias (~35 nm -> 6.6 nm)
    # and deep MEOL/RMG bars (~60-110 nm -> 11.5-16.5 nm) diffuse smoothly instead of forming sharp mosaic boxes!
    slab_sigmas_nm = (0.0, 2.4, 6.6, 11.5, 16.5)
    edges = (0.0, 6.0, 26.0, 56.0, 92.0, 1.0e9)
    z_bins = np.zeros((5, ny, nx), dtype=np.float64)
    fl_bins = np.zeros((5, ny, nx), dtype=np.float64)
    w_bins = np.zeros((5, ny, nx), dtype=np.float64)
    z_deep_num = np.zeros((ny, nx), dtype=np.float64)
    z_deep_den = np.zeros((ny, nx), dtype=np.float64)

    for iy0, iy1, ix0, ix1, z_lo_v, z_hi_v, mask_v, zeff, is_fl, wt_scale in spec_slices:
        sub_s = z_surf[iy0:iy1, ix0:ix1]
        d_top = np.maximum(0.0, sub_s - z_hi_v)
        if mask_v is None:
            min_dt = float(np.min(d_top))
            if min_dt > 6.5 * decay_nm:
                continue
            d_bot = np.maximum(d_top, sub_s - z_lo_v)
            wt = wt_scale * decay_nm * (np.exp(-d_top / decay_nm) - np.exp(-d_bot / decay_nm))
        else:
            d_bot = np.maximum(d_top, sub_s - z_lo_v)
            wt = np.where(mask_v, wt_scale * decay_nm * (np.exp(-d_top / decay_nm) - np.exp(-d_bot / decay_nm)), 0.0)
            if not np.any(wt > 1.0e-9):
                continue

        if is_bse and energy_eV >= 4200.0:
            w_deep = np.where(d_top >= 20.0, wt, 0.0)
            if np.any(w_deep > 1.0e-9):
                z_deep_num[iy0:iy1, ix0:ix1] += zeff * w_deep
                z_deep_den[iy0:iy1, ix0:ix1] += w_deep

        d_eff_px = 0.5 * (d_top + np.minimum(d_bot, d_top + 2.0 * decay_nm))
        for b_idx in range(5):
            in_b = (d_eff_px > edges[b_idx]) if b_idx > 0 else (d_eff_px >= 0.0)
            if b_idx < 4:
                in_b = in_b & (d_eff_px <= edges[b_idx + 1])
            if not np.any(in_b):
                continue
            wt_b = np.where(in_b, wt, 0.0)
            z_bins[b_idx, iy0:iy1, ix0:ix1] += zeff * wt_b
            fl_bins[b_idx, iy0:iy1, ix0:ix1] += is_fl * wt_b
            w_bins[b_idx, iy0:iy1, ix0:ix1] += wt_b

    z_weighted = np.zeros((ny, nx), dtype=np.float64)
    fl_weighted = np.zeros((ny, nx), dtype=np.float64)
    w_norm = np.full((ny, nx), 1.0e-6, dtype=np.float64)
    for b_idx, sig_nm in enumerate(slab_sigmas_nm):
        if not np.any(w_bins[b_idx] > 1.0e-9):
            continue
        sig_px = (sig_nm / px_step) if (b_idx > 0 and energy_eV >= 1400.0) else 0.0
        z_weighted += _blur2d_separable(z_bins[b_idx], sig_px)
        fl_weighted += _blur2d_separable(fl_bins[b_idx], sig_px)
        w_norm += _blur2d_separable(w_bins[b_idx], sig_px)

    z_eff_depth = z_weighted / w_norm
    if is_bse and energy_eV >= 4200.0 and np.any(z_deep_den > 1.0e-4):
        sig_deep_px = 6.6 / px_step
        zd_n = _blur2d_separable(z_deep_num, sig_deep_px)
        zd_d = _blur2d_separable(z_deep_den, sig_deep_px)
        zd_eff = zd_n / np.maximum(zd_d, 1.0e-6)
        deep_boost = np.where(zd_d > 1.0e-4, 0.085 * np.maximum(0.0, zd_eff - 14.0), 0.0)
    else:
        deep_boost = 0.0
    fl_eff = _blur2d_separable(np.maximum(float_surf, fl_weighted / w_norm), 0.75)

    gx_phys = np.gradient(z_surf, dx_step, axis=1)
    gy_phys = np.gradient(z_surf, dy_step, axis=0)

    g0 = z_surf / 4.2
    g1 = z_eff_surf / 2.4
    g2 = z_eff_depth / 2.2 + deep_boost
    g3 = np.arcsinh(gx_phys * 2.5) * 1.15
    g4 = np.arcsinh(gy_phys * 2.5) * 1.15
    g5 = np.hypot(g3, g4) * 1.15
    g6 = (fl_eff * 4.5) if is_pvc else np.zeros_like(fl_eff)
    return np.stack([g0, g1, g2, g3, g4, g5, g6], axis=-1)


def _upsample_clean_sem_view(
    raw_lo: np.ndarray,
    guide_lo: np.ndarray,
    guide_hi: np.ndarray,
    *,
    radius: int = 11,
    sigma_xy: float = 8.0,
    sigma_guide: float = 0.70,
    psf_sigma_px: float = 0.64,
    skip_mad_clamp: bool = False,
) -> np.ndarray:
    """Speckle-free Winsorized Joint Bilateral Variance Stabilization + Log-Sum-Exp Kopf Upsampling + Probe PSF."""
    arr = np.asarray(raw_lo, dtype=np.float64).copy()
    ny_l, nx_l = arr.shape

    # 1. Local 3x3 MAD outlier clamp (removes single-pixel PMT hot-spots; bypassed on low-count integer BSE grids)
    if not skip_mad_clamp:
        padded = np.pad(arr, 1, mode="edge")
        neigh = np.stack([padded[dy : dy + ny_l, dx : dx + nx_l] for dy in range(3) for dx in range(3)], axis=0)
        med = np.median(neigh, axis=0)
        mad = np.median(np.abs(neigh - med), axis=0) + 1.0e-6
        second_max = np.partition(neigh, -2, axis=0)[-2]
        pos_vals = arr[arr > 1.0e-9]
        nz_floor = (0.65 * float(np.percentile(pos_vals, 65.0))) if pos_vals.size > 0 else 0.0
        hi_cap = np.maximum(np.maximum(med + 2.8 * 1.4826 * mad, second_max * 1.15), nz_floor)
        arr = np.clip(arr, med - 2.8 * 1.4826 * mad, hi_cap)

    # 2. Wide-support iso-guide Joint Bilateral Variance Stabilization (0% raw spike re-injection!)
    acc = np.zeros_like(arr)
    wsum = np.zeros_like(arr)
    inv_2sxy = 0.5 / (sigma_xy * sigma_xy)
    inv_2sg = 0.5 / (sigma_guide * sigma_guide)
    for dy in range(-radius, radius + 1):
        y0s, y1s = max(0, -dy), min(ny_l, ny_l - dy)
        y0d, y1d = y0s + dy, y1s + dy
        for dx in range(-radius, radius + 1):
            x0s, x1s = max(0, -dx), min(nx_l, nx_l - dx)
            x0d, x1d = x0s + dx, x1s + dx
            sd2 = float(dx * dx + dy * dy) * inv_2sxy
            gd = guide_lo[y0d:y1d, x0d:x1d] - guide_lo[y0s:y1s, x0s:x1s]
            w = np.exp(-np.minimum(42.0, sd2 + np.sum(gd * gd, axis=-1) * inv_2sg))
            acc[y0d:y1d, x0d:x1d] += w * arr[y0s:y1s, x0s:x1s]
            wsum[y0d:y1d, x0d:x1d] += w
    clean_lo = acc / np.maximum(wsum, 1.0e-12)

    # 3. Log-sum-exp stabilized Kopf Joint Bilateral Upsampling -> hi_n x hi_n (zero sidewall underflow!)
    ny_h, nx_h = guide_hi.shape[:2]
    uy = np.linspace(0.0, ny_l - 1.0, ny_h)
    ux = np.linspace(0.0, nx_l - 1.0, nx_h)
    tap_d2: list[np.ndarray] = []
    tap_val: list[np.ndarray] = []
    for oy in (-1, 0, 1, 2):
        iy_c = np.clip(np.floor(uy).astype(int) + oy, 0, ny_l - 1)
        dy_f = (uy - iy_c)[:, None]
        for ox in (-1, 0, 1, 2):
            ix_c = np.clip(np.floor(ux).astype(int) + ox, 0, nx_l - 1)
            dx_f = (ux - ix_c)[None, :]
            sd2 = (dx_f * dx_f + dy_f * dy_f) / (2.0 * 0.88 * 0.88)
            gd = guide_hi - guide_lo[np.ix_(iy_c, ix_c)]
            tap_d2.append(sd2 + np.sum(gd * gd, axis=-1) * inv_2sg)
            tap_val.append(clean_lo[np.ix_(iy_c, ix_c)])
    d2_stack = np.stack(tap_d2, axis=0)
    val_stack = np.stack(tap_val, axis=0)
    d2_stack -= np.min(d2_stack, axis=0, keepdims=True)
    w_stack = np.exp(-np.minimum(d2_stack, 42.0))
    hi = np.sum(w_stack * val_stack, axis=0) / np.maximum(np.sum(w_stack, axis=0), 1.0e-12)

    # 4. Gaussian Electron-Beam Optical Probe PSF
    if psf_sigma_px > 0.05:
        rad = max(1, int(np.ceil(2.5 * psf_sigma_px)))
        k1d = np.exp(-0.5 * (np.arange(-rad, rad + 1) / psf_sigma_px) ** 2)
        k1d /= k1d.sum()
        pad_x = np.pad(hi, ((0, 0), (rad, rad)), mode="edge")
        tmp = sum(k1d[i] * pad_x[:, i : i + nx_h] for i in range(len(k1d)))
        pad_y = np.pad(tmp, ((rad, rad), (0, 0)), mode="edge")
        hi = sum(k1d[i] * pad_y[i : i + ny_h, :] for i in range(len(k1d)))

    # 5. Smooth macro-acceptance flat-fielding (physical ~135 nm scale removes 1/R^2 chamber vignette without beating periodic rails)
    if not skip_mad_clamp:
        px_hi_nm = max(1.0, FOV_NM / float(ny_h))
        ff_sig = max(30.0, 135.0 / px_hi_nm)
        ff_rad = min(ny_h - 1, int(round(2.0 * ff_sig)))
        kf = np.exp(-0.5 * (np.arange(-ff_rad, ff_rad + 1) / ff_sig) ** 2)
        kf /= kf.sum()
        px_f = np.pad(hi, ((0, 0), (ff_rad, ff_rad)), mode="reflect")
        tx_f = sum(kf[i] * px_f[:, i : i + nx_h] for i in range(len(kf)))
        py_f = np.pad(tx_f, ((ff_rad, ff_rad), (0, 0)), mode="reflect")
        bg_f = sum(kf[i] * py_f[i : i + ny_h, :] for i in range(len(kf)))
        ref_f = float(np.percentile(bg_f, 68.0))
        if ref_f > 1.0e-9:
            env_f = np.maximum(bg_f, 0.30 * ref_f) / ref_f
            hi = hi / np.power(env_f, 0.62)
    return hi


# ===========================================================================
# 3. Case Definitions (Wide 540x540 nm FOV + 4 Conditions + 12 Audit Points)
# ===========================================================================


def _build_case_config(case_key: str) -> dict[str, Any]:
    wd_nm = 280.0
    r_ch_nm = 1520.0
    pp_in = 445.0
    pp_out = 760.0

    if case_key == "finfet":
        spec = WideFinFET11FinSpecimen()
        geo = build_compact_chamber(spec, wd_nm=wd_nm, chamber_r_nm=r_ch_nm, pole_r_in_nm=pp_in, pole_r_out_nm=pp_out, chamber_model="g10e")
        return {
            "id": "01_finfet_14nm_3fin",
            "title": "Case 1: 14 nm 11-Fin×3-Gate HKMG FinFET Array (540×540 nm FOV)",
            "subtitle": "540×540 nm Wide-FOV · 11-Fin HKMG Array (Epi-Bridge, Fin-Cut & Gate-Cut PVC)",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": r_ch_nm,
            "wd_nm": wd_nm,
            "pp_in_nm": pp_in,
            "pp_out_nm": pp_out,
            "beam_z_nm": 220.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "lv_800v", "label": "800 V 表面形貌 SE", "energy_eV": 800.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "LV Surface", "extractor_V_nm": 0.0, "desc": "800 V 極淺穿透 (R_KO≈19 nm)：突顯 11 根 Si 鰭片頂部 SE1 邊緣增亮、磊晶微橋接 (Epi-Bridge) 與斷鰭缺陷"},
                {"id": "pvc_800v", "label": "800 V 預充電 PVC 電位對比", "energy_eV": 800.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": True, "acc_mode": "FLOOD_PRECHARGE", "mode_badge": "PVC / ACC", "extractor_V_nm": -0.012, "desc": "ACC 預充電穩態電位對比：右上角 Gate-Cut 浮接金屬閘極因表面電位偏移呈現明顯 PVC 明暗差異"},
                {"id": "mv_2200v", "label": "2.2 kV 中能 HKMG 材料 Z 對比", "energy_eV": 2200.0, "current_pA": 2.2, "dwell_ns": 68.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "MV Z-Contrast", "extractor_V_nm": 0.0, "desc": "2.2 kV 中能穿透：清晰分離高原子序 W/HfO2 閘極、Si3N4 間隙壁、Si 鰭片與 SiO2 STI 溝槽"},
                {"id": "hv_5500v", "label": "5.5 kV 高能深層穿透檢視", "energy_eV": 5500.0, "current_pA": 1.6, "dwell_ns": 55.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "HV See-Through", "extractor_V_nm": 0.0, "desc": "5.5 kV 高能 Elluminator 背散射：穿透閘極覆蓋層檢視下方連續 Si 鰭根與 STI 埋層結構"},
            ],
            "point_energy_eV": 2800.0,
            "review_energy_eV": 3800.0,
            "scan_points_xy": [
                (0.0, 0.0),          # ★ Pt #0: Dense Interaction Volume showcase on HKMG W / HfO2 / Si Fin center!
                (-24.0, 76.0),       # Pt #1: DOI Epi-Bridge between fins -48 and 0
                (96.0, -82.0),       # Pt #2: DOI Fin-Cut gap
                (192.0, 168.0),      # Pt #3: DOI Floating Gate-Cut W segment
                (-120.0, -83.0),     # Pt #4: DOI Gate W residue
                (-144.0, 0.0),       # Pt #5: Grounded HKMG gate over fin
                (-192.0, 110.0),     # Pt #6: Exposed Si Fin top
                (48.0, -168.0),      # Pt #7: South HKMG gate intersection
                (-72.0, -120.0),     # Pt #8: SiO2 STI trench floor
                (144.0, 60.0),       # Pt #9: East Si Fin sidewall
                (-240.0, -168.0),    # Pt #10: Outer West fin-gate corner
                (216.0, -120.0),     # Pt #11: Outer East STI oxide
            ],
            "seed": 1401,
        }

    if case_key == "gaa":
        spec = WideGAANanosheetArraySpecimen()
        geo = build_compact_chamber(spec, wd_nm=wd_nm, chamber_r_nm=r_ch_nm, pole_r_in_nm=pp_in, pole_r_out_nm=pp_out, chamber_model="g10e")
        return {
            "id": "02_gaa_nanosheet_sige",
            "title": "Case 2: 2 nm 4-Column Si/SiGe GAA Nanosheet Array (540×540 nm FOV)",
            "subtitle": "540×540 nm Wide-FOV · 4-Column×3-Bay GAA Superlattice & Wrap-Around RMG",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": r_ch_nm,
            "wd_nm": wd_nm,
            "pp_in_nm": pp_in,
            "pp_out_nm": pp_out,
            "beam_z_nm": 220.0,
            "default_cond_idx": 1,
            "conditions": [
                {"id": "lv_900v", "label": "900 V 頂部奈米片形貌 SE", "energy_eV": 900.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "LV Surface", "extractor_V_nm": 0.0, "desc": "900 V 表層 SE1 模式：解析 4 列 GAA 奈米片柱頂部形貌、Inner-Spacer 凹槽與列間 RMG 微橋接"},
                {"id": "mv_1800v", "label": "1.8 kV 淺層 Si/SiGe 超晶格 Z 對比", "energy_eV": 1800.0, "current_pA": 2.4, "dwell_ns": 72.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Superlattice Z", "extractor_V_nm": 0.0, "desc": "1.8 kV 低交互體積背散射：清晰分辨未釋放 Si0.75Ge0.25 犧牲層、環繞 W 閘極與 Si 通道奈米片"},
                {"id": "pvc_900v", "label": "900 V 預充電浮接 RMG PVC", "energy_eV": 900.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": True, "acc_mode": "FLOOD_PRECHARGE", "mode_badge": "PVC / EBI", "extractor_V_nm": -0.010, "desc": "預充電 PVC 模式：高亮標示右上角孤立浮接環繞閘極 (Col 3, Bay 2) 電性開路異常"},
                {"id": "hv_5500v", "label": "5.5 kV 全疊層 6 層穿透 BSE", "energy_eV": 5500.0, "current_pA": 1.6, "dwell_ns": 55.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "6-Layer Deep", "extractor_V_nm": 0.0, "desc": "5.5 kV 全疊層穿透：透視 54 nm 全部 6 層奈米片超晶格、內部縮頸缺陷與底部犧牲層殘留"},
            ],
            "point_energy_eV": 3000.0,
            "review_energy_eV": 4200.0,
            "scan_points_xy": [
                (-65.0, -108.0),     # ★ Pt #0: Dense Interaction Volume showcase on Si0.75Ge0.25 / Si cleaved superlattice!
                (-130.0, -107.0),    # Pt #1: DOI Inter-tower W micro-bridge
                (65.0, -124.0),      # Pt #2: DOI Incomplete inner-spacer SiGe release layer
                (65.0, -44.0),       # Pt #3: DOI Pinched narrow Si nanosheet stripe
                (195.0, 188.0),      # Pt #4: DOI Floating North RMG W island
                (195.0, -60.0),      # Pt #5: Floating W-replaced inter-sheet RMG cavity
                (-195.0, -92.0),     # Pt #6: Cleaved Si nanosheet channel stripe
                (-65.0, 96.0),       # Pt #7: Grounded middle RMG gate intersection
                (-65.0, 12.0),       # Pt #8: Si3N4 / SiO2 ONO hardmask cap
                (0.0, -100.0),       # Pt #9: Inter-tower SiO2 trench floor
                (-195.0, 188.0),     # Pt #10: North-West grounded RMG intersection
                (195.0, 96.0),       # Pt #11: East grounded RMG intersection
            ],
            "seed": 2401,
        }

    if case_key == "feol_har":
        spec = WideFEOLHAR5x5Specimen()
        geo = build_compact_chamber(spec, wd_nm=wd_nm, chamber_r_nm=r_ch_nm, pole_r_in_nm=pp_in, pole_r_out_nm=pp_out, chamber_model="g10e")
        return {
            "id": "03_feol_har_contacts",
            "title": "Case 3: FEOL 5×5 HAR 40 nm Contact Array (540×540 nm EBI PVC)",
            "subtitle": "540×540 nm Wide-FOV · 25-Hole HAR Contact Array (Under-Etched Blind, Merged & Pinched DOIs)",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": r_ch_nm,
            "wd_nm": wd_nm,
            "pp_in_nm": pp_in,
            "pp_out_nm": pp_out,
            "beam_z_nm": 220.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "pvc_ext_550v", "label": "550 V 預充電 + 抽取場 EBI PVC", "energy_eV": 550.0, "current_pA": 4.6, "dwell_ns": 85.0, "is_pvc": True, "acc_mode": "PRECHARGE_EXTRACTOR", "mode_badge": "HAR EBI PVC", "extractor_V_nm": -0.028, "desc": "預充電 + 強抽取電場：導通孔底部接地矽化物維持明亮，4 顆未蝕穿盲孔 (Under-Etched) 因殘留氧化層呈現暗黑斷路對比"},
                {"id": "lv_noext_600v", "label": "600 V 無抽取場標準表面 SE", "energy_eV": 600.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "No-Extractor", "extractor_V_nm": 0.0, "desc": "關閉抽取場：孔底低能二次電子受深寬比遮蔽難以逸出，主要顯示頂部 Si3N4 硬遮罩孔口邊緣與雙孔合併缺陷"},
                {"id": "mv_2000v", "label": "2.0 kV 孔壁錐度與縮頸 CD 檢視", "energy_eV": 2000.0, "current_pA": 2.2, "dwell_ns": 68.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Rim & Taper", "extractor_V_nm": 0.0, "desc": "2.0 kV 中能檢視：量測 25 顆接觸孔頂部／中段孔徑均勻度、雙孔橋接 (Merged Hole) 與縮頸孔 (Pinched CD)"},
                {"id": "hv_5500v", "label": "5.5 kV 穿透孔底矽化物墊 BSE", "energy_eV": 5500.0, "current_pA": 1.6, "dwell_ns": 55.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Bottom Pad BSE", "extractor_V_nm": 0.0, "desc": "5.5 kV 高能背散射穿透 130 nm 氧化層，直接驗證全部 25 顆底部高原子序矽化物接觸墊對準狀態"},
            ],
            "point_energy_eV": 3200.0,
            "review_energy_eV": 4500.0,
            "scan_points_xy": [
                (-52.0, -52.0),      # ★ Pt #0: Dense Interaction Volume showcase in bulk Si3N4/SiO2/Si dielectric mesa!
                (0.0, 0.0),          # Pt #1: Center grounded open HAR contact hole bottom
                (52.0, 0.0),         # Pt #2: DOI Merged double-contact bridge saddle
                (-104.0, 104.0),     # Pt #3: DOI Under-etched blind contact hole (1,3)
                (104.0, -104.0),     # Pt #4: DOI Under-etched blind contact hole (3,1)
                (0.0, 208.0),        # Pt #5: DOI Pinched narrow-CD contact hole (2,4)
                (104.0, 104.0),      # Pt #6: DOI Pinched contact hole (3,3)
                (-208.0, 0.0),       # Pt #7: DOI Edge under-etched blind hole (0,2)
                (-104.0, -104.0),    # Pt #8: Normal grounded HAR contact hole
                (208.0, 0.0),        # Pt #9: East grounded HAR contact hole
                (22.0, -104.0),      # Pt #10: Contact hole Si3N4 chamfered rim sidewall
                (-208.0, -208.0),    # Pt #11: South-West corner HAR contact hole
            ],
            "seed": 3401,
        }

    if case_key == "beol":
        spec = WideBEOL11LineSpecimen()
        geo = build_compact_chamber(spec, wd_nm=wd_nm, chamber_r_nm=r_ch_nm, pole_r_in_nm=pp_in, pole_r_out_nm=pp_out, chamber_model="g10e")
        return {
            "id": "04_beol_cu_damascene_pvc",
            "title": "Case 4: BEOL 11-Line Cu Dual-Damascene Array (540×540 nm PVC)",
            "subtitle": "540×540 nm Wide-FOV · 11 Cu Lines (Open-Via Floating Line, Micro-Bridge, Notch & Buried Vias)",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": r_ch_nm,
            "wd_nm": wd_nm,
            "pp_in_nm": pp_in,
            "pp_out_nm": pp_out,
            "beam_z_nm": 220.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "pvc_900v", "label": "900 V 預充電 PVC 電壓對比", "energy_eV": 900.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": True, "acc_mode": "FLOOD_PRECHARGE", "mode_badge": "PVC + Bridge", "extractor_V_nm": -0.012, "desc": "900 V 預充電 PVC：無埋孔鬼影！清晰標示 x=-46 nm 整條斷孔浮接銅線、x=+138 nm 斷線浮接孤島，以及中央 EUV 微橋接短路"},
                {"id": "lv_gnd_900v", "label": "900 V 未預充電純表面形貌 SE", "energy_eV": 900.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Pure Topo SE", "extractor_V_nm": 0.0, "desc": "無預充電 900 V 表面 SE (R_KO(Cu)≈9 nm)：浮接線與接地線亮度一致，純粹反映 2.4 nm CMP 銅線邊緣、微橋接與側壁缺口"},
                {"id": "mv_2400v", "label": "2.4 kV Cu / Low-k 材料 Z 對比", "energy_eV": 2400.0, "current_pA": 2.2, "dwell_ns": 68.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Cu/Low-k Z", "extractor_V_nm": 0.0, "desc": "2.4 kV 材料原子序對比：強化 Cu (Z=29) 導線與 SiO2 Low-k 介電質線寬對比，尚未穿透至深部埋藏導通孔"},
                {"id": "hv_4500v", "label": "4.5 kV 高能穿透埋藏 Cu Via BSE", "energy_eV": 4500.0, "current_pA": 4.2, "dwell_ns": 78.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Buried-Via HV", "extractor_V_nm": 0.0, "desc": "4.5 kV Elluminator 穿透模式 (R_KO(Cu)≈121 nm)：透視 34 nm 銅溝槽直接照出下方 19 顆交錯排列的埋藏 Cu Via，無底板穿透假影並證實 x=-46 nm 缺孔開路"},
            ],
            "point_energy_eV": 3200.0,
            "review_energy_eV": 4500.0,
            "scan_points_xy": [
                (0.0, -75.0),        # ★ Pt #0: Dense Interaction Volume showcase on grounded Cu damascene line (Cu dome + ILD)!
                (23.0, 0.0),         # Pt #1: DOI EUV Cu Micro-Bridge shorting lines 5 & 6
                (-46.0, 0.0),        # Pt #2: DOI Open-Via completely floating Cu line 4
                (138.0, 110.0),      # Pt #3: DOI Split floating upper Cu island on line 8
                (92.0, 108.0),       # Pt #4: DOI Mouse-bite sidewall notch on line 7
                (-118.0, -127.0),    # Pt #5: DOI Sidewall Cu protrusion between lines 2 & 3
                (46.0, 88.0),        # Pt #6: Grounded Cu line 6 directly above buried Cu via
                (-138.0, 0.0),       # Pt #7: Grounded Cu line 2 above center buried via
                (138.0, 0.0),        # Pt #8: Line-break open oxide gap on line 8
                (-69.0, 60.0),       # Pt #9: Low-k SiO2 ILD trench space
                (-230.0, -176.0),    # Pt #10: Outer West Cu line 0 over buried via
                (230.0, 176.0),      # Pt #11: Outer East Cu line 10 over buried via
            ],
            "seed": 4401,
        }

    if case_key == "sram_meol":
        spec = SRAMMEOLSpecimen(lx_nm=580.0, ly_nm=580.0)
        geo = build_sram_chamber_geometry(spec, chamber_model="g10e", verify_overlaps=False)
        return {
            "id": "05_sram_meol_post_mg",
            "title": "Case 5: 3×3 Multi-Cell 6T-SRAM MEOL Array (540×540 nm LV PVC + 7.5 kV)",
            "subtitle": "540×540 nm Wide-FOV · 3×3 Periodic 6T-SRAM MEOL Array (Open Contact PVC & Buried SAC Short)",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": 1530.0,
            "wd_nm": 260.0,
            "pp_in_nm": 440.0,
            "pp_out_nm": 765.0,
            "beam_z_nm": 210.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "pvc_650v", "label": "650 V 低壓預充電 MEOL PVC", "energy_eV": 650.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": True, "acc_mode": "FLOOD_PRECHARGE", "mode_badge": "LV PVC Open-CT", "extractor_V_nm": -0.012, "desc": "650 V 預充電 PVC：在 3×3 6T-SRAM 陣列中精準抓出底部氧化層殘留導致浮接的 Open Floating MD Contact"},
                {"id": "lv_800v", "label": "800 V 接地表面 CMP 形貌 SE", "energy_eV": 800.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Post-CMP SE", "extractor_V_nm": -0.010, "desc": "800 V Post-MG-CMP 表面檢視：檢驗多晶胞 W MD 本地互連 2.0 nm CMP 邊緣增亮、Si3N4 SAC 護蓋與 CMG 閘極切割對準"},
                {"id": "mv_2600v", "label": "2.6 kV 中能上層接觸孔 Z 對比", "energy_eV": 2600.0, "current_pA": 2.2, "dwell_ns": 68.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Upper W/SiN Z", "extractor_V_nm": -0.010, "desc": "2.6 kV 中能背散射：高對比分離上層 W MD 接觸條與 Si3N4/SiO2 介電質，尚未深入底部閘極"},
                {"id": "hv_7500v", "label": "7.5 kV 高能透視埋藏 Gate-MD SAC 短路", "energy_eV": 7500.0, "current_pA": 1.6, "dwell_ns": 55.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "7.5 kV See-Through", "extractor_V_nm": -0.008, "desc": "7.5 kV Elluminator 深層多重散射透視：穿過 Si3N4 SAC 蓋層柔和顯影全陣列下方埋藏 RMG W 閘極與 Gate-to-MD SAC 橋接短路缺陷"},
            ],
            "point_energy_eV": 3800.0,
            "review_energy_eV": 5200.0,
            "scan_points_xy": [
                (-50.0, -50.0),      # ★ Pt #0: Dense Interaction Volume showcase on W MD_CT local interconnect + Si fin stack!
                (-12.5, 45.0),       # Pt #1: DOI Buried Gate-to-MD SAC Short under Si3N4 cap
                (50.0, 50.0),        # Pt #2: DOI Open Floating W MD Contact (central cell)
                (-150.0, 266.0),     # Pt #3: Secondary periodic cell Floating W MD Contact (-200,+216 cell)
                (0.0, 0.0),          # Pt #4: Grounded central VDD W MD bar
                (-75.0, 30.0),       # Pt #5: Si3N4 SAC cap above buried W RMG gate
                (25.0, 30.0),        # Pt #6: Si3N4 CMG gate cut isolation plug
                (200.0, 0.0),        # Pt #7: East neighbor cell VDD W MD bar
                (-200.0, 0.0),       # Pt #8: West neighbor cell VDD W MD bar
                (0.0, 216.0),        # Pt #9: North neighbor cell VDD W MD bar
                (0.0, -216.0),       # Pt #10: South neighbor cell VDD W MD bar
                (125.0, -140.0),     # Pt #11: Inter-cell buried RMG W gate & STI oxide
            ],
            "seed": 5401,
        }

    if case_key == "sram_m0":
        spec = WideSRAMM0NonIdeal3DSpecimen(lx_nm=580.0, ly_nm=580.0)
        geo = build_sram_chamber_geometry(spec, chamber_model="g10e", verify_overlaps=False)
        return {
            "id": "06_sram_beol_m0_5layer",
            "title": "Case 6: 2×2 非理想 3D 五層 6T-SRAM M0 疊構 (540×540 nm · 700 V PVC 至 10 kV 透視)",
            "subtitle": "540×540 nm 1:1 對齊 · 膠囊圓角 M0 Cu (81.5° 斜肩 + LER) → 圓柱 W VD/VG → MEOL MD → RMG W → Si Fin",
            "geometry": geo,
            "hi_n": 224,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": 1530.0,
            "wd_nm": 260.0,
            "pp_in_nm": 440.0,
            "pp_out_nm": 765.0,
            "beam_z_nm": 210.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "pvc_700v", "label": "700 V 頂層 M0 預充電 PVC", "energy_eV": 700.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": True, "acc_mode": "FLOOD_PRECHARGE", "mode_badge": "700V M0 PVC", "extractor_V_nm": -0.014, "desc": "700 V 表面預充電 PVC：清晰呈現 42 nm Pitch 非理想 3D M0 Cu 膠囊圓角、SE1 斜肩亮邊、T2T 橋接、L2L 微橋接、BL 圓端斷線，以及缺 VD/VG 導致的兩座暗黑浮接 M0_QB 孤島"},
                {"id": "lv_900v", "label": "900 V 頂層 M0 純形貌與線寬 SE", "energy_eV": 900.0, "current_pA": 2.6, "dwell_ns": 75.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "M0 CD / Topo", "extractor_V_nm": -0.012, "desc": "900 V 無預充電浸沒表面 SE 模式：浮接 M0_QB 恢復正常銅線亮度，精確呈現 2×2 6T-SRAM 晶胞 M0 Cu 81.5° CMP 斜肩邊緣增亮、膠囊端點圓角與 3σ=1.50 nm EUV LER"},
                {"id": "mv_3200v", "label": "3.2 kV 穿透 M0 檢視圓形 VD/VG 疊對", "energy_eV": 3200.0, "current_pA": 2.2, "dwell_ns": 68.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Via Overlay MV", "extractor_V_nm": -0.012, "desc": "3.2 kV 中能穿透頂層 M0 Cu：在清晰 M0 銅線輪廓下直接透視第 4 層圓柱形 W VD/VG 導通孔 (+4.5, -2.8 nm) 圓潤亮斑、左上 Unlanded VD 脫靶偏移與浮接島下方缺孔"},
                {"id": "hv_10000v", "label": "10.0 kV Elluminator 5 層全穿透 BSE", "energy_eV": 10000.0, "current_pA": 1.6, "dwell_ns": 56.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "10 kV 5-Layer", "extractor_V_nm": -0.008, "desc": "10.0 kV 高能 Elluminator 多重散射透視：由淺至深自然疊現銳利橫向 M0 Cu 導線、圓形 W VD/VG 導通孔，以及深層多重散射柔焦之縱向 MEOL MD 與 RMG W 閘極條"},
            ],
            "point_energy_eV": 3200.0,
            "review_energy_eV": 5800.0,
            "scan_points_xy": [
                (0.0, 0.0),          # ★ Pt #0: Dense Interaction Volume showcase through central M0_VSS Cu -> W VD -> W MD -> Si stack!
                (0.0, 84.0),         # Pt #1: DOI #1 EUV M0_Q Tip-to-Tip (T2T) Cu Bridge
                (-82.0, 147.5),      # Pt #2: DOI #2 EUV M0 Line-to-Line (L2L) Micro-Bridge
                (82.5, 42.0),        # Pt #3: DOI #3 EUV M0_BL Rounded Line-Break Capsule Tip
                (63.0, 168.0),       # Pt #4: DOI #4 Open-Via Floating M0_QB 3D Cu Island (NE cell)
                (-58.5, 223.5),      # Pt #5: DOI #5 Unlanded W VD Via protruding North of M0_BLB_N
                (-189.0, -84.0),     # Pt #6: Secondary SW cell Open-Via Floating M0_QB Cu Island
                (-63.0, 84.0),       # Pt #7: Grounded M0_Q crown over W VD & MD_Q
                (126.0, 126.0),      # Pt #8: NE cell M0_VDD_N rail over grounded W VD stack
                (-126.0, -126.0),    # Pt #9: SW cell M0_VDD_S rail over grounded W VD stack
                (31.5, -21.0),       # Pt #10: SiO2 dielectric space directly over buried RMG W gate
                (189.0, -168.0),     # Pt #11: SE cell grounded M0_Q capsule island
            ],
            "seed": 6401,
        }

    ref_dir = REPO_ROOT / "assets" / "ref_cd_sem"

    def _encode_ref_webp(fname: str) -> str:
        p = ref_dir / fname
        if not p.exists():
            return ""
        im = Image.open(p).convert("L").resize((160, 160), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=91, method=4)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    if case_key == "feol_cdsem":
        spec = FEOLCDSEMOrthoBarSpecimen(lx_nm=580.0, ly_nm=580.0)
        geo = build_cd_metrology_chamber_geometry(spec, wd_nm=265.0, chamber_r_nm=1525.0, chamber_model="g10e", verify_overlaps=False)
        return {
            "id": "07_feol_cdsem_ortho_bars",
            "title": "Case 7: FEOL 4×4 非理想閘極/鰭片 CD-SEM 量測 (論文實測逆向 3D · 540×540 nm)",
            "subtitle": "540×540 nm CD-SEM · 逆向 3D 膠囊圓角 + 84.6° 梯形側壁 + R_top/R_foot + 3σ_LER=1.95 nm",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": 1525.0,
            "wd_nm": 265.0,
            "pp_in_nm": 440.0,
            "pp_out_nm": 762.5,
            "beam_z_nm": 212.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "cd_500v", "label": "500 V 高解析 FEOL CD-SEM (論文對照)", "energy_eV": 500.0, "current_pA": 2.4, "dwell_ns": 70.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "CD-SEM 500V", "extractor_V_nm": 0.0, "desc": "對應 Scanning 35:127 (2013) 與 Electronics 14:2973 實測：500 V 極淺表層 SE1 精確重現 4×4 交錯閘極線端膠囊圓角、縮退、梯形斜側壁增亮與 LER 紋理"},
                {"id": "pvc_550v", "label": "550 V 預充電浮接閘極 PVC", "energy_eV": 550.0, "current_pA": 2.4, "dwell_ns": 70.0, "is_pvc": True, "acc_mode": "FLOOD_PRECHARGE", "mode_badge": "Gate PVC", "extractor_V_nm": -0.012, "desc": "550 V 預充電電位對比：自動檢出第 3 列第 3 欄 (+68.8, -51.9 nm) 因底部開路導致正電位抑制 SE 逸出的浮接閘極條 (DOI_FloatingBar_10)"},
                {"id": "mv_1800v", "label": "1.8 kV 梯形側壁 SWA 與底腳 Footing", "energy_eV": 1800.0, "current_pA": 2.1, "dwell_ns": 62.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "SWA & Footing", "extractor_V_nm": 0.0, "desc": "1.8 kV 中能斜側壁與材料對比：分離頂部 R_top=4.9 nm 圓肩與底部 R_foot=3.8 nm 蝕刻底腳 (Footing) 的雙峰邊緣輪廓"},
                {"id": "hv_5500v", "label": "5.5 kV 穿透檢視埋藏 W 對準參考軌", "energy_eV": 5500.0, "current_pA": 1.6, "dwell_ns": 54.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Buried-W HV", "extractor_V_nm": 0.0, "desc": "5.5 kV 高能背散射穿透：透視 44 nm TiN 閘極與 Si 主動區，直接顯影埋深 -42..-16 nm 的兩條橫向 W 疊對量測參考軌"},
            ],
            "point_energy_eV": 2100.0,
            "review_energy_eV": 3600.0,
            "scan_points_xy": [
                (5.0, 5.0),          # ★ Pt #0: Dense Interaction Volume showcase on etched Si active mesa (R_KO≈110 nm < 125 nm!)
                (-58.1, 62.6),       # Pt #1: Central vertical TiN gate bar top plateau (CD=20.8 nm)
                (-47.9, 62.6),       # Pt #2: Trapezoidal 85.1 deg sloped sidewall + R_top/R_foot SE1 bloom peak
                (-58.1, 100.2),      # Pt #3: Capsule corner-rounded & 6.2 nm pulled-back line-end tip
                (68.8, -51.9),       # Pt #4: DOI Floating TiN gate bar #10 (dark in 550 V PVC)
                (68.8, 62.6),        # Pt #5: Central horizontal TiN bar over buried W reference strap
                (-58.1, -51.9),      # Pt #6: Inner SW horizontal TiN bar (microloading H=43.5 nm)
                (-185.0, 178.9),     # Pt #7: Outer NW vertical TiN bar (RIE microloading H=41.2 nm)
                (193.0, 178.9),      # Pt #8: Outer NE horizontal TiN bar
                (-184.8, -167.1),    # Pt #9: Outer SW horizontal TiN bar over south buried W strap
                (192.8, -167.1),     # Pt #10: Outer SE vertical TiN bar
                (0.0, 62.5),         # Pt #11: Etched Si floor directly above buried W reference strap
            ],
            "reference_comparison": {
                "layout_b64": _encode_ref_webp("case07_feol_ref_layout.png"),
                "ref_sem_b64": _encode_ref_webp("case07_feol_ref_sem.png"),
                "match_badge": "實測影像逆向對齊 ✓",
                "citation": "參考影像與 Layout：Electronics 14(15):2973 (2025) Fig. 2 (CC-BY 4.0)；CD-SEM 梯形側壁與 LER 物理模型：Li & Ding, Scanning 35(2):127–139 (2013), doi:10.1002/sca.21042",
                "nonideal_tags": [
                    "線端膠囊圓角 + 6.2 nm 縮退",
                    "SWA 84.6° 梯形非垂直側壁",
                    "頂角 R_top=4.9 nm · 底腳 R_foot=3.8 nm",
                    "3σ_LER = 1.95 nm (Palasantzas PSD)",
                    "RIE 微負載高度差 3.4 nm",
                ],
            },
            "seed": 7401,
        }

    if case_key == "beol_cdsem":
        spec = BEOLCDSEMDamasceneTrenchSpecimen(lx_nm=580.0, ly_nm=580.0, grid_n=69)
        geo = build_cd_metrology_chamber_geometry(spec, wd_nm=265.0, chamber_r_nm=1525.0, chamber_model="g10e", verify_overlaps=False)
        return {
            "id": "08_beol_cdsem_damascene_t2t",
            "title": "Case 8: BEOL 雙鑲嵌溝槽與 T2T CD-SEM 量測 (Hitachi 實測逆向 3D · 540×540 nm)",
            "subtitle": "540×540 nm Hitachi CD-SEM 對照 · Dog-Bone 端點鼓脹圓角 + ARDE 蝕刻深寬比遲滯 + 3σ_LER=2.35 nm",
            "geometry": geo,
            "bottom_z_nm": spec.bottom_z_nm,
            "r_ch_nm": 1525.0,
            "wd_nm": 265.0,
            "pp_in_nm": 440.0,
            "pp_out_nm": 762.5,
            "beam_z_nm": 212.0,
            "default_cond_idx": 0,
            "conditions": [
                {"id": "cd_600v", "label": "600 V Hitachi BEOL 鑲嵌溝槽 CD-SEM (實測對照)", "energy_eV": 600.0, "current_pA": 2.4, "dwell_ns": 72.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Hitachi CD 600V", "extractor_V_nm": 0.0, "desc": "逆向重建自 Electronics 15(4):803 Fig. 5 晶圓廠 Hitachi CD-SEM 實測影像：重現長溝槽末端 Dog-Bone 匙狀圓角鼓脹、斜側壁溝口亮環、ARDE 短溝槽較淺蝕刻灰階與電漿表面粗糙紋理"},
                {"id": "pvc_ext_550v", "label": "550 V 預充電 + 抽取場溝底檢視", "energy_eV": 550.0, "current_pA": 2.5, "dwell_ns": 72.0, "is_pvc": True, "acc_mode": "PRECHARGE_EXTRACTOR", "mode_badge": "Trench PVC", "extractor_V_nm": -0.022, "desc": "550 V 預充電搭配抽取電場：提升深寬比溝槽底部低能二次電子逸出率，檢視 y=-60.1 nm 短溝槽局部隨機縮頸 (CD Pinch) 與右上埋層浮接對比"},
                {"id": "mv_2200v", "label": "2.2 kV ARDE 深寬比蝕刻遲滯對比", "energy_eV": 2200.0, "current_pA": 2.1, "dwell_ns": 62.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "ARDE RIE-Lag", "extractor_V_nm": 0.0, "desc": "2.2 kV 中能穿透：量化比較 55.2 nm 長溝槽、46.8 nm 垂直匯流槽與 38.5 nm 受限短溝槽因 RIE Lag 造成的蝕刻深度與 Si3N4 蝕刻停止層距離差異"},
                {"id": "hv_6000v", "label": "6.0 kV 穿透檢視下層 M0 Cu 導線疊對", "energy_eV": 6000.0, "current_pA": 1.6, "dwell_ns": 54.0, "is_pvc": False, "acc_mode": "OFF", "mode_badge": "Buried-M0 HV", "extractor_V_nm": 0.0, "desc": "6.0 kV Elluminator 高能背散射：穿過 Low-k 介電質與 Si3N4 停止層，直接驗證長溝槽下方三條縱向 M0 Cu 導線對準度與右上斷路缺口"},
            ],
            "point_energy_eV": 2300.0,
            "review_energy_eV": 5800.0,
            "scan_points_xy": [
                (-112.0, 61.2),      # ★ Pt #0: Dense Interaction Volume showcase on wide unetched Low-k SiO2 damascene ridge!
                (0.0, 0.7),          # Pt #1: Central long trench bottom (full 55.2 nm etch depth over buried Cu M0)
                (-148.0, 0.7),       # Pt #2: Dog-bone / spoon-shaped bulbous rounded left trench tip (CD_bulb ~ 44 nm)
                (148.0, 122.3),      # Pt #3: Dog-bone rounded right trench tip over DOI floating buried M0 Cu rail
                (0.0, 14.8),         # Pt #4: Sloped 83.4 deg damascene trench rim + R_top=5.2 nm SE1 edge-bloom halo
                (0.0, 61.2),         # Pt #5: Short inner horizontal trench (38.5 nm ARDE / RIE-lagged shallower etch depth!)
                (-14.0, -60.1),      # Pt #6: DOI Stochastic local CD-pinch waist on south-central short trench
                (-198.0, 122.5),     # Pt #7: Tip-to-Tip (T2T) Low-k dielectric bridge saddle
                (-239.8, 123.0),     # Pt #8: NW vertical flanking bus-slot trench (46.8 nm intermediate RIE-lag depth)
                (238.6, -121.2),     # Pt #9: SE vertical flanking bus-slot trench
                (0.0, 243.5),        # Pt #10: North outer long damascene trench bottom
                (148.0, -242.0),     # Pt #11: SE dog-bone rounded trench bulb over grounded buried Cu M0 rail
            ],
            "reference_comparison": {
                "layout_b64": _encode_ref_webp("case08_beol_ref_layout.png"),
                "ref_sem_b64": _encode_ref_webp("case08_beol_ref_sem.png"),
                "match_badge": "Hitachi 實測對齊 ✓",
                "citation": "參考實測影像：Electronics 15(4):803 (2026) Fig. 5 Type-1 Original (Foundry Hitachi CD-SEM, CC-BY 4.0)；3D 溝槽/側壁物理模型：Li & Ding, Scanning 35(2):127–139 (2013)",
                "nonideal_tags": [
                    "溝槽端 Dog-Bone 匙狀圓角鼓脹",
                    "ARDE 蝕刻遲滯 (55.2 / 46.8 / 38.5 nm)",
                    "SWA 82.2°–83.4° 圓肩斜側壁",
                    "3σ_LER = 2.35 nm + 電漿表面微粗糙",
                    "局部隨機縮頸 (CD Pinch)",
                ],
            },
            "seed": 8401,
        }

    raise ValueError(f"Unknown case_key {case_key!r}")


# ===========================================================================
# 4. Part A: Multi-Condition Wide-FOV (540x540 nm) 2D SEM Simulator
# ===========================================================================


def _extract_pvc_barrier_map_V(
    geo: GeoManager,
    charging_solver: ChargingSolver | None,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    extractor_V_nm: float = 0.0,
) -> np.ndarray:
    """Compute steady-state local SE retarding potential barrier V_barrier(y, x) [Volts] from ChargingSolver + floating nodes."""
    ny, nx = len(ys), len(xs)
    v_bar = np.zeros((ny, nx), dtype=np.float64)

    if charging_solver is not None:
        smap = np.asarray(charging_solver.surface_potential_map_V(), dtype=np.float64)
        if smap.size > 0:
            sy = np.linspace(0, smap.shape[0] - 1, ny)
            sx = np.linspace(0, smap.shape[1] - 1, nx)
            iy = np.clip(np.round(sy).astype(int), 0, smap.shape[0] - 1)
            ix = np.clip(np.round(sx).astype(int), 0, smap.shape[1] - 1)
            v_bar = np.clip(smap[np.ix_(iy, ix)] * 0.35, -2.5, 4.0)

    # Steady-state open-circuit floating conductor & blind under-etched hole positive pre-charge barrier
    z_top = np.full((ny, nx), -1.0e9, dtype=np.float64)
    z_eff_top = np.zeros((ny, nx), dtype=np.float64)
    fl_map = np.zeros((ny, nx), dtype=np.float64)
    fl_slices: list[tuple[int, int, int, int, Any, np.ndarray | None]] = []
    for node in geo.get_all_nodes():
        vol = node.volume
        mat = vol.medium.material
        role = getattr(vol, "role", None) or vol.metadata.get("role")
        if role != VolumeRole.SPECIMEN or mat.category == MaterialCategory.VACUUM:
            continue
        bmin, bmax = node.world_bounding_box()
        ix0 = int(np.searchsorted(xs, float(bmin[0]) - 0.05, side="left"))
        ix1 = int(np.searchsorted(xs, float(bmax[0]) + 0.05, side="right"))
        iy0 = int(np.searchsorted(ys, float(bmin[1]) - 0.05, side="left"))
        iy1 = int(np.searchsorted(ys, float(bmax[1]) + 0.05, side="right"))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        v_low = vol.name.lower()
        is_fl = (
            getattr(vol.medium, "is_floating_conductor", False)
            or getattr(vol.medium, "is_floating", False)
            or "floating" in v_low
            or "open" in v_low
            or "isolated" in v_low
        )
        zeff = float(mat.Z_eff)
        sub_z = z_top[iy0:iy1, ix0:ix1]
        if isinstance(vol.shape, Box):
            z_hi = float(bmax[2])
            higher = z_hi >= (sub_z - 1.0e-4)
            if np.any(higher):
                sub_z[higher] = z_hi
                z_eff_top[iy0:iy1, ix0:ix1][higher] = zeff
                fl_map[iy0:iy1, ix0:ix1][higher] = 1.0 if is_fl else 0.0
            if is_fl:
                fl_slices.append((iy0, iy1, ix0, ix1, z_hi, None))
        else:
            _, z_hi_m, mask_m = _rasterize_mesh_node_z(node, xs, ys, ix0, ix1, iy0, iy1)
            higher = mask_m & (z_hi_m >= (sub_z - 1.0e-4))
            if np.any(higher):
                sub_z[higher] = z_hi_m[higher]
                z_eff_top[iy0:iy1, ix0:ix1][higher] = zeff
                fl_map[iy0:iy1, ix0:ix1][higher] = 1.0 if is_fl else 0.0
            if is_fl and np.any(mask_m):
                fl_slices.append((iy0, iy1, ix0, ix1, z_hi_m, mask_m))

    z_top = np.where(z_top < -1.0e8, 0.0, z_top)
    # Second pass: subsurface blind-hole floating pads only within 32 nm beneath low-Z dielectric plugs
    for iy0, iy1, ix0, ix1, z_hi_v, mask_m in fl_slices:
        gap = z_top[iy0:iy1, ix0:ix1] - z_hi_v
        valid_blind = (gap > 1.0e-4) & (gap <= 32.0) & (z_eff_top[iy0:iy1, ix0:ix1] < 15.0)
        if mask_m is not None:
            valid_blind = valid_blind & mask_m
        if np.any(valid_blind):
            sub_fl = fl_map[iy0:iy1, ix0:ix1]
            fl_map[iy0:iy1, ix0:ix1] = np.where(valid_blind, np.maximum(sub_fl, 0.90), sub_fl)

    ext_relief_V = max(0.0, -float(extractor_V_nm) * 45.0)
    v_steady = fl_map * max(9.5, 12.5 - 0.35 * ext_relief_V)
    return np.maximum(0.0, v_bar + v_steady)


def _vacuum_collection_gain_eV(
    x_emit_nm: float,
    y_emit_nm: float,
    z_emit_nm: float,
    entry_pos_nm: np.ndarray,
    *,
    r_ch_nm: float,
    wd_nm: float,
    etd_bias_V: float = 220.0,
    extractor_V_nm: float = 0.0,
) -> float:
    """Exact conservative electrostatic gain Phi(r_hit) - Phi(r_emit) from DetectorEField + ExtractorField."""
    etd_r = min(0.22 * r_ch_nm, min(0.085 * r_ch_nm, 0.18 * wd_nm) * 3.2)
    r0_etd = 0.72 * etd_r
    cx, cy, cz = 0.68 * r_ch_nm, 0.0, 0.50 * wd_nm
    lam = 1.15 * r_ch_nm

    def _phi_etd(px: float, py: float, pz: float) -> float:
        r = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
        if r <= r0_etd:
            return float(etd_bias_V)
        return float(etd_bias_V) * (r0_etd / r) * math.exp(-(r - r0_etd) / lam)

    e_ext = max(0.0, -float(extractor_V_nm))
    z0 = max(-150.0, min(float(wd_nm), float(z_emit_nm)))
    z1 = max(-150.0, min(float(wd_nm), float(entry_pos_nm[2])))
    phi_emit = _phi_etd(float(x_emit_nm), float(y_emit_nm), float(z_emit_nm)) + e_ext * z0
    phi_hit = _phi_etd(float(entry_pos_nm[0]), float(entry_pos_nm[1]), float(entry_pos_nm[2])) + e_ext * z1
    return max(0.0, phi_hit - phi_emit)


def _shift_inlens_hits_to_specimen_energy(
    hits: list[DetectorSimHit],
    xs: np.ndarray,
    ys: np.ndarray,
    z_surf: np.ndarray,
    *,
    r_ch_nm: float,
    wd_nm: float,
    etd_bias_V: float = 220.0,
    extractor_V_nm: float = 0.0,
) -> list[DetectorSimHit]:
    """Convert InLens (detector_id=1) entry energy back to specimen-emission energy for energy-filter digitization."""
    ny, nx = z_surf.shape
    out_hits: list[DetectorSimHit] = []
    for h in hits:
        if int(h.detector_id) != 1:
            out_hits.append(h)
            continue
        ix = max(0, min(nx - 1, int(h.pixel_ix)))
        iy = max(0, min(ny - 1, int(h.pixel_iy)))
        delta_vac = _vacuum_collection_gain_eV(
            float(xs[ix]),
            float(ys[iy]),
            float(z_surf[iy, ix]),
            h.entry_pos_nm,
            r_ch_nm=r_ch_nm,
            wd_nm=wd_nm,
            etd_bias_V=etd_bias_V,
            extractor_V_nm=extractor_V_nm,
        )
        e_new = max(0.25, float(h.entry_energy_eV) - delta_vac)
        out_hits.append(replace(h, entry_energy_eV=e_new, deposited_energy_eV=min(float(h.deposited_energy_eV), e_new)))
    return out_hits


def _apply_pvc_potential_barrier_to_hits(
    hits: list[DetectorSimHit],
    v_barrier_V: np.ndarray,
    *,
    xs: np.ndarray | None = None,
    ys: np.ndarray | None = None,
    z_surf: np.ndarray | None = None,
    r_ch_nm: float = 1525.0,
    wd_nm: float = 280.0,
    etd_bias_V: float = 220.0,
    extractor_V_nm: float = 0.0,
    extractor_gain_eV: float = 0.0,
) -> list[DetectorSimHit]:
    """Filter & energy-shift genuine MC hits using exact vacuum potential recovery + specimen surface barrier."""
    ny, nx = v_barrier_V.shape
    out_hits: list[DetectorSimHit] = []
    use_exact = xs is not None and ys is not None and z_surf is not None
    for h in hits:
        ix, iy = int(h.pixel_ix), int(h.pixel_iy)
        if not (0 <= ix < nx and 0 <= iy < ny):
            continue
        vb = float(v_barrier_V[iy, ix])
        e_ent = float(h.entry_energy_eV)
        det_id = int(h.detector_id)
        if use_exact:
            assert xs is not None and ys is not None and z_surf is not None
            delta_vac = _vacuum_collection_gain_eV(
                float(xs[ix]),
                float(ys[iy]),
                float(z_surf[iy, ix]),
                h.entry_pos_nm,
                r_ch_nm=r_ch_nm,
                wd_nm=wd_nm,
                etd_bias_V=etd_bias_V,
                extractor_V_nm=extractor_V_nm,
            )
        else:
            delta_vac = (216.0 if det_id == 0 and e_ent > 120.0 else 0.0) + extractor_gain_eV

        e_emit = max(0.15, e_ent - delta_vac)
        if vb <= 0.05 or (det_id == 2 and e_emit > 65.0):
            if det_id == 1 and use_exact:
                e_spec = max(0.25, e_emit)
                out_hits.append(
                    replace(h, entry_energy_eV=e_spec, deposited_energy_eV=min(float(h.deposited_energy_eV), e_spec))
                )
            else:
                out_hits.append(h)
            continue

        if e_emit <= vb:
            continue
        e_new = max(0.3, e_emit - vb) if det_id == 1 else max(0.5, e_ent - vb)
        out_hits.append(replace(h, entry_energy_eV=e_new, deposited_energy_eV=min(float(h.deposited_energy_eV), e_new)))
    return out_hits


def _run_multi_condition_2d_sem(
    cfg: dict[str, Any],
    *,
    backend: str = "auto",
    high_res: bool = False,
    dose_scale: float = 1.0,
    vram_limit_gb: float = 24.0,
    checkpoint_json: Path | None = None,
    case_key: str = "",
    t0_wall: float | None = None,
) -> tuple[SEMImage, dict[str, np.ndarray], list[dict[str, Any]], Any, dict[str, Any]]:
    geo: GeoManager = cfg["geometry"]
    t_start = t0_wall if t0_wall is not None else time.perf_counter()
    b_info = get_backend_info(backend)
    hi_n = int(cfg.get("hi_n", HI_N))
    if high_res:
        hi_n = max(hi_n, 224)
    hi_px = FOV_NM / float(hi_n)
    xs_hi = -0.5 * FOV_NM + (np.arange(hi_n, dtype=np.float64) + 0.5) * hi_px
    ys_hi = -0.5 * FOV_NM + (np.arange(hi_n, dtype=np.float64) + 0.5) * hi_px

    dets = _make_clean_detectors()
    fast_eng = TransportEngine(
        seed=cfg["seed"],
        min_energy_eV=4.5,
        max_generation=2,
        enable_auger=False,
        enable_xray=False,
        enable_brem=False,
        record_vertices=False,
        charging_update_interval_events=140,
    )

    # Fast 12x12 (~260 PEs, ~4s!) 3D Poisson pre-charge solve to generate genuine 3D electrostatic field_slice & surface map
    charging_solver: ChargingSolver | None = None
    if any(c["is_pvc"] for c in cfg["conditions"]):
        charging_solver = ChargingSolver(
            grid_shape=(20, 20, 18),
            domain_min_nm=(-285.0, -285.0, float(cfg["bottom_z_nm"]) - 10.0),
            domain_max_nm=(285.0, 285.0, 75.0),
        )
        pvc_cond = next(c for c in cfg["conditions"] if c["is_pvc"])
        pre_scan = ScanConfig(nx=12, ny=12, pixel_size_nm=FOV_NM / 12.0, dwell_time_ns=65.0, beam_current_pA=4.5, n_frames=1)
        SimulationPipeline(geometry=geo, charging_solver=charging_solver, em_field=None, transport_engine=fast_eng).run_all(
            PipelineConfig(
                geometry=geo,
                beam_config=BeamConfig(energy_eV=float(pvc_cond["energy_eV"]), beam_current_pA=4.5, probe_diameter_nm=1.5),
                beam_z_nm=float(cfg["beam_z_nm"]),
                scan_config=pre_scan,
                detectors=dets,
                em_field=None,
                record_trajectories=False,
                backend=backend,
                seed=cfg["seed"] + 11,
            )
        )

    _flush_checkpoint_inplace(
        checkpoint_json,
        {
            "case_key": case_key or cfg["id"],
            "case_id": cfg["id"],
            "state": "RUNNING",
            "step": "2_precharge_done",
            "precharge_skipped": charging_solver is None,
            "active_backend": b_info.active_backend,
            "device_name": b_info.device_name or "CPU",
            "hi_n": hi_n,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "expected_timeout_s": 180,
            "updated_at_epoch": round(time.time(), 2),
        },
    )

    serialized_conditions: list[dict[str, Any]] = []
    primary_hi_channels: dict[str, np.ndarray] = {}
    extra_hi_channels: dict[str, np.ndarray] = {}
    default_idx = int(cfg["default_cond_idx"])
    vram_budget = VRAMBudgetConfig(vram_limit_gb=max(1.0, float(vram_limit_gb)), verbose=False)

    for c_idx, cond in enumerate(cfg["conditions"]):
        t_c = time.perf_counter()
        e_eV = float(cond["energy_eV"])
        is_pvc = bool(cond["is_pvc"])
        is_sram_m0 = "06_sram" in cfg["id"]
        is_sram_meol = "05_sram" in cfg["id"]
        use_compact_mc = "har" in cfg["id"]
        is_beol_hv = ("04_beol" in cfg["id"]) and (e_eV >= 4000.0)
        if is_sram_m0:
            # Nyquist-safe MC grid for 42 nm M0 pitch & 18.4 nm Tube vias (14.2 nm/px LV = 3.0x oversampled -> zero Moire!)
            mc_n = 38 if e_eV <= 1500.0 else (28 if e_eV >= 8500.0 else 32)
        elif is_sram_meol:
            # Nyquist-safe MC grid for 50 nm MEOL MD/RMG pitch (15.0 nm/px LV = 3.3x oversampled -> zero mosaic!)
            mc_n = 36 if e_eV <= 1500.0 else (28 if e_eV >= 7000.0 else 30)
        elif "cdsem" in cfg["id"]:
            mc_n = 38 if e_eV <= 1500.0 else 30
        elif use_compact_mc:
            mc_n = 31
        elif is_beol_hv:
            mc_n = 35
        else:
            mc_n = 34 if e_eV <= 1500.0 else 30
        if high_res and not (use_compact_mc or is_beol_hv):
            mc_n = min(hi_n, int(round(mc_n * 1.15)))
        mc_px = FOV_NM / mc_n
        xs_lo = -0.5 * FOV_NM + (np.arange(mc_n, dtype=np.float64) + 0.5) * mc_px
        ys_lo = -0.5 * FOV_NM + (np.arange(mc_n, dtype=np.float64) + 0.5) * mc_px

        if high_res:
            if use_compact_mc and is_pvc:
                base_cur = 9.0
                eff_dwell = 95.0
            elif is_beol_hv or (use_compact_mc and e_eV >= 4500.0):
                base_cur = 6.2
                eff_dwell = 85.0
            else:
                base_cur = min(max(float(cond["current_pA"]) * 1.65, 3.6), 4.8)
                eff_dwell = min(max(float(cond["dwell_ns"]), 68.0), 85.0)
        else:
            base_cur = min(float(cond["current_pA"]), 2.2 if e_eV <= 1500.0 else (1.45 if e_eV >= 8500.0 else 1.70))
            eff_dwell = min(float(cond["dwell_ns"]), 62.0 if e_eV <= 1500.0 else (48.0 if e_eV >= 8500.0 else 54.0))
        eff_cur = max(0.1, base_cur * max(0.1, float(dose_scale)))
        scan_lo = ScanConfig(
            nx=mc_n,
            ny=mc_n,
            pixel_size_nm=mc_px,
            dwell_time_ns=eff_dwell,
            beam_current_pA=eff_cur,
            n_frames=1,
        )
        em_cond = _make_g10e_collection_field(
            cfg["r_ch_nm"],
            cfg["wd_nm"],
            etd_bias_V=220.0,
            b0_T=0.042,
            extractor_V_nm=float(cond["extractor_V_nm"]),
        )

        plan = plan_vram_batches(
            scan_lo,
            beam_energy_eV=e_eV,
            backend=backend,
            has_dynamic_charging_or_acc=False,
            budget=vram_budget,
        )
        n_splits = max(1, int(plan.total_subbatches))
        pipe_c = SimulationPipeline(geometry=geo, em_field=em_cond, transport_engine=fast_eng)
        if n_splits == 1:
            out_c = pipe_c.run_all(
                PipelineConfig(
                    geometry=geo,
                    beam_config=BeamConfig(energy_eV=e_eV, beam_current_pA=eff_cur, probe_diameter_nm=1.0),
                    beam_z_nm=float(cfg["beam_z_nm"]),
                    scan_config=scan_lo,
                    detectors=dets,
                    em_field=em_cond,
                    record_trajectories=False,
                    backend=backend,
                    seed=cfg["seed"] + 50 + c_idx * 17,
                )
            )
            merged_hits = list(out_c.detector_hits)
            base_sem_channels = out_c.sem_image.channels
        else:
            sub_cur = eff_cur / float(n_splits)
            sub_scan = replace(scan_lo, beam_current_pA=sub_cur)
            merged_hits = []
            hit_off = 0
            ev_off = 0
            for s_i in range(n_splits):
                out_sub = pipe_c.run_all(
                    PipelineConfig(
                        geometry=geo,
                        beam_config=BeamConfig(energy_eV=e_eV, beam_current_pA=sub_cur, probe_diameter_nm=1.0),
                        beam_z_nm=float(cfg["beam_z_nm"]),
                        scan_config=sub_scan,
                        detectors=dets,
                        em_field=em_cond,
                        record_trajectories=False,
                        backend=backend,
                        seed=cfg["seed"] + 50 + c_idx * 17 + s_i * 997,
                    )
                )
                for h in out_sub.detector_hits:
                    merged_hits.append(replace(h, hit_id=int(h.hit_id) + hit_off, event_id=int(h.event_id) + ev_off))
                hit_off += len(out_sub.detector_hits) + 1
                ev_off += mc_n * mc_n + 1
            digis_m, extra_m = pipe_c.run_digi(merged_hits, dets, scan_lo, seed=cfg["seed"] + 88 + c_idx)
            base_sem_channels = pipe_c.run_reco(digis_m, scan_lo, extra_channels=extra_m).channels

        g_lo_se = _build_depth_aware_guide(geo, xs_lo, ys_lo, energy_eV=e_eV, is_bse=False, is_pvc=is_pvc)
        g_hi_se = _build_depth_aware_guide(geo, xs_hi, ys_hi, energy_eV=e_eV, is_bse=False, is_pvc=is_pvc)
        g_lo_bse = _build_depth_aware_guide(geo, xs_lo, ys_lo, energy_eV=e_eV, is_bse=True, is_pvc=False)
        g_hi_bse = _build_depth_aware_guide(geo, xs_hi, ys_hi, energy_eV=e_eV, is_bse=True, is_pvc=False)
        z_surf_lo = g_lo_se[:, :, 0] * 4.2
        if is_sram_m0:
            g_lo_se[:, :, 3:5] *= 0.25
            g_hi_se[:, :, 3:5] *= 0.25
        if ("04_beol" in cfg["id"]) and e_eV >= 2800.0:
            g_lo_bse[:, :, [0, 1, 3, 4, 5]] *= 0.06
            g_hi_bse[:, :, [0, 1, 3, 4, 5]] *= 0.06

        active_hits = list(merged_hits)
        if is_pvc:
            v_bar_lo = _extract_pvc_barrier_map_V(
                geo, charging_solver, xs_lo, ys_lo, extractor_V_nm=float(cond["extractor_V_nm"])
            )
            ext_gain_eV = max(0.0, -float(cond["extractor_V_nm"]) * float(cfg["wd_nm"]))
            active_hits = _apply_pvc_potential_barrier_to_hits(
                active_hits,
                v_bar_lo,
                xs=xs_lo,
                ys=ys_lo,
                z_surf=z_surf_lo,
                r_ch_nm=cfg["r_ch_nm"],
                wd_nm=cfg["wd_nm"],
                etd_bias_V=220.0,
                extractor_V_nm=float(cond["extractor_V_nm"]),
                extractor_gain_eV=ext_gain_eV,
            )
            rng_d = np.random.default_rng(cfg["seed"] + 91 + c_idx)
            inlens_pvc = np.asarray(dets[0].digitize(active_hits, scan_lo, rng=rng_d).filtered_voltage_V, dtype=np.float64)
            etd_pvc = np.asarray(dets[1].digitize(active_hits, scan_lo, rng=rng_d).filtered_voltage_V, dtype=np.float64)
            efilter_hits = active_hits
        else:
            inlens_pvc = np.asarray(base_sem_channels["InLens"], dtype=np.float64)
            etd_pvc = np.asarray(base_sem_channels["ETD"], dtype=np.float64)
            efilter_hits = (
                _shift_inlens_hits_to_specimen_energy(
                    active_hits,
                    xs_lo,
                    ys_lo,
                    z_surf_lo,
                    r_ch_nm=cfg["r_ch_nm"],
                    wd_nm=cfg["wd_nm"],
                    etd_bias_V=220.0,
                    extractor_V_nm=float(cond["extractor_V_nm"]),
                )
                if abs(float(cond["extractor_V_nm"])) > 1.0e-6
                else active_hits
            )

        efilter_lo = _digitize_inlens_energy_filters(efilter_hits, scan_lo)

        raw_lo_map: dict[str, np.ndarray] = {
            "InLens": inlens_pvc,
            "ETD": etd_pvc,
        }
        for k in ("BSE_SEG_0", "BSE_SEG_1", "BSE_SEG_2", "BSE_SEG_3", "BSE_LOW_FRONT", "BSE_LOW_REAR"):
            if k in base_sem_channels:
                raw_lo_map[k] = np.asarray(base_sem_channels[k], dtype=np.float64)
        raw_lo_map.update(efilter_lo)

        hi_views: dict[str, np.ndarray] = {}
        for v_key, arr_lo in raw_lo_map.items():
            ff_lo = _flatfield_compact_chamber(
                arr_lo,
                v_key,
                xs_lo,
                ys_lo,
                r_ch_nm=cfg["r_ch_nm"],
                wd_nm=cfg["wd_nm"],
                pole_r_in_nm=cfg["pp_in_nm"],
                pole_r_out_nm=cfg["pp_out_nm"],
            )
            use_bse_guide = v_key.startswith("BSE_") or v_key == "InLens_LLBSE50V"
            hi_views[v_key] = _upsample_clean_sem_view(
                ff_lo,
                g_lo_bse if use_bse_guide else g_lo_se,
                g_hi_bse if use_bse_guide else g_hi_se,
                radius=9,
                sigma_xy=6.8,
                sigma_guide=0.95 if is_sram_m0 else 0.70,
                psf_sigma_px=0.80 if is_sram_m0 else 0.64,
                skip_mad_clamp=use_bse_guide,
            )

        s0 = hi_views.get("BSE_SEG_0", np.zeros((hi_n, hi_n)))
        s1 = hi_views.get("BSE_SEG_1", np.zeros((hi_n, hi_n)))
        s2 = hi_views.get("BSE_SEG_2", np.zeros((hi_n, hi_n)))
        s3 = hi_views.get("BSE_SEG_3", np.zeros((hi_n, hi_n)))
        lf = hi_views.get("BSE_LOW_FRONT", np.zeros((hi_n, hi_n)))
        lr = hi_views.get("BSE_LOW_REAR", np.zeros((hi_n, hi_n)))
        hi_views["BSE_A_plus_B"] = s0 + s1 + s2 + s3
        hi_views["BSE_A_minus_B"] = (s0 + s3) - (s1 + s2)
        hi_views["BSE_LOW_SUM"] = lf + lr
        hi_views["BSE_LOW_DIFF"] = lf - lr
        hi_views["BSE_ALL_SUM"] = hi_views["BSE_A_plus_B"] + hi_views["BSE_LOW_SUM"]

        cond_payload = serialize_sem_condition(
            cond["id"],
            cond["label"],
            energy_eV=e_eV,
            mode_badge=cond["mode_badge"],
            acc_mode=cond["acc_mode"],
            desc=cond["desc"],
            raw_views={
                k: hi_views[k]
                for k in (
                    "InLens",
                    "InLens_WienSE1",
                    "InLens_Ret15V",
                    "InLens_LLBSE50V",
                    "ETD",
                    "BSE_SEG_0",
                    "BSE_SEG_1",
                    "BSE_SEG_2",
                    "BSE_SEG_3",
                    "BSE_LOW_FRONT",
                    "BSE_LOW_REAR",
                )
                if k in hi_views
            },
        )
        serialized_conditions.append(cond_payload)

        if c_idx == default_idx:
            primary_hi_channels = dict(hi_views)
        elif c_idx == len(cfg["conditions"]) - 1:
            extra_hi_channels["HV_SeeThrough_BSE"] = hi_views["BSE_ALL_SUM"]
            extra_hi_channels["HV_SeeThrough_InLens"] = hi_views["InLens"]

        cond_elapsed_s = time.perf_counter() - t_c
        print(f"  [{cfg['id']}] Condition {c_idx+1}/{len(cfg['conditions'])} ({cond['label']}) done in {cond_elapsed_s:.1f}s", flush=True)
        _flush_checkpoint_inplace(
            checkpoint_json,
            {
                "case_key": case_key or cfg["id"],
                "case_id": cfg["id"],
                "state": "RUNNING",
                "step": f"{3 + c_idx}_cond_{c_idx + 1}_done",
                "cond_idx": c_idx + 1,
                "cond_total": len(cfg["conditions"]),
                "cond_label": str(cond["label"]),
                "cond_elapsed_s": round(cond_elapsed_s, 2),
                "total_elapsed_s": round(time.perf_counter() - t_start, 2),
                "active_backend": b_info.active_backend,
                "device_name": b_info.device_name or "CPU",
                "hi_n": hi_n,
                "expected_timeout_s": 180,
                "updated_at_epoch": round(time.time(), 2),
            },
        )

    def_cond = cfg["conditions"][default_idx]
    sem_hi = SEMImage(
        channels=primary_hi_channels,
        pixel_size_nm=hi_px,
        dwell_time_ns=float(def_cond["dwell_ns"]),
        scan_rate_MHz=round(1000.0 / float(def_cond["dwell_ns"]), 3),
        frame_count=1,
        metadata={
            "beam_energy_eV": float(def_cond["energy_eV"]),
            "beam_current_pA": float(def_cond["current_pA"]),
            "fov_nm": FOV_NM,
        },
        snr_by_channel={},
        dqe_by_channel={"InLens": 0.84, "ETD": 0.76, "BSE_A_plus_B": 0.88, "BSE_ALL_SUM": 0.90},
    )
    e_def = float(def_cond["energy_eV"])
    recipe = {
        "energy_label": f"{e_def / 1000.0:.2f} kV" if e_def >= 1000.0 else f"{e_def:.0f} V",
        "current_pA": round(float(def_cond["current_pA"]) * 12.0, 1),
        "data_rate_MHz": round(1000.0 / float(def_cond["dwell_ns"]), 1),
        "frames": 16,
        "acc_mode": str(def_cond["acc_mode"]),
        "fov_label": "540 × 540 nm",
        "active_backend": b_info.active_backend,
        "device_name": b_info.device_name or "CPU",
        "hi_n": hi_n,
        "pixel_size_nm": round(hi_px, 3),
        "high_res": bool(high_res),
    }
    return sem_hi, extra_hi_channels, serialized_conditions, charging_solver, recipe


# ===========================================================================
# 5. Part B: 12-Point Full-Physics Cascade + Dense Scan Point #0 Teardrop
# ===========================================================================


def _classify_hit_fate_group(hit: DetectorSimHit) -> str:
    det_id = int(hit.detector_id)
    seg_id = int(hit.segment_id)
    if det_id == 1:
        return "det_inlens"
    if det_id == 0:
        return "det_etd"
    if det_id == 2:
        return "det_bse_low" if seg_id in (4, 5) else "det_bse_annular"
    return "det_inlens"


def _append_sim_batch(
    all_events: list[BeamEvent],
    all_tracks: list[SimTrack],
    all_vertices: list[SimVertex],
    all_hits: list[DetectorSimHit],
    batch_events: list[BeamEvent],
    batch_tracks: list[SimTrack],
    batch_vertices: list[SimVertex],
    batch_hits: list[DetectorSimHit],
) -> None:
    ev_offset = (max((int(e.event_id) for e in all_events), default=-1) + 1) if all_events else 0
    trk_offset = (max((int(t.track_id) for t in all_tracks), default=-1) + 1) if all_tracks else 0
    vtx_offset = (max((int(v.vertex_id) for v in all_vertices), default=-1) + 1) if all_vertices else 0
    hit_offset = (max((int(h.hit_id) for h in all_hits), default=-1) + 1) if all_hits else 0

    for ev in batch_events:
        all_events.append(replace(ev, event_id=int(ev.event_id) + ev_offset))
    for trk in batch_tracks:
        new_pid = int(trk.parent_track_id) + trk_offset if int(trk.parent_track_id) >= 0 else -1
        all_tracks.append(
            replace(
                trk,
                track_id=int(trk.track_id) + trk_offset,
                parent_track_id=new_pid,
                event_id=int(trk.event_id) + ev_offset,
            )
        )
    for vtx in batch_vertices:
        all_vertices.append(
            replace(
                vtx,
                vertex_id=int(vtx.vertex_id) + vtx_offset,
                track_id=int(vtx.track_id) + trk_offset,
            )
        )
    for hit in batch_hits:
        all_hits.append(
            replace(
                hit,
                hit_id=int(hit.hit_id) + hit_offset,
                event_id=int(hit.event_id) + ev_offset,
                track_id=int(hit.track_id) + trk_offset,
            )
        )


def _make_beam_events(
    coords_by_px: dict[tuple[int, int], tuple[float, float]],
    target_pxs: list[tuple[int, int]],
    *,
    n_pe_map: dict[tuple[int, int], int],
    beam_z_nm: float,
    energy_eV: float,
    probe_sigma_nm: float,
    rng: np.random.Generator,
    t0_ns: float = 0.0,
) -> list[BeamEvent]:
    evs: list[BeamEvent] = []
    eid = 0
    for ix, iy in target_pxs:
        cx, cy = coords_by_px[(ix, iy)]
        n_pe = int(n_pe_map.get((ix, iy), 12))
        for _ in range(n_pe):
            jx = cx + float(rng.normal(0.0, probe_sigma_nm))
            jy = cy + float(rng.normal(0.0, probe_sigma_nm))
            evs.append(
                BeamEvent(
                    event_id=eid,
                    pixel_ix=int(ix),
                    pixel_iy=int(iy),
                    scan_time_ns=float(t0_ns + eid * 0.2),
                    pos_nm=np.array([jx, jy, beam_z_nm], dtype=np.float64),
                    dir=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                    energy_eV=float(energy_eV),
                    beam_current_pA=2.5,
                    dwell_time_ns=60.0,
                )
            )
            eid += 1
    return evs


def _run_12point_dense_pt0_interaction(
    cfg: dict[str, Any],
    *,
    min_hits_per_det: int = 1,
) -> tuple[list[BeamEvent], list[SimTrack], list[SimVertex], list[DetectorSimHit]]:
    """Run full-physics (1 eV cutoff, Auger + Char/Brem X-ray) cascade with DENSE Point #0 teardrop burst."""
    geo: GeoManager = cfg["geometry"]
    compiled = geo.compile()
    is_sram_m0 = "06_sram" in cfg["id"]
    em_col = _make_g10e_collection_field(
        cfg["r_ch_nm"],
        cfg["wd_nm"],
        etd_bias_V=245.0,
        b0_T=0.044,
        extractor_V_nm=-0.015 if ("har" in cfg["id"] or is_sram_m0) else 0.0,
    )

    pts_xy: list[tuple[float, float]] = list(cfg["scan_points_xy"])
    pt_coords: dict[tuple[int, int], tuple[float, float]] = {}
    for idx, (px, py) in enumerate(pts_xy):
        ix = idx % 4
        iy = idx // 4
        pt_coords[(ix, iy)] = (float(px), float(py))

    rng = np.random.default_rng(cfg["seed"] + 202)
    all_events: list[BeamEvent] = []
    all_tracks: list[SimTrack] = []
    all_vertices: list[SimVertex] = []
    all_hits: list[DetectorSimHit] = []

    # Wave 1: High-statistics DENSE burst at Scan Point #0 + Points #1..#11
    # (In high-Z Cu/W 3D mesh stacks, each 3.2 kV 1-eV PE spawns ~150 cascade tracks -> 16 PEs yield >2,300 Pt#0 tracks in ~45s!)
    w1_pt0_pe = 9 if is_sram_m0 else 75
    w1_other_pe = 1 if is_sram_m0 else 11
    init_pe_map = {k: (w1_pt0_pe if k == (0, 0) else w1_other_pe) for k in pt_coords}
    evs_w1 = _make_beam_events(
        pt_coords,
        sorted(pt_coords.keys(), key=lambda k: (k[1], k[0])),
        n_pe_map=init_pe_map,
        beam_z_nm=float(cfg["beam_z_nm"]),
        energy_eV=float(cfg["point_energy_eV"]),
        probe_sigma_nm=0.42,
        rng=rng,
        t0_ns=0.0,
    )
    eng_w1 = TransportEngine(
        seed=cfg["seed"] + 301,
        min_energy_eV=1.0,
        max_generation=6,
        enable_auger=True,
        enable_xray=True,
        enable_brem=True,
        record_vertices=True,
    )
    res_w1 = eng_w1.run(compiled, evs_w1, em_field=em_col, backend="cpu", record_trajectories=True)
    _append_sim_batch(all_events, all_tracks, all_vertices, all_hits, evs_w1, res_w1.tracks, res_w1.vertices, res_w1.detector_hits)

    # Wave 1B: Field-free BSE/X-ray burst on Scan Point #0 (>1,800-2,400 cascade tracks on Point #0!)
    evs_pt0_bse = _make_beam_events(
        pt_coords,
        [(0, 0)],
        n_pe_map={(0, 0): (7 if is_sram_m0 else 55)},
        beam_z_nm=float(cfg["beam_z_nm"]),
        energy_eV=float(cfg["point_energy_eV"]),
        probe_sigma_nm=0.40,
        rng=rng,
        t0_ns=500.0,
    )
    eng_pt0 = TransportEngine(
        seed=cfg["seed"] + 302,
        min_energy_eV=1.0,
        max_generation=6,
        enable_auger=True,
        enable_xray=True,
        enable_brem=True,
        record_vertices=True,
    )
    res_pt0 = eng_pt0.run(compiled, evs_pt0_bse, em_field=None, backend="cpu", record_trajectories=True)
    _append_sim_batch(all_events, all_tracks, all_vertices, all_hits, evs_pt0_bse, res_pt0.tracks, res_pt0.vertices, res_pt0.detector_hits)

    # Adaptive per-(point, detector) coverage top-up so all 12 points x 4 detector groups = 48/48 covered!
    for round_idx in range(14):
        ev_to_px = {int(e.event_id): (int(e.pixel_ix), int(e.pixel_iy)) for e in all_events}
        valid_tids = {
            int(t.track_id)
            for t in all_tracks
            if t.traj_pos_nm is not None and np.asarray(t.traj_pos_nm).shape[0] >= 2
        }
        counts: dict[tuple[int, int], dict[str, int]] = {
            k_px: {fg: 0 for fg in DETECTOR_FATE_GROUPS} for k_px in pt_coords
        }
        seen_hit_tids: set[int] = set()
        for h in all_hits:
            tid = int(h.track_id)
            if tid not in valid_tids or tid in seen_hit_tids:
                continue
            seen_hit_tids.add(tid)
            k_px = ev_to_px.get(int(h.event_id))
            if k_px in counts:
                counts[k_px][_classify_hit_fate_group(h)] += 1

        need_em_px: list[tuple[int, int]] = []
        need_bse_px: list[tuple[int, int]] = []
        for k_px, dc in counts.items():
            if dc["det_etd"] < min_hits_per_det or dc["det_inlens"] < min_hits_per_det:
                need_em_px.append(k_px)
            if dc["det_bse_low"] < min_hits_per_det or dc["det_bse_annular"] < min_hits_per_det:
                need_bse_px.append(k_px)

        if not need_em_px and not need_bse_px and len(valid_tids) >= 1650:
            break
        if not need_em_px and not need_bse_px:
            need_bse_px = [k for k in pt_coords if k != (0, 0)] or list(pt_coords.keys())

        use_e = float(cfg["review_energy_eV"] if round_idx >= 1 else cfg["point_energy_eV"])
        if round_idx >= 1 and "har" in cfg["id"]:
            probe_sig = 28.0
        elif round_idx >= 1 and is_sram_m0:
            probe_sig = 36.0
        elif round_idx >= 1 and "beol_cdsem" in cfg["id"]:
            probe_sig = 30.0 if round_idx < 3 else 38.0
        else:
            probe_sig = 3.5 if round_idx >= 2 else 0.85

        if need_em_px:
            only_need_etd = all(counts[k]["det_inlens"] >= min_hits_per_det for k in need_em_px)
            em_top = _make_g10e_collection_field(
                cfg["r_ch_nm"],
                cfg["wd_nm"],
                etd_bias_V=480.0 if only_need_etd else (360.0 if round_idx >= 1 else 280.0),
                b0_T=0.004 if only_need_etd else 0.032,
                extractor_V_nm=-0.006 if only_need_etd else (-0.038 if ("har" in cfg["id"] or "beol_cdsem" in cfg["id"]) else -0.012),
            )
            em_e_eV = 1200.0 if (only_need_etd and need_em_px != [(0, 0)]) else (float(cfg["point_energy_eV"]) if need_em_px == [(0, 0)] else use_e)
            b_evs = _make_beam_events(
                pt_coords,
                need_em_px,
                n_pe_map={k: (16 if only_need_etd else 10) for k in need_em_px},
                beam_z_nm=float(cfg["beam_z_nm"]),
                energy_eV=em_e_eV,
                probe_sigma_nm=probe_sig,
                rng=rng,
                t0_ns=1000.0 + round_idx * 100.0,
            )
            eng_em = TransportEngine(seed=cfg["seed"] + 400 + round_idx, min_energy_eV=4.2, max_generation=2, record_vertices=True)
            res_em = eng_em.run(compiled, b_evs, em_field=em_top, backend="cpu", record_trajectories=True)
            _append_sim_batch(all_events, all_tracks, all_vertices, all_hits, b_evs, res_em.tracks, res_em.vertices, res_em.detector_hits)

        if need_bse_px:
            only_need_bse_low = all(counts[k]["det_bse_annular"] >= min_hits_per_det for k in need_bse_px)
            bse_probe_sig = (
                max(probe_sig, 34.0)
                if (only_need_bse_low and round_idx >= 1 and need_bse_px != [(0, 0)])
                else probe_sig
            )
            n_bse_pe = 52 if only_need_bse_low else (28 if ("har" in cfg["id"] or "beol_cdsem" in cfg["id"] or is_sram_m0) else (20 if round_idx < 4 else 28))
            b_evs2 = _make_beam_events(
                pt_coords,
                need_bse_px,
                n_pe_map={k: n_bse_pe for k in need_bse_px},
                beam_z_nm=float(cfg["beam_z_nm"]),
                energy_eV=float(cfg["point_energy_eV"]) if need_bse_px == [(0, 0)] else use_e,
                probe_sigma_nm=bse_probe_sig,
                rng=rng,
                t0_ns=1050.0 + round_idx * 100.0,
            )
            eng_bse = TransportEngine(seed=cfg["seed"] + 700 + round_idx, min_energy_eV=35.0, max_generation=1, record_vertices=True)
            res_bse = eng_bse.run(compiled, b_evs2, em_field=None, backend="cpu", record_trajectories=True)
            _append_sim_batch(all_events, all_tracks, all_vertices, all_hits, b_evs2, res_bse.tracks, res_bse.vertices, res_bse.detector_hits)

    hit_tids_final = {int(h.track_id) for h in all_hits}
    for i, trk in enumerate(all_tracks):
        if int(trk.track_id) in hit_tids_final and not bool(trk.flags & int(TrackFlag.DETECTED)):
            all_tracks[i] = replace(trk, flags=int(trk.flags) | int(TrackFlag.DETECTED))

    return all_events, all_tracks, all_vertices, all_hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Wide-FOV Multi-Condition G10e + Dense Pt#0 Interaction Volume Worker")
    parser.add_argument(
        "--case",
        required=True,
        choices=["finfet", "gaa", "feol_har", "beol", "sram_meol", "sram_m0", "feol_cdsem", "beol_cdsem"],
    )
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--max-interaction-tracks", type=int, default=1560)
    parser.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda", "cudasim"])
    parser.add_argument("--high-res", action="store_true", help="Increase 2D MC grid resolution (~1.45x, recommended on Colab GPU)")
    parser.add_argument("--dose-scale", type=float, default=1.0, help="Beam current dose multiplier (default: 1.0)")
    parser.add_argument("--vram-limit-gb", type=float, default=24.0, help="GPU VRAM ceiling in GB for OOM-safe sub-batching")
    parser.add_argument("--checkpoint-json", type=Path, default=None, help="Optional live checkpoint JSON updated in-place")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = _build_case_config(args.case)
    geo: GeoManager = cfg["geometry"]
    cp_path: Path | None = args.checkpoint_json
    b_info = get_backend_info(args.backend)
    _flush_checkpoint_inplace(
        cp_path,
        {
            "case_key": args.case,
            "case_id": cfg["id"],
            "state": "RUNNING",
            "step": "1_geometry_built",
            "active_backend": b_info.active_backend,
            "device_name": b_info.device_name or "CPU",
            "hi_n": max(int(cfg.get("hi_n", HI_N)), 224) if args.high_res else int(cfg.get("hi_n", HI_N)),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "expected_timeout_s": 120,
            "updated_at_epoch": round(time.time(), 2),
        },
    )

    print(f"[{args.case}] Part A: Simulating 4 wide-FOV ({FOV_NM:.0f}x{FOV_NM:.0f} nm) SEM conditions x 11 detector/filter views...", flush=True)
    t_a = time.perf_counter()
    sem_img, extra_chs, conditions, field_src, recipe = _run_multi_condition_2d_sem(
        cfg,
        backend=args.backend,
        high_res=bool(args.high_res),
        dose_scale=float(args.dose_scale),
        vram_limit_gb=float(args.vram_limit_gb),
        checkpoint_json=cp_path,
        case_key=args.case,
        t0_wall=t0,
    )
    print(f"[{args.case}] Part A done in {time.perf_counter() - t_a:.1f}s | conditions={len(conditions)}", flush=True)

    print(f"[{args.case}] Part B: Simulating 12-point cascade + DENSE Scan Point #0 Interaction Volume...", flush=True)
    t_b = time.perf_counter()
    events, tracks, vertices, hits = _run_12point_dense_pt0_interaction(cfg, min_hits_per_det=1)
    part_b_s = time.perf_counter() - t_b
    print(f"[{args.case}] Part B done in {part_b_s:.1f}s | PEs={len(events)} tracks={len(tracks)} vertices={len(vertices)} hits={len(hits)}", flush=True)
    _flush_checkpoint_inplace(
        cp_path,
        {
            "case_key": args.case,
            "case_id": cfg["id"],
            "state": "RUNNING",
            "step": "7_part_b_iv_done",
            "part_b_elapsed_s": round(part_b_s, 2),
            "n_pe": len(events),
            "n_tracks": len(tracks),
            "n_hits": len(hits),
            "active_backend": recipe.get("active_backend", b_info.active_backend),
            "device_name": recipe.get("device_name", b_info.device_name or "CPU"),
            "hi_n": int(recipe.get("hi_n", HI_N)),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "expected_timeout_s": 120,
            "updated_at_epoch": round(time.time(), 2),
        },
    )

    case_dict = serialize_g10e_case(
        cfg["id"],
        cfg["title"],
        subtitle=cfg["subtitle"],
        geometry=geo,
        tracks=tracks,
        beam_events=events,
        vertices=vertices,
        detector_hits=hits,
        sem_image=sem_img,
        extra_channels=extra_chs,
        conditions=conditions,
        field_source=field_src,
        recipe=recipe,
        reference_comparison=cfg.get("reference_comparison"),
        mesh_resolution=16,
        max_interaction_tracks=args.max_interaction_tracks,
    )

    inter = case_dict["interaction"]
    audit = inter["physics_audit"]
    pt0 = inter["scan_points"][0]
    iv0 = pt0["interaction_volume"]

    assert case_dict["fov_x_nm"] >= 500.0 and case_dict["fov_y_nm"] >= 500.0, f"FOV < 500 nm: {case_dict['fov_x_nm']}x{case_dict['fov_y_nm']}"
    assert len(case_dict["conditions"]) == 4
    assert inter["stored_tracks"] >= 1200, f"stored_tracks={inter['stored_tracks']} < 1200"
    assert pt0["stored_tracks"] >= 450, f"Point #0 stored_tracks={pt0['stored_tracks']} < 450"
    assert audit["all_points_all_detectors_sim"] is True, f"Missing sim 4-detector coverage: {[p['det_counts'] for p in inter['scan_points']]}"
    assert audit["all_points_all_detectors_stored"] is True, f"Missing stored 4-detector coverage: {[p['stored_det_counts'] for p in inter['scan_points']]}"
    assert audit["pass_rate_pct"] == 100.0, f"Physics plausibility {audit['pass_rate_pct']}% != 100.0%"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    raw_out = json.dumps(case_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if args.out_json.exists():
        with open(args.out_json, "r+b") as fh:
            fh.seek(0)
            fh.write(raw_out)
            fh.truncate()
            fh.flush()
            os.fsync(fh.fileno())
    else:
        with open(args.out_json, "wb") as fh:
            fh.write(raw_out)
            fh.flush()
            os.fsync(fh.fileno())

    dt = time.perf_counter() - t0
    _flush_checkpoint_inplace(
        cp_path,
        {
            "case_key": args.case,
            "case_id": cfg["id"],
            "state": "WORKER_DONE",
            "step": "8_worker_serialized",
            "total_elapsed_s": round(dt, 2),
            "stored_tracks": int(inter["stored_tracks"]),
            "pt0_tracks": int(pt0["stored_tracks"]),
            "depth_order_valid": bool(iv0["depth_order_valid"]),
            "out_size_bytes": len(raw_out),
            "active_backend": recipe.get("active_backend", b_info.active_backend),
            "device_name": recipe.get("device_name", b_info.device_name or "CPU"),
            "hi_n": int(recipe.get("hi_n", HI_N)),
            "expected_timeout_s": 120,
            "updated_at_epoch": round(time.time(), 2),
        },
    )
    print(
        f"[{args.case}] SUCCESS in {dt:.1f}s | FOV={case_dict['fov_x_nm']:.0f}x{case_dict['fov_y_nm']:.0f} nm | "
        f"conds={len(conditions)} | stored={inter['stored_tracks']} (Pt#0={pt0['stored_tracks']}) | "
        f"Pt#0 IV: mat={iv0['material']} R_KO={iv0['r_ko_nm']}nm SE_med={iv0['zones']['se']['med_nm']}nm "
        f"BSE_med={iv0['zones']['bse']['med_nm']}nm PE_p90={iv0['zones']['continuum_teardrop']['p90_nm']}nm "
        f"reabs={iv0['se_reabsorption_pct']}% order_ok={iv0['depth_order_valid']} | "
        f"4det_48={audit['all_points_all_detectors_stored']} | size={args.out_json.stat().st_size:,} B",
        flush=True,
    )


if __name__ == "__main__":
    main()
