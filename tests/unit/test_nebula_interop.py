"""Unit tests for 1:1 VSEM_EB_SS <-> TU Delft Nebula (.tri / .pri / detected.bin) interoperability."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vsem_eb_ss.geometry.nebula_interop import (
    NEBULA_DET_DTYPE,
    NEBULA_EDEP_DTYPE,
    NEBULA_PRI_DTYPE,
    accumulate_nebula_images,
    export_specimen_to_nebula_tri,
    read_nebula_detected_bin,
    read_nebula_edep_bin,
    verify_nebula_tri_against_geomanager,
    write_nebula_pri_beam,
)
from vsem_eb_ss.geometry.sram_cases import WideSRAMM0NonIdeal3DSpecimen, build_sram_chamber_geometry


def test_case06_nebula_tri_export_exact_5layer_equivalence(tmp_path: Path) -> None:
    """Case 06 exported .tri must have 0 boundary state errors and >= 99.8% 5-layer ray match."""
    spec = WideSRAMM0NonIdeal3DSpecimen(lx_nm=580.0, ly_nm=580.0)
    geo = build_sram_chamber_geometry(spec, chamber_model="g10e", verify_overlaps=False)
    mat_order = ("Si", "Si0.75Ge0.25", "SiO2", "Si3N4", "HfO2", "W", "Cu")

    tri_path = tmp_path / "case06.tri"
    summary = export_specimen_to_nebula_tri(
        geo,
        tri_path,
        mat_order,
        detector_z_nm=35.0,
        tube_resolution=32,
    )
    assert tri_path.is_file()
    assert summary.n_specimen_nodes > 500
    assert summary.n_total_triangles > 20000

    ver = verify_nebula_tri_against_geomanager(
        geo,
        tri_path,
        mat_order,
        fov_nm=540.0,
        n_rays=256,
    )
    assert ver["state_transition_errors"] == 0
    assert ver["depth_material_match_rate"] >= 0.998


def test_nebula_pri_and_detected_binary_roundtrip(tmp_path: Path) -> None:
    """Binary .pri/detected.bin (36 B) and edep.bin (28 B) structs must round-trip cleanly."""
    assert NEBULA_PRI_DTYPE.itemsize == 36
    assert NEBULA_DET_DTYPE.itemsize == 36
    assert NEBULA_EDEP_DTYPE.itemsize == 28

    pri_path = tmp_path / "beam.pri"
    pri = write_nebula_pri_beam(
        pri_path,
        fov_nm=540.0,
        nx=16,
        ny=16,
        pe_per_pixel=4,
        energy_eV=900.0,
        z_start_nm=20.0,
        spot_sigma_nm=0.6,
        seed=7,
    )
    assert len(pri) == 16 * 16 * 4
    assert pri_path.stat().st_size == len(pri) * 36

    # Synthetic detected output: 1 SE at (px=2, py=15 -> row 0, col 2) and 1 high-E BSE at (px=5, py=0 -> row 15, col 5)
    det = np.zeros(2, dtype=NEBULA_DET_DTYPE)
    det[0] = (0.0, 0.0, 35.0, 0.05, 0.0, 0.99, 8.5, 2, 15)
    det[1] = (0.0, 0.0, 35.0, 0.42, 0.25, 0.87, 8400.0, 5, 0)
    det_path = tmp_path / "detected.bin"
    det.tofile(det_path)

    loaded = read_nebula_detected_bin(det_path)
    imgs = accumulate_nebula_images(loaded, nx=16, ny=16, flip_y=True)
    assert imgs["Nebula_2pi_SE_lt50"][0, 2] == 1.0
    assert imgs["Nebula_2pi_BSE_ge50"][15, 5] == 1.0
    assert imgs["Nebula_G10e_BSE_Annular_PINWeighted"][15, 5] > 6.0

    edep = np.zeros(2, dtype=NEBULA_EDEP_DTYPE)
    edep[0] = (1.5, -2.5, -34.0, 9200.0, 22.5, 4, 8)
    edep[1] = (4.0, 12.0, -78.0, 4100.0, 15.0, 4, 8)
    edep_path = tmp_path / "edep.bin"
    edep.tofile(edep_path)
    loaded_edep = read_nebula_edep_bin(edep_path)
    assert len(loaded_edep) == 2
    assert np.isclose(float(loaded_edep["dE"][0]), 22.5)
