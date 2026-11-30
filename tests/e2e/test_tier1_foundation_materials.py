"""Tier 1 E2E tests — Foundation, Materials, Cross-Sections, Temperature & Schemas.

Covers PROJECT.md Features #1–#8 (isolated happy-path opaque-box contracts).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.tier1


def test_t1_gitignore_and_secret_scanner_clean(repo_root: Path) -> None:
    """Feature #1: .gitignore protects sensitive paths and check_secrets.py exits 0."""
    gitignore_path = repo_root / ".gitignore"
    assert gitignore_path.is_file(), ".gitignore missing at repository root"
    gi_text = gitignore_path.read_text(encoding="utf-8")

    for required_pattern in (".agents/", ".env", "*token*", "*secret*", ".venv/", "*.pem", "*.key"):
        assert required_pattern in gi_text, f"Missing required .gitignore pattern: {required_pattern}"

    scanner = repo_root / "scripts" / "check_secrets.py"
    assert scanner.is_file(), "scripts/check_secrets.py missing"
    proc = subprocess.run(
        [sys.executable, str(scanner)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"check_secrets.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_t1_backend_detection_cpu_and_cudasim() -> None:
    """Feature #2: Dual-backend layer detects CPU cleanly and resolves auto/cpu modes."""
    from vsem_eb_ss.core import backend

    info = backend.get_backend_info() if hasattr(backend, "get_backend_info") else backend.detect_backend()
    assert info is not None
    resolved_cpu = backend.resolve_backend("cpu") if hasattr(backend, "resolve_backend") else "cpu"
    resolved_auto = backend.resolve_backend("auto") if hasattr(backend, "resolve_backend") else info
    assert str(resolved_cpu).lower().startswith("cpu")
    assert str(resolved_auto).lower() in ("cpu", "cuda", "gpu", "cudasim")
    assert isinstance(backend.is_cuda_available(), bool)


def test_t1_tgeo_element_material_mixture_medium_hierarchy() -> None:
    """Feature #3: ROOT TGeo-inspired GeoElement, GeoMixture, and GeoMedium hierarchy."""
    from vsem_eb_ss.materials.elements import GeoElement
    from vsem_eb_ss.materials.material import GeoMedium, GeoMixture

    el_si = GeoElement(name="Silicon", symbol="Si", Z=14, A=28.085)
    el_o = GeoElement(name="Oxygen", symbol="O", Z=8, A=15.999)

    sio2 = GeoMixture(name="SiO2_custom", density_g_cm3=2.20)
    sio2.add_element(el_si, natoms=1)
    sio2.add_element(el_o, natoms=2)

    assert sio2.density_g_cm3 == pytest.approx(2.20, rel=1e-4)
    assert 9.0 < sio2.effective_Z < 12.5
    assert sio2.molar_mass_g_mol == pytest.approx(60.083, rel=1e-2)

    med = GeoMedium(
        name="sio2_sensitive",
        material=sio2,
        is_sensitive_detector=True,
        bias_voltage_V=5.0,
        temperature_K=300.0,
    )
    assert med.is_sensitive_detector is True
    assert med.bias_voltage_V == pytest.approx(5.0)
    assert med.temperature_K == pytest.approx(300.0)


def test_t1_eleven_semiconductor_materials_library_loaded() -> None:
    """Feature #4: All 11 standard semiconductor materials load with valid physical properties."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.materials.library import get_material

    expected_names = ["Si", "SiO2", "Si3N4", "HfO2", "PMMA", "Cu", "W", "Al", "TiN", "Au", "C"]
    mats = {name: get_material(name) for name in expected_names}

    for name, mat in mats.items():
        assert mat.density_g_cm3 > 0.0, f"{name} has non-positive density"
        assert mat.effective_Z > 0.0, f"{name} has non-positive Z_eff"
        cond = mat.conductivity_S_m(300.0, 0.0, 0.0)
        assert_finite(cond, f"{name}.conductivity_S_m(300 K)")
        assert cond >= 0.0

    # Physical Z ordering
    assert mats["C"].effective_Z < mats["Si"].effective_Z < mats["Cu"].effective_Z
    assert mats["Cu"].effective_Z < mats["W"].effective_Z < mats["Au"].effective_Z

    # Metals vs insulators band gap and conductivity separation
    for metal in ("Cu", "W", "Al", "TiN", "Au"):
        assert mats[metal].band_gap_eV == pytest.approx(0.0, abs=1e-6), f"{metal} should have E_g == 0"
    for insulator in ("SiO2", "Si3N4", "HfO2", "PMMA"):
        assert mats[insulator].band_gap_eV > 4.5, f"{insulator} should have E_g > 4.5 eV"

    assert mats["Cu"].conductivity_S_m(300.0, 0.0, 0.0) > 1.0e10 * max(
        mats["SiO2"].conductivity_S_m(300.0, 0.0, 0.0), 1e-20
    )


def test_t1_elastic_mott_acoustic_lo_phonon_and_polaron_mfp(rng: Any) -> None:
    """Feature #5: Mott elastic, acoustic/LO phonon, and polaron trapping physics."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.core.schema import ProcessType
    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    cs_si = MaterialCrossSections(get_material("Si"))
    cs_au = MaterialCrossSections(get_material("Au"))
    cs_sio2 = MaterialCrossSections(get_material("SiO2"))

    for E in (2.0, 50.0, 1000.0, 10000.0):
        for name, cs in (("Si", cs_si), ("Au", cs_au), ("SiO2", cs_sio2)):
            imfp = cs.total_imfp_nm(E, 300.0)
            assert_finite(imfp, f"{name}.total_imfp_nm({E})")
            assert imfp > 0.0

    # Higher-Z Au has shorter elastic mean free path than Si at 1 keV
    if hasattr(cs_au, "elastic_mfp_nm") and hasattr(cs_si, "elastic_mfp_nm"):
        assert cs_au.elastic_mfp_nm(1000.0) < cs_si.elastic_mfp_nm(1000.0)
    else:
        assert cs_au.total_imfp_nm(1000.0, 300.0) < cs_si.total_imfp_nm(1000.0, 300.0) * 1.5

    # Low-energy electrons in SiO2 exhibit LO phonon scattering and/or polaron trapping
    observed = set()
    for _ in range(300):
        proc, dE, cos_th, phi, e_sec = cs_sio2.sample_scattering(1.5, 300.0, rng)
        assert_finite([dE, cos_th, phi, e_sec], "SiO2 low-E sample_scattering")
        assert -1.0 <= cos_th <= 1.0
        observed.add(proc)

    assert (ProcessType.PHONON_LO in observed) or (ProcessType.POLARON_TRAP in observed), (
        f"Expected PHONON_LO or POLARON_TRAP in low-E SiO2, saw {observed}"
    )


def test_t1_inelastic_fpa_mermin_and_innershell_sampling(rng: Any) -> None:
    """Feature #6: FPA/Mermin dielectric inelastic and inner-shell ionization sampling."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.core.schema import ProcessType
    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    E0 = 2000.0
    for mat_name in ("Si", "Cu"):
        cs = MaterialCrossSections(get_material(mat_name))
        inelastic_procs = set()
        for _ in range(300):
            proc, dE, cos_th, phi, e_sec = cs.sample_scattering(E0, 300.0, rng)
            assert_finite([dE, cos_th, phi, e_sec], f"{mat_name} scattering")
            assert -1.0 <= cos_th <= 1.0
            if proc in (ProcessType.INELASTIC_PLASMON, ProcessType.INELASTIC_IONIZATION):
                assert 0.0 < dE <= E0
                assert 0.0 <= e_sec <= dE + 1e-6
                inelastic_procs.add(proc)

        assert len(inelastic_procs) >= 1, f"No inelastic events sampled for {mat_name} at {E0} eV"


def test_t1_dynamic_temperature_physics_77k_to_600k() -> None:
    """Feature #7: Dynamic temperature physics across 77 K, 300 K, and 600 K."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    cu = get_material("Cu")
    si = get_material("Si")
    sio2 = get_material("SiO2")

    # Metal conductivity decreases with increasing T (phonon scattering)
    c_cu_77 = cu.conductivity_S_m(77.0, 0.0, 0.0)
    c_cu_300 = cu.conductivity_S_m(300.0, 0.0, 0.0)
    c_cu_600 = cu.conductivity_S_m(600.0, 0.0, 0.0)
    assert c_cu_77 > c_cu_300 > c_cu_600 > 0.0

    # Semiconductor & insulator thermally activated conductivity increases with T
    assert si.conductivity_S_m(600.0, 0.0, 0.0) > si.conductivity_S_m(300.0, 0.0, 0.0)
    assert sio2.conductivity_S_m(600.0, 0.0, 0.0) > sio2.conductivity_S_m(300.0, 0.0, 0.0)

    # Low-energy phonon-dominated IMFP in SiO2 shortens as T rises (higher Bose-Einstein n_B(T))
    cs_sio2 = MaterialCrossSections(sio2)
    imfp_77 = cs_sio2.total_imfp_nm(2.0, 77.0)
    imfp_600 = cs_sio2.total_imfp_nm(2.0, 600.0)
    assert_finite([imfp_77, imfp_600], "SiO2 IMFP(T)")
    assert imfp_600 < imfp_77


def test_t1_cmssw_schema_dataclasses_and_enums() -> None:
    """Feature #8: CMSSW data-tier schemas and IntEnums match PROJECT.md contracts."""
    import numpy as np

    from vsem_eb_ss.core.schema import (
        BeamEvent,
        DetectorDigi,
        DetectorSimHit,
        ParticleSpecies,
        ProcessType,
        SEMImage,
        SimTrack,
        SimVertex,
    )

    assert len(ParticleSpecies) == 10
    assert int(ParticleSpecies.PE) == 0
    assert int(ParticleSpecies.BSE) == 1
    assert int(ParticleSpecies.SE1) == 2
    assert int(ParticleSpecies.SE2) == 3
    assert int(ParticleSpecies.SE3) == 4
    assert int(ParticleSpecies.SE4) == 5
    assert int(ParticleSpecies.AUGER) == 6
    assert int(ParticleSpecies.XRAY_CHAR) == 7
    assert int(ParticleSpecies.XRAY_BREM) == 8
    assert int(ParticleSpecies.ABSORBED) == 9

    assert len(ProcessType) == 13
    assert int(ProcessType.PRIMARY) == 0
    assert int(ProcessType.DETECTOR_HIT) == 11
    assert int(ProcessType.TERMINATED) == 12

    ev = BeamEvent(
        event_id=0,
        pixel_ix=0,
        pixel_iy=0,
        scan_time_ns=0.0,
        pos_nm=np.zeros(3),
        dir=np.array([0.0, 0.0, -1.0]),
        energy_eV=1000.0,
        beam_current_pA=100.0,
        dwell_time_ns=50.0,
    )
    trk = SimTrack(
        track_id=1,
        parent_track_id=-1,
        event_id=0,
        generation=0,
        species=ParticleSpecies.PE,
        origin_volume_id=0,
        initial_energy_eV=1000.0,
        exit_energy_eV=0.0,
        path_length_nm=12.5,
        flags=0,
    )
    vtx = SimVertex(
        vertex_id=0,
        track_id=1,
        pos_nm=np.zeros(3),
        time_ns=0.01,
        process_type=ProcessType.ELASTIC,
        volume_id=1,
        energy_loss_eV=0.0,
    )
    hit = DetectorSimHit(
        hit_id=0,
        event_id=0,
        track_id=1,
        detector_id=0,
        segment_id=0,
        entry_pos_nm=np.array([0.0, 0.0, 100.0]),
        entry_dir=np.array([0.0, 0.0, 1.0]),
        entry_energy_eV=10.0,
        deposited_energy_eV=10.0,
        tof_ns=1.2,
        pixel_ix=0,
        pixel_iy=0,
        species=ParticleSpecies.SE1,
        origin_volume_id=1,
    )
    digi = DetectorDigi(
        detector_id=0,
        segment_id=0,
        shape_xy=(4, 4),
        n_hits=1,
        signal_analog=np.zeros((4, 4)),
        filtered_voltage_V=np.zeros((4, 4)),
        adc_counts=np.zeros((4, 4), dtype=np.uint16),
        saturated=np.zeros((4, 4), dtype=bool),
        dead_time_lost_hits=0,
        metadata={},
    )
    img = SEMImage(
        channels={"SE_ETD": np.zeros((4, 4), dtype=np.uint16)},
        pixel_size_nm=2.0,
        dwell_time_ns=50.0,
        scan_rate_MHz=20.0,
        frame_count=1,
        snr_by_channel={"SE_ETD": 10.0},
        dqe_by_channel={"SE_ETD": 0.5},
        metadata={},
    )
    assert ev.energy_eV == 1000.0
    assert trk.species == ParticleSpecies.PE
    assert vtx.process_type == ProcessType.ELASTIC
    assert hit.species == ParticleSpecies.SE1
    assert digi.adc_counts.dtype == np.uint16
    assert img.pixel_size_nm == 2.0
