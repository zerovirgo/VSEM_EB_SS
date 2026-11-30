"""Comprehensive unit tests for Milestone M1 (foundation_materials).

Covers:
1. .gitignore rules & scripts/check_secrets.py (clean repo + synthetic secrets + .ipynb)
2. core/constants.py (CODATA constants, relativistic & unit conversions)
3. core/backend.py (CPU/CUDA/CUDASIM detection & dispatch)
4. core/schema.py (CMSSW IntEnum values & dataclass contracts)
5. materials/elements.py & materials/material.py (GeoElement, GeoMaterial, GeoMixture, GeoMedium, YAML)
6. materials/library.py (all 11 canonical materials, aliases, custom registration)
7. materials/cross_sections.py (Mott elastic, Drude-Lindhard inelastic, Gryzinski inner-shell,
   dynamic T=77/300/600 K acoustic & Fröhlich LO phonons, threshold/cryo guards, polaron,
   transport sigma(T, D, E), Varshni Eg(T), Arrhenius detrapping, deterministic sampling)
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vsem_eb_ss.core import backend, constants, schema
from vsem_eb_ss.materials import (
    CANONICAL_MATERIALS,
    ELEMENTS,
    FieldType,
    GeoMaterial,
    GeoMedium,
    GeoMixture,
    MaterialCategory,
    MaterialCrossSections,
    bose_einstein,
    get_element,
    get_material,
    gryzinski_shell_sigma_nm2,
    list_elements,
    list_materials,
    mott_correction_factor,
    register_material,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_SECRETS_PATH = REPO_ROOT / "scripts" / "check_secrets.py"


def _load_check_secrets_module():
    spec = importlib.util.spec_from_file_location("check_secrets", CHECK_SECRETS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_secrets"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Security Hygiene (.gitignore & scripts/check_secrets.py)
# ---------------------------------------------------------------------------


class TestSecurityHygiene:
    def test_gitignore_patterns(self) -> None:
        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for required in (".agents/", ".env", "*token*", "*secret*", ".venv/", "!scripts/check_secrets.py"):
            assert required in gitignore_text

    def test_check_secrets_clean_self_and_src(self) -> None:
        mod = _load_check_secrets_module()
        scanned, findings = mod.scan_paths([CHECK_SECRETS_PATH, REPO_ROOT / "src"])
        assert scanned >= 10
        assert findings == []

    def test_check_secrets_detects_synthetic_secrets_and_redacts(self, tmp_path: Path) -> None:
        mod = _load_check_secrets_module()
        # Construct synthetic secrets dynamically so this test file never holds raw patterns
        samples = [
            ("ghp.txt", "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0", "GITHUB_CLASSIC_PAT"),
            ("gho.txt", "gh" + "o_" + "Z9y8X7w6V5u4T3s2R1q0", "GITHUB_OAUTH_TOKEN"),
            ("pat.txt", "github_" + "pat_" + "11ABCDEFG_0123456789abcdef", "GITHUB_FINE_GRAINED_PAT"),
            ("gcp.txt", "AIz" + "aSyDummyTestKey1234567890", "GOOGLE_API_KEY"),
            ("oauth.txt", "ya2" + "9.a0AfH6SMBdummyOAuthToken1234", "GOOGLE_OAUTH_TOKEN"),
            ("openai.txt", "sk" + "-proj-abcdefghijklmnopqrstuvwx", "OPENAI_API_KEY"),
            ("pem.txt", "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBg==\n", "PRIVATE_KEY_HEADER"),
            ("auth.txt", "Authorizatio" + "n: Bearer abcdef1234567890", "AUTH_HEADER"),
            ("url.txt", "https://alice:super" + "pass@github.com/org/repo.git", "URL_EMBEDDED_CREDS"),
            ("tokpath.txt", "cat /opt/anti" + "gravity/tokens/gh.tok", "ANTIGRAVITY_TOKEN_PATH"),
        ]
        for fname, content, expected_rule in samples:
            fpath = tmp_path / fname
            fpath.write_text(content, encoding="utf-8")
            findings = mod.scan_file(fpath)
            assert any(f.rule_id == expected_rule for f in findings), f"Missed {expected_rule}"
            # Verify raw secret is redacted in snippet
            for f in findings:
                assert content not in f.snippet
                assert "***" in f.snippet

    def test_check_secrets_detects_notebook_source_output_metadata(self, tmp_path: Path) -> None:
        mod = _load_check_secrets_module()
        fake_ghp = "gh" + "p_" + "NotebookSourceLeak12345"
        fake_gcp = "AIz" + "aNotebookOutputLeak12345678"
        fake_tok = "/opt/anti" + "gravity/tokens/secret"
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"custom_note": f"path={fake_tok}"},
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": [f"TOKEN = '{fake_ghp}'\n"],
                    "outputs": [
                        {
                            "output_type": "stream",
                            "name": "stdout",
                            "text": [f"leaked {fake_gcp}\n"],
                        }
                    ],
                }
            ],
        }
        nb_path = tmp_path / "leaky.ipynb"
        nb_path.write_text(json.dumps(nb), encoding="utf-8")
        findings = mod.scan_notebook(nb_path)
        rule_ids = {f.rule_id for f in findings}
        assert {"GITHUB_CLASSIC_PAT", "GOOGLE_API_KEY", "ANTIGRAVITY_TOKEN_PATH"} <= rule_ids
        locations = " ".join(f.location for f in findings)
        assert "metadata" in locations
        assert "cell[0].source" in locations
        assert "cell[0].outputs[0]" in locations

        rc = mod.main([str(nb_path)])
        assert rc == 1

    def test_check_secrets_cli_clean_dir_exits_zero(self, tmp_path: Path) -> None:
        (tmp_path / "clean.py").write_text("x = 42\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(CHECK_SECRETS_PATH), str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0


# ---------------------------------------------------------------------------
# 2. Core Constants & Unit Conversions
# ---------------------------------------------------------------------------


class TestCoreConstants:
    def test_unit_identities(self) -> None:
        assert constants.V_PER_NM_TO_MV_CM == pytest.approx(10.0)
        assert constants.V_PER_NM_TO_V_M == pytest.approx(1.0e9)
        assert constants.C_NM_NS == pytest.approx(constants.C_M_S)
        assert constants.M_E_EV_C2 == pytest.approx(510998.95, rel=1e-6)
        assert constants.electrons_per_pixel(10000.0, 10.0) == pytest.approx(624.1509, rel=1e-4)
        assert constants.scan_rate_MHz_to_dwell_ns(100.0) == pytest.approx(10.0)
        assert constants.dwell_ns_to_scan_rate_MHz(10.0) == pytest.approx(100.0)

    def test_relativistic_speed_energy_roundtrip(self) -> None:
        v_1eV = constants.energy_to_speed_nm_ns(1.0)
        assert v_1eV == pytest.approx(5.93097e5, rel=1e-4)

        for energy in (0.0, 0.1, 1.0, 50.0, 1000.0, 30000.0, 200000.0):
            speed = constants.energy_to_speed_nm_ns(energy)
            recovered = constants.speed_nm_ns_to_energy_eV(speed)
            assert recovered == pytest.approx(energy, rel=1e-9, abs=1e-12)

        # Relativistic de Broglie wavelength at 10 keV (~0.01220 nm)
        lam_10keV = constants.de_broglie_wavelength_nm(10000.0)
        assert lam_10keV == pytest.approx(0.012204, rel=1e-3)

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            constants.energy_to_gamma(-1.0)
        with pytest.raises(ValueError):
            constants.speed_nm_ns_to_energy_eV(constants.C_NM_NS)
        with pytest.raises(ValueError):
            constants.de_broglie_wavelength_nm(0.0)
        with pytest.raises(ValueError):
            constants.scan_rate_MHz_to_dwell_ns(0.0)


# ---------------------------------------------------------------------------
# 3. Compute Backend Detection
# ---------------------------------------------------------------------------


class TestBackend:
    def test_cpu_selection_and_cuda_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NUMBA_ENABLE_CUDASIM", raising=False)
        monkeypatch.setattr(backend, "is_cuda_available", lambda: False)
        assert backend.is_cudasim_enabled() is False
        assert backend.select_backend("auto") == "cpu"
        assert backend.select_backend("cpu") == "cpu"
        with pytest.raises(RuntimeError):
            backend.select_backend("cuda")
        with pytest.raises(RuntimeError):
            backend.select_backend("cudasim")
        with pytest.raises(ValueError):
            backend.select_backend("invalid_backend")

        info = backend.get_backend_info("auto")
        assert info.active_backend == "cpu"
        assert info.cuda_available is False
        assert info.cpu_count >= 1
        assert backend.get_array_module("cpu") is np
        assert np.array_equal(backend.to_numpy([1, 2, 3]), np.array([1, 2, 3]))

    def test_cudasim_detection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NUMBA_ENABLE_CUDASIM", "1")
        assert backend.is_cudasim_enabled() is True
        assert backend.is_cuda_available() is False
        assert backend.select_backend("auto") == "cudasim"
        info = backend.get_backend_info("auto")
        assert info.active_backend == "cudasim"
        assert info.cudasim_enabled is True
        assert info.device_name == "CUDASIM"


# ---------------------------------------------------------------------------
# 4. CMSSW Data Tier Schemas
# ---------------------------------------------------------------------------


class TestSchemas:
    def test_enum_values_match_project_contract(self) -> None:
        assert schema.ParticleSpecies.PE == 0
        assert schema.ParticleSpecies.BSE == 1
        assert schema.ParticleSpecies.SE1 == 2
        assert schema.ParticleSpecies.SE2 == 3
        assert schema.ParticleSpecies.SE3 == 4
        assert schema.ParticleSpecies.SE4 == 5
        assert schema.ParticleSpecies.AUGER == 6
        assert schema.ParticleSpecies.XRAY_CHAR == 7
        assert schema.ParticleSpecies.XRAY_BREM == 8
        assert schema.ParticleSpecies.ABSORBED == 9

        assert schema.ProcessType.PRIMARY == 0
        assert schema.ProcessType.ELASTIC == 1
        assert schema.ProcessType.INELASTIC_PLASMON == 2
        assert schema.ProcessType.INELASTIC_IONIZATION == 3
        assert schema.ProcessType.PHONON_ACOUSTIC == 4
        assert schema.ProcessType.PHONON_LO == 5
        assert schema.ProcessType.POLARON_TRAP == 6
        assert schema.ProcessType.BOUNDARY_CROSS == 7
        assert schema.ProcessType.SURFACE_BARRIER == 8
        assert schema.ProcessType.AUGER_EMIT == 9
        assert schema.ProcessType.XRAY_EMIT == 10
        assert schema.ProcessType.DETECTOR_HIT == 11
        assert schema.ProcessType.TERMINATED == 12

    def test_dataclasses_and_validation(self) -> None:
        cfg = schema.ScanConfig(nx=64, ny=64, pixel_size_nm=1.0, dwell_time_ns=10.0)
        assert cfg.scan_rate_MHz == pytest.approx(100.0)
        assert cfg.fov_nm == (64.0, 64.0)
        assert cfg.mean_electrons_per_pixel > 0.0

        ev = schema.BeamEvent(
            event_id=0,
            pixel_ix=1,
            pixel_iy=2,
            scan_time_ns=5.0,
            pos_nm=[0.0, 0.0, 100.0],
            dir=[0.0, 0.0, -1.0],
            energy_eV=1000.0,
            beam_current_pA=100.0,
            dwell_time_ns=10.0,
        )
        assert ev.pos_nm.shape == (3,)
        assert ev.dir.dtype == np.float64

        track = schema.SimTrack(
            track_id=1,
            parent_track_id=0,
            event_id=0,
            generation=1,
            species=schema.ParticleSpecies.SE1,
            origin_volume_id=2,
            initial_energy_eV=15.0,
            exit_energy_eV=8.0,
            path_length_nm=3.5,
            flags=int(schema.TrackFlag.ESCAPED | schema.TrackFlag.DETECTED),
            traj_pos_nm=np.zeros((4, 3)),
        )
        assert track.species is schema.ParticleSpecies.SE1

        digi = schema.DetectorDigi(
            detector_id=0,
            segment_id=0,
            shape_xy=(4, 4),
            n_hits=np.ones((4, 4)),
            signal_analog=np.ones((4, 4)),
            filtered_voltage_V=np.ones((4, 4)),
            adc_counts=np.ones((4, 4)),
            saturated=np.zeros((4, 4)),
        )
        assert digi.adc_counts.dtype == np.uint16
        assert digi.saturated.dtype == np.bool_

        img = schema.SEMImage(
            channels={"SE": np.zeros((4, 4))},
            pixel_size_nm=1.0,
            dwell_time_ns=10.0,
            scan_rate_MHz=100.0,
            frame_count=1,
        )
        assert "SE" in img.channels


# ---------------------------------------------------------------------------
# 5. TGeo Elements, Materials, Mixtures, Media & YAML Serialization
# ---------------------------------------------------------------------------


class TestElementsAndMaterials:
    def test_26_elements_and_lookup(self) -> None:
        assert len(ELEMENTS) == 26
        assert len(list_elements()) == 26
        assert get_element("Si").Z == 14
        assert get_element("silicon").symbol == "Si"
        assert get_element(79).symbol == "Au"
        with pytest.raises(KeyError):
            get_element("Unobtainium")

    def test_geo_mixture_sio2_bragg(self) -> None:
        mix = GeoMixture.from_atom_counts("SiO2_mix", 2.20, {"Si": 1, "O": 2})
        assert mix.Z_eff == pytest.approx(10.805, abs=0.02)
        assert mix.A_eff == pytest.approx(20.028, abs=0.01)
        # Exact ICRU-37 Bragg additivity: exp((14*ln(173) + 16*ln(95)) / 30) = 125.663 eV
        assert mix.mean_excitation_eV == pytest.approx(125.663, abs=0.1)
        assert mix.atom_fractions["Si"] == pytest.approx(1.0 / 3.0)
        assert mix.atom_fractions["O"] == pytest.approx(2.0 / 3.0)

    def test_geo_mixture_add_element_rejects_mixed_modes(self) -> None:
        mix_a = GeoMixture(name="mix_a", density_g_cm3=2.2)
        mix_a.add_element("Si", natoms=1)
        with pytest.raises(ValueError, match="Cannot mix"):
            mix_a.add_element("O", weight_fraction=0.5)

        mix_b = GeoMixture(name="mix_b", density_g_cm3=2.2)
        mix_b.add_element("Si", weight_fraction=0.47)
        with pytest.raises(ValueError, match="Cannot mix"):
            mix_b.add_element("O", natoms=2)
        with pytest.raises(ValueError, match="exceed 1.0"):
            mix_b.add_element("O", weight_fraction=0.70)
        # Atomic failure preserves previous valid weight_fraction state
        mix_b.add_element("O", weight_fraction=0.53)
        assert mix_b.weight_fractions["Si"] == pytest.approx(0.47)
        assert mix_b.weight_fractions["O"] == pytest.approx(0.53)

    def test_yaml_roundtrip_material_and_medium(self, tmp_path: Path) -> None:
        sio2 = get_material("SiO2")
        yaml_str = sio2.to_yaml()
        restored = GeoMaterial.from_yaml(yaml_str)
        assert restored.name == sio2.name
        assert restored.category == sio2.category
        assert restored.Z_eff == pytest.approx(sio2.Z_eff)
        assert restored.band_gap_eV == pytest.approx(sio2.band_gap_eV)
        assert restored.lo_phonon_energy_eV == pytest.approx(sio2.lo_phonon_energy_eV)
        assert len(restored.inner_shells) == len(sio2.inner_shells)
        assert restored.inner_shells[0] == sio2.inner_shells[0]

        yaml_path = tmp_path / "sio2.yaml"
        sio2.save_yaml(yaml_path)
        reloaded = GeoMaterial.load_yaml(yaml_path)
        assert reloaded.to_dict() == sio2.to_dict()

        med = GeoMedium(
            medium_id=3,
            name="oxide_med",
            material=sio2,
            is_sensitive_detector=False,
            field_type=FieldType.GRID_3D,
            temperature_K=300.0,
        )
        med_restored = GeoMedium.from_yaml(med.to_yaml())
        assert med_restored.medium_id == 3
        assert med_restored.field_type is FieldType.GRID_3D
        assert med_restored.material.name == "SiO2"

        with pytest.raises(ValueError):
            GeoMedium(medium_id=1, name="bad_det", material=sio2, is_sensitive_detector=True, detector_id=-1)


# ---------------------------------------------------------------------------
# 6. 11-Material Library & Registry
# ---------------------------------------------------------------------------


class TestMaterialLibrary:
    def test_all_11_canonical_materials_and_aliases(self) -> None:
        available = list_materials()
        for name in CANONICAL_MATERIALS:
            assert name in available
            mat = get_material(name)
            assert mat.name == name
            assert mat.density_g_cm3 > 0.0
            assert mat.number_density_nm3() > 0.0

        assert get_material("sio2") == get_material("SiO2")
        assert get_material("silicon_dioxide") == get_material("SiO2")
        assert get_material("silicon") == get_material("Si")
        assert get_material("pmma") == get_material("PMMA")
        assert get_material("aluminium") == get_material("Al")
        assert get_material("vacuum").category == MaterialCategory.VACUUM

    def test_register_custom_material(self) -> None:
        custom = GeoMixture.from_atom_counts(
            "SiGe_test_custom",
            3.8,
            {"Si": 0.5, "Ge": 0.5},
            category=MaterialCategory.SEMICONDUCTOR,
            band_gap_eV=0.9,
        )
        register_material(custom, aliases=("sige_custom",), overwrite=True)
        assert get_material("sige_custom").name == "SiGe_test_custom"
        with pytest.raises(ValueError):
            register_material(custom, overwrite=False)


# ---------------------------------------------------------------------------
# 7. Scattering Cross-Sections & Dynamic Temperature Physics
# ---------------------------------------------------------------------------


class TestCrossSectionsAndPhysics:
    def test_elastic_imfp_mott_ranges_and_monotonicity(self) -> None:
        xs_si = MaterialCrossSections(get_material("Si"))
        xs_sio2 = MaterialCrossSections(get_material("SiO2"))
        xs_cu = MaterialCrossSections(get_material("Cu"))
        xs_au = MaterialCrossSections(get_material("Au"))

        assert 0.3 <= xs_si.elastic_imfp_nm(100.0) <= 0.8
        assert 0.9 <= xs_si.elastic_imfp_nm(1000.0) <= 1.6
        assert 7.0 <= xs_si.elastic_imfp_nm(10000.0) <= 12.0
        assert 20.0 <= xs_si.elastic_imfp_nm(30000.0) <= 32.0

        assert 0.25 <= xs_sio2.elastic_imfp_nm(100.0) <= 0.7
        assert 0.9 <= xs_sio2.elastic_imfp_nm(1000.0) <= 1.6
        assert 7.5 <= xs_sio2.elastic_imfp_nm(10000.0) <= 13.0
        assert 22.0 <= xs_sio2.elastic_imfp_nm(30000.0) <= 35.0

        assert 0.2 <= xs_cu.elastic_imfp_nm(100.0) <= 0.5
        assert 0.3 <= xs_cu.elastic_imfp_nm(1000.0) <= 0.6
        assert 1.5 <= xs_cu.elastic_imfp_nm(10000.0) <= 2.6
        assert 4.0 <= xs_cu.elastic_imfp_nm(30000.0) <= 7.0

        assert 0.3 <= xs_au.elastic_imfp_nm(100.0) <= 0.8
        assert 0.3 <= xs_au.elastic_imfp_nm(1000.0) <= 0.7
        assert 0.9 <= xs_au.elastic_imfp_nm(10000.0) <= 1.8
        assert 2.0 <= xs_au.elastic_imfp_nm(30000.0) <= 3.8

        # High-Z Au has shorter elastic MFP than Si at >= 1 keV
        assert xs_au.elastic_imfp_nm(1000.0) < xs_si.elastic_imfp_nm(1000.0)
        assert xs_au.elastic_imfp_nm(10000.0) < xs_si.elastic_imfp_nm(10000.0)

        # Strictly increasing for E >= 500 eV
        for xs in (xs_si, xs_sio2, xs_cu, xs_au):
            vals = [xs.elastic_imfp_nm(e) for e in (500.0, 1000.0, 5000.0, 10000.0, 30000.0)]
            assert all(a < b for a, b in zip(vals[:-1], vals[1:], strict=True))

        # Mott correction reduces high-Z screened Rutherford overestimate at 1 keV
        r_mott_au = mott_correction_factor(1000.0, 79.0)
        assert 0.05 < r_mott_au < 0.5

    def test_inelastic_universal_curve_and_bandgap_cutoff(self) -> None:
        xs_si = MaterialCrossSections(get_material("Si"))
        xs_sio2 = MaterialCrossSections(get_material("SiO2"))
        xs_cu = MaterialCrossSections(get_material("Cu"))
        xs_au = MaterialCrossSections(get_material("Au"))

        # Universal curve minimum around 50-100 eV
        for xs in (xs_si, xs_cu, xs_au):
            l10 = xs.inelastic_imfp_nm(10.0)
            l100 = xs.inelastic_imfp_nm(100.0)
            l1000 = xs.inelastic_imfp_nm(1000.0)
            assert l100 < l10
            assert l100 < l1000

        assert 0.3 <= xs_si.inelastic_imfp_nm(80.0) <= 1.0
        assert 1.8 <= xs_si.inelastic_imfp_nm(1000.0) <= 3.2
        assert 12.0 <= xs_si.inelastic_imfp_nm(10000.0) <= 22.0
        assert 30.0 <= xs_si.inelastic_imfp_nm(30000.0) <= 55.0

        # SiO2 band gap cutoff at E < 8.9 eV
        assert math.isinf(xs_sio2.inelastic_imfp_nm(5.0))
        assert xs_sio2.inelastic_imfp_nm(10.0) > 15.0
        assert 0.35 <= xs_sio2.inelastic_imfp_nm(80.0) <= 1.2
        assert 1.6 <= xs_sio2.inelastic_imfp_nm(1000.0) <= 3.2

    def test_frohlich_lo_phonon_threshold_and_cryo_guards(self) -> None:
        xs_sio2 = MaterialCrossSections(get_material("SiO2"))
        xs_cu = MaterialCrossSections(get_material("Cu"))
        xs_si = MaterialCrossSections(get_material("Si"))

        # Exact threshold & below threshold: emission rate == 0, no NaN/Inf
        for e_sub in (0.150, 0.153):
            lam_em, lam_ab = xs_sio2.lo_phonon_imfp_nm(e_sub, temperature_K=300.0)
            assert math.isinf(lam_em)
            assert math.isfinite(lam_ab) and lam_ab > 0.0

        # Smooth onset just above threshold (0.154 eV)
        lam_em_154, _ = xs_sio2.lo_phonon_imfp_nm(0.154, temperature_K=300.0)
        assert 2.0 <= lam_em_154 <= 5.0

        # At 0.5 eV, 300 K
        lam_em_05, _ = xs_sio2.lo_phonon_imfp_nm(0.5, temperature_K=300.0)
        assert 0.4 <= lam_em_05 <= 1.0

        # Cryo (77 K) vs Room (300 K) vs Hot (600 K) absorption rate
        _, ab_77 = xs_sio2.lo_phonon_inv_mfp_nm_inv(0.5, temperature_K=77.0)
        _, ab_300 = xs_sio2.lo_phonon_inv_mfp_nm_inv(0.5, temperature_K=300.0)
        _, ab_600 = xs_sio2.lo_phonon_inv_mfp_nm_inv(0.5, temperature_K=600.0)
        assert 0.0 <= ab_77 < 1.0e-7
        assert ab_77 < ab_300 < ab_600

        # Extreme cryo Bose-Einstein overflow guard (T=1 K, hw=1 eV -> x > 11000)
        assert bose_einstein(1.0, 1.0) == 0.0

        # Conductors and nonpolar Si have zero Fröhlich coupling
        for xs in (xs_cu, xs_si):
            assert xs.lo_phonon_inv_mfp_nm_inv(0.5, 300.0) == (0.0, 0.0)
            assert xs.lo_phonon_imfp_nm(0.5, 300.0) == (math.inf, math.inf)

    def test_acoustic_phonon_temperature_scaling(self) -> None:
        xs_si = MaterialCrossSections(get_material("Si"))
        l77 = xs_si.acoustic_phonon_imfp_nm(1.0, temperature_K=77.0)
        l300 = xs_si.acoustic_phonon_imfp_nm(1.0, temperature_K=300.0)
        l600 = xs_si.acoustic_phonon_imfp_nm(1.0, temperature_K=600.0)
        assert l77 > l300 > l600
        assert 5.0 <= l300 <= 20.0

    def test_polaron_trapping(self) -> None:
        xs_sio2 = MaterialCrossSections(get_material("SiO2"))
        assert xs_sio2.polaron_imfp_nm(0.5) == pytest.approx(1.0 / math.exp(-0.085 * 0.5), rel=1e-6)
        assert xs_sio2.polaron_imfp_nm(100.0) > 4000.0

        for name in ("Cu", "Au", "Si"):
            xs = MaterialCrossSections(get_material(name))
            assert math.isinf(xs.polaron_imfp_nm(0.5))

    def test_temperature_transport_and_detrapping(self) -> None:
        si = get_material("Si")
        assert si.band_gap_eV_at(77.0) > si.band_gap_eV_at(300.0) == pytest.approx(1.12)
        assert si.band_gap_eV_at(300.0) > si.band_gap_eV_at(600.0)
        assert si.band_gap_eV_at(600.0) == pytest.approx(1.03, abs=0.02)

        cu = get_material("Cu")
        assert cu.conductivity_S_m(77.0) > cu.conductivity_S_m(300.0) == pytest.approx(5.96e7)
        assert cu.conductivity_S_m(300.0) > cu.conductivity_S_m(600.0)

        sio2 = get_material("SiO2")
        sig_dark = sio2.conductivity_S_m(300.0, 0.0, 0.0)
        sig_ric = sio2.conductivity_S_m(300.0, 1.0e6, 0.0)
        sig_pf = sio2.conductivity_S_m(300.0, 0.0, 0.5)
        sig_bd = sio2.conductivity_S_m(300.0, 0.0, 1.2)
        assert sig_ric > sig_dark * 1e4
        assert sig_pf > sig_dark * 1e4
        assert sig_bd >= 1.0

        # Arrhenius detrapping cryo underflow guard & field/T enhancement
        r77 = sio2.arrhenius_detrapping_rate_ns_inv(77.0, 0.0)
        r300 = sio2.arrhenius_detrapping_rate_ns_inv(300.0, 0.0)
        r600 = sio2.arrhenius_detrapping_rate_ns_inv(600.0, 0.0)
        r300_field = sio2.arrhenius_detrapping_rate_ns_inv(300.0, 0.5)
        assert r77 == 0.0 or (math.isfinite(r77) and r77 < 1e-50)
        assert r600 > r300 * 1e6
        assert r300_field > r300 * 1e10

    def test_inner_shell_ionization_and_auger_xray_branching(self) -> None:
        si = get_material("Si")
        si_k = si.inner_shells[0]
        assert gryzinski_shell_sigma_nm2(1800.0, si_k.binding_energy_eV, si_k.n_electrons) == 0.0
        sig_3x = gryzinski_shell_sigma_nm2(3.5 * si_k.binding_energy_eV, si_k.binding_energy_eV, si_k.n_electrons)
        sig_10x = gryzinski_shell_sigma_nm2(10.0 * si_k.binding_energy_eV, si_k.binding_energy_eV, si_k.n_electrons)
        assert sig_3x > sig_10x > 0.0

        xs_si = MaterialCrossSections(si)
        xs_cu = MaterialCrossSections(get_material("Cu"))
        rng = np.random.default_rng(12345)

        n_samples = 10000
        si_xrays = sum(
            1
            for _ in range(n_samples)
            if xs_si.sample_shell_relaxation(si_k, rng)[0] is schema.ProcessType.XRAY_EMIT
        )
        cu_k = get_material("Cu").inner_shells[0]
        cu_xrays = sum(
            1
            for _ in range(n_samples)
            if xs_cu.sample_shell_relaxation(cu_k, rng)[0] is schema.ProcessType.XRAY_EMIT
        )

        # Within 4-sigma of fluorescence yield
        assert abs(si_xrays / n_samples - si_k.fluorescence_yield) < 4.0 * math.sqrt(
            si_k.fluorescence_yield * (1.0 - si_k.fluorescence_yield) / n_samples
        )
        assert abs(cu_xrays / n_samples - cu_k.fluorescence_yield) < 4.0 * math.sqrt(
            cu_k.fluorescence_yield * (1.0 - cu_k.fluorescence_yield) / n_samples
        )

    def test_sample_scattering_contract_and_determinism(self) -> None:
        energies = (0.05, 0.153, 0.154, 1.0, 10.0, 100.0, 1000.0, 30000.0)
        temps = (77.0, 300.0, 600.0)

        for mat_name in ("Si", "SiO2", "Cu", "Au", "PMMA"):
            xs = MaterialCrossSections(get_material(mat_name))
            rng1 = np.random.default_rng(2026)
            rng2 = np.random.default_rng(2026)
            for temp in temps:
                for energy in energies:
                    imfp = xs.total_imfp_nm(energy, temp)
                    assert math.isfinite(imfp) and imfp > 0.0
                    out1 = xs.sample_scattering(energy, temp, rng1)
                    out2 = xs.sample_scattering(energy, temp, rng2)
                    assert out1 == out2
                    proc, dE, cos_th, phi, se_eV = out1
                    assert isinstance(proc, schema.ProcessType)
                    assert math.isfinite(dE)
                    assert -1.0 <= cos_th <= 1.0
                    assert 0.0 <= phi <= 2.0 * math.pi
                    assert math.isfinite(se_eV) and se_eV >= 0.0
