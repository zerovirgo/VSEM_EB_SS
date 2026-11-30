"""Tier 2 E2E tests — Materials & Temperature Boundary, Stability, and Negative Cases.

Covers numerical stability at Fröhlich LO phonon thresholds, cryo 77 K underflow
guards, polaron trapping cutoffs, and invalid material/energy/temperature inputs.
"""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.tier2


def test_t2_frohlich_lo_phonon_threshold_no_nan_or_domain_error(rng: Any) -> None:
    """Feature #5: Fröhlich LO phonon threshold E ~ hbar*omega_LO produces no NaN or domain error."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    cs = MaterialCrossSections(get_material("SiO2"))
    for E in (0.10, 0.153, 0.1530001, 0.154):
        imfp = cs.total_imfp_nm(E, 300.0)
        assert_finite(imfp, f"SiO2 total_imfp_nm({E})")
        assert imfp > 0.0
        for _ in range(30):
            proc, dE, cos_th, phi, e_sec = cs.sample_scattering(E, 300.0, rng)
            assert_finite([dE, cos_th, phi, e_sec], f"SiO2 sample_scattering({E})")
            assert -1.0 <= cos_th <= 1.0
            assert E - dE >= -1e-9, f"Negative residual kinetic energy {E - dE} at E={E}, proc={proc}"


def test_t2_cryo_77k_bose_einstein_and_arrhenius_underflow_guard() -> None:
    """Feature #7: Cryo 77 K Bose-Einstein and Arrhenius E_t/(k_B T) > 300 never underflow to NaN/Inf."""
    from tests.e2e.helpers import assert_finite

    from vsem_eb_ss.charging.transport import ChargeTransportModel
    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    for mat_name in ("SiO2", "PMMA"):
        mat = get_material(mat_name)
        cond = mat.conductivity_S_m(77.0, 0.0, 0.0)
        assert_finite(cond, f"{mat_name} conductivity at 77 K")
        assert cond >= 0.0

        cs = MaterialCrossSections(mat)
        for E in (0.5, 5.0, 500.0):
            imfp = cs.total_imfp_nm(E, 77.0)
            assert_finite(imfp, f"{mat_name} IMFP({E}, 77K)")
            assert imfp > 0.0

        ctm = ChargeTransportModel(material=mat, trap_depth_eV=2.0)
        rate = ctm.srh_detrapping_rate_s(temperature_K=77.0)
        assert_finite(rate, f"{mat_name} Arrhenius rate at 77 K")
        assert rate >= 0.0


def test_t2_polaron_trapping_insulator_vs_metal_cutoff(rng: Any) -> None:
    """Features #5, #17: Insulator SiO2 exhibits polaron trapping at 0.2 eV; metal Cu has zero."""
    from vsem_eb_ss.core.schema import ProcessType
    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    cs_sio2 = MaterialCrossSections(get_material("SiO2"))
    cs_cu = MaterialCrossSections(get_material("Cu"))

    sio2_traps = 0
    cu_traps = 0
    for _ in range(300):
        p_ox, *_ = cs_sio2.sample_scattering(0.2, 300.0, rng)
        if p_ox == ProcessType.POLARON_TRAP:
            sio2_traps += 1
        p_cu, *_ = cs_cu.sample_scattering(0.2, 300.0, rng)
        if p_cu == ProcessType.POLARON_TRAP:
            cu_traps += 1

    assert sio2_traps > 0, "Expected non-zero polaron trapping in SiO2 at 0.2 eV"
    assert cu_traps == 0, f"Metal Cu must not exhibit polaron trapping, got {cu_traps}"


def test_t2_invalid_material_name_raises_error() -> None:
    """Feature #4: Unknown or empty material names raise KeyError or ValueError."""
    from vsem_eb_ss.materials.library import get_material

    for bad_name in ("NonExistentMaterial_XYZ", ""):
        with pytest.raises((KeyError, ValueError)):
            get_material(bad_name)


def test_t2_negative_energy_and_temperature_rejected() -> None:
    """Features #6, #7: Negative/zero energy or temperature raises ValueError."""
    from vsem_eb_ss.materials.cross_sections import MaterialCrossSections
    from vsem_eb_ss.materials.library import get_material

    si = get_material("Si")
    cs = MaterialCrossSections(si)

    with pytest.raises(ValueError):
        cs.total_imfp_nm(-10.0, 300.0)
    with pytest.raises(ValueError):
        cs.total_imfp_nm(100.0, -5.0)
    with pytest.raises(ValueError):
        cs.total_imfp_nm(100.0, 0.0)
    with pytest.raises(ValueError):
        si.conductivity_S_m(-1.0, 0.0, 0.0)


def test_t2_invalid_mixture_fractions_and_nonpositive_density_rejected() -> None:
    """Feature #3: Non-positive material density or invalid mixture fractions raise ValueError."""
    from vsem_eb_ss.materials.elements import GeoElement
    from vsem_eb_ss.materials.material import GeoMaterial, GeoMixture

    with pytest.raises(ValueError):
        GeoMaterial(name="bad_zero", density_g_cm3=0.0, Z=14, A=28.085)
    with pytest.raises(ValueError):
        GeoMaterial(name="bad_neg", density_g_cm3=-2.33, Z=14, A=28.085)

    mix = GeoMixture(name="bad_mix", density_g_cm3=2.2)
    el_si = GeoElement(name="Silicon", symbol="Si", Z=14, A=28.085)
    with pytest.raises(ValueError):
        mix.add_element(el_si, weight_fraction=-0.5)
