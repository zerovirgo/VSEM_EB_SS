"""ROOT TGeo-inspired elements, materials, media, 11-material library, and scattering physics."""

from __future__ import annotations

from vsem_eb_ss.materials.cross_sections import (
    MaterialCrossSections,
    bose_einstein,
    gryzinski_shell_sigma_nm2,
    mott_correction_factor,
    mott_sigma_nm2,
    screened_rutherford_sigma_nm2,
)
from vsem_eb_ss.materials.elements import ELEMENTS, GeoElement, get_element, list_elements
from vsem_eb_ss.materials.library import (
    CANONICAL_MATERIALS,
    VACUUM,
    get_material,
    list_materials,
    register_material,
)
from vsem_eb_ss.materials.material import (
    FieldType,
    GeoMaterial,
    GeoMedium,
    GeoMixture,
    InnerShell,
    MaterialCategory,
    MaterialClass,
)

__all__ = [
    "ELEMENTS",
    "GeoElement",
    "get_element",
    "list_elements",
    "FieldType",
    "GeoMaterial",
    "GeoMedium",
    "GeoMixture",
    "InnerShell",
    "MaterialCategory",
    "MaterialClass",
    "CANONICAL_MATERIALS",
    "VACUUM",
    "get_material",
    "list_materials",
    "register_material",
    "MaterialCrossSections",
    "bose_einstein",
    "gryzinski_shell_sigma_nm2",
    "mott_correction_factor",
    "mott_sigma_nm2",
    "screened_rutherford_sigma_nm2",
]
