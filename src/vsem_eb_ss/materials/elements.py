"""ROOT TGeoElement-inspired periodic table subset for SEM & EBI simulations.

Atomic weights follow IUPAC 2021 standard values; mean excitation potentials I
follow ICRU Report 37; K/L3 binding energies and K-shell fluorescence yields
follow the LBNL X-Ray Data Booklet.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeoElement:
    """Immutable element descriptor modeled after ROOT's TGeoElement."""

    Z: int
    A: float  # Standard atomic weight (g/mol)
    symbol: str  # IUPAC symbol, e.g. "Si"
    name: str  # Full name, e.g. "Silicon"
    mean_excitation_eV: float | None = None  # ICRU-37 mean excitation potential I (eV)
    k_shell_binding_eV: float = 0.0  # K-shell binding energy (eV)
    fluorescence_yield_k: float = 0.0  # K-shell fluorescence yield omega_K in [0, 1]
    l_shell_binding_eV: float = 0.0  # L3-shell binding energy (eV)

    def __post_init__(self) -> None:
        if self.Z < 1:
            raise ValueError(f"Atomic number Z must be >= 1, got {self.Z}")
        if self.A <= 0.0:
            raise ValueError(f"Atomic weight A must be > 0, got {self.A}")
        if self.mean_excitation_eV is None:
            known = globals().get("_BY_Z", {}).get(self.Z)
            resolved_i = known.mean_excitation_eV if known is not None else 10.0 * float(self.Z)
            object.__setattr__(self, "mean_excitation_eV", float(resolved_i))
        assert self.mean_excitation_eV is not None
        if self.mean_excitation_eV <= 0.0:
            raise ValueError(
                f"mean_excitation_eV must be > 0, got {self.mean_excitation_eV}"
            )
        if self.k_shell_binding_eV < 0.0:
            raise ValueError(
                f"k_shell_binding_eV must be >= 0, got {self.k_shell_binding_eV}"
            )
        if not (0.0 <= self.fluorescence_yield_k <= 1.0):
            raise ValueError(
                f"fluorescence_yield_k must be in [0, 1], got {self.fluorescence_yield_k}"
            )
        if self.l_shell_binding_eV < 0.0:
            raise ValueError(
                f"l_shell_binding_eV must be >= 0, got {self.l_shell_binding_eV}"
            )


_ELEMENT_LIST: tuple[GeoElement, ...] = (
    GeoElement(1, 1.008, "H", "Hydrogen", 19.2, 13.6, 0.0000, 0.0),
    GeoElement(5, 10.81, "B", "Boron", 76.0, 188.0, 0.0005, 0.0),
    GeoElement(6, 12.011, "C", "Carbon", 78.0, 284.2, 0.0028, 0.0),
    GeoElement(7, 14.007, "N", "Nitrogen", 82.0, 409.9, 0.0052, 0.0),
    GeoElement(8, 15.999, "O", "Oxygen", 95.0, 543.1, 0.0083, 0.0),
    GeoElement(9, 18.998, "F", "Fluorine", 115.0, 696.7, 0.0130, 0.0),
    GeoElement(13, 26.982, "Al", "Aluminum", 166.0, 1559.6, 0.0380, 72.5),
    GeoElement(14, 28.085, "Si", "Silicon", 173.0, 1839.0, 0.0490, 99.2),
    GeoElement(15, 30.974, "P", "Phosphorus", 173.0, 2145.5, 0.0630, 135.0),
    GeoElement(18, 39.948, "Ar", "Argon", 188.0, 3205.9, 0.1180, 248.4),
    GeoElement(22, 47.867, "Ti", "Titanium", 233.0, 4966.4, 0.2190, 453.8),
    GeoElement(24, 51.996, "Cr", "Chromium", 257.0, 5989.2, 0.2820, 574.1),
    GeoElement(26, 55.845, "Fe", "Iron", 286.0, 7112.0, 0.3470, 706.8),
    GeoElement(28, 58.693, "Ni", "Nickel", 311.0, 8332.8, 0.4140, 852.7),
    GeoElement(29, 63.546, "Cu", "Copper", 322.0, 8978.9, 0.4450, 932.7),
    GeoElement(31, 69.723, "Ga", "Gallium", 334.0, 10367.1, 0.5070, 1116.4),
    GeoElement(32, 72.630, "Ge", "Germanium", 350.0, 11103.1, 0.5350, 1217.0),
    GeoElement(33, 74.922, "As", "Arsenic", 347.0, 11866.7, 0.5620, 1323.6),
    GeoElement(42, 95.95, "Mo", "Molybdenum", 424.0, 19999.5, 0.7640, 2520.0),
    GeoElement(44, 101.07, "Ru", "Ruthenium", 441.0, 22117.2, 0.7930, 2838.0),
    GeoElement(50, 118.71, "Sn", "Tin", 488.0, 29200.1, 0.8590, 3928.8),
    GeoElement(72, 178.49, "Hf", "Hafnium", 705.0, 65350.8, 0.9540, 9560.7),
    GeoElement(73, 180.948, "Ta", "Tantalum", 718.0, 67416.4, 0.9560, 9881.1),
    GeoElement(74, 183.84, "W", "Tungsten", 727.0, 69525.0, 0.9570, 10206.8),
    GeoElement(78, 195.084, "Pt", "Platinum", 790.0, 78394.8, 0.9630, 11563.7),
    GeoElement(79, 196.967, "Au", "Gold", 790.0, 80724.9, 0.9640, 11918.7),
)

ELEMENTS: dict[str, GeoElement] = {el.symbol: el for el in _ELEMENT_LIST}
_BY_SYMBOL_LOWER: dict[str, GeoElement] = {el.symbol.lower(): el for el in _ELEMENT_LIST}
_BY_NAME_LOWER: dict[str, GeoElement] = {el.name.lower(): el for el in _ELEMENT_LIST}
_BY_Z: dict[int, GeoElement] = {el.Z: el for el in _ELEMENT_LIST}


def get_element(key: str | int) -> GeoElement:
    """Look up a GeoElement by symbol (case-insensitive), full name, or atomic number Z."""
    if isinstance(key, int) and not isinstance(key, bool):
        if key in _BY_Z:
            return _BY_Z[key]
        raise KeyError(f"Unknown element atomic number Z={key}")
    if isinstance(key, str):
        norm = key.strip().lower()
        if norm in _BY_SYMBOL_LOWER:
            return _BY_SYMBOL_LOWER[norm]
        if norm in _BY_NAME_LOWER:
            return _BY_NAME_LOWER[norm]
        raise KeyError(f"Unknown element {key!r}. Available: {list_elements()}")
    raise KeyError(f"Unsupported element lookup key type: {type(key).__name__}")


def list_elements() -> list[str]:
    """Return a sorted list of all available element symbols."""
    return sorted(ELEMENTS.keys())
