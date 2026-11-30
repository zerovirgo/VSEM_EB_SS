"""3D electromagnetic fields and relativistic Lorentz particle pushers."""

from __future__ import annotations

from vsem_eb_ss.fields.em_fields import (
    CompositeEMField,
    DetectorEField,
    EMFieldComponent,
    ExtractorField,
    GridPotentialEField,
    ImmersionMagneticField,
    MagneticImmersionLens,
    RetardingField,
    UniformElectricField,
    UniformMagneticField,
    WienFilter,
    WienFilterField,
)
from vsem_eb_ss.fields.lorentz import (
    LorentzPusher,
    TrajectoryResult,
    boris_step_arrays,
)

__all__ = [
    "CompositeEMField",
    "DetectorEField",
    "EMFieldComponent",
    "ExtractorField",
    "GridPotentialEField",
    "ImmersionMagneticField",
    "LorentzPusher",
    "MagneticImmersionLens",
    "RetardingField",
    "TrajectoryResult",
    "UniformElectricField",
    "UniformMagneticField",
    "WienFilter",
    "WienFilterField",
    "boris_step_arrays",
]
