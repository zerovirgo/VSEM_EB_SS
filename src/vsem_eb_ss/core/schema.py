"""CMSSW-inspired shared data tier schemas for VSEM_EB_SS.

Matches the Interface Contracts defined in PROJECT.md verbatim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum, IntFlag
from typing import Any

import numpy as np

from vsem_eb_ss.core.constants import dwell_ns_to_scan_rate_MHz, electrons_per_pixel

SCHEMA_VERSION: str = "1.0.0"


class _DefaultOrigin(tuple):
    """Tuple subclass marking a defaulted ScanConfig.origin_nm across dataclasses.replace()."""


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    if isinstance(value, (int, np.integer)):
        ival = int(value)
    elif isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{name} must be a finite integer >= 1, got {value!r}")
        ival = int(fval)
    else:
        try:
            ival = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite integer >= 1, got {value!r}") from exc
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return ival


class ParticleSpecies(IntEnum):
    """Unambiguous electron/photon particle genealogy classification."""

    PE = 0
    BSE = 1
    SE1 = 2
    SE2 = 3
    SE3 = 4
    SE4 = 5
    AUGER = 6
    XRAY_CHAR = 7
    XRAY_BREM = 8
    ABSORBED = 9


class ProcessType(IntEnum):
    """Physical interaction / boundary / detector vertex process classification."""

    PRIMARY = 0
    ELASTIC = 1
    INELASTIC_PLASMON = 2
    INELASTIC_IONIZATION = 3
    PHONON_ACOUSTIC = 4
    PHONON_LO = 5
    POLARON_TRAP = 6
    BOUNDARY_CROSS = 7
    SURFACE_BARRIER = 8
    AUGER_EMIT = 9
    XRAY_EMIT = 10
    DETECTOR_HIT = 11
    TERMINATED = 12


class TrackFlag(IntFlag):
    """Bitmask flags describing track termination and transport history."""

    NONE = 0
    ESCAPED = 1 << 0
    DETECTED = 1 << 1
    TRAPPED = 1 << 2
    TERMINATED = 1 << 3
    REFLECTED = 1 << 4


class ScanPattern(str, Enum):
    """Supported SEM / E-Beam Inspection scan pattern modes."""

    RASTER = "raster"
    SERPENTINE = "serpentine"
    INTERLACED = "interlaced"
    LEAPFROG = "leapfrog"
    RANDOM_VECTOR = "random_vector"
    MULTI_FRAME = "multi_frame"

    @classmethod
    def _missing_(cls, value: object) -> ScanPattern | None:
        if isinstance(value, str):
            norm = value.strip().lower()
            for member in cls:
                if member.value == norm or member.name.lower() == norm:
                    return member
        return None


def _coerce_vec3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    return arr


@dataclass
class ScanConfig:
    """Beam scan configuration shared across GEN, SIM, DIGI, and RECO stages."""

    nx: int
    ny: int
    pixel_size_nm: float
    dwell_time_ns: float
    beam_current_pA: float = 100.0
    pattern: ScanPattern = ScanPattern.RASTER
    n_frames: int = 1
    flyback_time_ns: float = 0.0
    interlace_stride: int = 2
    origin_nm: tuple[float, float] | None = None
    seed: int = 42
    _origin_defaulted: bool = field(default=False, init=False, repr=False, compare=False)

    def __init__(
        self,
        nx: int,
        ny: int,
        pixel_size_nm: float,
        dwell_time_ns: float,
        beam_current_pA: float = 100.0,
        pattern: ScanPattern = ScanPattern.RASTER,
        n_frames: int = 1,
        flyback_time_ns: float = 0.0,
        interlace_stride: int = 2,
        origin_nm: tuple[float, float] | None = None,
        seed: int = 42,
        frame_count: int | None = None,
    ) -> None:
        self.nx = nx
        self.ny = ny
        self.pixel_size_nm = pixel_size_nm
        self.dwell_time_ns = dwell_time_ns
        self.beam_current_pA = beam_current_pA
        self.pattern = pattern
        self.n_frames = (
            _validate_positive_int(frame_count, "frame_count")
            if frame_count is not None
            else n_frames
        )
        self.flyback_time_ns = flyback_time_ns
        self.interlace_stride = interlace_stride
        self.origin_nm = origin_nm
        self.seed = seed
        self._origin_defaulted = False
        self.__post_init__()

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError(f"nx and ny must be positive, got ({self.nx}, {self.ny})")
        if not math.isfinite(self.pixel_size_nm) or self.pixel_size_nm <= 0.0:
            raise ValueError(
                f"pixel_size_nm must be finite and positive, got {self.pixel_size_nm}"
            )
        if not math.isfinite(self.dwell_time_ns) or self.dwell_time_ns <= 0.0:
            raise ValueError(
                f"dwell_time_ns must be finite and positive, got {self.dwell_time_ns}"
            )
        if not math.isfinite(self.beam_current_pA) or self.beam_current_pA <= 0.0:
            raise ValueError(
                f"beam_current_pA must be finite and positive, got {self.beam_current_pA}"
            )
        self.n_frames = _validate_positive_int(self.n_frames, "n_frames")
        if not math.isfinite(self.flyback_time_ns) or self.flyback_time_ns < 0.0:
            raise ValueError(
                f"flyback_time_ns must be finite and >= 0, got {self.flyback_time_ns}"
            )
        if self.interlace_stride < 1:
            raise ValueError(f"interlace_stride must be >= 1, got {self.interlace_stride}")
        self.pattern = ScanPattern(self.pattern)
        if self.origin_nm is None:
            self.origin_nm = _DefaultOrigin((0.0, 0.0))
            self._origin_defaulted = True
        else:
            if len(self.origin_nm) != 2:
                raise ValueError(f"origin_nm must have length 2, got {self.origin_nm!r}")
            ox = float(self.origin_nm[0])
            oy = float(self.origin_nm[1])
            if not (math.isfinite(ox) and math.isfinite(oy)):
                raise ValueError(f"origin_nm entries must be finite, got {self.origin_nm!r}")
            if isinstance(self.origin_nm, _DefaultOrigin):
                self.origin_nm = _DefaultOrigin((ox, oy))
                self._origin_defaulted = True
            else:
                self.origin_nm = (ox, oy)
                self._origin_defaulted = False

    @property
    def frame_count(self) -> int:
        return self.n_frames

    @frame_count.setter
    def frame_count(self, value: int) -> None:
        self.n_frames = _validate_positive_int(value, "frame_count")

    @property
    def scan_rate_MHz(self) -> float:
        return dwell_ns_to_scan_rate_MHz(self.dwell_time_ns)

    @property
    def fov_nm(self) -> tuple[float, float]:
        return (self.nx * self.pixel_size_nm, self.ny * self.pixel_size_nm)

    @property
    def mean_electrons_per_pixel(self) -> float:
        return electrons_per_pixel(self.beam_current_pA, self.dwell_time_ns)


@dataclass
class BeamEvent:
    """[1. GEN] Chronological primary electron packet emitted by the electron column."""

    event_id: int
    pixel_ix: int
    pixel_iy: int
    scan_time_ns: float
    pos_nm: np.ndarray
    dir: np.ndarray
    energy_eV: float
    beam_current_pA: float
    dwell_time_ns: float

    def __post_init__(self) -> None:
        self.pos_nm = _coerce_vec3(self.pos_nm, "pos_nm")
        self.dir = _coerce_vec3(self.dir, "dir")
        if not np.all(np.isfinite(self.pos_nm)):
            raise ValueError(f"pos_nm must be finite, got {self.pos_nm}")
        if not np.all(np.isfinite(self.dir)):
            raise ValueError(f"dir must be finite, got {self.dir}")
        if not math.isfinite(self.scan_time_ns):
            raise ValueError(f"scan_time_ns must be finite, got {self.scan_time_ns}")
        if not math.isfinite(self.energy_eV) or self.energy_eV < 0.0:
            raise ValueError(f"energy_eV must be finite and non-negative, got {self.energy_eV}")
        if not math.isfinite(self.beam_current_pA) or self.beam_current_pA < 0.0:
            raise ValueError(
                f"beam_current_pA must be finite and non-negative, got {self.beam_current_pA}"
            )
        if not math.isfinite(self.dwell_time_ns) or self.dwell_time_ns < 0.0:
            raise ValueError(
                f"dwell_time_ns must be finite and non-negative, got {self.dwell_time_ns}"
            )


@dataclass
class SimTrack:
    """[2. SIM] Complete particle track record with genealogy and optional 3D trajectory."""

    track_id: int
    parent_track_id: int
    event_id: int
    generation: int
    species: ParticleSpecies
    origin_volume_id: int
    initial_energy_eV: float
    exit_energy_eV: float
    path_length_nm: float
    flags: int = 0
    traj_pos_nm: np.ndarray | None = None
    traj_energy_eV: np.ndarray | None = None
    traj_time_ns: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.species = ParticleSpecies(self.species)
        if self.traj_pos_nm is not None:
            arr = np.asarray(self.traj_pos_nm, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(f"traj_pos_nm must have shape (N, 3), got {arr.shape}")
            self.traj_pos_nm = arr
        if self.traj_energy_eV is not None:
            self.traj_energy_eV = np.asarray(self.traj_energy_eV, dtype=np.float64)
        if self.traj_time_ns is not None:
            self.traj_time_ns = np.asarray(self.traj_time_ns, dtype=np.float64)


@dataclass
class SimVertex:
    """[2. SIM] Individual scattering, boundary, or emission vertex along a track."""

    vertex_id: int
    track_id: int
    pos_nm: np.ndarray
    time_ns: float
    process_type: ProcessType
    volume_id: int
    energy_loss_eV: float

    def __post_init__(self) -> None:
        self.pos_nm = _coerce_vec3(self.pos_nm, "pos_nm")
        self.process_type = ProcessType(self.process_type)


@dataclass
class DetectorSimHit:
    """[3. HIT] Physical particle entry into a sensitive 3D detector volume."""

    hit_id: int
    event_id: int
    track_id: int
    detector_id: int
    segment_id: int
    entry_pos_nm: np.ndarray
    entry_dir: np.ndarray
    entry_energy_eV: float
    deposited_energy_eV: float
    tof_ns: float
    pixel_ix: int
    pixel_iy: int
    species: ParticleSpecies
    origin_volume_id: int

    def __post_init__(self) -> None:
        self.entry_pos_nm = _coerce_vec3(self.entry_pos_nm, "entry_pos_nm")
        self.entry_dir = _coerce_vec3(self.entry_dir, "entry_dir")
        self.species = ParticleSpecies(self.species)


@dataclass
class DetectorDigi:
    """[4. DIGI] Digitized detector response (re-runnable without re-running MC)."""

    detector_id: int
    segment_id: int
    shape_xy: tuple[int, int]
    n_hits: np.ndarray
    signal_analog: np.ndarray
    filtered_voltage_V: np.ndarray
    adc_counts: np.ndarray
    saturated: np.ndarray
    dead_time_lost_hits: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.shape_xy = (int(self.shape_xy[0]), int(self.shape_xy[1]))
        self.n_hits = np.asarray(self.n_hits, dtype=np.int64)
        self.signal_analog = np.asarray(self.signal_analog, dtype=np.float64)
        self.filtered_voltage_V = np.asarray(self.filtered_voltage_V, dtype=np.float64)
        self.adc_counts = np.asarray(self.adc_counts, dtype=np.uint16)
        self.saturated = np.asarray(self.saturated, dtype=np.bool_)


@dataclass
class SEMImage:
    """[5. RECO] Reconstructed multi-channel 2D SEM / EBI image with metrology metrics."""

    channels: dict[str, np.ndarray]
    pixel_size_nm: float
    dwell_time_ns: float
    scan_rate_MHz: float
    frame_count: int
    snr_by_channel: dict[str, float] = field(default_factory=dict)
    dqe_by_channel: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.pixel_size_nm) or self.pixel_size_nm <= 0.0:
            raise ValueError(
                f"pixel_size_nm must be finite and positive, got {self.pixel_size_nm}"
            )
        if not math.isfinite(self.dwell_time_ns) or self.dwell_time_ns <= 0.0:
            raise ValueError(
                f"dwell_time_ns must be finite and positive, got {self.dwell_time_ns}"
            )
        if not math.isfinite(self.scan_rate_MHz) or self.scan_rate_MHz <= 0.0:
            raise ValueError(
                f"scan_rate_MHz must be finite and positive, got {self.scan_rate_MHz}"
            )
        if self.frame_count < 1:
            raise ValueError(f"frame_count must be >= 1, got {self.frame_count}")
