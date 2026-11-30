"""CMSSW-inspired 5-stage decoupled SEM/EBI simulation pipeline runner.

Stages:
1. ``GEN``  (:meth:`SimulationPipeline.run_gen`)  — Chronological ``BeamEvent`` packet generation.
2. ``SIM``  (:meth:`SimulationPipeline.run_sim`)  — Coupled MC + EM + Charging/ACC transport.
3. ``HIT``  (:meth:`SimulationPipeline.run_hit`)  — Extract & optionally persist ``DetectorSimHit``s.
4. ``DIGI`` (:meth:`SimulationPipeline.run_digi`) — Physical detector response (ETD, In-Lens, BSE-SSD).
5. ``RECO`` (:meth:`SimulationPipeline.run_reco`) — Multi-channel 2D ``SEMImage`` + SNR/DQE.

The ``DIGI -> RECO`` stages are completely decoupled from ``GEN -> SIM`` via
:meth:`SimulationPipeline.redigitize`, enabling fast re-digitization of saved
``.root``, ``.h5``, or ``.parquet`` hits under new detector parameters without
re-running Monte Carlo transport.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vsem_eb_ss.core.schema import (
    BeamEvent,
    DetectorDigi,
    DetectorSimHit,
    ScanConfig,
    SEMImage,
)
from vsem_eb_ss.detectors.base import DetectorBase, pixel_scan_order
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.pipeline.imaging import reconstruct_sem_image
from vsem_eb_ss.pipeline.io import (
    SimResult,
    load_hits,
    save_hdf5,
    save_parquet,
    save_root,
)

DetectorSpec = DetectorBase | ETDConfig | InLensConfig | BSESSDConfig


def _instantiate_detector(spec: DetectorSpec) -> DetectorBase:
    if isinstance(spec, DetectorBase):
        return spec
    if isinstance(spec, ETDConfig):
        return EverhartThornleyDetector(spec)
    if isinstance(spec, InLensConfig):
        return InLensDetector(spec)
    if isinstance(spec, BSESSDConfig):
        return SegmentedBSEDetector(spec)
    raise TypeError(f"Unsupported detector specification type: {type(spec).__name__}")


def _save_sim_result_by_suffix(path: str | Path, sim_result: SimResult) -> Path:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".root":
        return save_root(p, sim_result=sim_result)
    if suffix in (".h5", ".hdf5"):
        return save_hdf5(p, sim_result=sim_result)
    if suffix == ".parquet":
        return save_parquet(p, sim_result=sim_result)
    raise ValueError(
        f"Unsupported output extension {suffix!r}; expected '.root', '.h5', '.hdf5', or '.parquet'"
    )


@dataclass
class PipelineConfig:
    """Configuration for an end-to-end 5-stage :class:`SimulationPipeline` run."""

    scan_config: ScanConfig
    detectors: list[DetectorSpec] = field(default_factory=lambda: [EverhartThornleyDetector()])
    beam_energy_eV: float = 5000.0
    beam_z_nm: float = 500.0
    temperature_K: float = 300.0
    record_trajectories: bool = False
    backend: str = "auto"
    seed: int = 42
    save_hits_path: str | Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.beam_energy_eV <= 0.0:
            raise ValueError(f"beam_energy_eV must be positive, got {self.beam_energy_eV}")
        if self.temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be positive, got {self.temperature_K}")


@dataclass
class PipelineOutput:
    """Complete output of :meth:`SimulationPipeline.run_all`."""

    beam_events: list[BeamEvent]
    sim_result: SimResult
    detector_hits: list[DetectorSimHit]
    digis: dict[str, DetectorDigi]
    sem_image: SEMImage
    stage_timings_s: dict[str, float] = field(default_factory=dict)


class SimulationPipeline:
    """CMSSW-inspired 5-stage decoupled SEM/EBI simulation pipeline."""

    def __init__(
        self,
        geometry: Any = None,
        em_field: Any = None,
        charging_solver: Any = None,
        acc_controller: Any = None,
        beam_generator: Callable[..., list[BeamEvent]] | Any = None,
        transport_engine: Callable[..., SimResult] | Any = None,
    ) -> None:
        self.geometry = geometry
        self.em_field = em_field
        self.charging_solver = charging_solver
        self.acc_controller = acc_controller
        self.beam_generator = beam_generator
        self.transport_engine = transport_engine

    # ------------------------------------------------------------------
    # Stage 1: GEN
    # ------------------------------------------------------------------
    def run_gen(self, config: PipelineConfig) -> list[BeamEvent]:
        """Generate chronological primary electron ``BeamEvent`` packets."""
        rng = np.random.default_rng(config.seed)
        if self.beam_generator is not None:
            if callable(self.beam_generator):
                return list(self.beam_generator(config.scan_config, config.beam_energy_eV, rng))
            if hasattr(self.beam_generator, "generate"):
                return list(self.beam_generator.generate(config.scan_config, config.beam_energy_eV, rng))
            raise TypeError("beam_generator must be callable or provide a .generate(...) method")

        # Lazy import of M4 beam scanner if available
        try:
            from vsem_eb_ss.beam.scanner import generate_beam_events  # type: ignore[import-not-found]

            return list(
                generate_beam_events(
                    config.scan_config,
                    energy_eV=config.beam_energy_eV,
                    z_start_nm=config.beam_z_nm,
                    rng=rng,
                )
            )
        except ImportError:
            pass

        # Built-in chronological Poisson packet generator fallback
        sc = config.scan_config
        order = pixel_scan_order(sc)
        mean_np = sc.mean_electrons_per_pixel
        ox, oy = sc.origin_nm
        events: list[BeamEvent] = []
        event_id = 0
        t_ns = 0.0
        prev_iy = int(order[0, 1]) if len(order) > 0 else 0

        for _frame in range(sc.n_frames):
            for k in range(len(order)):
                ix = int(order[k, 0])
                iy = int(order[k, 1])
                if k > 0 and iy != prev_iy:
                    t_ns += sc.flyback_time_ns
                n_p = int(rng.poisson(mean_np)) if mean_np > 0.0 else 0
                px_x = ox + (ix + 0.5) * sc.pixel_size_nm
                px_y = oy + (iy + 0.5) * sc.pixel_size_nm
                for p in range(n_p):
                    dt_off = (p + 0.5) * (sc.dwell_time_ns / max(n_p, 1))
                    events.append(
                        BeamEvent(
                            event_id=event_id,
                            pixel_ix=ix,
                            pixel_iy=iy,
                            scan_time_ns=t_ns + dt_off,
                            pos_nm=np.array([px_x, px_y, config.beam_z_nm], dtype=np.float64),
                            dir=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                            energy_eV=config.beam_energy_eV,
                            beam_current_pA=sc.beam_current_pA,
                            dwell_time_ns=sc.dwell_time_ns,
                        )
                    )
                    event_id += 1
                t_ns += sc.dwell_time_ns
                prev_iy = iy

        return events

    # ------------------------------------------------------------------
    # Stage 2: SIM
    # ------------------------------------------------------------------
    def run_sim(
        self,
        beam_events: Sequence[BeamEvent],
        config: PipelineConfig,
    ) -> SimResult:
        """Run Monte Carlo + EM + Charging/ACC transport producing :class:`SimResult`."""
        if self.transport_engine is not None:
            if hasattr(self.transport_engine, "run"):
                return self.transport_engine.run(
                    self.geometry,
                    beam_events,
                    em_field=self.em_field,
                    charging_solver=self.charging_solver,
                    acc_controller=self.acc_controller,
                    temperature_K=config.temperature_K,
                    record_trajectories=config.record_trajectories,
                    backend=config.backend,
                )
            if callable(self.transport_engine):
                return self.transport_engine(
                    self.geometry,
                    beam_events,
                    em_field=self.em_field,
                    charging_solver=self.charging_solver,
                    acc_controller=self.acc_controller,
                    temperature_K=config.temperature_K,
                    record_trajectories=config.record_trajectories,
                    backend=config.backend,
                )
            raise TypeError("transport_engine must be callable or provide a .run(...) method")

        # Lazy import of M4 TransportEngine
        try:
            from vsem_eb_ss.transport.engine import TransportEngine  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "M4 TransportEngine (vsem_eb_ss.transport.engine) is not installed; "
                "inject a transport_engine hook into SimulationPipeline(...) to run SIM."
            ) from exc

        engine = TransportEngine()
        return engine.run(
            self.geometry,
            beam_events,
            em_field=self.em_field,
            charging_solver=self.charging_solver,
            acc_controller=self.acc_controller,
            temperature_K=config.temperature_K,
            record_trajectories=config.record_trajectories,
            backend=config.backend,
        )

    # ------------------------------------------------------------------
    # Stage 3: HIT
    # ------------------------------------------------------------------
    def run_hit(
        self,
        sim_result: SimResult,
        save_path: str | Path | None = None,
    ) -> list[DetectorSimHit]:
        """Extract detector hits from ``sim_result`` and optionally persist them."""
        if save_path is not None:
            _save_sim_result_by_suffix(save_path, sim_result)
        return list(sim_result.detector_hits)

    # ------------------------------------------------------------------
    # Stage 4: DIGI
    # ------------------------------------------------------------------
    def run_digi(
        self,
        hits: Sequence[DetectorSimHit],
        detectors: Sequence[DetectorSpec],
        scan_config: ScanConfig,
        *,
        seed: int = 42,
    ) -> tuple[dict[str, DetectorDigi], dict[str, np.ndarray]]:
        """Run physical detector digitization on ``hits``.

        Returns
        -------
        tuple[dict[str, DetectorDigi], dict[str, np.ndarray]]
            ``(digis_by_name, synthesized_extra_channels)``.
        """
        rng = np.random.default_rng(seed)
        digis: dict[str, DetectorDigi] = {}
        extra_channels: dict[str, np.ndarray] = {}

        for idx, spec in enumerate(detectors):
            det = _instantiate_detector(spec)
            key = det.name if det.name not in digis else f"{det.name}_{idx}"
            if isinstance(det, SegmentedBSEDetector):
                seg_digis = det.digitize_segments(hits, scan_config, rng=rng)
                synth = det.synthesize_channels(seg_digis)
                extra_channels.update(synth)
                digis[key] = det.combine_segment_digis(seg_digis, scan_config)
            else:
                digis[key] = det.digitize(hits, scan_config, rng=rng)

        return digis, extra_channels

    # ------------------------------------------------------------------
    # Stage 5: RECO
    # ------------------------------------------------------------------
    def run_reco(
        self,
        digis: Mapping[str, DetectorDigi],
        scan_config: ScanConfig,
        *,
        extra_channels: Mapping[str, np.ndarray] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SEMImage:
        """Reconstruct a multi-channel :class:`SEMImage` with SNR and DQE metrics."""
        return reconstruct_sem_image(
            digis,
            scan_config,
            extra_channels=extra_channels,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # End-to-End Orchestration & Decoupled Re-Digitization
    # ------------------------------------------------------------------
    def run_all(self, config: PipelineConfig) -> PipelineOutput:
        """Execute all 5 stages ``GEN -> SIM -> HIT -> DIGI -> RECO``."""
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        beam_events = self.run_gen(config)
        timings["gen"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        sim_result = self.run_sim(beam_events, config)
        timings["sim"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        hits = self.run_hit(sim_result, save_path=config.save_hits_path)
        timings["hit"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        digis, extra_channels = self.run_digi(
            hits,
            config.detectors,
            config.scan_config,
            seed=config.seed,
        )
        timings["digi"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        sem_image = self.run_reco(
            digis,
            config.scan_config,
            extra_channels=extra_channels,
            metadata={
                "beam_energy_eV": config.beam_energy_eV,
                "temperature_K": config.temperature_K,
                **config.metadata,
            },
        )
        timings["reco"] = time.perf_counter() - t0

        return PipelineOutput(
            beam_events=beam_events,
            sim_result=sim_result,
            detector_hits=hits,
            digis=digis,
            sem_image=sem_image,
            stage_timings_s=timings,
        )

    def redigitize(
        self,
        hits_path: str | Path,
        detector_configs: Sequence[DetectorSpec],
        scan_config: ScanConfig,
        *,
        seed: int = 42,
    ) -> SEMImage:
        """Fast decoupled ``DIGI -> RECO`` from saved ``.root`` / ``.h5`` / ``.parquet`` hits."""
        hits = load_hits(hits_path)
        digis, extra_channels = self.run_digi(
            hits,
            detector_configs,
            scan_config,
            seed=seed,
        )
        return self.run_reco(
            digis,
            scan_config,
            extra_channels=extra_channels,
            metadata={"redigitized_from": str(hits_path)},
        )


__all__ = [
    "DetectorSpec",
    "PipelineConfig",
    "PipelineOutput",
    "SimResult",
    "SimulationPipeline",
]
