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

import math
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
    geometry: Any = None
    beam_config: Any = None
    em_field: Any = None
    charging_solver: Any = None
    acc_controller: Any = None

    def __post_init__(self) -> None:
        if self.beam_config is not None:
            b_cfg = getattr(self.beam_config, "config", self.beam_config)
            if hasattr(b_cfg, "energy_eV"):
                self.beam_energy_eV = float(b_cfg.energy_eV)
            if hasattr(b_cfg, "emission_z_nm") and self.beam_z_nm == 500.0:
                self.beam_z_nm = float(b_cfg.emission_z_nm)
        if not math.isfinite(self.beam_energy_eV) or self.beam_energy_eV <= 0.0:
            raise ValueError(
                f"beam_energy_eV must be finite and positive, got {self.beam_energy_eV}"
            )
        if not math.isfinite(self.beam_z_nm):
            raise ValueError(f"beam_z_nm must be finite, got {self.beam_z_nm}")
        if not math.isfinite(self.temperature_K) or self.temperature_K <= 0.0:
            raise ValueError(
                f"temperature_K must be finite and positive, got {self.temperature_K}"
            )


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

    def _resolve_active_geometry(self, config: PipelineConfig) -> Any:
        return config.geometry if config.geometry is not None else self.geometry

    def _resolve_safe_emission_z_nm(
        self,
        geometry: Any,
        scan_config: ScanConfig,
        requested_z_nm: float,
    ) -> float:
        """Ensure emission_z_nm lies inside unobstructed vacuum above the specimen."""
        req_z = float(requested_z_nm)
        if geometry is None:
            return req_z
        try:
            from vsem_eb_ss.geometry.navigator import CompiledGeometry, Navigator
            from vsem_eb_ss.geometry.semiconductor import VolumeRole
            from vsem_eb_ss.geometry.volume import GeoManager
            from vsem_eb_ss.materials.material import MaterialCategory

            if isinstance(geometry, Navigator):
                nav = geometry
                compiled = nav.compiled
            elif isinstance(geometry, CompiledGeometry):
                compiled = geometry
                nav = Navigator(compiled)
            elif isinstance(geometry, GeoManager):
                compiled = geometry.compile()
                nav = Navigator(compiled)
            else:
                return req_z
        except (ImportError, TypeError, AttributeError):
            return req_z

        obstacle_roles = frozenset(
            (
                int(VolumeRole.CHAMBER_WALL),
                int(VolumeRole.POLE_PIECE),
                int(VolumeRole.APERTURE),
                int(VolumeRole.DETECTOR),
                int(VolumeRole.DETECTOR_HOUSING),
            )
        )

        def _is_vacuum_medium(mid: int) -> bool:
            med = compiled.medium_map.get(int(mid))
            return med is not None and med.material.category == MaterialCategory.VACUUM

        def _is_obstacle_node(nid: int) -> bool:
            if nid <= 0 or nid >= compiled.n_geo_nodes:
                return False
            return (
                bool(compiled.node_is_sensitive[nid])
                or int(compiled.node_role[nid]) in obstacle_roles
            )

        def _is_specimen_node(nid: int) -> bool:
            if nid <= 0 or nid >= compiled.n_geo_nodes:
                return False
            if _is_obstacle_node(nid):
                return False
            if int(compiled.node_role[nid]) != int(VolumeRole.SPECIMEN):
                return False
            return not _is_vacuum_medium(int(compiled.node_medium_id[nid]))

        # Representative XY sample points across the scan ROI (center + pixel-center corners)
        ox, oy = float(scan_config.origin_nm[0]), float(scan_config.origin_nm[1])
        px = float(scan_config.pixel_size_nm)
        nx = max(int(scan_config.nx), 1)
        ny = max(int(scan_config.ny), 1)
        x0 = ox + 0.5 * px
        x1 = ox + (nx - 0.5) * px
        y0 = oy + 0.5 * px
        y1 = oy + (ny - 0.5) * px
        cx = ox + 0.5 * nx * px
        cy = oy + 0.5 * ny * px
        roi_x_min, roi_x_max = min(x0, x1), max(x0, x1)
        roi_y_min, roi_y_max = min(y0, y1), max(y0, y1)

        world_x_min, world_y_min, world_z_min = (
            float(compiled.world_bbox_min[0]),
            float(compiled.world_bbox_min[1]),
            float(compiled.world_bbox_min[2]),
        )
        world_x_max, world_y_max, world_z_max = (
            float(compiled.world_bbox_max[0]),
            float(compiled.world_bbox_max[1]),
            float(compiled.world_bbox_max[2]),
        )
        eps = max(float(compiled.epsil_nm) * 10.0, 1.0e-3)

        raw_samples = [(cx, cy), (x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        sample_xy: list[tuple[float, float]] = []
        for sx, sy in raw_samples:
            if not (world_x_min + eps < sx < world_x_max - eps):
                continue
            if not (world_y_min + eps < sy < world_y_max - eps):
                continue
            if all(abs(sx - q[0]) > 1.0e-12 or abs(sy - q[1]) > 1.0e-12 for q in sample_xy):
                sample_xy.append((sx, sy))
        if not sample_xy:
            sample_xy = [(cx, cy)]

        # Compute specimen vertical extent from compiled specimen nodes
        spec_z_maxs: list[float] = []
        spec_z_mins: list[float] = []
        for nid in range(1, compiled.n_geo_nodes):
            if _is_specimen_node(nid):
                spec_z_maxs.append(float(compiled.node_bbox_max[nid, 2]))
                spec_z_mins.append(float(compiled.node_bbox_min[nid, 2]))
        if spec_z_maxs:
            z_specimen_top = max(spec_z_maxs)
            z_specimen_bottom = min(spec_z_mins)
        else:
            z_specimen_top = 0.0
            z_specimen_bottom = 0.0

        down_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        def _is_unobstructed_vacuum_z(z_val: float) -> bool:
            if z_val <= z_specimen_top + eps:
                return False
            if not (world_z_min + eps < z_val < world_z_max - eps):
                return False
            max_dn = max(1.0, z_val - world_z_min)
            for sx, sy in sample_xy:
                pos = np.array([sx, sy, z_val], dtype=np.float64)
                _, mid = nav.locate_point(pos)
                if not _is_vacuum_medium(mid):
                    return False
                dist_dn, _, next_nid, _ = nav.find_next_boundary(pos, down_dir, max_step_nm=max_dn)
                if next_nid > 0 and _is_obstacle_node(next_nid):
                    z_hit = z_val - float(dist_dn)
                    if bool(compiled.node_is_sensitive[next_nid]) or z_hit > z_specimen_bottom:
                        return False
            return True

        # 1. Preserve requested_z_nm unchanged if it is already valid unobstructed vacuum
        if _is_unobstructed_vacuum_z(req_z):
            return req_z

        # 2. Auto-adjust strictly inside the vacuum gap (z_specimen_top, z_upper_obstacle)
        probe_eps = max(float(compiled.epsil_nm) * 100.0, 0.05)
        up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        z_probe = z_specimen_top + probe_eps
        z_upper = world_z_max
        hit_flush_obstacle = False
        for _ in range(16):
            if z_probe >= world_z_max - probe_eps:
                break
            all_vac = True
            next_z_probe = z_probe
            for sx, sy in sample_xy:
                pos = np.array([sx, sy, z_probe], dtype=np.float64)
                nid, mid = nav.locate_point(pos)
                if not _is_vacuum_medium(mid):
                    if _is_obstacle_node(nid):
                        z_upper = min(z_upper, z_probe)
                        hit_flush_obstacle = True
                        all_vac = False
                        break
                    all_vac = False
                    dist_out, _, _, _ = nav.find_next_boundary(
                        pos, up_dir, max_step_nm=max(1.0, world_z_max - z_probe)
                    )
                    next_z_probe = max(next_z_probe, z_probe + float(dist_out) + probe_eps)
            if hit_flush_obstacle or all_vac:
                break
            z_probe = next_z_probe

        z_floor = max(z_specimen_top, z_probe - probe_eps)

        # Determine lowest upper obstacle above z_floor overlapping ROI or hit by upward rays
        for nid in range(1, compiled.n_geo_nodes):
            if not _is_obstacle_node(nid):
                continue
            bmin = compiled.node_bbox_min[nid]
            bmax = compiled.node_bbox_max[nid]
            xy_overlaps = (
                float(bmax[0]) >= roi_x_min
                and float(bmin[0]) <= roi_x_max
                and float(bmax[1]) >= roi_y_min
                and float(bmin[1]) <= roi_y_max
            )
            if xy_overlaps and float(bmin[2]) > z_floor + probe_eps:
                z_upper = min(z_upper, float(bmin[2]))

        if not hit_flush_obstacle and z_probe < world_z_max - probe_eps:
            max_up = max(1.0, world_z_max - z_probe)
            for sx, sy in sample_xy:
                pos = np.array([sx, sy, z_probe], dtype=np.float64)
                _, mid = nav.locate_point(pos)
                if _is_vacuum_medium(mid):
                    dist_up, _, next_nid, _ = nav.find_next_boundary(
                        pos, up_dir, max_step_nm=max_up
                    )
                    z_hit_up = min(world_z_max, z_probe + float(dist_up))
                    if next_nid > 0 and z_hit_up > z_probe + eps:
                        z_upper = min(z_upper, z_hit_up)

        gap = z_upper - z_floor
        if gap > 2.0 * eps:
            margin = min(1.0, 0.1 * gap)
            candidates: list[float] = []
            if z_floor + margin <= req_z <= z_upper - margin:
                candidates.append(req_z)
            for frac in (0.4, 0.5, 0.25, 0.75, 0.15, 0.85):
                z_cand = min(max(z_floor + frac * gap, z_floor + margin), z_upper - margin)
                candidates.append(float(z_cand))

            for z_cand in candidates:
                if z_cand > z_specimen_top + eps and _is_unobstructed_vacuum_z(z_cand):
                    return float(z_cand)

        raise ValueError(
            f"No unobstructed vacuum emission height found above specimen top "
            f"z={z_specimen_top:.3f} nm (upper obstacle z={z_upper:.3f} nm, "
            f"world_z_max={world_z_max:.3f} nm, requested={req_z:.3f} nm)."
        )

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

        active_geo = self._resolve_active_geometry(config)
        eff_scan_base = config.scan_config
        if active_geo is not None and getattr(eff_scan_base, "_origin_defaulted", False):
            from dataclasses import replace as _dc_replace

            eff_scan_base = _dc_replace(
                eff_scan_base,
                origin_nm=(
                    -0.5 * eff_scan_base.nx * eff_scan_base.pixel_size_nm,
                    -0.5 * eff_scan_base.ny * eff_scan_base.pixel_size_nm,
                ),
            )
        z_emit = self._resolve_safe_emission_z_nm(active_geo, eff_scan_base, config.beam_z_nm)

        # Lazy import of M4 beam scanner if available
        try:
            from dataclasses import replace as dc_replace

            from vsem_eb_ss.beam.optics import BeamConfig, BeamOptics
            from vsem_eb_ss.beam.scanner import generate_beam_events

            eff_scan = eff_scan_base
            beam_optics_arg: BeamOptics | BeamConfig | None = None
            if config.beam_config is not None:
                b_cfg = (
                    config.beam_config.config
                    if isinstance(config.beam_config, BeamOptics)
                    else config.beam_config
                )
                if isinstance(b_cfg, BeamConfig):
                    if abs(b_cfg.beam_current_pA - eff_scan.beam_current_pA) > 1.0e-12:
                        eff_scan = dc_replace(eff_scan, beam_current_pA=b_cfg.beam_current_pA)
                    if abs(b_cfg.emission_z_nm - z_emit) > 1.0e-9:
                        b_cfg = dc_replace(b_cfg, emission_z_nm=z_emit)
                    beam_optics_arg = BeamOptics(b_cfg)

            return list(
                generate_beam_events(
                    eff_scan,
                    beam_optics=beam_optics_arg,
                    energy_eV=config.beam_energy_eV,
                    z_start_nm=z_emit,
                    temperature_K=config.temperature_K,
                    rng=rng,
                )
            )
        except ImportError:
            pass

        # Built-in chronological Poisson packet generator fallback
        sc = eff_scan_base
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
                            pos_nm=np.array([px_x, px_y, z_emit], dtype=np.float64),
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
        geo = self._resolve_active_geometry(config)
        em_field = config.em_field if config.em_field is not None else self.em_field
        charging = config.charging_solver if config.charging_solver is not None else self.charging_solver
        acc = config.acc_controller if config.acc_controller is not None else self.acc_controller

        if self.transport_engine is not None:
            if hasattr(self.transport_engine, "run"):
                return self.transport_engine.run(
                    geo,
                    beam_events,
                    em_field=em_field,
                    charging_solver=charging,
                    acc_controller=acc,
                    temperature_K=config.temperature_K,
                    record_trajectories=config.record_trajectories,
                    backend=config.backend,
                )
            if callable(self.transport_engine):
                return self.transport_engine(
                    geo,
                    beam_events,
                    em_field=em_field,
                    charging_solver=charging,
                    acc_controller=acc,
                    temperature_K=config.temperature_K,
                    record_trajectories=config.record_trajectories,
                    backend=config.backend,
                )
            raise TypeError("transport_engine must be callable or provide a .run(...) method")

        # Lazy import of M4 TransportEngine
        try:
            from vsem_eb_ss.transport.engine import TransportEngine
        except ImportError as exc:
            raise ImportError(
                "M4 TransportEngine (vsem_eb_ss.transport.engine) is not installed; "
                "inject a transport_engine hook into SimulationPipeline(...) to run SIM."
            ) from exc

        engine = TransportEngine()
        return engine.run(
            geo,
            beam_events,
            em_field=em_field,
            charging_solver=charging,
            acc_controller=acc,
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
