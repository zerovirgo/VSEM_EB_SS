"""Coupled wavefront Monte Carlo, Lorentz EM, dynamic charging, and ACC transport engine.

Implements Feature #23:
- ``SimResult`` output container matching M5 ``pipeline/io.py`` (``tracks``, ``vertices``,
  ``detector_hits``, ``charging_state``, ``metadata``) plus read-only yield/species summaries.
- ``TransportEngine.run(...)`` orchestrating:
  - CPU (``@njit``) and GPU (``@cuda.jit`` / ``NUMBA_ENABLE_CUDASIM=1``) wavefront MC
  - Full 10-species particle genealogy (``PE``, ``BSE``, ``SE1``, ``SE2``, ``SE3``, ``SE4``,
    ``AUGER``, ``XRAY_CHAR``, ``XRAY_BREM``, ``ABSORBED``)
  - M2 ``GeoManager`` / ``CompiledGeometry`` / ``Navigator`` integration
  - M3 ``CompositeEMField`` + ``LorentzPusher`` vacuum EM transport (extractor, retarding mirror)
  - M3 ``ChargingSolver`` charge/energy deposition & periodic 3D Poisson updates
  - M3 ``ACCController`` phase stepping, field actuation, and flood-gun neutralization
  - Sensitive 3D detector ``DetectorSimHit`` recording and optional 3D trajectory capture
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vsem_eb_ss.acc.controller import ACCController
from vsem_eb_ss.charging.voltage_contrast import ChargingSolver
from vsem_eb_ss.core.backend import select_backend
from vsem_eb_ss.core.constants import (
    E_PER_PA_NS,
    SE_ENERGY_CUTOFF_EV,
    energy_to_speed_nm_ns,
)
from vsem_eb_ss.core.schema import (
    BeamEvent,
    DetectorSimHit,
    ParticleSpecies,
    ProcessType,
    SimTrack,
    SimVertex,
    TrackFlag,
)
from vsem_eb_ss.fields.em_fields import CompositeEMField, EMFieldComponent
from vsem_eb_ss.fields.lorentz import LorentzPusher
from vsem_eb_ss.geometry.navigator import CompiledGeometry, Navigator
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.transport.kernels_cpu import (
    FLAG_DETECTED,
    FLAG_ESCAPED,
    FLAG_REFLECTED,
    FLAG_TERMINATED,
    ROLE_SPECIMEN,
    SPECIES_AUGER,
    SPECIES_PE,
    SPECIES_XRAY_BREM,
    SPECIES_XRAY_CHAR,
    CompiledMaterials,
    WavefrontBuffers,
    allocate_wavefront_buffers,
    compact_wavefront_step,
    compile_materials,
    run_wavefront_step_cpu,
    splitmix64,
)
from vsem_eb_ss.transport.kernels_cuda import (
    DeviceGeometry,
    DeviceMaterials,
    run_wavefront_step_cuda,
    upload_geometry_to_device,
    upload_materials_to_device,
)


@dataclass
class SimResult:
    """Output container of the [2. SIM] + [3. HIT] transport stages."""

    tracks: list[SimTrack] = field(default_factory=list)
    vertices: list[SimVertex] = field(default_factory=list)
    detector_hits: list[DetectorSimHit] = field(default_factory=list)
    charging_state: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_tracks(self) -> int:
        return len(self.tracks)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_detector_hits(self) -> int:
        return len(self.detector_hits)

    @property
    def n_primaries(self) -> int:
        return sum(1 for tr in self.tracks if tr.generation == 0)

    @property
    def species_counts(self) -> dict[ParticleSpecies, int]:
        counts: dict[ParticleSpecies, int] = {sp: 0 for sp in ParticleSpecies}
        for tr in self.tracks:
            counts[tr.species] = counts.get(tr.species, 0) + 1
        return counts

    @property
    def se_yield(self) -> float:
        n_p = max(self.n_primaries, 1)
        n_se = sum(
            1
            for tr in self.tracks
            if tr.species
            in (
                ParticleSpecies.SE1,
                ParticleSpecies.SE2,
                ParticleSpecies.SE3,
                ParticleSpecies.SE4,
            )
            and bool(tr.flags & int(TrackFlag.ESCAPED | TrackFlag.DETECTED))
        )
        return n_se / n_p

    @property
    def bse_yield(self) -> float:
        n_p = max(self.n_primaries, 1)
        n_bse = sum(
            1
            for tr in self.tracks
            if tr.species == ParticleSpecies.BSE
            and bool(tr.flags & int(TrackFlag.ESCAPED | TrackFlag.DETECTED))
        )
        return n_bse / n_p

    @property
    def total_yield(self) -> float:
        return self.se_yield + self.bse_yield


def _resolve_geometry(
    geometry: GeoManager | CompiledGeometry | Navigator,
) -> tuple[CompiledGeometry, Navigator]:
    if isinstance(geometry, Navigator):
        return geometry.compiled, geometry
    if isinstance(geometry, CompiledGeometry):
        return geometry, Navigator(geometry)
    if isinstance(geometry, GeoManager):
        compiled = geometry.compile()
        return compiled, Navigator(compiled)
    raise TypeError(
        f"geometry must be GeoManager, CompiledGeometry, or Navigator, got {type(geometry).__name__}"
    )


def _finalize_track_species(
    species_hint: int,
    generation: int,
    entered_specimen: int,
    bse_flag: int,
    exit_energy_eV: float,
    flags: int,
) -> ParticleSpecies:
    """Resolve unambiguous final ``ParticleSpecies`` at track termination."""
    if species_hint in (SPECIES_AUGER, SPECIES_XRAY_CHAR, SPECIES_XRAY_BREM):
        return ParticleSpecies(species_hint)

    escaped_or_detected = bool(flags & (FLAG_ESCAPED | FLAG_DETECTED))
    if not escaped_or_detected:
        return ParticleSpecies.ABSORBED

    if generation == 0:
        if entered_specimen == 1 and (exit_energy_eV >= SE_ENERGY_CUTOFF_EV or bse_flag == 1):
            return ParticleSpecies.BSE
        return ParticleSpecies.PE

    return ParticleSpecies(species_hint)


class TransportEngine:
    """Coupled wavefront Monte Carlo + Lorentz EM + Dynamic Charging/ACC orchestrator."""

    def __init__(
        self,
        seed: int = 42,
        max_steps_per_particle: int = 4096,
        max_generation: int = 8,
        min_energy_eV: float = 1.0,
        charging_update_interval_events: int = 32,
        vacuum_lorentz_method: Literal["boris", "rk45"] = "boris",
        vacuum_max_step_nm: float = 50.0,
        vacuum_max_substeps: int = 2000,
        enable_auger: bool = True,
        enable_xray: bool = True,
        enable_brem: bool = True,
        record_vertices: bool = True,
        max_vertices_per_track: int = 256,
    ) -> None:
        self.seed = int(seed)
        self.max_steps_per_particle = int(max_steps_per_particle)
        self.max_generation = int(max_generation)
        self.min_energy_eV = float(min_energy_eV)
        self.charging_update_interval_events = max(1, int(charging_update_interval_events))
        self.vacuum_lorentz_method: Literal["boris", "rk45"] = vacuum_lorentz_method
        self.vacuum_max_step_nm = float(vacuum_max_step_nm)
        self.vacuum_max_substeps = int(vacuum_max_substeps)
        self.enable_auger = bool(enable_auger)
        self.enable_xray = bool(enable_xray)
        self.enable_brem = bool(enable_brem)
        self.record_vertices = bool(record_vertices)
        self.max_vertices_per_track = int(max_vertices_per_track)

        # Cache compiled material tables keyed by (id(compiled), temperature_K)
        self._materials_cache: dict[tuple[int, float, float], CompiledMaterials] = {}

    def _get_compiled_materials(
        self, compiled: CompiledGeometry, temperature_K: float
    ) -> CompiledMaterials:
        key = (id(compiled), round(float(temperature_K), 4), round(self.min_energy_eV, 4))
        mats = self._materials_cache.get(key)
        if mats is None:
            mats = compile_materials(
                compiled,
                temperature_K=temperature_K,
                min_energy_override_eV=self.min_energy_eV,
            )
            self._materials_cache[key] = mats
        return mats

    def _resolve_em_field(
        self,
        em_field: CompositeEMField | EMFieldComponent | None,
        charging_solver: ChargingSolver | None,
    ) -> CompositeEMField | None:
        if em_field is None and charging_solver is None:
            return None
        if em_field is None:
            assert charging_solver is not None
            return CompositeEMField([charging_solver.as_charging_field()])
        if isinstance(em_field, CompositeEMField):
            composite = em_field
        else:
            composite = CompositeEMField([em_field])
        if charging_solver is not None:
            if composite.get_component("charging_grid") is None:
                composite.add_component(charging_solver.as_charging_field("charging_grid"))
        return composite

    def _step_vacuum_lorentz(
        self,
        wf: WavefrontBuffers,
        compiled: CompiledGeometry,
        nav: Navigator,
        mats: CompiledMaterials,
        composite_field: CompositeEMField,
        pusher: LorentzPusher,
        vtx_list: list[SimVertex],
        hit_list: list[DetectorSimHit],
        vtx_counts: dict[int, int],
        next_vtx_id: int,
        next_hit_id: int,
    ) -> tuple[int, int]:
        """Advance active vacuum electrons one adaptive Lorentz step and handle boundary hits."""
        epsil = compiled.epsil_nm
        for i in range(wf.n_active):
            if wf.alive[i] == 0:
                continue
            m = int(wf.medium_id[i])
            if mats.mat_is_vacuum[m] != 1:
                continue
            sp = int(wf.species_hint[i])
            if sp in (SPECIES_XRAY_CHAR, SPECIES_XRAY_BREM):
                continue

            pos = wf.pos[i].copy()
            d_vec = wf.dir[i].copy()
            e_cur = float(wf.energy[i])
            t_cur = float(wf.time_ns[i])
            cur_node = int(wf.node_id[i])
            tid = int(wf.track_id[i])

            speed = energy_to_speed_nm_ns(max(e_cur, 1.0e-6))
            vel = d_vec * speed
            d_safe = nav.safety_distance(pos)
            step_limit = min(self.vacuum_max_step_nm, max(d_safe, 0.5))
            dt_ns = pusher.estimate_dt_ns(
                pos, vel, max(e_cur, 1.0e-6), composite_field, time_ns=t_cur, max_step_nm=step_limit
            )
            # Prevent geometric v -> 0+ Zeno stall at electrostatic mirror turning points
            if e_cur < 2.0:
                e_vec, _ = composite_field.evaluate(pos, time_ns=t_cur)
                e_mag = float(np.linalg.norm(e_vec))
                if e_mag > 1.0e-12:
                    # Time to traverse ~0.5 nm from rest under |E|: sqrt(2*ds / (e/m * |E|))
                    a_mag = 1.75882001076e11 * e_mag
                    dt_turn = math.sqrt(2.0 * min(step_limit, 0.5) / a_mag)
                    if dt_ns < dt_turn:
                        dt_ns = dt_turn
            new_pos, new_vel, new_E = pusher.step(
                pos, vel, max(e_cur, 1.0e-6), composite_field, dt_ns=dt_ns, time_ns=t_cur
            )
            if d_vec[2] * float(new_vel[2]) < 0.0:
                wf.flags[i] |= FLAG_REFLECTED

            chord = new_pos - pos
            ds = float(np.linalg.norm(chord))
            if ds <= 1.0e-12:
                wf.time_ns[i] = t_cur + dt_ns
                continue

            chord_dir = chord / ds
            dist, normal, next_node, next_med = nav.find_next_boundary(
                pos, chord_dir, max_step_nm=ds
            )

            if next_node != cur_node and dist < ds:
                frac = dist / ds
                t_hit = t_cur + dt_ns * frac
                hit_pos = pos + dist * chord_dir
                e_hit = max(0.0, e_cur + (new_E - e_cur) * frac)
                wf.path_len[i] += dist
                wf.time_ns[i] = t_hit
                wf.pos[i] = hit_pos
                wf.dir[i] = chord_dir
                wf.energy[i] = e_hit

                if next_node < 0:
                    # Exited World
                    wf.alive[i] = 0
                    wf.flags[i] |= FLAG_ESCAPED
                    wf.node_id[i] = -1
                    if self.record_vertices and vtx_counts.get(tid, 0) < self.max_vertices_per_track:
                        vtx_list.append(
                            SimVertex(
                                vertex_id=next_vtx_id,
                                track_id=tid,
                                pos_nm=hit_pos.copy(),
                                time_ns=t_hit,
                                process_type=ProcessType.BOUNDARY_CROSS,
                                volume_id=cur_node,
                                energy_loss_eV=0.0,
                            )
                        )
                        next_vtx_id += 1
                        vtx_counts[tid] = vtx_counts.get(tid, 0) + 1
                elif compiled.node_is_sensitive[next_node]:
                    # Sensitive detector hit
                    wf.alive[i] = 0
                    wf.flags[i] |= FLAG_DETECTED | FLAG_ESCAPED
                    wf.node_id[i] = next_node
                    wf.medium_id[i] = next_med
                    final_sp = _finalize_track_species(
                        sp,
                        int(wf.generation[i]),
                        int(wf.entered_specimen[i]),
                        int(wf.bse_flag[i]),
                        e_hit,
                        int(wf.flags[i]),
                    )
                    wf.species_hint[i] = int(final_sp)
                    hit_list.append(
                        DetectorSimHit(
                            hit_id=next_hit_id,
                            event_id=int(wf.event_id[i]),
                            track_id=tid,
                            detector_id=int(compiled.node_detector_id[next_node]),
                            segment_id=int(compiled.node_segment_id[next_node]),
                            entry_pos_nm=hit_pos.copy(),
                            entry_dir=chord_dir.copy(),
                            entry_energy_eV=e_hit,
                            deposited_energy_eV=e_hit,
                            tof_ns=max(0.0, t_hit),
                            pixel_ix=int(wf.pixel_ix[i]),
                            pixel_iy=int(wf.pixel_iy[i]),
                            species=final_sp,
                            origin_volume_id=int(wf.origin_vol_id[i]),
                        )
                    )
                    next_hit_id += 1
                    if self.record_vertices and vtx_counts.get(tid, 0) < self.max_vertices_per_track:
                        vtx_list.append(
                            SimVertex(
                                vertex_id=next_vtx_id,
                                track_id=tid,
                                pos_nm=hit_pos.copy(),
                                time_ns=t_hit,
                                process_type=ProcessType.DETECTOR_HIT,
                                volume_id=next_node,
                                energy_loss_eV=e_hit,
                            )
                        )
                        next_vtx_id += 1
                        vtx_counts[tid] = vtx_counts.get(tid, 0) + 1
                else:
                    # Entered solid from vacuum: surface barrier acceleration + Snell refraction
                    n_hat = normal.copy()
                    c_i = float(np.dot(chord_dir, n_hat))
                    if c_i < 0.0:
                        n_hat = -n_hat
                        c_i = -c_i
                    u0_b = float(mats.mat_inner_potential_eV[next_med])
                    ef_b = float(mats.mat_fermi_eV[next_med])
                    e_tot_a = max(e_hit, 1.0e-9)
                    e_tot_b = e_tot_a + u0_b
                    e_b = max(0.0, e_tot_b - ef_b)
                    scale_par = math.sqrt(e_tot_a / max(e_tot_b, 1.0e-9))
                    e_perp_after = e_tot_a * c_i * c_i + u0_b
                    c_t = math.sqrt(max(0.0, e_perp_after / max(e_tot_b, 1.0e-9)))
                    d_par = chord_dir - c_i * n_hat
                    t_dir = scale_par * d_par + c_t * n_hat
                    t_norm = float(np.linalg.norm(t_dir))
                    if t_norm > 1.0e-15:
                        t_dir /= t_norm
                    push_dir = n_hat if c_t < 0.1 else t_dir
                    wf.pos[i] = hit_pos + epsil * push_dir
                    wf.dir[i] = t_dir
                    wf.energy[i] = e_b
                    wf.node_id[i] = next_node
                    wf.medium_id[i] = next_med
                    if int(compiled.node_role[next_node]) == ROLE_SPECIMEN:
                        wf.entered_specimen[i] = 1
                    if self.record_vertices and vtx_counts.get(tid, 0) < self.max_vertices_per_track:
                        vtx_list.append(
                            SimVertex(
                                vertex_id=next_vtx_id,
                                track_id=tid,
                                pos_nm=wf.pos[i].copy(),
                                time_ns=t_hit,
                                process_type=ProcessType.BOUNDARY_CROSS,
                                volume_id=next_node,
                                energy_loss_eV=-u0_b,
                            )
                        )
                        next_vtx_id += 1
                        vtx_counts[tid] = vtx_counts.get(tid, 0) + 1
            else:
                # Commit vacuum Lorentz step
                v_norm = float(np.linalg.norm(new_vel))
                new_dir = (new_vel / v_norm) if v_norm > 1.0e-12 else d_vec
                # Detect retarding mirror reflection (z-velocity sign reversal)
                if d_vec[2] * new_dir[2] < 0.0:
                    wf.flags[i] |= FLAG_REFLECTED
                wf.pos[i] = new_pos
                wf.dir[i] = new_dir
                wf.energy[i] = max(0.0, float(new_E))
                wf.time_ns[i] = t_cur + dt_ns
                wf.path_len[i] += ds

                # Guard against escaping World without hitting a triangle
                loc_node, loc_med = nav.locate_point(new_pos)
                if loc_node < 0:
                    wf.alive[i] = 0
                    wf.flags[i] |= FLAG_ESCAPED
                    wf.node_id[i] = -1
                elif loc_node != cur_node:
                    wf.node_id[i] = loc_node
                    wf.medium_id[i] = loc_med

        return next_vtx_id, next_hit_id

    def run(
        self,
        geometry: GeoManager | CompiledGeometry | Navigator,
        beam_events: Sequence[BeamEvent],
        em_field: CompositeEMField | EMFieldComponent | None = None,
        charging_solver: ChargingSolver | None = None,
        acc_controller: ACCController | None = None,
        temperature_K: float = 300.0,
        record_trajectories: bool = False,
        backend: str = "auto",
    ) -> SimResult:
        """Execute coupled particle transport for ``beam_events`` and return :class:`SimResult`."""
        active_backend = select_backend(backend)
        compiled, nav = _resolve_geometry(geometry)
        mats = self._get_compiled_materials(compiled, temperature_K=temperature_K)

        events = list(beam_events)
        if len(events) == 0:
            return SimResult(
                tracks=[],
                vertices=[],
                detector_hits=[],
                charging_state=None,
                metadata={
                    "active_backend": active_backend,
                    "temperature_K": float(temperature_K),
                    "n_events": 0,
                    "acc_history": [],
                },
            )

        composite_field = self._resolve_em_field(em_field, charging_solver)
        use_vacuum_em = composite_field is not None
        pusher = (
            LorentzPusher(
                method=self.vacuum_lorentz_method,
                charge_e=-1.0,
                mass_me=1.0,
                max_substeps=self.vacuum_max_substeps,
            )
            if use_vacuum_em
            else None
        )

        # Upload geometry & materials once for CUDA/CUDASIM backends
        use_cuda = active_backend in ("cuda", "cudasim")
        dev_geom: DeviceGeometry | None = None
        dev_mats: DeviceMaterials | None = None
        if use_cuda:
            dev_geom = upload_geometry_to_device(compiled)
            dev_mats = upload_materials_to_device(mats)

        # World span for safe vacuum ballistic step cap
        world_diag = float(np.linalg.norm(compiled.world_bbox_max - compiled.world_bbox_min))
        max_vac_step = max(world_diag * 1.5, 1.0e4)

        # Determine chronological chunking for dynamic charging / ACC
        if charging_solver is not None or acc_controller is not None:
            chunk_size = self.charging_update_interval_events
            if len(events) <= chunk_size and len(events) >= 4:
                chunk_size = max(1, len(events) // 4)
        else:
            chunk_size = len(events)

        tracks: list[SimTrack] = []
        vertices: list[SimVertex] = []
        detector_hits: list[DetectorSimHit] = []
        vtx_counts: dict[int, int] = {}
        acc_history: list[dict[str, Any]] = []

        next_track_id = 0
        next_vtx_id = 0
        next_hit_id = 0
        last_phi_3d: np.ndarray | None = None

        # Optional per-track trajectory buffers: track_id -> (list[pos], list[E], list[t])
        traj_store: dict[int, tuple[list[np.ndarray], list[float], list[float]]] = {}

        def _append_traj(tid: int, pos_v: np.ndarray, e_v: float, t_v: float) -> None:
            entry = traj_store.get(tid)
            if entry is None:
                traj_store[tid] = ([pos_v.copy()], [float(e_v)], [float(t_v)])
            else:
                entry[0].append(pos_v.copy())
                entry[1].append(float(e_v))
                entry[2].append(float(t_v))

        def _harvest_finished(fin: dict[str, np.ndarray]) -> None:
            n_fin = int(fin["track_id"].shape[0])
            for k in range(n_fin):
                tid = int(fin["track_id"][k])
                flags_val = int(fin["flags"][k])
                exit_e = float(fin["exit_energy"][k])
                final_sp = _finalize_track_species(
                    int(fin["species_hint"][k]),
                    int(fin["generation"][k]),
                    int(fin["entered_specimen"][k]),
                    int(fin["bse_flag"][k]),
                    exit_e,
                    flags_val,
                )
                t_pos_arr: np.ndarray | None = None
                t_e_arr: np.ndarray | None = None
                t_t_arr: np.ndarray | None = None
                if record_trajectories:
                    _append_traj(tid, fin["pos"][k], exit_e, float(fin["time_ns"][k]))
                    p_list, e_list, tm_list = traj_store.pop(tid)
                    if len(p_list) == 1:
                        p_list.append(p_list[0].copy())
                        e_list.append(e_list[0])
                        tm_list.append(tm_list[0])
                    t_pos_arr = np.ascontiguousarray(p_list, dtype=np.float64)
                    t_e_arr = np.ascontiguousarray(e_list, dtype=np.float64)
                    t_t_arr = np.ascontiguousarray(tm_list, dtype=np.float64)

                tracks.append(
                    SimTrack(
                        track_id=tid,
                        parent_track_id=int(fin["parent_id"][k]),
                        event_id=int(fin["event_id"][k]),
                        generation=int(fin["generation"][k]),
                        species=final_sp,
                        origin_volume_id=int(fin["origin_vol_id"][k]),
                        initial_energy_eV=float(fin["initial_energy"][k]),
                        exit_energy_eV=exit_e,
                        path_length_nm=float(fin["path_len"][k]),
                        flags=flags_val,
                        traj_pos_nm=t_pos_arr,
                        traj_energy_eV=t_e_arr,
                        traj_time_ns=t_t_arr,
                    )
                )

        # Process chronological chunks
        for chunk_start in range(0, len(events), chunk_size):
            chunk = events[chunk_start : chunk_start + chunk_size]
            t_start = float(chunk[0].scan_time_ns)
            t_end = float(chunk[-1].scan_time_ns)
            dt_chunk = max(t_end - t_start, float(chunk[0].dwell_time_ns), 1.0e-3)

            # ACC phase step at start of chunk
            if acc_controller is not None:
                v_surf = (
                    float(np.mean(charging_solver.surface_potential_map_V()))
                    if charging_solver is not None
                    else 0.0
                )
                action = acc_controller.step_phase(
                    time_ns=t_start, current_surface_potential_V=v_surf
                )
                if composite_field is not None:
                    ACCController.apply_to_field(action, composite_field)
                if (
                    action.flood_on
                    and charging_solver is not None
                    and action.flood_current_pA > 0.0
                ):
                    q_flood = action.flood_current_pA * dt_chunk * E_PER_PA_NS
                    if action.flood_species == "electron":
                        q_flood = -q_flood
                    elif action.flood_species != "ion":
                        q_flood = 0.0
                    if q_flood != 0.0:
                        g = charging_solver.grid
                        cx = g.origin_nm[0] + 0.5 * g.shape[0] * g.spacing_nm[0]
                        cy = g.origin_nm[1] + 0.5 * g.shape[1] * g.spacing_nm[1]
                        charging_solver.deposit_charge(
                            np.array([cx, cy, 0.0], dtype=np.float64),
                            charge_e=q_flood,
                            energy_dep_eV=0.0,
                            dt_ns=dt_chunk,
                        )
                acc_history.append(
                    {
                        "time_ns": t_start,
                        "surface_potential_V": v_surf,
                        "phase_name": action.phase_name,
                        "flood_on": bool(action.flood_on),
                        "E_ext_V_nm": float(action.E_ext_V_nm),
                        "V_ret_V": float(action.V_ret_V),
                    }
                )

            # Initialize wavefront for this chunk
            n_init = len(chunk)
            wf = allocate_wavefront_buffers(n_init)
            for idx, ev in enumerate(chunk):
                tid = next_track_id
                next_track_id += 1
                pos = np.asarray(ev.pos_nm, dtype=np.float64)
                d_vec = np.asarray(ev.dir, dtype=np.float64)
                d_norm = float(np.linalg.norm(d_vec))
                if d_norm > 1.0e-15:
                    d_vec = d_vec / d_norm
                else:
                    d_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)

                nid, mid = nav.locate_point(pos)
                if nid < 0:
                    # Event starts outside world: mark escaped immediately
                    wf.alive[idx] = 0
                    wf.flags[idx] = FLAG_ESCAPED
                    nid = -1
                    mid = 0
                else:
                    wf.alive[idx] = 1
                    wf.flags[idx] = 0

                wf.pos[idx] = pos
                wf.dir[idx] = d_vec
                wf.energy[idx] = float(ev.energy_eV)
                wf.time_ns[idx] = float(ev.scan_time_ns)
                wf.track_id[idx] = tid
                wf.parent_id[idx] = -1
                wf.event_id[idx] = int(ev.event_id)
                wf.event_time_ns[idx] = float(ev.scan_time_ns)
                wf.pixel_ix[idx] = int(ev.pixel_ix)
                wf.pixel_iy[idx] = int(ev.pixel_iy)
                wf.generation[idx] = 0
                wf.species_hint[idx] = SPECIES_PE
                wf.node_id[idx] = nid
                wf.medium_id[idx] = mid
                wf.origin_vol_id[idx] = nid
                wf.initial_energy[idx] = float(ev.energy_eV)
                wf.path_len[idx] = 0.0
                wf.bse_flag[idx] = 0
                wf.entered_specimen[idx] = (
                    1 if (nid >= 0 and int(compiled.node_role[nid]) == ROLE_SPECIMEN) else 0
                )
                seed_raw = (self.seed & 0xFFFFFFFFFFFFFFFF) ^ (
                    ((tid + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                )
                wf.rng_state[idx] = splitmix64(np.uint64(seed_raw))

                if record_trajectories:
                    _append_traj(tid, pos, float(ev.energy_eV), float(ev.scan_time_ns))

                if self.record_vertices:
                    vertices.append(
                        SimVertex(
                            vertex_id=next_vtx_id,
                            track_id=tid,
                            pos_nm=pos.copy(),
                            time_ns=float(ev.scan_time_ns),
                            process_type=ProcessType.PRIMARY,
                            volume_id=nid,
                            energy_loss_eV=0.0,
                        )
                    )
                    next_vtx_id += 1
                    vtx_counts[tid] = 1

            # Main wavefront transport loop
            for _step in range(self.max_steps_per_particle):
                if wf.n_active == 0:
                    break

                if use_cuda:
                    assert dev_geom is not None and dev_mats is not None
                    run_wavefront_step_cuda(
                        wf,
                        dev_geom,
                        dev_mats,
                        max_vacuum_step_nm=max_vac_step,
                        max_generation=self.max_generation,
                        enable_auger=self.enable_auger,
                        enable_xray=self.enable_xray,
                        enable_brem=self.enable_brem,
                        skip_vacuum_electrons=use_vacuum_em,
                    )
                else:
                    run_wavefront_step_cpu(
                        wf,
                        compiled,
                        mats,
                        max_vacuum_step_nm=max_vac_step,
                        max_generation=self.max_generation,
                        enable_auger=self.enable_auger,
                        enable_xray=self.enable_xray,
                        enable_brem=self.enable_brem,
                        skip_vacuum_electrons=use_vacuum_em,
                    )

                # Advance deferred vacuum electrons with M3 LorentzPusher when EM field active
                if use_vacuum_em:
                    assert composite_field is not None and pusher is not None
                    next_vtx_id, next_hit_id = self._step_vacuum_lorentz(
                        wf,
                        compiled,
                        nav,
                        mats,
                        composite_field,
                        pusher,
                        vertices,
                        detector_hits,
                        vtx_counts,
                        next_vtx_id,
                        next_hit_id,
                    )

                # Record intermediate trajectory samples for surviving particles
                if record_trajectories:
                    for k in range(wf.n_active):
                        if wf.alive[k] == 1:
                            _append_traj(
                                int(wf.track_id[k]),
                                wf.pos[k],
                                float(wf.energy[k]),
                                float(wf.time_ns[k]),
                            )

                # Phase D compaction
                (
                    wf,
                    next_track_id,
                    finished,
                    new_secs,
                    step_vtx,
                    step_hits,
                    step_edeps,
                ) = compact_wavefront_step(wf, next_track_id)

                _harvest_finished(finished)

                # Record birth point & emission vertex for newly spawned secondaries
                n_new_sec = int(new_secs["track_id"].shape[0])
                for k in range(n_new_sec):
                    s_tid = int(new_secs["track_id"][k])
                    s_pos = new_secs["pos"][k]
                    s_e = float(new_secs["energy"][k])
                    s_t = float(new_secs["time_ns"][k])
                    s_sp = int(new_secs["species"][k])
                    s_nid = int(new_secs["node_id"][k])
                    if record_trajectories:
                        _append_traj(s_tid, s_pos, s_e, s_t)
                    if self.record_vertices:
                        if s_sp == SPECIES_AUGER:
                            vertices.append(
                                SimVertex(
                                    vertex_id=next_vtx_id,
                                    track_id=int(new_secs["parent_id"][k]),
                                    pos_nm=s_pos.copy(),
                                    time_ns=s_t,
                                    process_type=ProcessType.AUGER_EMIT,
                                    volume_id=s_nid,
                                    energy_loss_eV=0.0,
                                )
                            )
                            next_vtx_id += 1
                        elif s_sp == SPECIES_XRAY_CHAR:
                            vertices.append(
                                SimVertex(
                                    vertex_id=next_vtx_id,
                                    track_id=int(new_secs["parent_id"][k]),
                                    pos_nm=s_pos.copy(),
                                    time_ns=s_t,
                                    process_type=ProcessType.XRAY_EMIT,
                                    volume_id=s_nid,
                                    energy_loss_eV=0.0,
                                )
                            )
                            next_vtx_id += 1

                # Append step vertices
                if self.record_vertices:
                    n_v = int(step_vtx["track_id"].shape[0])
                    for k in range(n_v):
                        v_tid = int(step_vtx["track_id"][k])
                        cnt = vtx_counts.get(v_tid, 0)
                        if cnt >= self.max_vertices_per_track:
                            continue
                        vertices.append(
                            SimVertex(
                                vertex_id=next_vtx_id,
                                track_id=v_tid,
                                pos_nm=step_vtx["pos"][k].copy(),
                                time_ns=float(step_vtx["time_ns"][k]),
                                process_type=ProcessType(int(step_vtx["process"][k])),
                                volume_id=int(step_vtx["vol_id"][k]),
                                energy_loss_eV=float(step_vtx["dE"][k]),
                            )
                        )
                        next_vtx_id += 1
                        vtx_counts[v_tid] = cnt + 1

                # Append detector hits
                n_h = int(step_hits["track_id"].shape[0])
                for k in range(n_h):
                    detector_hits.append(
                        DetectorSimHit(
                            hit_id=next_hit_id,
                            event_id=int(step_hits["event_id"][k]),
                            track_id=int(step_hits["track_id"][k]),
                            detector_id=int(step_hits["det_id"][k]),
                            segment_id=int(step_hits["seg_id"][k]),
                            entry_pos_nm=step_hits["pos"][k].copy(),
                            entry_dir=step_hits["dir"][k].copy(),
                            entry_energy_eV=float(step_hits["energy"][k]),
                            deposited_energy_eV=float(step_hits["energy"][k]),
                            tof_ns=float(step_hits["tof_ns"][k]),
                            pixel_ix=int(step_hits["pixel_ix"][k]),
                            pixel_iy=int(step_hits["pixel_iy"][k]),
                            species=ParticleSpecies(int(step_hits["species"][k])),
                            origin_volume_id=int(step_hits["origin_vol"][k]),
                        )
                    )
                    next_hit_id += 1

                # Deposit charge/energy into M3 ChargingSolver
                if charging_solver is not None and step_edeps["pos"].shape[0] > 0:
                    charging_solver.deposit_charge(
                        step_edeps["pos"],
                        charge_e=step_edeps["charge_e"],
                        energy_dep_eV=step_edeps["energy_eV"],
                        dt_ns=dt_chunk,
                    )

            # Force-terminate any particles still alive at max_steps_per_particle
            if wf.n_active > 0:
                wf.alive[:] = 0
                wf.flags[:] |= FLAG_TERMINATED
                _, next_track_id, leftover, _, _, _, _ = compact_wavefront_step(wf, next_track_id)
                _harvest_finished(leftover)

            # Update 3D Poisson potential & charging E-field at end of chunk
            if charging_solver is not None:
                last_phi_3d = charging_solver.update_fields(
                    dt_ns=dt_chunk, temperature_K=temperature_K
                )

        # Build charging state summary if charging solver was active
        charging_state: dict[str, Any] | None = None
        if charging_solver is not None:
            if last_phi_3d is None:
                last_phi_3d = charging_solver.update_fields(
                    dt_ns=1.0e-3, temperature_K=temperature_K
                )
            charging_state = {
                "potential_3d_V": last_phi_3d.copy(),
                "surface_potential_map_V": charging_solver.surface_potential_map_V().copy(),
                "floating_potentials_V": charging_solver.get_floating_potentials(),
                "net_charge_density_e_nm3": (
                    charging_solver.transport_model.net_charge_density_e_nm3().copy()
                ),
                "grid_origin_nm": charging_solver.grid.origin_nm,
                "grid_spacing_nm": charging_solver.grid.spacing_nm,
            }

        # Sort tracks by track_id for deterministic ordering
        tracks.sort(key=lambda tr: tr.track_id)

        n_prim = max(sum(1 for tr in tracks if tr.generation == 0), 1)
        specimen_se = sum(
            1
            for tr in tracks
            if tr.species in (ParticleSpecies.SE1, ParticleSpecies.SE2)
            and bool(tr.flags & int(TrackFlag.ESCAPED | TrackFlag.DETECTED))
        )

        return SimResult(
            tracks=tracks,
            vertices=vertices,
            detector_hits=detector_hits,
            charging_state=charging_state,
            metadata={
                "active_backend": active_backend,
                "temperature_K": float(temperature_K),
                "n_events": len(events),
                "specimen_se_yield": specimen_se / n_prim,
                "acc_history": acc_history,
            },
        )
