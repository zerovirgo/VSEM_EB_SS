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

import copy
import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vsem_eb_ss.acc.controller import ACCAction, ACCController, ACCMode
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
from vsem_eb_ss.fields.em_fields import (
    CompositeEMField,
    DetectorEField,
    EMFieldComponent,
    ExtractorField,
    ImmersionMagneticField,
    MagneticImmersionLens,
    RetardingField,
    UniformElectricField,
    UniformMagneticField,
)
from vsem_eb_ss.fields.lorentz import LorentzPusher
from vsem_eb_ss.geometry.navigator import CompiledGeometry, Navigator
from vsem_eb_ss.geometry.semiconductor import VolumeRole
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.transport.kernels_cpu import (
    EM_TYPE_DETECTOR_E,
    EM_TYPE_EXTRACTOR,
    EM_TYPE_IMMERSION_MAG,
    EM_TYPE_RETARDING,
    EM_TYPE_UNIFORM_MAG,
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
    run_vacuum_lorentz_cpu,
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
        if entered_specimen == 1 and bse_flag == 1 and exit_energy_eV >= SE_ENERGY_CUTOFF_EV:
            return ParticleSpecies.BSE
        return ParticleSpecies.PE

    return ParticleSpecies(species_hint)


_OBSTACLE_ROLES = frozenset(
    (
        int(VolumeRole.CHAMBER_WALL),
        int(VolumeRole.POLE_PIECE),
        int(VolumeRole.APERTURE),
        int(VolumeRole.DETECTOR),
        int(VolumeRole.DETECTOR_HOUSING),
    )
)


def _analyze_vacuum_gap(
    compiled: CompiledGeometry,
    mats: CompiledMaterials,
) -> tuple[bool, float, list[int], float]:
    """Return (has_specimen, z_specimen_top_nm, obstacle_node_ids, z_vacuum_ceiling_nm)."""
    spec_z_maxs: list[float] = []
    obstacle_nids: list[int] = []
    for nid in range(1, compiled.n_geo_nodes):
        is_obs = bool(compiled.node_is_sensitive[nid]) or (
            int(compiled.node_role[nid]) in _OBSTACLE_ROLES
        )
        if is_obs:
            obstacle_nids.append(nid)
            continue
        mid = int(compiled.node_medium_id[nid])
        if int(compiled.node_role[nid]) == ROLE_SPECIMEN and mats.mat_is_vacuum[mid] == 0:
            spec_z_maxs.append(float(compiled.node_bbox_max[nid, 2]))

    world_z_max = float(compiled.world_bbox_max[2])
    if not spec_z_maxs:
        return False, 0.0, obstacle_nids, world_z_max

    z_spec_top = max(spec_z_maxs)
    eps = max(float(compiled.epsil_nm) * 10.0, 1.0e-3)
    z_ceil = world_z_max - eps
    for k in obstacle_nids:
        obs_z_min = float(compiled.node_bbox_min[k, 2])
        if obs_z_min > z_spec_top + eps:
            # Check if obstacle sits above origin/specimen center
            if (
                float(compiled.node_bbox_min[k, 0]) <= 0.0 <= float(compiled.node_bbox_max[k, 0])
                and float(compiled.node_bbox_min[k, 1]) <= 0.0 <= float(compiled.node_bbox_max[k, 1])
            ):
                z_ceil = min(z_ceil, obs_z_min - eps)
    return True, z_spec_top, obstacle_nids, z_ceil


def _project_downward_primary_to_vacuum(
    pos: np.ndarray,
    d_vec: np.ndarray,
    compiled: CompiledGeometry,
    nav: Navigator,
    mats: CompiledMaterials,
    has_specimen: bool,
    z_specimen_top: float,
    obstacle_nids: list[int],
) -> np.ndarray:
    """Project out-of-world or overhead-obstructed downward primary rays onto unobstructed vacuum.

    Rays already starting in unobstructed vacuum inside the world (and all upward,
    lateral, or in-solid rays) are returned completely unchanged.
    """
    if not has_specimen or float(d_vec[2]) >= -1.0e-6:
        return pos

    eps = max(float(compiled.epsil_nm) * 10.0, 1.0e-3)
    if float(pos[2]) <= z_specimen_top + eps:
        return pos

    def _is_obs(node_id: int) -> bool:
        return node_id > 0 and (
            bool(compiled.node_is_sensitive[node_id])
            or int(compiled.node_role[node_id]) in _OBSTACLE_ROLES
        )

    world_z_max = float(compiled.world_bbox_max[2])
    nid, mid = nav.locate_point(pos)

    needs_projection = False
    if nid < 0:
        if float(pos[2]) >= world_z_max - eps:
            needs_projection = True
    elif nid > 0 and bool(compiled.node_is_sensitive[nid]):
        needs_projection = True
    elif mats.mat_is_vacuum[mid] == 1:
        max_dn = max(1.0, (float(pos[2]) - z_specimen_top) / (-float(d_vec[2])) + 1.0)
        dist_dn, _, hit_nid, _ = nav.find_next_boundary(pos, d_vec, max_step_nm=max_dn)
        if hit_nid > 0 and bool(compiled.node_is_sensitive[hit_nid]):
            z_hit = float(pos[2]) + float(dist_dn) * float(d_vec[2])
            if z_hit > z_specimen_top + eps:
                needs_projection = True

    if not needs_projection:
        return pos

    z_hi = world_z_max - eps
    for k in obstacle_nids:
        obs_z_min = float(compiled.node_bbox_min[k, 2])
        if obs_z_min <= z_specimen_top + eps:
            continue
        obs_z_mid = 0.5 * (obs_z_min + float(compiled.node_bbox_max[k, 2]))
        t_obs = (obs_z_mid - float(pos[2])) / float(d_vec[2])
        p_obs = pos + t_obs * d_vec
        if (
            float(compiled.node_bbox_min[k, 0]) - eps
            <= float(p_obs[0])
            <= float(compiled.node_bbox_max[k, 0]) + eps
            and float(compiled.node_bbox_min[k, 1]) - eps
            <= float(p_obs[1])
            <= float(compiled.node_bbox_max[k, 1]) + eps
        ):
            z_hi = min(z_hi, obs_z_min - eps)

    gap = z_hi - z_specimen_top
    if gap <= 2.0 * eps:
        return pos

    for frac in (0.5, 0.25, 0.1):
        z_cand = z_specimen_top + frac * gap
        t_cand = (z_cand - float(pos[2])) / float(d_vec[2])
        if t_cand <= 0.0:
            continue
        p_cand = pos + t_cand * d_vec
        c_nid, c_mid = nav.locate_point(p_cand)
        if c_nid < 0 or mats.mat_is_vacuum[c_mid] != 1:
            continue
        max_chk = max(1.0, (z_cand - z_specimen_top) / (-float(d_vec[2])) + 1.0)
        d_chk, _, h_nid, _ = nav.find_next_boundary(p_cand, d_vec, max_step_nm=max_chk)
        if h_nid > 0 and _is_obs(h_nid):
            z_hit = float(p_cand[2]) + float(d_chk) * float(d_vec[2])
            if z_hit > z_specimen_top + eps:
                continue
        return p_cand

    return pos


def _apply_acc_neutralization(
    charging_solver: ChargingSolver,
    acc_controller: ACCController,
    action: ACCAction,
    phi_3d: np.ndarray,
    dt_chunk_ns: float,
) -> np.ndarray:
    """Apply physically self-limiting, spatially distributed ACC surface neutralization.

    Neutralizes only active non-Dirichlet, non-vacuum cells (and floating conductors)
    whose potential and net charge density oppose ``target_surface_potential_V``,
    preventing overshoot past the setpoint and immediately updating the 3D potential.
    """
    cfg = acc_controller.config
    if cfg.mode == ACCMode.OFF:
        return phi_3d

    target_v = float(cfg.target_surface_potential_V)
    tm = charging_solver.transport_model
    ps = charging_solver.poisson_solver
    active = (~tm._is_vacuum) & (~ps.dirichlet_mask)
    rho = tm.net_charge_density_e_nm3()
    cell_vol = float(charging_solver.grid.cell_volume_nm3)
    flt_pots = charging_solver.get_floating_potentials()

    alpha_pos = 0.0  # neutralizes positive excess charge (phi > target_v, rho > 0)
    alpha_neg = 0.0  # neutralizes negative excess charge (phi < target_v, rho < 0)

    if action.flood_on and action.flood_current_pA > 0.0:
        q_budget_e = float(action.flood_current_pA) * dt_chunk_ns * E_PER_PA_NS
        if action.flood_species == "electron":
            pos_mask = active & (phi_3d > target_v) & (rho > 0.0)
            q_ex_tot = float(np.sum(rho[pos_mask]) * cell_vol)
            q_ex_tot += sum(
                q_f
                for fid, q_f in charging_solver.floating_charges_e.items()
                if q_f > 0.0 and flt_pots.get(fid, 0.0) > target_v
            )
            if q_ex_tot > 1.0e-12:
                alpha_pos = max(alpha_pos, min(0.95, q_budget_e / q_ex_tot))
        elif action.flood_species == "ion":
            neg_mask = active & (phi_3d < target_v) & (rho < 0.0)
            q_ex_tot = float(np.sum(-rho[neg_mask]) * cell_vol)
            q_ex_tot += sum(
                -q_f
                for fid, q_f in charging_solver.floating_charges_e.items()
                if q_f < 0.0 and flt_pots.get(fid, 0.0) < target_v
            )
            if q_ex_tot > 1.0e-12:
                alpha_neg = max(alpha_neg, min(0.95, q_budget_e / q_ex_tot))

    if cfg.mode == ACCMode.INTERLEAVED_BIAS and action.phase_name == "suppressor":
        tau_acc = max(0.5 * float(cfg.frame_period_ns), 1.0)
        alpha_ib = min(0.85, 1.0 - math.exp(-dt_chunk_ns / tau_acc))
        alpha_pos = max(alpha_pos, alpha_ib)
        alpha_neg = max(alpha_neg, alpha_ib)

    if cfg.mode in (ACCMode.PID, ACCMode.HYBRID):
        v_span = max(abs(float(cfg.V_ret_max_V) - float(cfg.V_ret_min_V)), 10.0)
        u_pid = float(action.pid_output_V)
        u_mag = min(abs(u_pid), v_span)
        if u_mag > 1.0e-9:
            alpha_pid = min(0.85, 1.0 - math.exp(-(u_mag / 2.0) * (dt_chunk_ns / 100.0)))
            if u_pid > 0.0:
                alpha_neg = max(alpha_neg, alpha_pid)
            else:
                alpha_pos = max(alpha_pos, alpha_pid)

    if alpha_pos <= 0.0 and alpha_neg <= 0.0:
        return phi_3d

    modified = False
    if alpha_neg > 0.0:
        neg_mask = active & (phi_3d < target_v) & (rho < 0.0)
        n_tot = tm.n_free + tm.n_trapped
        valid_neg = neg_mask & (n_tot > 1.0e-30)
        if np.any(valid_neg):
            q_ex = -rho[valid_neg]
            scale = np.clip(1.0 - alpha_neg * (q_ex / n_tot[valid_neg]), 0.0, 1.0)
            tm.n_free[valid_neg] *= scale
            tm.n_trapped[valid_neg] *= scale
            modified = True
        for fid, q_f in list(charging_solver.floating_charges_e.items()):
            if q_f < 0.0 and flt_pots.get(fid, 0.0) < target_v:
                charging_solver.floating_charges_e[fid] = q_f * (1.0 - alpha_neg)
                modified = True

    if alpha_pos > 0.0:
        pos_mask = active & (phi_3d > target_v) & (rho > 0.0)
        p_tot = tm.p_free + tm.p_trapped
        valid_pos = pos_mask & (p_tot > 1.0e-30)
        if np.any(valid_pos):
            q_ex = rho[valid_pos]
            scale = np.clip(1.0 - alpha_pos * (q_ex / p_tot[valid_pos]), 0.0, 1.0)
            tm.p_free[valid_pos] *= scale
            tm.p_trapped[valid_pos] *= scale
            modified = True
        for fid, q_f in list(charging_solver.floating_charges_e.items()):
            if q_f > 0.0 and flt_pots.get(fid, 0.0) > target_v:
                charging_solver.floating_charges_e[fid] = q_f * (1.0 - alpha_pos)
                modified = True

    if not modified:
        return phi_3d

    phi_updated = ps.solve(
        tm.net_charge_density_e_nm3(),
        floating_charges_e=charging_solver.floating_charges_e,
    )
    if charging_solver._charging_field is not None:
        charging_solver._charging_field.update_potential(phi_updated)
    return phi_updated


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

        # Cache compiled material tables keyed by (id(compiled), T, E_min) while verifying weakref identity
        self._materials_cache: dict[
            tuple[int, float, float],
            tuple[weakref.ReferenceType[CompiledGeometry], CompiledMaterials],
        ] = {}

    def _get_compiled_materials(
        self, compiled: CompiledGeometry, temperature_K: float
    ) -> CompiledMaterials:
        key = (id(compiled), round(float(temperature_K), 4), round(self.min_energy_eV, 4))
        entry = self._materials_cache.get(key)
        if entry is not None and entry[0]() is compiled:
            return entry[1]
        mats = compile_materials(
            compiled,
            temperature_K=temperature_K,
            min_energy_override_eV=self.min_energy_eV,
        )
        self._materials_cache[key] = (weakref.ref(compiled), mats)
        return mats

    def _resolve_em_field(
        self,
        em_field: CompositeEMField | EMFieldComponent | None,
        charging_solver: ChargingSolver | None,
        acc_controller: ACCController | None = None,
        z_spec_top_nm: float = 0.0,
        z_vacuum_top_nm: float = 200.0,
    ) -> CompositeEMField | None:
        acc_active = acc_controller is not None and acc_controller.config.mode != ACCMode.OFF
        if em_field is None and charging_solver is None and not acc_active:
            return None

        if isinstance(em_field, CompositeEMField):
            raw_components: list[EMFieldComponent] = list(em_field.components)
        elif em_field is not None:
            raw_components = [em_field]
        else:
            raw_components = []

        # Clone mutable ACC-actuated components so caller-owned EM fields are never mutated
        # in-place (avoiding deep-copying large read-only GridPotentialField 3D arrays).
        base_components: list[EMFieldComponent] = [
            copy.copy(c) if isinstance(c, (ExtractorField, RetardingField)) else c
            for c in raw_components
        ]

        composite = CompositeEMField(base_components)
        if charging_solver is not None and composite.get_component("charging_grid") is None:
            composite.add_component(charging_solver.as_charging_field("charging_grid"))

        if acc_active:
            assert acc_controller is not None
            z_lo = float(z_spec_top_nm)
            z_hi = max(float(z_vacuum_top_nm), z_lo + 10.0)
            if not any(isinstance(c, ExtractorField) for c in composite.components):
                composite.add_component(
                    ExtractorField(
                        E_ext_V_nm=acc_controller.config.nominal_E_ext_V_nm,
                        z_min_nm=z_lo,
                        z_max_nm=z_hi,
                        name="acc_extractor",
                    )
                )
            if not any(
                isinstance(c, RetardingField) and getattr(c, "name", "") != "specimen_bias"
                for c in composite.components
            ):
                composite.add_component(
                    RetardingField(
                        z_min_nm=z_lo,
                        z_max_nm=z_hi,
                        V_bottom_V=0.0,
                        V_top_V=acc_controller.config.nominal_V_ret_V,
                        name="acc_retarding",
                    )
                )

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
        n_act = wf.n_active
        if n_act <= 0:
            return next_vtx_id, next_hit_id
        vac_mask = (
            (wf.alive[:n_act] == 1)
            & (mats.mat_is_vacuum[wf.medium_id[:n_act]] == 1)
            & (wf.species_hint[:n_act] != SPECIES_XRAY_CHAR)
            & (wf.species_hint[:n_act] != SPECIES_XRAY_BREM)
        )
        for i_np in np.flatnonzero(vac_mask):
            i = int(i_np)
            sp = int(wf.species_hint[i])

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
                    dt_turn = min(math.sqrt(2.0 * min(step_limit, 0.5) / a_mag), 0.25)
                    if dt_ns < dt_turn:
                        dt_ns = dt_turn
            new_pos, new_vel, new_E = pusher.step(
                pos, vel, max(e_cur, 1.0e-6), composite_field, dt_ns=dt_ns, time_ns=t_cur
            )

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
                                energy_loss_eV=-(u0_b - ef_b),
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
                    if self.record_vertices and vtx_counts.get(tid, 0) < self.max_vertices_per_track:
                        vtx_list.append(
                            SimVertex(
                                vertex_id=next_vtx_id,
                                track_id=tid,
                                pos_nm=new_pos.copy(),
                                time_ns=t_cur + dt_ns,
                                process_type=ProcessType.BOUNDARY_CROSS,
                                volume_id=cur_node,
                                energy_loss_eV=0.0,
                            )
                        )
                        next_vtx_id += 1
                        vtx_counts[tid] = vtx_counts.get(tid, 0) + 1
                elif loc_node != cur_node:
                    wf.node_id[i] = loc_node
                    wf.medium_id[i] = loc_med

        return next_vtx_id, next_hit_id

    @staticmethod
    def _try_compile_fast_vacuum_em(
        composite_field: CompositeEMField | None,
        method: str,
    ) -> np.ndarray | None:
        """Pack supported analytical EM components into ``float64[K, 16]`` for CPU/CUDA kernels."""
        if composite_field is None or method != "boris":
            return None
        rows: list[list[float]] = []
        inf_cap = 1.0e30
        for comp in composite_field.components:
            if not getattr(comp, "enabled", True):
                continue
            row = [0.0] * 16
            t_cls = type(comp)
            if t_cls is ExtractorField:
                e_vec = np.asarray(comp._E_vec, dtype=np.float64)
                row[0] = float(EM_TYPE_EXTRACTOR)
                row[1], row[2], row[3] = float(e_vec[0]), float(e_vec[1]), float(e_vec[2])
                row[4] = float(comp.z_min_nm)
                row[5] = float(comp.z_max_nm)
                row[6] = float(comp.r_max_nm) if math.isfinite(comp.r_max_nm) else inf_cap
                row[7], row[8] = float(comp.center_xy_nm[0]), float(comp.center_xy_nm[1])
                row[9] = float(comp.edge_width_nm)
            elif t_cls is UniformElectricField:
                e_vec = np.asarray(comp.E_V_nm, dtype=np.float64)
                row[0] = float(EM_TYPE_EXTRACTOR)
                row[1], row[2], row[3] = float(e_vec[0]), float(e_vec[1]), float(e_vec[2])
                row[4] = -inf_cap
                row[5] = inf_cap
                row[6] = inf_cap
                row[7] = 0.0
                row[8] = 0.0
                row[9] = 0.0
            elif t_cls is RetardingField:
                row[0] = float(EM_TYPE_RETARDING)
                row[1] = float(comp.E_z_V_nm)
                row[4] = float(comp.z_min_nm)
                row[5] = float(comp.z_max_nm)
                row[6] = float(comp.r_max_nm) if math.isfinite(comp.r_max_nm) else inf_cap
                row[7], row[8] = float(comp.center_xy_nm[0]), float(comp.center_xy_nm[1])
                row[9] = float(comp.edge_width_nm)
            elif t_cls in (MagneticImmersionLens, ImmersionMagneticField):
                prof_map = {"glaser": 0.0, "gaussian": 1.0, "uniform": 2.0}
                row[0] = float(EM_TYPE_IMMERSION_MAG)
                row[1] = prof_map[comp.profile]
                row[2] = float(comp.B0_T)
                row[3] = float(comp.a_nm)
                row[4], row[5], row[6] = float(comp.x0_nm), float(comp.y0_nm), float(comp.z0_nm)
            elif t_cls is UniformMagneticField:
                b_vec = np.asarray(comp.B_T, dtype=np.float64)
                row[0] = float(EM_TYPE_UNIFORM_MAG)
                row[1], row[2], row[3] = float(b_vec[0]), float(b_vec[1]), float(b_vec[2])
            elif t_cls is DetectorEField:
                row[0] = float(EM_TYPE_DETECTOR_E)
                row[1], row[2], row[3] = (
                    float(comp.center_nm[0]),
                    float(comp.center_nm[1]),
                    float(comp.center_nm[2]),
                )
                row[4] = float(comp.radius_nm)
                row[5] = float(comp.bias_V)
                row[6] = (
                    float(comp.screening_length_nm)
                    if math.isfinite(comp.screening_length_nm)
                    else inf_cap
                )
                row[7] = (
                    float(comp.max_range_nm)
                    if math.isfinite(comp.max_range_nm)
                    else inf_cap
                )
            else:
                return None
            rows.append(row)
        if not rows:
            return None
        return np.ascontiguousarray(rows, dtype=np.float64)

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
        t_val = float(temperature_K)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature_K must be finite and > 0, got {temperature_K}")
        active_backend = select_backend(backend)
        compiled, nav = _resolve_geometry(geometry)
        mats = self._get_compiled_materials(compiled, temperature_K=t_val)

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

        # Auto-sync unconfigured standalone ChargingSolver to compiled geometry
        if (
            charging_solver is not None
            and getattr(charging_solver, "_standalone_mode", False)
            and np.all(charging_solver.transport_model.material_id_grid == 0)
            and np.all(charging_solver.poisson_solver.eps_r == 1.0)
            and not charging_solver.poisson_solver._floating_id_to_dof
        ):
            charging_solver.sync_from_geometry(compiled, nav)

        has_specimen, z_spec_top, obstacle_nids, z_vac_ceil = _analyze_vacuum_gap(compiled, mats)

        composite_field = self._resolve_em_field(
            em_field,
            charging_solver,
            acc_controller=acc_controller,
            z_spec_top_nm=z_spec_top,
            z_vacuum_top_nm=z_vac_ceil,
        )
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
            chunk_acc_action: ACCAction | None = None
            if acc_controller is not None:
                if charging_solver is not None:
                    surf_map = charging_solver.surface_potential_map_V()
                    v_surf = (
                        float(surf_map.flat[int(np.argmax(np.abs(surf_map)))])
                        if surf_map.size > 0
                        else 0.0
                    )
                else:
                    v_surf = 0.0
                chunk_acc_action = acc_controller.step_phase(
                    time_ns=t_start, current_surface_potential_V=v_surf
                )
                if composite_field is not None and acc_controller.config.mode != ACCMode.OFF:
                    ACCController.apply_to_field(chunk_acc_action, composite_field)
                acc_history.append(
                    {
                        "time_ns": t_start,
                        "surface_potential_V": v_surf,
                        "phase_name": chunk_acc_action.phase_name,
                        "flood_on": bool(chunk_acc_action.flood_on),
                        "E_ext_V_nm": float(chunk_acc_action.E_ext_V_nm),
                        "V_ret_V": float(chunk_acc_action.V_ret_V),
                    }
                )

            fast_em_params = (
                self._try_compile_fast_vacuum_em(composite_field, self.vacuum_lorentz_method)
                if use_vacuum_em
                else None
            )
            d_em_params = None
            if use_cuda and fast_em_params is not None:
                from numba import cuda as _numba_cuda

                d_em_params = _numba_cuda.to_device(fast_em_params)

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

                pos = _project_downward_primary_to_vacuum(
                    pos,
                    d_vec,
                    compiled,
                    nav,
                    mats,
                    has_specimen,
                    z_spec_top,
                    obstacle_nids,
                )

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
                        d_em_params=d_em_params,
                        vacuum_lorentz_max_step_nm=self.vacuum_max_step_nm,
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
                    if fast_em_params is not None:
                        run_vacuum_lorentz_cpu(
                            wf,
                            compiled,
                            mats,
                            fast_em_params,
                            vacuum_max_step_nm=self.vacuum_max_step_nm,
                        )

                # Advance deferred vacuum electrons on host only when grid/custom/rk45 EM field active
                if use_vacuum_em and fast_em_params is None:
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
                if acc_controller is not None and chunk_acc_action is not None:
                    last_phi_3d = _apply_acc_neutralization(
                        charging_solver,
                        acc_controller,
                        chunk_acc_action,
                        last_phi_3d,
                        dt_chunk_ns=dt_chunk,
                    )

        # Build charging state summary if charging solver was active
        charging_state: dict[str, Any] | None = None
        if charging_solver is not None:
            if last_phi_3d is None:
                last_phi_3d = charging_solver.update_fields(
                    dt_ns=1.0e-3, temperature_K=temperature_K
                )
            surf_map = charging_solver.surface_potential_map_V()
            charging_state = {
                "potential_3d_V": last_phi_3d.copy(),
                "surface_potential_V": surf_map.copy(),
                "surface_potential_map_V": surf_map.copy(),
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
