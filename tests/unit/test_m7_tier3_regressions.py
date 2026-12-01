"""Unit regression tests for Milestone M7 Tier 3 hardening fixes.

Covers:
- Cluster C: CUDASIM fallback in ``select_backend("cuda")``, grid-stride CUDA kernels,
  and warning-free bit-exact CPU vs CUDASIM parity.
- Cluster B: ``CompositeEMField(specimen_bias_V=...)`` AVC coupling, zero-bias
  invariance, and finiteness/positivity validation.
- Cluster A1: Downward primary ray projection onto unobstructed vacuum in
  ``TransportEngine.run`` while leaving unobstructed/lateral/upward rays untouched.
- Cluster A2: ``ChargingSolver.sync_from_geometry``, auto-sync for blank standalone
  solvers only, and ``surface_potential_V`` key alongside existing ``charging_state`` keys.
- Cluster A3: ACC coupling (working EM field without mutating caller's field, extremal
  surface potential sensing, self-limiting interleaved/PID/flood neutralization).
- Cluster A4: Insulator Poole-Frenkel temperature monotonicity across all fields and
  hopping-mobility-modulated insulator RIC (exact 1.0 factor at 300 K).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vsem_eb_ss.acc.controller import ACCAction, ACCConfig, ACCController, ACCMode
from vsem_eb_ss.charging.poisson import ChargingSolver, Grid3D
from vsem_eb_ss.charging.transport import ChargeTransportModel, ric_conductivity_S_m
from vsem_eb_ss.core import backend as backend_mod
from vsem_eb_ss.core.schema import BeamEvent, ProcessType
from vsem_eb_ss.fields.em_fields import (
    CompositeEMField,
    ExtractorField,
    RetardingField,
    UniformElectricField,
)
from vsem_eb_ss.geometry.navigator import Navigator
from vsem_eb_ss.geometry.semiconductor import VolumeRole, WaferStack
from vsem_eb_ss.geometry.shapes import Box
from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume
from vsem_eb_ss.materials.library import get_material
from vsem_eb_ss.materials.material import GeoMedium, MaterialCategory
from vsem_eb_ss.transport.engine import TransportEngine


def _build_sio2_on_si_with_detector() -> GeoManager:
    """Compact 200 nm SiO2 on 200 nm grounded Si with an overhead sensitive detector slab."""
    vac = GeoMedium("vac", get_material("VACUUM"), charging_enabled=False)
    si = GeoMedium("Si", get_material("Si"), charging_enabled=False)
    sio2 = GeoMedium("SiO2", get_material("SiO2"), charging_enabled=True)
    det_med = GeoMedium(
        "det", get_material("Si"), is_sensitive_detector=True, detector_id=0, charging_enabled=False
    )

    world = GeoVolume("world", Box(800.0, 800.0, 800.0), vac)
    si_vol = GeoVolume(
        "Si_sub", Box(400.0, 400.0, 200.0), si, metadata={"role": VolumeRole.SPECIMEN}
    )
    sio2_vol = GeoVolume(
        "SiO2_top", Box(400.0, 400.0, 200.0), sio2, metadata={"role": VolumeRole.SPECIMEN}
    )
    det_vol = GeoVolume(
        "upper_detector",
        Box(600.0, 600.0, 10.0),
        det_med,
        metadata={"role": VolumeRole.DETECTOR, "detector_id": 0, "segment_id": 0},
    )
    world.add_node(si_vol, translation=(0.0, 0.0, -300.0))
    world.add_node(sio2_vol, translation=(0.0, 0.0, -100.0))
    world.add_node(det_vol, translation=(0.0, 0.0, 280.0))
    mgr = GeoManager("sio2_charging_test")
    mgr.set_top_volume(world)
    return mgr


def _make_events(
    n: int,
    energy_eV: float = 800.0,
    pos_nm: tuple[float, float, float] = (0.0, 0.0, 500.0),
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
    dwell_ns: float = 25.0,
) -> list[BeamEvent]:
    return [
        BeamEvent(
            event_id=i,
            pixel_ix=i % 4,
            pixel_iy=(i // 4) % 4,
            scan_time_ns=float(i) * dwell_ns,
            pos_nm=np.array(pos_nm, dtype=np.float64),
            dir=np.array(direction, dtype=np.float64),
            energy_eV=energy_eV,
            beam_current_pA=50.0,
            dwell_time_ns=dwell_ns,
        )
        for i in range(n)
    ]


class TestClusterCBackendAndCudaSim:
    def test_select_backend_cuda_falls_back_to_cudasim_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NUMBA_ENABLE_CUDASIM", "1")
        assert backend_mod.is_cudasim_enabled() is True
        assert backend_mod.is_cuda_available() is False
        assert backend_mod.select_backend("cuda") == "cudasim"
        assert backend_mod.select_backend("auto") == "cudasim"
        assert backend_mod.get_backend_info("cuda").active_backend == "cudasim"

    def test_select_backend_cuda_raises_without_gpu_or_cudasim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NUMBA_ENABLE_CUDASIM", raising=False)
        monkeypatch.setattr(backend_mod, "is_cuda_available", lambda: False)
        with pytest.raises(RuntimeError, match="CUDA backend requested"):
            backend_mod.select_backend("cuda")
        with pytest.raises(RuntimeError, match="CUDASIM backend requested"):
            backend_mod.select_backend("cudasim")

    def test_cuda_grid_stride_cudasim_exact_parity_subprocess(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        mgr = WaferStack([("Si_sub", "Si", 120.0)], width_x_nm=200.0, width_y_nm=200.0).build()
        events = _make_events(12, energy_eV=1000.0, pos_nm=(0.0, 0.0, 30.0))
        cpu_res = TransportEngine(seed=321).run(mgr, events, backend="cpu")

        sub_code = (
            "import json, numpy as np; "
            "from vsem_eb_ss.core.schema import BeamEvent; "
            "from vsem_eb_ss.geometry.semiconductor import WaferStack; "
            "from vsem_eb_ss.transport.engine import TransportEngine; "
            "mgr = WaferStack([('Si_sub', 'Si', 120.0)], width_x_nm=200.0, width_y_nm=200.0).build(); "
            "events = [BeamEvent(event_id=i, pixel_ix=i%4, pixel_iy=(i//4)%4, scan_time_ns=float(i)*25.0, "
            "pos_nm=np.array([0.0, 0.0, 30.0]), dir=np.array([0.0, 0.0, -1.0]), "
            "energy_eV=1000.0, beam_current_pA=50.0, dwell_time_ns=25.0) for i in range(12)]; "
            "res = TransportEngine(seed=321).run(mgr, events, backend='cuda'); "
            "print(json.dumps({'backend': res.metadata['active_backend'], 'n_tracks': res.n_tracks, "
            "'n_hits': res.n_detector_hits, 'se': res.se_yield, 'bse': res.bse_yield, "
            "'sp': {int(k): v for k, v in res.species_counts.items()}}))"
        )
        env = dict(os.environ)
        env["NUMBA_ENABLE_CUDASIM"] = "1"
        env["PYTHONPATH"] = str(repo_root / "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        proc = subprocess.run(
            [sys.executable, "-c", sub_code],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "overflow encountered in scalar" not in proc.stderr
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["backend"] == "cudasim"
        assert payload["n_tracks"] == cpu_res.n_tracks
        assert payload["n_hits"] == cpu_res.n_detector_hits
        assert math.isclose(payload["se"], cpu_res.se_yield, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(payload["bse"], cpu_res.bse_yield, rel_tol=1e-12, abs_tol=1e-12)
        assert {int(k): v for k, v in payload["sp"].items()} == {
            int(k): v for k, v in cpu_res.species_counts.items()
        }


class TestClusterBSpecimenBiasAVC:
    def test_composite_em_field_zero_bias_invariance(self) -> None:
        base = UniformElectricField(E_V_nm=np.array([1.0e-3, -2.0e-3, 3.0e-3]))
        c_default = CompositeEMField([base])
        c_zero = CompositeEMField([base], specimen_bias_V=0.0)
        assert len(c_default.components) == 1
        assert len(c_zero.components) == 1
        assert c_zero.get_component("specimen_bias") is None

        pt = np.array([5.0, -3.0, 25.0], dtype=np.float64)
        e0, b0 = c_default.evaluate(pt)
        e1, b1 = c_zero.evaluate(pt)
        assert np.array_equal(e0, e1)
        assert np.array_equal(b0, b1)

    def test_composite_em_field_positive_and_negative_specimen_bias(self) -> None:
        c_pos = CompositeEMField(specimen_bias_V=+5.0, specimen_bias_gap_nm=100.0)
        c_neg = CompositeEMField(specimen_bias_V=-5.0, specimen_bias_gap_nm=100.0)

        e_in_pos, _ = c_pos.evaluate([0.0, 0.0, 50.0])
        e_in_neg, _ = c_neg.evaluate([0.0, 0.0, 50.0])
        e_out_pos, _ = c_pos.evaluate([0.0, 0.0, 150.0])
        # Positive specimen bias creates E_z > 0 (retarding force -e E_z < 0 on upward SEs)
        assert math.isclose(float(e_in_pos[2]), +0.05, rel_tol=1e-12)
        assert math.isclose(float(e_in_neg[2]), -0.05, rel_tol=1e-12)
        assert math.isclose(float(e_out_pos[2]), 0.0, abs_tol=1e-15)

        # Explicit component named "specimen_bias" is preserved
        custom = RetardingField(z_min_nm=0.0, z_max_nm=50.0, V_bottom_V=2.0, V_top_V=0.0, name="specimen_bias")
        c_custom = CompositeEMField([custom], specimen_bias_V=+10.0)
        e_cust, _ = c_custom.evaluate([0.0, 0.0, 25.0])
        assert math.isclose(float(e_cust[2]), 2.0 / 50.0, rel_tol=1e-12)

    @pytest.mark.parametrize("bad_bias", [math.nan, math.inf, -math.inf])
    def test_composite_em_field_rejects_nonfinite_bias(self, bad_bias: float) -> None:
        with pytest.raises(ValueError, match="specimen_bias_V"):
            CompositeEMField(specimen_bias_V=bad_bias)

    @pytest.mark.parametrize("bad_gap", [0.0, -10.0, math.nan, math.inf])
    def test_composite_em_field_rejects_invalid_gap(self, bad_gap: float) -> None:
        with pytest.raises(ValueError, match="specimen_bias_gap_nm"):
            CompositeEMField(specimen_bias_V=5.0, specimen_bias_gap_nm=bad_gap)


class TestClusterAChargingSyncProjectionACCAndTemperature:
    def test_engine_projects_obstructed_downward_ray_and_preserves_unobstructed_rays(self) -> None:
        geo = _build_sio2_on_si_with_detector()

        # Tilted downward ray starting outside world above upper_detector, aimed at (15, -10, 0)
        d = np.array([0.03, -0.02, -1.0], dtype=np.float64)
        d /= np.linalg.norm(d)
        target = np.array([15.0, -10.0, 0.0], dtype=np.float64)
        p_above = target + (500.0 / d[2]) * d  # z == +500 nm (since d[2] < 0)
        assert math.isclose(float(p_above[2]), 500.0, rel_tol=1e-12)
        ev_above = BeamEvent(
            event_id=0,
            pixel_ix=0,
            pixel_iy=0,
            scan_time_ns=0.0,
            pos_nm=p_above,
            dir=d,
            energy_eV=1000.0,
            beam_current_pA=50.0,
            dwell_time_ns=25.0,
        )
        res = TransportEngine(seed=11).run(geo, [ev_above], backend="cpu")
        prim_vtx = [v for v in res.vertices if v.process_type == ProcessType.PRIMARY]
        assert len(prim_vtx) == 1
        p_start = prim_vtx[0].pos_nm
        assert 0.0 < float(p_start[2]) < 275.0
        # Exact ray preservation: projected point intersects z=0 at (15, -10, 0)
        t_to_0 = -float(p_start[2]) / float(d[2])
        hit_z0 = p_start + t_to_0 * d
        assert np.allclose(hit_z0[:2], target[:2], atol=1e-9)

        # Unobstructed downward ray (z=40 nm) and lateral ray (z=20 nm) must remain unchanged
        ev_clear = _make_events(1, pos_nm=(5.0, -7.0, 40.0), direction=(0.0, 0.0, -1.0))[0]
        ev_lat = _make_events(1, pos_nm=(0.0, 0.0, 20.0), direction=(1.0, 0.0, 0.0))[0]
        ev_up = _make_events(1, pos_nm=(0.0, 0.0, 20.0), direction=(0.0, 0.0, 1.0))[0]
        res_keep = TransportEngine(seed=12).run(geo, [ev_clear, ev_lat, ev_up], backend="cpu")
        starts = [v.pos_nm for v in res_keep.vertices if v.process_type == ProcessType.PRIMARY]
        assert np.allclose(starts[0], [5.0, -7.0, 40.0], atol=1e-12)
        assert np.allclose(starts[1], [0.0, 0.0, 20.0], atol=1e-12)
        assert np.allclose(starts[2], [0.0, 0.0, 20.0], atol=1e-12)

    def test_charging_solver_sync_from_geometry_and_auto_sync_guard(self) -> None:
        geo = _build_sio2_on_si_with_detector()
        compiled = geo.compile()
        nav = Navigator(compiled)

        solver = ChargingSolver(
            grid_shape=(8, 8, 8),
            domain_min_nm=(-200.0, -200.0, -200.0),
            domain_max_nm=(200.0, 200.0, 200.0),
            breakdown_field_V_nm=0.75,
        )
        assert solver._standalone_mode is True
        solver.sync_from_geometry(compiled, nav)
        assert solver._standalone_mode is False
        # SiO2 cells must have eps_r == 3.9, outer Dirichlet faces preserved, breakdown override preserved
        assert np.any(np.isclose(solver.poisson_solver.eps_r, get_material("SiO2").eps_r_static))
        assert np.all(solver.poisson_solver.dirichlet_mask[:, :, 0])
        assert np.all(solver.poisson_solver.dirichlet_mask[:, :, -1])
        assert np.allclose(solver.transport_model._breakdown_field_V_nm, 0.75)

        # User-configured standalone solver (via set_permittivity) must NOT be overwritten by run()
        custom_solver = ChargingSolver(
            grid_shape=(6, 6, 6),
            domain_min_nm=(-100.0, -100.0, -100.0),
            domain_max_nm=(100.0, 100.0, 100.0),
        )
        custom_eps = np.full((6, 6, 6), 5.5, dtype=np.float64)
        custom_solver.set_permittivity(custom_eps)
        events = _make_events(4, energy_eV=1000.0, pos_nm=(0.0, 0.0, 40.0))
        res = TransportEngine(seed=13).run(geo, events, charging_solver=custom_solver, backend="cpu")
        assert np.allclose(custom_solver.poisson_solver.eps_r, 5.5)
        assert res.charging_state is not None
        assert "surface_potential_V" in res.charging_state
        assert "surface_potential_map_V" in res.charging_state
        assert np.array_equal(
            res.charging_state["surface_potential_V"],
            res.charging_state["surface_potential_map_V"],
        )

    def test_acc_coupling_no_caller_mutation_and_self_limiting_neutralization(self) -> None:
        geo = _build_sio2_on_si_with_detector()
        events = _make_events(96, energy_eV=800.0, pos_nm=(0.0, 0.0, 500.0), dwell_ns=25.0)

        caller_em = CompositeEMField([UniformElectricField(E_V_nm=np.array([0.0, 0.0, -1.0e-4]))])
        solver_no_acc = ChargingSolver(
            grid_shape=(10, 10, 10),
            domain_min_nm=(-200.0, -200.0, -200.0),
            domain_max_nm=(200.0, 200.0, 200.0),
        )
        solver_pid = ChargingSolver(
            grid_shape=(10, 10, 10),
            domain_min_nm=(-200.0, -200.0, -200.0),
            domain_max_nm=(200.0, 200.0, 200.0),
        )

        res_no_acc = TransportEngine(seed=21).run(
            geo, events, em_field=caller_em, charging_solver=solver_no_acc, backend="cpu"
        )
        acc_pid = ACCController(ACCConfig(mode=ACCMode.PID, target_surface_potential_V=0.0))
        res_pid = TransportEngine(seed=21).run(
            geo,
            events,
            em_field=caller_em,
            charging_solver=solver_pid,
            acc_controller=acc_pid,
            backend="cpu",
        )

        # Caller's CompositeEMField must not have engine-internal components mutated into it
        assert len(caller_em.components) == 1

        assert res_no_acc.charging_state is not None and res_pid.charging_state is not None
        vs_no = res_no_acc.charging_state["surface_potential_V"]
        vs_pid = res_pid.charging_state["surface_potential_V"]
        peak_no = float(np.max(np.abs(vs_no)))
        peak_pid = float(np.max(np.abs(vs_pid)))
        assert peak_no > 0.2
        assert peak_pid < 0.8 * peak_no
        # Carrier densities remain strictly non-negative and finite
        tm = solver_pid.transport_model
        assert np.all(np.isfinite(tm.n_free)) and np.all(tm.n_free >= 0.0)
        assert np.all(np.isfinite(tm.n_trapped)) and np.all(tm.n_trapped >= 0.0)
        assert np.all(np.isfinite(tm.p_free)) and np.all(tm.p_free >= 0.0)
        assert np.all(np.isfinite(tm.p_trapped)) and np.all(tm.p_trapped >= 0.0)

    def test_insulator_poole_frenkel_monotonic_in_T_and_ric_hopping_modulation(self) -> None:
        temps = (77.0, 150.0, 300.0, 400.0, 500.0, 600.0)
        fields = (0.0, 0.05, 0.25, 0.5, 0.9, 1.5)
        for name in ("SiO2", "PMMA", "Si3N4", "HfO2"):
            mat = get_material(name)
            assert mat.category == MaterialCategory.INSULATOR
            for e_field in fields:
                vals = [mat.conductivity_S_m(t, 0.0, e_field) for t in temps]
                for a, b in zip(vals, vals[1:], strict=False):
                    assert b >= a * (1.0 - 1e-12), (
                        f"{name} conductivity inverted at E={e_field}: {vals}"
                    )

        # ChargeTransportModel insulator RIC modulation: exact 1.0 at 300 K, 500 K > 300 K > 77 K
        sio2 = get_material("SiO2")
        grid = Grid3D(origin_nm=(0.0, 0.0, 0.0), spacing_nm=(10.0, 10.0, 10.0), shape=(2, 2, 2))
        tm = ChargeTransportModel(
            grid=grid,
            material_id_grid=np.ones((2, 2, 2), dtype=np.int32),
            material_map={1: sio2},
        )
        tm.energy_dep_eV_accum.fill(1000.0)
        e_zero = np.zeros((2, 2, 2), dtype=np.float64)
        s77 = float(tm.compute_conductivity_S_m(e_zero, dt_ns=10.0, temperature_K=77.0)[0, 0, 0])
        s300 = float(tm.compute_conductivity_S_m(e_zero, dt_ns=10.0, temperature_K=300.0)[0, 0, 0])
        s500 = float(tm.compute_conductivity_S_m(e_zero, dt_ns=10.0, temperature_K=500.0)[0, 0, 0])
        assert s500 > s300 > s77 >= 0.0

        # Exact 300 K RIC invariance
        from vsem_eb_ss.charging.transport import compute_dose_rate_Gy_s

        d_rate = float(compute_dose_rate_Gy_s(1000.0, sio2.density_g_cm3, grid.cell_volume_nm3, 10.0))
        expected_300 = sio2.conductivity_S_m(300.0, 0.0, 0.0) + float(
            ric_conductivity_S_m(d_rate, sio2.ric_k, sio2.ric_delta)
        )
        assert math.isclose(s300, expected_300, rel_tol=1e-12)

    def test_in_world_non_sensitive_pole_piece_strike_not_projected(self) -> None:
        """In-world downward primaries aimed at a physical W pole piece must not be projected past it."""
        from vsem_eb_ss.core.schema import ParticleSpecies

        vac = GeoMedium("vac", get_material("VACUUM"), charging_enabled=False)
        au = GeoMedium("Au", get_material("Au"), charging_enabled=False)
        tungsten = GeoMedium("W", get_material("W"), charging_enabled=False)

        world = GeoVolume("World", Box(1000.0, 1000.0, 800.0), vac)
        world.add_node(
            GeoVolume("Wafer", Box(600.0, 600.0, 100.0), au, metadata={"role": VolumeRole.SPECIMEN}),
            translation=(0.0, 0.0, -50.0),
        )
        world.add_node(
            GeoVolume(
                "PolePiece", Box(200.0, 200.0, 40.0), tungsten, metadata={"role": VolumeRole.POLE_PIECE}
            ),
            translation=(0.0, 0.0, 150.0),
        )
        mgr = GeoManager("se4_guard")
        mgr.set_top_volume(world)

        events = _make_events(25, energy_eV=3000.0, pos_nm=(0.0, 0.0, 250.0), direction=(0.0, 0.0, -1.0))
        res = TransportEngine(seed=21).run(mgr, events, backend="cpu")
        starts = [v.pos_nm for v in res.vertices if v.process_type == ProcessType.PRIMARY]
        assert len(starts) == 25
        assert np.allclose(starts[0], [0.0, 0.0, 250.0], atol=1e-12)
        assert res.species_counts[ParticleSpecies.SE4] > 0

    def test_acc_off_preserves_caller_em_field_and_matches_no_acc(self) -> None:
        mgr = WaferStack(
            [("SiO2_top", "SiO2", 40.0), ("Si_sub", "Si", 60.0)],
            width_x_nm=200.0,
            width_y_nm=200.0,
        ).build()
        events = _make_events(12, energy_eV=1500.0, pos_nm=(0.0, 0.0, 30.0), dwell_ns=25.0)
        ext = ExtractorField(E_ext_V_nm=0.004, z_min_nm=0.0, z_max_nm=100.0)
        ret = RetardingField(z_min_nm=0.0, z_max_nm=100.0, V_bottom_V=0.0, V_top_V=-12.0)
        caller_em = CompositeEMField([ext, ret])
        e_before, b_before = caller_em.evaluate([0.0, 0.0, 50.0])

        solver_none = ChargingSolver.from_geometry(mgr, spacing_nm=25.0)
        solver_off = ChargingSolver.from_geometry(mgr, spacing_nm=25.0)

        res_none = TransportEngine(seed=41).run(
            mgr, events, em_field=caller_em, charging_solver=solver_none, backend="cpu"
        )
        res_off = TransportEngine(seed=41).run(
            mgr,
            events,
            em_field=caller_em,
            charging_solver=solver_off,
            acc_controller=ACCController(ACCConfig(mode=ACCMode.OFF)),
            backend="cpu",
        )

        e_after, b_after = caller_em.evaluate([0.0, 0.0, 50.0])
        assert np.array_equal(e_after, e_before)
        assert np.array_equal(b_after, b_before)
        assert ext.E_ext_V_nm == 0.004
        assert ret.V_top_V == -12.0
        assert res_off.n_tracks == res_none.n_tracks
        assert res_off.n_detector_hits == res_none.n_detector_hits
        assert res_off.species_counts == res_none.species_counts
        assert res_none.charging_state is not None and res_off.charging_state is not None
        assert np.allclose(
            res_off.charging_state["surface_potential_V"],
            res_none.charging_state["surface_potential_V"],
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "mode",
        [ACCMode.INTERLEAVED_BIAS, ACCMode.PID, ACCMode.FLOOD_GUN, ACCMode.HYBRID],
    )
    def test_active_acc_preserves_caller_em_field_and_isolates_specimen_bias(
        self, mode: ACCMode
    ) -> None:
        mgr = WaferStack(
            [("SiO2_top", "SiO2", 40.0), ("Si_sub", "Si", 60.0)],
            width_x_nm=200.0,
            width_y_nm=200.0,
        ).build()
        events = _make_events(12, energy_eV=1500.0, pos_nm=(0.0, 0.0, 30.0), dwell_ns=25.0)

        # Case 1: caller CompositeEMField with explicit ExtractorField + RetardingField
        ext = ExtractorField(E_ext_V_nm=0.004, z_min_nm=0.0, z_max_nm=100.0)
        ret = RetardingField(z_min_nm=0.0, z_max_nm=100.0, V_bottom_V=0.0, V_top_V=-12.0)
        caller_em = CompositeEMField([ext, ret])
        e_before, b_before = caller_em.evaluate([0.0, 0.0, 50.0])

        solver1 = ChargingSolver.from_geometry(mgr, spacing_nm=25.0)
        TransportEngine(seed=42).run(
            mgr,
            events,
            em_field=caller_em,
            charging_solver=solver1,
            acc_controller=ACCController(ACCConfig(mode=mode)),
            backend="cpu",
        )
        e_after, b_after = caller_em.evaluate([0.0, 0.0, 50.0])
        assert np.array_equal(e_after, e_before)
        assert np.array_equal(b_after, b_before)
        assert ext.E_ext_V_nm == 0.004
        assert ret.V_top_V == -12.0

        # Case 2: caller CompositeEMField(specimen_bias_V=+5.0) stays bit-identical and
        # does not suppress creation of "acc_retarding"
        bias_em = CompositeEMField(specimen_bias_V=+5.0, specimen_bias_gap_nm=100.0)
        eb_before, bb_before = bias_em.evaluate([0.0, 0.0, 50.0])
        engine = TransportEngine(seed=43)
        acc = ACCController(ACCConfig(mode=mode))
        resolved = engine._resolve_em_field(bias_em, None, acc_controller=acc)
        assert resolved is not None
        assert resolved.get_component("specimen_bias") is not None
        assert resolved.get_component("acc_retarding") is not None
        assert resolved.get_component("specimen_bias") is not bias_em.get_component("specimen_bias")

        # apply_to_field must never overwrite V_top_V on "specimen_bias"
        ACCController.apply_to_field(
            ACCAction(flood_on=False, E_ext_V_nm=0.002, V_ret_V=-15.0), resolved
        )
        spec_comp = resolved.get_component("specimen_bias")
        acc_ret_comp = resolved.get_component("acc_retarding")
        assert isinstance(spec_comp, RetardingField) and spec_comp.V_top_V == 0.0
        assert spec_comp.V_bottom_V == 5.0
        assert isinstance(acc_ret_comp, RetardingField) and acc_ret_comp.V_top_V == -15.0

        solver2 = ChargingSolver.from_geometry(mgr, spacing_nm=25.0)
        engine.run(
            mgr,
            events,
            em_field=bias_em,
            charging_solver=solver2,
            acc_controller=ACCController(ACCConfig(mode=mode)),
            backend="cpu",
        )
        eb_after, bb_after = bias_em.evaluate([0.0, 0.0, 50.0])
        assert np.array_equal(eb_after, eb_before)
        assert np.array_equal(bb_after, bb_before)
        orig_spec = bias_em.get_component("specimen_bias")
        assert isinstance(orig_spec, RetardingField)
        assert orig_spec.V_bottom_V == 5.0 and orig_spec.V_top_V == 0.0

    def test_cuda_fast_interior_thin_flush_daughter_parity_subprocess(self) -> None:
        """Flush thin daughter (5e-4 nm < tol=1e-3 nm) must never be skipped by CUDA fast_interior."""
        repo_root = Path(__file__).resolve().parents[2]
        sub_code = (
            "import json, math, numpy as np; "
            "from vsem_eb_ss.geometry.shapes import Box; "
            "from vsem_eb_ss.geometry.volume import GeoManager, GeoVolume; "
            "from vsem_eb_ss.geometry.navigator import Navigator; "
            "from vsem_eb_ss.geometry.semiconductor import VolumeRole; "
            "from vsem_eb_ss.materials.library import get_material; "
            "from vsem_eb_ss.materials.material import GeoMedium; "
            "from vsem_eb_ss.transport.kernels_cpu import ("
            "SPECIES_PE, allocate_wavefront_buffers, compile_materials, run_wavefront_step_cpu); "
            "from vsem_eb_ss.transport.kernels_cuda import ("
            "upload_geometry_to_device, upload_materials_to_device, run_wavefront_step_cuda); "
            "vac = GeoMedium('vac', get_material('VACUUM')); "
            "si = GeoMedium('Si', get_material('Si')); "
            "au = GeoMedium('Au', get_material('Au')); "
            "world = GeoVolume('world', Box(200.0, 200.0, 300.0), vac); "
            "parent = GeoVolume('SiParent', Box(80.0, 80.0, 100.0), si, "
            "metadata={'role': VolumeRole.SPECIMEN}); "
            "thin = GeoVolume('AuThin', Box(60.0, 60.0, 5.0e-4), au, "
            "metadata={'role': VolumeRole.SPECIMEN}); "
            "parent.add_node(thin, translation=(0.0, 0.0, 50.0 - 2.5e-4)); "
            "world.add_node(parent, translation=(0.0, 0.0, -50.0)); "
            "mgr = GeoManager('thin_flush'); mgr.set_top_volume(world); "
            "comp = mgr.compile(); nav = Navigator(comp); "
            "p0 = np.array([0.0, 0.0, -8.0e-4], dtype=np.float64); "
            "d0 = np.array([0.0, 0.0, 1.0], dtype=np.float64); "
            "nid0, mid0 = nav.locate_point(p0); "
            "nav_dist, _, nav_next, _ = nav.find_next_boundary(p0, d0, max_step_nm=4.0e-4); "
            "mats = compile_materials(comp, temperature_K=300.0); "
            "mats.mat_max_step_nm[:] = 4.0e-4\n"
            "def make_wf():\n"
            "  wf = allocate_wavefront_buffers(1)\n"
            "  wf.alive[0] = 1; wf.pos[0] = p0; wf.dir[0] = d0; wf.energy[0] = 1000.0\n"
            "  wf.node_id[0] = nid0; wf.medium_id[0] = mid0; wf.species_hint[0] = SPECIES_PE\n"
            "  wf.rng_state[0] = np.uint64(123456789)\n"
            "  return wf\n"
            "wf_cpu = make_wf(); run_wavefront_step_cpu(wf_cpu, comp, mats, max_vacuum_step_nm=4.0e-4); "
            "wf_gpu = make_wf(); dev_g = upload_geometry_to_device(comp); "
            "dev_m = upload_materials_to_device(mats); "
            "run_wavefront_step_cuda(wf_gpu, dev_g, dev_m, max_vacuum_step_nm=4.0e-4); "
            "print(json.dumps({"
            "'nav_dist': float(nav_dist), 'nav_next': int(nav_next), "
            "'cpu_node': int(wf_cpu.node_id[0]), 'gpu_node': int(wf_gpu.node_id[0]), "
            "'cpu_path': float(wf_cpu.path_len[0]), 'gpu_path': float(wf_gpu.path_len[0])}))"
        )
        env = dict(os.environ)
        env["NUMBA_ENABLE_CUDASIM"] = "1"
        env["PYTHONPATH"] = str(repo_root / "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        proc = subprocess.run(
            [sys.executable, "-c", sub_code],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert math.isclose(payload["nav_dist"], 3.0e-4, rel_tol=1e-9, abs_tol=1e-12)
        assert payload["nav_next"] == 2
        assert payload["cpu_node"] == 2
        assert payload["gpu_node"] == 2
        assert math.isclose(payload["gpu_path"], payload["cpu_path"], rel_tol=1e-12, abs_tol=1e-15)

    def test_saturated_poole_frenkel_strict_zero_ulp_monotonicity(self) -> None:
        sio2 = get_material("SiO2")
        s250 = sio2.conductivity_S_m(250.0, 0.0, 1.0)
        s300 = sio2.conductivity_S_m(300.0, 0.0, 1.0)
        assert s300 >= s250

        temps = np.linspace(77.0, 600.0, 10)
        fields = np.linspace(0.0, 2.0, 10)
        for name in ("SiO2", "Si3N4", "PMMA", "HfO2"):
            mat = get_material(name)
            for e_field in fields:
                vals = [mat.conductivity_S_m(float(t), 0.0, float(e_field)) for t in temps]
                assert all(math.isfinite(v) and v >= 0.0 for v in vals)
                for t1, t2, v1, v2 in zip(temps, temps[1:], vals, vals[1:], strict=False):
                    assert v2 >= v1, (
                        f"{name} conductivity dipped at E={e_field} V/nm: "
                        f"sigma({t1} K)={v1!r} > sigma({t2} K)={v2!r}"
                    )
