"""Command-line interface (``vsem-sim``) for VSEM_EB_SS.

Provides five subcommands:
- ``info``         — Show package version, compute backend (CPU/CUDA/CUDASIM/CuPy), materials, presets.
- ``run``          — Run the CMSSW-inspired 5-stage SEM/EBI simulation pipeline from CLI flags or YAML/JSON config.
- ``redigitize``   — Fast decoupled ``DIGI -> RECO`` re-digitization on saved ``.root``/``.h5``/``.parquet`` hits.
- ``export-mesh``  — Export parametric 3D semiconductor/chamber geometries to ``.stl``/``.obj``/``.glb``/``.vtp``/``.html``.
- ``export-image`` — Export reconstructed 2D micrographs to lossless 16-bit TIFF, 8/16-bit PNG, or annotated figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from vsem_eb_ss import SCHEMA_VERSION, __version__, get_backend_info
from vsem_eb_ss.acc.controller import ACCConfig, ACCController, ACCMode
from vsem_eb_ss.beam.scanner import make_scan_config
from vsem_eb_ss.charging.poisson import Grid3D
from vsem_eb_ss.charging.voltage_contrast import ChargingSolver
from vsem_eb_ss.core.schema import ScanPattern, SEMImage
from vsem_eb_ss.detectors.bse_ssd import BSESSDConfig, SegmentedBSEDetector
from vsem_eb_ss.detectors.etd import ETDConfig, EverhartThornleyDetector
from vsem_eb_ss.detectors.inlens import InLensConfig, InLensDetector
from vsem_eb_ss.geometry.semiconductor import (
    ChamberBuilder,
    ContactHole,
    DefectParticle,
    FinFET,
    MetalLine,
    SEMVisionG10ChamberBuilder,
    Trench,
    Via,
    WaferStack,
)
from vsem_eb_ss.geometry.volume import GeoManager
from vsem_eb_ss.materials.library import CANONICAL_MATERIALS
from vsem_eb_ss.pipeline.io import (
    SimResult,
    load_hdf5,
    load_parquet,
    load_root,
    save_hdf5,
    save_parquet,
    save_root,
)
from vsem_eb_ss.pipeline.runner import DetectorSpec, PipelineConfig, SimulationPipeline
from vsem_eb_ss.viz.exporters import (
    SUPPORTED_EXPORT_FORMATS,
    export_geometry_per_volume,
    export_scene,
)
from vsem_eb_ss.viz.g10e_viewer import build_g10e_viewer_html
from vsem_eb_ss.viz.image2d import (
    plot_multichannel_sem,
    plot_sem_image,
    save_figure,
    save_png,
    save_tiff16,
)
from vsem_eb_ss.viz.scene3d import build_scene3d, render_scene_html

GEOMETRY_PRESETS: tuple[str, ...] = (
    "wafer",
    "trench",
    "via",
    "contact_hole",
    "finfet",
    "metal_line",
    "defect_particle",
)

DETECTOR_TYPES: tuple[str, ...] = ("etd", "inlens", "bse_ssd")

_SUPPORTED_DATA_FORMATS: tuple[str, ...] = (".root", ".h5", ".hdf5", ".parquet")
_SUPPORTED_IMAGE_FORMATS: tuple[str, ...] = (".tif", ".tiff", ".png", ".pdf", ".svg")


class _CLIError(Exception):
    """Expected CLI validation, configuration, or I/O error with clean exit code."""

    def __init__(self, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)


def _validate_positive(name: str, value: float) -> float:
    v = float(value)
    if not np.isfinite(v) or v <= 0.0:
        raise _CLIError(f"{name} must be finite and positive, got {value!r}")
    return v


def _validate_non_negative(name: str, value: float) -> float:
    v = float(value)
    if not np.isfinite(v) or v < 0.0:
        raise _CLIError(f"{name} must be finite and non-negative, got {value!r}")
    return v


def _validate_finite(name: str, value: float) -> float:
    v = float(value)
    if not np.isfinite(v):
        raise _CLIError(f"{name} must be finite, got {value!r}")
    return v


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, Mapping):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _validate_positive_int(name: str, value: int) -> int:
    iv = int(value)
    if iv < 1:
        raise _CLIError(f"{name} must be >= 1, got {value!r}")
    return iv


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON or YAML CLI configuration file."""
    p = Path(path)
    if not p.exists():
        raise _CLIError(f"Configuration file not found: {p}")
    if not p.is_file():
        raise _CLIError(f"Configuration path is not a file: {p}")

    ext = p.suffix.lower()
    raw_text = p.read_text(encoding="utf-8")
    try:
        if ext == ".json":
            data = json.loads(raw_text)
        elif ext in (".yaml", ".yml"):
            data = yaml.safe_load(raw_text)
        else:
            raise _CLIError(
                f"Unsupported config file extension {ext!r}; expected '.yaml', '.yml', or '.json'"
            )
    except _CLIError:
        raise
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise _CLIError(f"Failed to parse config file {p}: {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise _CLIError(f"Configuration root in {p} must be a mapping/object, got {type(data).__name__}")
    return dict(data)


def _instantiate_specimen(preset: str, params: Mapping[str, Any] | None = None) -> Any:
    key = preset.strip().lower().replace("-", "_")
    kwargs = dict(params or {})
    try:
        if key in ("wafer", "quickstart"):
            if "layers" not in kwargs:
                kwargs["layers"] = [("Oxide", "SiO2", 50.0), ("Substrate", "Si", 300.0)]
            else:
                kwargs["layers"] = [tuple(layer) for layer in kwargs["layers"]]
            return WaferStack(**kwargs)
        if key == "trench":
            return Trench(**kwargs)
        if key == "via":
            return Via(**kwargs)
        if key == "contact_hole":
            return ContactHole(**kwargs)
        if key == "finfet":
            return FinFET(**kwargs)
        if key == "metal_line":
            return MetalLine(**kwargs)
        if key == "defect_particle":
            return DefectParticle(**kwargs)
    except (TypeError, ValueError) as exc:
        raise _CLIError(f"Invalid parameters for geometry preset {preset!r}: {exc}") from exc

    raise _CLIError(
        f"Unknown geometry preset {preset!r}; expected one of {', '.join(GEOMETRY_PRESETS)}"
    )


def _wrap_with_compact_chamber(
    specimen: Any,
    chamber_cfg: Mapping[str, Any] | None = None,
    *,
    chamber_model: str = "compact",
) -> GeoManager:
    """Wrap a specimen macro in a compact or SEMVision G10e zero-overlap physical chamber."""
    wafer_bot_z = float(specimen.bottom_z_nm)
    # Infer generous specimen horizontal half-extent so stage & chamber never clip specimen
    half_xy = 300.0
    for attr in ("width_x_nm", "width_y_nm", "wafer_width_nm", "wafer_width_x_nm", "wafer_width_y_nm"):
        val = getattr(specimen, attr, None)
        if val is not None:
            half_xy = max(half_xy, 0.5 * float(val))

    stage_r = max(1000.0, half_xy * 1.4 + 200.0)
    chamber_r = max(3000.0, stage_r + 1500.0)
    stage_t = 200.0
    defaults: dict[str, Any] = {
        "working_distance_nm": 1200.0,
        "chamber_radius_nm": chamber_r,
        "wall_thickness_nm": 200.0,
        "chamber_bottom_z_nm": min(-1200.0, wafer_bot_z - stage_t - 400.0),
        "chamber_top_z_nm": 2600.0,
        "stage_radius_nm": stage_r,
        "stage_thickness_nm": stage_t,
        "wafer_bottom_z_nm": wafer_bot_z,
        "pole_piece_inner_radius_nm": 250.0,
        "pole_piece_outer_radius_nm": 900.0,
        "pole_piece_height_nm": 400.0,
    }
    if chamber_cfg:
        defaults.update(dict(chamber_cfg))
    model_key = str(chamber_model).strip().lower()
    if model_key not in ("compact", "g10", "g10e"):
        raise _CLIError(f"Unsupported chamber model {chamber_model!r}; expected 'compact' or 'g10e'")
    try:
        if model_key in ("g10", "g10e"):
            chamber_g10 = SEMVisionG10ChamberBuilder(**defaults)
            return chamber_g10.build(specimen=specimen)
        chamber = ChamberBuilder(**defaults)
        return chamber.build(specimen=specimen)
    except (TypeError, ValueError) as exc:
        raise _CLIError(f"Failed to construct chamber geometry: {exc}") from exc


def build_geometry_from_spec(
    preset: str = "trench",
    *,
    with_chamber: bool = True,
    chamber_model: str = "compact",
    params: Mapping[str, Any] | None = None,
    chamber_params: Mapping[str, Any] | None = None,
) -> tuple[GeoManager, Any]:
    """Build a ``(GeoManager, specimen_macro)`` pair from a preset name and optional params."""
    specimen = _instantiate_specimen(preset, params)
    if with_chamber:
        return _wrap_with_compact_chamber(
            specimen, chamber_params, chamber_model=chamber_model
        ), specimen
    return specimen.build(), specimen


def _parse_detector_list(
    raw_specs: Sequence[Any] | str | None,
    *,
    etd_grid_bias_V: float | None = None,
    etd_bandwidth_MHz: float | None = None,
    inlens_retarding_V: float | None = None,
    default_bse_low_angle: int = 0,
) -> list[DetectorSpec]:
    if raw_specs is None:
        items: list[Any] = ["etd", "inlens", "bse_ssd"]
    elif isinstance(raw_specs, str):
        items = [tok.strip() for tok in raw_specs.split(",") if tok.strip()]
    else:
        items = list(raw_specs)

    if not items:
        raise _CLIError("At least one detector must be specified")

    detectors: list[DetectorSpec] = []
    for item in items:
        if isinstance(item, str):
            det_type = item.strip().lower().replace("-", "_")
            cfg_kwargs: dict[str, Any] = {}
        elif isinstance(item, Mapping):
            det_type = str(item.get("type", "")).strip().lower().replace("-", "_")
            cfg_kwargs = {k: v for k, v in item.items() if k != "type"}
        else:
            raise _CLIError(f"Invalid detector specification entry: {item!r}")

        if det_type in ("etd", "everhart_thornley"):
            if etd_grid_bias_V is not None:
                cfg_kwargs["grid_bias_V"] = _validate_finite("etd_grid_bias_V", etd_grid_bias_V)
            if etd_bandwidth_MHz is not None:
                cfg_kwargs["bandwidth_MHz"] = _validate_non_negative(
                    "etd_bandwidth_MHz", etd_bandwidth_MHz
                )
            try:
                detectors.append(EverhartThornleyDetector(ETDConfig(**cfg_kwargs)))
            except (TypeError, ValueError) as exc:
                raise _CLIError(f"Invalid ETD configuration: {exc}") from exc
        elif det_type in ("inlens", "in_lens", "ttl"):
            if inlens_retarding_V is not None:
                cfg_kwargs["retarding_grid_V"] = float(inlens_retarding_V)
            try:
                detectors.append(InLensDetector(InLensConfig(**cfg_kwargs)))
            except (TypeError, ValueError) as exc:
                raise _CLIError(f"Invalid InLens configuration: {exc}") from exc
        elif det_type in ("bse_ssd", "bse", "ssd"):
            if default_bse_low_angle > 0:
                cfg_kwargs.setdefault("n_low_angle", int(default_bse_low_angle))
            try:
                detectors.append(SegmentedBSEDetector(BSESSDConfig(**cfg_kwargs)))
            except (TypeError, ValueError) as exc:
                raise _CLIError(f"Invalid BSE_SSD configuration: {exc}") from exc
        else:
            raise _CLIError(
                f"Unknown detector type {det_type!r}; expected one of {', '.join(DETECTOR_TYPES)}"
            )

    return detectors


def _load_data_file(path: str | Path) -> tuple[SimResult, SEMImage | None]:
    p = Path(path)
    if not p.exists():
        raise _CLIError(f"Input data file not found: {p}")
    ext = p.suffix.lower()
    try:
        if ext == ".root":
            return load_root(p)
        if ext in (".h5", ".hdf5"):
            return load_hdf5(p)
        if ext == ".parquet":
            return load_parquet(p)
    except Exception as exc:
        raise _CLIError(f"Failed to read {p}: {exc}") from exc
    raise _CLIError(
        f"Unsupported data file extension {ext!r}; expected one of {_SUPPORTED_DATA_FORMATS}"
    )


def _save_data_file(
    path: str | Path,
    *,
    sim_result: SimResult | None = None,
    sem_image: SEMImage | None = None,
) -> Path:
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext == ".root":
            return save_root(p, sim_result=sim_result, sem_image=sem_image)
        if ext in (".h5", ".hdf5"):
            return save_hdf5(p, sim_result=sim_result, sem_image=sem_image)
        if ext == ".parquet":
            return save_parquet(p, sim_result=sim_result, sem_image=sem_image)
    except Exception as exc:
        raise _CLIError(f"Failed to write {p}: {exc}") from exc
    raise _CLIError(
        f"Unsupported output data extension {ext!r}; expected one of {_SUPPORTED_DATA_FORMATS}"
    )


def _parse_scan_pattern(raw: str | ScanPattern) -> ScanPattern:
    if isinstance(raw, ScanPattern):
        return raw
    try:
        return ScanPattern(str(raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(p.value for p in ScanPattern)
        raise _CLIError(f"Invalid scan pattern {raw!r}; expected one of {valid}") from exc


def _build_charging_solver(
    manager: GeoManager,
    specimen: Any,
    *,
    with_chamber: bool,
    spacing_nm: float,
) -> ChargingSolver:
    spacing = _validate_positive("charging_spacing", spacing_nm)
    if not with_chamber:
        return ChargingSolver.from_geometry(manager, spacing_nm=spacing)

    # Focus grid on specimen neighborhood so 3D Poisson stays fast inside a full chamber
    half_xy = 120.0
    for attr in ("width_x_nm", "width_y_nm", "wafer_width_nm", "wafer_width_x_nm", "wafer_width_y_nm"):
        val = getattr(specimen, attr, None)
        if val is not None:
            half_xy = min(200.0, max(half_xy, 0.5 * float(val)))
    z_bot = max(float(specimen.bottom_z_nm), -200.0)
    z_top = 80.0
    nx = max(4, int(round((2.0 * half_xy) / spacing)))
    ny = max(4, int(round((2.0 * half_xy) / spacing)))
    nz = max(4, int(round((z_top - z_bot) / spacing)))
    grid = Grid3D(
        origin_nm=(-half_xy, -half_xy, z_bot),
        spacing_nm=(spacing, spacing, spacing),
        shape=(nx, ny, nz),
    )
    return ChargingSolver.from_geometry(manager, grid=grid)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_info(args: argparse.Namespace) -> int:
    binfo = get_backend_info("auto")
    payload = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "backend": asdict(binfo),
        "materials": list(CANONICAL_MATERIALS),
        "geometry_presets": list(GEOMETRY_PRESETS),
        "scan_patterns": [p.value for p in ScanPattern],
        "detectors": list(DETECTOR_TYPES),
        "export_formats": list(SUPPORTED_EXPORT_FORMATS),
        "data_formats": list(_SUPPORTED_DATA_FORMATS),
        "image_formats": list(_SUPPORTED_IMAGE_FORMATS),
    }
    if args.json:
        print(json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False))
    else:
        print(f"VSEM_EB_SS v{__version__} (schema {SCHEMA_VERSION})")
        print(
            f"Backend: {binfo.active_backend} "
            f"(CUDA={binfo.cuda_available}, CUDASIM={binfo.cudasim_enabled}, "
            f"CuPy={binfo.cupy_available}, Numba={binfo.numba_version}, CPUs={binfo.cpu_count})"
        )
        if binfo.device_name:
            print(f"GPU Device: {binfo.device_name}")
        print(f"Materials ({len(CANONICAL_MATERIALS)}): {', '.join(CANONICAL_MATERIALS)}")
        print(f"Geometry Presets: {', '.join(GEOMETRY_PRESETS)}")
        print(f"Detectors: {', '.join(DETECTOR_TYPES)}")
        print(f"Scan Patterns: {', '.join(p.value for p in ScanPattern)}")
        print(f"3D Export Formats: {', '.join(SUPPORTED_EXPORT_FORMATS)}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.dwell is not None and args.scan_rate is not None:
        raise _CLIError("Specify only one of --dwell or --scan-rate, not both")

    cfg = load_config_file(args.config) if args.config else {}
    geo_cfg = dict(cfg.get("geometry") or {})
    beam_cfg = dict(cfg.get("beam") or {})
    scan_cfg = dict(cfg.get("scan") or {})
    charging_cfg = dict(cfg.get("charging") or {})
    acc_cfg = dict(cfg.get("acc") or {})
    transport_cfg = dict(cfg.get("transport") or {})

    preset = (
        args.geometry
        if args.geometry is not None
        else (
            args.preset
            if getattr(args, "preset", None) is not None
            else str(geo_cfg.get("preset", "trench"))
        )
    )
    if args.with_chamber is not None:
        with_chamber = bool(args.with_chamber)
    else:
        with_chamber = bool(geo_cfg.get("with_chamber", True))

    nx = _validate_positive_int("nx", args.nx if args.nx is not None else scan_cfg.get("nx", 8))
    ny = _validate_positive_int("ny", args.ny if args.ny is not None else scan_cfg.get("ny", 8))
    pixel_size_nm = _validate_positive(
        "pixel_size_nm",
        args.pixel_size if args.pixel_size is not None else scan_cfg.get("pixel_size_nm", 5.0),
    )
    beam_current_pA = _validate_positive(
        "beam_current_pA",
        args.current if args.current is not None else scan_cfg.get("beam_current_pA", 100.0),
    )
    n_frames = _validate_positive_int(
        "frames", args.frames if args.frames is not None else scan_cfg.get("n_frames", 1)
    )
    pattern = _parse_scan_pattern(
        args.pattern if args.pattern is not None else scan_cfg.get("pattern", "raster")
    )
    seed = int(args.seed if args.seed is not None else scan_cfg.get("seed", 42))

    dwell_arg = args.dwell
    rate_arg = args.scan_rate
    if dwell_arg is None and rate_arg is None:
        if "scan_rate_MHz" in scan_cfg and "dwell_time_ns" not in scan_cfg:
            rate_arg = float(scan_cfg["scan_rate_MHz"])
        else:
            dwell_arg = float(scan_cfg.get("dwell_time_ns", 20.0))

    if dwell_arg is not None:
        dwell_arg = _validate_positive("dwell_time_ns", dwell_arg)
    if rate_arg is not None:
        rate_arg = _validate_positive("scan_rate_MHz", rate_arg)

    origin_raw = scan_cfg.get("origin_nm")
    if origin_raw is not None:
        origin_nm = (float(origin_raw[0]), float(origin_raw[1]))
    else:
        origin_nm = (-0.5 * nx * pixel_size_nm, -0.5 * ny * pixel_size_nm)

    energy_eV = _validate_positive(
        "energy_eV", args.energy if args.energy is not None else beam_cfg.get("energy_eV", 2000.0)
    )
    beam_z_nm = _validate_finite(
        "beam_z_nm", args.beam_z if args.beam_z is not None else beam_cfg.get("z_start_nm", 200.0)
    )
    temperature_K = _validate_positive(
        "temperature_K",
        args.temperature if args.temperature is not None else beam_cfg.get("temperature_K", 300.0),
    )
    backend = str(args.backend if args.backend is not None else transport_cfg.get("backend", "auto"))
    if backend not in ("auto", "cpu", "cuda", "cudasim"):
        raise _CLIError(f"Unsupported backend {backend!r}; expected 'auto', 'cpu', 'cuda', or 'cudasim'")

    chamber_model = str(
        getattr(args, "chamber_model", None) or geo_cfg.get("chamber_model", "compact")
    ).strip().lower()

    export_g10e_html = getattr(args, "export_g10e_html", None)
    record_trajectories = bool(
        args.record_trajectories
        or transport_cfg.get("record_trajectories", False)
        or args.export_html is not None
        or export_g10e_html is not None
    )

    det_source = args.detectors if args.detectors is not None else cfg.get("detectors")
    default_low = 2 if (with_chamber and chamber_model in ("g10", "g10e")) else 0
    detectors = _parse_detector_list(det_source, default_bse_low_angle=default_low)

    scan_config = make_scan_config(
        nx=nx,
        ny=ny,
        pixel_size_nm=pixel_size_nm,
        dwell_time_ns=dwell_arg,
        scan_rate_MHz=rate_arg,
        beam_current_pA=beam_current_pA,
        pattern=pattern,
        n_frames=n_frames,
        origin_nm=origin_nm,
        seed=seed,
    )

    mgr, specimen = build_geometry_from_spec(
        preset,
        with_chamber=with_chamber,
        chamber_model=chamber_model,
        params=geo_cfg.get("params"),
        chamber_params=geo_cfg.get("chamber"),
    )

    charging_enabled = bool(args.charging or charging_cfg.get("enabled", False))
    charging_solver: ChargingSolver | None = None
    if charging_enabled:
        spacing = float(
            args.charging_spacing
            if args.charging_spacing is not None
            else charging_cfg.get("spacing_nm", 40.0)
        )
        charging_solver = _build_charging_solver(
            mgr, specimen, with_chamber=with_chamber, spacing_nm=spacing
        )

    acc_mode_str = str(args.acc if args.acc is not None else acc_cfg.get("mode", "off")).strip().lower()
    try:
        acc_mode = ACCMode(acc_mode_str)
    except ValueError as exc:
        valid = ", ".join(m.value for m in ACCMode)
        raise _CLIError(f"Invalid ACC mode {acc_mode_str!r}; expected one of {valid}") from exc

    acc_controller: ACCController | None = None
    if acc_mode != ACCMode.OFF:
        acc_kwargs = {k: v for k, v in acc_cfg.items() if k != "mode"}
        acc_controller = ACCController(ACCConfig(mode=acc_mode, **acc_kwargs))

    pipe_cfg = PipelineConfig(
        scan_config=scan_config,
        detectors=detectors,
        beam_energy_eV=energy_eV,
        beam_z_nm=beam_z_nm,
        temperature_K=temperature_K,
        record_trajectories=record_trajectories,
        backend=backend,
        seed=seed,
        metadata={
            "geometry_preset": preset,
            "with_chamber": with_chamber,
            "chamber_model": chamber_model,
        },
    )

    pipeline = SimulationPipeline(
        geometry=mgr,
        charging_solver=charging_solver,
        acc_controller=acc_controller,
    )
    output = pipeline.run_all(pipe_cfg)

    saved_files: dict[str, str] = {}
    out_dir_arg = getattr(args, "output_dir", None)
    output_file = args.output
    export_png_file = args.export_png
    if out_dir_arg:
        out_dir = Path(out_dir_arg)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not output_file:
            output_file = str(out_dir / "sim_out.root")
        if not export_png_file:
            export_png_file = str(out_dir / "micrograph.png")

    if output_file:
        p_out = _save_data_file(
            output_file,
            sim_result=output.sim_result,
            sem_image=output.sem_image,
        )
        saved_files["data"] = str(p_out)

    if args.export_tiff:
        p_tif = save_tiff16(output.sem_image, args.export_tiff)
        saved_files["tiff"] = str(p_tif)

    if export_png_file:
        p_png = save_png(output.sem_image, export_png_file, bit_depth=16)
        saved_files["png"] = str(p_png)

    if args.export_html:
        fig = build_scene3d(
            mgr,
            tracks=output.sim_result.tracks if record_trajectories else None,
            field_source=charging_solver,
            title=f"VSEM_EB_SS — {preset}",
        )
        p_html = render_scene_html(fig, args.export_html)
        saved_files["html"] = str(p_html)

    if export_g10e_html:
        p_g10e = build_g10e_viewer_html(
            export_g10e_html,
            geometry=mgr,
            tracks=output.sim_result.tracks if record_trajectories else None,
            beam_events=output.beam_events if record_trajectories else None,
            vertices=output.sim_result.vertices if record_trajectories else None,
            detector_hits=output.detector_hits if record_trajectories else None,
            sem_image=output.sem_image,
            field_source=charging_solver,
            case_title=f"{preset} ({energy_eV:.0f} eV)",
            recipe={
                "energy_label": f"{energy_eV / 1000.0:.2f} kV" if energy_eV >= 1000.0 else f"{energy_eV:.0f} V",
                "current_pA": round(float(beam_current_pA), 1),
                "data_rate_MHz": round(1000.0 / float(scan_config.dwell_time_ns), 1),
                "frames": int(n_frames),
                "acc_mode": acc_mode.value.upper(),
            },
            default_tab="interact",
        )
        saved_files["g10e_html"] = str(p_g10e)

    summary = {
        "geometry": preset,
        "with_chamber": with_chamber,
        "chamber_model": chamber_model,
        "backend": output.sim_result.metadata.get("active_backend", backend),
        "n_events": len(output.beam_events),
        "n_tracks": len(output.sim_result.tracks),
        "n_vertices": len(output.sim_result.vertices),
        "n_detector_hits": len(output.detector_hits),
        "channels": list(output.sem_image.channels.keys()),
        "snr_by_channel": {k: float(v) for k, v in output.sem_image.snr_by_channel.items()},
        "dqe_by_channel": {k: float(v) for k, v in output.sem_image.dqe_by_channel.items()},
        "stage_timings_s": {k: round(float(v), 4) for k, v in output.stage_timings_s.items()},
        "saved_files": saved_files,
    }

    if args.json:
        print(json.dumps(_sanitize_json(summary), indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"Run complete: geometry={preset}, backend={summary['backend']}, "
            f"events={summary['n_events']}, tracks={summary['n_tracks']}, "
            f"hits={summary['n_detector_hits']}"
        )
        print(f"Channels: {', '.join(summary['channels'])}")
        for kind, fpath in saved_files.items():
            print(f"Saved {kind}: {fpath}")
    return 0


def _cmd_redigitize(args: argparse.Namespace) -> int:
    if args.dwell is not None and args.scan_rate is not None:
        raise _CLIError("Specify only one of --dwell or --scan-rate, not both")

    cfg = load_config_file(args.config) if args.config else {}
    scan_cfg_dict = dict(cfg.get("scan") or {})

    sim_result, prev_img = _load_data_file(args.hits)

    # Infer ScanConfig defaults from saved SEMImage or detector hit coordinates
    inferred_nx = 1
    inferred_ny = 1
    inferred_px = 5.0
    inferred_dwell = 20.0
    inferred_current = 100.0
    inferred_frames = 1
    inferred_pattern = "raster"

    if prev_img is not None and prev_img.channels:
        first_arr = next(iter(prev_img.channels.values()))
        inferred_ny, inferred_nx = int(first_arr.shape[0]), int(first_arr.shape[1])
        inferred_px = float(prev_img.pixel_size_nm)
        inferred_dwell = float(prev_img.dwell_time_ns)
        inferred_frames = int(prev_img.frame_count)
        inferred_current = float(prev_img.metadata.get("beam_current_pA", 100.0))
        inferred_pattern = str(prev_img.metadata.get("scan_pattern", "raster"))
    elif sim_result.detector_hits:
        inferred_nx = max(int(h.pixel_ix) for h in sim_result.detector_hits) + 1
        inferred_ny = max(int(h.pixel_iy) for h in sim_result.detector_hits) + 1

    nx = _validate_positive_int("nx", args.nx if args.nx is not None else scan_cfg_dict.get("nx", inferred_nx))
    ny = _validate_positive_int("ny", args.ny if args.ny is not None else scan_cfg_dict.get("ny", inferred_ny))
    pixel_size_nm = _validate_positive(
        "pixel_size_nm",
        args.pixel_size if args.pixel_size is not None else scan_cfg_dict.get("pixel_size_nm", inferred_px),
    )
    beam_current_pA = _validate_positive(
        "beam_current_pA",
        args.current if args.current is not None else scan_cfg_dict.get("beam_current_pA", inferred_current),
    )
    n_frames = _validate_positive_int(
        "frames", args.frames if args.frames is not None else scan_cfg_dict.get("n_frames", inferred_frames)
    )
    pattern = _parse_scan_pattern(
        args.pattern if args.pattern is not None else scan_cfg_dict.get("pattern", inferred_pattern)
    )
    seed = int(args.seed if args.seed is not None else scan_cfg_dict.get("seed", 42))

    dwell_arg = args.dwell
    rate_arg = args.scan_rate
    if dwell_arg is None and rate_arg is None:
        if "scan_rate_MHz" in scan_cfg_dict and "dwell_time_ns" not in scan_cfg_dict:
            rate_arg = float(scan_cfg_dict["scan_rate_MHz"])
        else:
            dwell_arg = float(scan_cfg_dict.get("dwell_time_ns", inferred_dwell))
    if dwell_arg is not None:
        dwell_arg = _validate_positive("dwell_time_ns", dwell_arg)
    if rate_arg is not None:
        rate_arg = _validate_positive("scan_rate_MHz", rate_arg)

    scan_config = make_scan_config(
        nx=nx,
        ny=ny,
        pixel_size_nm=pixel_size_nm,
        dwell_time_ns=dwell_arg,
        scan_rate_MHz=rate_arg,
        beam_current_pA=beam_current_pA,
        pattern=pattern,
        n_frames=n_frames,
        seed=seed,
    )

    det_source = args.detectors if args.detectors is not None else cfg.get("detectors")
    detectors = _parse_detector_list(
        det_source,
        etd_grid_bias_V=args.etd_grid_bias,
        etd_bandwidth_MHz=args.etd_bandwidth,
        inlens_retarding_V=args.inlens_retarding,
    )

    pipeline = SimulationPipeline()
    sem_image = pipeline.redigitize(
        args.hits,
        detectors,
        scan_config,
        seed=seed,
    )

    saved_files: dict[str, str] = {}
    if args.output:
        p_out = _save_data_file(args.output, sim_result=sim_result, sem_image=sem_image)
        saved_files["data"] = str(p_out)
    if args.export_tiff:
        saved_files["tiff"] = str(save_tiff16(sem_image, args.export_tiff))
    if args.export_png:
        saved_files["png"] = str(save_png(sem_image, args.export_png, bit_depth=16))

    summary = {
        "hits_source": str(args.hits),
        "n_hits": len(sim_result.detector_hits),
        "shape_xy": [nx, ny],
        "channels": list(sem_image.channels.keys()),
        "snr_by_channel": {k: float(v) for k, v in sem_image.snr_by_channel.items()},
        "dqe_by_channel": {k: float(v) for k, v in sem_image.dqe_by_channel.items()},
        "saved_files": saved_files,
    }
    if args.json:
        print(json.dumps(_sanitize_json(summary), indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"Redigitize complete: hits={summary['n_hits']}, "
            f"channels={', '.join(summary['channels'])}"
        )
        for kind, fpath in saved_files.items():
            print(f"Saved {kind}: {fpath}")
    return 0


def _cmd_export_mesh(args: argparse.Namespace) -> int:
    if not args.output and not args.per_volume_dir:
        raise _CLIError("Specify --output <file> and/or --per-volume-dir <dir>")

    cfg = load_config_file(args.config) if args.config else {}
    geo_cfg = dict(cfg.get("geometry") or {})
    preset = args.geometry if args.geometry is not None else str(geo_cfg.get("preset", "finfet"))
    if args.with_chamber is not None:
        with_chamber = bool(args.with_chamber)
    else:
        with_chamber = bool(geo_cfg.get("with_chamber", False))

    chamber_model = str(
        getattr(args, "chamber_model", None) or geo_cfg.get("chamber_model", "compact")
    ).strip().lower()
    resolution = _validate_positive_int("resolution", args.resolution)
    mgr, _specimen = build_geometry_from_spec(
        preset,
        with_chamber=with_chamber,
        chamber_model=chamber_model,
        params=geo_cfg.get("params"),
        chamber_params=geo_cfg.get("chamber"),
    )

    exported: dict[str, Any] = {
        "geometry": preset,
        "with_chamber": with_chamber,
        "chamber_model": chamber_model,
    }
    if args.output:
        out_path = Path(args.output)
        ext = out_path.suffix.lower()
        if ext not in SUPPORTED_EXPORT_FORMATS:
            raise _CLIError(
                f"Unsupported mesh export format {ext!r}; supported formats: {', '.join(SUPPORTED_EXPORT_FORMATS)}"
            )
        kwargs: dict[str, Any] = {
            "resolution": resolution,
            "include_vacuum": bool(args.include_vacuum),
        }
        if ext in (".obj", ".glb"):
            kwargs["merge"] = bool(args.merge)
        saved = export_scene(mgr, out_path, **kwargs)
        exported["output"] = str(saved)

    if args.per_volume_dir:
        per_vol = export_geometry_per_volume(
            mgr,
            args.per_volume_dir,
            fmt=args.per_volume_fmt,
            resolution=resolution,
            include_vacuum=bool(args.include_vacuum),
        )
        exported["per_volume"] = {k: str(v) for k, v in per_vol.items()}

    if args.json:
        print(json.dumps(_sanitize_json(exported), indent=2, sort_keys=True, allow_nan=False))
    else:
        if "output" in exported:
            print(f"Exported {preset} geometry to {exported['output']}")
        if "per_volume" in exported:
            print(
                f"Exported {len(exported['per_volume'])} volumes to {args.per_volume_dir}"
            )
    return 0


def _cmd_export_image(args: argparse.Namespace) -> int:
    _sim_result, sem_image = _load_data_file(args.input)
    if sem_image is None or not sem_image.channels:
        raise _CLIError(f"Input file {args.input} does not contain any reconstructed SEMImage channels")

    out_path = Path(args.output)
    ext = out_path.suffix.lower()
    if ext not in _SUPPORTED_IMAGE_FORMATS:
        raise _CLIError(
            f"Unsupported image format {ext!r}; supported formats: {', '.join(_SUPPORTED_IMAGE_FORMATS)}"
        )

    if args.channel is not None and args.channel not in sem_image.channels:
        raise _CLIError(
            f"Channel {args.channel!r} not found; available channels: {', '.join(sem_image.channels)}"
        )

    gamma = _validate_positive("gamma", args.gamma)
    dpi = _validate_positive_int("dpi", args.dpi)
    if not (0.0 <= args.low_pct < args.high_pct <= 100.0):
        raise _CLIError(
            f"Percentiles must satisfy 0 <= low_pct < high_pct <= 100, got ({args.low_pct}, {args.high_pct})"
        )

    if args.multichannel:
        fig = plot_multichannel_sem(
            sem_image,
            cmap=args.colormap or "gray",
            low_percentile=args.low_pct,
            high_percentile=args.high_pct,
            gamma=gamma,
        )
        saved = save_figure(fig, out_path, dpi=dpi)
    elif args.annotated or ext in (".pdf", ".svg"):
        fig = plot_sem_image(
            sem_image,
            channel=args.channel,
            cmap=args.colormap or "gray",
            low_percentile=args.low_pct,
            high_percentile=args.high_pct,
            gamma=gamma,
        )
        saved = save_figure(fig, out_path, dpi=dpi)
    elif ext in (".tif", ".tiff"):
        saved = save_tiff16(
            sem_image,
            out_path,
            channel=args.channel,
            low_percentile=args.low_pct,
            high_percentile=args.high_pct,
            gamma=gamma,
        )
    else:  # .png
        saved = save_png(
            sem_image,
            out_path,
            channel=args.channel,
            bit_depth=args.bit_depth,
            colormap=args.colormap,
            low_percentile=args.low_pct,
            high_percentile=args.high_pct,
            gamma=gamma,
        )

    summary = {
        "input": str(args.input),
        "output": str(saved),
        "channel": args.channel or next(iter(sem_image.channels)),
        "multichannel": bool(args.multichannel),
        "annotated": bool(args.annotated),
    }
    if args.json:
        print(json.dumps(_sanitize_json(summary), indent=2, sort_keys=True, allow_nan=False))
    else:
        print(f"Exported SEM image to {saved}")
    return 0


# ---------------------------------------------------------------------------
# Argument parser construction & main entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``vsem-sim`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="vsem-sim",
        description="VSEM_EB_SS: GPU-accelerated 3D SEM & E-Beam Inspection Simulator CLI",
    )
    parser.add_argument("--version", action="version", version=f"vsem-sim {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. info
    p_info = subparsers.add_parser("info", help="Display version, compute backend, and presets")
    p_info.add_argument("--json", action="store_true", help="Output structured JSON")
    p_info.set_defaults(handler=_cmd_info)

    # 2. run
    p_run = subparsers.add_parser("run", help="Run the 5-stage SEM/EBI simulation pipeline")
    p_run.add_argument("--config", type=str, default=None, help="YAML or JSON simulation config")
    p_run.add_argument("--geometry", type=str, default=None, help=f"Geometry preset ({', '.join(GEOMETRY_PRESETS)})")
    p_run.add_argument("--preset", type=str, default=None, help="Shorthand alias for --geometry (including 'quickstart')")
    chamber_grp = p_run.add_mutually_exclusive_group()
    chamber_grp.add_argument("--with-chamber", dest="with_chamber", action="store_true", default=None, help="Wrap specimen in physical chamber (default)")
    chamber_grp.add_argument("--no-chamber", dest="with_chamber", action="store_false", default=None, help="Simulate bare specimen without chamber")
    p_run.add_argument("--chamber-model", type=str, default=None, help="Chamber CAD model ('compact' or 'g10e')")
    p_run.add_argument("--nx", type=int, default=None, help="Scan width in pixels")
    p_run.add_argument("--ny", type=int, default=None, help="Scan height in pixels")
    p_run.add_argument("--pixel-size", type=float, default=None, help="Pixel size in nm (0.1–10+ nm/px)")
    p_run.add_argument("--dwell", type=float, default=None, help="Pixel dwell time in ns")
    p_run.add_argument("--scan-rate", type=float, default=None, help="Pixel scan rate in MHz")
    p_run.add_argument("--energy", type=float, default=None, help="Primary beam landing energy in eV")
    p_run.add_argument("--beam-z", type=float, default=None, help="Beam emission height in nm")
    p_run.add_argument("--current", type=float, default=None, help="Beam current in pA")
    p_run.add_argument("--pattern", type=str, default=None, help="Scan pattern (raster, serpentine, interlaced, ...)")
    p_run.add_argument("--frames", type=int, default=None, help="Number of scan frames")
    p_run.add_argument("--temperature", type=float, default=None, help="Specimen temperature in K")
    p_run.add_argument("--detectors", type=str, default=None, help="Comma-separated detectors (etd,inlens,bse_ssd)")
    p_run.add_argument("--charging", action="store_true", help="Enable coupled 3D dynamic charging solver")
    p_run.add_argument("--charging-spacing", type=float, default=None, help="Charging grid spacing in nm")
    p_run.add_argument("--acc", type=str, default=None, help="Auto Charge Control mode (off, flood_gun, interleaved_bias, pid, hybrid)")
    p_run.add_argument("--record-trajectories", action="store_true", help="Record full 3D particle trajectories")
    p_run.add_argument("--backend", type=str, default=None, help="Compute backend (auto, cpu, cuda, cudasim)")
    p_run.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    p_run.add_argument("--output", type=str, default=None, help="Save results (.root, .h5, .parquet)")
    p_run.add_argument("--output-dir", type=str, default=None, help="Directory where default sim_out.root and micrograph.png are written")
    p_run.add_argument("--export-tiff", type=str, default=None, help="Also export lossless 16-bit TIFF")
    p_run.add_argument("--export-png", type=str, default=None, help="Also export 16-bit PNG")
    p_run.add_argument("--export-html", type=str, default=None, help="Also export interactive 3D Plotly HTML")
    p_run.add_argument("--export-g10e-html", type=str, default=None, help="Also export standalone Three.js SEMVision G10e 3D Atlas + Live SEM Display HTML")
    p_run.add_argument("--json", action="store_true", help="Output structured JSON summary")
    p_run.set_defaults(handler=_cmd_run)

    # 3. redigitize
    p_redigi = subparsers.add_parser("redigitize", help="Fast decoupled DIGI -> RECO on saved hits")
    p_redigi.add_argument("--hits", type=str, required=True, help="Saved hits file (.root, .h5, .parquet)")
    p_redigi.add_argument("--config", type=str, default=None, help="Optional YAML/JSON config")
    p_redigi.add_argument("--output", type=str, default=None, help="Output file (.root, .h5, .parquet)")
    p_redigi.add_argument("--detectors", type=str, default=None, help="Comma-separated detectors (etd,inlens,bse_ssd)")
    p_redigi.add_argument("--etd-grid-bias", type=float, default=None, help="Override ETD grid bias in V")
    p_redigi.add_argument("--etd-bandwidth", type=float, default=None, help="Override ETD bandwidth in MHz")
    p_redigi.add_argument("--inlens-retarding", type=float, default=None, help="Override In-Lens retarding grid bias in V")
    p_redigi.add_argument("--nx", type=int, default=None, help="Override scan width in pixels")
    p_redigi.add_argument("--ny", type=int, default=None, help="Override scan height in pixels")
    p_redigi.add_argument("--pixel-size", type=float, default=None, help="Override pixel size in nm")
    p_redigi.add_argument("--dwell", type=float, default=None, help="Override dwell time in ns")
    p_redigi.add_argument("--scan-rate", type=float, default=None, help="Override scan rate in MHz")
    p_redigi.add_argument("--pattern", type=str, default=None, help="Override scan pattern")
    p_redigi.add_argument("--current", type=float, default=None, help="Override beam current in pA")
    p_redigi.add_argument("--frames", type=int, default=None, help="Override frame count")
    p_redigi.add_argument("--seed", type=int, default=None, help="RNG seed for detector noise")
    p_redigi.add_argument("--export-tiff", type=str, default=None, help="Also export lossless 16-bit TIFF")
    p_redigi.add_argument("--export-png", type=str, default=None, help="Also export 16-bit PNG")
    p_redigi.add_argument("--json", action="store_true", help="Output structured JSON summary")
    p_redigi.set_defaults(handler=_cmd_redigitize)

    # 4. export-mesh
    p_mesh = subparsers.add_parser("export-mesh", help="Export 3D semiconductor geometry to CAD/VTK/HTML")
    p_mesh.add_argument("--geometry", type=str, default=None, help=f"Geometry preset ({', '.join(GEOMETRY_PRESETS)})")
    p_mesh.add_argument("--config", type=str, default=None, help="Optional YAML/JSON geometry config")
    m_ch_grp = p_mesh.add_mutually_exclusive_group()
    m_ch_grp.add_argument("--with-chamber", dest="with_chamber", action="store_true", default=None, help="Include surrounding SEM chamber")
    m_ch_grp.add_argument("--no-chamber", dest="with_chamber", action="store_false", default=None, help="Export specimen only (default)")
    p_mesh.add_argument("--chamber-model", type=str, default=None, help="Chamber CAD model ('compact' or 'g10e')")
    p_mesh.add_argument("--output", type=str, default=None, help="Output file (.stl, .obj, .glb, .vtp, .html)")
    p_mesh.add_argument("--per-volume-dir", type=str, default=None, help="Export one mesh file per volume into directory")
    p_mesh.add_argument("--per-volume-fmt", type=str, default=".stl", help="Per-volume format (.stl, .obj, .glb, .vtp)")
    p_mesh.add_argument("--resolution", type=int, default=32, help="Tessellation resolution for curved shapes")
    p_mesh.add_argument("--include-vacuum", action="store_true", help="Include vacuum void volumes")
    p_mesh.add_argument("--merge", action="store_true", help="Merge all volumes into a single mesh for .obj/.glb")
    p_mesh.add_argument("--json", action="store_true", help="Output structured JSON summary")
    p_mesh.set_defaults(handler=_cmd_export_mesh)

    # 5. export-image
    p_img = subparsers.add_parser("export-image", help="Export calibrated 2D micrographs from saved outputs")
    p_img.add_argument("--input", type=str, required=True, help="Saved simulation file (.root, .h5, .parquet)")
    p_img.add_argument("--output", type=str, required=True, help="Output image (.tif, .tiff, .png, .pdf, .svg)")
    p_img.add_argument("--channel", type=str, default=None, help="Channel name (defaults to first channel)")
    p_img.add_argument("--bit-depth", type=int, choices=(8, 16), default=16, help="PNG bit depth (8 or 16)")
    p_img.add_argument("--colormap", type=str, default=None, help="Matplotlib LUT colormap name")
    p_img.add_argument("--annotated", action="store_true", help="Render calibrated figure with scale bar, metadata & histogram")
    p_img.add_argument("--multichannel", action="store_true", help="Render all channels in a calibrated multi-panel grid")
    p_img.add_argument("--low-pct", type=float, default=0.0, help="Lower percentile stretch")
    p_img.add_argument("--high-pct", type=float, default=100.0, help="Upper percentile stretch")
    p_img.add_argument("--gamma", type=float, default=1.0, help="Display gamma")
    p_img.add_argument("--dpi", type=int, default=150, help="DPI for annotated figures")
    p_img.add_argument("--json", action="store_true", help="Output structured JSON summary")
    p_img.set_defaults(handler=_cmd_export_image)

    return parser


_TOP_LEVEL_RUN_SHORTHAND_FLAGS = frozenset(
    {"--preset", "--output-dir", "--geometry", "--config"}
)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``vsem-sim``. Returns integer process exit code."""
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    if raw_argv and raw_argv[0].split("=", 1)[0] in _TOP_LEVEL_RUN_SHORTHAND_FLAGS:
        raw_argv = ["run", *raw_argv]
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return int(exc.code) if isinstance(exc.code, int) else 1

    try:
        return int(args.handler(args))
    except _CLIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive guard against uncaught tracebacks
        print(f"Error: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "DETECTOR_TYPES",
    "GEOMETRY_PRESETS",
    "build_geometry_from_spec",
    "build_parser",
    "load_config_file",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
