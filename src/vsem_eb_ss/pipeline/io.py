"""Pure-Python columnar I/O for VSEM_EB_SS (``.root``, ``.h5``, ``.parquet``).

Provides lossless round-trip persistence for :class:`SimResult` (tracks,
optional 3D trajectories, vertices, detector hits, metadata) and
:class:`SEMImage` (multi-channel 2D arrays, SNR, DQE, metadata) across:
- ROOT ``TTree`` via ``uproot`` (no PyROOT/C++ ROOT required)
- HDF5 via ``h5py``
- Apache Parquet via ``pyarrow``

All three backends share identical flat scalar column layouts and handle
0-row (empty) collections cleanly.
"""

from __future__ import annotations

import base64
import json
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import uproot

from vsem_eb_ss.core.schema import (
    SCHEMA_VERSION,
    DetectorSimHit,
    ParticleSpecies,
    ProcessType,
    SEMImage,
    SimTrack,
    SimVertex,
)


@dataclass
class SimResult:
    """Output container of the [2. SIM] + [3. HIT] stages."""

    tracks: list[SimTrack] = field(default_factory=list)
    vertices: list[SimVertex] = field(default_factory=list)
    detector_hits: list[DetectorSimHit] = field(default_factory=list)
    charging_state: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Flat columnar conversion helpers (shared across ROOT, HDF5, Parquet)
# ---------------------------------------------------------------------------


def _hits_to_columns(hits: list[DetectorSimHit]) -> dict[str, np.ndarray]:
    n = len(hits)
    cols: dict[str, np.ndarray] = {
        "hit_id": np.empty(n, dtype=np.int64),
        "event_id": np.empty(n, dtype=np.int64),
        "track_id": np.empty(n, dtype=np.int64),
        "detector_id": np.empty(n, dtype=np.int32),
        "segment_id": np.empty(n, dtype=np.int32),
        "entry_x_nm": np.empty(n, dtype=np.float64),
        "entry_y_nm": np.empty(n, dtype=np.float64),
        "entry_z_nm": np.empty(n, dtype=np.float64),
        "entry_dx": np.empty(n, dtype=np.float64),
        "entry_dy": np.empty(n, dtype=np.float64),
        "entry_dz": np.empty(n, dtype=np.float64),
        "entry_energy_eV": np.empty(n, dtype=np.float64),
        "deposited_energy_eV": np.empty(n, dtype=np.float64),
        "tof_ns": np.empty(n, dtype=np.float64),
        "pixel_ix": np.empty(n, dtype=np.int32),
        "pixel_iy": np.empty(n, dtype=np.int32),
        "species": np.empty(n, dtype=np.int32),
        "origin_volume_id": np.empty(n, dtype=np.int32),
    }
    for i, h in enumerate(hits):
        cols["hit_id"][i] = h.hit_id
        cols["event_id"][i] = h.event_id
        cols["track_id"][i] = h.track_id
        cols["detector_id"][i] = h.detector_id
        cols["segment_id"][i] = h.segment_id
        cols["entry_x_nm"][i] = h.entry_pos_nm[0]
        cols["entry_y_nm"][i] = h.entry_pos_nm[1]
        cols["entry_z_nm"][i] = h.entry_pos_nm[2]
        cols["entry_dx"][i] = h.entry_dir[0]
        cols["entry_dy"][i] = h.entry_dir[1]
        cols["entry_dz"][i] = h.entry_dir[2]
        cols["entry_energy_eV"][i] = h.entry_energy_eV
        cols["deposited_energy_eV"][i] = h.deposited_energy_eV
        cols["tof_ns"][i] = h.tof_ns
        cols["pixel_ix"][i] = h.pixel_ix
        cols["pixel_iy"][i] = h.pixel_iy
        cols["species"][i] = int(h.species)
        cols["origin_volume_id"][i] = h.origin_volume_id
    return cols


def _columns_to_hits(cols: dict[str, np.ndarray]) -> list[DetectorSimHit]:
    n = len(cols["hit_id"])
    hits: list[DetectorSimHit] = []
    for i in range(n):
        hits.append(
            DetectorSimHit(
                hit_id=int(cols["hit_id"][i]),
                event_id=int(cols["event_id"][i]),
                track_id=int(cols["track_id"][i]),
                detector_id=int(cols["detector_id"][i]),
                segment_id=int(cols["segment_id"][i]),
                entry_pos_nm=np.array(
                    [cols["entry_x_nm"][i], cols["entry_y_nm"][i], cols["entry_z_nm"][i]],
                    dtype=np.float64,
                ),
                entry_dir=np.array(
                    [cols["entry_dx"][i], cols["entry_dy"][i], cols["entry_dz"][i]],
                    dtype=np.float64,
                ),
                entry_energy_eV=float(cols["entry_energy_eV"][i]),
                deposited_energy_eV=float(cols["deposited_energy_eV"][i]),
                tof_ns=float(cols["tof_ns"][i]),
                pixel_ix=int(cols["pixel_ix"][i]),
                pixel_iy=int(cols["pixel_iy"][i]),
                species=ParticleSpecies(int(cols["species"][i])),
                origin_volume_id=int(cols["origin_volume_id"][i]),
            )
        )
    return hits


def _tracks_to_columns(
    tracks: list[SimTrack],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n = len(tracks)
    tcols: dict[str, np.ndarray] = {
        "track_id": np.empty(n, dtype=np.int64),
        "parent_track_id": np.empty(n, dtype=np.int64),
        "event_id": np.empty(n, dtype=np.int64),
        "generation": np.empty(n, dtype=np.int32),
        "species": np.empty(n, dtype=np.int32),
        "origin_volume_id": np.empty(n, dtype=np.int32),
        "initial_energy_eV": np.empty(n, dtype=np.float64),
        "exit_energy_eV": np.empty(n, dtype=np.float64),
        "path_length_nm": np.empty(n, dtype=np.float64),
        "flags": np.empty(n, dtype=np.int64),
        "traj_offset": np.empty(n, dtype=np.int64),
        "traj_length": np.empty(n, dtype=np.int64),
        "traj_has_energy": np.empty(n, dtype=np.int8),
        "traj_has_time": np.empty(n, dtype=np.int8),
    }

    traj_tid: list[np.ndarray] = []
    traj_x: list[np.ndarray] = []
    traj_y: list[np.ndarray] = []
    traj_z: list[np.ndarray] = []
    traj_e: list[np.ndarray] = []
    traj_t: list[np.ndarray] = []
    offset = 0

    for i, tr in enumerate(tracks):
        tcols["track_id"][i] = tr.track_id
        tcols["parent_track_id"][i] = tr.parent_track_id
        tcols["event_id"][i] = tr.event_id
        tcols["generation"][i] = tr.generation
        tcols["species"][i] = int(tr.species)
        tcols["origin_volume_id"][i] = tr.origin_volume_id
        tcols["initial_energy_eV"][i] = tr.initial_energy_eV
        tcols["exit_energy_eV"][i] = tr.exit_energy_eV
        tcols["path_length_nm"][i] = tr.path_length_nm
        tcols["flags"][i] = tr.flags

        if tr.traj_pos_nm is not None and len(tr.traj_pos_nm) > 0:
            m = len(tr.traj_pos_nm)
            tcols["traj_offset"][i] = offset
            tcols["traj_length"][i] = m
            has_e = tr.traj_energy_eV is not None and len(tr.traj_energy_eV) == m
            has_t = tr.traj_time_ns is not None and len(tr.traj_time_ns) == m
            tcols["traj_has_energy"][i] = 1 if has_e else 0
            tcols["traj_has_time"][i] = 1 if has_t else 0

            traj_tid.append(np.full(m, tr.track_id, dtype=np.int64))
            traj_x.append(tr.traj_pos_nm[:, 0].astype(np.float64, copy=False))
            traj_y.append(tr.traj_pos_nm[:, 1].astype(np.float64, copy=False))
            traj_z.append(tr.traj_pos_nm[:, 2].astype(np.float64, copy=False))
            traj_e.append(
                tr.traj_energy_eV.astype(np.float64, copy=False)
                if has_e and tr.traj_energy_eV is not None
                else np.full(m, np.nan, dtype=np.float64)
            )
            traj_t.append(
                tr.traj_time_ns.astype(np.float64, copy=False)
                if has_t and tr.traj_time_ns is not None
                else np.full(m, np.nan, dtype=np.float64)
            )
            offset += m
        else:
            tcols["traj_offset"][i] = -1
            tcols["traj_length"][i] = 0
            tcols["traj_has_energy"][i] = 0
            tcols["traj_has_time"][i] = 0

    if offset > 0:
        pcols = {
            "track_id": np.concatenate(traj_tid),
            "x_nm": np.concatenate(traj_x),
            "y_nm": np.concatenate(traj_y),
            "z_nm": np.concatenate(traj_z),
            "energy_eV": np.concatenate(traj_e),
            "time_ns": np.concatenate(traj_t),
        }
    else:
        pcols = {
            "track_id": np.empty(0, dtype=np.int64),
            "x_nm": np.empty(0, dtype=np.float64),
            "y_nm": np.empty(0, dtype=np.float64),
            "z_nm": np.empty(0, dtype=np.float64),
            "energy_eV": np.empty(0, dtype=np.float64),
            "time_ns": np.empty(0, dtype=np.float64),
        }
    return tcols, pcols


def _columns_to_tracks(
    tcols: dict[str, np.ndarray],
    pcols: dict[str, np.ndarray] | None,
) -> list[SimTrack]:
    n = len(tcols["track_id"])
    tracks: list[SimTrack] = []
    for i in range(n):
        off = int(tcols["traj_offset"][i])
        length = int(tcols["traj_length"][i])
        traj_pos: np.ndarray | None = None
        traj_e: np.ndarray | None = None
        traj_t: np.ndarray | None = None
        if pcols is not None and off >= 0 and length > 0:
            sl = slice(off, off + length)
            traj_pos = np.column_stack((pcols["x_nm"][sl], pcols["y_nm"][sl], pcols["z_nm"][sl]))
            if int(tcols["traj_has_energy"][i]) != 0:
                traj_e = np.asarray(pcols["energy_eV"][sl], dtype=np.float64).copy()
            if int(tcols["traj_has_time"][i]) != 0:
                traj_t = np.asarray(pcols["time_ns"][sl], dtype=np.float64).copy()

        tracks.append(
            SimTrack(
                track_id=int(tcols["track_id"][i]),
                parent_track_id=int(tcols["parent_track_id"][i]),
                event_id=int(tcols["event_id"][i]),
                generation=int(tcols["generation"][i]),
                species=ParticleSpecies(int(tcols["species"][i])),
                origin_volume_id=int(tcols["origin_volume_id"][i]),
                initial_energy_eV=float(tcols["initial_energy_eV"][i]),
                exit_energy_eV=float(tcols["exit_energy_eV"][i]),
                path_length_nm=float(tcols["path_length_nm"][i]),
                flags=int(tcols["flags"][i]),
                traj_pos_nm=traj_pos,
                traj_energy_eV=traj_e,
                traj_time_ns=traj_t,
            )
        )
    return tracks


def _vertices_to_columns(vertices: list[SimVertex]) -> dict[str, np.ndarray]:
    n = len(vertices)
    cols: dict[str, np.ndarray] = {
        "vertex_id": np.empty(n, dtype=np.int64),
        "track_id": np.empty(n, dtype=np.int64),
        "x_nm": np.empty(n, dtype=np.float64),
        "y_nm": np.empty(n, dtype=np.float64),
        "z_nm": np.empty(n, dtype=np.float64),
        "time_ns": np.empty(n, dtype=np.float64),
        "process_type": np.empty(n, dtype=np.int32),
        "volume_id": np.empty(n, dtype=np.int32),
        "energy_loss_eV": np.empty(n, dtype=np.float64),
    }
    for i, v in enumerate(vertices):
        cols["vertex_id"][i] = v.vertex_id
        cols["track_id"][i] = v.track_id
        cols["x_nm"][i] = v.pos_nm[0]
        cols["y_nm"][i] = v.pos_nm[1]
        cols["z_nm"][i] = v.pos_nm[2]
        cols["time_ns"][i] = v.time_ns
        cols["process_type"][i] = int(v.process_type)
        cols["volume_id"][i] = v.volume_id
        cols["energy_loss_eV"][i] = v.energy_loss_eV
    return cols


def _columns_to_vertices(cols: dict[str, np.ndarray]) -> list[SimVertex]:
    n = len(cols["vertex_id"])
    vertices: list[SimVertex] = []
    for i in range(n):
        vertices.append(
            SimVertex(
                vertex_id=int(cols["vertex_id"][i]),
                track_id=int(cols["track_id"][i]),
                pos_nm=np.array([cols["x_nm"][i], cols["y_nm"][i], cols["z_nm"][i]], dtype=np.float64),
                time_ns=float(cols["time_ns"][i]),
                process_type=ProcessType(int(cols["process_type"][i])),
                volume_id=int(cols["volume_id"][i]),
                energy_loss_eV=float(cols["energy_loss_eV"][i]),
            )
        )
    return vertices


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _encode_sem_image_meta(sem_image: SEMImage) -> dict[str, Any]:
    return {
        "pixel_size_nm": float(sem_image.pixel_size_nm),
        "dwell_time_ns": float(sem_image.dwell_time_ns),
        "scan_rate_MHz": float(sem_image.scan_rate_MHz),
        "frame_count": int(sem_image.frame_count),
        "snr_by_channel": {str(k): float(v) for k, v in sem_image.snr_by_channel.items()},
        "dqe_by_channel": {str(k): float(v) for k, v in sem_image.dqe_by_channel.items()},
        "channel_shapes": {str(k): list(np.asarray(v).shape) for k, v in sem_image.channels.items()},
        "metadata": sem_image.metadata,
    }


def _pack_array_b64(arr: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(arr)
    raw = zlib.compress(a.tobytes(), level=1)
    return {
        "dtype": str(a.dtype),
        "shape": list(a.shape),
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }


def _unpack_array_b64(blob: dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(blob["data_b64"].encode("ascii")))
    arr = np.frombuffer(raw, dtype=np.dtype(blob["dtype"]))
    return arr.reshape(tuple(blob["shape"])).copy()


def _pack_cols_b64(cols: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: _pack_array_b64(v) for k, v in cols.items()}


def _unpack_cols_b64(packed: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: _unpack_array_b64(v) for k, v in packed.items()}


# ---------------------------------------------------------------------------
# 1. ROOT (.root TTree via uproot)
# ---------------------------------------------------------------------------


def save_root(
    path: str | Path,
    sim_result: SimResult | None = None,
    sem_image: SEMImage | None = None,
) -> Path:
    """Save ``SimResult`` and/or ``SEMImage`` to a pure-Python ROOT ``TTree`` file."""
    if sim_result is None and sem_image is None:
        raise ValueError("At least one of sim_result or sem_image must be provided")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sim = sim_result if sim_result is not None else SimResult()

    hits_cols = _hits_to_columns(sim.detector_hits)
    tracks_cols, traj_cols = _tracks_to_columns(sim.tracks)
    verts_cols = _vertices_to_columns(sim.vertices)

    meta_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "sim_metadata": sim.metadata,
        "has_sem_image": sem_image is not None,
    }
    channel_tree_map: dict[str, str] = {}
    if sem_image is not None:
        meta_payload["sem_image"] = _encode_sem_image_meta(sem_image)
        for idx, ch_name in enumerate(sem_image.channels):
            channel_tree_map[ch_name] = f"sem_channel_{idx}"
        meta_payload["channel_tree_map"] = channel_tree_map

    meta_bytes = json.dumps(meta_payload, default=_json_default).encode("utf-8")

    with uproot.recreate(out_path) as root_file:
        root_file["detector_hits"] = hits_cols
        root_file["tracks"] = tracks_cols
        root_file["trajectories"] = traj_cols
        root_file["vertices"] = verts_cols
        root_file["vsem_metadata"] = {"payload": np.frombuffer(meta_bytes, dtype=np.uint8)}

        if sem_image is not None:
            for ch_name, tree_name in channel_tree_map.items():
                flat = np.asarray(sem_image.channels[ch_name], dtype=np.float64).ravel()
                root_file[tree_name] = {"values": flat}

    return out_path


def load_root(path: str | Path) -> tuple[SimResult, SEMImage | None]:
    """Load ``(SimResult, SEMImage | None)`` from a ROOT file written by :func:`save_root`."""
    in_path = Path(path)
    with uproot.open(in_path) as root_file:
        keys = {k.split(";")[0] for k in root_file.keys()}

        hits = (
            _columns_to_hits(root_file["detector_hits"].arrays(library="np"))
            if "detector_hits" in keys
            else []
        )
        tcols = root_file["tracks"].arrays(library="np") if "tracks" in keys else None
        pcols = root_file["trajectories"].arrays(library="np") if "trajectories" in keys else None
        tracks = _columns_to_tracks(tcols, pcols) if tcols is not None else []
        vertices = (
            _columns_to_vertices(root_file["vertices"].arrays(library="np"))
            if "vertices" in keys
            else []
        )

        meta_payload: dict[str, Any] = {}
        if "vsem_metadata" in keys:
            raw_bytes = root_file["vsem_metadata"]["payload"].array(library="np").tobytes()
            meta_payload = json.loads(raw_bytes.decode("utf-8"))

        sim_result = SimResult(
            tracks=tracks,
            vertices=vertices,
            detector_hits=hits,
            metadata=meta_payload.get("sim_metadata", {}),
        )

        sem_image: SEMImage | None = None
        if meta_payload.get("has_sem_image"):
            im_meta = meta_payload["sem_image"]
            ch_map = meta_payload.get("channel_tree_map", {})
            shapes = im_meta.get("channel_shapes", {})
            channels: dict[str, np.ndarray] = {}
            for ch_name, tree_name in ch_map.items():
                vals = np.asarray(
                    root_file[tree_name]["values"].array(library="np"),
                    dtype=np.float64,
                )
                channels[ch_name] = vals.reshape(tuple(shapes[ch_name])).copy()
            sem_image = SEMImage(
                channels=channels,
                pixel_size_nm=float(im_meta["pixel_size_nm"]),
                dwell_time_ns=float(im_meta["dwell_time_ns"]),
                scan_rate_MHz=float(im_meta["scan_rate_MHz"]),
                frame_count=int(im_meta["frame_count"]),
                snr_by_channel=dict(im_meta.get("snr_by_channel", {})),
                dqe_by_channel=dict(im_meta.get("dqe_by_channel", {})),
                metadata=dict(im_meta.get("metadata", {})),
            )

    return sim_result, sem_image


# ---------------------------------------------------------------------------
# 2. HDF5 (.h5 via h5py)
# ---------------------------------------------------------------------------


def _write_h5_group(group: h5py.Group, cols: dict[str, np.ndarray]) -> None:
    for name, arr in cols.items():
        group.create_dataset(name, data=arr)


def _read_h5_group(group: h5py.Group) -> dict[str, np.ndarray]:
    return {name: np.asarray(group[name][...]) for name in group.keys()}


def save_hdf5(
    path: str | Path,
    sim_result: SimResult | None = None,
    sem_image: SEMImage | None = None,
) -> Path:
    """Save ``SimResult`` and/or ``SEMImage`` to an HDF5 file via ``h5py``."""
    if sim_result is None and sem_image is None:
        raise ValueError("At least one of sim_result or sem_image must be provided")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sim = sim_result if sim_result is not None else SimResult()

    hits_cols = _hits_to_columns(sim.detector_hits)
    tracks_cols, traj_cols = _tracks_to_columns(sim.tracks)
    verts_cols = _vertices_to_columns(sim.vertices)

    with h5py.File(out_path, "w") as h5f:
        h5f.attrs["schema_version"] = SCHEMA_VERSION
        h5f.attrs["sim_metadata_json"] = json.dumps(sim.metadata, default=_json_default)

        _write_h5_group(h5f.create_group("detector_hits"), hits_cols)
        _write_h5_group(h5f.create_group("tracks"), tracks_cols)
        _write_h5_group(h5f.create_group("trajectories"), traj_cols)
        _write_h5_group(h5f.create_group("vertices"), verts_cols)

        if sem_image is not None:
            im_grp = h5f.create_group("sem_image")
            im_meta = _encode_sem_image_meta(sem_image)
            ch_grp = im_grp.create_group("channels")
            channel_dataset_map: dict[str, str] = {}
            for idx, (ch_name, ch_arr) in enumerate(sem_image.channels.items()):
                ds_name = f"sem_channel_{idx}"
                channel_dataset_map[ch_name] = ds_name
                ch_grp.create_dataset(ds_name, data=np.asarray(ch_arr, dtype=np.float64))
            im_meta["channel_dataset_map"] = channel_dataset_map
            im_grp.attrs["meta_json"] = json.dumps(im_meta, default=_json_default)

    return out_path


def load_hdf5(path: str | Path) -> tuple[SimResult, SEMImage | None]:
    """Load ``(SimResult, SEMImage | None)`` from an HDF5 file written by :func:`save_hdf5`."""
    in_path = Path(path)
    with h5py.File(in_path, "r") as h5f:
        hits = (
            _columns_to_hits(_read_h5_group(h5f["detector_hits"]))
            if "detector_hits" in h5f
            else []
        )
        tcols = _read_h5_group(h5f["tracks"]) if "tracks" in h5f else None
        pcols = _read_h5_group(h5f["trajectories"]) if "trajectories" in h5f else None
        tracks = _columns_to_tracks(tcols, pcols) if tcols is not None else []
        vertices = (
            _columns_to_vertices(_read_h5_group(h5f["vertices"]))
            if "vertices" in h5f
            else []
        )
        sim_meta = json.loads(str(h5f.attrs.get("sim_metadata_json", "{}")))
        sim_result = SimResult(
            tracks=tracks,
            vertices=vertices,
            detector_hits=hits,
            metadata=sim_meta,
        )

        sem_image: SEMImage | None = None
        if "sem_image" in h5f:
            im_grp = h5f["sem_image"]
            im_meta = json.loads(str(im_grp.attrs["meta_json"]))
            ch_grp = im_grp["channels"]
            ch_map = im_meta.get("channel_dataset_map")
            if isinstance(ch_map, dict):
                channels = {
                    ch_name: np.asarray(ch_grp[ds_name][...], dtype=np.float64)
                    for ch_name, ds_name in ch_map.items()
                }
            else:
                channels = {
                    ch_name: np.asarray(ch_grp[ch_name][...], dtype=np.float64)
                    for ch_name in ch_grp.keys()
                }
            sem_image = SEMImage(
                channels=channels,
                pixel_size_nm=float(im_meta["pixel_size_nm"]),
                dwell_time_ns=float(im_meta["dwell_time_ns"]),
                scan_rate_MHz=float(im_meta["scan_rate_MHz"]),
                frame_count=int(im_meta["frame_count"]),
                snr_by_channel=dict(im_meta.get("snr_by_channel", {})),
                dqe_by_channel=dict(im_meta.get("dqe_by_channel", {})),
                metadata=dict(im_meta.get("metadata", {})),
            )

    return sim_result, sem_image


# ---------------------------------------------------------------------------
# 3. Apache Parquet (.parquet via pyarrow)
# ---------------------------------------------------------------------------

_PARQUET_META_KEY = b"vsem_eb_ss_payload_zjson"
_PARQUET_AUX_INLINE_KEY = b"vsem_eb_ss_aux_zbin"
_PARQUET_AUX_FILE_KEY = b"vsem_eb_ss_aux_file"
_PARQUET_AUX_MAGIC = b"VSAUX002"
_PARQUET_INLINE_MAX_BYTES = 256 * 1024  # 256 KiB inline Thrift cap


def _pack_parquet_aux_binary(
    sim: SimResult,
    tracks_cols: dict[str, np.ndarray],
    traj_cols: dict[str, np.ndarray],
    verts_cols: dict[str, np.ndarray],
    sem_image: SEMImage | None,
) -> bytes:
    """Pack auxiliary SimResult/SEMImage arrays into a single-zlib binary container (no base64)."""
    array_manifest: list[dict[str, Any]] = []
    array_buffers: list[np.ndarray] = []

    def _register(group: str, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr)
        array_manifest.append(
            {
                "group": group,
                "name": name,
                "dtype": str(a.dtype),
                "shape": list(a.shape),
                "nbytes": int(a.nbytes),
            }
        )
        array_buffers.append(a)

    for col_name, col_arr in tracks_cols.items():
        _register("tracks", col_name, col_arr)
    for col_name, col_arr in traj_cols.items():
        _register("trajectories", col_name, col_arr)
    for col_name, col_arr in verts_cols.items():
        _register("vertices", col_name, col_arr)

    header: dict[str, Any] = {
        "format_version": 2,
        "schema_version": SCHEMA_VERSION,
        "sim_metadata": sim.metadata,
        "has_charging_state": sim.charging_state is not None,
        "has_sem_image": sem_image is not None,
        "arrays": array_manifest,
    }

    if sim.charging_state is not None:
        if isinstance(sim.charging_state, dict):
            cs_json: dict[str, Any] = {}
            for k, v in sim.charging_state.items():
                if isinstance(v, np.ndarray):
                    _register("charging_state", str(k), v)
                else:
                    cs_json[str(k)] = v
            header["charging_state_kind"] = "dict"
            header["charging_state_json"] = cs_json
        elif isinstance(sim.charging_state, np.ndarray):
            _register("charging_state", "__array__", sim.charging_state)
            header["charging_state_kind"] = "ndarray"
        else:
            header["charging_state_kind"] = "json"
            header["charging_state_json"] = sim.charging_state

    if sem_image is not None:
        header["sem_image"] = _encode_sem_image_meta(sem_image)
        for ch_name, ch_arr in sem_image.channels.items():
            _register("sem_channels", str(ch_name), np.asarray(ch_arr, dtype=np.float64))

    header_bytes = json.dumps(header, default=_json_default).encode("utf-8")

    # Stream directly through a single zlib compressor to keep peak memory low
    compressor = zlib.compressobj(level=1)
    chunks: list[bytes] = [
        compressor.compress(_PARQUET_AUX_MAGIC),
        compressor.compress(len(header_bytes).to_bytes(4, byteorder="little", signed=False)),
        compressor.compress(header_bytes),
    ]
    for arr in array_buffers:
        if arr.nbytes > 0:
            chunks.append(compressor.compress(memoryview(arr).cast("B")))
    chunks.append(compressor.flush())
    return b"".join(chunks)


def _unpack_parquet_aux_binary(
    compressed_blob: bytes,
) -> tuple[
    list[SimTrack],
    list[SimVertex],
    dict[str, Any] | None,
    dict[str, Any],
    SEMImage | None,
]:
    """Unpack a single-zlib binary auxiliary container written by :func:`_pack_parquet_aux_binary`."""
    raw = zlib.decompress(compressed_blob)
    mv = memoryview(raw)
    magic_len = len(_PARQUET_AUX_MAGIC)
    if len(mv) < magic_len + 4 or bytes(mv[:magic_len]) != _PARQUET_AUX_MAGIC:
        raise ValueError("Invalid VSEM_EB_SS Parquet auxiliary binary header.")
    header_len = int.from_bytes(mv[magic_len : magic_len + 4], byteorder="little", signed=False)
    pos = magic_len + 4
    if pos + header_len > len(mv):
        raise ValueError("Truncated VSEM_EB_SS Parquet auxiliary binary header.")
    header = json.loads(bytes(mv[pos : pos + header_len]).decode("utf-8"))
    pos += header_len

    grouped: dict[str, dict[str, np.ndarray]] = {}
    for entry in header.get("arrays", []):
        dtype = np.dtype(entry["dtype"])
        shape = tuple(int(s) for s in entry["shape"])
        nbytes = int(entry["nbytes"])
        end = pos + nbytes
        if end > len(mv):
            raise ValueError("Truncated VSEM_EB_SS Parquet auxiliary binary payload.")
        arr = np.frombuffer(mv[pos:end], dtype=dtype).reshape(shape).copy()
        pos = end
        grouped.setdefault(str(entry["group"]), {})[str(entry["name"])] = arr

    tcols = grouped.get("tracks")
    pcols = grouped.get("trajectories")
    vcols = grouped.get("vertices")
    tracks = _columns_to_tracks(tcols, pcols) if tcols is not None else []
    vertices = _columns_to_vertices(vcols) if vcols is not None else []
    sim_meta = dict(header.get("sim_metadata", {}))

    charging_state: dict[str, Any] | None = None
    if header.get("has_charging_state"):
        cs_kind = header.get("charging_state_kind", "dict")
        cs_arrays = grouped.get("charging_state", {})
        if cs_kind == "dict":
            charging_state = dict(header.get("charging_state_json", {}))
            charging_state.update(cs_arrays)
        elif cs_kind == "ndarray":
            charging_state = cs_arrays.get("__array__")  # type: ignore[assignment]
        else:
            charging_state = header.get("charging_state_json")

    sem_image: SEMImage | None = None
    if header.get("has_sem_image"):
        im_meta = header["sem_image"]
        channels = dict(grouped.get("sem_channels", {}))
        sem_image = SEMImage(
            channels=channels,
            pixel_size_nm=float(im_meta["pixel_size_nm"]),
            dwell_time_ns=float(im_meta["dwell_time_ns"]),
            scan_rate_MHz=float(im_meta["scan_rate_MHz"]),
            frame_count=int(im_meta["frame_count"]),
            snr_by_channel=dict(im_meta.get("snr_by_channel", {})),
            dqe_by_channel=dict(im_meta.get("dqe_by_channel", {})),
            metadata=dict(im_meta.get("metadata", {})),
        )

    return tracks, vertices, charging_state, sim_meta, sem_image


def save_parquet(
    path: str | Path,
    sim_result: SimResult | Sequence[DetectorSimHit] | None = None,
    sem_image: SEMImage | None = None,
) -> Path:
    """Save ``SimResult`` (or a sequence of ``DetectorSimHit``s) and/or ``SEMImage`` to Parquet.

    The primary Parquet table stores the ``detector_hits`` columns directly so
    standard Parquet/Pandas/Polars/Arrow tools and :func:`load_hits` can query
    hit tables natively with a tiny Thrift footer. Auxiliary data (tracks,
    trajectories, vertices, charging state, ``SEMImage``, metadata) are packed
    into a single-zlib binary container stored inline when ``<= 256 KiB`` and
    spilled to a sibling ``.vsem_aux`` sidecar file when larger so PyArrow's
    Thrift footer metadata limit is never exceeded.
    """
    if sim_result is None and sem_image is None:
        raise ValueError("At least one of sim_result or sem_image must be provided")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if sim_result is None:
        sim = SimResult()
    elif isinstance(sim_result, Sequence) and not isinstance(sim_result, (str, bytes)):
        sim = SimResult(detector_hits=list(sim_result))
    else:
        sim = sim_result

    hits_cols = _hits_to_columns(sim.detector_hits)
    tracks_cols, traj_cols = _tracks_to_columns(sim.tracks)
    verts_cols = _vertices_to_columns(sim.vertices)

    compressed_aux = _pack_parquet_aux_binary(
        sim=sim,
        tracks_cols=tracks_cols,
        traj_cols=traj_cols,
        verts_cols=verts_cols,
        sem_image=sem_image,
    )

    table = pa.table({k: pa.array(v) for k, v in hits_cols.items()})
    existing_meta = dict(table.schema.metadata or {})
    sidecar_path = out_path.with_name(out_path.name + ".vsem_aux")

    if len(compressed_aux) <= _PARQUET_INLINE_MAX_BYTES:
        existing_meta[_PARQUET_AUX_INLINE_KEY] = base64.b64encode(compressed_aux)
        if sidecar_path.exists():
            sidecar_path.unlink()
    else:
        sidecar_path.write_bytes(compressed_aux)
        existing_meta[_PARQUET_AUX_FILE_KEY] = sidecar_path.name.encode("utf-8")

    table = table.replace_schema_metadata(existing_meta)
    pq.write_table(table, out_path)
    return out_path


def load_parquet(path: str | Path) -> tuple[SimResult, SEMImage | None]:
    """Load ``(SimResult, SEMImage | None)`` from a Parquet file written by :func:`save_parquet`."""
    in_path = Path(path)
    table = pq.read_table(in_path)
    hits_cols = {
        name: table.column(name).to_numpy(zero_copy_only=False)
        for name in table.column_names
    }
    hits = _columns_to_hits(hits_cols)

    tracks: list[SimTrack] = []
    vertices: list[SimVertex] = []
    charging_state: dict[str, Any] | None = None
    sim_meta: dict[str, Any] = {}
    sem_image: SEMImage | None = None

    schema_meta = table.schema.metadata or {}
    if _PARQUET_AUX_FILE_KEY in schema_meta:
        sidecar_name = schema_meta[_PARQUET_AUX_FILE_KEY].decode("utf-8")
        if (
            not sidecar_name
            or sidecar_name in (".", "..")
            or "/" in sidecar_name
            or "\\" in sidecar_name
            or "\x00" in sidecar_name
            or Path(sidecar_name).name != sidecar_name
        ):
            raise ValueError(f"Invalid Parquet auxiliary sidecar filename: {sidecar_name!r}")
        base_dir = in_path.parent.resolve()
        raw_sidecar = base_dir / sidecar_name
        if raw_sidecar.is_symlink():
            raise ValueError(f"Parquet auxiliary sidecar must not be a symlink: {sidecar_name!r}")
        sidecar_path = raw_sidecar.resolve()
        if sidecar_path.parent != base_dir:
            raise ValueError(
                f"Parquet auxiliary sidecar escapes target directory: {sidecar_name!r}"
            )
        if not sidecar_path.is_file():
            raise FileNotFoundError(f"Missing Parquet auxiliary sidecar file: {sidecar_path}")
        tracks, vertices, charging_state, sim_meta, sem_image = _unpack_parquet_aux_binary(
            sidecar_path.read_bytes()
        )
    elif _PARQUET_AUX_INLINE_KEY in schema_meta:
        compressed_aux = base64.b64decode(schema_meta[_PARQUET_AUX_INLINE_KEY])
        tracks, vertices, charging_state, sim_meta, sem_image = _unpack_parquet_aux_binary(
            compressed_aux
        )
    elif _PARQUET_META_KEY in schema_meta:
        # Backward compatibility with legacy v1 inline JSON+base64 Parquet metadata
        raw_json = zlib.decompress(base64.b64decode(schema_meta[_PARQUET_META_KEY]))
        payload = json.loads(raw_json.decode("utf-8"))
        sim_meta = dict(payload.get("sim_metadata", {}))
        tcols = _unpack_cols_b64(payload["tracks"]) if "tracks" in payload else None
        pcols = _unpack_cols_b64(payload["trajectories"]) if "trajectories" in payload else None
        tracks = _columns_to_tracks(tcols, pcols) if tcols is not None else []
        if "vertices" in payload:
            vertices = _columns_to_vertices(_unpack_cols_b64(payload["vertices"]))
        if payload.get("has_sem_image"):
            im_meta = payload["sem_image"]
            channels = {
                ch_name: _unpack_array_b64(blob)
                for ch_name, blob in payload.get("sem_channels", {}).items()
            }
            sem_image = SEMImage(
                channels=channels,
                pixel_size_nm=float(im_meta["pixel_size_nm"]),
                dwell_time_ns=float(im_meta["dwell_time_ns"]),
                scan_rate_MHz=float(im_meta["scan_rate_MHz"]),
                frame_count=int(im_meta["frame_count"]),
                snr_by_channel=dict(im_meta.get("snr_by_channel", {})),
                dqe_by_channel=dict(im_meta.get("dqe_by_channel", {})),
                metadata=dict(im_meta.get("metadata", {})),
            )

    sim_result = SimResult(
        tracks=tracks,
        vertices=vertices,
        detector_hits=hits,
        charging_state=charging_state,
        metadata=sim_meta,
    )
    return sim_result, sem_image


def load_hits(path: str | Path) -> list[DetectorSimHit]:
    """Load only ``DetectorSimHit`` records from ``.root``, ``.h5``/``.hdf5``, or ``.parquet``."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".root":
        with uproot.open(p) as root_file:
            keys = {k.split(";")[0] for k in root_file.keys()}
            if "detector_hits" not in keys:
                return []
            return _columns_to_hits(root_file["detector_hits"].arrays(library="np"))
    if suffix in (".h5", ".hdf5"):
        with h5py.File(p, "r") as h5f:
            if "detector_hits" not in h5f:
                return []
            return _columns_to_hits(_read_h5_group(h5f["detector_hits"]))
    if suffix == ".parquet":
        table = pq.read_table(p)
        hits_cols = {
            name: table.column(name).to_numpy(zero_copy_only=False)
            for name in table.column_names
        }
        return _columns_to_hits(hits_cols)
    raise ValueError(
        f"Unsupported hit file extension {suffix!r}; expected '.root', '.h5', '.hdf5', or '.parquet'"
    )


__all__ = [
    "SimResult",
    "load_hdf5",
    "load_hits",
    "load_parquet",
    "load_root",
    "save_hdf5",
    "save_parquet",
    "save_root",
]
