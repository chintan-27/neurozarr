"""Setup 3 -- NWB + DataLad: one NWB (HDF5) file per session, as DANDI stores data,
versioned with DataLad.

Convert (pynwb): every recording an ``ElectricalSeries``, samples x channels as NWB
requires, streamed in with hdmf's chunk iterator so no recording is ever whole in memory;
one electrode row per distinct channel name in the file. Its BIDS id, channel names and
sidecar metadata go in the series' description (JSON), its annotations in a
``TimeIntervals`` table, each BIDS table in a ``DynamicTable`` under a ``bids_tables``
processing module, subject/session metadata in the file's scratch space, and dataset-wide
metadata in ``dataset_metadata.json`` beside the files (where DANDI keeps dataset
metadata). With ``workers`` > 1, one session per worker: a session is one NWB file, and
one file cannot be written by several processes -- NWB's own unit of parallel conversion
(NeuroConv's too). Then the folder is made a DataLad dataset and saved.
Read: pynwb opens each file once; a window reads only its rows of the series.
Version: DataLad. pynwb cannot modify data in place, so a correction and a metadata edit
go through h5py on the file (after ``datalad unlock``), as NWB users do; saving stores a
new copy of the whole session file.

Options: as setup 4 (NWB is HDF5 underneath, with the same filters), and int16 the way
NWB defines it -- codes, with ``channel_conversion`` the per-channel gain and ``offset``
one shift for the whole series (a series whose channels' offsets differ stays float32).
DEFAULTS are what NeuroConv, NWB's converter, writes by default -- what NWB users get:
int16 codes where the source has them, gzip level 4, chunks of about 10 MB.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from hdmf.data_utils import GenericDataChunkIterator  # type: ignore[import-untyped]

from common import (Rec, Unsupported, clean_json, datalad_diff, datalad_init, datalad_revert,  # noqa: F401
					datalad_save, datalad_unlock, datalad_versions, datalad_worktree, fresh, in_parts,
					int16_calibration, load_config, matches, part_items, rec_id, resolve, save_config, slab_samples,
					split_id)
from s4_hdf5_datalad import h5_filters

NAME = "nwb+datalad"
VERSIONING = "DataLad (git + git-annex)"
OPTIONS = {"dtype", "chunk_samples", "codec", "workers", "chunk_cache_mb"}
DEFAULTS = {"dtype": "int16", "chunk_samples": "auto", "codec": {"name": "gzip", "level": 4, "shuffle": "none"},
			"workers": 1, "chunk_cache_mb": 1}
_AUTO_CHUNK_BYTES = 10 << 20  # NeuroConv's default chunk target

_opened: dict[Path, dict[str, tuple[Path, str, Any]]] = {}  # folder -> rec id -> (file, series, series obj)
_ios: dict[Path, list[Any]] = {}  # folder -> its open NWB files, closed before any of them changes


def _session_file(rid: str) -> str:
	"""The file a recording or table belongs to: one per subject+session (and per
	derivatives pipeline, kept apart as BIDS keeps them)."""
	parts = rid.split("/")
	sub, ses, _, _ = split_id(rid)
	prefix = "-".join(parts[:parts.index(sub)])
	return "_".join(p for p in (prefix, sub, ses or "nosession") if p) + ".nwb"


def _series_name(rid: str) -> str:
	sub, ses, _, _ = split_id(rid)
	rest = rid.split("/")[rid.split("/").index(ses or sub) + 1:]
	return "__".join(rest) or "session"  # unique in its session file: datatype__task-X_run-1


class _Samples(GenericDataChunkIterator):  # type: ignore[misc]
	"""hdmf chunk iterator over an mne Raw: (samples x channels), one slab at a time, as
	float32 physical values or, given a gain and offset, int16 codes."""

	def __init__(self, raw: Any, gain: np.ndarray | None, offset: float, **kwargs: Any) -> None:
		self.raw, self.gain, self.offset = raw, gain, offset
		super().__init__(**kwargs)

	def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
		rows, cols = selection
		picks = list(range(self.raw.info["nchan"]))[cols]
		physical = self.raw.get_data(picks=picks, start=rows.start, stop=rows.stop).T
		if self.gain is None:
			return physical.astype(np.float32)
		return np.round((physical - self.offset) / self.gain[cols]).astype(np.int16)

	def _get_maxshape(self) -> tuple[int, int]:
		return (self.raw.n_times, self.raw.info["nchan"])

	def _get_dtype(self) -> np.dtype:
		return np.dtype(np.float32 if self.gain is None else np.int16)


def _table(name: str, df: Any, description: dict[str, Any]) -> Any:
	"""A DataFrame hdmf can store: numbers as float64 (missing -> NaN), the rest as text."""
	import pandas as pd
	from hdmf.common import DynamicTable
	columns = {}
	for i, (_, col) in enumerate(df.items()):
		columns[f"c{i}"] = (col.to_numpy(dtype="float64", na_value=np.nan) if pd.api.types.is_numeric_dtype(col.dtype)
							else col.astype(object).where(col.notna(), "").astype(str).to_numpy())
	frame = pd.DataFrame(columns, index=pd.RangeIndex(len(df)))
	return DynamicTable.from_dataframe(frame, name=name, table_description=json.dumps(
		clean_json({**description, "columns": [str(c) for c in df.columns]})))


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	config = resolve(config, DEFAULTS, OPTIONS)
	store = fresh(store)
	in_parts(source, store, config, _write, unit="session")
	save_config(store, config)
	datalad_init(store)
	datalad_save(store, "convert")


def _write(source: Path, store: Path, config: dict[str, Any], part: dict[str, Any], _: Any) -> None:
	"""One part (see common.parts): a session's file, a subject's session files (readers
	without units), or the dataset-wide part -- dataset_metadata.json."""
	from hdmf.backends.hdf5.h5_utils import H5DataIO
	from pynwb import NWBHDF5IO, NWBFile
	from pynwb.ecephys import ElectricalSeries
	from pynwb.epoch import TimeIntervals
	from neurozarr.items import Attrs, Recording, Table
	if part["kind"] == "dataset":
		meta = {"/".join(i.path) or "dataset": clean_json(i.attrs) for i in part_items(source, part)
				if isinstance(i, Attrs)}
		(Path(store) / "dataset_metadata.json").write_text(json.dumps(meta, indent=1))
		return
	files: dict[str, Any] = {}
	sessions: dict[str, str | None] = {}  # file -> its session
	electrodes: dict[str, dict[str, int]] = {}
	scratch: dict[str, dict[str, Any]] = {}  # this subject's metadata, by path
	filters = h5_filters(config["codec"])

	def nwbfile(rid: str, when: Any = None) -> Any:
		name = _session_file(rid)
		if name not in files:
			start = when if isinstance(when, datetime) else datetime(1900, 1, 1, tzinfo=timezone.utc)
			files[name] = NWBFile(session_description=name.removesuffix(".nwb"), identifier=name,
								  session_start_time=start)
			device = files[name].create_device(name="device")
			files[name].create_electrode_group(name="electrodes", description="all channels",
											   location="unknown", device=device)
			electrodes[name] = {}
			sessions[name] = split_id(rid)[1]
		return files[name]

	for item in part_items(source, part):
		if isinstance(item, Recording):
			rid, raw = rec_id(item), item.raw
			nwb = nwbfile(rid, raw.info.get("meas_date"))
			rows = electrodes[_session_file(rid)]
			if not rows:  # a file only gets the column with its first electrode: hdmf cannot store an empty one
				nwb.add_electrode_column(name="label", description="channel name")
			for ch in raw.ch_names:
				if ch not in rows:
					rows[ch] = len(rows)
					nwb.add_electrode(id=rows[ch], location="unknown", group=nwb.electrode_groups["electrodes"],
									  label=ch)
			region = nwb.create_electrode_table_region([rows[ch] for ch in raw.ch_names], description=rid)
			calibration = int16_calibration(raw) if config["dtype"] == "int16" else None
			if calibration is not None and not np.all(calibration[1] == calibration[1][0]):
				calibration = None  # NWB has one offset per series
			gain, offset = (calibration[0], float(calibration[1][0])) if calibration is not None else (None, 0.0)
			itemsize = 4 if gain is None else 2
			n, nchan = raw.n_times, raw.info["nchan"]
			rows_per_chunk = max(1, _AUTO_CHUNK_BYTES // (nchan * itemsize)) if config["chunk_samples"] == "auto" \
				else int(config["chunk_samples"])
			chunks = (min(n, rows_per_chunk), nchan)
			buffer = (min(n, slab_samples(nchan, chunks[0])), nchan)
			data = H5DataIO(_Samples(raw, gain, offset, chunk_shape=chunks, buffer_shape=buffer),
							chunks=chunks if filters or config["chunk_samples"] != "auto" else None,
							allow_plugin_filters=True, **filters)
			scaling = {} if gain is None else {"channel_conversion": gain.tolist(), "offset": offset}
			series = _series_name(rid)
			nwb.add_acquisition(ElectricalSeries(
				name=series, data=data, electrodes=region, rate=float(raw.info["sfreq"]), starting_time=0.0,
				description=json.dumps(clean_json({"rec_id": rid, "ch_names": list(raw.ch_names), "meta": item.meta})),
				**scaling))
			annotations = raw.annotations
			if len(annotations):
				intervals = TimeIntervals(name=f"{series}__annotations", description="mne annotations")
				intervals.add_column("label", "annotation description")
				for onset, duration, label in zip(annotations.onset, annotations.duration, annotations.description):
					intervals.add_row(start_time=float(onset), stop_time=float(onset + duration), label=str(label))
				nwb.add_time_intervals(intervals)
		elif isinstance(item, Table):
			rid = rec_id(item)
			nwb = nwbfile(rid)
			module = nwb.processing.get("bids_tables") or nwb.create_processing_module("bids_tables", "BIDS tables")
			module.add(_table(f"{_series_name(rid)}__{item.name}", item.df, {"rec_id": rid, "meta": item.meta}))
		elif isinstance(item, Attrs):
			scratch["/".join(item.path)] = item.attrs
	# subject and session metadata into every file of that subject (and session); a session
	# with metadata but no data gets a file of its own
	for path, attrs in scratch.items():
		ses = next((p for p in path.split("/") if p.startswith("ses-")), None)
		targets = [name for name, s in sessions.items() if ses in (None, s)]
		if not targets:
			nwbfile(path)
			targets = [_session_file(path)]
		for name in targets:
			files[name].add_scratch(json.dumps(clean_json(attrs)), name=path.replace("/", "__"),
									description="BIDS metadata")
	for name, nwb in files.items():
		with NWBHDF5IO(str(Path(store) / name), "w") as io:
			io.write(nwb)


def _series(folder: Path) -> dict[str, tuple[Path, str, Any]]:
	from pynwb import NWBHDF5IO
	folder = Path(folder).resolve()
	if folder not in _opened:
		codec = load_config(folder).get("codec")
		if codec and (codec["name"] == "zstd" or codec["name"].startswith("blosc-")):
			import hdf5plugin  # type: ignore[import-untyped]  # noqa: F401  (registers the filters)
		import h5py
		cache = int(load_config(folder).get("chunk_cache_mb", 1)) << 20
		found = {}
		for path in sorted(folder.glob("*.nwb")):
			io = NWBHDF5IO(file=h5py.File(path, "r", rdcc_nbytes=cache), mode="r")
			_ios.setdefault(folder, []).append(io)  # kept open: a session holds its files open
			for name, series in io.read().acquisition.items():
				found[json.loads(series.description)["rec_id"]] = (path, name, series)
		_opened[folder] = found
	return _opened[folder]


_direct: dict[Path, Any] = {}  # session file -> its open NWB file: the last one read only


def _series_of(folder: Path, rid: str) -> Any:
	"""One recording's series, from the session file its id names -- no walk over the store."""
	import h5py
	from pynwb import NWBHDF5IO
	folder = Path(folder).resolve()
	path = folder / _session_file(rid)
	if path not in _direct:
		codec = load_config(folder).get("codec")
		if codec and (codec["name"] == "zstd" or codec["name"].startswith("blosc-")):
			import hdf5plugin  # type: ignore[import-untyped]  # noqa: F401  (registers the filters)
		cache = int(load_config(folder).get("chunk_cache_mb", 1)) << 20
		io = NWBHDF5IO(file=h5py.File(path, "r", rdcc_nbytes=cache), mode="r")
		while _direct:  # one file open, as a user reading recording after recording: each keeps a full chunk cache
			_direct.popitem()[1][0].close()
		_direct[path] = (io, io.read())
	return _direct[path][1].acquisition[_series_name(rid)]


def _changed(store: Path) -> None:
	"""Close this session's files: HDF5 refuses to open a file for writing while the same
	process holds it open for reading."""
	folder = Path(store).resolve()
	_opened.pop(folder, None)
	for io in _ios.pop(folder, []):
		io.close()
	for path in [p for p in _direct if folder in p.parents]:
		_direct.pop(path)[0].close()


def recordings(store: Path) -> list[Rec]:
	return [Rec(rid, s.data.shape[1], s.data.shape[0], float(s.rate)) for rid, (_, _, s) in _series(store).items()]


def _physical(series: Any, rows: np.ndarray, channels: list[int] | None) -> np.ndarray:
	"""Codes or values (samples x channels) as physical values, channels x samples:
	NWB's data x conversion x channel_conversion + offset."""
	values = np.asarray(rows, dtype=np.float64)  # h5py hands back a fresh array: scaled in place: a full read is ~4x the file
	gain: Any = series.conversion
	if series.channel_conversion is not None:
		gain = np.asarray(series.channel_conversion, dtype=np.float64) * series.conversion
		gain = gain if channels is None else gain[channels]
	values *= gain
	values += series.offset
	return values.T


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	series = _series_of(store, rec_id)
	data = series.data
	if channels is None:
		return _physical(series, data[start:stop], None)
	rows = data[start:stop, sorted(channels)][:, np.argsort(np.argsort(channels))]  # h5py wants increasing indices
	return _physical(series, rows, channels)


def search(store: Path, **entities: str) -> list[str]:
	return sorted(rid for rid in _series(store) if matches(rid, **entities))


def _h5(store: Path, rec_id: str) -> tuple[Path, str]:
	path, name, _ = _series(store)[rec_id]
	_changed(store)  # the file is about to change under pynwb's open handle
	datalad_unlock(Path(store).resolve(), path)
	return path, f"acquisition/{name}"


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	import h5py
	path, node = _h5(store, rec_id)
	with h5py.File(path, "r+") as f:
		group, data = f[node], f[f"{node}/data"]
		values = np.asarray(values, dtype=np.float64)
		if "channel_conversion" in group:  # back to int16 codes; exact for 16-bit sources
			gain = float(group["channel_conversion"][channel]) * float(data.attrs.get("conversion", 1.0))
			values = np.round((values - float(data.attrs.get("offset", 0.0))) / gain)
		data[start:start + len(values), channel] = values.astype(data.dtype)


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	import h5py
	path, node = _h5(store, rec_id)
	with h5py.File(path, "r+") as f:
		description = json.loads(f[node].attrs["description"])
		description["meta"][key] = value
		f[node].attrs["description"] = json.dumps(description)


def commit(store: Path, message: str) -> str:
	_changed(store)
	return datalad_save(Path(store), message)


def versions(store: Path) -> list[str]:
	return datalad_versions(Path(store))


def read_at(store: Path, version: str, rec_id: str, start: int | None = None, stop: int | None = None,
			channels: list[int] | None = None) -> np.ndarray:
	return read(datalad_worktree(Path(store), version), rec_id, start, stop, channels)


def diff(store: Path, a: str, b: str) -> list[str]:
	return datalad_diff(Path(store), a, b)


def revert(store: Path, version: str) -> str:
	_changed(store)
	return datalad_revert(Path(store), version)
