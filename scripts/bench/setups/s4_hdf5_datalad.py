"""Setup 4 -- HDF5 + DataLad: one plain HDF5 file per subject (h5py), versioned with
DataLad -- the layout labs with their own HDF5 format typically use.

Convert: with ``layout="subject"`` (the default), one file per subject, ``sub-XX.h5``, with
one group per item at its BIDS path below the subject ("ses-1/ieeg/task-Rest_run-1"); with
``layout="recording"``, one file per recording at its BIDS path
("sub-XX/ses-1/ieeg/task-Rest_run-1.h5"), the recording and its tables at the file's root. A recording is a ``data`` dataset (channels x samples),
written in slabs so it is never whole in memory, with ``sfreq``, ``ch_names`` and its
sidecar metadata (JSON) as attributes -- plus ``data_scale``/``data_offset`` when stored as
int16 codes; a table is a group with one dataset per column (numbers as float64 with NaN
for missing, the rest as text) and its column names and metadata as attributes; an array
is a dataset. Dataset-wide metadata goes in ``dataset.h5``. With ``workers`` > 1 the work
splits as finely as the layout allows -- one HDF5 file cannot be written by several
processes, so per subject, or per recording (as neurozarr splits it). Then the folder is
made a DataLad dataset and saved.
Read: h5py; a window reads only the chunks (or, contiguous, the bytes) it covers.
Version: DataLad. A correction or metadata edit is written in place with h5py (after
``datalad unlock``); saving stores a new copy of the whole subject file.

Options: layout, dtype, chunk_samples, codec -- gzip and lzf built in, zstd and Blosc through
``hdf5plugin``; shuffle is HDF5's byte-shuffle filter (bit shuffle only inside Blosc) --
workers, and chunk_cache_mb, the per-dataset chunk cache reads use (HDF5's default is 1 MiB,
smaller than one 8 MiB chunk, so a chunk read twice is decompressed twice).
DEFAULTS are what h5py gives untouched: float32, contiguous, uncompressed, 1 MiB cache.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from common import (Rec, Unsupported, clean_json, datalad_diff, datalad_init, datalad_revert,  # noqa: F401
					datalad_save, datalad_unlock, datalad_versions, datalad_worktree, encode_int16, fresh,
					in_parts, int16_calibration, load_config, matches, part_items, rec_id, resolve, save_config,
					slab_samples)

NAME = "hdf5+datalad"
VERSIONING = "DataLad (git + git-annex)"
OPTIONS = {"layout", "dtype", "chunk_samples", "codec", "workers", "chunk_cache_mb"}
DEFAULTS = {"layout": "subject", "dtype": "float32", "chunk_samples": "auto", "codec": None, "workers": 1,
			"chunk_cache_mb": 1}

_opened: dict[Path, dict[str, tuple[Any, str]]] = {}  # folder -> rec id -> (open file, dataset path)


def _where(rid: str, layout: str) -> tuple[str, str]:
	"""(file, group inside it) for an item id or metadata path. Per subject: the subject's
	file, the rest of the path inside (dataset-wide: dataset.h5). Per recording: a file at
	the item's own path, everything at its root -- no two parts ever share a file."""
	sub = next((p for p in rid.split("/") if p.startswith("sub-")), None)
	if sub is None:
		return "dataset.h5", "/".join(rid.split("/")) or "/"
	if layout == "recording":
		return f"{rid}.h5", "/"
	return f"{sub}.h5", "/".join(p for p in rid.split("/") if p != sub) or "/"


def h5_filters(codec: dict[str, Any] | None) -> dict[str, Any]:
	"""The ``codec`` setting as h5py create_dataset() arguments."""
	if codec is None:
		return {}
	name, level, shuffle = codec["name"], codec.get("level"), codec.get("shuffle", "none")
	if name.startswith("blosc-"):
		import hdf5plugin  # type: ignore[import-untyped]
		mode = {"byte": hdf5plugin.Blosc.SHUFFLE, "bit": hdf5plugin.Blosc.BITSHUFFLE, "none": hdf5plugin.Blosc.NOSHUFFLE}
		return {**hdf5plugin.Blosc(cname=name.removeprefix("blosc-"), clevel=5 if level is None else level,
								   shuffle=mode[shuffle])}
	if shuffle == "bit":
		raise Unsupported("HDF5 bit shuffle exists only inside blosc: use blosc-zstd or blosc-lz4")
	byte_shuffle = {"shuffle": shuffle == "byte"}
	if name == "gzip":
		return {"compression": "gzip", "compression_opts": 4 if level is None else level, **byte_shuffle}
	if name == "lzf":
		return {"compression": "lzf", **byte_shuffle}
	if name == "zstd":
		import hdf5plugin
		return {**hdf5plugin.Zstd(clevel=3 if level is None else level), **byte_shuffle}
	raise Unsupported(f"HDF5 has no {name} filter here")


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	config = resolve(config, DEFAULTS, OPTIONS)
	store = fresh(store)
	in_parts(source, store, config, _write, unit=config["layout"])
	save_config(store, config)
	datalad_init(store)
	datalad_save(store, "convert")


def _write(source: Path, store: Path, config: dict[str, Any], part: dict[str, Any], _: Any) -> None:
	"""One part (see common.parts) into the files it owns, as the layout assigns them."""
	import h5py
	import pandas as pd
	from neurozarr.items import Array, Attrs, Recording, Table
	files: dict[str, Any] = {}

	def h5(rid: str) -> tuple[Any, str]:
		name, inside = _where(rid, config["layout"])
		if name not in files:
			(Path(store) / name).parent.mkdir(parents=True, exist_ok=True)
			files[name] = h5py.File(Path(store) / name, "a")
		return files[name], inside

	try:
		for item in part_items(source, part):
			if isinstance(item, Recording):
				f, inside = h5(rec_id(item))
				raw = item.raw
				shape = (raw.info["nchan"], raw.n_times)
				calibration = int16_calibration(raw) if config["dtype"] == "int16" else None
				dtype = np.int16 if calibration is not None else np.float32
				filters = h5_filters(config["codec"])
				chunks: Any = None if config["chunk_samples"] == "auto" and not filters else \
					True if config["chunk_samples"] == "auto" else (shape[0], min(shape[1], int(config["chunk_samples"])))
				ds = f.require_group(inside).create_dataset("data", shape=shape, dtype=dtype, chunks=chunks, **filters)
				slab = slab_samples(shape[0], ds.chunks[1] if ds.chunks else 1)
				for start in range(0, raw.n_times, slab):
					stop = min(raw.n_times, start + slab)
					physical = raw.get_data(start=start, stop=stop)
					ds[:, start:stop] = physical.astype(np.float32) if calibration is None else \
						encode_int16(physical, *calibration)
				ds.attrs["sfreq"] = float(raw.info["sfreq"])
				ds.attrs["ch_names"] = json.dumps(list(raw.ch_names))
				ds.attrs["meta"] = json.dumps(clean_json(item.meta))
				if calibration is not None:
					ds.attrs["data_scale"], ds.attrs["data_offset"] = calibration
			elif isinstance(item, Table):
				f, inside = h5(rec_id(item))
				group = f.require_group(inside).require_group(item.name)
				for i, (_, col) in enumerate(item.df.items()):
					values = (col.to_numpy(dtype="float64", na_value=np.nan) if pd.api.types.is_numeric_dtype(col.dtype)
							  else col.astype(object).where(col.notna(), "").astype(str).to_numpy().astype(object))
					group.create_dataset(f"c{i}", data=values, dtype=h5py.string_dtype() if values.dtype == object else None)
				group.attrs["columns"] = json.dumps([str(c) for c in item.df.columns])
				group.attrs["meta"] = json.dumps(clean_json(item.meta))
			elif isinstance(item, Array):
				f, inside = h5(rec_id(item))
				ds = f.require_group(inside).create_dataset(item.name, data=np.asarray(item.data))
				ds.attrs["dims"] = json.dumps(list(item.dims))
				ds.attrs["meta"] = json.dumps(clean_json(item.meta))
			elif isinstance(item, Attrs):
				f, inside = h5("/".join(item.path))
				group = f.require_group(inside)
				for key, value in clean_json(item.attrs).items():
					group.attrs[str(key)] = json.dumps(value)
	finally:
		for f in files.values():
			f.close()


def _datasets(folder: Path) -> dict[str, tuple[Any, str]]:
	import h5py
	folder = Path(folder).resolve()
	if folder not in _opened:
		_plugins(folder)
		cache = int(load_config(folder).get("chunk_cache_mb", 1)) << 20
		found: dict[str, tuple[Any, str]] = {}
		for path in sorted(set(folder.rglob("sub-*.h5")) | set(folder.glob("sub-*/**/*.h5"))):  # either layout
			if path.is_symlink() and not path.exists():
				continue
			f = h5py.File(path, "r", rdcc_nbytes=cache)  # kept open: a session holds its files open
			file_id = str(path.relative_to(folder))[:-len(".h5")]

			def visit(name: str, obj: Any, f: Any = f, file_id: str = file_id) -> None:
				if isinstance(obj, h5py.Dataset) and name.split("/")[-1] == "data" and "sfreq" in obj.attrs:
					inside = name[:-len("data")].rstrip("/")
					found[f"{file_id}/{inside}" if inside else file_id] = (f, name)

			f.visititems(visit)
		_opened[folder] = found
	return _opened[folder]


def _plugins(folder: Path) -> None:
	"""Reading zstd/Blosc datasets needs their filters registered, as writing did."""
	codec = load_config(folder).get("codec")
	if codec and (codec["name"] == "zstd" or codec["name"].startswith("blosc-")):
		import hdf5plugin  # noqa: F401  (registers the filters on import)


_files: dict[Path, Any] = {}  # open files, by path: the last one read only


def _dataset(folder: Path, rid: str) -> Any:
	"""One recording's dataset, from the file its id names -- no walk over the store."""
	import h5py
	folder = Path(folder).resolve()
	name, inside = _where(rid, load_config(folder)["layout"])
	path = folder / name
	if path not in _files:
		_plugins(folder)
		while _files:  # one file open, as a user reading recording after recording: each keeps a full chunk cache
			_files.popitem()[1].close()
		_files[path] = h5py.File(path, "r", rdcc_nbytes=int(load_config(folder).get("chunk_cache_mb", 1)) << 20)
	return _files[path]["data" if inside == "/" else f"{inside}/data"]


def _changed(store: Path) -> None:
	for f, _ in _opened.pop(Path(store).resolve(), {}).values():
		f.close()
	for path in [p for p in _files if Path(store).resolve() in p.parents]:
		_files.pop(path).close()


def recordings(store: Path) -> list[Rec]:
	out = []
	for rid, (f, path) in _datasets(store).items():
		ds = f[path]
		out.append(Rec(rid, ds.shape[0], ds.shape[1], float(ds.attrs["sfreq"])))
	return out


def _physical(ds: Any, values: np.ndarray, channels: list[int] | None) -> np.ndarray:
	values = np.asarray(values, dtype=np.float64)
	if "data_scale" not in ds.attrs:
		return values
	rows = slice(None) if channels is None else channels
	values *= np.asarray(ds.attrs["data_scale"])[rows][:, None]  # in place: int16 codes are always a fresh copy here
	values += np.asarray(ds.attrs["data_offset"])[rows][:, None]
	return values


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	ds = _dataset(store, rec_id)
	if channels is None:
		return _physical(ds, ds[:, start:stop], None)
	order = np.argsort(channels)  # h5py wants increasing indices
	rows = ds[sorted(channels), start:stop][np.argsort(order)]
	return _physical(ds, rows, channels)


def search(store: Path, **entities: str) -> list[str]:
	return sorted(rid for rid in _datasets(store) if matches(rid, **entities))


def _open_for_writing(store: Path, rec_id: str) -> tuple[Any, str]:
	import h5py
	_, path = _datasets(store)[rec_id]
	name, _ = _where(rec_id, load_config(store)["layout"])
	_changed(store)  # close read handles before the file changes
	datalad_unlock(Path(store).resolve(), Path(store).resolve() / name)
	return h5py.File(Path(store) / name, "r+"), path


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	f, path = _open_for_writing(store, rec_id)
	with f:
		ds = f[path]
		values = np.asarray(values, dtype=np.float64)
		if "data_scale" in ds.attrs:  # back to int16 codes; exact for 16-bit sources
			values = np.round((values - ds.attrs["data_offset"][channel]) / ds.attrs["data_scale"][channel])
		ds[channel, start:start + len(values)] = values.astype(ds.dtype)


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	f, path = _open_for_writing(store, rec_id)
	with f:
		meta = json.loads(f[path].attrs["meta"])
		meta[key] = value
		f[path].attrs["meta"] = json.dumps(meta)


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
