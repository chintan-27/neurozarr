"""Setup 6 -- TileDB: each recording a dense TileDB array, versioned by TileDB itself.

TileDB is the closest technical relative of neurozarr: chunked ("tiled") arrays on local
or cloud storage, where every write is a new timestamped fragment and any array can be
read as it was at a past timestamp ("time travel").

Layout: one folder per recording id, holding a dense array ``data`` (channels x samples,
float32 physical values -- TileDB has no per-channel int16 calibration) with ``sfreq``,
``ch_names`` and the sidecar metadata as array metadata; each table a TileDB dataframe;
each other metadata item a TileDB group's metadata.

Versioning is per array, not per dataset, so what a TileDB user has to do themselves is
done here, plainly:
- a "version" is a timestamp. ``commit`` adds nothing to the data -- every write is
  already durable and visible -- it records the timestamp in ``versions.json``, the
  bookkeeping a user would keep.
- there is no staging: ``correct`` and ``edit_metadata`` are visible as soon as they run.
- ``diff`` lists the arrays with a fragment written between two versions (TileDB exposes
  fragments; metadata changes have no history API, so they are not listed).
- ``revert`` has no TileDB equivalent: each array the version wrote to is read as it was
  just before and written back whole, as a new fragment.
- a change to several arrays is not atomic: each array's fragment commits on its own.

Options: dtype (int16 codes with ``data_scale``/``data_offset`` in the array metadata),
chunk_samples (the tile extent along time), codec (zstd, lz4 or gzip filters, after a
byte- or bit-shuffle filter), workers (recordings in parallel, split as neurozarr splits them). DEFAULTS are TileDB's
own: float32, one tile over the whole recording, no filters.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import (Rec, Unsupported, clean_json, encode_int16, fresh, in_parts, int16_calibration,  # noqa: F401
					matches, part_items, rec_id, resolve, save_config, slab_samples)

NAME = "tiledb"
VERSIONING = "built in (per-array timestamps)"
OPTIONS = {"dtype", "chunk_samples", "codec", "workers"}
DEFAULTS = {"dtype": "float32", "chunk_samples": "auto", "codec": None, "workers": 1}


def _tiledb() -> Any:
	import tiledb
	return tiledb


def _now(store: Path) -> int:
	"""A TileDB timestamp (ms) later than every one used so far in this store: two writes
	within the same millisecond would otherwise share one, and time travel could not
	tell them apart."""
	log = Path(store) / "clock"
	last = int(log.read_text()) if log.exists() else 0
	now = max(int(time.time() * 1000), last + 1)
	_atomic_write(log, str(now))
	return now


def _atomic_write(path: Path, text: str) -> None:
	"""Write-then-rename: a process killed mid-write leaves the old file, never half of one
	-- the care any user keeping their own version log would take."""
	tmp = path.with_name(f".{path.name}.tmp")
	tmp.write_text(text)
	tmp.replace(path)


def _array(store: Path, rid: str) -> str:
	return str(Path(store) / rid / "data")


def _filters(codec: dict[str, Any] | None) -> Any:
	"""The ``codec`` setting as a TileDB filter list."""
	tiledb = _tiledb()
	if codec is None:
		return tiledb.FilterList([])
	name, level, shuffle = codec["name"], codec.get("level"), codec.get("shuffle", "none")
	compressors = {"zstd": tiledb.ZstdFilter, "lz4": tiledb.LZ4Filter, "gzip": tiledb.GzipFilter}
	if name not in compressors:
		raise Unsupported(f"TileDB has no {name} filter here")
	shuffles = {"byte": [tiledb.ByteShuffleFilter()], "bit": [tiledb.BitShuffleFilter()], "none": []}[shuffle]
	return tiledb.FilterList([*shuffles, compressors[name](level=-1 if level is None else level)])


def _write_table(uri: str, df: Any, meta: dict[str, Any]) -> None:
	"""A table as one dense array, a row dimension and one attribute per column: numbers as
	float64 (missing -> NaN), the rest as UTF-8 text. (TileDB's own from_pandas refuses
	pandas 3.) An empty table keeps only its column names, in a group's metadata."""
	import pandas as pd
	tiledb = _tiledb()
	columns = [str(c) for c in df.columns]
	if len(df) == 0:
		tiledb.Group.create(uri)
		with tiledb.Group(uri, "w") as group:
			group.meta["columns"] = json.dumps(columns)
			group.meta["meta"] = json.dumps(clean_json(meta))
		return
	values, attrs = {}, []
	for i, (_, col) in enumerate(df.items()):
		if pd.api.types.is_numeric_dtype(col.dtype):
			values[f"c{i}"] = col.to_numpy(dtype="float64", na_value=np.nan)
			attrs.append(tiledb.Attr(f"c{i}", dtype=np.float64))
		else:
			values[f"c{i}"] = col.astype(object).where(col.notna(), "").astype(str).to_numpy(dtype=object)
			attrs.append(tiledb.Attr(f"c{i}", dtype=str, var=True))
	schema = tiledb.ArraySchema(domain=tiledb.Domain(tiledb.Dim("row", domain=(0, len(df) - 1), dtype=np.uint64)),
								attrs=attrs, sparse=False)
	tiledb.Array.create(uri, schema)
	with tiledb.open(uri, "w") as arr:
		arr[:] = values
		arr.meta["columns"] = json.dumps(columns)
		arr.meta["meta"] = json.dumps(clean_json(meta))


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	config = resolve(config, DEFAULTS, OPTIONS)
	store = fresh(store)
	in_parts(source, store, config, _write, unit="recording")  # separate arrays: written concurrently
	save_config(store, config)
	_record(store, _now(store), "convert")


def _write(source: Path, store: Path, config: dict[str, Any], part: dict[str, Any], _: Any) -> None:
	"""One part's arrays and metadata (see common.parts). Writes carry TileDB's own
	timestamps here -- parts run in parallel, and no two write one array."""
	from neurozarr.items import Array, Attrs, Recording, Table
	tiledb = _tiledb()
	for item in part_items(source, part):
		if isinstance(item, Recording):
			uri = _array(store, rec_id(item))
			Path(uri).parent.mkdir(parents=True, exist_ok=True)
			raw = item.raw
			n_ch, n = len(raw.ch_names), raw.n_times
			calibration = int16_calibration(raw) if config["dtype"] == "int16" else None
			tile = n if config["chunk_samples"] == "auto" else min(n, int(config["chunk_samples"]))
			schema = tiledb.ArraySchema(
				# a dense array's dimensions must share one dtype
				domain=tiledb.Domain(tiledb.Dim("channel", domain=(0, n_ch - 1), tile=n_ch, dtype=np.uint64),
									 tiledb.Dim("time", domain=(0, n - 1), tile=tile, dtype=np.uint64)),
				attrs=[tiledb.Attr("value", dtype=np.int16 if calibration is not None else np.float32,
								   filters=_filters(config["codec"]))], sparse=False)
			tiledb.Array.create(uri, schema)
			with tiledb.open(uri, "w") as arr:
				slab = slab_samples(n_ch, tile)
				step = slab_samples(n_ch, 1)
				for start in range(0, n, slab):  # one write per whole tile: TileDB pads a partial one
					stop = min(n, start + slab)
					# a default tile is the whole recording: fill it in the stored dtype, ~SLAB_BYTES
					# of float64 at a time, not as one float64 read (2x the buffer, and a cast copy)
					buf = np.empty((n_ch, stop - start), dtype=np.float32 if calibration is None else np.int16)
					for a in range(start, stop, step):
						b = min(stop, a + step)
						physical = raw.get_data(start=a, stop=b)
						buf[:, a - start:b - start] = physical if calibration is None else \
							encode_int16(physical, *calibration)
					arr[:, start:stop] = buf
				arr.meta["sfreq"] = float(raw.info["sfreq"])
				arr.meta["ch_names"] = json.dumps(list(raw.ch_names))
				arr.meta["meta"] = json.dumps(clean_json(item.meta))
				if calibration is not None:
					arr.meta["data_scale"] = json.dumps(calibration[0].tolist())
					arr.meta["data_offset"] = json.dumps(calibration[1].tolist())
		elif isinstance(item, Table):
			folder = Path(store) / rec_id(item)
			folder.mkdir(parents=True, exist_ok=True)
			_write_table(str(folder / item.name), item.df, item.meta)
		elif isinstance(item, Array):
			folder = Path(store) / rec_id(item)
			folder.mkdir(parents=True, exist_ok=True)
			tiledb.from_numpy(str(folder / item.name), np.asarray(item.data))
		elif isinstance(item, Attrs):
			uri = Path(store) / "/".join(item.path) / "_attrs" if item.path else Path(store) / "_attrs"
			uri.parent.mkdir(parents=True, exist_ok=True)
			if not uri.exists():
				tiledb.Group.create(str(uri))
			with tiledb.Group(str(uri), "w") as group:
				for key, value in clean_json(item.attrs).items():
					group.meta[str(key)] = json.dumps(value)


def _record(store: Path, timestamp: int, message: str) -> str:
	log = Path(store) / "versions.json"
	versions = json.loads(log.read_text()) if log.exists() else []
	versions.insert(0, {"timestamp": timestamp, "message": message})
	_atomic_write(log, json.dumps(versions))
	return str(timestamp)


def recordings(store: Path) -> list[Rec]:
	tiledb = _tiledb()
	out = []
	for data in sorted(Path(store).rglob("data")):
		if (data / "__schema").exists():
			with tiledb.open(str(data)) as arr:
				dims = arr.schema.domain
				out.append(Rec(str(data.parent.relative_to(store)), int(dims.dim(0).domain[1]) + 1,
							   int(dims.dim(1).domain[1]) + 1, float(arr.meta["sfreq"])))
	return out


_arrays: dict[tuple[str, int | None], Any] = {}  # open arrays: a session keeps them open


def _open(uri: str, timestamp: int | None) -> Any:
	if (uri, timestamp) not in _arrays:
		_arrays[uri, timestamp] = _tiledb().open(uri, timestamp=timestamp)
	return _arrays[uri, timestamp]


def _changed() -> None:
	"""An open array keeps showing what it saw when opened: drop them after any write."""
	while _arrays:
		_arrays.popitem()[1].close()


def _read(uri: str, start: int | None, stop: int | None, channels: list[int] | None,
		  timestamp: int | None = None) -> np.ndarray:
	arr = _open(uri, timestamp)  # stays open for the session
	n = int(arr.schema.domain.dim(1).domain[1]) + 1
	stop = n if stop is None else min(stop, n)  # past the end returns what exists, as numpy slicing does
	rows = slice(None) if channels is None else channels
	values = np.asarray(arr.multi_index[rows, (start or 0):stop - 1]["value"], dtype=np.float64)
	if "data_scale" in arr.meta:  # int16 codes: physical = code * scale + offset, per channel
		scale, offset = np.array(json.loads(arr.meta["data_scale"])), np.array(json.loads(arr.meta["data_offset"]))
		if channels is not None:
			scale, offset = scale[channels], offset[channels]
		values *= scale[:, None]  # in place: a float64 copy of int16 codes, never TileDB's own buffer
		values += offset[:, None]
	return values


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	return _read(_array(store, rec_id), start, stop, channels)


def search(store: Path, **entities: str) -> list[str]:
	# no index: a user lists the arrays and parses their names
	return sorted(r.id for r in recordings(store) if matches(r.id, **entities))


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	_changed()
	tiledb = _tiledb()
	uri = _array(store, rec_id)
	with tiledb.open(uri) as arr:
		dtype, meta = arr.schema.attr("value").dtype, dict(arr.meta.items())
	values = np.asarray(values, dtype=np.float64)
	if "data_scale" in meta:  # back to int16 codes; exact for 16-bit sources
		values = np.round((values - json.loads(meta["data_offset"])[channel]) / json.loads(meta["data_scale"])[channel])
	with tiledb.open(uri, "w", timestamp=_now(store)) as arr:
		arr[channel:channel + 1, start:start + len(values)] = values.astype(dtype)[None, :]


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	_changed()
	tiledb = _tiledb()
	uri = _array(store, rec_id)
	with tiledb.open(uri) as arr:
		meta = json.loads(arr.meta["meta"])
	meta[key] = value
	with tiledb.open(uri, "w", timestamp=_now(store)) as arr:
		arr.meta["meta"] = json.dumps(meta)


def commit(store: Path, message: str) -> str:
	return _record(store, _now(store), message)


def versions(store: Path) -> list[str]:
	return [str(v["timestamp"]) for v in json.loads((Path(store) / "versions.json").read_text())]


def read_at(store: Path, version: str, rec_id: str, start: int | None = None, stop: int | None = None,
			channels: list[int] | None = None) -> np.ndarray:
	return _read(_array(store, rec_id), start, stop, channels, timestamp=int(version))


def _written_between(store: Path, a: int, b: int) -> list[str]:
	"""Arrays with a fragment whose timestamps fall in (a, b]."""
	tiledb = _tiledb()
	changed = []
	for schema in sorted(Path(store).rglob("__schema")):
		uri = str(schema.parent)
		if any(a < end <= b for _, end in tiledb.array_fragments(uri).timestamp_range):
			changed.append(str(schema.parent.relative_to(store)))
	return changed


def diff(store: Path, a: str, b: str) -> list[str]:
	return _written_between(store, int(a), int(b))


def revert(store: Path, version: str) -> str:
	_changed()
	tiledb = _tiledb()
	history = versions(store)
	if version not in history or history.index(version) + 1 >= len(history):
		raise Unsupported(f"no version before {version} to go back to")
	before = int(history[history.index(version) + 1])
	for rel in _written_between(store, before, int(version)):
		uri = str(Path(store) / rel)
		with tiledb.open(uri, timestamp=before) as arr:
			old = arr[:]
			old = old if isinstance(old, np.ndarray) else old[next(iter(old))]
		with tiledb.open(uri, "w", timestamp=_now(store)) as arr:  # the whole array, written back
			arr[:] = old
	return _record(store, _now(store), f"revert {version}")
