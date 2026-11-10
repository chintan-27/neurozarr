"""Setup 7 -- virtual references: the original files stay where they are; an Icechunk
repository holds, for every chunk of every recording, which file, byte offset and length
to read. Nothing is copied, and the references are versioned by Icechunk.

This is "why convert at all?": index the source files in place and read them through
Zarr. Tools exist for HDF5 (VirtualiZarr, LINDI) and none for EDF, FIF or EEGLAB, so to
give the approach a fair chance every format of the evaluation datasets has a builder
here, each pointing at the samples exactly where the format keeps them:

- EDF: a header, then data records holding each signal's samples in turn (int16); one
  chunk per signal x record, the array channels x samples;
- FIF: data-buffer tags, each samples x channels (big-endian); one chunk per buffer;
- EEGLAB: one channels x samples matrix in column order (time-major), inside the .set
  (MATLAB v5, uncompressed) or in a .fdt beside it; cut into CHUNK-sample chunks;
- HDF5 (NWB, SNIRF): the dataset's own chunks, deflate/shuffle as Zarr codecs, or its
  one contiguous block cut into CHUNK-sample chunks.

Samples stay as stored; each channel's scale and offset (what mne or pynwb applies) sit
beside them and read() applies them, so values come back exactly as the reader returns
them. A short last block cannot be a Zarr chunk, so those few samples are copied in.

What cannot be referenced is reported, not copied in: BDF (3-byte samples have no Zarr
dtype), EDF channels with different sample counts per record, compressed MATLAB files,
HDF5 filters other than deflate/shuffle, and every other format -- each such recording
shows up as missing in the fidelity check. Tables and metadata are small and are stored in the
repository itself, as JSON attributes.

Versioning is Icechunk's: a correction writes real chunks that override the referenced
ones (the source file is never touched), ``commit`` makes a snapshot, ``read_at`` opens
one. Icechunk has no revert, so ``revert`` reads the chunks a version changed as they
were just before it and writes them back, as a new snapshot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from common import (Rec, Unsupported, clean_json, edf_layout, fresh, matches, rec_id, resolve,  # noqa: F401
					source_items)

NAME = "virtual"
OPTIONS: set[str] = set()  # nothing to tune: the data is the source files themselves
DEFAULTS: dict[str, Any] = {}
VERSIONING = "built in (Icechunk snapshots of the references)"

_sessions: dict[Path, Any] = {}  # a writable session per store, holding staged changes


def _container(source: Path) -> tuple[str, Any]:
	import icechunk
	root = Path(source).resolve()
	prefix = f"file://{root}/"
	config = icechunk.RepositoryConfig.default()
	config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(prefix, icechunk.local_filesystem_store(str(root))))
	return prefix, config


def _repo(store: Path) -> Any:
	import icechunk
	store = Path(store).resolve()
	source = Path((store / "source.txt").read_text())
	prefix, config = _container(source)
	return icechunk.Repository.open(icechunk.local_filesystem_storage(str(store / "repo")), config,
									authorize_virtual_chunk_access={prefix: None})


CHUNK = 16384  # samples per chunk where the source has no chunks of its own (s1's tuned size)
_FIF_DTYPES = {3: ">i4", 2: ">i2", 16: ">i2", 4: ">f4", 5: ">f8"}  # FIFFT_INT, SHORT, DAU_PACK16, FLOAT, DOUBLE
_MAT_DTYPES = {1: "<i1", 2: "<u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8"}


def _reference(session: Any, item: Any, rid: str, prefix: str, source: Path) -> None:
	"""One recording's virtual array, built by the reader for its source file's format."""
	import zarr
	raw = item.raw
	path = Path(item.meta["_neurozarr_provenance"]["source"]).resolve()
	build = _BUILDERS.get(path.suffix.lower())
	if build is None:
		raise Unsupported(f"{path.name}: no virtual reference builder for {path.suffix}")
	group = zarr.open_group(session.store, mode="a").require_group(rid)
	scale, offset, time_major, *gain = build(session, group, rid, raw, path, item.meta,
											 lambda p: prefix + str(Path(p).resolve().relative_to(source)))
	group.attrs.update({"sfreq": float(raw.info["sfreq"]), "ch_names": list(raw.ch_names), "time_major": time_major,
						"data_scale": list(map(float, scale)), "data_offset": list(map(float, offset)),
						"data_gain": list(map(float, gain[0] if gain else np.ones(len(scale)))),
						"meta": clean_json(item.meta)})


def _edf(session: Any, group: Any, rid: str, raw: Any, path: Path, meta: dict[str, Any], url: Any) -> tuple:
	"""Every (channel, data record) is one chunk: channels x samples, chunks (1, samples per record)."""
	layout = edf_layout(path)
	# mne keeps the header's signal order, minus EDF+ annotations, but renames repeated
	# labels (CHB-MIT has two T8-P8: T8-P8-0, T8-P8-1), so match by position, by name if not
	rows = [i for i, label in enumerate(layout["labels"]) if label != "EDF Annotations"]
	if len(rows) != len(raw.ch_names):
		signal = {label: i for i, label in enumerate(layout["labels"])}
		try:
			rows = [signal[name] for name in raw.ch_names]
		except KeyError as missing:
			raise Unsupported(f"{path.name}: channel {missing} not found in the EDF header") from None
	spr = {layout["n_samples"][r] for r in rows}
	if len(spr) != 1:
		raise Unsupported(f"{path.name}: channels have different sample counts per record")
	spr_n = spr.pop()
	if spr_n * layout["n_records"] != raw.n_times:
		raise Unsupported(f"{path.name}: header says {spr_n * layout['n_records']} samples, mne reads {raw.n_times}")
	extras = raw._raw_extras[0]
	group.create_array("data", shape=(len(rows), raw.n_times), chunks=(1, spr_n), dtype="<i2",
					   compressors=None, fill_value=0)
	location = url(path)
	for record in range(layout["n_records"]):
		start = layout["header_bytes"] + record * layout["record_bytes"]
		for channel, row in enumerate(rows):
			session.store.set_virtual_ref(f"{rid}/data/c/{channel}/{record}", location,
										  offset=start + layout["positions"][row], length=spr_n * 2)
	return np.array(extras["cal"]), np.array(extras["offsets"]), False, np.array(extras["units"])


def _time_major(session: Any, group: Any, rid: str, path: Path, location: str, dtype: str,
				shape: tuple[int, ...], blocks: list[tuple[int, int]]) -> None:
	"""A time x channels array from contiguous blocks [(byte offset, samples)], each
	samples x channels in C order, one chunk per block. Every block but the last must be
	full-size; a short last block cannot be a chunk (Zarr stores edge chunks full-size),
	so its few samples are copied into the repository."""
	size, rest = blocks[0][1], shape[1:]
	if any(n != size for _, n in blocks[:-1]) or blocks[-1][1] > size or sum(n for _, n in blocks) != shape[0]:
		raise Unsupported(f"{path.name}: data blocks of unequal size")
	array = group.create_array("data", shape=shape, chunks=(size, *rest), dtype=dtype, compressors=None, fill_value=0,
							   serializer=_bytes(dtype))
	row_bytes = int(np.prod(rest, dtype=int)) * np.dtype(dtype).itemsize
	tail = "/0" * len(rest)
	for i, (offset, n) in enumerate(blocks):
		if n == size:
			session.store.set_virtual_ref(f"{rid}/data/c/{i}{tail}", location, offset=offset, length=n * row_bytes)
		else:
			with path.open("rb") as f:
				f.seek(offset)
				array[i * size:i * size + n] = np.frombuffer(f.read(n * row_bytes), dtype).reshape(n, *rest)


def _bytes(dtype: str) -> Any:
	"""The bytes codec in the source's byte order: Zarr writes little-endian unless told."""
	from zarr.codecs import BytesCodec
	return BytesCodec(endian="big" if np.dtype(dtype).byteorder == ">" else "little")


def _split(offset: int, n_times: int, row_bytes: int) -> list[tuple[int, int]]:
	"""One contiguous time-major block cut into CHUNK-sample blocks."""
	return [(offset + t * row_bytes, min(CHUNK, n_times - t)) for t in range(0, n_times, CHUNK)]


def _fif(session: Any, group: Any, rid: str, raw: Any, path: Path, meta: dict[str, Any], url: Any) -> tuple:
	"""FIF raw data is a run of data-buffer tags, each samples x channels (big-endian); one
	chunk per buffer, values times mne's per-channel calibration (range x cal)."""
	if len(raw._raw_extras) != 1:  # ponytail: split FIF files; a chunk grid spanning two files, when one is needed
		raise Unsupported(f"{path.name}: split across {len(raw._raw_extras)} files")
	extras = raw._raw_extras[0]
	nchan = int(extras["orig_nchan"])
	if nchan != raw.info["nchan"] or any(ent is None for ent in extras["ent"]):
		raise Unsupported(f"{path.name}: channels picked or skips in the data")
	types = {ent.type for ent in extras["ent"]}
	if len(types) != 1 or (kind := types.pop()) not in _FIF_DTYPES:
		raise Unsupported(f"{path.name}: data buffer type {types or kind} has no Zarr dtype")
	samples = np.diff(extras["bounds"])
	_time_major(session, group, rid, path, url(path), _FIF_DTYPES[kind], (raw.n_times, nchan),
				[(ent.pos + 16, int(n)) for ent, n in zip(extras["ent"], samples)])
	return raw._cals, np.zeros(nchan), True


def _mat_data(path: Path) -> tuple[Any, ...]:
	"""(dtype, byte offset, dims) of the top-level variable ``data`` in a MATLAB v5 file
	(EEGLAB saves its fields as separate variables), or (None, name, dims) when ``data``
	holds the name of a separate .fdt file."""
	import struct
	with path.open("rb") as f:
		f.seek(126)
		if f.read(2) != b"IM":
			raise Unsupported(f"{path.name}: not a little-endian MATLAB v5 file (v7.3 is HDF5)")
		position, end = 128, path.stat().st_size
		while position < end:
			f.seek(position)
			kind, size = struct.unpack("<II", f.read(8))
			if kind != 14:  # miCOMPRESSED (15) or other: no byte ranges to point at
				raise Unsupported(f"{path.name}: MATLAB element type {kind} (compressed?)")
			head, body = f.read(min(size, 512)), position + 8
			position = body + size + (-size % 8)
			fields, at = [], 0
			while at < len(head) and len(fields) < 4:  # flags, dims, name, real part
				tag, n = struct.unpack_from("<II", head, at)
				if tag >> 16:  # small element: the size in the tag's upper half, data in the next 4 bytes
					fields.append((tag & 0xFFFF, head[at + 4:at + 4 + (tag >> 16)], at + 4))
					at += 8
				else:
					fields.append((tag, head[at + 8:at + 8 + n], at + 8))
					at += 8 + n + (-n % 8)
			if len(fields) < 3 or fields[2][1] != b"data":
				continue
			flags, dims = fields[0][1], np.frombuffer(fields[1][1], "<i4")
			if flags[0] == 4:  # char: the .fdt file's name, UTF-16/uint16
				return None, bytes(fields[3][1]).decode("utf-16-le" if fields[3][0] == 4 else "latin-1"), dims
			if flags[1] & 0x08 or fields[3][0] not in _MAT_DTYPES:  # complex, or a type with no dtype
				raise Unsupported(f"{path.name}: data stored as MATLAB type {fields[3][0]}")
			return _MAT_DTYPES[fields[3][0]], body + fields[3][2], dims
	raise Unsupported(f"{path.name}: no top-level 'data' variable (an EEG struct?)")


def _eeglab(session: Any, group: Any, rid: str, raw: Any, path: Path, meta: dict[str, Any], url: Any) -> tuple:
	"""EEGLAB data is channels x samples in column (Fortran) order, i.e. time-major, in
	the .set itself or in a .fdt beside it (float32); values times mne's 1e-6 (uV to V)."""
	dtype, where, dims = _mat_data(path)
	if dtype is None:  # a separate .fdt, as mne finds it
		fdt = path.with_name(where) if path.with_name(where).exists() else path.with_suffix(".fdt")
		path, dtype, where = fdt, "<f4", 0
	nchan = raw.info["nchan"]
	if len(dims) != 2 or (dims[0], dims[1]) != (nchan, raw.n_times):
		raise Unsupported(f"{path.name}: data is {tuple(dims)}, mne reads {(nchan, raw.n_times)} (epochs?)")
	_time_major(session, group, rid, path, url(path), dtype, (raw.n_times, nchan),
				_split(int(where), raw.n_times, nchan * np.dtype(dtype).itemsize))
	return raw._cals, np.zeros(nchan), True


def _hdf5_dataset(h5: Any, path: Path, meta: dict[str, Any]) -> tuple[Any, np.ndarray, np.ndarray]:
	"""The HDF5 dataset a recording came from, with its scale and offset."""
	if path.suffix.lower() == ".snirf":
		return h5["/nirs/data1/dataTimeSeries"], np.array([]), np.array([])
	if meta.get("nwb_dataset") not in h5:
		raise Unsupported(f"{path.name}: the reader recorded no HDF5 dataset for {meta.get('nwb_path')!r}")
	data = h5[meta["nwb_dataset"]]
	return data, np.array([float(data.attrs.get("conversion", 1.0))]), np.array([float(data.attrs.get("offset", 0.0))])


def _hdf5(session: Any, group: Any, rid: str, raw: Any, path: Path, meta: dict[str, Any], url: Any) -> tuple:
	"""NWB and SNIRF are HDF5: a dataset's chunks (or its one contiguous block) are byte
	ranges in the file, found through h5py's chunk index (what VirtualiZarr's HDF parser
	reads too); deflate and shuffle map onto Zarr codecs, anything else is not referenced."""
	import h5py
	from numcodecs.zarr3 import Shuffle, Zlib
	nchan = raw.info["nchan"]
	with h5py.File(path, "r") as h5:
		data, scale, offset = _hdf5_dataset(h5, path, meta)
		if data.shape[0] != raw.n_times or int(np.prod(data.shape[1:], dtype=int)) != nchan or data.ndim > 2:
			raise Unsupported(f"{path.name}: dataset {data.shape}, mne reads {(raw.n_times, nchan)}")
		scale = np.repeat(scale, nchan) if scale.size else raw._cals
		offset = np.repeat(offset, nchan) if offset.size else np.zeros(nchan)
		if data.chunks is None:
			start = data.id.get_offset()
			if start is None:
				raise Unsupported(f"{path.name}: {data.name} has no storage allocated")
			_time_major(session, group, rid, path, url(path), data.dtype.str, data.shape,
						_split(start, data.shape[0], nchan * data.dtype.itemsize))
			return scale, offset, True
		filters = data._filters
		if set(filters) - {"gzip", "shuffle"}:
			raise Unsupported(f"{path.name}: HDF5 filters {sorted(filters)} have no Zarr codec here")
		codecs = ([Shuffle(elementsize=data.dtype.itemsize)] if "shuffle" in filters else []) + \
				 ([Zlib(level=filters["gzip"])] if "gzip" in filters else [])
		group.create_array("data", shape=data.shape, chunks=data.chunks, dtype=data.dtype.str,
						   compressors=codecs or None, fill_value=0, serializer=_bytes(data.dtype.str))
		location, bad = url(path), []

		def one(chunk: Any) -> None:
			if chunk.filter_mask:  # a filter was skipped for this chunk: its bytes are not what the codecs expect
				bad.append(chunk.chunk_offset)
			key = "/".join(str(o // c) for o, c in zip(chunk.chunk_offset, data.chunks))
			session.store.set_virtual_ref(f"{rid}/data/c/{key}", location, offset=chunk.byte_offset, length=chunk.size)
		data.id.chunk_iter(one)
		if bad:
			raise Unsupported(f"{path.name}: {len(bad)} chunks stored with a filter skipped")
	return scale, offset, True


_BUILDERS = {".edf": _edf, ".fif": _fif, ".set": _eeglab, ".nwb": _hdf5, ".snirf": _hdf5}


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	resolve(config, DEFAULTS, OPTIONS)  # nothing to tune: the data is the source files
	import icechunk
	import zarr
	from neurozarr.items import Attrs, Recording, Table
	store = fresh(store)
	source = Path(source).resolve()
	(store / "source.txt").write_text(str(source))
	prefix, config = _container(source)
	repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(store / "repo")), config,
									  authorize_virtual_chunk_access={prefix: None})
	session = repo.writable_session("main")
	not_referenced: dict[str, str] = {}
	root = zarr.open_group(session.store, mode="a")
	for item in source_items(source):
		if isinstance(item, Recording):
			try:
				_reference(session, item, rec_id(item), prefix, source)
			except Unsupported as why:
				not_referenced[rec_id(item)] = str(why)
		elif isinstance(item, Table):
			group = root.require_group(rec_id(item))
			group.attrs[f"table:{item.name}"] = clean_json(item.df.to_dict(orient="split"))
		elif isinstance(item, Attrs):
			group = root.require_group("/".join(item.path)) if item.path else root
			group.attrs.update(clean_json(item.attrs))
	root.attrs["not_referenced"] = not_referenced
	session.commit("convert")


_roots: dict[tuple[Path, str | None], Any] = {}  # open sessions' roots: a session keeps them


def _root(store: Path, snapshot: str | None = None) -> Any:
	"""The repository's root at a snapshot (default: the tip), opened once per session."""
	import zarr
	key = (Path(store).resolve(), snapshot)
	if key not in _roots:
		repo = _repo(store)
		session = repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session("main")
		_roots[key] = zarr.open_group(session.store, mode="r")
	return _roots[key]


def _changed(store: Path) -> None:
	for key in [k for k in _roots if k[0] == Path(store).resolve()]:
		del _roots[key]


def _writable(store: Path) -> Any:
	store = Path(store).resolve()
	if store not in _sessions:
		_sessions[store] = _repo(store).writable_session("main")
	return _sessions[store]


def recordings(store: Path) -> list[Rec]:
	out = []
	for path, node in _root(store).members(max_depth=None):
		if path.endswith("/data") and hasattr(node, "shape"):
			group = _root(store)[path.rsplit("/", 1)[0]]
			n_channels, n_samples = ((node.shape[1] if node.ndim == 2 else 1, node.shape[0])
									 if group.attrs.get("time_major") else node.shape)
			out.append(Rec(path.rsplit("/", 1)[0], n_channels, n_samples, float(group.attrs["sfreq"])))
	return out


def _physical(group: Any, start: int | None, stop: int | None, channels: list[int] | None) -> np.ndarray:
	rows = slice(None) if channels is None else channels
	data = group["data"]
	if not group.attrs.get("time_major"):
		digital = data.oindex[rows, slice(start, stop)]
	elif data.ndim == 1:
		digital = data[slice(start, stop)][None][rows]
	else:
		digital = data.oindex[slice(start, stop), rows].T
	values = np.array(digital, dtype=np.float64)  # one copy, scaled in place: a full read is ~4x the file
	del digital
	scale, offset, gain = (np.array(group.attrs[k]) for k in ("data_scale", "data_offset", "data_gain"))
	if channels is not None:
		scale, offset, gain = scale[channels], offset[channels], gain[channels]
	values *= scale[:, None]  # in mne's order: exact, not just close
	values += offset[:, None]
	values *= gain[:, None]
	return values


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	return _physical(_root(store)[rec_id], start, stop, channels)


def search(store: Path, **entities: str) -> list[str]:
	return sorted(r.id for r in recordings(store) if matches(r.id, **entities))


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	import zarr
	group = zarr.open_group(_writable(store).store, mode="a")[rec_id]
	scale, offset, gain = (group.attrs[k][channel] for k in ("data_scale", "data_offset", "data_gain"))
	data, stop = group["data"], start + len(values)
	digital = (np.asarray(values) / gain - offset) / scale
	digital = (np.round(digital) if data.dtype.kind in "iu" else digital).astype(data.dtype)
	if not group.attrs.get("time_major"):
		data[channel, start:stop] = digital
	elif data.ndim == 1:
		data[start:stop] = digital
	else:
		data[start:stop, channel] = digital


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	import zarr
	group = zarr.open_group(_writable(store).store, mode="a")[rec_id]
	group.attrs["meta"] = {**group.attrs["meta"], key: value}


def commit(store: Path, message: str) -> str:
	snapshot = _writable(store).commit(message)
	_sessions.pop(Path(store).resolve(), None)
	_changed(store)
	return snapshot


def versions(store: Path) -> list[str]:
	repo = _repo(store)
	return [s.id for s in repo.ancestry(branch="main") if s.parent_id is not None]


def read_at(store: Path, version: str, rec_id: str, start: int | None = None, stop: int | None = None,
			channels: list[int] | None = None) -> np.ndarray:
	return _physical(_root(store, version)[rec_id], start, stop, channels)


def diff(store: Path, a: str, b: str) -> list[str]:
	changes = _repo(store).diff(from_snapshot_id=a, to_snapshot_id=b)
	return sorted({*changes.updated_arrays, *changes.updated_groups, *changes.updated_chunks})


def revert(store: Path, version: str) -> str:
	import zarr
	repo = _repo(store)
	parent = next(s.parent_id for s in repo.ancestry(branch="main") if s.id == version)
	before = zarr.open_group(repo.readonly_session(snapshot_id=parent).store, mode="r")
	session = repo.writable_session("main")
	now = zarr.open_group(session.store, mode="a")
	changes = repo.diff(from_snapshot_id=parent, to_snapshot_id=version)
	for path, chunks in changes.updated_chunks.items():
		old, new = before[path.lstrip("/")], now[path.lstrip("/")]
		for coords in chunks:  # only the chunks the version touched, read as they were
			region = tuple(slice(c * size, (c + 1) * size) for c, size in zip(coords, old.chunks))
			new[region] = old[region]
	for path in changes.updated_groups:
		now[path.lstrip("/")].attrs.put(before[path.lstrip("/")].attrs.asdict())
	snapshot = session.commit(f"revert {version}")
	_changed(store)
	return snapshot
