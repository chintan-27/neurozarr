"""Setup 7 -- virtual references: the original files stay where they are; an Icechunk
repository holds, for every chunk of every recording, which file, byte offset and length
to read. Nothing is copied, and the references are versioned by Icechunk.

This is "why convert at all?": index the source files in place and read them through
Zarr. Tools exist for HDF5/NetCDF (VirtualiZarr) and NWB (LINDI); none reads EDF, so the
EDF reference builder is written here, from the EDF header alone:

- an EDF file is a header, then data records; each record holds, for every signal in
  turn, that signal's samples for the record's duration, as little-endian int16;
- so one chunk is one signal x one record, at
  header_bytes + record * record_bytes + (bytes of the signals before it in a record),
  and the array is channels x samples with chunks (1, samples per record);
- samples stay digital (int16); each channel's scale and offset (the header's physical
  and digital ranges, as mne computes them) are stored beside them, and read() applies
  them, so values come back exactly as mne returns them.

What cannot be referenced is reported, not copied in: BDF (3-byte samples have no Zarr
dtype), recordings whose channels have different sample counts per record (one array
needs one chunk shape), and every non-EDF format -- each such recording shows up as
missing in the fidelity check. Tables and metadata are small and are stored in the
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


def _reference(session: Any, item: Any, rid: str, prefix: str, source: Path) -> None:
	"""One recording's virtual array: every (channel, record) chunk pointing into its EDF."""
	import zarr
	raw = item.raw
	path = Path(item.meta["_neurozarr_provenance"]["source"])
	if path.suffix.lower() != ".edf":
		raise Unsupported(f"{path.name}: no virtual reference builder for {path.suffix} (EDF only)")
	layout = edf_layout(path)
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
	scale = (np.array(extras["cal"]) * np.array(extras["units"])).tolist()
	offset = (np.array(extras["offsets"]) * np.array(extras["units"])).tolist()
	group = zarr.open_group(session.store, mode="a").require_group(rid)
	group.attrs.update({"sfreq": float(raw.info["sfreq"]), "ch_names": list(raw.ch_names), "data_scale": scale,
						"data_offset": offset, "meta": clean_json(item.meta)})
	group.create_array("data", shape=(len(rows), raw.n_times), chunks=(1, spr_n), dtype="<i2",
					   compressors=None, fill_value=0)
	location = prefix + str(path.resolve().relative_to(source))
	for record in range(layout["n_records"]):
		start = layout["header_bytes"] + record * layout["record_bytes"]
		for channel, row in enumerate(rows):
			session.store.set_virtual_ref(f"{rid}/data/c/{channel}/{record}", location,
										  offset=start + layout["positions"][row], length=spr_n * 2)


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
			out.append(Rec(path.rsplit("/", 1)[0], node.shape[0], node.shape[1], float(group.attrs["sfreq"])))
	return out


def _physical(group: Any, start: int | None, stop: int | None, channels: list[int] | None) -> np.ndarray:
	rows = slice(None) if channels is None else channels
	digital = np.asarray(group["data"].oindex[rows, slice(start, stop)], dtype=np.float64)
	scale, offset = np.array(group.attrs["data_scale"]), np.array(group.attrs["data_offset"])
	if channels is not None:
		scale, offset = scale[channels], offset[channels]
	return digital * scale[:, None] + offset[:, None]


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	return _physical(_root(store)[rec_id], start, stop, channels)


def search(store: Path, **entities: str) -> list[str]:
	return sorted(r.id for r in recordings(store) if matches(r.id, **entities))


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	import zarr
	group = zarr.open_group(_writable(store).store, mode="a")[rec_id]
	scale, offset = group.attrs["data_scale"][channel], group.attrs["data_offset"][channel]
	digital = np.round((np.asarray(values) - offset) / scale)
	group["data"][channel, start:start + len(values)] = digital.astype(np.int16)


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
