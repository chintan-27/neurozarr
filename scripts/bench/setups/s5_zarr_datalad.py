"""Setup 5 -- plain Zarr + DataLad: neurozarr's own layout, codecs and chunks in plain
Zarr folders (one per subject), with no Icechunk, versioned with DataLad.

This is the control for what Icechunk adds. Conversion uses neurozarr's own ``Writer``
pointed at a plain ``zarr.storage.LocalStore`` instead of an Icechunk session, and reads
use neurozarr's own views -- so everything but the versioning layer is identical to
setup 1, and the difference between the two is what Icechunk costs and gives. For the
same reason it takes setup 1's options and maps them the same way (s1.codec_config):
whatever setup 1 is tuned to, this runs with too.

Version: DataLad, with every chunk file its own annexed file. A correction rewrites only
the chunk files it touches (after ``datalad unlock`` of just those -- unlocking the whole
array would copy every chunk), so a version stores those chunks -- chunk-level versioning
without Icechunk, paid for in the number of files git-annex has to track.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (Rec, Unsupported, datalad_diff, datalad_init, datalad_revert, datalad_save,  # noqa: F401
					datalad_unlock, datalad_versions, datalad_worktree, fresh, in_parts, matches, part_items,
					reader_for, resolve, save_config, split_id, subject_of)
from s1_neurozarr import DEFAULTS, OPTIONS, codec_config

NAME = "zarr+datalad"
VERSIONING = "DataLad (git + git-annex)"

_opened: dict[Path, dict[str, Any]] = {}  # folder -> rec id -> neurozarr RecordingView


class _PlainSession:
	"""neurozarr's Writer only ever uses ``session.store``: this is all it takes to point it
	at a plain Zarr store instead of an Icechunk session."""

	def __init__(self, store: Any) -> None:
		self.store = store


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	config = resolve(config, DEFAULTS, OPTIONS)
	store = fresh(store)
	# the codec plan neurozarr would pick, probed once for the whole conversion as it does
	plan = reader_for(source, optimize=config["optimize"]).codec_plan(codec_config(config)) if config["codec"] == "auto" else None
	in_parts(source, store, config, _write, unit="recording", shared=plan)
	save_config(store, config)
	datalad_init(store)
	datalad_save(store, "convert")


def _write(source: Path, store: Path, config: dict[str, Any], part: dict[str, Any], plan: Any) -> None:
	"""One part (see common.parts) into the plain Zarr folders it touches: each subject's
	own, and "_dataset" for dataset-wide metadata -- routed as Repo routes items."""
	import zarr
	from neurozarr import Writer
	from neurozarr.items import Attrs
	codec = codec_config(config)
	writers: dict[str, Writer] = {}

	def writer(repo_id: str) -> Writer:
		if repo_id not in writers:
			store_ = zarr.storage.LocalStore(str(Path(store) / repo_id))
			writers[repo_id] = Writer(_PlainSession(store_), codec)  # type: ignore[arg-type]
			writers[repo_id].plan = plan
		return writers[repo_id]

	for item in part_items(source, part):
		sub = subject_of(item)
		if isinstance(item, Attrs):  # within a subject's folder its path starts after the subject
			writer(sub or "_dataset").add_attrs(Attrs(tuple(p for p in item.path if p != sub), item.attrs))
		else:
			writer(sub).dispatch(item, "error")
	for w in writers.values():
		w._flush()  # no commit to flush the batched nodes: do it here


def _views(folder: Path) -> dict[str, Any]:
	import zarr
	from neurozarr.read import RecordingView, views_in
	folder = Path(folder).resolve()
	if folder not in _opened:
		found = {}
		for sub_dir in sorted(p for p in folder.glob("sub-*") if p.is_dir()):
			root = zarr.open_group(store=zarr.storage.LocalStore(str(sub_dir)), mode="r")
			for view in views_in(root, base_path=sub_dir.name):
				if isinstance(view, RecordingView):
					found[view.path] = view
		_opened[folder] = found
	return _opened[folder]


_direct: dict[tuple[Path, str], Any] = {}  # (folder, rec id) -> its view, opened by path


def _view(folder: Path, rid: str) -> Any:
	"""One recording's view, opened straight from its path -- no walk over the store."""
	import zarr
	from neurozarr.read import RecordingView, views_at
	folder = Path(folder).resolve()
	if (folder, rid) not in _direct:
		sub = split_id(rid)[0]
		root = zarr.open_group(store=zarr.storage.LocalStore(str(folder / sub)), mode="r")
		group = root[rid[len(sub) + 1:]]
		_direct[folder, rid] = next(v for v in views_at(group, rid) if isinstance(v, RecordingView))
	return _direct[folder, rid]


def _changed(store: Path) -> None:
	_opened.pop(Path(store).resolve(), None)
	for key in [k for k in _direct if k[0] == Path(store).resolve()]:
		del _direct[key]


def recordings(store: Path) -> list[Rec]:
	return [Rec(rid, v.array.shape[0], v.array.shape[1], float(v.sfreq)) for rid, v in _views(store).items()]


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	return _view(store, rec_id).data(start=start, stop=stop, picks=channels)[0]


def search(store: Path, **entities: str) -> list[str]:
	return sorted(rid for rid in _views(store) if matches(rid, **entities))


def _group(store: Path, rec_id: str) -> Any:
	"""The recording's group, writable, in its subject's plain Zarr folder."""
	import zarr
	sub = split_id(rec_id)[0]
	root = zarr.open_group(store=zarr.storage.LocalStore(str(Path(store) / sub)), mode="a")
	return root["/".join(p for p in rec_id.split("/") if p != sub)]


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	group = _group(store, rec_id)
	data = group["data"]
	meta = group.attrs.asdict()
	values = np.asarray(values, dtype=np.float64)
	if data.dtype == np.int16:  # stored as int16 steps: physical = data * scale + offset
		values = np.round((values - meta["data_offset"][channel]) / meta["data_scale"][channel])
	# unlock exactly the chunk files this write lands in (zarr v3 keys: data/c/<i>/<j>)
	time_chunk = data.chunks[1]
	channel_chunk = channel // data.chunks[0]
	sub = split_id(rec_id)[0]
	folder = Path(store).resolve() / sub / "/".join(p for p in rec_id.split("/") if p != sub)
	for t in range(start // time_chunk, (start + len(values) - 1) // time_chunk + 1):
		chunk = folder / "data" / "c" / str(channel_chunk) / str(t)
		if chunk.exists() or chunk.is_symlink():
			datalad_unlock(Path(store).resolve(), chunk)
	data[channel, start:start + len(values)] = values.astype(data.dtype)
	_changed(store)


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	group = _group(store, rec_id)  # attributes live in zarr.json, which DataLad keeps in git
	group.attrs[key] = value
	_changed(store)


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

