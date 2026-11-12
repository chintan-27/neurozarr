"""Setup 2 -- BIDS + DataLad: the original files, versioned with DataLad, as OpenNeuro does.

Convert: copy the dataset as it is, under its own folder name (a folder scan takes subject
labels from folder names, so the copy must keep it), and make the store a DataLad dataset
-- every binary file annexed (content-addressed, whole files), text (JSON, TSV) kept in
git -- then save. The
data is the source, byte for byte; "conversion" is the cost of putting it under DataLad.
Read: mne opens each original file, as a BIDS user's code does (``preload=False``, so a
window reads only its part of the file).
Version: a DataLad save is a git commit. A correction is written into the EDF in place
-- the cheapest edit there is, so the most favourable to this setup -- after
``datalad unlock`` (annexed files are read-only); saving then stores a new copy of the
whole file, as git-annex versions whole files. Only EDF can be corrected in place here;
other formats would need rewriting through a writer, so they raise Unsupported.
Reading an old version checks it out in a git worktree and fetches its content.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from common import (Rec, Unsupported, datalad_diff, datalad_init, datalad_revert, datalad_save,  # noqa: F401
					datalad_unlock, datalad_versions, datalad_worktree, edf_layout, fresh, matches, rec_id,
					resolve, source_items, split_id)

NAME = "bids+datalad"
OPTIONS: set[str] = set()  # nothing to tune: the data is the source files themselves
DEFAULTS: dict[str, Any] = {}
VERSIONING = "DataLad (git + git-annex)"

_opened: dict[Path, dict[str, Rec]] = {}  # per dataset folder: recording id -> its shape


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	resolve(config, DEFAULTS, OPTIONS)  # nothing to tune: the data is the source files
	store = fresh(store)
	shutil.copytree(source, store / Path(source).name)
	datalad_init(store)
	datalad_save(store, "convert")


def _data(store: Path) -> Path:
	"""The dataset folder inside a store (or inside a checkout of an old version)."""
	return next(p for p in Path(store).iterdir() if p.is_dir() and not p.name.startswith("."))


def _recs(folder: Path) -> dict[str, Rec]:
	"""Every recording in a store, listed once per process. Only shapes are kept: an EEGLAB
	.set holding its own data keeps all of it in memory while its Raw is open."""
	from neurozarr.items import Recording
	folder = Path(folder).resolve()
	if folder not in _opened:
		_opened[folder] = {rec_id(i): Rec(rec_id(i), i.raw.info["nchan"], i.raw.n_times, float(i.raw.info["sfreq"]))
						   for i in source_items(_data(folder)) if isinstance(i, Recording)}
	return _opened[folder]


def _scan(store: Path, rid: str) -> Any:
	from neurozarr.items import Recording
	return next(i.raw for i in source_items(_data(store)) if isinstance(i, Recording) and rec_id(i) == rid)


_direct: dict[tuple[Path, str], Any] = {}  # (store, rec id) -> its mne Raw: the last one opened only


def _raw(store: Path, rid: str) -> Any:
	"""A recording's Raw, opened the way a BIDS user opens it: the file found from the
	recording's BIDS name (what pybids/mne-bids do) and opened with the same mne call
	the readers use. Ids that are not BIDS names (folder inputs) fall back to a scan."""
	from neurozarr.readers.filetypes import companions, folder_kind, glob_escape, open_raw, signal_kind
	key = (Path(store).resolve(), rid)
	if key not in _direct:
		sub, ses, _, group = split_id(rid)
		parts = rid.split("/")
		folder = _data(store).joinpath(*parts[:-1])
		stem = "_".join(p for p in (sub, ses, group) if p)
		found = [f for f in folder.glob(f"{glob_escape(stem)}_*")] if folder.is_dir() else []
		taken = set().union(*(companions(f) for f in found if f.is_file()))
		kinds = {f: folder_kind(f) if f.is_dir() else signal_kind(f) for f in found if f not in taken}
		entry = [f for f, kind in kinds.items() if kind is not None and kind.startswith("mne") or kind in ("bti", "nirx")]
		_direct.clear()  # a user reading recording after recording keeps one open, not all of them
		_direct[key] = open_raw(entry[0], kinds[entry[0]]) if len(entry) == 1 else _scan(store, rid)
	return _direct[key]


def _changed(store: Path) -> None:
	_opened.pop(Path(store).resolve(), None)
	for key in [k for k in _direct if k[0] == Path(store).resolve()]:
		del _direct[key]


def recordings(store: Path) -> list[Rec]:
	return list(_recs(store).values())


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	return _raw(store, rec_id).get_data(picks=channels, start=start or 0, stop=stop)


def search(store: Path, **entities: str) -> list[str]:
	# BIDS is searched by file name (what pybids does); ids come from the same names
	return sorted(rid for rid in _recs(store) if matches(rid, **entities))


def _file(store: Path, rid: str) -> Path:
	name = _raw(store, rid).filenames[0]
	if name is None:  # read through neo, from WAV, from a table...: mne has no single file for it
		raise Unsupported(f"{rid}: no single source file to correct in place")
	return Path(name)


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	raw = _raw(store, rec_id)
	path = _file(store, rec_id)
	if path.suffix.lower() != ".edf":
		raise Unsupported(f"{path.name}: only EDF can be corrected in place")
	layout = edf_layout(path)
	signal = layout["labels"].index(raw.ch_names[channel])
	spr = layout["n_samples"][signal]
	extras = raw._raw_extras[0]
	scale = extras["cal"][channel] * extras["units"][channel]
	offset = extras["offsets"][channel] * extras["units"][channel]
	digital = np.round((np.asarray(values) - offset) / scale).astype("<i2")
	datalad_unlock(Path(store).resolve(), path)
	with path.open("r+b") as f:
		i = 0
		while i < len(digital):  # one contiguous run per data record the window crosses
			record, k = divmod(start + i, spr)
			n = min(spr - k, len(digital) - i)
			f.seek(layout["header_bytes"] + record * layout["record_bytes"] + layout["positions"][signal] + 2 * k)
			f.write(digital[i:i + n].tobytes())
			i += n
	_changed(store)


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	path = _file(store, rec_id)
	sidecar = path.with_name(path.name[:-len(path.suffix)] + ".json")
	meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
	meta[key] = value
	sidecar.write_text(json.dumps(meta, indent=1))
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
