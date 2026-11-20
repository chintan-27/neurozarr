"""Setup 1 -- neurozarr: Zarr arrays in Icechunk, one repository per subject, versioned
by a dataset manifest pinning one snapshot per subject.

Convert: ``Repo.init`` + ``repo.add(reader)`` + ``commit`` -- the documented path. Out of
the box (DEFAULTS): int16 where the source is 16-bit, chunks of at most 8 MiB / 65,536
samples, and codecs neurozarr picks itself by compressing a few real chunks ("auto").
Read: ``RecordingView.data``, which fetches only the chunks a window touches.
Version: built in. A correction rewrites only the chunks it touches
(``RecordingView.write``); ``commit`` publishes every touched subject at once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (Rec, Unsupported, fresh, matches, reader_for, resolve, save_config,  # noqa: F401
					split_id, zarr_compressors)

NAME = "neurozarr"
VERSIONING = "built in (Icechunk + dataset manifest)"
OPTIONS = {"dtype", "chunk_samples", "codec", "workers", "optimize", "stats_window"}
# optimize: neurozarr's built-in preset ("speed", "balanced", "size"), the compressor and
# level its per-dataset codec choice ("auto") writes with
# stats_window: seconds per window of the per-channel statistics kept beside the data (0: none)
DEFAULTS = {"dtype": "int16", "chunk_samples": "auto", "codec": "auto", "workers": 1, "optimize": "balanced",
			"stats_window": 1.0}

# Open repos, as a user's session holds them: a read-only one for reads, and a writable
# one kept between correct()/edit_metadata() and commit(), where staged changes live.
_readonly: dict[Path, Any] = {}
_writable: dict[Path, Any] = {}


def _repo(store: Path, writable: bool = False) -> Any:
	from neurozarr import Repo
	store = Path(store).resolve()
	cache = _writable if writable else _readonly
	if store not in cache:
		cache[store] = Repo.open(store, mode="a") if writable else Repo.open(store)
	return cache[store]


def _changed(store: Path) -> None:
	"""After a commit or revert: both handles show the old state, so drop them."""
	_readonly.pop(Path(store).resolve(), None)
	_writable.pop(Path(store).resolve(), None)
	_views.clear()


_views: dict[tuple[int, str, str | None], Any] = {}


def _view(repo: Any, rid: str, version: str | None = None) -> Any:
	"""A recording's view straight from its path (``Repo.get``: a binary search in its
	subject's index), kept for the session -- what a user calls, not a listing."""
	key = (id(repo), rid, version)
	if key not in _views:
		_views[key] = repo.get(rid, version=version)
	return _views[key]


def codec_config(config: dict[str, Any]) -> Any:
	"""The config as neurozarr's CodecConfig (shared with setup 5, which must match it)."""
	from neurozarr import CodecConfig
	options: dict[str, Any] = {"dtype": config["dtype"], "stats_window_s": float(config.get("stats_window", 1.0))}
	if config["chunk_samples"] != "auto":  # a sample count sets the chunk, not the byte target
		options.update(max_chunk_samples=int(config["chunk_samples"]), chunk_target_bytes=1 << 40)
	if config["codec"] != "auto":
		options["compressors"] = zarr_compressors(config["codec"])
	return CodecConfig(**options)


def convert(source: Path, store: Path, config: dict[str, Any] | None = None) -> None:
	from neurozarr import Repo
	config = resolve(config, DEFAULTS, OPTIONS)
	repo = Repo.init(fresh(store), codec=codec_config(config))
	repo.add(reader_for(source, optimize=config["optimize"]), workers=config["workers"])
	repo.commit("convert")
	save_config(store, config)


def recordings(store: Path) -> list[Rec]:
	repo = _repo(store)
	out = []
	for sub in repo.subjects():
		for view in repo.subject(sub).recordings():
			n_channels, n_samples = view.array.shape
			out.append(Rec(view.path, n_channels, n_samples, float(view.sfreq)))
	return out


def read(store: Path, rec_id: str, start: int | None = None, stop: int | None = None,
		 channels: list[int] | None = None) -> np.ndarray:
	return _view(_repo(store), rec_id).data(start=start, stop=stop, picks=channels)[0]


def search(store: Path, **entities: str) -> list[str]:
	# the index answers this without opening any recording; the filters go to find() so it
	# prunes subjects (zone maps / Bloom filters). The index spells sub and ses with their
	# prefix; matches() re-checks the hits against the benchmark's own reading of the id.
	filters = {k: f"{k}-{v}" if k in ("sub", "ses") else v for k, v in entities.items()}
	repo = _repo(store)
	return sorted(view.path for view in repo.find(**filters) if matches(view.path, **entities))


def correct(store: Path, rec_id: str, channel: int, start: int, values: np.ndarray) -> None:
	_view(_repo(store, writable=True), rec_id).write(np.asarray(values)[None, :], start=start, picks=[channel])


def edit_metadata(store: Path, rec_id: str, key: str, value: Any) -> None:
	_view(_repo(store, writable=True), rec_id).set_attrs({key: value})


def commit(store: Path, message: str) -> str:
	repo = _repo(store, writable=True)
	version = repo.commit(message)
	_changed(store)
	return version or versions(store)[0]


def versions(store: Path) -> list[str]:
	return [snapshot for snapshot, _, _ in _repo(store).log()]


def read_at(store: Path, version: str, rec_id: str, start: int | None = None, stop: int | None = None,
			channels: list[int] | None = None) -> np.ndarray:
	return _view(_repo(store), rec_id, version).data(start=start, stop=stop, picks=channels)[0]


def diff(store: Path, a: str, b: str) -> list[str]:
	changes = _repo(store).diff(a, b)["subjects"]
	return sorted(f"{sub}: {info.get('status', 'changed')}" for sub, info in changes.items())


def revert(store: Path, version: str) -> str:
	version = _repo(store, writable=True).revert(version)
	_changed(store)
	return version
