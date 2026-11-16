"""What every benchmark setup shares: the contract, the source, and recording ids.

A setup is one module in this folder -- s1_neurozarr.py ... s7_virtual.py -- defining
the same names, so run.py drives all seven through identical steps:

	NAME                                       label used in results
	VERSIONING                                 what versions the store ("built in", "DataLad")
	OPTIONS, DEFAULTS                          what can be tuned, and what users get out of the box
	convert(source, store, config)             build the store from a source dataset
	recordings(store) -> list[Rec]             every recording the store holds
	read(store, rec_id, start, stop, channels) -> ndarray
	                                           samples in physical units, channels x samples
	search(store, **entities) -> list[str]     ids of recordings matching BIDS entities
	correct(store, rec_id, channel, start, values)
	                                           overwrite samples of one channel (staged)
	edit_metadata(store, rec_id, key, value)   set one metadata field of a recording (staged)
	commit(store, message) -> str              record what is staged; returns a version id
	versions(store) -> list[str]               version ids, newest first
	read_at(store, version, rec_id, start, stop, channels) -> ndarray
	diff(store, a, b) -> list[str]             what changed from version a to version b
	revert(store, version) -> str              undo one version with a new one

A setup may keep its store open between calls within one process, as a user's session
would (open once, read many times); run.py measures cold reads in a fresh process, so
those include opening the store. Anything that changes the store drops the open handle.

Every setup reads the source the same way -- neurozarr's own readers, which decode
~50 formats -- so all seven hold the same content and conversion time differs only by
how each writes. An operation a setup cannot do raises Unsupported, which run.py
records as a result rather than hiding.

Recording ids are the BIDS path of the recording, identical in every setup, e.g.
"sub-004/ses-20250326/ieeg/task-ChronicLFP_run-1".

Configuration -- the same keys for every setup, so one tuning procedure covers all of
them (a setup lists in OPTIONS the keys it can vary; absent keys take its DEFAULTS):

	dtype          "float32", or "int16": integer codes with a per-channel scale and
	               offset, wherever the source holds 16-bit samples (else float32)
	chunk_samples  samples per chunk along time, all channels in one chunk; "auto" is
	               what the setup's library or its users' converter does by itself
	codec          None (no compression), or {"name": ..., "level": ..., "shuffle": ...}
	               with name zstd | lz4 | gzip | lzf | blosc-zstd | blosc-lz4 and
	               shuffle byte | bit | none -- each setup maps it onto its library
	workers        conversion processes, one subject at a time each

convert() saves the config it used in the store (config.json), so reads decode with it
and run.py records it with every result.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


class Unsupported(Exception):
	"""The setup cannot do this operation at all (not: it failed)."""


@dataclass(frozen=True)
class Rec:
	id: str
	n_channels: int
	n_samples: int
	sfreq: float


def reader_for(source: Path, **options: Any) -> Any:
	"""BidsReader for a BIDS dataset, SmartReader for any other folder -- what a user
	of neurozarr would pick, and what every setup parses the source with. ``options``
	go to the reader (neurozarr's ``optimize`` preset)."""
	from neurozarr.readers import BidsReader, SmartReader
	source = Path(source)
	return BidsReader(source, **options) if (source / "dataset_description.json").exists() else SmartReader([source], **options)


def source_items(source: Path) -> Iterator[Any]:
	"""The source's items (Recording, Table, Array, Attrs, ExternalFile), in reading order."""
	yield from reader_for(source).read()


def subject_items(source: Path, subject: str | None) -> Iterator[Any]:
	"""One subject's items, or with ``subject=None`` only the dataset-wide ones -- the parts
	a conversion is split into, serial or parallel alike, so both write the same store.
	Readers repeat dataset-wide metadata in every subject's part; it is dropped there,
	since the dataset-wide part writes it (two workers must never write one file)."""
	from neurozarr.items import Attrs
	for item in reader_for(source).for_subject(subject).read():
		path = tuple(item.path) if isinstance(item, Attrs) else (*item.prefix, *item.entities.path())
		if next((p for p in path if p.startswith("sub-")), None) == subject:
			yield item


def subject_of(item: Any) -> str | None:
	from neurozarr.items import Attrs
	path = tuple(item.path) if isinstance(item, Attrs) else (*item.prefix, *item.entities.path())
	return next((p for p in path if p.startswith("sub-")), None)


def session_of(item: Any) -> str | None:
	from neurozarr.items import Attrs
	path = tuple(item.path) if isinstance(item, Attrs) else (*item.prefix, *item.entities.path())
	return next((p for p in path if p.startswith("ses-")), None)


def parts(source: Path, unit: str, workers: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
	"""How a conversion splits: (the part the main process writes first, the parts workers
	write). The split neurozarr's own parallel ingest uses (Repo._ingest_parallel): a reader
	with units -- BidsReader: a recording with its sidecars -- is split into batches of them,
	about 4 x workers in all, each subject's share in proportion to its size; everything
	outside the units (dataset, subject and session metadata, scans tables) is written first.
	A reader without units splits into subjects. ``unit`` is the finest part the format can
	write concurrently: "recording", "session" (NWB: one file per session) or "subject"."""
	from neurozarr.repo import _batches
	reader = reader_for(source)
	has_units = hasattr(reader, "units")
	if unit == "subject" or not has_units:
		return {"kind": "dataset"}, [{"kind": "subject", "subject": s} for s in reader.subjects()]
	units = reader.units()  # [(unit, bytes)], unit = (prefix, sub, ses, datatype, folder, entities)
	if unit == "session":
		sessions: dict[tuple[str, str | None], list[Any]] = {}
		for u, size in units:
			sessions.setdefault((u[1], u[2]), []).append((u, size))
		for item in reader.without_units().read():  # sessions with metadata but no recordings too
			if subject_of(item) is not None:
				sessions.setdefault((subject_of(item), session_of(item)), [])
		return {"kind": "dataset"}, [
			{"kind": "session", "subject": sub, "session": ses, "units": [u for u, _ in us],
			 "size": sum(size for _, size in us)} for (sub, ses), us in sessions.items()]
	by_subject: dict[str, list[tuple[Any, int]]] = {}
	for u, size in units:
		by_subject.setdefault(u[1], []).append((u, size))
	total = sum(size for _, size in units) or 1
	work = [{"kind": "units", "subject": sub, "units": batch, "size": size}
			for sub, us in by_subject.items()
			for batch, size in _batches(us, round(4 * workers * sum(sz for _, sz in us) / total))]
	return {"kind": "outside-units"}, work


def part_items(source: Path, part: dict[str, Any]) -> Iterator[Any]:
	"""The items of one part (see parts)."""
	reader = reader_for(source)
	kind = part["kind"]
	if kind == "dataset":
		yield from subject_items(source, None)
	elif kind == "subject":
		yield from subject_items(source, part["subject"])
	elif kind == "outside-units":
		yield from reader.without_units().read()
	elif kind == "units":
		yield from reader.for_units(part["units"]).read()
	elif kind == "session":  # its recordings, and the metadata and tables of its subject/session
		yield from reader.for_units(part["units"]).read()
		for item in reader.without_units().read():
			if subject_of(item) == part["subject"] and session_of(item) in (None, part["session"]):
				yield item


def in_parts(source: Path, store: Path, config: dict[str, Any], write: Any, unit: str, shared: Any = None) -> None:
	"""Run ``write(source, store, config, part, shared)`` on the first part, then the rest --
	biggest first, in ``config["workers"]`` processes when more than one. Serial runs the
	very same parts one after another, so both write the same store. ``write`` must be
	module-level (it is sent to the workers by name); ``shared`` is anything computed once
	for the whole conversion (setup 5's codec plan), handed to every part."""
	import multiprocessing
	from concurrent.futures import ProcessPoolExecutor
	workers = int(config.get("workers") or 1)
	first, work = parts(source, unit, workers)
	write(source, store, config, first, shared)
	work.sort(key=lambda part: -part.get("size", 0))
	if workers <= 1:
		for part in work:
			write(source, store, config, part, shared)
		return
	with ProcessPoolExecutor(min(workers, len(work)) or 1, mp_context=multiprocessing.get_context("spawn")) as pool:
		for done in [pool.submit(write, source, store, config, part, shared) for part in work]:
			done.result()  # a failed part fails the conversion


def resolve(config: dict[str, Any] | None, defaults: dict[str, Any], options: set[str]) -> dict[str, Any]:
	"""The config a conversion uses: the setup's defaults, overridden by what was asked
	for. Asking for something the setup cannot vary is an error, not silently ignored."""
	config = dict(config or {})
	unknown = set(config) - options
	if unknown:
		raise Unsupported(f"cannot set {', '.join(sorted(unknown))} here (options: {', '.join(sorted(options)) or 'none'})")
	return {**defaults, **config}


def save_config(store: Path, config: dict[str, Any]) -> None:
	(Path(store) / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True))


def load_config(store: Path) -> dict[str, Any]:
	path = Path(store) / "config.json"
	return json.loads(path.read_text()) if path.exists() else {}


SLAB_BYTES = 64 << 20  # float64 bytes of source per mne get_data call -- as neurozarr's writer reads


def slab_samples(n_channels: int, chunk: int) -> int:
	"""Samples to read from the source per call, the same rule in every setup: ~SLAB_BYTES
	of float64, a whole number of chunks (at least one), so no chunk is written in pieces
	(HDF5 then rewrites it, TileDB adds fragments) and no call reads a sliver (mne builds
	the whole time axis on every call: ~36 ms at 10.9M samples)."""
	return chunk * max(1, SLAB_BYTES // (8 * max(1, n_channels) * chunk))


def int16_calibration(raw: Any) -> tuple[Any, Any] | None:
	"""Per-channel (scale, offset) turning int16 codes into physical values, when the source
	holds 16-bit samples -- the rule neurozarr's own writer uses, so every setup packs
	exactly the recordings it packs. None: store float32."""
	import numpy as np
	extras = getattr(raw, "_raw_extras", None)
	if not extras or "cal" not in extras[0] or not np.all(np.asarray(extras[0].get("dtype_byte", 0)) == 2):
		return None
	scale = np.asarray(extras[0]["cal"], dtype=np.float64) * np.asarray(extras[0]["units"], dtype=np.float64)
	offset = np.asarray(extras[0]["offsets"], dtype=np.float64) * np.asarray(extras[0]["units"], dtype=np.float64)
	return (scale, offset) if scale.shape == (raw.info["nchan"],) and np.all(scale != 0) else None


def encode_int16(physical: Any, scale: Any, offset: Any) -> Any:
	"""Physical values (channels x samples) as int16 codes; exact for 16-bit sources."""
	import numpy as np
	return np.round((physical - offset[:, None]) / scale[:, None]).astype(np.int16)


def zarr_compressors(codec: dict[str, Any] | None) -> list[Any]:
	"""The ``codec`` setting as Zarr v3 compressors (``[]``: none). Zarr shuffles only
	inside Blosc, so a shuffle with plain zstd/gzip is refused rather than dropped."""
	from zarr.codecs import BloscCodec, GzipCodec, ZstdCodec
	if codec is None:
		return []
	name, level, shuffle = codec["name"], codec.get("level"), codec.get("shuffle", "none")
	if name.startswith("blosc-"):
		mode = {"byte": "shuffle", "bit": "bitshuffle", "none": "noshuffle"}[shuffle]
		return [BloscCodec(cname=name.removeprefix("blosc-"), clevel=5 if level is None else level, shuffle=mode)]
	if shuffle != "none":
		raise Unsupported("zarr shuffles only inside blosc: use blosc-zstd or blosc-lz4")
	if name == "zstd":
		return [ZstdCodec(level=3 if level is None else level)]
	if name == "gzip":
		return [GzipCodec(level=5 if level is None else level)]
	raise Unsupported(f"zarr has no {name} codec")


def rec_id(item: Any) -> str:
	"""A Recording/Table/Array item's id: its BIDS path, derivatives prefix included."""
	return "/".join((*item.prefix, *item.entities.path()))


def split_id(rid: str) -> tuple[str, str | None, str | None, str]:
	"""(sub, ses, datatype, group) from an item id; ses/datatype/group may be absent (a
	session-level table such as scans has no datatype or group: "sub-01/ses-1")."""
	parts = rid.split("/")
	sub = next(p for p in parts if p.startswith("sub-"))
	ses = next((p for p in parts if p.startswith("ses-")), None)
	rest = parts[parts.index(ses if ses else sub) + 1:]
	return sub, ses, (rest[0] if len(rest) > 1 else None), (rest[-1] if rest else "")


def entities_of(rid: str) -> dict[str, str]:
	"""BIDS entities of a recording id, sub and ses included: {"sub": "004", "task": ...}."""
	sub, ses, _, group = split_id(rid)
	out = {"sub": sub[4:], **({"ses": ses[4:]} if ses else {})}
	for pair in group.split("_"):
		if "-" in pair:
			key, value = pair.split("-", 1)
			out[key] = value
	return out


def matches(rid: str, **entities: str) -> bool:
	have = entities_of(rid)
	return all(have.get(k) == str(v) for k, v in entities.items())


def window(data: Any, start: int | None, stop: int | None, channels: list[int] | None) -> Any:
	"""Cut channels x samples the same way every setup's read() promises."""
	data = data[:, start:stop]
	return data if channels is None else data[channels]


def clean_json(value: Any) -> Any:
	"""Metadata as JSON-safe values (NaN -> None), as every store must hold it."""
	return json.loads(json.dumps(value, default=str).replace("NaN", "null"))


def remove(path: Path) -> None:
	"""Delete a folder, including git-annex's object store, which git-annex makes
	read-only on purpose (files and the folders holding them)."""
	import os
	import stat

	def writable_then_retry(func: Any, target: str, _: Any) -> None:
		os.chmod(os.path.dirname(target), stat.S_IRWXU)
		if os.path.exists(target) and not os.path.islink(target):
			os.chmod(target, stat.S_IRWXU)
		func(target)

	if Path(path).exists() or Path(path).is_symlink():
		shutil.rmtree(path, onexc=writable_then_retry)


def fresh(store: Path) -> Path:
	"""An empty folder at ``store``: every conversion starts from nothing -- including the
	checkouts of old versions DataLad setups leave beside it (see datalad_worktree)."""
	store = Path(store)
	for checkout in store.parent.glob(f"{store.name}@*"):
		remove(checkout)
	remove(store)
	store.mkdir(parents=True)
	return store


def tree_bytes(path: Path) -> int:
	"""Bytes on disk under ``path``, counting each file once (git-annex hardlinks too)."""
	seen: set[int] = set()
	total = 0
	for f in Path(path).rglob("*"):
		if f.is_file() and not f.is_symlink():
			st = f.stat()
			if st.st_ino not in seen:
				seen.add(st.st_ino)
				total += st.st_size
	return total


# --- EDF byte layout, shared by setup 2 (in-place corrections) and 7 (virtual references) --

def edf_layout(path: Path) -> dict[str, Any]:
	"""Byte layout of an EDF/EDF+ file, from its header alone: signal labels, samples per
	data record, each signal's byte position within a record, the record count, and where
	the records start. EDF+ files carry an annotation signal inside every record, which mne
	hides from its channel list -- so positions come from here, never from mne."""
	import numpy as np
	with Path(path).open("rb") as f:
		head = f.read(256)
		if head[:8] != b"0       ":
			raise Unsupported(f"{Path(path).name}: not EDF (BDF's 3-byte samples have no numpy/Zarr dtype)")
		header_bytes, n_records, ns = int(head[184:192]), int(head[236:244]), int(head[252:256])
		signals = f.read(256 * ns)

	def field(start: int, width: int) -> list[str]:
		# each per-signal field is ns entries of `width` bytes, after the fields before it
		return [signals[start * ns + i * width: start * ns + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]

	labels = field(0, 16)
	# label 16, transducer 80, physical dimension 8, physical min/max 8+8, digital min/max
	# 8+8, prefiltering 80, then samples per record 8
	n_samples = [int(x) for x in field(16 + 80 + 8 + 8 + 8 + 8 + 8 + 80, 8)]
	positions = (np.concatenate([[0], np.cumsum(n_samples)[:-1]]) * 2).tolist()
	return {"labels": labels, "n_samples": n_samples, "positions": positions,
			"record_bytes": sum(n_samples) * 2, "n_records": n_records, "header_bytes": header_bytes}


# --- DataLad, shared by the four "format + DataLad" setups ------------------------------
# Used the way OpenNeuro uses it: one DataLad dataset, every non-text file annexed
# (content-addressed, whole files), text kept in git. A version is a git commit.

def _datalad(*args: str, cwd: Path) -> str:
	exe = str(Path(sys.executable).with_name("datalad"))
	done = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True)
	if done.returncode != 0:  # keep what DataLad said: the exit code alone explains nothing
		raise RuntimeError(f"datalad {' '.join(args)} exited {done.returncode}: "
						   f"{(done.stderr or done.stdout).strip()[-800:]}")
	return done.stdout


def git(*args: str, cwd: Path) -> str:
	return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def datalad_init(store: Path) -> None:
	"""Make ``store`` (already holding the converted files) a DataLad dataset."""
	if shutil.which("git-annex") is None:
		raise Unsupported("DataLad needs the git-annex program (e.g. dnf install git-annex)")
	_datalad("create", "--force", "-c", "text2git", ".", cwd=store)


def datalad_save(store: Path, message: str) -> str:
	_datalad("save", "-m", message, cwd=store)
	return git("rev-parse", "HEAD", cwd=store).strip()


def datalad_versions(store: Path) -> list[str]:
	return git("log", "--format=%H", cwd=store).split()


def datalad_diff(store: Path, a: str, b: str) -> list[str]:
	return git("diff", "--name-only", a, b, cwd=store).split()


def datalad_revert(store: Path, version: str) -> str:
	git("revert", "--no-edit", version, cwd=store)
	return git("rev-parse", "HEAD", cwd=store).strip()


def datalad_unlock(store: Path, path: Path) -> None:
	"""Annexed files are read-only symlinks; editing one in place needs an unlock first
	(which copies its content into the working tree)."""
	_datalad("unlock", str(Path(path).relative_to(store)), cwd=store)


def datalad_worktree(store: Path, version: str) -> Path:
	"""A checkout of an old version beside the store, with its annexed content present --
	how a DataLad user reads a past version. Reused if it already exists."""
	# absolute: git runs inside the store, where a relative path would mean somewhere else
	store = Path(store).resolve()
	tree = store.parent / f"{store.name}@{version[:12]}"
	if not tree.exists():
		git("worktree", "add", "--detach", str(tree), version, cwd=store)
		_datalad("get", ".", cwd=tree)
	return tree
