"""Drive every setup through the same steps on the same inputs; one JSON line per result.

	python scripts/bench/setups/run.py [--setups s1_neurozarr,s2_bids_datalad,...]
	    [--inputs bids/bravo,extras/eeg/bdf] [--reps 3] [--out results.jsonl]
	    [--config '{"codec": {"name": "zstd", "level": 3, "shuffle": "byte"}}' | --config tuned]

Without --config every setup runs at its DEFAULTS -- what its users get out of the box.
With it, the same settings go to every setup; one that cannot take a setting records the
conversion as unsupported. --config tuned gives each setup its own pick from tuned.json
(tune.py decide); a setup not listed there runs at its defaults. Every result carries the config the store was built with.

For each input (by default every item of the sample's manifest.tsv) and each setup:

1. convert     build the store; wall time, CPU time, peak memory, bytes on disk
2. fidelity    every recording read back in full and compared with the source as mne
               reads it: largest error relative to the recording's peak, and any
               recording missing or extra
   exact       neurozarr only (../exact.py): the same, with the source parsed without mne,
               pynwb or neurozarr's readers -- EDF from its bytes, NWB through h5py,
               EEGLAB through scipy -- against the stored codes before any scale
3. read        on up to 3 recordings (the largest, then seeded picks): the whole
               recording, a 1 s window, one channel, and a sequential scan in 10 s
               blocks; each cold (OS page cache evicted for store and source) and warm;
               every result checked against the source
4. search      recordings of one task, checked against the source's own list
5. version     a 10 s correction of one channel, committed; reverted; a metadata edit,
               committed; reading the first version; diffing first and last. Time and
               bytes added to the store for each; every read checked
6. crash       (skip with --no-crash) the correction + commit killed at several points (fresh copy of the store
               each time); then: does it open, and does the window read old, new, or
               something else
7. select      neurozarr only (see select_step.py): seconds over an RMS threshold, seconds
               with several such channels, a chained search and epochs around events --
               each against doing the same by reading the data; after the version step,
               the search diffed across versions and updated incrementally
8. statscost   neurozarr only: the conversion again without per-second statistics, for
               what keeping them costs

Each step runs in a fresh process, so peak memory and timings are the step's own and a
setup that crashes takes down only its own step. An operation a setup cannot do is
recorded as unsupported, not skipped silently.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import multiprocessing
import os
import random
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETUPS = ["s1_neurozarr", "s2_bids_datalad", "s3_nwb_datalad", "s4_hdf5_datalad",
		  "s5_zarr_datalad", "s6_tiledb", "s7_virtual"]
TUNED: dict[str, dict[str, Any]] = {k: v for k, v in json.loads((HERE / "tuned.json").read_text()).items() if k[0] != "_"}
RTOL = 1e-6  # relative to each recording's peak: float32 storage; exact formats score ~0
SEED = 0
STEPS = ("fidelity", "exact", "read", "search", "select", "version", "crash", "statscost")  # after convert, which always runs
CRASH_DELAYS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)  # seconds after the commit starts


# --- child-process side ----------------------------------------------------------------

def _init_child() -> None:
	sys.path.insert(0, str(HERE))
	import logging
	import warnings
	warnings.filterwarnings("ignore")
	logging.disable(logging.WARNING)
	import mne
	mne.set_log_level("ERROR")
	import icechunk
	icechunk.set_logs_filter("error")  # as neurozarr does on import: setups 6-7 import icechunk first


def _setup(name: str) -> Any:
	"""A setup's module; ``s1_neurozarr@speed`` names a variant of s1 with its own entry
	in tuned.json (neurozarr's built-in presets); ``s3:<setup>`` the same setup read over
	S3 (s3_read.py)."""
	if name.startswith("s3:"):
		return importlib.import_module("s3_read").adapter(name[len("s3:"):])
	return importlib.import_module(name.split("@")[0])


def _measured(fn: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
	"""Run fn; wall and CPU seconds, and peak memory so far (MB), counting the worker and
	helper processes it ran (git-annex, a pool of encoders) -- not just this process. A
	child's memory is its own peak: the largest process, not their sum."""
	def cpu() -> float:
		me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
		return me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime
	cpu0, t0 = cpu(), time.perf_counter()
	value = fn()
	peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
	return value, {"seconds": time.perf_counter() - t0, "cpu_seconds": cpu() - cpu0, "peak_mb": peak / 1024}


def _evict(*paths: Path) -> None:
	"""Drop these files from the OS page cache (no root needed): the next read is cold."""
	for root in paths:
		for f in ([root] if root.is_file() else root.rglob("*")):
			if f.is_file() and not f.is_symlink():
				try:
					fd = os.open(f, os.O_RDONLY)
					os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
					os.close(fd)
				except OSError:
					pass


def _source_raws(source: Path) -> Iterator[tuple[str, Any]]:
	"""Each source recording as mne reads it, with its recording id -- the reference. One at
	a time: an EEGLAB .set holding its own data keeps all of it in memory once opened."""
	from common import rec_id, source_items
	from neurozarr.items import Recording
	return ((rec_id(i), i.raw) for i in source_items(source) if isinstance(i, Recording))


WINDOW = 1 << 25  # values per compared window (256 MB as float64): a Neuropixels series is tens of GB


def _windows(raw: Any) -> list[tuple[int, int]]:
	step = max(1, WINDOW // max(1, raw.info["nchan"]))
	return [(a, min(raw.n_times, a + step)) for a in range(0, raw.n_times, step)]


def _err_peak(got: np.ndarray, want: np.ndarray) -> tuple[float, float]:
	"""(largest error, reference peak) of one block. A missing value (NaN -- an eye
	tracker's blinks) must be missing in the same places; it is not an error there."""
	got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
	if got.shape != want.shape or not np.array_equal(np.isnan(got), np.isnan(want)):
		return float("inf"), 0.0
	present = ~np.isnan(want)
	if not present.any():
		return 0.0, 0.0
	return float(np.abs(got[present] - want[present]).max()), float(np.abs(want[present]).max())


def _rel(parts: Any) -> float:
	"""Largest error relative to the reference's peak, over blocks compared one at a time."""
	err, peak = 0.0, 0.0
	for e, p in parts:
		err, peak = max(err, e), max(peak, p)
	return err / peak if peak else err


def _rel_err(got: np.ndarray, want: np.ndarray) -> float:
	return _rel([_err_peak(got, want)])


def step_convert(setup: str, source: str, store: str, config: dict[str, Any] | None) -> dict[str, Any]:
	from common import load_config, tree_bytes
	_, m = _measured(lambda: _setup(setup).convert(Path(source), Path(store), config))
	return {**m, "bytes": tree_bytes(Path(store)), "source_bytes": tree_bytes(Path(source)),
			"config_used": load_config(Path(store))}


def step_fidelity(setup: str, source: str, store: str) -> dict[str, Any]:
	mod = _setup(setup)
	shapes = {r.id: (r.n_channels, r.n_samples) for r in mod.recordings(Path(store))}
	have = set(shapes)
	worst, bad, want = 0.0, [], set()
	for rid, raw in _source_raws(Path(source)):
		want.add(rid)
		if rid not in have:
			continue
		err = float("inf") if shapes[rid] != (raw.info["nchan"], raw.n_times) else \
			_rel(_err_peak(mod.read(Path(store), rid, start=a, stop=b), raw[:, a:b][0]) for a, b in _windows(raw))
		worst = max(worst, err)
		if err > RTOL:
			bad.append(f"{rid}: {err:.1e}")
	return {"recordings": len(want), "missing": sorted(set(want) - have), "extra": sorted(have - set(want)),
			"max_rel_err": worst, "over_tolerance": bad, "ok": not bad and have >= want}


def step_exact(setup: str, source: str, store: str) -> dict[str, Any]:
	if not setup.startswith("s1_neurozarr"):
		from common import Unsupported
		raise Unsupported("checked for neurozarr's stores only")
	sys.path.insert(0, str(HERE.parent))
	import exact
	from neurozarr import Repo
	repo, rows = Repo.open(store), []
	for rid, path, meta in exact.recordings(Path(source)):
		try:
			rows.append({"rec": rid, **exact.check(repo.get(rid), path, meta)})
		except exact.NotChecked as exc:
			rows.append({"rec": rid, "ok": None, "why": str(exc)})
		except Exception as exc:  # noqa: BLE001 -- one recording's failure, reported
			rows.append({"rec": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
	checked = [r for r in rows if r["ok"] is not None]
	return {"recordings": len(rows), "checked": len(checked),
			"identical": sum(r.get("values_differ") == 0 for r in checked),
			"max_rel_err": max((r.get("max_rel_err", 0.0) for r in checked), default=None),
			"not_checked": sorted({r["why"] for r in rows if r["ok"] is None}),
			"failed": [r for r in checked if not r["ok"]][:20], "ok": all(r["ok"] for r in checked) and bool(checked)}


def step_read(setup: str, source: str, store: str, rid: str, op: str, cache: str) -> dict[str, Any]:
	mod = _setup(setup)
	raw = next(raw for r, raw in _source_raws(Path(source)) if r == rid)
	n, sfreq = raw.n_times, raw.info["sfreq"]
	rng = random.Random(f"{SEED}:{rid}")
	if op == "full":
		args, want = {}, None  # compared window by window: the whole reference would double the memory
	elif op == "window":
		size = max(1, int(sfreq))
		start = rng.randrange(0, max(1, n - size))
		args, want = {"start": start, "stop": start + size}, raw.get_data(start=start, stop=start + size)
	elif op == "channel":
		args, want = {"channels": [0]}, raw.get_data(picks=[0])
	elif op == "scan":
		block = max(1, int(10 * sfreq))
		args, want = {"block": block}, None
	else:
		raise ValueError(op)

	def run() -> Any:
		if op == "scan":  # sequential pass in 10 s blocks: keeps only per-channel sums
			sums = np.zeros(raw.info["nchan"])
			for s in range(0, n, args["block"]):
				sums += np.nansum(mod.read(Path(store), rid, start=s, stop=min(n, s + args["block"])), axis=1)
			return sums
		return mod.read(Path(store), rid, **args)

	if cache == "cold":
		_evict(Path(store), Path(source))
	else:
		run()  # warm-up: the measured call finds everything cached
	got, m = _measured(run)
	if op == "full":
		err = float("inf") if np.shape(got) != (raw.info["nchan"], n) else \
			_rel(_err_peak(got[:, a:b], raw[:, a:b][0]) for a, b in _windows(raw))
	else:
		if op == "scan":
			want = sum(np.nansum(raw[:, a:b][0], axis=1) for a, b in _windows(raw))
		err = _rel_err(got, want)
	# bool(): a numpy bool is written to JSON as the text "True"
	return {**m, "rel_err": err, "ok": bool(err <= (RTOL * max(1, n) if op == "scan" else RTOL))}


def step_search(setup: str, source: str, store: str, entities: dict[str, str]) -> dict[str, Any]:
	from common import matches
	mod = _setup(setup)
	want = sorted(r for r, _ in _source_raws(Path(source)) if matches(r, **entities))
	got, m = _measured(lambda: mod.search(Path(store), **entities))
	return {**m, "found": len(got), "ok": sorted(got) == want}


def _correction(mod: Any, store: Path, rid: str) -> tuple[int, int, np.ndarray, np.ndarray]:
	"""A 10 s window of channel 0 and the values that will replace it: the same channel's
	samples from elsewhere in the recording (real samples, so exact steps of an int16
	recording), chosen to differ from the window -- else "did it change?" is unanswerable."""
	from common import Unsupported
	rec = next(r for r in mod.recordings(store) if r.id == rid)
	size = min(max(1, int(10 * rec.sfreq)), rec.n_samples // 2)
	start = rec.n_samples // 3
	original = mod.read(store, rid, start=start, stop=start + size, channels=[0])[0]
	for other in (0, rec.n_samples - size, rec.n_samples // 2, rec.n_samples // 6):
		values = mod.read(store, rid, start=other, stop=other + size, channels=[0])[0]
		if values.shape == original.shape and not np.array_equal(values, original):
			return start, start + size, original, values
	raise Unsupported(f"{rid}: channel 0 is the same everywhere, so a correction can't be seen")


def step_version(setup: str, store: str, rid: str) -> list[dict[str, Any]]:
	"""The whole versioning sequence in one process: staged changes live in the setup's
	session between an edit and its commit, as they would for a user."""
	from common import Unsupported, tree_bytes
	mod = _setup(setup)
	store_p = Path(store)
	start, stop, original, corrected = _correction(mod, store_p, rid)
	results: list[dict[str, Any]] = []

	def op(name: str, fn: Callable[[], Any], check: Callable[[Any], bool] | None = None) -> Any:
		before = tree_bytes(store_p)
		try:
			value, m = _measured(fn)
		except Unsupported as exc:
			results.append({"op": name, "unsupported": str(exc)})
			return None
		except Exception as exc:  # noqa: BLE001 -- a failure is a result too
			results.append({"op": name, "error": f"{type(exc).__name__}: {exc}"[:400]})
			return None
		results.append({"op": name, **m, "bytes_added": tree_bytes(store_p) - before,
						**({"ok": bool(check(value))} if check else {})})
		return value

	v0 = mod.versions(store_p)[0]
	staged = len(results)
	op("correct", lambda: mod.correct(store_p, rid, 0, start, corrected))
	if "unsupported" in results[staged] or "error" in results[staged]:
		# nothing was changed, so there is nothing to commit, read back or revert -- and
		# "reverting" an empty commit would undo whatever came before it
		results += [{"op": name, "skipped": "no correction to commit"}
					for name in ("commit_correction", "read_corrected", "revert_correction", "read_reverted")]
	else:
		v1 = op("commit_correction", lambda: mod.commit(store_p, "correct 10 s of one channel"))
		op("read_corrected", lambda: mod.read(store_p, rid, start=start, stop=stop, channels=[0])[0],
		   lambda got: _rel_err(got, corrected) <= RTOL)
		if v1 and v1 != v0:
			op("revert_correction", lambda: mod.revert(store_p, v1))
			op("read_reverted", lambda: mod.read(store_p, rid, start=start, stop=stop, channels=[0])[0],
			   lambda got: _rel_err(got, original) <= RTOL)
	op("edit_metadata", lambda: mod.edit_metadata(store_p, rid, "bench_note", "edited"))
	op("commit_metadata", lambda: mod.commit(store_p, "edit one metadata field"))
	op("read_first_version", lambda: mod.read_at(store_p, v0, rid, start=start, stop=stop, channels=[0])[0],
	   lambda got: _rel_err(got, original) <= RTOL)
	latest = mod.versions(store_p)[0]
	# changes only if something was committed: an empty diff is right when nothing was
	op("diff_first_last", lambda: mod.diff(store_p, v0, latest),
	   lambda changes: (len(changes) > 0) == (latest != v0))
	return results


def crash_child(setup: str, store: str, rid: str, start: int, values_file: str) -> None:
	"""Run in its own process and killed from outside: a correction, then its commit."""
	_init_child()
	mod = _setup(setup)
	values = np.load(values_file)
	mod.correct(Path(store), rid, 0, start, values)
	print("committing", flush=True)  # the parent's clock for the kill starts here
	mod.commit(Path(store), "correction killed partway")


def step_crash_check(setup: str, store: str, rid: str, start: int, stop: int, original_file: str,
					 values_file: str) -> dict[str, Any]:
	mod = _setup(setup)
	original, values = np.load(original_file), np.load(values_file)
	try:
		got = mod.read(Path(store), rid, start=start, stop=stop, channels=[0])[0]
	except Exception as exc:  # noqa: BLE001
		return {"outcome": "unreadable", "detail": f"{type(exc).__name__}: {exc}"[:300]}
	state = "old" if _rel_err(got, original) <= RTOL else "new" if _rel_err(got, values) <= RTOL else "mixed"
	return {"outcome": state, "versions": len(mod.versions(Path(store)))}


# --- parent side -----------------------------------------------------------------------

def _child(fn: Callable[..., Any], *args: Any, timeout: float | None = 3600) -> Any:
	pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=_init_child)
	try:
		return pool.submit(fn, *args).result(timeout=timeout)
	except TimeoutError:
		for proc in list(pool._processes.values()):  # else shutdown() waits for the step to finish anyway
			proc.kill()
		raise
	finally:
		pool.shutdown(wait=True, cancel_futures=True)


def _safe(fn: Callable[..., Any], *args: Any, timeout: float | None = 3600) -> dict[str, Any]:
	from concurrent.futures.process import BrokenProcessPool
	sys.path.insert(0, str(HERE))
	from common import Unsupported
	try:
		return _child(fn, *args, timeout=timeout)
	except Unsupported as exc:
		return {"unsupported": str(exc)}
	except BrokenProcessPool:
		return {"error": "process crashed"}
	except Exception as exc:  # noqa: BLE001
		return {"error": traceback.format_exception_only(exc)[-1].strip()[:400]}


def run(setups: list[str], inputs: list[str], sample: Path, work: Path, out: Path, reps: int,
		config: dict[str, Any] | str | None = None, crash: bool = True,
		steps: frozenset[str] = frozenset(STEPS)) -> None:
	with out.open("a") as sink:
		def emit(**record: Any) -> None:
			sink.write(json.dumps(record, default=str) + "\n")
			sink.flush()
			flag = "UNSUPPORTED" if "unsupported" in record else "ERROR" if "error" in record else \
				"skipped" if "skipped" in record else \
				"ok" if record.get("ok", True) else "MISMATCH"
			seconds = f"{record['seconds']:.4f}s" if "seconds" in record else ""
			note = record.get("error") or record.get("unsupported") or record.get("outcome") or ""
			if "finished_before_kill" in record:
				note = f"{note} ({'commit finished first' if record['finished_before_kill'] else 'killed mid-commit'})"
				if record.get("child_error"):
					note = f"{note} CHILD FAILED: {record['child_error']}"
				note = f"{note}; retry -> {record.get('retry_outcome')}" + (
					f" RETRY FAILED: {record['retry_error']}" if record.get("retry_error") else "")
			label = f"{record.get('op', '')} {record.get('cache', '')}".strip()
			print(f"{record['setup']:<16} {record['input']:<24} {record['step']:<9} {label:<20} "
				  f"{flag:<11} {seconds:<11} {str(note)[:90]}", flush=True)

		for name in inputs:
			source = sample / name
			for setup in setups:
				store = work / setup / name.replace("/", "__")
				mine = TUNED.get(setup) if config == "tuned" else config
				base = {"setup": setup, "input": name, "config": mine or "defaults"}
				# conversion and fidelity scale with the dataset: only the job's own time limit bounds them
				converted = _safe(step_convert, setup, str(source), str(store), mine, timeout=None)
				emit(**base, step="convert", **converted)
				if "error" in converted or "unsupported" in converted:
					_discard(store)
					continue
				if "fidelity" in steps:
					fidelity = _safe(step_fidelity, setup, str(source), str(store), timeout=None)
					emit(**base, step="fidelity", **fidelity)
				if "exact" in steps and setup.startswith("s1_neurozarr"):
					emit(**base, step="exact", **_safe(step_exact, setup, str(source), str(store), timeout=None))
				recs = _safe(_recordings, setup, str(store))
				if not isinstance(recs, list) or not recs:
					_discard(store)
					continue
				targets = _targets(recs)
				for rid, n_samples in (targets if "read" in steps else []):
					for op in ("full", "window", "channel", "scan"):
						for cache in ("cold", "warm"):
							for rep in range(reps):
								emit(**base, step="read", op=op, rec=rid, cache=cache, rep=rep,
									 **_safe(step_read, setup, str(source), str(store), rid, op, cache))
				if "statscost" in steps and setup.startswith("s1_neurozarr"):
					bare = store.parent / f"{store.name}@nostats"
					plain = {**(mine or {}), "stats_window": 0}
					emit(**base, step="statscost", op="convert without per-second statistics",
						 **_safe(step_convert, setup, str(source), str(bare), plain, timeout=None))
					_discard(bare)
				if "search" in steps:
					# by subject (every dataset has one), and by task where the recording names one
					entities = _entities(targets[0][0])
					queries = [{"sub": entities["sub"]}] + ([{"task": entities["task"]}] if "task" in entities else [])
					for query in queries:
						for rep in range(reps):
							emit(**base, step="search", op=" ".join(f"{k}={v}" for k, v in query.items()), rep=rep,
								 **_safe(step_search, setup, str(source), str(store), query))
				limits = _select(setup, store, base, emit, reps) if "select" in steps else None
				first = _safe(_latest_version, setup, str(store)) if limits else None
				if "version" in steps:
					versioned = _safe(step_version, setup, str(store), targets[0][0])
					for result in versioned if isinstance(versioned, list) else [versioned]:
						emit(**base, step="version", rec=targets[0][0], **result)
				if limits and isinstance(first, str) and "version" in steps:
					import select_step
					caches = store.parent / f"{store.name}@results"
					for how in ("diff", "incremental"):
						emit(**base, step="select", op=how, **_safe(select_step.versions, setup, str(store), limits, how,
																	   str(caches), first))
				if crash and "crash" in steps:
					_crash(setup, store, targets[0][0], base, emit)
				_discard(store)


def _latest_version(setup: str, store: str) -> str:
	return str(_setup(setup).versions(Path(store))[0])


def _select(setup: str, store: Path, base: dict[str, Any], emit: Callable[..., None], reps: int) -> dict[str, Any] | None:
	"""The select step (select_step.py); returns its thresholds, or None if unsupported."""
	sys.path.insert(0, str(HERE))
	import select_step
	limits = _safe(select_step.thresholds, setup, str(store))
	emit(**base, step="select", op="thresholds", **limits)
	if "error" in limits or "unsupported" in limits:
		return None
	truth = str(store.parent / f"{store.name}@truth.json")
	for cache in ("cold", "warm"):  # once each: it reads every recording in full
		if cache == "cold":
			_evict(store)
		emit(**base, step="select", op="read_everything", cache=cache,
			 **_safe(select_step.truth, setup, str(store), limits, truth, timeout=None))
	for op in ("segments", "windows", "chain"):
		for cache in ("cold", "warm"):
			for rep in range(reps):
				if cache == "cold":
					_evict(store)
				else:
					_safe(select_step.search, setup, str(store), op, limits, truth)  # warm-up
				emit(**base, step="select", op=op, cache=cache, rep=rep,
					 **_safe(select_step.search, setup, str(store), op, limits, truth))
	for cache in ("cold", "warm"):
		for rep in range(reps):
			sums = {}
			for how in ("loop", "plan"):
				if cache == "cold":
					_evict(store)
				else:
					_safe(select_step.epochs, setup, str(store), how)
				result = _safe(select_step.epochs, setup, str(store), how)
				sums[how] = result.get("checksum")
				if how == "plan":  # the same numbers as the loop read
					result["ok"] = sums["plan"] is not None and sums["plan"] == sums["loop"]
				emit(**base, step="select", op=f"epochs_{how}", cache=cache, rep=rep, **result)
	Path(truth).unlink(missing_ok=True)
	return {k: v for k, v in limits.items() if k.startswith("rms_")}


def _discard(store: Path) -> None:
	"""A store and its version checkouts, once measured: a job keeps one store on disk at a time."""
	from common import remove
	remove(store)
	for checkout in store.parent.glob(f"{store.name}@*"):
		remove(checkout)


def _recordings(setup: str, store: str) -> list[tuple[str, int]]:
	return [(r.id, r.n_samples * r.n_channels) for r in _setup(setup).recordings(Path(store))]


def _targets(recs: list[tuple[str, int]]) -> list[tuple[str, int]]:
	"""The largest recording, then up to two more picked with a fixed seed."""
	largest = max(recs, key=lambda r: r[1])
	rest = sorted(r for r in recs if r != largest)
	return [largest] + random.Random(SEED).sample(rest, min(2, len(rest)))


def _entities(rid: str) -> dict[str, str]:
	sys.path.insert(0, str(HERE))
	from common import entities_of
	return entities_of(rid)


def _crash(setup: str, store: Path, rid: str, base: dict[str, Any], emit: Callable[..., None]) -> None:
	"""Kill a correction's commit at each delay, then retry it, the way a user would after
	a crash. Every trial gets its own copy of the store and its own local state folder
	(neurozarr keeps staging per store path, outside the store), so no trial sees another's."""
	from common import remove
	window = _safe(_crash_window, setup, str(store), rid)
	if "error" in window or "unsupported" in window:
		emit(**base, step="crash", **window)
		return
	probe = _safe(_can_correct, setup, str(store), rid, window["start"])
	if "unsupported" in probe or "error" in probe:  # the correction itself is impossible here
		emit(**base, step="crash", **probe)
		return
	files = store.parent / f"{store.name}.crash"
	if files.exists():
		remove(files)
	files.mkdir()
	np.save(files / "original.npy", np.array(window["original"]))
	np.save(files / "values.npy", np.array(window["values"]))

	def child(trial: Path, env: dict[str, str]) -> subprocess.Popen[str]:
		return subprocess.Popen([sys.executable, __file__, "--crash-child", setup, str(trial), rid,
								 str(window["start"]), str(files / "values.npy")],
								stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
								start_new_session=True)  # its own process group: a crash takes git-annex too

	def failure(proc: subprocess.Popen[str]) -> str:
		if proc.returncode in (0, -signal.SIGKILL):
			return ""
		assert proc.stderr is not None
		lines = proc.stderr.read().strip().splitlines()
		return lines[-1][:300] if lines else f"exit {proc.returncode}"

	def check(trial: Path, env: dict[str, str]) -> dict[str, Any]:
		saved = os.environ.copy()
		os.environ.update(env)  # the checking process sees the trial's own local state
		try:
			return _safe(step_crash_check, setup, str(trial), rid, window["start"], window["stop"],
						 str(files / "original.npy"), str(files / "values.npy"))
		finally:
			os.environ.clear()
			os.environ.update(saved)

	for i, delay in enumerate(CRASH_DELAYS):
		trial = files / f"trial{i}"
		shutil.copytree(store, trial, symlinks=True)
		env = {**os.environ, "XDG_STATE_HOME": str(files / f"state{i}")}
		proc = child(trial, env)
		assert proc.stdout is not None
		started = proc.stdout.readline().strip() == "committing"  # blocks until the commit begins
		time.sleep(delay)
		finished = proc.poll() is not None
		if not finished:  # the whole group, as a crash would: helpers left running kept writing to the store
			os.killpg(proc.pid, signal.SIGKILL)
		proc.wait()
		after = check(trial, env)
		retry = child(trial, env)  # the user runs the same correction again
		retry.wait()
		recovered = check(trial, env)
		child_error, retry_error = failure(proc), failure(retry)  # each reads its stderr once
		emit(**base, step="crash", op=f"kill@{delay * 1000:g}ms", commit_started=started,
			 finished_before_kill=finished, child_exit=proc.returncode,
			 **({"child_error": child_error} if child_error else {}), **after,
			 retry_outcome=recovered.get("outcome"), **({"retry_error": retry_error} if retry_error else {}))
		remove(trial)  # one copy on disk at a time
		remove(files / f"state{i}")
	remove(files)


def _can_correct(setup: str, store: str, rid: str, start: int) -> dict[str, Any]:
	"""Whether this setup can correct this recording at all, tried on a scratch copy."""
	from common import remove
	scratch = Path(store).parent / f"{Path(store).name}.probe"
	remove(scratch)
	shutil.copytree(store, scratch, symlinks=True)
	try:
		mod = _setup(setup)
		values = mod.read(scratch, rid, start=start, stop=start + 1, channels=[0])[0]
		mod.correct(scratch, rid, 0, start, values)
		return {}
	finally:
		remove(scratch)


def _crash_window(setup: str, store: str, rid: str) -> dict[str, Any]:
	start, stop, original, values = _correction(_setup(setup), Path(store), rid)
	return {"start": start, "stop": stop, "original": original.tolist(), "values": values.tolist()}


def _default_inputs(sample: Path, tier: str) -> list[str]:
	"""Every manifest item of one tier: "coverage" (every file type) or "tuning"."""
	with open(sample / "manifest.tsv") as f:
		return [row["path"] for row in csv.DictReader(f, delimiter="\t") if row.get("tier", "coverage") == tier]


if __name__ == "__main__":
	if len(sys.argv) > 1 and sys.argv[1] == "--crash-child":
		_, _, setup_name, store_arg, rid_arg, start_arg, values_arg = sys.argv
		crash_child(setup_name, store_arg, rid_arg, int(start_arg), values_arg)
		sys.exit(0)
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--setups", default=",".join(SETUPS))
	ap.add_argument("--inputs", help="comma-separated paths under the sample (default: every item of --tier)")
	ap.add_argument("--tier", default="coverage", choices=["coverage", "tuning"])
	ap.add_argument("--sample", type=Path, default=ROOT / ".bench_scratch/sampler")
	ap.add_argument("--work", type=Path, default=ROOT / ".bench_scratch/setups")
	ap.add_argument("--out", type=Path, default=ROOT / ".bench_scratch/setups/results.jsonl")
	ap.add_argument("--reps", type=int, default=3)
	ap.add_argument("--no-crash", action="store_true",
					help="skip the crash test (it copies the store: run it on small inputs only)")
	ap.add_argument("--config", type=lambda v: v if v == "tuned" else json.loads(v),
					help="JSON settings for every setup, or 'tuned' (default: each one's DEFAULTS)")
	ap.add_argument("--steps", default=",".join(STEPS),
					help="steps after convert, comma-separated (default: all): " + ",".join(STEPS))
	a = ap.parse_args()
	a.work.mkdir(parents=True, exist_ok=True)
	run(a.setups.split(","), a.inputs.split(",") if a.inputs else _default_inputs(a.sample, a.tier),
		a.sample, a.work, a.out, a.reps, a.config, crash=not a.no_crash, steps=frozenset(a.steps.split(",")))
