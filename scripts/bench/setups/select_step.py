"""The ``select`` step: neurozarr's search over what is inside recordings, against doing the
same by reading the data. Only neurozarr has a catalog of channels, events and per-second
statistics; every other setup records the step as unsupported.

Each op runs in a fresh process (run.py's _safe), cold (the store's files evicted from the
OS page cache) and warm, and its answer is checked against the slow way:

- ``truth``      one pass reading every recording (in bounded blocks), computing each
                 channel's RMS over every second and over the whole recording: the
                 baseline "read everything" time, and the reference answers below
- ``segments``   seconds of one channel with RMS above a threshold: repo.select.segments
- ``windows``    seconds with 3 or more such channels: repo.select.windows
- ``chain``      channels with RMS above a threshold, then their recordings: a chained search
- ``epochs``     1 s windows around events of the most common kind: a read plan's load()
                 against the per-event view.data() loop, same numbers
- ``diff``       (after the version step) the segments search diffed between the first and
                 the last version, against searching both versions from scratch
- ``incremental``the same search at the last version with the first version's result
                 cached: only the changed subjects are searched again

Thresholds come from the catalog (a high quantile of the channels' per-second RMS), so a
search matches a small share of seconds whatever the dataset; they are recorded.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import Unsupported

SECONDS_QUANTILE = 99.5  # threshold: this percentile of the channels' highest per-second RMS
CROWD_QUANTILE = 95.0  # for seconds with several such channels: a lower one, or there are none
CHANNEL_QUANTILE = 99.0  # and of the channels' whole-recording RMS
CROWD = 3  # windows: seconds with at least this many channels over the threshold
EPOCHS_MAX = 2000  # events read around, at most (the first recordings' events, in path order)
BLOCK_BYTES = 256 * 1024 * 1024  # truth pass: samples read at a time, as float64
TOLERANCE = 1e-5  # per-second statistics are float32: a value this close to the threshold may go either way


def supported(setup: str) -> None:
	if not setup.startswith("s1_neurozarr"):
		raise Unsupported("no catalog of channels, events or per-second statistics")


def _repo(store: str, cache_dir: str | None = None) -> Any:
	os.environ["NEUROZARR_RESULT_CACHE"] = "1" if cache_dir else "0"
	if cache_dir:
		os.environ["XDG_CACHE_HOME"] = cache_dir
	from neurozarr import Repo
	return Repo.open(store)


def thresholds(setup: str, store: str) -> dict[str, float]:
	"""From the catalog: per-second and whole-recording RMS thresholds."""
	supported(setup)
	repo = _repo(store)
	frame = repo.select.channels().df
	if "data.window_rms_max" not in frame or frame["data.window_rms_max"].isna().all():
		raise Unsupported("this store has no per-second statistics")
	return {"rms_per_second": _between(frame["data.window_rms_max"], SECONDS_QUANTILE),
			"rms_crowd": _between(frame["data.window_rms_max"], CROWD_QUANTILE),
			"rms_channel": _between(frame["data.rms"], CHANNEL_QUANTILE),
			"channels": int(len(frame)), "recordings": int(frame["recording"].nunique())}


def _between(values: Any, quantile: float) -> float:
	"""A threshold at this percentile, moved halfway to the next value above it: saturated
	channels share one RMS exactly, and a threshold on it makes every one of them a tie."""
	known = np.unique(np.asarray(values, dtype=float)[np.isfinite(np.asarray(values, dtype=float))])
	cut = float(np.percentile(known, quantile))
	above = known[known > cut]
	return (cut + float(above[0])) / 2 if above.size else cut


def truth(setup: str, store: str, limits: dict[str, float], out: str) -> dict[str, Any]:
	"""Read every recording, block by block; keep the answers the searches must give."""
	supported(setup)
	repo = _repo(store)
	started = time.perf_counter()
	seconds, near, channels, near_channels, crowded, crowd_near = [], [], [], [], [], []
	read_bytes = 0
	for view in repo.find():
		stats = view.meta.get("_neurozarr_stats") or {}
		width = int(stats.get("window_samples") or round(view.sfreq))
		n_ch, n = view.shape
		step = max(width, (BLOCK_BYTES // (8 * n_ch)) // width * width)
		squares = np.zeros(n_ch)
		for start in range(0, n, step):
			x, _ = view.data(start=start, stop=min(n, start + step))
			read_bytes += x.nbytes
			squares += np.einsum("ij,ij->i", x, x, dtype=np.float64)  # a float32 recording: summed in 64 bits
			k = -(-x.shape[1] // width)
			padded = np.full((n_ch, k * width), np.nan)
			padded[:, :x.shape[1]] = x
			rms = np.sqrt(np.nanmean(padded.reshape(n_ch, k, width) ** 2, axis=2))
			over = rms > limits["rms_per_second"]
			close = np.abs(rms - limits["rms_per_second"]) <= TOLERANCE * limits["rms_per_second"]
			first = start // width
			seconds += [(view.path, int(c), first + int(w)) for c, w in zip(*np.nonzero(over))]
			near += [(view.path, int(c), first + int(w)) for c, w in zip(*np.nonzero(close))]
			loud = rms > limits["rms_crowd"]
			crowded += [(view.path, first + int(w)) for w in np.nonzero(loud.sum(axis=0) >= CROWD)[0]]
			crowd_near += [(view.path, first + int(w)) for w in np.nonzero(
				(np.abs(rms - limits["rms_crowd"]) <= TOLERANCE * limits["rms_crowd"]).any(axis=0))[0]]
		rms_all = np.sqrt(squares / n)
		channels += [(view.path, int(c)) for c in np.nonzero(rms_all > limits["rms_channel"])[0]]
		near_channels += [(view.path, int(c)) for c in
						  np.nonzero(np.abs(rms_all - limits["rms_channel"]) <= TOLERANCE * limits["rms_channel"])[0]]
	took = time.perf_counter() - started
	Path(out).write_text(json.dumps({"segments": seconds, "near": near, "windows": crowded, "channels": channels,
									 "near_channels": near_channels, "crowd_near": crowd_near}))
	return {"seconds": took, "bytes_read": read_bytes, "segments": len(seconds), "windows": len(crowded),
			"channels": len(channels)}


def _load_truth(path: str) -> dict[str, set[Any]]:
	found = json.loads(Path(path).read_text())
	return {k: {tuple(v) for v in vals} for k, vals in found.items()}


def search(setup: str, store: str, op: str, limits: dict[str, float], truth_file: str) -> dict[str, Any]:
	"""One search, timed; its answer checked against the reading pass."""
	supported(setup)
	from neurozarr import channel, segment
	repo = _repo(store)
	started = time.perf_counter()
	if op == "segments":
		got = set(repo.select.segments(segment.data.rms > limits["rms_per_second"]).ids)
	elif op == "windows":
		got = set(repo.select.windows(segment.count(segment.data.rms > limits["rms_crowd"]) >= CROWD).ids)
	elif op == "chain":
		chain = repo.select.channels(channel.data.rms > limits["rms_channel"])
		got = set(chain.ids)
		chain.recordings().ids  # and up to their recordings: the chained part
	else:
		raise ValueError(op)
	took = time.perf_counter() - started
	want = _load_truth(truth_file)
	expected = want["channels" if op == "chain" else op]
	# a value a hair from the threshold may land either side (float32 statistics, sums in
	# another order): only those may differ -- a second, the window it is in, a channel
	disputed = {"segments": want["near"], "windows": want["crowd_near"],
				"chain": want["near_channels"]}[op]
	wrong = (got ^ expected) - disputed
	return {"seconds": took, "found": len(got), "expected": len(expected), "wrong": len(wrong), "ok": not wrong}


def epochs(setup: str, store: str, how: str) -> dict[str, Any]:
	"""Windows from 0.2 s before to 0.8 s after each event of the most common kind."""
	supported(setup)
	from neurozarr import event
	from neurozarr.units import s
	repo = _repo(store)
	frame = repo.select.events().df
	column = "trial_type" if "trial_type" in frame and frame["trial_type"].notna().any() else \
		"value" if "value" in frame and frame["value"].notna().any() else None
	if column is None or frame.empty:
		raise Unsupported("this dataset has no events")
	kind = frame[column].value_counts().index[0]
	picked = frame[frame[column] == kind].head(EPOCHS_MAX)
	started = time.perf_counter()
	if how == "plan":
		keep = frozenset((r, int(i)) for r, i in zip(picked["recording"], picked["index"]))
		plan = repo.select.events(event[column] == kind)._variant(keep=keep).around(-0.2 * s, 0.8 * s)
		arrays = plan.load().arrays
		explained = plan.explain()
		extra = {"chunks": explained.chunks, "window_chunk_reads": explained.uses,
				 "stored_bytes": explained.stored_bytes, "decoded_bytes": explained.decoded_bytes}
	else:
		arrays, extra = [], {}
		views = {}
		for path, onset in zip(picked["recording"], picked["onset"]):
			view = views.setdefault(path, repo.get(path))
			a = round((float(onset) - 0.2) * view.sfreq)
			b = a + round(view.sfreq)
			x, _ = view.data(start=max(0, a), stop=min(view.shape[1], b))
			out = np.full((view.shape[0], b - a), np.nan)
			out[:, max(0, a) - a:max(0, a) - a + x.shape[1]] = x
			arrays.append(out)
	took = time.perf_counter() - started
	digest = float(sum(np.nansum(a) for a in arrays))  # the two ways must read the same numbers
	return {"seconds": took, "windows": len(arrays), "kind": f"{column}={kind}", "checksum": digest, **extra}


def versions(setup: str, store: str, limits: dict[str, float], how: str, cache_dir: str, first: str) -> dict[str, Any]:
	"""After the version step: the segments search across ``first`` (the version before
	the version step) and the last version."""
	supported(setup)
	from neurozarr import segment
	from neurozarr.chain import Selection
	Selection._CACHE_FROM = 0.0  # keep every result, however quick: this measures reusing it
	repo = _repo(store, cache_dir if how == "incremental" else None)
	last = repo.log()[0][0]
	if first == last:
		raise Unsupported("only one version")
	chain = lambda sel: sel.segments(segment.data.rms > limits["rms_per_second"])  # noqa: E731
	if how == "diff":
		started = time.perf_counter()
		d = chain(repo.select.at(first)).diff(last)
		took = time.perf_counter() - started
		scratch = time.perf_counter()
		a, b = set(chain(repo.select.at(first)).ids), set(chain(repo.select.at(last)).ids)
		both = time.perf_counter() - scratch
		ok = set(d.added.ids) == b - a and set(d.removed.ids) == a - b and set(d.changes) <= a & b
		return {"seconds": took, "scratch_seconds": both, "added": len(d.added), "removed": len(d.removed),
				"changed": len(d.changes), "subjects_searched": d.compared, "subjects": d.subjects, "ok": ok}
	chain(repo.select.at(first)).ids  # cached at the first version (a run before this one)
	fresh = _repo(store, cache_dir)
	started = time.perf_counter()
	got = chain(fresh.select.at(last)).ids
	took = time.perf_counter() - started
	os.environ["NEUROZARR_RESULT_CACHE"] = "0"
	want = chain(_repo(store).select.at(last)).ids
	return {"seconds": took, "found": len(got), "ok": got == want}
