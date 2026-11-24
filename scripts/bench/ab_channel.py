"""Why a cold one-channel read of a DANDI 000397 recording is slower from neurozarr than
from plain Zarr with the same reader (1.26 against 0.56 s, Nov 23), while warm it is
faster (0.30 against 0.49 s). One recording, both stores, cold and warm, alternating;
each read in a fresh process with the store's files evicted from the page cache.

	python scripts/bench/ab_channel.py <dandi000397 dir> <work dir> [--file sub-Pt03/...nwb] [--reps 5]

Variants of neurozarr's read (only the reader changes; one store):
- ``threads=N``  decode pool of N threads (default: the CPU count); plain Zarr keeps 32
                 chunk requests in flight
And a time breakdown of each neurozarr read: opening the recording, loading manifests,
parsing every chunk ref (done past 1/16 of the chunks looked up), and the rest.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "setups"), str(HERE.parent)]
CONFIG = {"dtype": "int16", "chunk_samples": 16384, "codec": "auto", "optimize": "balanced", "workers": 8}


def measure(setup: str, store: str, rid: str, cache: str, threads: int) -> dict[str, float]:
	"""One read of channel 0, in this (fresh) process."""
	import numpy as np
	from run import _evict
	if cache == "cold":
		_evict(Path(store))
	from concurrent.futures import ThreadPoolExecutor

	from neurozarr import direct, read
	if threads:
		read._POOL = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ab")
	spent = {"manifests": 0.0, "all_refs": 0.0}

	def timed(name: str, fn):  # type: ignore[no-untyped-def]
		def inner(*a, **k):  # type: ignore[no-untyped-def]
			t = time.perf_counter()
			try:
				return fn(*a, **k)
			finally:
				spent[name] += time.perf_counter() - t
		return inner
	direct._manifest = timed("manifests", direct._manifest)
	direct.Refs._every = timed("all_refs", direct.Refs._every)
	mod = __import__(setup)

	def once() -> float:
		t = time.perf_counter()
		x = mod.read(Path(store), rid, channels=[0])
		assert np.isfinite(x).all()
		return time.perf_counter() - t
	if cache == "warm":
		once()
		spent.update(manifests=0.0, all_refs=0.0)
	return {"seconds": once(), **spent}


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("source", type=Path)
	ap.add_argument("work", type=Path)
	ap.add_argument("--file", default="sub-Pt03/sub-Pt03_ecephys.nwb")
	ap.add_argument("--reps", type=int, default=5)
	ap.add_argument("--threads", default="0,32,64")  # 0: neurozarr's default (the CPU count)
	ap.add_argument("--measure", nargs=5, help=argparse.SUPPRESS)
	a = ap.parse_args()
	if a.measure:
		setup, store, rid, cache, threads = a.measure
		print(json.dumps(measure(setup, store, rid, cache, int(threads))))
		return

	from run import step_convert
	src = a.work / "src"
	target = src / a.file
	if not target.exists():  # a one-recording dandiset: just this file
		target.parent.mkdir(parents=True, exist_ok=True)
		target.symlink_to((a.source / a.file).resolve())
	stores = {s: a.work / s for s in ("s1_neurozarr", "s5_zarr_datalad")}
	for setup, store in stores.items():
		if not (store / ".converted").exists():
			print(setup, "convert", step_convert(setup, str(src), str(store), CONFIG), flush=True)
			(store / ".converted").touch()
	mod = __import__("s1_neurozarr")
	recs = [r.id for r in mod.recordings(stores["s1_neurozarr"])]
	rid = next((r for r in recs if "Raw" in r), recs[0])
	print("recording", rid, flush=True)

	runs = [("s5_zarr_datalad", 0)] + [("s1_neurozarr", int(t)) for t in a.threads.split(",")]
	for rep in range(a.reps):
		for cache in ("cold", "warm"):
			for setup, threads in runs:  # alternating, so drift hits every variant alike
				out = subprocess.run([sys.executable, __file__, str(a.source), str(a.work), "--measure",
									  setup, str(stores[setup]), rid, cache, str(threads)],
									 capture_output=True, text=True)
				row = {"setup": setup, "threads": threads or len(os.sched_getaffinity(0)), "cache": cache, "rep": rep}
				try:
					row.update(json.loads(out.stdout.strip().splitlines()[-1]))
				except (IndexError, json.JSONDecodeError):
					row["error"] = out.stderr[-500:]
				print(json.dumps(row), flush=True)


if __name__ == "__main__":
	main()
