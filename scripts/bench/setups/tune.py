"""Tune one setup: every configuration of its grid on the tuning recordings, then pick.

	python scripts/bench/setups/tune.py sweep s4_hdf5_datalad [--reps 3] [--out tune_s4.jsonl]
	python scripts/bench/setups/tune.py decide tune_s1.jsonl tune_s3.jsonl ...

sweep -- each configuration of GRIDS[setup], in a seeded random order, converts every
tuning dataset (the sample's tuning/ part, recordings kept out of the evaluation), then
on every tuning recording measures, cold and warm, ``reps`` times: the whole recording,
a 1 s and a 10 s window at seeded offsets, one channel, and a sequential scan in 10 s
blocks -- each result checked against the source. Plus conversion time and store size.
One JSON line per measurement. The store is deleted before the next configuration.

decide -- per setup, the rule fixed before any measurement: among configurations whose
store is within 10% of the smallest and whose conversion is within 2x of the fastest,
the one whose worst read slowdown is smallest. If none is within both, the size limit
stays and the conversion limit widens just enough to admit the first that fits.
Conversion is timed ``reps`` times per dataset (the median counts), the source evicted each time. A read's slowdown is its median time over
the fastest configuration's, per workload and recording, times under 5 ms counted as 5 ms; a configuration's worst is the
largest of those, over every workload and recording -- the config that is never badly
slow for anyone.

Every setup gets the same search budget: 2 dtypes x 4 chunk sizes x its library's 3
strongest codecs = 24 configurations. Setup 5 (plain Zarr, the control) is not swept --
it runs with setup 1's choice; setups 2 and 7 have nothing to tune. Conversion
parallelism changes no stored byte: every configuration converts with WORKERS workers.

Every read gets a fresh session (every handle reopened, so no library cache carries over);
"cold" also evicts the OS page cache for store and source, "warm" leaves it as the cold read
did. Not a fresh process (one process per recording measures all of its
reads): ~700 processes per setup instead of ~20,000. A whole-recording read is skipped
when its float64 copy would exceed 2 GB; the scan reads such a recording in full anyway.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import itertools
import json
import multiprocessing
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402  (the shared measurement helpers: eviction, comparison, timing)

SEED = 0
FLOOR = 0.005  # s: read times below this count as this in decide
FULL_READ_LIMIT = 2 << 30  # bytes of float64 a whole-recording read may build
DTYPES = ["int16", "float32"]
CHUNKS = [4096, 16384, 65536, 262144]
BLOSC_ZSTD_BYTE = {"name": "blosc-zstd", "level": 5, "shuffle": "byte"}
BLOSC_ZSTD_BIT = {"name": "blosc-zstd", "level": 5, "shuffle": "bit"}
BLOSC_LZ4_BIT = {"name": "blosc-lz4", "level": 5, "shuffle": "bit"}
CODECS = {  # each library's three strongest
	"s1_neurozarr": [BLOSC_ZSTD_BYTE, BLOSC_ZSTD_BIT, BLOSC_LZ4_BIT],
	"s3_nwb_datalad": [{"name": "gzip", "level": 4, "shuffle": "byte"}, BLOSC_ZSTD_BIT, BLOSC_LZ4_BIT],
	"s4_hdf5_datalad": [{"name": "gzip", "level": 4, "shuffle": "byte"}, BLOSC_ZSTD_BIT, BLOSC_LZ4_BIT],
	"s6_tiledb": [{"name": "zstd", "level": 3, "shuffle": "byte"}, {"name": "zstd", "level": 3, "shuffle": "bit"},
				  {"name": "lz4", "level": 5, "shuffle": "bit"}],
}
WORKERS = 8  # conversion parallelism in every configuration (the job's cores); reads stay serial
FIXED = {  # set the same in every configuration of a setup, never part of the search
	"s3_nwb_datalad": {"chunk_cache_mb": 64},  # generous: HDF5's 1 MiB default is smaller than a chunk
	"s4_hdf5_datalad": {"chunk_cache_mb": 64},
}


def grid(setup: str) -> list[dict[str, Any]]:
	return [{"dtype": d, "chunk_samples": c, "codec": k, "workers": WORKERS, **FIXED.get(setup, {})}
			for d, c, k in itertools.product(DTYPES, CHUNKS, CODECS[setup])]


def tuning_inputs(sample: Path) -> list[str]:
	with open(sample / "manifest.tsv") as f:
		return [row["path"] for row in csv.DictReader(f, delimiter="\t") if row.get("tier") == "tuning"]


# --- child side: all of one recording's reads ------------------------------------------

def measure_recording(setup: str, source: str, store: str, rid: str, reps: int) -> list[dict[str, Any]]:
	"""Every read workload on one recording, cold and warm, ``reps`` times, each checked."""
	from common import rec_id, source_items
	from neurozarr.items import Recording
	raw = next(i.raw for i in source_items(Path(source)) if isinstance(i, Recording) and rec_id(i) == rid)
	n, n_ch, sfreq = raw.n_times, raw.info["nchan"], raw.info["sfreq"]
	rng = random.Random(f"{SEED}:{rid}")
	ops: list[tuple[str, dict[str, Any]]] = []
	if n * n_ch * 8 <= FULL_READ_LIMIT:
		ops.append(("full", {}))
	for seconds in (1, 10):
		size = min(n, max(1, int(seconds * sfreq)))
		start = rng.randrange(0, max(1, n - size))
		ops.append((f"window{seconds}s", {"start": start, "stop": start + size}))
	ops += [("channel", {"channels": [0]}), ("scan", {"block": max(1, int(10 * sfreq))})]
	want = {}  # the source's answer to each workload, read once
	for name, args in ops:
		if name == "scan":  # per-channel sums, block by block: never the whole recording in memory
			want[name] = sum(np.nansum(raw.get_data(start=s, stop=min(n, s + args["block"])), axis=1)
							 for s in range(0, n, args["block"]))
		else:
			want[name] = raw.get_data(picks=args.get("channels"), start=args.get("start", 0), stop=args.get("stop"))
	results = []
	for rep in range(reps):
		for name, args in ops:
			for cache in ("cold", "warm"):
				# a fresh session either way (the reload drops every open handle and the
				# library's own chunk cache); cold also evicts the OS page cache, warm reads
				# what the cold read just left in it. A warm read in the same session measured
				# the library's cache answering a repeated request -- sub-ms, not a workload.
				mod = importlib.reload(importlib.import_module(setup))
				if cache == "cold":
					run._evict(Path(store), Path(source))

				def read() -> Any:
					if name == "scan":
						sums = np.zeros(n_ch)
						for s in range(0, n, args["block"]):
							sums += np.nansum(mod.read(Path(store), rid, start=s, stop=min(n, s + args["block"])), axis=1)
						return sums
					return mod.read(Path(store), rid, **args)

				got, m = run._measured(read)
				err = run._rel_err(got, want[name])
				tol = run.RTOL * max(1, n) if name == "scan" else run.RTOL
				results.append({"rec": rid, "op": name, "cache": cache, "rep": rep, **m, "rel_err": err,
								"ok": bool(err <= tol), "n_channels": n_ch, "n_samples": n, "sfreq": sfreq})
	return results


def recording_ids(setup: str, store: str) -> list[str]:
	return [r.id for r in importlib.import_module(setup).recordings(Path(store))]


# --- parent side -----------------------------------------------------------------------

def sweep(setup: str, sample: Path, work: Path, out: Path, reps: int, only: int | None = None,
		  inputs: list[str] | None = None) -> None:
	from common import remove
	configs = grid(setup)
	order = list(range(len(configs)))
	random.Random(SEED).shuffle(order)  # seeded: drift over a long job doesn't line up with the grid
	inputs = inputs or tuning_inputs(sample)
	with out.open("a") as sink:
		def emit(**record: Any) -> None:
			sink.write(json.dumps(record, default=str) + "\n")
			sink.flush()

		for index in order[:only]:
			config = configs[index]
			label = {"setup": setup, "config_index": index, "config": config}
			print(f"=== {setup} config {index}: {json.dumps(config)}", flush=True)
			for name in inputs:
				store = work / setup / name.replace("/", "__")
				for conv_rep in range(reps):  # timed reps times, the source evicted each time
					run._evict(sample / name)
					converted = run._safe(run.step_convert, setup, str(sample / name), str(store), config)
					emit(**label, input=name, step="convert", rep=conv_rep, **converted)
					if "error" in converted or "unsupported" in converted:
						break
				if "error" in converted or "unsupported" in converted:
					print(f"   {name}: {converted.get('error') or converted.get('unsupported')}", flush=True)
					continue
				print(f"   {name}: converted in {converted['seconds']:.1f} s, {converted['bytes'] / 1e6:.1f} MB", flush=True)
				ids = run._safe(recording_ids, setup, str(store))
				for rid in ids if isinstance(ids, list) else []:
					measured = run._safe(measure_recording, setup, str(sample / name), str(store), rid, reps)
					for result in measured if isinstance(measured, list) else [measured]:
						emit(**label, input=name, step="read", **result)
				remove(store)
				for checkout in store.parent.glob(f"{store.name}@*"):
					remove(checkout)


def decide(files: list[Path]) -> None:
	rows = [json.loads(line) for f in files for line in open(f)]
	for setup in sorted({r["setup"] for r in rows}):
		mine = [r for r in rows if r["setup"] == setup]
		configs = {r["config_index"]: r["config"] for r in mine}
		runs: dict[tuple[int, str], list[float]] = {}
		stored: dict[tuple[int, str], int] = {}
		for r in mine:
			if r["step"] == "convert" and "seconds" in r:
				runs.setdefault((r["config_index"], r["input"]), []).append(r["seconds"])
				stored[(r["config_index"], r["input"])] = r["bytes"]
		size = {c: sum(b for (k, _), b in stored.items() if k == c) for c in configs}
		conv = {c: sum(statistics.median(v) for (k, _), v in runs.items() if k == c) for c in configs}  # per input
		times: dict[tuple[int, str, str, str], list[float]] = {}
		wrong: dict[int, int] = {c: 0 for c in configs}
		for r in mine:
			if r["step"] == "read" and "seconds" in r:
				times.setdefault((r["config_index"], r["rec"], r["op"], r["cache"]), []).append(r["seconds"])
				wrong[r["config_index"]] += not r["ok"]
		# under FLOOR, a ratio is timer noise: 1 ms vs 0.1 ms is not a 10x slowdown anyone sees
		median = {k: max(FLOOR, statistics.median(v)) for k, v in times.items()}
		workloads = {k[1:] for k in median}
		fastest = {w: min(median[(c, *w)] for c in configs if (c, *w) in median) for w in workloads}
		worst = {c: max((median[(c, *w)] / fastest[w] for w in workloads if (c, *w) in median and fastest[w] > 0),
						default=float("inf")) for c in configs}
		complete = [c for c in configs if all((c, *w) in median for w in workloads) and not wrong[c]]
		quickest = min(conv[x] for x in complete)
		small = [c for c in complete if size[c] <= 1.10 * min(size[x] for x in complete)]
		limit = 2.0
		feasible = [c for c in small if conv[c] <= limit * quickest]
		if not feasible and small:
			# fixed before measuring: no configuration within both limits -> keep the size limit
			# and widen the conversion limit only as far as the first one that fits needs
			limit = min(conv[c] for c in small) / quickest
			feasible = [c for c in small if conv[c] <= limit * quickest]
		print(f"== {setup}: {len(configs)} configurations, {len(complete)} complete and correct, "
			  f"{len(feasible)} within the size and conversion limits (conversion limit {limit:.2f}x)")
		for c in sorted(configs, key=lambda c: (c not in feasible, worst[c])):
			mark = "CHOSEN" if feasible and c == min(feasible, key=lambda x: (worst[x], size[x])) else \
				"" if c in feasible else "out: " + ("incomplete/wrong" if c not in complete else
													  "size" if c not in small else "conversion")
			print(f"   [{c:>2}] worst slowdown {worst[c]:6.2f}x  {size[c] / 1e6:9.1f} MB  convert {conv[c]:7.1f} s  "
				  f"{json.dumps(configs[c]):<95} {mark}")


if __name__ == "__main__":
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	sub = ap.add_subparsers(dest="command", required=True)
	s = sub.add_parser("sweep")
	s.add_argument("setup", choices=sorted(CODECS))
	s.add_argument("--sample", type=Path, default=run.ROOT / ".bench_scratch/sampler")
	s.add_argument("--work", type=Path, default=run.ROOT / ".bench_scratch/tuning")
	s.add_argument("--out", type=Path)
	s.add_argument("--reps", type=int, default=3)
	s.add_argument("--only", type=int, help="first N configurations of the seeded order (a quick check)")
	s.add_argument("--inputs", help="comma-separated tuning inputs (default: all of tuning/)")
	d = sub.add_parser("decide")
	d.add_argument("files", type=Path, nargs="+")
	a = ap.parse_args()
	if a.command == "sweep":
		a.work.mkdir(parents=True, exist_ok=True)
		sweep(a.setup, a.sample, a.work, a.out or a.work / f"tune_{a.setup}.jsonl", a.reps, a.only,
			  a.inputs.split(",") if a.inputs else None)
	else:
		decide(a.files)
