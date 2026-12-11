"""Why a cold 1 s window read from neurozarr is slower than from its plain Zarr control on
HiPerGator (CHB-MIT, job 54518879: 12.7 against 8.3 ms; warm 4.6 against 1.7 ms, with
neurozarr's warm reads ranging 1.4 to 10.4 ms) when on a laptop SSD the two are equal (9.0
against 9.2 ms, same harness, same settings).

The rerun's own reads (run.step_read: same recordings, same random windows), each in a
fresh process as there, the two stores alternating. Per read, also: garbage collections
during the timed call and the time they took, threads alive, and the node's load. A second
pass freezes the garbage collector before the timed call (gc.freeze), the same for both.

Job 54856572 ruled the GC out (it ran in 1 of 90 cold neurozarr reads; freezing it did not
help) and found the extra was CPU time, ~10 ms. The one thing neurozarr's cold path does that
plain Zarr's does not is import neurozarr._snapstore. Arm "nz_pre" imports it before the timer
starts (--arms nz nz_pre plain --no-freeze-pass).

Job 54888606 ruled that out too (cold 21.3 against 21.5 ms; plain 9.8). --profile: every read
also records its page faults and context switches (getrusage, whole process), and odd reps run
the timed call under cProfile, keeping each function that took >= 0.1 ms -- where the 10 ms go.
It was a failed import retried per call on Python 3.12 (fixed in 7b8ca85; check run 55131995).

Whole probe recordings then varied up to 3x between runs of the same code (DANDI 000397, jobs
54518878 and 55150840), CPU time with them: one read builds a 64-96 GB array. --op full reads
whole recordings, and arm "touch" fills a NumPy array of the same shape with no format at all
(np.ones). Each timed call also records user and kernel CPU time, and, with its result still in
memory, how much of the process sits in 2 MB pages and on which NUMA node -- a node's memory, not
the format, if touch swings with the reads.

Job 55260711 (4 nodes): user CPU flat (15-16 s), kernel CPU 7-15 s for neurozarr and 4-17 s for
touch -- the node's memory. The kernel's own counters now say why: per timed call, the node's
memory compactions and 2 MB page allocations and fallbacks (/proc/vmstat, the whole node), and
this job's time stalled on memory (its cgroup's memory.pressure, where the node has cgroup v2).

	python scripts/bench/window_ab.py <chbmit dir> <work dir> <out.jsonl> [--reps 30] [--recs ...]
"""
import argparse
import cProfile
import gc
import json
import os
import pstats
import resource
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "setups"), str(HERE)]
CONFIG = {"dtype": "int16", "chunk_samples": 16384, "codec": "auto", "optimize": "balanced", "workers": 8}  # chbmit, tuned
RECS = ["sub-chb04/eeg/run-27", "sub-chb14/eeg/run-11", "sub-chb15/eeg/run-17"]  # the rerun's three
SETUPS = {"nz": "s1_neurozarr", "nz_pre": "s1_neurozarr", "plain": "s5_zarr_datalad", "touch": "s1_neurozarr"}
STORE = {"nz": "nz", "nz_pre": "nz", "plain": "plain", "touch": "nz"}  # nz_pre reads the nz store; touch takes its shape


def _memory() -> dict:
	"""This process's resident memory, the part in 2 MB pages, and MB on each NUMA node."""
	out: dict = {}
	try:
		for line in open("/proc/self/smaps_rollup"):
			k, _, v = line.partition(":")
			if k in ("Rss", "AnonHugePages"):
				out[f"{k}_mb"] = int(v.split()[0]) / 1024
		numa: dict = {}
		for line in open("/proc/self/numa_maps"):
			kb = next((int(t.split("=")[1]) for t in line.split() if t.startswith("kernelpagesize_kB=")), 4)
			for t in line.split():
				if t[0] == "N" and "=" in t:
					n, pages = t[1:].split("=")
					numa[n] = numa.get(n, 0) + int(pages) * kb / 1024
		out["numa_mb"] = {k: round(v) for k, v in sorted(numa.items())}
	except OSError:  # not Linux
		pass
	return out


_VMSTAT = ("compact_stall", "compact_fail", "compact_success", "thp_fault_alloc", "thp_fault_fallback")


def _kernel() -> dict:
	"""Node-wide compaction and 2 MB page counters, and this cgroup's memory stall time (us)."""
	out: dict = {}
	try:
		for line in open("/proc/vmstat"):
			k, v = line.split()
			if k in _VMSTAT:
				out[k] = int(v)
		cg = open("/proc/self/cgroup").read().split("\n")[0].split(":", 2)[2]
		for line in open(f"/sys/fs/cgroup{cg}/memory.pressure"):  # some/full ... total=<us>
			kind, *fields = line.split()
			out[f"psi_{kind}_us"] = int(fields[-1].split("=")[1])
	except (OSError, IndexError):  # cgroup v1, or not Linux: what was read so far
		pass
	return out


def _cpu_nodes() -> list[str]:
	"""The NUMA nodes of the CPUs this process may run on."""
	mine, nodes = os.sched_getaffinity(0), []
	for d in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
		cpus = set()
		for part in (d / "cpulist").read_text().strip().split(","):
			lo, _, hi = part.partition("-")
			cpus |= set(range(int(lo), int(hi or lo) + 1))
		if cpus & mine:
			nodes.append(d.name.removeprefix("node"))
	return nodes


def measure(setup: str, source: str, store: str, rid: str, cache: str, freeze: bool, preload: bool = False, profile: bool = False,
			op: str = "window", touch: bool = False) -> dict:
	"""One run.step_read in this (fresh) process, with the GC watched during the timed call."""
	import run
	if preload:
		import neurozarr._snapstore  # noqa: F401 -- loaded before the timer, not during the read
	seen = {"n": 0, "ms": 0.0, "t": 0.0, "on": False}

	def watch(phase: str, info: dict) -> None:
		if not seen["on"]:
			return
		if phase == "start":
			seen["t"] = time.perf_counter()
		else:
			seen["n"] += 1
			seen["ms"] += (time.perf_counter() - seen["t"]) * 1e3
	gc.callbacks.append(watch)
	timed = run._measured

	def watched(fn):  # type: ignore[no-untyped-def]
		if freeze:
			gc.collect()
			gc.freeze()
		prof = cProfile.Profile() if profile else None

		def inner():  # type: ignore[no-untyped-def]
			got = prof.runcall(fn) if prof else fn()
			seen.update(_memory(), out_mb=getattr(got, "nbytes", 0) / 2**20)  # the result still held
			return got
		ru, k0 = resource.getrusage(resource.RUSAGE_SELF), _kernel()
		seen["on"] = True
		try:
			return timed(inner)
		finally:
			seen["on"] = False
			seen["threads"] = threading.active_count()
			now, k1 = resource.getrusage(resource.RUSAGE_SELF), _kernel()
			seen["kernel"] = {k: k1[k] - k0[k] for k in k1 if k in k0}
			for k in ("ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw"):
				seen[k] = getattr(now, k) - getattr(ru, k)
			seen["sys_ms"] = (now.ru_stime - ru.ru_stime) * 1e3
			seen["user_ms"] = (now.ru_utime - ru.ru_utime) * 1e3
			if prof:
				st = pstats.Stats(prof).stats  # (file, line, name) -> (cc, ncalls, tottime, cumtime, callers)
				seen["prof"] = sorted(([f"{Path(f).name}:{n}", nc, round(tt * 1e3, 3), round(ct * 1e3, 3)]
					for (f, _, n), (_, nc, tt, ct, _) in st.items() if ct >= 1e-4), key=lambda x: -x[3])
	run._measured = watched
	if touch:  # the same array as a whole read, from no format: np.ones writes every page
		import numpy as np
		rec = next(r for r in run._setup(setup).recordings(Path(store)) if r.id == rid)
		_, m = run._measured(lambda: np.ones((rec.n_channels, rec.n_samples)))
		row = {**m, "ok": True}
	else:
		row = run.step_read(setup, source, store, rid, op, cache)
	return {**row, "gc_runs": seen["n"], "gc_ms": seen["ms"], "threads": seen.get("threads"),
			"load1": os.getloadavg()[0], "cpu_nodes": _cpu_nodes(),
			**{k: seen[k] for k in ("ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw", "sys_ms", "user_ms", "prof",
				"Rss_mb", "AnonHugePages_mb", "numa_mb", "out_mb", "kernel") if k in seen}}


def main() -> None:
	p = argparse.ArgumentParser()
	p.add_argument("chbmit", type=Path)
	p.add_argument("work", type=Path)
	p.add_argument("out", type=Path)
	p.add_argument("--reps", type=int, default=30)
	p.add_argument("--recs", nargs="*", default=RECS)  # another recording: a local smoke test
	p.add_argument("--arms", nargs="*", default=["nz", "plain"], choices=list(SETUPS))
	p.add_argument("--no-freeze-pass", action="store_true")
	p.add_argument("--profile", action="store_true")  # odd reps under cProfile
	p.add_argument("--op", default="window", choices=["window", "full"])
	p.add_argument("--caches", nargs="*", default=["cold", "warm"], choices=["cold", "warm"])
	a = p.parse_args()
	import run
	src = a.work / "src"
	src.mkdir(parents=True, exist_ok=True)
	for sub in sorted({r.split("/")[0].removeprefix("sub-") for r in a.recs}):
		name = sub if (a.chbmit / sub).exists() else f"sub-{sub}"  # CHB-MIT: chb04; DANDI: sub-Pt03
		(src / name).is_symlink() or (src / name).symlink_to((a.chbmit / name).resolve())
	stores = {arm: a.work / STORE[arm] for arm in a.arms}
	with open(a.out, "a") as out:
		def emit(**row: object) -> None:
			out.write(json.dumps(row) + "\n")
			out.flush()
		for arm in sorted({STORE[x] for x in a.arms}):  # the benchmark's own conversion, as in the rerun
			emit(step="convert", arm=arm, **run._safe(run.step_convert, SETUPS[arm], str(src), str(a.work / arm), CONFIG, timeout=None))
		for freeze in (False,) if a.no_freeze_pass else (False, True):
			for rep in range(a.reps):
				arms = list(a.arms) if rep % 2 == 0 else list(a.arms)[::-1]  # alternate who goes first
				for rid in a.recs:
					for arm in arms:
						for cache in a.caches if arm != "touch" else ["cold"]:
							row = run._safe(measure, SETUPS[arm], str(src), str(stores[arm]), rid, cache, freeze, arm == "nz_pre",
								a.profile and rep % 2 == 1, a.op, arm == "touch")
							emit(step=a.op, arm=arm, rec=rid, cache=cache, rep=rep, freeze=freeze,
								profiled=a.profile and rep % 2 == 1, **row)


if __name__ == "__main__":
	main()
