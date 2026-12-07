"""The read and search steps over S3: each setup converted on local disk as in run.py, its
store copied to an S3 server, then read and searched through S3 (s3_read.py).

	python scripts/bench/setups/s3_run.py --setups s1_neurozarr,s5_zarr_datalad --config tuned \\
		--sample DATASETS --inputs chbmit --work TMP --out s3.jsonl [--reps 3]

Stores are uploaded through S3 (a file copied into the server's folder has no ETag, which
Icechunk requires). The endpoint and keys come from the environment (s3conf.py). Under
``bench/<dataset>/``: ``source/`` (the dataset's own files, for BIDS and virtual
references) and one folder per setup.

Cold, here, means a cold client: every measurement runs in a fresh process with an empty
neurozarr index cache. The server's own cache is warmed first by one untimed read of each
target recording -- an S3 service does its own caching, so every setup is measured
against a warm server alike.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run  # noqa: E402
from run import TUNED, _discard, _entities, _recordings, _safe, _targets, step_convert, step_read, step_search  # noqa: E402

BUCKET = "bench"
SKIP = {".git", ".datalad", ".gitattributes"}  # DataLad's history: reads never touch it


def upload(src: Path, url: str) -> dict[str, Any]:
	"""Put a store's files under ``url``, annexed symlinks resolved to their content."""
	import s3conf
	from run import _measured
	files = [p for p in sorted(src.rglob("*")) if p.relative_to(src).parts[0] not in SKIP and p.is_file()]  # follows links
	keys = [url[len("s3://"):] + "/" + str(p.relative_to(src)) for p in files]
	fs = s3conf.fs()
	if fs.exists(url[len("s3://"):]):
		fs.rm(url[len("s3://"):], recursive=True)
	# one file at a time: fsspec's default runs 128 files x 10 parts on a 10-connection pool, and a
	# request signed while queued for 15 min is refused (HPG Dec 1: 3 tasks, "request time too large")
	_, m = _measured(lambda: fs.put([str(p) for p in files], keys, batch_size=1))
	return {**m, "files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def _cold_client() -> None:
	os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="nz-cache-")  # neurozarr's index cache, empty


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--setups", required=True)
	ap.add_argument("--inputs", required=True, help="one dataset folder under --sample")
	ap.add_argument("--sample", type=Path, required=True)
	ap.add_argument("--work", type=Path, required=True)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--reps", type=int, default=3)
	ap.add_argument("--config", default="tuned")
	ap.add_argument("--ops", default="full,window,channel,scan")
	ap.add_argument("--client", default="fsspec", choices=["fsspec", "obstore"],
					help="S3 client of plain Zarr, the h5py formats and BIDS downloads (s3conf.py)")
	a = ap.parse_args()
	os.environ["NZ_S3_CLIENT"] = a.client  # the measured children inherit it

	name = a.inputs
	source = a.sample / name
	url = f"s3://{BUCKET}/{name}"
	with a.out.open("a") as sink:
		def emit(**record: Any) -> None:
			sink.write(json.dumps(record, default=str) + "\n")
			sink.flush()
			flag = "ERROR" if "error" in record else "UNSUPPORTED" if "unsupported" in record else \
				"ok" if record.get("ok", True) else "MISMATCH"
			secs = f"{record['seconds']:.4f}s" if "seconds" in record else ""
			print(f"{record['setup']:<20} {record['step']:<7} {record.get('op', ''):<16} {record.get('cache', ''):<5} "
				  f"{flag:<9} {secs:<10} {str(record.get('error') or record.get('unsupported') or '')[:90]}", flush=True)

		import s3conf
		needs_source = any(s.startswith(("s2_bids", "s7_virtual")) for s in a.setups.split(","))
		if needs_source and not s3conf.fs().exists(f"{BUCKET}/{name}/source"):  # the dataset's own files, once
			emit(setup="source", input=name, step="upload", **upload(source, f"{url}/source"))
		for setup in a.setups.split(","):
			mine = TUNED.get(setup) if a.config == "tuned" else None
			base = {"setup": setup, "input": name, "config": mine or "defaults", "via": "s3",
					"client": a.client if setup.split("@")[0] in ("s2_bids_datalad", "s3_nwb_datalad", "s4_hdf5_datalad",
																	"s5_zarr_datalad") else "own"}
			local = a.work / setup / name
			if setup.startswith("s2_bids"):  # the store is the source itself; only its file index is new
				import s3_read
				s3conf.fs().pipe(f"{BUCKET}/{name}/{setup}/bids_index.json", json.dumps(s3_read.bids_index(source)).encode())
			else:
				if setup.startswith("s7_virtual"):
					converted = _safe(_convert_virtual, str(source), str(local), f"{url}/source", timeout=None)
				else:
					converted = _safe(step_convert, setup, str(source), str(local), mine, timeout=None)
				emit(**base, step="convert", **converted)
				if "error" in converted or "unsupported" in converted:
					_discard(local)
					continue
				emit(**base, step="upload", **upload(local, f"{url}/{setup}"))
			recs = _safe(_recordings, setup if not setup.startswith("s2_bids") else "s2_bids_datalad",
						 str(local if not setup.startswith("s2_bids") else _bids_store(source, a.work)))
			if not isinstance(recs, list) or not recs:
				emit(**base, step="recordings", error=str(recs))
				continue
			targets = _targets(recs)
			remote_setup, store = f"s3:{setup}", f"{url}/{setup}"
			for rid, _ in targets:  # the server's cache warmed, untimed
				_cold_client()
				_safe(step_read, remote_setup, str(source), store, rid, "full", "cold")
			for rid, _ in targets:
				for op in a.ops.split(","):
					for cache in ("cold", "warm"):
						for rep in range(a.reps):
							_cold_client()
							emit(**base, step="read", op=op, rec=rid, cache=cache, rep=rep,
								 **_safe(step_read, remote_setup, str(source), store, rid, op, cache))
			entities = _entities(targets[0][0])
			queries = [{"sub": entities["sub"]}] + ([{"task": entities["task"]}] if "task" in entities else [])
			for query in queries:
				for rep in range(a.reps):
					_cold_client()
					emit(**base, step="search", op=" ".join(f"{k}={v}" for k, v in query.items()), rep=rep,
						 **_safe(step_search, remote_setup, str(source), store, query))
			_discard(local)
			s3conf.fs().rm(f"{BUCKET}/{name}/{setup}", recursive=True)  # the server's disk holds one store at a time


def _convert_virtual(source: str, store: str, source_url: str) -> dict[str, Any]:
	import s3_read
	from run import _measured
	_, m = _measured(lambda: s3_read.convert_virtual(Path(source), Path(store), source_url))
	return m


def _bids_store(source: Path, work: Path) -> Path:
	"""s2's recordings() reads a store holding the dataset folder: a symlink to the source does."""
	store = work / "s2_bids_shapes" / source.name
	store.mkdir(parents=True, exist_ok=True)
	link = store / source.name
	if not link.exists():
		link.symlink_to(source.resolve())
	return store


if __name__ == "__main__":
	main()
