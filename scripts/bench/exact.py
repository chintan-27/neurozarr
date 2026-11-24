"""Exactness, checked without MNE, pynwb or neurozarr's readers: each source file is parsed
here from its bytes (EDF by its header, NWB through h5py, EEGLAB through scipy/h5py) and
compared with what the store holds.

	python scripts/bench/exact.py <store> <source> [--out exact.jsonl]

The fidelity step compares the store with the source *as neurozarr's own readers decode
it*; a bug shared by reader and writer would pass it. Here only the store side is
neurozarr's (its raw stored array, before any scale), so:

- int16 stores (EDF, NWB int16): the stored codes must equal the source's integers, and
  stored code x scale + offset must equal the source's physical value (EDF: its header
  calibration; NWB: conversion x channel_conversion + offset) -- "identical" means 0.
- float32 stores (EEGLAB float32 in uV): the stored value must equal the source value in
  volts rounded to float32 -- the one rounding the store makes -- and the largest error
  relative to the recording's peak is reported.

One JSON line per recording, then a summary line. Blocks of ~32 MB at a time, so a tens
of GB Neuropixels series fits in memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "setups"), str(HERE.parent)]
BLOCK = 1 << 22  # values per compared block


class NotChecked(Exception):
	"""A recording this check cannot compare value for value."""


# --- EDF, from its bytes (EDF spec: 256-byte header, 256 bytes per signal, int16 records) ---

def edf(path: Path) -> tuple[Any, ...]:
	"""(labels, physical min, physical max, digital min, digital max, samples) of the data
	signals (EDF+ annotations dropped); samples(a, b) gives their int16 values."""
	with path.open("rb") as f:
		raw = f.read(256)
		head, ns, n_rec = int(raw[184:192]), int(raw[252:256]), int(raw[236:244])
		h = f.read(256 * ns)

	def field(start: int, width: int) -> list[str]:
		at = start * ns
		return [h[at + i * width: at + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]

	labels = field(0, 16)
	pmin = np.array(field(16 + 80 + 8, 8), float)
	pmax = np.array(field(16 + 80 + 8 + 8, 8), float)
	dmin = np.array(field(16 + 80 + 8 + 16, 8), float)
	dmax = np.array(field(16 + 80 + 8 + 24, 8), float)
	per = np.array(field(16 + 80 + 8 + 32 + 80, 8), int)  # samples per record
	keep = [i for i, lab in enumerate(labels) if lab != "EDF Annotations"]
	if len(set(per[keep])) != 1:
		raise NotChecked("signals with different sampling rates (mne resamples them)")
	n = int(per[keep[0]])
	records = np.memmap(path, dtype="<i2", mode="r", offset=head, shape=(n_rec, int(per.sum())))
	starts = np.concatenate([[0], np.cumsum(per)[:-1]])

	def samples(a: int, b: int) -> np.ndarray:
		r0, r1 = a // n, -(-b // n)
		block = records[r0:r1]
		out = np.stack([block[:, starts[i]:starts[i] + n].reshape(-1) for i in keep])
		return out[:, a - r0 * n:b - r0 * n]

	return [labels[i] for i in keep], pmin[keep], pmax[keep], dmin[keep], dmax[keep], samples, n_rec * n


# --- EEGLAB .set (+ .fdt) ---

def eeglab(path: Path) -> tuple[np.ndarray, int]:
	"""(channels x samples float32 in the file's unit, uV) -- memory-mapped from the .fdt."""
	try:
		import scipy.io  # type: ignore[import-untyped]
		m = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False, variable_names=["EEG", "nbchan", "pnts", "data"])
		eeg = m.get("EEG")
		get = (lambda k: getattr(eeg, k)) if eeg is not None else (lambda k: m[k])
		nbchan, pnts, data = int(get("nbchan")), int(get("pnts")), get("data")
	except NotImplementedError:  # MATLAB v7.3: HDF5
		import h5py  # type: ignore[import-untyped]
		with h5py.File(path, "r") as f:
			g = f["EEG"] if "EEG" in f else f
			nbchan, pnts = int(np.ravel(g["nbchan"])[0]), int(np.ravel(g["pnts"])[0])
			d = g["data"]
			data = "".join(map(chr, np.ravel(d[()]))) if d.dtype.kind in "uU" or d.dtype == np.uint16 else np.asarray(d).T
	if isinstance(data, str):
		fdt = path.with_name(data) if (path.parent / data).exists() else path.with_suffix(".fdt")
		return np.memmap(fdt, dtype="<f4", mode="r", shape=(pnts, nbchan)).T, pnts  # column-major: channel fastest
	return np.asarray(data, dtype=np.float32).reshape(nbchan, pnts), pnts


# --- the comparison ---

def recordings(source: Path) -> Iterator[tuple[str, Path, dict[str, Any]]]:
	"""(recording id, source file, item metadata) for every recording of the source."""
	from common import rec_id, source_items
	from neurozarr.items import Recording
	for item in source_items(source):
		if isinstance(item, Recording):
			yield rec_id(item), Path(item.raw.filenames[0]), item.meta


def check(view: Any, path: Path, meta: dict[str, Any]) -> dict[str, Any]:
	stored = view.array  # the raw stored codes or floats, no scale applied
	m = view.meta
	scale, offset = m.get("data_scale"), m.get("data_offset")
	if path.suffix.lower() == ".fdt":  # mne names an EEGLAB recording by its data file
		path = path.with_suffix(".set")
	suffix = path.suffix.lower()
	n_ch, n = stored.shape
	codes_differ, worst, peak = 0, 0.0, 0.0

	if suffix in (".edf",):
		labels, pmin, pmax, dmin, dmax, samples, total = edf(path)
		gain = (pmax - pmin) / (dmax - dmin)
		if (len(labels), total) != (n_ch, n):
			return {"ok": False, "why": f"shape {(len(labels), total)} in the file, {(n_ch, n)} stored"}
		for a in range(0, n, max(1, BLOCK // n_ch)):
			b = min(n, a + max(1, BLOCK // n_ch))
			src = samples(a, b)
			physical = (src - dmin[:, None]) * gain[:, None] + pmin[:, None]  # the EDF spec's formula
			got = np.asarray(stored[:, a:b])
			if stored.dtype == np.int16:
				codes_differ += int(np.count_nonzero(got != src))
				got = got * np.asarray(scale)[:, None] + np.asarray(offset)[:, None]
			# EDF physical units are the header's (uV usually); the store keeps volts as mne does
			unit = _unit_factor(physical, got)
			worst = max(worst, float(np.abs(got - physical * unit).max()))
			peak = max(peak, float(np.abs(physical * unit).max()))

	elif suffix == ".nwb":
		import h5py  # type: ignore[import-untyped]
		with h5py.File(path, "r") as f:
			ds = f[meta["nwb_dataset"]]
			group = ds.parent
			conv = float(ds.attrs.get("conversion", 1.0))
			off = float(ds.attrs.get("offset", 0.0))
			cc = np.asarray(group["channel_conversion"][()], float) if "channel_conversion" in group else np.ones(n_ch)
			if ds.shape[0] != n or (ds.shape[1] if ds.ndim == 2 else 1) != n_ch:
				return {"ok": False, "why": f"shape {ds.shape} in the file, {(n_ch, n)} stored"}
			rows = ds.chunks[0] if ds.chunks else 1
			step = max(rows, (BLOCK // n_ch) // rows * rows)
			for a in range(0, n, step):
				b = min(n, a + step)
				src = np.asarray(ds[a:b]).reshape(b - a, -1).T
				physical = src * (conv * cc)[:, None] + off
				got = np.asarray(stored[:, a:b])
				if stored.dtype == np.int16:
					codes_differ += int(np.count_nonzero(got != src))
					got = got * np.asarray(scale)[:, None] + np.asarray(offset)[:, None]
				worst = max(worst, float(np.abs(got - physical).max()))
				peak = max(peak, float(np.abs(physical).max()))

	elif suffix == ".set":
		data, pnts = eeglab(path)
		if data.shape != (n_ch, n):
			return {"ok": False, "why": f"shape {data.shape} in the file, {(n_ch, n)} stored"}
		for a in range(0, n, max(1, BLOCK // n_ch)):
			b = min(n, a + max(1, BLOCK // n_ch))
			src = np.asarray(data[:, a:b], dtype=np.float64)
			volts = src * 1e-6  # EEGLAB stores uV; the store, like mne, volts
			got = np.asarray(stored[:, a:b], dtype=np.float64)
			if stored.dtype == np.float32:
				codes_differ += int(np.count_nonzero(np.asarray(stored[:, a:b]) != volts.astype(np.float32)))
			worst = max(worst, float(np.abs(got - volts).max()))
			peak = max(peak, float(np.abs(volts).max()))
	else:
		raise NotChecked(f"no independent reader for {suffix}")

	rel = worst / peak if peak else worst
	limit = 1e-12 if stored.dtype == np.int16 else 6e-8  # float64 arithmetic; float32 rounding (2^-24)
	return {"dtype": str(stored.dtype), "values_differ": codes_differ, "max_rel_err": rel,
			"ok": codes_differ == 0 and rel <= limit}


def _unit_factor(physical: np.ndarray, got: np.ndarray) -> float:
	"""The power of ten between the file's physical unit and the store's (uV -> V: 1e-6)."""
	big = np.abs(physical).max()
	if not big:
		return 1.0
	ratio = np.abs(got).max() / big
	return float(10 ** np.round(np.log10(ratio))) if ratio else 1.0


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("store", type=Path)
	ap.add_argument("source", type=Path)
	ap.add_argument("--out", type=Path)
	a = ap.parse_args()
	from neurozarr import Repo
	repo = Repo.open(a.store)
	sink = a.out.open("a") if a.out else None
	started, results = time.perf_counter(), []
	for rid, path, meta in recordings(a.source):
		try:
			r = {"rec": rid, "file": path.name, **check(repo.get(rid), path, meta)}
		except NotChecked as exc:
			r = {"rec": rid, "file": path.name, "ok": None, "why": str(exc)}
		except Exception as exc:  # noqa: BLE001 -- reported per recording
			r = {"rec": rid, "file": path.name, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
		results.append(r)
		line = json.dumps(r)
		print(line, flush=True)
		if sink:
			sink.write(line + "\n")
	checked = [r for r in results if r.get("ok") is not None]
	summary = {"summary": True, "recordings": len(results), "checked": len(checked),
			   "identical": sum(r.get("values_differ") == 0 for r in checked),
			   "failed": [r["rec"] for r in checked if not r["ok"]],
			   "max_rel_err": max((r.get("max_rel_err", 0.0) for r in checked), default=None),
			   "seconds": time.perf_counter() - started}
	print(json.dumps(summary), flush=True)
	if sink:
		sink.write(json.dumps(summary) + "\n")
	sys.exit(1 if summary["failed"] else 0)


if __name__ == "__main__":
	main()
