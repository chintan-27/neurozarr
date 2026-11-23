"""Read plans: the chunks a selection needs, worked out from the catalog before any read.

``repo.select....events(...).around(-0.2 * s, 0.8 * s)`` is a plan: each window turned
into the chunks holding it by arithmetic (rows -> channel block, samples -> time chunk),
every chunk listed once however many windows share it. ``explain()`` says what reading
it costs; ``load()`` reads it -- every chunk fetched and decoded once, concurrently,
recordings read ahead -- and cuts each window out in physical units.
"""

import os
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from . import direct
from . import read as nzread
from .errors import ValidationError

if TYPE_CHECKING:
	import mne  # type: ignore[import-untyped]  # mne ships no type information
	import pandas as pd

_AHEAD = 3  # recordings fetched and decoded ahead of the one being cut


@dataclass(frozen=True)
class Layout:
	"""A recording as the catalog describes it: enough to plan a read without opening it."""

	path: str
	shape: tuple[int, int]
	chunks: tuple[int, int]
	sfreq: float
	itemsize: int
	nbytes: int
	names: tuple[str, ...]
	view: Callable[[], Any] = field(compare=False)


@dataclass
class Piece:
	"""One window to read: its recording, the channel of each output row (None: a picked
	channel the recording lacks, read as NaN), and its samples [start, stop) -- which may
	run past the recording's ends (padded with NaN)."""

	recording: str
	rows: list[int | None]
	start: int
	stop: int
	info: dict[str, Any]


def reads_document(plans: list[dict[str, Any]]) -> dict[str, Any]:
	"""What ``plan.save`` and ``repo.record`` write: plans, each its query, version and chunks."""
	return {"neurozarr_reads": 1, "plans": plans}


def _memory() -> int:
	try:
		return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
	except (AttributeError, ValueError, OSError):  # not a POSIX system
		return 16 * 1024 ** 3


@dataclass
class PlanExplanation:
	"""What reading a plan takes, from the catalog alone."""

	windows: int
	recordings: int
	chunks: int  # each fetched and decoded once
	uses: int  # chunk reads the windows would make one by one
	decoded_bytes: int
	stored_bytes: int | None  # as stored (compressed); None when not known here (remote)
	recordings_bytes: int  # all the data of the recordings touched
	output_bytes: int
	padded: int  # windows running past a recording's start or end
	missing_rows: int  # picked channels some recordings lack (NaN)

	def __str__(self) -> str:
		def size(n: float) -> str:
			for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
				if n >= scale:
					return f"{n / scale:,.1f} {unit}"
			return f"{int(n)} bytes"
		share = self.decoded_bytes / self.recordings_bytes if self.recordings_bytes else 0.0
		lines = [
			f"read      {self.windows:,} window{'s' * (self.windows != 1)} in {self.recordings:,} "
			f"recording{'s' * (self.recordings != 1)}",
			f"chunks    {self.chunks:,} to fetch and decode once each"
			+ (f" ({self.uses:,} if each window were read on its own)" if self.uses > self.chunks else ""),
			f"bytes     {size(self.stored_bytes) + ' stored, ' if self.stored_bytes is not None else ''}"
			f"{size(self.decoded_bytes)} decoded: {share:.0%} of those recordings' data",
			f"result    {size(self.output_bytes)}",
		]
		if self.padded or self.missing_rows:
			lines.append(f"edges     {self.padded:,} window(s) past a recording's end (NaN there); "
						 f"{self.missing_rows:,} picked channel(s) missing (NaN)")
		return "\n".join(lines)


class Loaded:
	"""The windows a plan read: ``arrays`` (one each), ``array`` (stacked, when they have
	one shape), ``df`` (one row each: where it came from, and its fields)."""

	def __init__(self, infos: list[dict[str, Any]], arrays: list[np.ndarray], rates: list[float],
				 names: list[list[str]]):
		self.arrays, self._infos, self._rates, self._names = arrays, infos, rates, names

	def __len__(self) -> int:
		return len(self.arrays)

	@property
	def df(self) -> "pd.DataFrame":
		import pandas as pd
		return pd.DataFrame(self._infos)

	@property
	def array(self) -> np.ndarray:
		"""windows x channels x samples."""
		shapes = {a.shape for a in self.arrays}
		if len(shapes) > 1:
			raise ValueError(f"the windows have {len(shapes)} different shapes ({sorted(shapes)[:3]}...): "
							 "different sampling rates or channel counts; use .arrays")
		if not self.arrays:
			return np.zeros((0, 0, 0))
		return np.stack(self.arrays)

	def to_mne(self) -> "mne.EpochsArray":
		"""As ``mne.EpochsArray`` (one sampling rate and channel set throughout)."""
		import mne
		if len(set(self._rates)) > 1 or len({tuple(n) for n in self._names}) > 1:
			raise ValueError("mne epochs need one sampling rate and one set of channels")
		info = mne.create_info(list(self._names[0]), self._rates[0], "misc")
		return mne.EpochsArray(self.array, info, verbose=False)


class ReadPlan:
	"""The chunks a selection needs (see :mod:`neurozarr.plan`). ``explain()``, ``load()``,
	or iterate for ``(info, values)`` one window at a time in bounded memory."""

	def __init__(self, pieces: list[Piece], layouts: dict[str, Layout], dtype: Any = None, edges: str = "pad",
				 stored: "Callable[[str], Mapping[tuple[int, ...], Any] | None] | None" = None,
				 direct: "Callable[[str], dict[str, Any] | None] | None" = None, label: str = "",
				 version: str | None = None, hooks: Any = None):
		if edges not in ("pad", "clip", "drop"):
			raise ValidationError("edges must be 'pad', 'clip' or 'drop'")
		kept = []
		for piece in pieces:
			n = layouts[piece.recording].shape[1]
			inside = 0 <= piece.start and piece.stop <= n
			if edges == "drop" and not inside:
				continue
			if edges == "clip":
				piece.start, piece.stop = max(0, piece.start), min(n, piece.stop)
			kept.append(piece)
		self.pieces, self.layouts, self._stored, self._direct = kept, layouts, stored, direct
		self.label, self.version, self._hooks = label, version, hooks  # hooks: the Repo (access log, prefetch)
		self.prefetching: "Future[Any] | None" = None
		self.dtype = np.dtype(np.float64 if dtype is None else dtype)

	def _chunks_of(self, piece: Piece) -> list[tuple[int, int]]:
		layout = self.layouts[piece.recording]
		(cr, ct), n = layout.chunks, layout.shape[1]
		start, stop = max(0, piece.start), min(n, piece.stop)
		if stop <= start:
			return []
		blocks = sorted({r // cr for r in piece.rows if r is not None})
		return [(i, j) for i in blocks for j in range(start // ct, (stop - 1) // ct + 1)]

	@property
	def chunks(self) -> dict[str, list[tuple[int, int]]]:
		"""recording -> the chunks to read, each once, in storage order."""
		out: dict[str, set[tuple[int, int]]] = {}
		for piece in self.pieces:
			out.setdefault(piece.recording, set()).update(self._chunks_of(piece))
		return {path: sorted(coords) for path, coords in sorted(out.items())}

	@property
	def nbytes(self) -> int:
		"""Size of the result."""
		return sum(len(p.rows) * max(0, p.stop - p.start) for p in self.pieces) * self.dtype.itemsize

	def explain(self) -> PlanExplanation:
		chunks = self.chunks
		decoded = stored = 0
		known = self._stored is not None
		for path, coords in chunks.items():
			layout = self.layouts[path]
			(cr, ct), (rows, n) = layout.chunks, layout.shape
			decoded += sum(min(cr, rows - i * cr) * min(ct, n - j * ct) for i, j in coords) * layout.itemsize
			if known:
				refs = self._stored(path) if self._stored else None
				if refs is None:
					known = False
				else:
					try:
						stored += sum(len(r) if isinstance(r, bytes) else int(r[2]) for c in coords if (r := refs.get(c)) is not None)
					except direct.Unsupported:
						known = False
		padded = sum(1 for p in self.pieces if p.start < 0 or p.stop > self.layouts[p.recording].shape[1])
		return PlanExplanation(
			len(self.pieces), len(chunks), sum(len(c) for c in chunks.values()),
			sum(len(self._chunks_of(p)) for p in self.pieces), decoded, stored if known else None,
			sum(self.layouts[p].nbytes for p in chunks), self.nbytes, padded,
			sum(r is None for p in self.pieces for r in p.rows))

	def _prepare(self, path: str, coords: list[tuple[int, int]]) -> tuple[Any, Any, dict[tuple[int, int], np.ndarray]]:
		found = self._direct(path) if self._direct else None
		codec = None if found is None else nzread.codec_of(found["array"])
		if found is not None and codec is not None:  # straight from the repository's files
			meta, document = found["attrs"], found["array"]
			scale, offset = meta.get("data_scale"), meta.get("data_offset")
			grid = document["chunk_grid"]["configuration"]["chunk_shape"]
			try:
				decoded = nzread.decode_refs(found["repo"], found["refs"], coords, codec, np.dtype(document["data_type"]),
											 (int(grid[0]), int(grid[1])), tuple(document["shape"]),
											 document.get("fill_value", 0)) if coords else {}
				return (None if scale is None else np.asarray(scale, dtype=np.float64),
						None if offset is None else np.asarray(offset, dtype=np.float64), decoded)
			except direct.Unsupported:  # a chunk the direct reader can't serve (virtual): through zarr
				pass
		view = self.layouts[path].view()
		meta = view.meta
		scale, offset = meta.get("data_scale"), meta.get("data_offset")
		return (None if scale is None else np.asarray(scale, dtype=np.float64),
				None if offset is None else np.asarray(offset, dtype=np.float64),
				nzread.decode_chunks(view.array, coords) if coords else {})

	def _cut(self, piece: Piece, scale: Any, offset: Any, decoded: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
		layout = self.layouts[piece.recording]
		(cr, ct), n = layout.chunks, layout.shape[1]
		out = np.full((len(piece.rows), piece.stop - piece.start), np.nan, dtype=self.dtype)
		for (i, j), chunk in ((ij, decoded[ij]) for ij in self._chunks_of(piece)):
			a, b = max(piece.start, j * ct, 0), min(piece.stop, j * ct + chunk.shape[1], n)
			here = [(k, r) for k, r in enumerate(piece.rows) if r is not None and r // cr == i]
			if b <= a or not here:
				continue
			ks, rs = np.array([k for k, _ in here]), np.array([r for _, r in here])
			values = chunk[rs - i * cr, a - j * ct:b - j * ct]
			if scale is not None and offset is not None:
				values = values * scale[rs, None] + offset[rs, None]
			out[ks, a - piece.start:b - piece.start] = values
		return out

	def keys(self) -> list[tuple[str, int, int]]:
		"""Every chunk to read, as (recording, channel block, time chunk), in reading order."""
		return [(path, i, j) for path, coords in self.chunks.items() for i, j in coords]

	def save(self, path: "str | os.PathLike[str]") -> None:
		"""Write this plan's chunks to a file ``repo.replay`` reads (e.g. on another machine,
		before a job starts)."""
		import json
		with open(path, "w") as f:
			json.dump(reads_document([self.record()]), f)

	def record(self) -> dict[str, Any]:
		return {"query": self.label, "version": self.version,
				"chunks": {path: [list(c) for c in coords] for path, coords in self.chunks.items()}}

	def __iter__(self) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
		chunks = self.chunks
		if self._hooks is not None:
			self._hooks._accessed(self)
		order = list(dict.fromkeys(p.recording for p in self.pieces))
		by_recording: dict[str, list[Piece]] = {}
		for piece in self.pieces:
			by_recording.setdefault(piece.recording, []).append(piece)
		with ThreadPoolExecutor(max_workers=_AHEAD, thread_name_prefix="neurozarr-plan") as pool:
			pending: dict[str, Future[Any]] = {}
			for k, path in enumerate(order):
				for ahead in order[k:k + _AHEAD]:  # the next few: fetched and decoded meanwhile
					if ahead not in pending:
						pending[ahead] = pool.submit(self._prepare, ahead, chunks.get(ahead, []))
				scale, offset, decoded = pending.pop(path).result()
				layout = self.layouts[path]
				for piece in by_recording[path]:
					yield self._info(piece, layout), self._cut(piece, scale, offset, decoded)

	def _info(self, piece: Piece, layout: Layout) -> dict[str, Any]:
		return {**piece.info, "start": piece.start / layout.sfreq, "stop": piece.stop / layout.sfreq,
				"padded": piece.start < 0 or piece.stop > layout.shape[1]}

	def load(self, max_bytes: int | None = None, prefetch: int | None = None) -> Loaded:
		"""Read every window. Refuses a result over ``max_bytes`` (default: half this
		machine's memory) -- iterate over the plan for one window at a time instead.
		``prefetch``: then fetch this many chunks likely read next (by chunk rank, see
		:mod:`neurozarr.access`) in the background; default ``repo.prefetch``."""
		limit = _memory() // 2 if max_bytes is None else max_bytes
		if self.nbytes > limit:
			raise ValidationError(f"the result would be {self.nbytes / 1e9:,.1f} GB, over {limit / 1e9:,.1f} GB: "
								  "iterate over the plan (for info, values in plan) or pick fewer windows or channels")
		infos, arrays, rates, names = [], [], [], []
		for info, values in self:
			infos.append(info)
			arrays.append(values)
			layout = self.layouts[info["recording"]]
			rates.append(layout.sfreq)
			names.append(list(info.get("channels", [])))
		count = getattr(self._hooks, "prefetch", 0) if prefetch is None else prefetch
		if count and self._hooks is not None:
			self.prefetching = self._hooks._prefetch_after(self, count)
		return Loaded(infos, arrays, rates, names)

	def __len__(self) -> int:
		return len(self.pieces)

	def __repr__(self) -> str:
		chunks = self.chunks
		return f"<ReadPlan {len(self.pieces)} window(s), {sum(len(c) for c in chunks.values())} chunk(s) in {len(chunks)} recording(s)>"
