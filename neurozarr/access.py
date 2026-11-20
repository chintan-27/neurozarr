"""What was read, and what will likely be read next.

Every read plan that runs is noted in a local log -- this machine only, never uploaded --
kept small: per chunk, how often and when it was read; per pair of chunks, how often one
was read right after the other. **Chunk rank** is a random walk with restarts over chunks:
links learned from the log, and the data's own structure (the next chunk in time, the same
chunk in the next subject's matching recording). Seeded with what was just read, it
ranks what is likely next, which a plan can fetch in the background.

A chunk here is ``(recording path, channel block, time chunk)``: where it is, not its
bytes, so what is learned carries across versions.
"""

import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
	import pandas as pd

Key = tuple[str, int, int]  # (recording, channel block, time chunk)
DAMPING = 0.5  # chance a step follows a link rather than restarting at the seed: 0.85 (web PageRank)
# ranked a chunk two steps away above the same chunk of the next subject; for "what is read next"
# the walk should stay near what was just read
_TIME, _BACK, _PEER = 1.0, 0.25, 0.5  # structural link weights: next chunk, previous chunk, next subject's


class AccessLog:
	"""The local log of one store (see the module docs). Safe across threads and processes."""

	def __init__(self, path: Path):
		self.path = path
		path.parent.mkdir(parents=True, exist_ok=True)
		self._db = sqlite3.connect(path, timeout=10, check_same_thread=False, isolation_level=None)
		self._lock = threading.Lock()
		self._last: Key | None = None  # the last chunk this process read: links plans together
		with self._lock:
			self._db.executescript("""
				PRAGMA journal_mode=WAL;
				CREATE TABLE IF NOT EXISTS chunks (recording TEXT, i INT, j INT, reads INT, last REAL,
												   PRIMARY KEY (recording, i, j));
				CREATE TABLE IF NOT EXISTS links (a TEXT, ai INT, aj INT, b TEXT, bi INT, bj INT, n INT,
												  PRIMARY KEY (a, ai, aj, b, bi, bj));
				CREATE TABLE IF NOT EXISTS plans (time REAL, version TEXT, query TEXT, chunks INT);
			""")

	def note(self, keys: list[Key], version: str | None, query: str) -> None:
		"""Record one plan's chunks, in the order it read them."""
		if not keys:
			return
		now = time.time()
		pairs = list(zip(keys, keys[1:]))
		if self._last is not None and self._last != keys[0]:
			pairs.insert(0, (self._last, keys[0]))
		with self._lock:
			self._db.execute("BEGIN")
			try:
				self._db.executemany(
					"INSERT INTO chunks VALUES (?, ?, ?, 1, ?) ON CONFLICT DO UPDATE SET reads = reads + 1, last = ?",
					[(p, i, j, now, now) for p, i, j in keys])
				self._db.executemany(
					"INSERT INTO links VALUES (?, ?, ?, ?, ?, ?, 1) ON CONFLICT DO UPDATE SET n = n + 1",
					[(*a, *b) for a, b in pairs if a != b])
				self._db.execute("INSERT INTO plans VALUES (?, ?, ?, ?)", (now, version or "", query, len(keys)))
				self._db.execute("COMMIT")
			except BaseException:
				self._db.execute("ROLLBACK")
				raise
		self._last = keys[-1]

	def reads(self) -> dict[Key, int]:
		with self._lock:
			return {(p, i, j): n for p, i, j, n in self._db.execute("SELECT recording, i, j, reads FROM chunks")}

	def links(self, around: Iterable[Key] | None = None) -> dict[tuple[Key, Key], int]:
		"""Learned links (from ``around`` chunks only, if given)."""
		with self._lock:
			if around is None:
				rows = self._db.execute("SELECT * FROM links").fetchall()
			else:
				rows = []
				for p, i, j in set(around):
					rows += self._db.execute("SELECT * FROM links WHERE a = ? AND ai = ? AND aj = ?", (p, i, j)).fetchall()
		return {((a, ai, aj), (b, bi, bj)): n for a, ai, aj, b, bi, bj, n in rows}

	def df(self) -> "pd.DataFrame":
		"""Every chunk read: recording, channel block, time chunk, reads, last read (time)."""
		import pandas as pd
		with self._lock:
			rows = self._db.execute("SELECT recording, i, j, reads, last FROM chunks ORDER BY reads DESC").fetchall()
		return pd.DataFrame(rows, columns=["recording", "block", "chunk", "reads", "last"])

	def plans(self) -> "pd.DataFrame":
		import pandas as pd
		with self._lock:
			rows = self._db.execute("SELECT time, version, query, chunks FROM plans ORDER BY time").fetchall()
		return pd.DataFrame(rows, columns=["time", "version", "query", "chunks"])

	def clear(self) -> None:
		with self._lock:
			self._db.executescript("DELETE FROM chunks; DELETE FROM links; DELETE FROM plans;")
		self._last = None


def rank(seed: Iterable[Key], learned: dict[tuple[Key, Key], int], layout: "Callable[[str], int | None]",
		 peer: "Callable[[str], str | None]", hops: int = 2, steps: int = 30) -> dict[Key, float]:
	"""Chunk rank: a random walk from ``seed`` that follows learned links (weighted by how
	often they were taken) and the data's structure (``layout(path)``: its number of time
	chunks; ``peer(path)``: the matching recording of the next subject), restarting at
	the seed with probability 1 - DAMPING. Returns each reachable chunk's share of time."""
	seed = list(dict.fromkeys(seed))
	if not seed:
		return {}
	out_links: dict[Key, dict[Key, float]] = {}
	for (a, b), n in learned.items():
		out_links.setdefault(a, {})[b] = out_links.get(a, {}).get(b, 0.0) + float(n)

	def structure(key: Key) -> dict[Key, float]:
		path, i, j = key
		edges: dict[Key, float] = {}
		count = layout(path)
		if count is not None and j + 1 < count:
			edges[(path, i, j + 1)] = _TIME
		if j > 0:
			edges[(path, i, j - 1)] = _BACK
		nxt = peer(path)
		if nxt is not None:
			edges[(nxt, i, j)] = _PEER
		return edges

	nodes: dict[Key, int] = {}
	edges: list[tuple[int, int, float]] = []
	frontier = seed
	for key in seed:
		nodes.setdefault(key, len(nodes))
	for _ in range(hops):  # the graph near the seed: what a few steps can reach
		nxt: list[Key] = []
		for key in frontier:
			learned_here = out_links.get(key, {})
			total = sum(learned_here.values())
			mixed = {k: 0.5 * w / total for k, w in learned_here.items()} if total else {}
			built = structure(key)
			norm = sum(built.values())
			for k, w in built.items():
				mixed[k] = mixed.get(k, 0.0) + (0.5 if total else 1.0) * w / norm
			for k, w in mixed.items():
				if k not in nodes:
					nodes[k] = len(nodes)
					nxt.append(k)
				edges.append((nodes[key], nodes[k], w))
		frontier = nxt
	n = len(nodes)
	start = np.zeros(n)
	start[[nodes[k] for k in seed]] = 1.0 / len(seed)
	src = np.array([e[0] for e in edges], dtype=np.intp)
	dst = np.array([e[1] for e in edges], dtype=np.intp)
	weight = np.array([e[2] for e in edges])
	has_out = np.zeros(n, dtype=bool)
	has_out[src] = True
	score = start.copy()
	for _ in range(steps):
		moved = np.zeros(n)
		np.add.at(moved, dst, score[src] * weight)
		stuck = score[~has_out].sum()  # nowhere to go: restart
		score = (1 - DAMPING) * start + DAMPING * (moved + stuck * start)
	keys = list(nodes)
	return {keys[k]: float(score[k]) for k in np.argsort(-score)}


class Recorded:
	"""The read plans run inside ``repo.record()``: their queries, versions and chunks."""

	def __init__(self, plans: list[dict[str, Any]]):
		self.plans = plans

	@property
	def chunks(self) -> int:
		return sum(len(c) for plan in self.plans for c in plan["chunks"].values())

	def save(self, path: "str | os.PathLike[str]") -> None:
		"""Write them to a file ``repo.replay`` reads."""
		import json

		from .plan import reads_document
		with open(path, "w") as f:
			json.dump(reads_document(self.plans), f)

	def __repr__(self) -> str:
		return f"<Recorded {len(self.plans)} plan(s), {self.chunks} chunk(s)>"


def log_path(cache_dir: Path, target: Any) -> Path:
	"""Where a store's log lives: one file per store, under the index cache."""
	import hashlib
	text = str(target) if isinstance(target, (str, os.PathLike)) else repr(target)
	where = text if "://" in text or not isinstance(target, (str, os.PathLike)) else os.path.abspath(text)
	name = hashlib.blake2b(where.encode(), digest_size=8).hexdigest()
	return cache_dir / "access" / f"{name}.sqlite"
