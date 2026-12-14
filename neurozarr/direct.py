"""An Icechunk repository read straight from its files, without Icechunk: on local disk,
or on S3 when obstore is installed (``pip install neurozarr[s3]``).

Icechunk stays the only writer (commits, branches, conflicts, crash safety). Reading
needs only the files it publishes, all documented in its format spec (version 2:
flatbuffers, zstd-compressed, a 39-byte header):

- ``repo``: every branch and tag, each naming a snapshot;
- ``snapshots/<id>``: every node of one version -- its path, its zarr metadata
  (``user_data``, the node's zarr.json) and, for an array, the manifests holding its
  chunk refs. Nodes are sorted by path, so one is found by binary search;
- ``manifests/<id>``: chunk refs per array (sorted by node id): file, offset, length;
- ``chunks/<id>``: the bytes.

Why: Icechunk's local-file path reads a chunk in 8 KiB pieces, one tokio blocking task
each -- on one HBN EEG recording, 54 chunks (81 MB) from the OS cache took 105 ms
through Icechunk against 21 ms as plain files, whatever the concurrency (4 to 128).
Opening a 2,500-subject dataset's root through zarr and Icechunk took 29 ms; from the
snapshot file, ~5 ms. Snapshots and manifests are immutable for their id, so each is
read once per process.

Over S3 the gain is round trips: a cold read of one window through Icechunk asked for 12
objects one after another (each repository's config, branch ref, repo info twice,
snapshot, then manifest and chunk) where reading the files needs 5 -- the dataset's repo
info and snapshot, which pins the subject's snapshot, then its manifest and the chunk.

Anything this reader does not know -- another spec version, virtual chunks, a node or
codec it does not expect, storage other than a local disk or S3, an S3 option it can't
map -- raises :class:`Unsupported` or is never tried, and the caller reads through
Icechunk instead: slower, never wrong.
"""

import json
import os
import struct
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

from .log import logger

# zstd: the standard library's from Python 3.14, else numcodecs' (zarr depends on it). Chosen
# once, here: a failed import is not remembered, so trying it per call searched the whole module
# path every time -- ~10 ms of every cold read on 3.12 on a busy HiPerGator node (job 55034766).
try:
	from compression import zstd  # type: ignore[import-not-found, unused-ignore]  # 3.14+
	_decompress: Callable[[bytes | memoryview], bytes] = zstd.decompress
except ImportError:  # 3.12, 3.13
	from numcodecs import Zstd  # type: ignore[import-untyped]
	_ZSTD = Zstd()
	_decompress = lambda data: bytes(_ZSTD.decode(data))  # noqa: E731

_MAGIC = b"ICE\xf0\x9f\xa7\x8aCHUNK"
_HEADER = 39  # magic (12) + implementation name (24) + spec version, file type, compression
_SPECS = (2,)  # format spec versions read here
_SNAPSHOT, _MANIFEST, _REPO = 1, 2, 6  # file types
_ARRAY = 1  # NodeSnapshot.node_data_type of an array
_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford's base32, as Icechunk names its objects
_ATTR = "_neurozarr_local_repo"  # set on the store: IcechunkStore is unhashable, so no weak map

Chunk = tuple[str, int, int] | bytes  # (chunk file, offset, length), or the bytes if inline


class Unsupported(Exception):
	"""This reader can't answer: read through Icechunk instead."""


class S3Files:
	"""A repository's files on S3, joined with ``/`` like a Path; read with obstore."""

	def __init__(self, store: Any, key: str):
		self.store, self.key = store, key

	def __truediv__(self, part: str) -> "S3Files":
		return S3Files(self.store, f"{self.key}/{part}")

	def __eq__(self, other: object) -> bool:
		return isinstance(other, S3Files) and (other.store, other.key) == (self.store, self.key)

	def __hash__(self) -> int:
		return hash((id(self.store), self.key))

	def __str__(self) -> str:
		return f"s3://{self.store.config.get('bucket', '')}/{self.key}"

	def is_file(self) -> bool:
		import obstore
		try:
			obstore.head(self.store, self.key)
		except FileNotFoundError:
			return False
		return True

	def read(self, offset: int = 0, length: int = 0) -> bytes | memoryview:
		"""The object's bytes from ``offset``: ``length`` of them, or to its end (0)."""
		import obstore
		if length:  # obstore's buffer, not a copy: copying 4 MB chunks cost a scan ~8% (local versitygw)
			return memoryview(obstore.get_range(self.store, self.key, start=offset, length=length))
		got = obstore.get(self.store, self.key, options={"range": {"offset": offset}} if offset else None)
		return bytes(got.bytes())


Files = Path | S3Files  # where one repository's files are

# Icechunk's S3 options (icechunk.s3_storage) as obstore's; any other option -> Icechunk reads
_S3_OPTIONS = {"region": "region", "endpoint_url": "endpoint", "access_key_id": "access_key_id",
			   "secret_access_key": "secret_access_key", "session_token": "session_token"}
_S3_STORES: dict[tuple[Any, ...], Any] = {}  # one client per bucket and options: connections reused


def _s3_store(bucket: str, options: dict[str, Any]) -> Any:
	key = (bucket, *sorted(options.items()))
	if key not in _S3_STORES:
		from obstore.store import S3Store
		config = {_S3_OPTIONS[k]: v for k, v in options.items() if k in _S3_OPTIONS and v is not None}
		if options.get("anonymous"):
			config["skip_signature"] = True
		if options.get("force_path_style"):
			config["virtual_hosted_style_request"] = False
		_S3_STORES[key] = S3Store(bucket, config=config,  # type: ignore[arg-type]  # built from the mapped keys
								  client_options={"allow_http": bool(options.get("allow_http"))})
	return _S3_STORES[key]


def repo_files(target: Any, repo_id: str, options: dict[str, Any] | None = None) -> Files | None:
	"""Where repository ``repo_id`` of a store keeps its files, if this reader can read them:
	a local directory, or an S3 prefix when obstore is installed and ``options`` (the
	store's Icechunk S3 options) are all ones it can pass on."""
	if not isinstance(target, (str, os.PathLike)):
		return None
	text = str(target)
	parsed = urlparse(text)
	if parsed.scheme in ("", "file"):
		return Path(text[len("file://"):] if parsed.scheme == "file" else text) / repo_id
	# ponytail: S3 only; gs://, az:// and r2:// read through Icechunk until obstore's stores for them are wired up
	if parsed.scheme not in ("s3", "s3a") or not parsed.netloc:
		return None
	options = dict(options or {})
	options.pop("from_env", None)  # obstore reads the environment's credentials by default too
	if set(options) - set(_S3_OPTIONS) - {"anonymous", "force_path_style", "allow_http"}:
		return None
	try:
		import obstore  # noqa: F401
	except ImportError:
		return None
	prefix = "/".join(p for p in (parsed.path.strip("/"), repo_id) if p)
	return S3Files(_s3_store(parsed.netloc, options), prefix)


def register(store: Any, target: Any, sub_id: str, options: dict[str, Any] | None = None) -> None:
	"""Note that ``store`` (a read-only session's store) belongs to a repository whose
	files this reader can read (see :func:`repo_files`)."""
	repo = repo_files(target, sub_id, options)
	if repo is not None:
		setattr(store, _ATTR, repo)


# ---- what callers use ----------------------------------------------------------------

def branch_tip(repo: Files, branch: str) -> str:
	"""The snapshot id a branch points to (read fresh: the repo file changes on commit)."""
	try:
		info = _root(_load(repo / "repo", _REPO))
		ref = _find(info, 2, branch.encode(), lambda t: t.raw(0))  # Repo.branches, by Ref.name
		if ref is None:
			raise Unsupported(f"no branch {branch!r}")
		snapshot = info.table_at(4, ref.scalar(1, "<I"))  # Repo.snapshots[Ref.snapshot_index]
		return _b32(_need(snapshot.struct_bytes(0, 12)))
	except Unsupported:
		raise
	except Exception as exc:  # noqa: BLE001 -- an unreadable layout means "use Icechunk"
		raise Unsupported(f"{repo}: {exc}") from exc


def node_json(repo: Files, snapshot_id: str, path: str) -> dict[str, Any] | None:
	"""The zarr.json document of node ``path`` (None: no such node in this version)."""
	try:
		node = _snapshot(repo, snapshot_id).node(path)
		return None if node is None else dict(json.loads(_need(node.raw(2))))
	except Exception as exc:  # noqa: BLE001
		raise Unsupported(f"{repo}/{path}: {exc}") from exc


def paths(repo: Files, snapshot_id: str) -> list[str]:
	"""Every node's path in one version ("/" is the root)."""
	try:
		return _snapshot(repo, snapshot_id).paths()
	except Exception as exc:  # noqa: BLE001
		raise Unsupported(f"{repo}: {exc}") from exc


def node_attrs(repo: Files, snapshot_id: str, path: str) -> dict[str, Any] | None:
	"""The zarr attributes of node ``path`` (None: no such node in this version)."""
	document = node_json(repo, snapshot_id, path)
	return None if document is None else dict(document.get("attributes", {}))


def blob(repo: Files, snapshot_id: str, path: str) -> bytes | None:
	"""The bytes of a 1-D uint8 array of one chunk, compressed with zstd -- how the index
	stores its tables (None: no such node in this version)."""
	try:
		snap = _snapshot(repo, snapshot_id)
		node = snap.node(path)
		if node is None:
			return None
		meta = json.loads(_need(node.raw(2)))
		codecs = [c.get("name") for c in meta.get("codecs", [])]
		shape = meta.get("shape", [])
		chunk_shape = meta.get("chunk_grid", {}).get("configuration", {}).get("chunk_shape")
		if meta.get("data_type") != "uint8" or len(shape) != 1 or chunk_shape != shape or codecs != ["bytes", "zstd"] \
				or meta["codecs"][1].get("configuration", {}).get("checksum"):
			raise Unsupported(f"{path}: not a one-chunk zstd byte array")
		if shape[0] == 0:
			return b""
		refs = _refs(repo, snap, node)
		raw = _read(repo, refs.get((0,)))
		return bytes(meta.get("fill_value", 0) for _ in range(shape[0])) if raw is None else _decompress(raw)
	except Unsupported:
		raise
	except Exception as exc:  # noqa: BLE001
		raise Unsupported(f"{repo}/{path}: {exc}") from exc


def chunk_refs(store: Any, path: str) -> "tuple[Files, Refs] | None":
	"""Where each chunk of an array is: (repository, chunk index -> (file, offset, length)
	or the bytes of an inline chunk), or None when its chunks can't be found here."""
	snapshot_id = getattr(store, "snapshot_id", None)  # a SnapshotStore
	repo = getattr(store, "repo", None) if snapshot_id is not None else getattr(store, _ATTR, None)
	if repo is None:
		return None
	try:
		if snapshot_id is None:
			session = store.session
			if not session.read_only:
				return None
			snapshot_id = session.snapshot_id
		snap = _snapshot(repo, snapshot_id)
		node = snap.node("/" + path.strip("/"))
		if node is None:
			return None
		return repo, _refs(repo, snap, node)
	except Exception as exc:  # noqa: BLE001 -- an unreadable layout means "use Icechunk"
		logger.debug("direct chunk path unavailable for %s: %s", path, exc)
		return None


def array_refs(repo: Files, snapshot_id: str, path: str) -> "Refs | None":
	"""Where each chunk of the array at ``path`` is, in one version (None: no such node)."""
	try:
		snap = _snapshot(repo, snapshot_id)
		node = snap.node(path)
		return None if node is None else _refs(repo, snap, node)
	except Exception as exc:  # noqa: BLE001
		raise Unsupported(f"{repo}/{path}: {exc}") from exc


def read_ref(repo: Files, ref: "Chunk | None") -> bytes | memoryview | None:
	"""A chunk's stored bytes, from its ref (None: never written)."""
	return _read(repo, ref)


async def read_ref_async(repo: Files, ref: "Chunk | None") -> bytes | memoryview | None:
	"""read_ref without blocking an event loop: chunks on S3 are fetched concurrently."""
	# a blocking read in SnapshotStore.get fetched a read's chunks one at a time (HPG job 54003576)
	if isinstance(repo, S3Files) and isinstance(ref, tuple) and ref[2]:
		import obstore
		name, offset, length = ref
		data = memoryview(await obstore.get_range_async(repo.store, f"{repo.key}/chunks/{name}", start=offset, length=length))
		if len(data) != length:
			raise OSError(f"chunk {name}: short read ({len(data)} of {length} bytes)")
		return data
	return _read(repo, ref)


def chunk_reader(store: Any, path: str) -> "Callable[[tuple[int, ...]], bytes | memoryview | None] | None":
	"""A function from chunk index to the chunk's stored bytes (None: never written), or
	None when this array's chunks can't be found here."""
	found = chunk_refs(store, path)
	if found is None:
		return None
	repo, refs = found
	return lambda index: _read(repo, refs.get(index))


# ---- Icechunk's files ------------------------------------------------------------

def _b32(raw: bytes) -> str:
	bits = len(raw) * 8
	pad = -bits % 5
	n, k = int.from_bytes(raw, "big") << pad, (bits + pad) // 5
	return "".join(_B32[(n >> 5 * (k - 1 - i)) & 31] for i in range(k))


def _need(value: bytes | None) -> bytes:
	if value is None:
		raise ValueError("a required field is missing")
	return value


def _load(path: Files, kind: int) -> bytes:
	if isinstance(path, S3Files):
		data = bytes(path.read())  # the whole object: already bytes, not copied
	else:
		with open(path, "rb") as f:
			data = f.read()
	if data[:12] != _MAGIC:
		raise ValueError(f"{path}: not an Icechunk file")
	spec, file_type, compression = data[36], data[37], data[38]
	if spec not in _SPECS or file_type != kind or compression not in (0, 1):
		raise Unsupported(f"{path}: spec {spec}, type {file_type}, compression {compression} not read here")
	return _decompress(data[_HEADER:]) if compression == 1 else data[_HEADER:]


def _read(repo: Files, ref: Chunk | None) -> bytes | memoryview | None:
	if ref is None or isinstance(ref, bytes):
		return ref
	name, offset, length = ref
	if isinstance(repo, S3Files):
		data = (repo / "chunks" / name).read(offset, length)
		if length and len(data) != length:
			raise OSError(f"chunk {name}: short read ({len(data)} of {length} bytes)")
		return data
	fd = os.open(repo / "chunks" / name, os.O_RDONLY)
	try:
		if length == 0:
			length = os.fstat(fd).st_size - offset
		data = os.pread(fd, length, offset)
	finally:
		os.close(fd)
	if len(data) != length:
		raise OSError(f"chunk {name}: short read ({len(data)} of {length} bytes)")
	return data


class _Table:
	"""A flatbuffers table: fields by their index in the schema."""
	__slots__ = ("b", "p", "vt", "vn")

	def __init__(self, b: bytes, p: int):
		self.b, self.p = b, p
		self.vt = p - struct.unpack_from("<i", b, p)[0]
		self.vn = struct.unpack_from("<H", b, self.vt)[0]

	def _off(self, i: int) -> int:
		o = 4 + 2 * i
		return struct.unpack_from("<H", self.b, self.vt + o)[0] if o < self.vn else 0

	def ref(self, i: int) -> int | None:
		o = self._off(i)
		if not o:
			return None
		q = self.p + o
		return q + struct.unpack_from("<I", self.b, q)[0]

	def scalar(self, i: int, fmt: str) -> int:
		o = self._off(i)
		return struct.unpack_from(fmt, self.b, self.p + o)[0] if o else 0

	def struct_bytes(self, i: int, n: int) -> bytes | None:
		o = self._off(i)
		return self.b[self.p + o:self.p + o + n] if o else None

	def vector(self, i: int) -> tuple[int, int]:
		"""(position of the first element, length); empty if absent."""
		q = self.ref(i)
		return (0, 0) if q is None else (q + 4, struct.unpack_from("<I", self.b, q)[0])

	def raw(self, i: int) -> bytes | None:
		q = self.ref(i)
		if q is None:
			return None
		n = struct.unpack_from("<I", self.b, q)[0]
		return self.b[q + 4:q + 4 + n]

	def table_at(self, i: int, k: int) -> "_Table":
		"""Element ``k`` of field ``i``, a vector of tables."""
		start, n = self.vector(i)
		if not 0 <= k < n:
			raise IndexError(k)
		e = start + 4 * k
		return _Table(self.b, e + struct.unpack_from("<I", self.b, e)[0])

	def tables(self, i: int) -> list["_Table"]:
		return [self.table_at(i, k) for k in range(self.vector(i)[1])]


def _root(b: bytes) -> _Table:
	return _Table(b, struct.unpack_from("<I", b, 0)[0])


def _find(parent: _Table, field: int, key: bytes, key_of: Callable[[_Table], bytes | None]) -> _Table | None:
	"""Binary search a vector of tables sorted by ``key_of`` (raw bytes order)."""
	lo, hi = 0, parent.vector(field)[1]
	while lo < hi:
		mid = (lo + hi) // 2
		if _need(key_of(parent.table_at(field, mid))) < key:
			lo = mid + 1
		else:
			hi = mid
	if lo < parent.vector(field)[1]:
		found = parent.table_at(field, lo)
		if key_of(found) == key:
			return found
	return None


_MISSING: Any = object()


class _Snapshot:
	def __init__(self, data: bytes, snapshot_id: str):
		self.root = _root(data)
		if _b32(_need(self.root.struct_bytes(0, 12))) != snapshot_id:
			raise ValueError(f"snapshot {snapshot_id}: its id field does not match its name")

		self._nodes: dict[str, _Table | None] = {}  # a file never changes: each lookup done once
		# each array's chunk refs, parsed once: a scan asks again for every chunk it reads
		# (226 times over one CHB-MIT recording, a quarter of the scan)
		self.refs: dict[bytes, Refs] = {}
		self._paths: list[str] | None = None

	def paths(self) -> list[str]:
		if self._paths is None:
			self._paths = [_need(t.raw(1)).decode() for t in self.root.tables(2)]  # Snapshot.nodes -> NodeSnapshot.path
		return self._paths

	def node(self, path: str) -> _Table | None:
		found = self._nodes.get(path, _MISSING)
		if found is _MISSING:
			found = self._nodes[path] = _find(self.root, 2, path.encode(), lambda t: t.raw(1))  # Snapshot.nodes, by path
		return cast("_Table | None", found)


# Parsed files, by (repository, id): immutable, so never invalidated. A lock per file, so
# threads asking for the same file at once load it once -- an lru_cache let 16 prefetch
# threads each decompress the same manifest (100 times over for one query) -- while
# different files load at once: over S3 one global lock queued each request behind the last.
# ponytail: no eviction; an LRU if many stores are open in one process
_LOCK = threading.Lock()
_FILES: dict[tuple[Files, str], Any] = {}
_LOADING: dict[tuple[Files, str], threading.Lock] = {}


def _cached(key: tuple[Files, str], make: Callable[[], Any]) -> Any:
	with _LOCK:
		if key in _FILES:
			return _FILES[key]
		lock = _LOADING.setdefault(key, threading.Lock())
	with lock:
		if key not in _FILES:
			_FILES[key] = make()
		return _FILES[key]


def _snapshot(repo: Files, snapshot_id: str) -> _Snapshot:
	return cast(_Snapshot, _cached((repo, snapshot_id),
								   lambda: _Snapshot(_load(repo / "snapshots" / snapshot_id, _SNAPSHOT), snapshot_id)))


def _manifest(repo: Files, manifest_id: str) -> _Table:
	def make() -> _Table:
		man = _root(_load(repo / "manifests" / manifest_id, _MANIFEST))
		if _b32(_need(man.struct_bytes(0, 12))) != manifest_id:
			raise ValueError(f"manifest {manifest_id}: its id field does not match its name")
		return man
	return cast(_Table, _cached((repo, manifest_id), make))


def _ref_of(ref: _Table) -> "tuple[tuple[int, ...], Chunk]":
	start, n = ref.vector(0)  # ChunkRef.index
	index = struct.unpack_from(f"<{n}I", ref.b, start)
	inline = ref.raw(1)
	chunk_id = ref.struct_bytes(4, 12)
	if inline is not None:
		return index, inline
	if chunk_id is not None:
		return index, (_b32(chunk_id), ref.scalar(2, "<Q"), ref.scalar(3, "<Q"))
	raise Unsupported("virtual chunks")  # location / compressed_location: a virtual ref


class Refs(Mapping[tuple[int, ...], Chunk]):
	"""An array's chunk refs, looked up one at a time: Icechunk keeps each manifest's refs
	sorted by chunk index, so a read binary-searches the few it needs. Parsing them all
	first took 280 ms for a 28,000-chunk recording (a DANDI one), for a 1 s window that
	needs about a dozen. Iterating or len() parses everything, once."""

	def __init__(self, arrays: list[_Table]):
		self._arrays = arrays  # each manifest's ArrayManifest for this array
		self._found: dict[tuple[int, ...], Chunk | None] = {}
		self._all: dict[tuple[int, ...], Chunk] | None = None
		# a read's decode threads pass the budget together: without the lock each parsed every
		# ref (8 threads: 2.4 s of parsing in one 2.3 s DANDI channel read, Nov 24)
		self._lock = threading.Lock()
		# a binary search costs ~log2(n) ref decodes: past n/16 lookups, parsing all is cheaper
		self._budget = sum(array.vector(1)[1] for array in arrays) // 16

	def get(self, index: Any, default: Any = None) -> Any:
		index = tuple(index)
		if self._all is None and len(self._found) >= self._budget:
			self._every()
		if self._all is not None:
			return self._all.get(index, default)
		if index not in self._found:
			self._found[index] = self._search(index)
		found = self._found[index]
		return default if found is None else found

	def _search(self, index: tuple[int, ...]) -> Chunk | None:
		for array in self._arrays:
			at, n = array.vector(1)  # ArrayManifest.refs
			lo, hi = 0, n
			while lo < hi:
				mid = (lo + hi) // 2
				ref = array.table_at(1, mid)
				start, k = ref.vector(0)
				here = struct.unpack_from(f"<{k}I", ref.b, start)
				if here < index:
					lo = mid + 1
				elif here > index:
					hi = mid
				else:
					return _ref_of(ref)[1]
		return None

	def __getitem__(self, index: tuple[int, ...]) -> Chunk:
		found = self.get(index, _MISSING)
		if found is _MISSING:
			raise KeyError(index)
		return cast(Chunk, found)

	def _every(self) -> dict[tuple[int, ...], Chunk]:
		if self._all is None:
			with self._lock:
				if self._all is None:
					self._all = dict(_ref_of(ref) for array in self._arrays for ref in array.tables(1))
		return self._all

	def __iter__(self) -> Iterator[tuple[int, ...]]:
		return iter(self._every())

	def __len__(self) -> int:
		return len(self._every())


def _refs(repo: Files, snap: _Snapshot, node: _Table) -> Refs:
	"""Every chunk ref of an array node, from the manifests its snapshot entry names."""
	if node.scalar(3, "<B") != _ARRAY:  # NodeSnapshot.node_data_type
		raise Unsupported("not an array")
	node_id = _need(node.struct_bytes(0, 8))
	if node_id not in snap.refs:
		data_at = node.ref(4)  # NodeSnapshot.node_data
		if data_at is None:
			raise ValueError("array node without data")
		arrays = []
		for manifest_ref in _Table(node.b, data_at).tables(2):  # ArrayNodeData.manifests
			man = _manifest(repo, _b32(_need(manifest_ref.struct_bytes(0, 12))))
			array = _find(man, 1, node_id, lambda t: t.struct_bytes(0, 8))  # Manifest.arrays, by node id
			if array is not None:
				arrays.append(array)
		snap.refs[node_id] = Refs(arrays)
	return snap.refs[node_id]
