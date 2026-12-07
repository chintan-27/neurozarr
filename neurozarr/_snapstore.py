"""A read-only zarr store over one committed version of a local Icechunk repository,
answered from its snapshot and manifest files by :mod:`neurozarr.direct`.

Opening a subject through Icechunk cost ~45 ms on a cold disk (a CHB-MIT subject), more
than the 1 s window read that followed it; this finds the same nodes in ~2 ms. Anything
the direct reader can't serve (virtual chunks, a newer file spec) goes to Icechunk,
opened only then.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterable
from pathlib import Path
from typing import Any

from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import Buffer, BufferPrototype

from . import direct


class SnapshotStore(Store):
	"""Read-only: ``repo`` at ``snapshot_id``; ``fallback`` opens Icechunk's store."""

	def __init__(self, repo: "direct.Files", snapshot_id: str, fallback: Callable[[], Any]):
		super().__init__(read_only=True)
		self.repo, self.snapshot_id = repo, snapshot_id
		self._fallback_open = fallback
		self._fallback: Any = None
		self._arrays: dict[str, tuple[str, str] | None] = {}  # path -> its chunk key encoding, or None: not an array
		direct.paths(repo, snapshot_id)  # fails here (-> Icechunk) if the snapshot can't be read
		self._is_open = True

	def __eq__(self, other: object) -> bool:
		return isinstance(other, SnapshotStore) and (other.repo, other.snapshot_id) == (self.repo, self.snapshot_id)

	def __hash__(self) -> int:
		return hash((self.repo, self.snapshot_id))

	@property
	def supports_writes(self) -> bool:
		return False

	@property
	def supports_deletes(self) -> bool:
		return False

	@property
	def supports_listing(self) -> bool:
		return True

	def _icechunk(self) -> Any:
		if self._fallback is None:
			self._fallback = self._fallback_open()
		return self._fallback

	def _array(self, path: str) -> tuple[str, str] | None:
		"""(encoding name, separator) if ``path`` is an array node, else None."""
		if path not in self._arrays:
			document = direct.node_json(self.repo, self.snapshot_id, "/" + path)
			found = None
			if document is not None and document.get("node_type") == "array":
				encoding = document.get("chunk_key_encoding", {})
				name = encoding.get("name", "default")
				found = (name, encoding.get("configuration", {}).get("separator", "/" if name == "default" else "."))
			self._arrays[path] = found
		return self._arrays[path]

	def _ref(self, key: str) -> "direct.Chunk | None":
		"""Where ``key``'s bytes are (a zarr.json is its bytes), or None: no such key."""
		if key == "zarr.json" or key.endswith("/zarr.json"):
			document = direct.node_json(self.repo, self.snapshot_id, "/" + key[:-len("zarr.json")].rstrip("/"))
			return None if document is None else json.dumps(document).encode()
		parts = key.split("/")
		for cut in range(len(parts) - 1, -1, -1):  # the array is the longest prefix that is one
			found = self._array("/".join(parts[:cut]))
			if found is None:
				continue
			name, sep = found
			rest = "/".join(parts[cut:])
			if name == "default":
				if not rest.startswith("c"):
					return None
				rest = rest[1:].lstrip(sep)
			index = tuple(int(i) for i in rest.split(sep)) if rest else (0,)
			refs = direct.array_refs(self.repo, self.snapshot_id, "/" + "/".join(parts[:cut]))
			return None if refs is None else refs.get(index)
		return None

	async def get(self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None) -> Buffer | None:
		try:
			data = await direct.read_ref_async(self.repo, self._ref(key))
		except direct.Unsupported:
			return await self._icechunk().get(key, prototype, byte_range)
		if data is None:
			return None
		if isinstance(byte_range, RangeByteRequest):
			data = data[byte_range.start:byte_range.end]
		elif isinstance(byte_range, OffsetByteRequest):
			data = data[byte_range.offset:]
		elif isinstance(byte_range, SuffixByteRequest):
			data = data[-byte_range.suffix:]
		return prototype.buffer.from_bytes(data)

	async def get_partial_values(self, prototype: BufferPrototype,
								 key_ranges: Iterable[tuple[str, ByteRequest | None]]) -> list[Buffer | None]:
		return [await self.get(key, prototype, byte_range) for key, byte_range in key_ranges]

	async def exists(self, key: str) -> bool:
		try:
			return self._ref(key) is not None
		except direct.Unsupported:
			return bool(await self._icechunk().exists(key))

	async def set(self, key: str, value: Buffer) -> None:
		raise PermissionError("read-only store")

	async def delete(self, key: str) -> None:
		raise PermissionError("read-only store")

	# Listing covers nodes (each node's zarr.json), not chunk keys: zarr finds a group's
	# members this way; nothing here reads by listing chunks.
	# ponytail: no chunk keys in list/list_prefix; add them from the manifests if a caller ever needs them
	async def list(self) -> AsyncIterator[str]:
		for path in direct.paths(self.repo, self.snapshot_id):
			yield (path.strip("/") + "/zarr.json").lstrip("/")

	async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
		async for key in self.list():
			if key.startswith(prefix):
				yield key

	async def list_dir(self, prefix: str) -> AsyncIterator[str]:
		base = prefix.strip("/")
		start = "/" + base + "/" if base else "/"
		children = set()
		for path in direct.paths(self.repo, self.snapshot_id):
			if path == "/" + base or (not base and path == "/"):
				children.add("zarr.json")
			elif path.startswith(start):
				children.add(path[len(start):].split("/", 1)[0])
		for child in sorted(children):
			yield child
