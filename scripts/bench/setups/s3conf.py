"""One S3 endpoint for every setup's reads over S3 (s3_run.py). A store is an S3 URL,
``s3://bucket/prefix``; the endpoint and keys come from the environment:

	NZ_S3_ENDPOINT          http://host:port (an S3 server of our own, e.g. versitygw)
	AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
	NZ_S3_CLIENT            fsspec (s3fs, default) or obstore: the client of the setups that
	                        have a choice (plain Zarr, h5py formats, BIDS downloads); each
	                        setup is measured with the faster one on the tuning sample.
	                        neurozarr, virtual references (Icechunk) and TileDB have their own.
"""

from __future__ import annotations

import io
import os
from functools import cache
from typing import Any
from urllib.parse import urlparse

REGION = "us-east-1"


def is_s3(store: Any) -> bool:
	return str(store).startswith("s3://")


def split(url: str) -> tuple[str, str]:
	"""(bucket, key prefix) of an S3 URL."""
	parsed = urlparse(str(url))
	return parsed.netloc, parsed.path.strip("/")


def join(url: Any, *parts: str) -> str:
	return "/".join([str(url).rstrip("/"), *(p.strip("/") for p in parts if p)])


def endpoint() -> str:
	return os.environ["NZ_S3_ENDPOINT"]


def _keys() -> tuple[str, str]:
	return os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"]


def fs_options() -> dict[str, Any]:
	"""s3fs's options (fsspec's storage_options)."""
	key, secret = _keys()
	return {"key": key, "secret": secret, "client_kwargs": {"endpoint_url": endpoint(), "region_name": REGION}}


@cache
def fs() -> Any:
	"""An s3fs filesystem: how h5py, zarr and pandas users reach S3 (fsspec)."""
	import s3fs  # type: ignore[import-untyped]
	return s3fs.S3FileSystem(**fs_options())


def icechunk_options() -> dict[str, Any]:
	"""Keyword arguments of icechunk.s3_storage (and of neurozarr's Repo.open)."""
	key, secret = _keys()
	return {"endpoint_url": endpoint(), "allow_http": True, "force_path_style": True, "region": REGION,
			"access_key_id": key, "secret_access_key": secret}


def icechunk_storage(url: str) -> Any:
	import icechunk
	bucket, prefix = split(url)
	return icechunk.s3_storage(bucket=bucket, prefix=prefix, **icechunk_options())


def tiledb_config() -> dict[str, str]:
	"""TileDB's own S3 client (its VFS), pointed at the same endpoint."""
	key, secret = _keys()
	parsed = urlparse(endpoint())
	return {"vfs.s3.endpoint_override": parsed.netloc, "vfs.s3.scheme": parsed.scheme,
			"vfs.s3.use_virtual_addressing": "false", "vfs.s3.region": REGION,
			"vfs.s3.aws_access_key_id": key, "vfs.s3.aws_secret_access_key": secret}


def client() -> str:
	name = os.environ.get("NZ_S3_CLIENT", "fsspec")
	if name not in ("fsspec", "obstore"):
		raise ValueError(f"NZ_S3_CLIENT={name}: fsspec or obstore")
	return name


@cache
def obstore_store(bucket: str) -> Any:
	"""obstore's S3 client (Rust), for one bucket."""
	from obstore.store import S3Store
	key, secret = _keys()
	parsed = urlparse(endpoint())
	return S3Store(bucket, endpoint=endpoint(), region=REGION, access_key_id=key, secret_access_key=secret,
				   virtual_hosted_style_request=False, client_options={"allow_http": parsed.scheme == "http"})


def open_file(url: str) -> Any:
	"""A seekable read-only file object of one object, through the chosen client."""
	bucket, key = split(url)
	if client() == "obstore":
		import obstore
		return _Reader(obstore.open_reader(obstore_store(bucket), key))
	return fs().open(f"{bucket}/{key}", "rb")


class _Reader(io.RawIOBase):
	"""obstore's reader as a Python file: h5py wants bytes, obstore hands back its own Bytes."""

	def __init__(self, reader: Any) -> None:
		self._r = reader

	def readable(self) -> bool:
		return True

	def seekable(self) -> bool:
		return True

	def seek(self, offset: int, whence: int = 0) -> int:
		return int(self._r.seek(offset, whence))

	def tell(self) -> int:
		return int(self._r.tell())

	def readinto(self, buffer: Any) -> int:
		data = memoryview(self._r.read(len(buffer)))
		buffer[:len(data)] = data
		return len(data)

	def close(self) -> None:
		self._r.close()
		super().close()


def cat(url: str) -> bytes:
	bucket, key = split(url)
	if client() == "obstore":
		import obstore
		return bytes(obstore.get(obstore_store(bucket), key).bytes())
	return bytes(fs().cat(f"{bucket}/{key}"))


def list_keys(url: str) -> list[str]:
	"""Every object's full URL under a prefix (recursive)."""
	bucket, key = split(url)
	if client() == "obstore":
		import obstore
		return [f"s3://{bucket}/{m['path']}" for batch in obstore.list(obstore_store(bucket), prefix=key.rstrip("/") + "/")
				for m in batch]
	return [f"s3://{k}" for k in fs().find(f"{bucket}/{key}")]


def list_dir(url: str) -> list[str]:
	"""The names directly under a prefix (one level)."""
	bucket, key = split(url)
	if client() == "obstore":
		import obstore
		found = obstore.list_with_delimiter(obstore_store(bucket), prefix=key.rstrip("/") + "/")
		return sorted({p.rstrip("/").rsplit("/", 1)[-1] for p in found["common_prefixes"]} |
					  {o["path"].rsplit("/", 1)[-1] for o in found["objects"]})
	return sorted(p.rstrip("/").rsplit("/", 1)[-1] for p in fs().ls(f"{bucket}/{key}", detail=False))


def download(urls: list[str], paths: list[str]) -> None:
	if client() == "obstore":
		import obstore
		for url, path in zip(urls, paths):
			bucket, key = split(url)
			with open(path, "wb") as out:
				for part in obstore.get(obstore_store(bucket), key).stream():
					out.write(part)
	else:
		fs().get([u[len("s3://"):] for u in urls], paths)


def zarr_store(url: str) -> Any:
	"""A read-only zarr store over ``url``: zarr's FsspecStore or its ObjectStore (obstore)."""
	from zarr.storage import FsspecStore, ObjectStore
	if client() == "obstore":
		from obstore.store import S3Store
		bucket, prefix = split(url)
		key, secret = _keys()
		store = S3Store(bucket, prefix=prefix, endpoint=endpoint(), region=REGION, access_key_id=key,
						secret_access_key=secret, virtual_hosted_style_request=False,
						client_options={"allow_http": urlparse(endpoint()).scheme == "http"})
		return ObjectStore(store, read_only=True)
	return FsspecStore.from_url(url, storage_options=fs_options(), read_only=True)
