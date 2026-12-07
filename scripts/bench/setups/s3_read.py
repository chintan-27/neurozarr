"""Every setup read over S3, the way its users read from S3 -- for s3_run.py. The local
adapters (s1_neurozarr.py ... s7_virtual.py) stay as they are; this reuses their decoding
(scale, offset, layout) and changes only where the bytes come from.

Bucket layout, per dataset (``s3://<bucket>/<dataset>/``):

	source/     the dataset's original files (BIDS and virtual references read these)
	<setup>/    each setup's store, as converted locally (DataLad's .git left out: reads
	            never touch it), symlinks to annexed content resolved to the files

How each setup reads:

- s1 neurozarr: ``Repo.open("s3://...")`` -- Icechunk's own S3 client (neurozarr's direct
  reader is for local disks only).
- s5 plain Zarr: neurozarr's views over zarr's FsspecStore (s3fs) or ObjectStore (obstore).
- s3 NWB, s4 HDF5: h5py on a file object -- s3fs's (as the NWB/DANDI streaming guides
  do, its default caching) or obstore's.
- s6 TileDB: TileDB's own S3 client (its VFS).
- s7 virtual references: the Icechunk repository on S3, its references pointing at
  ``source/`` on S3 (converted with that prefix: ``convert_virtual``).
- s2 BIDS: no partial reads over S3 -- a read downloads the recording's files (what
  ``datalad get`` or ``aws s3 cp`` does, with s3fs or obstore), then mne opens them as locally. A search lists
  the objects under ``source/`` and names recordings as the local reader does.

The client of plain Zarr, the h5py formats and BIDS downloads is NZ_S3_CLIENT (s3conf.py).
Every function takes a store URL; ``run.py`` hands it over as a Path, which folds the
``//`` -- ``_url`` puts it back.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import s3conf
from common import Rec, matches, split_id


def _url(store: Any) -> str:
	text = str(store)
	return "s3://" + text[len("s3:/"):].lstrip("/") if text.startswith("s3:/") else text


def _key(url: str) -> str:
	"""bucket/key, as s3fs names an object."""
	return url[len("s3://"):]


def _dataset_url(store: str) -> str:
	"""s3://bucket/<dataset>: a store's parent."""
	return store.rsplit("/", 1)[0]


def _config(store: str) -> dict[str, Any]:
	"""The setup's config.json, saved beside its store when it was converted."""
	try:
		return dict(json.loads(s3conf.cat(s3conf.join(store, "config.json"))))
	except (FileNotFoundError, OSError):
		return {}


# --- s1 neurozarr ---------------------------------------------------------------------

_repos: dict[str, Any] = {}
_views: dict[tuple[str, str], Any] = {}


def _nz(store: Any) -> Any:
	from neurozarr import Repo
	url = _url(store)
	if url not in _repos:
		_repos[url] = Repo.open(url, **s3conf.icechunk_options())
	return _repos[url]


def nz_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
			channels: list[int] | None = None) -> np.ndarray:
	key = (_url(store), rec_id)
	if key not in _views:
		_views[key] = _nz(store).get(rec_id)
	return _views[key].data(start=start, stop=stop, picks=channels)[0]


def nz_search(store: Any, **entities: str) -> list[str]:
	filters = {k: f"{k}-{v}" if k in ("sub", "ses") else v for k, v in entities.items()}
	return sorted(v.path for v in _nz(store).find(**filters) if matches(v.path, **entities))


# --- s5 plain Zarr --------------------------------------------------------------------

def _zarr_root(url: str) -> Any:
	import zarr
	return zarr.open_group(store=s3conf.zarr_store(url), mode="r", zarr_format=3)


def zarr_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
			  channels: list[int] | None = None) -> np.ndarray:
	from neurozarr.read import RecordingView, views_at
	key = (_url(store), rec_id)
	if key not in _views:
		sub = split_id(rec_id)[0]
		group = _zarr_root(s3conf.join(key[0], sub))[rec_id[len(sub) + 1:]]
		_views[key] = next(v for v in views_at(group, rec_id) if isinstance(v, RecordingView))
	return _views[key].data(start=start, stop=stop, picks=channels)[0]


def zarr_search(store: Any, **entities: str) -> list[str]:
	# no index: list the subject folders, walk each one's groups (as the local adapter does)
	from neurozarr.read import RecordingView, views_in
	url, found = _url(store), []
	for sub in s3conf.list_dir(url):
		if sub.startswith("sub-"):
			for view in views_in(_zarr_root(s3conf.join(url, sub)), base_path=sub):
				if isinstance(view, RecordingView) and matches(view.path, **entities):
					found.append(view.path)
	return sorted(found)


# --- s3 NWB, s4 HDF5: h5py on s3fs file objects ------------------------------------------

_files: dict[str, Any] = {}


def _h5(url: str, cache_mb: int) -> Any:
	"""One open file, the last one read only (as the local adapters keep them)."""
	import h5py
	if url not in _files:
		while _files:
			_files.popitem()[1].close()
		_files[url] = h5py.File(s3conf.open_file(url), "r", rdcc_nbytes=cache_mb << 20)
	return _files[url]


def _plugins(config: dict[str, Any]) -> None:
	codec = config.get("codec")
	if codec and (codec["name"] == "zstd" or codec["name"].startswith("blosc-")):
		import hdf5plugin  # type: ignore[import-untyped]  # noqa: F401  (registers the filters)


def nwb_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
			 channels: list[int] | None = None) -> np.ndarray:
	from pynwb import NWBHDF5IO

	import s3_nwb_datalad as local
	url = _url(store)
	config = _config(url)
	_plugins(config)
	path = s3conf.join(url, local._session_file(rec_id))
	key = (path, "nwb")
	if key not in _views:
		_views.clear()
		io = NWBHDF5IO(file=_h5(path, int(config.get("chunk_cache_mb", 1))), mode="r")
		_views[key] = io.read()
	series = _views[key].acquisition[local._series_name(rec_id)]
	data = series.data
	if channels is None:
		return local._physical(series, data[start:stop], None)
	rows = data[start:stop, sorted(channels)][:, np.argsort(np.argsort(channels))]
	return local._physical(series, rows, channels)


def nwb_search(store: Any, **entities: str) -> list[str]:
	# no index: open every session file and read its series' descriptions (as locally)
	from pynwb import NWBHDF5IO
	url = _url(store)
	config = _config(url)
	_plugins(config)
	found = []
	for key in sorted(k for k in s3conf.list_keys(url) if k.endswith(".nwb") and "/" not in k[len(url) + 1:]):
		with NWBHDF5IO(file=_h5(key, int(config.get("chunk_cache_mb", 1))), mode="r") as io:
			for s in io.read().acquisition.values():
				rid = json.loads(s.description)["rec_id"]
				if matches(rid, **entities):
					found.append(rid)
	_files.clear()
	return sorted(found)


def hdf5_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
			  channels: list[int] | None = None) -> np.ndarray:
	import s4_hdf5_datalad as local
	url = _url(store)
	config = _config(url)
	_plugins(config)
	name, inside = local._where(rec_id, config["layout"])
	ds = _h5(s3conf.join(url, name), int(config.get("chunk_cache_mb", 1)))["data" if inside == "/" else f"{inside}/data"]
	if channels is None:
		return local._physical(ds, ds[:, start:stop], None)
	order = np.argsort(channels)
	return local._physical(ds, ds[sorted(channels), start:stop][np.argsort(order)], channels)


def hdf5_search(store: Any, **entities: str) -> list[str]:
	import h5py
	url = _url(store)
	config = _config(url)
	_plugins(config)
	found = []
	for key in sorted(s3conf.list_keys(url)):
		rel = key[len(url) + 1:]
		if not (rel.endswith(".h5") and rel.split("/")[-1].startswith("sub-")):
			continue
		f = _h5(key, int(config.get("chunk_cache_mb", 1)))
		file_id = rel[:-len(".h5")]

		def visit(name: str, obj: Any, file_id: str = file_id) -> None:
			if isinstance(obj, h5py.Dataset) and name.split("/")[-1] == "data" and "sfreq" in obj.attrs:
				inside = name[:-len("data")].rstrip("/")
				rid = f"{file_id}/{inside}" if inside else file_id
				if matches(rid, **entities):
					found.append(rid)
		f.visititems(visit)
	_files.clear()
	return sorted(found)


# --- s6 TileDB: its own S3 client --------------------------------------------------------

def _tiledb() -> Any:
	import tiledb
	tiledb.default_ctx(s3conf.tiledb_config())  # the first call sets it; later ones return it
	return tiledb


def tiledb_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
				channels: list[int] | None = None) -> np.ndarray:
	import s6_tiledb as local
	local._tiledb = _tiledb  # its reads open s3:// URIs with this context
	return local._read(s3conf.join(_url(store), rec_id, "data"), start, stop, channels)


def tiledb_search(store: Any, **entities: str) -> list[str]:
	# no index: list the arrays (every .../data with a schema) and parse their names
	tiledb = _tiledb()
	url, found = _url(store), []
	vfs = tiledb.VFS(ctx=tiledb.default_ctx())

	def walk(uri: str) -> None:
		for child in vfs.ls(uri):
			child = child.rstrip("/")
			if child.endswith("/__schema"):
				continue
			if child.endswith("/data") and vfs.is_dir(child + "/__schema"):
				rid = child[len(url) + 1:-len("/data")]
				if matches(rid, **entities):
					found.append(rid)
			elif vfs.is_dir(child) and not child.rsplit("/", 1)[-1].startswith("__"):
				walk(child)
	walk(url)
	return sorted(found)


# --- s7 virtual references -------------------------------------------------------------

def _virtual_container(source_url: str) -> tuple[str, Any]:
	import icechunk
	bucket, prefix = s3conf.split(source_url)
	opts = s3conf.icechunk_options()
	store = icechunk.s3_store(region=opts["region"], endpoint_url=opts["endpoint_url"], allow_http=True,
							  s3_compatible=True, force_path_style=True)
	config = icechunk.RepositoryConfig.default()
	# a full CHB-MIT read is ~3,600 one-second EDF records, one request each; against one S3
	# server some connects outlast Icechunk's 3 s default, and a virtual fetch is not retried
	# (HPG, Nov 30: 39 of 72 reads failed). A user of a busy server raises it the same way.
	config.storage = icechunk.StorageSettings(timeouts=icechunk.StorageTimeoutSettings(connect_timeout_ms=30_000))
	url = source_url.rstrip("/") + "/"
	config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(url, store))
	return url, config


def convert_virtual(source: Path, store: Path, source_url: str, config: dict[str, Any] | None = None) -> None:
	"""s7's conversion, its references written as S3 URLs under ``source_url`` (the copy
	of ``source`` on S3) instead of local paths."""
	import s7_virtual as local
	local._container = lambda _source: _virtual_container(source_url)
	local.convert(source, store, config)


def _virtual_root(url: str) -> Any:
	import icechunk
	import zarr
	if url not in _repos:
		prefix, config = _virtual_container(s3conf.join(_dataset_url(url), "source"))
		opts = s3conf.icechunk_options()
		credentials = icechunk.containers_credentials({prefix: icechunk.s3_credentials(
			access_key_id=opts["access_key_id"], secret_access_key=opts["secret_access_key"])})
		repo = icechunk.Repository.open(s3conf.icechunk_storage(s3conf.join(url, "repo")), config,
										authorize_virtual_chunk_access=credentials)
		_repos[url] = zarr.open_group(repo.readonly_session("main").store, mode="r")
	return _repos[url]


def virtual_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
				 channels: list[int] | None = None) -> np.ndarray:
	import s7_virtual as local
	return local._physical(_virtual_root(_url(store))[rec_id], start, stop, channels)


def virtual_search(store: Any, **entities: str) -> list[str]:
	root = _virtual_root(_url(store))
	return sorted(path.rsplit("/", 1)[0] for path, node in root.members(max_depth=None)
				  if path.endswith("/data") and hasattr(node, "shape") and matches(path.rsplit("/", 1)[0], **entities))


# --- s2 BIDS files: download, then mne -------------------------------------------------

def _bids_files(store: str) -> dict[str, list[str]]:
	"""Recording id -> its files' keys under source/, from the names alone. Naming a
	recording takes the local reader (it parses names and sidecars); here it runs once,
	at upload, and its answer is saved as bids_index.json beside the store."""
	return dict(json.loads(s3conf.cat(s3conf.join(store, "bids_index.json"))))


def bids_index(source: Path) -> dict[str, list[str]]:
	"""For upload: each recording's files, relative to the dataset folder."""
	from common import rec_id, source_items
	from neurozarr.items import Recording
	from neurozarr.readers.filetypes import companions
	source = Path(source).resolve()
	out = {}
	for item in source_items(source):
		if isinstance(item, Recording):
			main = Path(item.raw.filenames[0]).resolve()
			if main.suffix.lower() == ".fdt":
				main = main.with_suffix(".set")
			files = {main} | {Path(f).resolve() for f in companions(main)}
			out[rec_id(item)] = sorted(str(f.relative_to(source)) for f in files)
	if (source / "dataset_description.json").exists():  # a BIDS folder is read as one (common.reader_for)
		for files in out.values():
			files.append("dataset_description.json")
	return out


_raws: dict[tuple[str, str], Any] = {}


def bids_read(store: Any, rec_id: str, start: int | None = None, stop: int | None = None,
			  channels: list[int] | None = None) -> np.ndarray:
	from neurozarr.readers.filetypes import open_raw, signal_kind
	url = _url(store)
	if (url, rec_id) not in _raws:
		_raws.clear()
		tmp = Path(tempfile.mkdtemp(prefix="bids-s3-"))
		source = s3conf.join(_dataset_url(url), "source")
		files = _bids_files(url)[rec_id]
		for rel in files:
			(tmp / rel).parent.mkdir(parents=True, exist_ok=True)
		s3conf.download([s3conf.join(source, rel) for rel in files], [str(tmp / rel) for rel in files])
		main = tmp / files[0] if len(files) == 1 else next(tmp / f for f in files if signal_kind(tmp / f))
		kind = signal_kind(main)
		if kind is not None and kind.startswith("mne") or kind in ("bti", "nirx"):
			_raws[url, rec_id] = open_raw(main, kind)
		else:  # NWB and the like: as s2's _scan, through neurozarr's reader, over the downloaded files
			from common import rec_id as id_of, source_items
			from neurozarr.items import Recording
			_raws[url, rec_id] = next(i.raw for i in source_items(tmp) if isinstance(i, Recording) and id_of(i) == rec_id)
	return _raws[url, rec_id].get_data(picks=channels, start=start or 0, stop=stop)


def bids_search(store: Any, **entities: str) -> list[str]:
	# a user lists the objects and parses BIDS names (pybids on S3): the listing is timed;
	# the names -> recordings map was made once from the same names at upload
	url = _url(store)
	listed = {k.split("/source/", 1)[1] for k in s3conf.list_keys(s3conf.join(_dataset_url(url), "source"))}
	return sorted(rid for rid, files in _bids_files(url).items() if files[0] in listed and matches(rid, **entities))


# --- the setups -------------------------------------------------------------------------

SETUPS = {
	"s1_neurozarr": (nz_read, nz_search),
	"s3_nwb_datalad": (nwb_read, nwb_search),
	"s4_hdf5_datalad": (hdf5_read, hdf5_search),
	"s5_zarr_datalad": (zarr_read, zarr_search),
	"s6_tiledb": (tiledb_read, tiledb_search),
	"s7_virtual": (virtual_read, virtual_search),
	"s2_bids_datalad": (bids_read, bids_search),
}


def adapter(setup: str) -> Any:
	"""A module-like object with read() and search(), for run.py's steps."""
	read, search = SETUPS[setup.split("@")[0]]
	return SimpleNamespace(read=read, search=search, NAME=f"{setup} over S3")


__all__ = ["adapter", "bids_index", "convert_virtual", "Rec"]
