"""Reads of a local store go around Icechunk's chunk path (neurozarr/direct.py): they must
return exactly what Icechunk returns, at every version."""
import mne
import numpy as np
import pandas as pd

from neurozarr import CodecConfig, Repo, direct
from neurozarr.read import views_in


def _icechunk(store):
	repo = Repo.open(store)
	repo._icechunk_reads = True
	return repo


def _everything(repo, version=None):
	"""Every item's path, kind, attrs and contents, as this repo reads them."""
	out = {}
	for sub in repo.subjects(version=version):
		for view in views_in(repo.root_of(sub, version), base_path=sub):
			entry = [type(view).__name__, getattr(view, "meta", None)]
			if type(view).__name__ == "RecordingView":
				entry.append(np.asarray(view.data()[0]).tolist())
			elif type(view).__name__ == "TableView":
				entry.append(view.df().to_dict("list"))
			elif type(view).__name__ == "ArrayView":
				entry.append(np.asarray(view.array[...]).tolist())
			out[view.path] = entry
	out["_dataset"] = repo.root_of("_dataset", version).attrs.asdict()
	return out


def test_a_local_store_reads_the_same_without_icechunk(tmp_path):
	"""Every item, its attrs and its contents, at the head and at an older version: the
	direct store (no Icechunk) and Icechunk itself read the same."""
	store = tmp_path / "store"
	repo = Repo.init(store, codec=CodecConfig(max_chunk_samples=500))
	for sub in ("sub-1", "sub-2"):
		raw = mne.io.RawArray(np.random.default_rng(len(sub)).normal(scale=1e-5, size=(3, 1800)),
							  mne.create_info(["a", "b", "c"], 100.0, "eeg"), verbose=False)
		raw.set_annotations(mne.Annotations([1.0, 4.5], [0.5, 0.1], ["x", "y"]))
		visit = repo.create_subject(sub, attrs={"age": 7}).add_visit("ses-1")
		visit.add_recording(raw, task="rest", datatype="eeg")
		visit.add_table(pd.DataFrame({"trial": [1, 2], "kind": ["go", "stop"]}), task="rest")  # small: inline attrs
		visit.add_table(pd.DataFrame({"t": np.arange(5000.0), "label": ["x"] * 5000}), task="long")  # stored as arrays
		visit.add_array("map", np.arange(12.0).reshape(3, 4), ("row", "col"), datatype="anat")
	repo.commit("first")
	first = Repo.open(store).resolve()
	repo = Repo.open(store, mode="a")
	repo.subject("sub-2").visit("ses-1").recording(task="rest").set_attrs({"note": "checked"})
	repo.commit("second")

	direct_repo = Repo.open(store)
	root = direct_repo.root_of("sub-1")
	assert type(root.store).__name__ == "SnapshotStore", "local reads should not open Icechunk"
	for version in (None, first):
		assert _everything(direct_repo, version) == _everything(_icechunk(store), version)
	assert direct_repo.get("sub-2/ses-1/eeg/task-rest").meta.get("note") == "checked"
	assert "note" not in direct_repo.get("sub-2/ses-1/eeg/task-rest", version=first).meta


def test_direct_reads_match_icechunk_at_every_version(tmp_path):
	store = tmp_path / "store"
	raw = mne.io.RawArray(np.random.default_rng(3).normal(scale=1e-5, size=(70, 5000)),
						  mne.create_info([f"c{i}" for i in range(70)], 250.0, "eeg"), verbose=False)
	repo = Repo.init(store, codec=CodecConfig(max_chunk_samples=1000))  # 2 channel blocks x 5 time chunks
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="A")
	repo.commit("first")
	first = Repo.open(store).resolve()

	repo = Repo.open(store, mode="a")
	rec = repo.subject("sub-1").visit("ses-1").recording(task="A")
	values, _ = rec.data(start=1500, stop=1600, picks=[66])
	rec.write(values + 1.0, start=1500, picks=[66])
	repo.commit("edit")

	for version in (None, first):
		view = Repo.open(store).get(rec.path, version=version)
		array = view.array
		assert array.chunks[0] < array.shape[0] and array.chunks[1] < array.shape[1]
		assert direct.chunk_reader(array.store, array.store_path.path) is not None, "direct path not used"
		via_icechunk = _icechunk(store).get(rec.path, version=version).array[...]
		assert np.array_equal(array[...], via_icechunk)  # zarr over the direct store, its own decode
		assert np.array_equal(view.data()[0], via_icechunk)
		for start, stop in ((0, 1), (999, 1001), (1550, 4999), (4321, None)):
			assert np.array_equal(view.data(start=start, stop=stop)[0], via_icechunk[:, start:stop])
		assert np.array_equal(view.data(picks=[69, 3, 66])[0], via_icechunk[[69, 3, 66]])
	edited = Repo.open(store).get(rec.path).data(start=1500, stop=1600, picks=[66])[0]
	old = Repo.open(store).get(rec.path, version=first).data(start=1500, stop=1600, picks=[66])[0]
	assert np.allclose(edited, old + 1.0) and not np.array_equal(edited, old)


def test_looking_up_one_chunk_ref_finds_what_parsing_them_all_finds(tmp_path):
	"""Refs are binary-searched one at a time (Icechunk keeps them sorted); with few
	lookups that path is used, and it must agree with the full parse at every version."""
	store = tmp_path / "store"
	raw = mne.io.RawArray(np.random.default_rng(5).normal(scale=1e-5, size=(2, 400_000)),
						  mne.create_info(["a", "b"], 100.0, "eeg"), verbose=False)
	repo = Repo.init(store, codec=CodecConfig(max_chunk_samples=2000))  # 200 time chunks, each its own file
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="A")
	repo.commit("first")
	first = Repo.open(store).resolve()
	repo = Repo.open(store, mode="a")
	view = repo.subject("sub-1").visit("ses-1").recording(task="A")
	values, _ = view.data(start=199_990, stop=204_100, picks=[1])
	view.write(values * 2, start=199_990, picks=[1])
	repo.commit("edit")
	DATA = "/" + view.path.split("/", 1)[1] + "/data"

	for version in (first, None):
		snapshot = Repo.open(store)._manifest(version).subject_snapshots["sub-1"]
		every = dict(direct.array_refs(store / "sub-1", snapshot, DATA))
		assert len(every) == 200 and all(isinstance(r, tuple) for r in every.values())  # refs to chunk files
		probe = [(0, 0), (0, 99), (0, 100), (0, 101), (0, 102), (0, 199), (1, 0), (0, 200), (0, 57)]
		lazy = direct._refs(store / "sub-1", direct._Snapshot(
			direct._load(store / "sub-1" / "snapshots" / snapshot, direct._SNAPSHOT), snapshot),
			direct._snapshot(store / "sub-1", snapshot).node(DATA))
		assert [lazy.get(i) for i in probe] == [every.get(i) for i in probe]
		assert lazy._all is None, "lookups should not have parsed every ref"


def test_threads_passing_the_lookup_budget_together_parse_the_refs_once(tmp_path, monkeypatch):
	"""A read's decode threads pass the lookup budget at once; one parses, the rest wait."""
	import threading
	import time
	store = tmp_path / "store"
	raw = mne.io.RawArray(np.random.default_rng(1).normal(scale=1e-5, size=(1, 100_000)), mne.create_info(["a"], 100.0, "eeg"), verbose=False)
	repo = Repo.init(store, codec=CodecConfig(max_chunk_samples=2000))
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="A")
	repo.commit("first")
	view = Repo.open(store).subject("sub-1").visit("ses-1").recording(task="A")
	snapshot = Repo.open(store)._manifest(None).subject_snapshots["sub-1"]
	DATA = "/" + view.path.split("/", 1)[1] + "/data"
	fresh = direct._Snapshot(direct._load(store / "sub-1" / "snapshots" / snapshot, direct._SNAPSHOT), snapshot)
	refs = direct._refs(store / "sub-1", fresh, fresh.node(DATA))
	refs._budget = 0
	parses, real = [], direct._ref_of
	monkeypatch.setattr(direct, "_ref_of", lambda r: (parses.append(1), time.sleep(0.001), real(r))[2])  # slow, so threads overlap
	start = threading.Barrier(16)
	threads = [threading.Thread(target=lambda: (start.wait(), refs.get((0, 0)))) for _ in range(16)]
	for th in threads:
		th.start()
	for th in threads:
		th.join()
	assert len(parses) == 50


def test_a_store_on_s3_reads_the_same_without_icechunk(tmp_path, monkeypatch):
	"""The S3 path of the direct reader (direct.S3Files, through obstore) returns what
	Icechunk returns, at every version: the store's files are served from obstore's
	in-memory store, as from a bucket."""
	from obstore.store import MemoryStore
	import obstore
	store = tmp_path / "store"
	repo = Repo.init(store, codec=CodecConfig(max_chunk_samples=500))
	raw = mne.io.RawArray(np.random.default_rng(5).normal(scale=1e-5, size=(3, 1800)),
						  mne.create_info(["a", "b", "c"], 100.0, "eeg"), verbose=False)
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="rest", datatype="eeg")
	repo.commit("first")
	first = Repo.open(store).resolve()
	repo = Repo.open(store, mode="a")
	repo.subject("sub-1").visit("ses-1").recording(task="rest").set_attrs({"note": "checked"})
	repo.commit("second")

	bucket = MemoryStore()
	for path in store.rglob("*"):
		if path.is_file():
			obstore.put(bucket, str(path.relative_to(store)), path.read_bytes())
	gets = []
	read = direct.S3Files.read
	monkeypatch.setattr(direct.S3Files, "read", lambda self, *a: gets.append(self.key) or read(self, *a))
	get_range_async = obstore.get_range_async  # several chunks of a read: fetched async

	async def counted(store, key, **kw):
		gets.append(key)
		return await get_range_async(store, key, **kw)
	monkeypatch.setattr(obstore, "get_range_async", counted)
	monkeypatch.setattr(direct, "repo_files", lambda target, repo_id, options=None: direct.S3Files(bucket, repo_id))
	direct._FILES.clear()

	s3_repo = Repo.open(store)
	for version in (None, first):
		assert _everything(s3_repo, version) == _everything(_icechunk(store), version)
	assert any(key.startswith("sub-1/chunks/") for key in gets), "chunks should be read through S3Files"
	assert s3_repo.get("sub-1/ses-1/eeg/task-rest").meta.get("note") == "checked"
	array = s3_repo.get("sub-1/ses-1/eeg/task-rest").array  # zarr's own reads: SnapshotStore.get, async
	assert type(array.store_path.store).__name__ == "SnapshotStore"
	np.testing.assert_array_equal(array[:], _icechunk(store).get("sub-1/ses-1/eeg/task-rest").array[:])


def test_s3_options_the_direct_reader_cannot_pass_on_leave_reads_to_icechunk():
	assert isinstance(direct.repo_files("s3://b/store", "sub-1", {"region": "us-east-1"}), direct.S3Files)
	assert direct.repo_files("s3://b/store", "sub-1", {"requester_pays": True}) is None
	assert direct.repo_files("gs://b/store", "sub-1") is None
	assert direct.repo_files("s3://b/store", "sub-1", {"anonymous": True}).key == "store/sub-1"
