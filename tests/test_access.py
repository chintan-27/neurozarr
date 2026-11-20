"""What is read: the access log, chunk rank, prefetch, record and replay."""
import mne
import numpy as np
import pytest

import neurozarr.read as nzread
from neurozarr import CodecConfig, Repo, event, subject
from neurozarr.access import rank
from neurozarr.units import s


@pytest.fixture
def store(tmp_path, monkeypatch):
	monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # a log of its own
	path = str(tmp_path / "s")
	repo = Repo.init(path, codec=CodecConfig(max_chunk_samples=500))
	for sub in range(4):
		raw = mne.io.RawArray(np.random.default_rng(sub).standard_normal((2, 3000)) * 1e-5,
							  mne.create_info(["a", "b"], 100.0, "eeg"), verbose=False)
		raw.set_annotations(mne.Annotations([2.0, 12.0], [0.1, 0.1], ["go", "stop"]))
		repo.create_subject(f"sub-{sub}").add_visit("ses-1").add_recording(raw, task="rest", datatype="eeg")
	repo.commit("import")
	return path


def _plan(repo, sub):
	return repo.select.subjects(subject.id == sub).recordings().events(event.trial_type == "go").around(0, 1 * s)


def test_plans_are_logged_and_linked(store):
	repo = Repo.open(store)
	repo.access_log.clear()
	_plan(repo, "sub-0").load()
	_plan(repo, "sub-1").load()
	_plan(repo, "sub-0").load()
	reads = repo.access_log.reads()
	assert reads[("sub-0/ses-1/eeg/task-rest", 0, 0)] == 2 and reads[("sub-1/ses-1/eeg/task-rest", 0, 0)] == 1
	links = repo.access_log.links()
	assert links[(("sub-0/ses-1/eeg/task-rest", 0, 0), ("sub-1/ses-1/eeg/task-rest", 0, 0))] == 1  # one plan, then the next
	assert list(repo.access_log.plans()["chunks"]) == [1, 1, 1]
	assert "events" in repo.access_log.plans()["query"][0]
	off = Repo.open(store)
	off.log_access = False
	_plan(off, "sub-2").load()
	assert ("sub-2/ses-1/eeg/task-rest", 0, 0) not in Repo.open(store).access_log.reads()


def test_chunk_rank_follows_structure_then_what_was_learned():
	counts = {"sub-0/r": 3, "sub-1/r": 3, "sub-2/r": 3}.get
	peers = {"sub-0/r": "sub-1/r", "sub-1/r": "sub-2/r"}.get
	ranked = list(rank([("sub-0/r", 0, 0)], {}, counts, peers))
	assert ranked[0] == ("sub-0/r", 0, 0) and set(ranked[1:3]) == {("sub-0/r", 0, 1), ("sub-1/r", 0, 0)}
	learned = {(("sub-0/r", 0, 0), ("sub-2/r", 0, 2)): 10}  # always read right after
	assert list(rank([("sub-0/r", 0, 0)], learned, counts, peers))[1] == ("sub-2/r", 0, 2)


def test_prefetch_reads_the_next_subjects_chunks_ahead(store):
	repo = Repo.open(store)
	nzread._CHUNK_CACHE.clear()
	plan = _plan(repo, "sub-0")
	plan.load(prefetch=4)
	assert plan.prefetching.result() == 4
	read = []
	real = nzread.direct.read_ref
	nzread.direct.read_ref = lambda repo_, ref: read.append(ref) or real(repo_, ref)
	try:
		got = _plan(repo, "sub-1").load()  # the same windows of the next subject: ranked, fetched ahead
		cold = _plan(repo, "sub-3").load()  # two subjects on: not among the 4 fetched
	finally:
		nzread.direct.read_ref = real
	assert len(got) == 1 and len(cold) == 1
	assert len(read) == 1  # only sub-3's chunk came from disk


def test_record_save_and_replay(store, tmp_path):
	repo = Repo.open(store)
	with repo.record() as reads:
		_plan(repo, "sub-2").load()
		_plan(repo, "sub-3").load()
	assert len(reads.plans) == 2 and reads.chunks == 2
	reads.save(tmp_path / "reads.json")
	_plan(repo, "sub-1").save(tmp_path / "one.json")
	nzread._CHUNK_CACHE.clear()
	done = Repo.open(store).replay(tmp_path / "reads.json")
	assert done["plans"] == 2 and done["chunks"] == 2
	assert len(nzread._CHUNK_CACHE) == 2
	assert Repo.open(store).replay(tmp_path / "one.json")["chunks"] == 1
