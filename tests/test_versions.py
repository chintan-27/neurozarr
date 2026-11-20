"""Search across versions: diff, since, and the result cache. A diff must equal running
the chain on both whole versions; a cached or incrementally updated result must equal a
fresh search."""
import mne
import numpy as np
import pytest

from neurozarr import Repo, channel, event, recording, segment, session, subject, window
from neurozarr.chain import Selection
from neurozarr.units import s, uV

INFO = mne.create_info(["a", "b"], 100.0, "eeg")


def _raw(sub, loud=False):
	data = np.random.default_rng(sub).standard_normal((2, 1000)) * 1e-5
	if loud:
		data[1, 300:400] *= 40
	raw = mne.io.RawArray(data, INFO, verbose=False)
	raw.set_annotations(mne.Annotations([1.0, 5.0], [0.1, 0.1], ["go", "stop" if sub % 2 else "go"]))
	return raw


@pytest.fixture(scope="module")
def versions(tmp_path_factory):
	"""v1: 20 subjects. v2: sub-03's data corrected (a loud second), sub-05's recording
	relabelled, sub-07's recording removed, sub-20 added."""
	path = str(tmp_path_factory.mktemp("store") / "s")
	repo = Repo.init(path)
	for sub in range(20):
		repo.create_subject(f"sub-{sub:02d}", {"age": 5 + sub}).add_visit("ses-1").add_recording(
			_raw(sub, loud=sub % 6 == 0), task="rest", datatype="eeg")
	v1 = repo.commit("one")
	writer = Repo.open(path, mode="a")
	view = writer.get("sub-03/ses-1/eeg/task-rest")
	values, _ = view.data(start=300, stop=400)
	view.write(values * 40, start=300)
	writer.get("sub-05/ses-1/eeg/task-rest").set_attrs({"Manufacturer": "Other"})
	writer.rm("sub-07/ses-1/eeg/task-rest", recursive=True)
	writer.create_subject("sub-20", {"age": 30}).add_visit("ses-1").add_recording(_raw(20, loud=True), task="rest",
																					  datatype="eeg")
	v2 = writer.commit("two")
	return path, v1, v2


CHAINS = {
	"recordings": lambda sel: sel.recordings(recording.task == "rest"),
	"loud segments": lambda sel: sel.segments(segment.data.rms > 100 * uV),
	"loud windows": lambda sel: sel.windows(segment.any(segment.data.rms > 100 * uV)),
	"subjects with a loud second": lambda sel: sel.recordings(segment.any(segment.data.rms > 100 * uV)).subjects(),
	"stop events": lambda sel: sel.events(event.trial_type == "stop"),
	"channel b": lambda sel: sel.channels(channel.name == "b"),
	"sessions": lambda sel: sel.subjects(subject.age > 6).sessions(),
}


def _keys(sel):
	return set(sel._run()[0].keys)


@pytest.fixture(params=[1, 10**6], ids=["packed", "per-subject"])
def repo(request, versions, monkeypatch):
	import neurozarr.index as nzindex
	monkeypatch.setattr(nzindex, "PACK_MIN", request.param)
	monkeypatch.setenv("NEUROZARR_RESULT_CACHE", "0")
	return Repo.open(versions[0])


def test_diff_equals_comparing_both_whole_versions(repo, versions):
	_, v1, v2 = versions
	for name, chain in CHAINS.items():
		a, b = _keys(chain(repo.select.at(v1))), _keys(chain(repo.select.at(v2)))
		d = chain(repo.select.at(v1)).diff(v2)
		assert _keys(d.added) == b - a and _keys(d.removed) == a - b, name
		assert set(d.changes) <= a & b, name
		assert d.compared == 4 and d.subjects == 20  # only the changed subjects searched
		assert _keys(chain(repo.select).since(v1)) == (b - a) | set(d.changes), name
	rec = CHAINS["recordings"](repo.select.at(v1)).diff(v2)
	assert set(rec.changes) == {"sub-03/ses-1/eeg/task-rest", "sub-05/ses-1/eeg/task-rest"}
	assert "data" in rec.changes["sub-03/ses-1/eeg/task-rest"]
	assert any("Manufacturer" in w for w in rec.changes["sub-05/ses-1/eeg/task-rest"])
	assert rec.removed.ids == ["sub-07/ses-1/eeg/task-rest"] and rec.added.ids == ["sub-20/ses-1/eeg/task-rest"]
	loud = CHAINS["loud segments"](repo.select.at(v1)).diff(v2)
	assert {k[0] for k in loud.added.ids} == {"sub-03/ses-1/eeg/task-rest", "sub-20/ses-1/eeg/task-rest"}
	assert "searched  4 of 20" in loud.explain() and set(loud.df.status) == {"added"}


def test_cached_and_incremental_results_equal_a_fresh_search(versions, monkeypatch, tmp_path):
	path, v1, v2 = versions
	monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
	monkeypatch.setattr(Selection, "_CACHE_FROM", 0.0)
	for name, chain in CHAINS.items():
		monkeypatch.setenv("NEUROZARR_RESULT_CACHE", "0")
		fresh1, fresh2 = chain(Repo.open(path).select.at(v1)), chain(Repo.open(path).select.at(v2))
		want1, want2 = fresh1.ids, fresh2.ids
		monkeypatch.setenv("NEUROZARR_RESULT_CACHE", "1")
		assert chain(Repo.open(path).select.at(v1)).ids == want1, name  # computed, then kept
		cached = chain(Repo.open(path).select.at(v1))
		assert cached.ids == want1 and "from the result cache" in str(cached.explain()), name
		later = chain(Repo.open(path).select.at(v2))
		assert later.ids == want2, name
		assert "4 of 21 subjects changed since, searched again" in str(later.explain()), name
		assert later.df.equals(fresh2.df), name  # rebuilt from keys: the same rows
	loud = CHAINS["loud segments"](Repo.open(path).select.at(v2))
	assert loud.around(0, 0).load().arrays  # a rebuilt result reads like any other
