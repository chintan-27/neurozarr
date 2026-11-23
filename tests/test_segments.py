"""Windows and segments: statistics per second, kept beside each recording, searched
without reading the data. Every query must give what computing the same statistics from
the samples gives, through the packed index and subject by subject."""
import mne
import numpy as np
import pytest

from neurozarr import CodecConfig, Repo, channel, recording, segment, window
from neurozarr.units import s, uV

SFREQ = 100.0


def _data(sub: int, seconds: int) -> np.ndarray:
	rng = np.random.default_rng(sub)
	data = rng.standard_normal((3, int(seconds * SFREQ))) * 10e-6
	if sub % 3 == 0:  # a burst on Cz in seconds 2-4
		data[1, 200:500] *= 30
	if sub % 4 == 1:  # every channel loud in second 6
		data[:, 600:700] *= 25
	return data


@pytest.fixture(scope="module")
def store(tmp_path_factory):
	"""20 subjects, one 10 s recording each (statistics small: inline in its attrs), and a
	100 s one for every fifth subject (big enough for an array of its own)."""
	path = str(tmp_path_factory.mktemp("store") / "s")
	repo = Repo.init(path)
	info = mne.create_info(["Fz", "Cz", "Pz"], SFREQ, "eeg")
	for sub in range(20):
		visit = repo.create_subject(f"sub-{sub:02d}").add_visit("ses-1")
		visit.add_recording(mne.io.RawArray(_data(sub, 10), info, verbose=False), task="short", datatype="eeg")
		if sub % 5 == 0:
			visit.add_recording(mne.io.RawArray(_data(sub, 100), info, verbose=False), task="long", datatype="eeg")
	repo.commit("import")
	return path


@pytest.fixture(scope="module")
def truth(store):
	"""Every second of every channel, from the samples as a read returns them."""
	out = {}
	for view in Repo.open(store).find():
		x, _ = view.data()
		for w in range(-(-x.shape[1] // 100)):
			piece = x[:, w * 100:(w + 1) * 100]
			for c in range(3):
				out[(view.path, c, w)] = {"min": piece[c].min(), "max": piece[c].max(), "mean": piece[c].mean(),
										  "rms": float(np.sqrt(np.mean(piece[c] ** 2))), "name": ["Fz", "Cz", "Pz"][c],
										  "task": view.entities["task"], "start": w * 1.0}
	return out


@pytest.fixture(params=[1, 10**6], ids=["packed", "per-subject"])
def repo(request, store, monkeypatch):
	import neurozarr.index as nzindex
	monkeypatch.setattr(nzindex, "PACK_MIN", request.param)
	return Repo.open(store)


def _keys(truth, test):
	return sorted(k for k, v in truth.items() if test(v))


def test_window_statistics_are_the_samples(store, truth):
	repo = Repo.open(store)
	kinds = set()
	for view in repo.find():
		values, window_s = view.window_stats()
		assert window_s == 1.0
		kinds.add("inline" if "windows" in view.meta["_neurozarr_stats"] else "array")
		for (path, c, w), want in truth.items():
			if path == view.path:
				got = values[:, c, w]
				assert np.allclose(got, [want[k] for k in ("min", "max", "mean", "rms")], rtol=1e-5, atol=1e-11)
	assert kinds == {"inline", "array"}


def test_segment_and_window_queries_match_the_samples(repo, truth):
	sel = repo.select
	loud = 100 * uV
	assert sorted(sel.segments(segment.data.rms > loud).ids) == _keys(truth, lambda v: v["rms"] > 100e-6)
	assert sorted(sel.segments(segment.data.max > 150e-6, segment.data.start >= 3 * s).ids) == \
		_keys(truth, lambda v: v["max"] > 150e-6 and v["start"] >= 3)
	assert sorted(sel.segments((segment.data.rms < 12 * uV) & (channel.name == "Pz"), recording.task == "long").ids) == \
		_keys(truth, lambda v: v["rms"] < 12e-6 and v["name"] == "Pz" and v["task"] == "long")
	assert sorted(sel.segments(~(segment.data.rms > loud), recording.task == "short").ids) == \
		_keys(truth, lambda v: not v["rms"] > 100e-6 and v["task"] == "short")

	by_window: dict = {}
	for (path, c, w), v in truth.items():
		by_window.setdefault((path, w), []).append(v)
	want = sorted(k for k, vs in by_window.items() if sum(v["rms"] > loud.si for v in vs) >= 2)
	assert sorted(sel.windows(segment.count(segment.data.rms > loud) >= 2).ids) == want
	want = sorted(k for k, vs in by_window.items() if 2 <= vs[0]["start"] <= 4 and all(v["rms"] < 40e-6 for v in vs))
	assert sorted(sel.windows(window.data.start.between(2 * s, 4 * s), segment.all(segment.data.rms < 40 * uV)).ids) == want
	assert len(sel.windows()) == len(by_window)

	recs = sorted({k[0] for k in _keys(truth, lambda v: v["rms"] > loud.si)})
	assert sel.recordings(segment.any(segment.data.rms > loud)).ids == recs
	assert sel.segments(segment.data.rms > loud).recordings().ids == recs  # up
	assert sorted(sel.segments(segment.data.rms > loud).channels().ids) == sorted(
		{(p, c) for p, c, _ in _keys(truth, lambda v: v["rms"] > loud.si)})
	assert sorted(sel.channels(channel.name == "Cz").segments(segment.data.rms > loud).ids) == \
		_keys(truth, lambda v: v["rms"] > loud.si and v["name"] == "Cz")  # down from channels
	assert sorted(sel.windows(segment.count(segment.data.rms > loud) >= 2).segments(segment.data.rms > loud).ids) == \
		sorted(k for k in _keys(truth, lambda v: v["rms"] > loud.si) if (k[0], k[2]) in set(
			x for x, vs in by_window.items() if sum(v["rms"] > loud.si for v in vs) >= 2))


def test_spans_results_and_explain(repo, truth):
	burst = repo.select.channels(channel.name == "Cz").segments(segment.data.rms > 100 * uV)
	spans = burst.spans()
	for row in spans.itertuples():
		ws = sorted(w for p, c, w in burst.ids if p == row.recording and c == row.channel)
		assert row.windows >= 1 and row.start in [w * 1.0 for w in ws]
	assert (spans.windows == 3).any()  # seconds 2-4 merged into one span
	frame = burst.df
	assert {"recording", "channel", "channel_name", "window", "data.rms", "data.start"} <= set(frame.columns)
	assert set(frame.channel_name) == {"Cz"}
	stats = repo.select.segments(segment.data.rms > 100 * uV).stats(segment.data.rms)
	assert stats["min"] > 100e-6
	text = str(repo.select.segments(segment.data.rms > 100 * uV).explain())
	assert "not read" in text
	first = next(iter(burst))
	assert first.recording and first["channel_name"] == "Cz"


def test_a_correction_shows_up_and_windows_can_be_turned_off(tmp_path):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	info = mne.create_info(["a", "b"], SFREQ, "eeg")
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(
		mne.io.RawArray(np.zeros((2, 500)), info, verbose=False), task="rest")
	repo.commit("one")
	assert len(Repo.open(store).select.segments(segment.data.max > 0)) == 0
	writer = Repo.open(store, mode="a")
	view = writer.get("sub-1/ses-1/ieeg/task-rest")
	values, _ = view.data(start=250, stop=251)
	view.write(values[1:2] + 1e-3, start=250, picks="b")
	writer.commit("spike")
	assert Repo.open(store).select.segments(segment.data.max > 0).ids == [("sub-1/ses-1/ieeg/task-rest", 1, 2)]

	off = str(tmp_path / "off")
	repo = Repo.init(off, codec=CodecConfig(stats_window_s=0))
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(
		mne.io.RawArray(np.ones((2, 500)), info, verbose=False), task="rest")
	repo.commit("one")
	reader = Repo.open(off)
	assert reader.get("sub-1/ses-1/ieeg/task-rest").window_stats() is None
	assert len(reader.select.windows()) == 0 and len(reader.select.recordings(channel.any(channel.data.max > 0))) == 1


@pytest.mark.parametrize("seconds", [10.5, 100.5])  # per-second statistics inline in attrs / in their own array
def test_a_correction_updates_statistics_as_a_full_recompute_would(tmp_path, seconds, monkeypatch):
	"""Only the touched seconds are re-read; the result must match recomputing everything."""
	import neurozarr.writer as nzwriter
	from neurozarr.writer import ChannelStats, scale_offset, stats_attr, stats_of_array
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	info = mne.create_info(["Fz", "Cz", "Pz"], SFREQ, "eeg")
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(
		mne.io.RawArray(_data(3, seconds), info, verbose=False), task="rest", datatype="eeg")
	repo.commit("one")
	path = "sub-1/ses-1/eeg/task-rest"
	writer = Repo.open(store, mode="a")
	view = writer.get(path)
	n = view.shape[1]
	monkeypatch.setattr(nzwriter, "stats_of_array", lambda *a: pytest.fail("re-read the whole recording"))
	values, _ = view.data(start=150, stop=420, picks="Cz")  # part of seconds 1-4, one channel
	view.write(values * 3, start=150, picks="Cz")
	values, _ = view.data(start=n - 30, stop=n)  # the last, partial second, every channel
	view.write(values[:, ::-1], start=n - 30)
	writer.commit("corrections")
	monkeypatch.undo()

	got = Repo.open(store).get(path)
	assert (got.meta["_neurozarr_stats"].get("windows") is None) == (seconds > 50)  # both layouts covered
	stats: ChannelStats = stats_of_array(got.array, got.meta, int(SFREQ))
	scale, offset = scale_offset(got.meta)
	want, want_windows = stats_attr(stats, scale, offset, SFREQ)
	have = got.meta["_neurozarr_stats"]
	for key in ("min", "max", "mean", "rms", "window_rms_min", "window_rms_max", "window_mean_min", "window_mean_max"):
		assert np.allclose(np.array(have[key], dtype=float), np.array(want[key], dtype=float), rtol=1e-5), key
	windows, _ = got.window_stats()
	expected = stats.windows(scale, offset)
	assert np.allclose(windows, expected, rtol=1e-6, equal_nan=True)
