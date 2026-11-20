"""Read plans: what a selection needs, from the catalog, then read once. Each window must
equal the same window read with view.data(), and the chunks the plan names must be
exactly the chunks read."""
import mne
import numpy as np
import pytest

import neurozarr.read as nzread
from neurozarr import CodecConfig, Repo, ValidationError, channel, event, recording, segment
from neurozarr.units import s, uV

SFREQ, N = 100.0, 3000
NAMES = ["Ch0", "Ch1", "Ch2", "Ch3"]
ONSETS = [0.1, 5.0, 5.3, 5.6, 29.9]  # near the start, three in one chunk, near the end


@pytest.fixture(scope="module")
def store(tmp_path_factory):
	"""6 recordings of 30 s, chunks of 2 channels x 5 s: 2 x 6 chunks each."""
	path = str(tmp_path_factory.mktemp("store") / "s")
	repo = Repo.init(path, codec=CodecConfig(max_chunk_samples=500, max_chunk_channels=2))
	for sub in range(6):
		data = np.random.default_rng(sub).standard_normal((4, N)) * 1e-5
		data[2, 1200:1300] *= 50  # a loud second on Ch2
		raw = mne.io.RawArray(data, mne.create_info(NAMES, SFREQ, "eeg"), verbose=False)
		raw.set_annotations(mne.Annotations(ONSETS, [0.1] * 5, ["a", "b", "b", "a", "b"]))
		repo.create_subject(f"sub-{sub}").add_visit("ses-1").add_recording(raw, task="rest", datatype="eeg")
	repo.commit("import")
	return path


def _window(repo, path, start, stop, rows=None):
	"""The same window the slow way: view.data(), NaN outside the recording."""
	view = repo.get(path)
	out = np.full((4 if rows is None else len(rows), stop - start), np.nan)
	a, b = max(0, start), min(N, stop)
	if b > a:
		got, _ = view.data(start=a, stop=b, picks=rows)
		out[:, a - start:b - start] = got
	return out


@pytest.fixture
def counted(monkeypatch):
	"""The chunks the reader is asked to decode, one list per call (a recording each)."""
	seen: list = []
	real = nzread.decode_refs  # a local store: chunks read from the repository's files

	def decode(repo, refs, coords, *args):
		seen.append(sorted(coords))
		return real(repo, refs, coords, *args)
	monkeypatch.setattr(nzread, "decode_refs", decode)
	nzread._CHUNK_CACHE.clear()
	return seen


def test_windows_around_events_are_the_samples(store, counted):
	repo = Repo.open(store)
	plan = repo.select.events().around(-0.2 * s, 0.8 * s)
	loaded = plan.load()
	assert len(loaded) == 6 * len(ONSETS)
	assert loaded.array.shape == (30, 4, 100)
	for (info, values) in zip(loaded.df.to_dict("records"), loaded.arrays):
		start = round((info["onset"] - 0.2) * SFREQ)
		assert np.array_equal(values, _window(repo, info["recording"], start, start + 100), equal_nan=True)
		assert info["padded"] == (start < 0 or start + 100 > N)
	assert loaded.df.padded.sum() == 6 * 2 and set(loaded.df.trial_type) == {"a", "b"}
	# exactly the chunks it named, each once; windows sharing a chunk shared it
	assert sorted(counted) == sorted(plan.chunks.values())
	assert all(len(v) == len(set(v)) for v in counted)
	explained = plan.explain()
	assert explained.uses > explained.chunks and explained.stored_bytes and "decoded" in str(explained)
	assert loaded.to_mne().get_data().shape == (30, 4, 100)


def test_picks_channels_recordings_and_segments(store):
	repo = Repo.open(store)
	path = "sub-1/ses-1/eeg/task-rest"
	got = repo.select.events(event.trial_type == "a").around(-0.1 * s, 0.1 * s, picks=["Ch3", "nope", 1]).load()
	for info, values in zip(got.df.to_dict("records"), got.arrays):
		start = round((info["onset"] - 0.1) * SFREQ)
		assert np.array_equal(values[[0, 2]], _window(repo, info["recording"], start, start + 20, [3, 1]), equal_nan=True)
		assert np.isnan(values[1]).all() and info["channels"] == ["Ch3", None, "Ch1"]
	with pytest.raises(ValidationError, match="no channel"):
		repo.select.events().around(0, 0.1, picks=["nope"], missing="error")

	one = repo.select.recordings(recording.id == path).channels(channel.name == "Ch2").read(tmin=1, tmax=2.5).load()
	assert np.array_equal(one.arrays[0], _window(repo, path, 100, 250, [2]))
	rec = repo.select.recordings().read(tmin=10 * s, tmax=11 * s, picks="Ch0").load()
	assert len(rec) == 6 and np.array_equal(rec.arrays[1], _window(repo, path, 1000, 1100, [0]))

	loud = repo.select.segments(segment.data.rms > 100 * uV).around(0, 0).load()
	assert len(loud) == 6 and all(v.shape == (1, 100) for v in loud.arrays)  # second 12, Ch2 only
	assert set(loud.df.channel_name) == {"Ch2"} and set(loud.df.start) == {12.0}
	assert np.array_equal(loud.arrays[1], _window(repo, path, 1200, 1300, [2]))


def test_edges_memory_and_iteration(store):
	repo = Repo.open(store)
	events = repo.select.events()
	clipped = events.around(-0.2, 0.8, edges="clip").load()
	assert {a.shape[1] for a in clipped.arrays} == {100, 90, 30}  # cut at the start, at the end
	assert not np.isnan(np.concatenate([a.ravel() for a in clipped.arrays])).any()
	dropped = events.around(-0.2, 0.8, edges="drop")
	assert len(dropped) == 6 * 3
	plan = events.around(-0.2, 0.8)
	with pytest.raises(ValidationError, match="iterate"):
		plan.load(max_bytes=1000)
	assert sum(1 for _ in plan) == 30  # one window at a time instead
	again = plan.load()  # decoded chunks reused: the same numbers
	assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(again.arrays, plan.load().arrays))
	with pytest.raises(ValidationError, match="around"):
		repo.select.recordings().around(0, 1)
