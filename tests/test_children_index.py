"""Channels and events in the index: each recording's row carries them as child rows,
with the level-0 statistics the writer gathered. Queries on ``ch.*`` / ``ev.*`` must
give what a brute-force read of every recording gives."""
import mne
import numpy as np
import pandas as pd
import pytest

from neurozarr import BidsReader, Repo


@pytest.fixture
def bids(tmp_path):
	"""20 subjects (enough for a packed index): a FIF recording each, with a
	channels.tsv (one bad channel in some) and an events.tsv sidecar."""
	root = tmp_path / "bids"
	root.mkdir()
	(root / "dataset_description.json").write_text('{"Name": "kids", "BIDSVersion": "1.9"}')
	for s in range(20):
		sub = f"sub-{s:02d}"
		folder = root / sub / "ses-1" / "eeg"
		folder.mkdir(parents=True)
		rng = np.random.default_rng(s)
		data = rng.standard_normal((3, 400)) * 1e-5 * (1 + s)
		if s % 4 == 0:
			data[2] = 7e-6  # a flat channel
		raw = mne.io.RawArray(data, mne.create_info(["Fz", "Cz", "Pz"], 200.0, "eeg"), verbose=False)
		raw.save(folder / f"{sub}_ses-1_task-rest_eeg.fif", verbose=False)
		status = ["good", "bad" if s % 3 == 0 else "good", "good"]
		(folder / f"{sub}_ses-1_task-rest_channels.tsv").write_text(
			"name\ttype\tunits\tstatus\n" + "".join(f"{n}\tEEG\tV\t{st}\n" for n, st in zip(["Fz", "Cz", "Pz"], status)))
		kinds = ["go", "stop"] if s % 2 else ["go"]
		(folder / f"{sub}_ses-1_task-rest_events.tsv").write_text(
			"onset\tduration\ttrial_type\n" + "".join(f"{0.5 + i}\t0.1\t{k}\n" for i, k in enumerate(kinds)))
	return root


def _truth(store):
	"""Every recording's channels (with statistics computed from the data as read) and
	events, read the slow way."""
	out = {}
	for view in Repo.open(store).find():
		values, _ = view.data()
		channels = view.channels().set_index("name")
		out[view.path] = {
			"channels": [{"name": n, "type": channels.loc[n, "type"], "status": channels.loc[n, "status"],
						  "min": values[i].min(), "max": values[i].max(), "mean": values[i].mean(),
						  "rms": float(np.sqrt(np.mean(values[i] ** 2)))}
						 for i, n in enumerate(view.meta["ch_names"])],
			"events": view.events().to_dict("records")}
	return out


def test_channels_events_and_statistics_answer_like_reading_everything(tmp_path, bids, monkeypatch):
	import neurozarr.index as nzindex
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	repo.add(BidsReader(bids))
	repo.commit("import")
	truth = _truth(store)

	reader = Repo.open(store)
	for path, want in truth.items():  # the statistics in the index equal the data's
		row = reader._subject_table(path.split("/")[0]).rows()
		row = next(r for r in row if r["path"] == path)
		ch = row["_children"]["ch"]
		assert ch["name"] == [c["name"] for c in want["channels"]]
		for key in ("min", "max", "mean", "rms"):
			assert np.allclose(ch[f"data.{key}"], [c[key] for c in want["channels"]], rtol=1e-5, atol=1e-12), (path, key)
		assert ch["status"] == [c["status"] for c in want["channels"]]
		assert row["_children"]["ev"]["trial_type"] == [e["trial_type"] for e in want["events"]]

	def brute(test):
		return sorted(p for p, w in truth.items() if test(w))

	cases = {
		"ch.status == 'bad'": lambda w: any(c["status"] == "bad" for c in w["channels"]),
		"ev.trial_type == 'stop'": lambda w: any(e["trial_type"] == "stop" for e in w["events"]),
		"ch.data.rms > 1e-4": lambda w: any(c["rms"] > 1e-4 for c in w["channels"]),
		"ch.name == 'Cz' and ch.status == 'bad'": lambda w: any(c["name"] == "Cz" and c["status"] == "bad" for c in w["channels"]),
		"ch.name == 'Fz' and ch.status == 'bad'": lambda w: False,  # same channel: Fz is never bad
		"ch.data.max <= 7.1e-6 and ch.data.min >= 6.9e-6": lambda w: any(6.9e-6 <= c["min"] and c["max"] <= 7.1e-6 for c in w["channels"]),
		"ch.status == 'bad' or ev.trial_type == 'stop'": lambda w: any(c["status"] == "bad" for c in w["channels"])
		or any(e["trial_type"] == "stop" for e in w["events"]),
		"not ch.status == 'bad'": lambda w: not any(c["status"] == "bad" for c in w["channels"]),
		"ch.status == 'bad' and ev.trial_type == 'stop' and sfreq == 200": lambda w: any(
			c["status"] == "bad" for c in w["channels"]) and any(e["trial_type"] == "stop" for e in w["events"]),
	}
	for text, test in cases.items():
		for pack_min in (1, 10**6):  # one pass over the packed index, and subject by subject
			monkeypatch.setattr(nzindex, "PACK_MIN", pack_min)
			assert Repo.open(store).query(text, kind="recording").paths == brute(test), (text, pack_min)
	monkeypatch.setattr(nzindex, "PACK_MIN", 16)
	# "Fz bad" is impossible, so the summary should rule out every subject unread
	assert Repo.open(store).query("ch.name == 'Fz' and ch.status == 'zzz'").explain().kept == 0


def test_a_correction_updates_the_statistics(tmp_path, bids):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	repo.add(BidsReader(bids))
	repo.commit("import")
	repo = Repo.open(store, mode="a")
	view = repo.get("sub-01/ses-1/eeg/task-rest")
	values, _ = view.data(start=0, stop=10)
	values[0] = 1e-2  # a huge spike on Fz
	view.write(values, start=0)
	repo.commit("spike")
	reader = Repo.open(store)
	assert reader.query("ch.name == 'Fz' and ch.data.max > 5e-3").paths == ["sub-01/ses-1/eeg/task-rest"]
	stored = reader.get("sub-01/ses-1/eeg/task-rest").data()[0]
	row = next(r for r in reader._subject_table("sub-01").rows() if r["path"].endswith("task-rest"))
	assert np.isclose(row["_children"]["ch"]["data.max"][0], stored[0].max())


def test_recordings_added_by_api_carry_annotation_events_and_statistics(tmp_path):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	raw = mne.io.RawArray(np.arange(600, dtype=float).reshape(2, 300) * 1e-6, mne.create_info(["a", "b"], 100.0, "eeg"),
						  verbose=False)
	raw.set_annotations(mne.Annotations([0.5, 1.5], [0.1, 0.1], ["blink", "spike"]))
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="rest")
	repo.commit("one")
	reader = Repo.open(store)
	assert reader.query("ev.trial_type == 'spike' and ch.name == 'b' and ch.data.min >= 3e-4").paths \
		== ["sub-1/ses-1/ieeg/task-rest"]
	assert reader.query("ev.trial_type == 'nope'").paths == []


def test_statistics_backfill_for_stores_written_without_them(tmp_path, bids, monkeypatch):
	import neurozarr.writer as nzwriter
	store = str(tmp_path / "s")
	monkeypatch.setattr(nzwriter, "STATS_ATTR", "_not_the_stats")  # as an older neurozarr wrote it
	repo = Repo.init(store)
	repo.add(BidsReader(bids))
	repo.commit("import")
	monkeypatch.undo()
	assert Repo.open(store).query("ch.data.rms > 0").paths == []  # no statistics yet: nothing matches
	writer = Repo.open(store, mode="a")
	assert writer.compute_statistics() == 20
	writer.commit("statistics")
	assert Repo.open(store, mode="a").compute_statistics() == 0  # all there now
	truth = _truth(store)
	assert Repo.open(store).query("ch.data.rms > 1e-4").paths == sorted(
		p for p, w in truth.items() if any(c["rms"] > 1e-4 for c in w["channels"]))
	assert Repo.open(store).query("ch.status == 'bad'").paths  # the channels.tsv join came along


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_channel_statistics_match_numpy_across_blocks(dtype):
	from neurozarr.writer import ChannelStats
	data = (np.random.default_rng(1).standard_normal((5, 1000)) * 1000).astype(dtype)
	if dtype == np.float32:
		data[1, 10], data[3, 5] = np.nan, np.inf  # missing values are skipped
		data[2, :] = np.nan  # a channel with nothing: no statistics
	stats = ChannelStats(5)
	for k in range(0, 1000, 300):
		stats.add(data[:, k:k + 300])
	scale, offset = np.full(5, 0.5), np.full(5, -2.0)
	got = stats.result(scale, offset)
	for i in range(5):
		x = data[i].astype(float)
		x = x[np.isfinite(x)] * 0.5 - 2.0
		if not x.size:
			assert [got[k][i] for k in ("min", "max", "mean", "rms")] == [None] * 4
			continue
		assert np.allclose([got[k][i] for k in ("min", "max", "mean", "rms")],
						   [x.min(), x.max(), x.mean(), np.sqrt(np.mean(x ** 2))], rtol=1e-9)


def test_replacing_a_recording_keeps_sidecars_written_in_an_earlier_session(tmp_path, bids):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	repo.add(BidsReader(bids))
	repo.commit("import")
	writer = Repo.open(store, mode="a")
	raw = mne.io.RawArray(np.full((3, 400), 2e-6), mne.create_info(["Fz", "Cz", "Pz"], 200.0, "eeg"), verbose=False)
	writer.subject("sub-03").visit("ses-1").add_recording(raw, datatype="eeg", task="rest", existing="replace")
	writer.commit("replace sub-03's recording")
	reader = Repo.open(store)
	row = next(r for r in reader._subject_table("sub-03").rows() if r["path"] == "sub-03/ses-1/eeg/task-rest")
	assert row["_children"]["ch"]["status"] == ["good", "bad", "good"]  # channels.tsv, from the first session
	assert row["_children"]["ch"]["data.max"] == pytest.approx([2e-6] * 3)  # statistics of the new data
	assert reader.query("ch.status == 'bad' and ch.data.max < 3e-6").paths == ["sub-03/ses-1/eeg/task-rest"]


def test_channels_and_events_load_only_for_queries_that_name_them(tmp_path, bids, monkeypatch):
	import neurozarr.index as nzindex
	monkeypatch.setattr(nzindex, "PACK_MIN", 1)
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	repo.add(BidsReader(bids))
	repo.commit("import")
	nzindex.CACHE.__init__()  # type: ignore[misc]
	reader = Repo.open(store)
	reader.index_cache = False
	fetched = []
	blob = reader._blob
	monkeypatch.setattr(reader, "_blob", lambda name, *a, **k: fetched.append(name) or blob(name, *a, **k))
	assert len(reader.query("sfreq == 200").paths) == 20
	assert not [n for n in fetched if n.endswith(("_ch", "_ev"))]
	assert reader.query("ch.status == 'bad'").paths
	assert [n for n in fetched if n.endswith(("_ch", "_ev"))] == ["_packed_ch"]
	assert "_packed_ch_windows" not in fetched  # per-window ranges: only for segment searches
	from neurozarr import segment
	reader.select.segments(segment.data.rms > 1e-6).ids
	assert "_packed_ch_windows" in fetched
