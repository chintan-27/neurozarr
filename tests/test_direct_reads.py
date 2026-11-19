"""Reads of a local store go around Icechunk's chunk path (neurozarr/direct.py): they must
return exactly what Icechunk returns, at every version."""
import mne
import numpy as np

from neurozarr import CodecConfig, Repo, direct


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
		via_icechunk = array[...]
		assert np.array_equal(view.data()[0], via_icechunk)
		for start, stop in ((0, 1), (999, 1001), (1550, 4999), (4321, None)):
			assert np.array_equal(view.data(start=start, stop=stop)[0], via_icechunk[:, start:stop])
		assert np.array_equal(view.data(picks=[69, 3, 66])[0], via_icechunk[[69, 3, 66]])
	edited = Repo.open(store).get(rec.path).data(start=1500, stop=1600, picks=[66])[0]
	old = Repo.open(store).get(rec.path, version=first).data(start=1500, stop=1600, picks=[66])[0]
	assert np.allclose(edited, old + 1.0) and not np.array_equal(edited, old)
