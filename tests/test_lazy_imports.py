"""Searching a local store needs neither Icechunk, zarr nor pandas: they load on first use
(see neurozarr/_lazy.py). Run in fresh processes, since this one has them all loaded."""
import subprocess
import sys

import mne
import numpy as np

from neurozarr import Repo


def _run(code: str, *args: str) -> subprocess.CompletedProcess:
	return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=120)


def test_a_local_search_loads_none_of_them(tmp_path):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	raw = mne.io.RawArray(np.zeros((2, 500)), mne.create_info(["a", "b"], 100.0, "eeg"), verbose=False)
	for sub in ("sub-1", "sub-2", "sub-3"):  # several: a search reads their own indexes, prefetched together
		repo.create_subject(sub).add_visit("ses-1").add_recording(raw, task="rest")
	repo.commit("one")
	out = _run("""
import sys
from neurozarr import Repo, recording, segment
r = Repo.open(sys.argv[1])
assert len(r.select.recordings(recording.task == "rest").ids) == 3
assert len(r.select.segments(segment.data.max > -1)) == 30
assert len(r.query("task == 'rest'")) == 3
# before Python 3.14, numcodecs is the zstd decoder Icechunk's files are read with
lazy = ("icechunk", "zarr", "pandas") + (("numcodecs",) if sys.version_info >= (3, 14) else ())
loaded = [m for m in lazy if type(sys.modules[m]).__name__ != "_LazyModule"]
print(loaded)
""", store)
	assert out.returncode == 0, out.stderr
	assert out.stdout.strip() == "[]"


def test_icechunk_stays_quiet_and_still_works_when_used(tmp_path):
	out = _run("""
import sys, numpy as np, mne
from neurozarr import Repo
repo = Repo.init(sys.argv[1])
raw = mne.io.RawArray(np.zeros((1, 100)), mne.create_info(["a"], 100.0, "eeg"), verbose=False)
repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="rest")
repo.commit("one")
print(Repo.open(sys.argv[1]).get("sub-1/ses-1/ieeg/task-rest").data()[0].shape)
""", str(tmp_path / "s"))
	assert out.returncode == 0, out.stderr
	assert out.stdout.strip() == "(1, 100)"
	assert "WARN" not in out.stderr  # icechunk's own warnings, e.g. about local concurrent commits
