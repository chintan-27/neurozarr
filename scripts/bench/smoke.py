"""Before a benchmark run on a new machine: does this environment take neurozarr's fast
paths, or would it quietly fall back to slower ones? Prints the versions, builds a tiny
store in a temporary folder, and fails (exit 1) if Icechunk's files can't be read
directly or a search loads more than it should.

	python scripts/bench/smoke.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

CHECK = r'''
import sys
from neurozarr import Repo, direct, segment
from neurozarr.units import s
repo = Repo.open(sys.argv[1])
found = repo._direct_dataset(None)
assert found is not None, "the dataset's files are not read directly (Icechunk format not supported here?)"
assert repo._direct_recording("sub-1/ses-1/eeg/task-rest", repo._pin(None)) is not None, "recordings not read directly"
assert len(repo.select.segments(segment.data.max > -1)) == 20
lazy = ("icechunk", "zarr", "pandas") + (("numcodecs",) if sys.version_info >= (3, 14) else ())
loaded = [m for m in lazy if type(sys.modules[m]).__name__ != "_LazyModule"]
assert not loaded, f"a search loaded {loaded}"
plan = repo.select.events().around(0, 1 * s)
assert len(plan.load()) == 2 and plan.explain().stored_bytes, "read plan"
print("fast paths: ok")
'''


def main() -> int:
	import icechunk
	import mne
	import numcodecs
	import numpy as np
	import zarr

	import neurozarr
	from neurozarr import Repo
	print(f"python {sys.version.split()[0]}, neurozarr {neurozarr.__file__}")
	print(f"icechunk {icechunk.__version__}, zarr {zarr.__version__}, numcodecs {numcodecs.__version__}, "
		  f"numpy {np.__version__}")
	with tempfile.TemporaryDirectory() as tmp:
		store = str(Path(tmp) / "s")
		repo = Repo.init(store)
		raw = mne.io.RawArray(np.random.default_rng(0).standard_normal((2, 1000)) * 1e-5,
							  mne.create_info(["a", "b"], 100.0, "eeg"), verbose=False)
		raw.set_annotations(mne.Annotations([2.0, 5.0], [0.1, 0.1], ["go", "go"]))
		repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="rest", datatype="eeg")
		repo.commit("smoke")
		out = subprocess.run([sys.executable, "-c", CHECK, store], capture_output=True, text=True)
		print(out.stdout.strip() or out.stderr.strip()[-1500:])
		return out.returncode


if __name__ == "__main__":
	sys.exit(main())
