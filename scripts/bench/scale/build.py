"""A synthetic store for search at scale: N subjects x sessions x tasks x runs, small recordings.
	python build.py OUT N_SUBJECTS"""
import sys, time
import mne, numpy as np
from neurozarr import Repo
mne.set_log_level("ERROR")
out, n = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(0)
TASKS = ["rest", "movieDM", "movieTP", "contrastChange", "surroundSupp", "symbolSearch"]
info = mne.create_info([f"E{i}" for i in range(16)], 250.0, "eeg")
repo = Repo.init(out)
t0 = time.perf_counter()
for s in range(n):
	sub = f"sub-{s:05d}"
	subj = repo.create_subject(sub, {"age": float(rng.uniform(5, 21)), "sex": str(rng.choice(["M", "F"])),
									 "diagnosis": str(rng.choice(["ADHD", "ASD", "none", "anxiety"])), "site": str(rng.choice(["SI", "RU", "CBIC"]))})
	for ses in range(2):
		visit = subj.add_visit(f"ses-{ses + 1}")
		for task in rng.choice(TASKS, size=2, replace=False):
			raw = mne.io.RawArray(rng.normal(scale=1e-5, size=(16, 2500)), info)
			raw.set_annotations(mne.Annotations(onset=rng.uniform(0, 9, 5), duration=0.1, description=list(rng.choice(["target", "cue", "resp"], 5))))
			visit.add_recording(raw, {"PowerLineFrequency": 60, "Manufacturer": str(rng.choice(["EGI", "BioSemi"])), "TaskName": str(task)},
								datatype="eeg", task=str(task), run=1)
	if (s + 1) % 50 == 0 or s + 1 == n:
		repo.commit(f"subjects up to {s + 1}")
		repo = Repo.open(out, mode="a")
		print(f"{s + 1} subjects, {time.perf_counter() - t0:.0f} s", flush=True)
