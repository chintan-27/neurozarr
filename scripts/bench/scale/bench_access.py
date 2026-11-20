"""Step F: the log's cost per plan; prefetch's hit rate and its worth under S3-like latency.
Workload: a script walking subjects in order, epochs around each event of their rest recordings,
doing 50 ms of work on each subject's epochs."""
import os, sys, tempfile, time
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp()  # a fresh log
import numpy as np
import neurozarr.read as nzread
from neurozarr import Repo, subject, recording
from neurozarr.units import s

store, latency = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
subjects = Repo.open(store).subjects()[:40]
real = nzread.direct.read_ref
reads = []
def slow(repo, ref):
	reads.append(1)
	if latency:
		time.sleep(latency)  # like one S3 GET
	return real(repo, ref)
nzread.direct.read_ref = slow

def walk(prefetch, log=True):
	repo = Repo.open(store); repo.log_access = log
	nzread._CHUNK_CACHE.clear(); reads.clear()
	t = time.perf_counter(); missed = 0
	for sub in subjects:
		before = len(reads)
		plan = repo.select.subjects(subject.id == sub).recordings(recording.task == "rest").events().around(-0.2 * s, 0.8 * s)
		plan.load(prefetch=prefetch)
		missed += len(reads) - before
		time.sleep(0.05)  # the user's own work on these epochs
		if plan.prefetching is not None and latency == 0:
			plan.prefetching.result()
	return time.perf_counter() - t, missed

for name, prefetch, log in (("log off", 0, False), ("log on", 0, True), ("log on + prefetch 8", 8, True)):
	took, missed = walk(prefetch, log)
	print(f"latency {latency * 1e3:.0f} ms/chunk  {name:22s} {took:6.2f} s for {len(subjects)} subjects; "
		  f"chunks read while the script waited: {missed}")
