"""Step G on the 2,500-subject store, each in a fresh process: a search from scratch,
the same search from the result cache, incrementally after a one-subject commit, and a
diff / since across that commit."""
import json, os, statistics as st, subprocess, sys, tempfile
STORE = sys.argv[1] if len(sys.argv) > 1 else "s2500"
v1, v2, _ = open(os.path.join(os.path.dirname(STORE) or ".", "versions.txt")).read().split()
CHILD = r'''
import time, sys, json
from neurozarr import Repo, segment, recording
from neurozarr.units import uV
r = Repo.open(sys.argv[4])
v1, v2, mode = sys.argv[1], sys.argv[2], sys.argv[3]
chain = lambda sel: sel.segments(segment.data.rms > 11.5 * uV)
t = time.perf_counter()
if mode == "diff":
	d = chain(r.select.at(v1)).diff(v2); n = len(d.added) + len(d.removed) + len(d.changes)
elif mode == "since":
	n = len(chain(r.select.at(v2)).since(v1))
else:
	n = len(chain(r.select.at(v1 if mode == "v1" else v2)))
print(json.dumps({"s": time.perf_counter() - t, "n": n}))
'''
def run(mode, cache, env):
	out = subprocess.run([sys.executable, "-W", "ignore", "-c", CHILD, v1, v2, mode, STORE], capture_output=True, text=True,
						 env={**os.environ, **env, "XDG_CACHE_HOME": cache})
	if out.returncode:
		print(out.stderr[-1500:]); sys.exit(1)
	return json.loads(out.stdout.strip().splitlines()[-1])
rows = []
for _ in range(3):
	with tempfile.TemporaryDirectory() as cache:
		row = {"scratch v2": run("v2", cache, {"NEUROZARR_RESULT_CACHE": "0"})}
		row["first v1 (writes cache)"] = run("v1", cache, {})
		row["v1 again (cache hit)"] = run("v1", cache, {})
		row["v2 after v1 cached (incremental)"] = run("v2", cache, {})
		row["diff v1 -> v2"] = run("diff", cache, {"NEUROZARR_RESULT_CACHE": "0"})
		row["since v1"] = run("since", cache, {"NEUROZARR_RESULT_CACHE": "0"})
		rows.append(row)
for name in rows[0]:
	print(f"{name:36s} {st.median(r[name]['s'] for r in rows) * 1e3:8.1f} ms   ({rows[0][name]['n']} results)")
