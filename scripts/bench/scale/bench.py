"""Search timing at scale. Each query in a fresh process with an empty index cache:
import, open, first run, repeat (median of 5). python bench.py STORE [label]"""
import json, os, statistics as st, subprocess, sys, tempfile

QUERIES = {
	"one subject":       "list(r.find(sub='sub-00042'))",
	"one task":          "list(r.find(task='movieTP'))",
	"subject + task":    "list(r.find(sub='sub-00042', task='rest'))",
	"participant age":   "list(r.query('participant.age < 8', kind='recording'))",
	"metadata value":    "list(r.query(\"meta.Manufacturer == 'EGI' and task == 'rest'\", kind='recording'))",
	"everything":        "list(r.find())",
	"count only":        "len(r.query(kind='recording'))",
	"channel stats":     "list(r.query(\"ch.name == 'E3' and ch.rms > 1.02e-5\", kind='recording'))",
	"event":             "list(r.query(\"ev.trial_type == 'resp' and task == 'rest'\", kind='recording'))",
}
CHILD = r'''
import time, sys, json
t = time.perf_counter()
from neurozarr import Repo
t_import = time.perf_counter() - t
t = time.perf_counter(); r = Repo.open(sys.argv[1]); t_open = time.perf_counter() - t
t = time.perf_counter(); n = len(QUERY); t_first = time.perf_counter() - t
rep = []
for _ in range(5):
	t = time.perf_counter(); QUERY; rep.append(time.perf_counter() - t)
rep.sort()
print(json.dumps({"import": t_import, "open": t_open, "first": t_first, "repeat": rep[2], "hits": n}))
'''
store, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"
res = {}
print(f"{'query':18s} {'hits':>6s} {'import':>8s} {'open':>7s} {'first':>8s} {'repeat':>8s}   (ms; median of 3 fresh processes)")
for name, q in QUERIES.items():
	runs = []
	for _ in range(3):
		with tempfile.TemporaryDirectory() as cache:
			code = CHILD.replace("len(QUERY)", f"(lambda x: x if isinstance(x, int) else len(x))({q})").replace("QUERY", q)
			p = subprocess.run([sys.executable, "-W", "ignore", "-c", code, store], capture_output=True, text=True,
							   env={**os.environ, "XDG_CACHE_HOME": cache})
			if p.returncode:
				print(p.stderr[-1500:]); sys.exit(1)
			runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
	m = {k: st.median(x[k] for x in runs) * (1e3 if k != "hits" else 1) for k in runs[0]}
	res[name] = m
	print(f"{name:18s} {m['hits']:6.0f} {m['import']:8.0f} {m['open']:7.1f} {m['first']:8.1f} {m['repeat']:8.2f}")
json.dump(res, open(f"bench_{os.path.basename(store.rstrip('/'))}_{label}.json", "w"), indent=1)
