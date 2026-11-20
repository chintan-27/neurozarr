"""Chained selections at scale, each in a fresh process: first run and repeat (median of 5).
python bench_chain.py STORE"""
import json, os, statistics as st, subprocess, sys, tempfile

CHAINS = {
	"flat: one task (query)":       "r.query(\"task == 'rest'\", kind='recording')",
	"subjects -> recordings":       "r.select.subjects(subject.age < 8).recordings(recording.task == 'rest')",
	"recordings, channel.any":      "r.select.recordings(channel.any(channel.name == 'E3', channel.data.rms > 10.2 * uV))",
	"channels themselves":          "r.select.channels(channel.name == 'E3', channel.data.rms > 10.2 * uV)",
	"events -> subjects -> recs":   "r.select.events(event.trial_type == 'resp').subjects().recordings(recording.task == 'rest')",
	"subjects by count":            "r.select.subjects(recording.count(recording.task == 'rest') >= 2)",
	"sessions -> recordings":       "r.select.sessions().recordings(recording.task == 'rest')",
	"count by task":                "r.select.recordings().count(by=recording.task)",
	"segments: rare (>11.5uV)":     "r.select.segments(segment.data.rms > 11.5 * uV)",
	"segments: E3 >11uV":           "r.select.channels(channel.name == 'E3').segments(segment.data.rms > 11 * uV)",
	"recordings w/ loud second":    "r.select.recordings(segment.any(segment.data.rms > 11.5 * uV))",
	"windows: 3+ chans >11uV":      "r.select.windows(segment.count(segment.data.rms > 11 * uV) >= 3)",
	"windows of rest, first 2 s":   "r.select.recordings(task='rest').windows(window.data.start < 2 * s)",
}
CHILD = r'''
import time, sys, json
from neurozarr import Repo, subject, session, recording, channel, event, window, segment
from neurozarr.units import uV, s
r = Repo.open(sys.argv[1])
t = time.perf_counter(); x = EXPR; n = x if isinstance(x, (int, dict)) else len(x); first = time.perf_counter() - t
rep = []
for _ in range(5):
	t = time.perf_counter(); x = EXPR; x if isinstance(x, (int, dict)) else len(x); rep.append(time.perf_counter() - t)
rep.sort()
print(json.dumps({"first": first, "repeat": rep[2], "n": n if isinstance(n, int) else len(n)}))
'''
store = sys.argv[1]
print(f"{'chain':30s} {'n':>7s} {'first':>8s} {'repeat':>8s}  (ms, median of 3 fresh processes)")
out = {}
for name, expr in CHAINS.items():
	runs = []
	for _ in range(3):
		with tempfile.TemporaryDirectory() as cache:
			p = subprocess.run([sys.executable, "-W", "ignore", "-c", CHILD.replace("EXPR", expr), store],
							   capture_output=True, text=True, env={**os.environ, "XDG_CACHE_HOME": cache})
			if p.returncode:
				print(name, p.stderr[-2000:]); sys.exit(1)
			runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
	m = {k: st.median(x[k] for x in runs) for k in runs[0]}
	out[name] = m
	print(f"{name:30s} {m['n']:7.0f} {m['first']*1e3:8.1f} {m['repeat']*1e3:8.1f}")
json.dump(out, open(f"bench_chain_{os.path.basename(store)}.json", "w"), indent=1)
