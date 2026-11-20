"""Epochs around events: one read plan vs the per-event loop users write today.
Each run in a fresh process (OS file cache warm: the laptop's disk can't be dropped without root).
python bench_plans.py STORE TASK"""
import json, statistics as st, subprocess, sys
store, task = sys.argv[1], sys.argv[2]
LOOP = r'''
import time, sys, json, numpy as np
from neurozarr import Repo
r = Repo.open(sys.argv[1]); picks = None if sys.argv[3] == "all" else [sys.argv[3]]
t = time.perf_counter(); n = 0; total = 0
for rec in r.find(task=sys.argv[2]):
	sf = rec.sfreq
	for onset in rec.events()["onset"]:
		a = round((onset - 0.2) * sf)
		x, _ = rec.data(start=max(0, a), stop=max(0, a) + round(sf), picks=picks)
		n += 1; total += x.nbytes
print(json.dumps({"s": time.perf_counter() - t, "n": n, "bytes": total}))
'''
PLAN = r'''
import time, sys, json
from neurozarr import Repo
from neurozarr.units import s
r = Repo.open(sys.argv[1]); picks = None if sys.argv[3] == "all" else [sys.argv[3]]
t = time.perf_counter()
plan = r.select.recordings(task=sys.argv[2]).events().around(-0.2 * s, 0.8 * s, picks=picks)
t_plan = time.perf_counter() - t
x = plan.load()
e = plan.explain()
print(json.dumps({"s": time.perf_counter() - t, "plan": t_plan, "n": len(x), "chunks": e.chunks, "uses": e.uses,
				  "stored": e.stored_bytes, "decoded": e.decoded_bytes, "share": e.decoded_bytes / max(1, e.recordings_bytes)}))
'''
for picks in ("all", sys.argv[3] if len(sys.argv) > 3 else "Cz"):
	for name, code in (("loop", LOOP), ("plan", PLAN)):
		runs = []
		for _ in range(3):
			p = subprocess.run([sys.executable, "-W", "ignore", "-c", code, store, task, picks], capture_output=True, text=True)
			if p.returncode:
				print(p.stderr[-2000:]); sys.exit(1)
			runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
		m = {k: st.median(r[k] for r in runs) if isinstance(runs[0][k], (int, float)) else runs[0][k] for k in runs[0]}
		print(f"picks={picks:4s} {name}: {m['s']:.2f} s for {m['n']} windows" +
			  (f" (plan {m['plan']*1e3:.0f} ms; {m['chunks']} chunks for {m['uses']} window-chunk reads; "
			   f"{m['stored']/1e6:.0f} MB stored, {m['decoded']/1e6:.0f} MB decoded = {m['share']:.0%} of those recordings)"
			   if name == "plan" else ""))
