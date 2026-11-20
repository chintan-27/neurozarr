"""Commit a correction to one subject of a store (for bench_versions.py): writes versions.txt
(first version, second version, the recording corrected) beside the store.
python correct_one.py STORE"""
import os, sys
from neurozarr import Repo
store = sys.argv[1]
v1 = Repo.open(store).resolve()
w = Repo.open(store, mode="a")
path = sorted(w.select.recordings(task="rest").ids)[5]
view = w.get(path)
x, _ = view.data(start=500, stop=750)
view.write(x * 3, start=500)
v2 = w.commit("a correction in one subject")
open(os.path.join(os.path.dirname(os.path.abspath(store)), "versions.txt"), "w").write(f"{v1} {v2} {path}")
print(v1, v2, path)
