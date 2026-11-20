#!/bin/bash
# Search at scale, on a synthetic store (2,500 subjects, 10,000 recordings, 16 channels each):
# ordinary and chained searches, segments and windows, read plans vs the per-event loop,
# prefetch under simulated read latency, and search across versions. Every measurement in
# fresh processes. Needs no dataset: the store is built here.
#
#	bash scripts/bench/scale/run_scale.sh OUTDIR [N_SUBJECTS]
set -euo pipefail
OUT=${1:?OUTDIR}; N=${2:-2500}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
mkdir -p "$OUT" && cd "$OUT"
echo "=== $(date -Is) code: $(git -C "$HERE" log --oneline -1 2>/dev/null || echo unknown) node: $(hostname)"
[ -d s$N ] || $PY -W ignore "$HERE/build.py" s$N "$N" | tail -1
export NEUROZARR_RESULT_CACHE=0  # each search from scratch; bench_versions turns the cache on itself
echo "--- ordinary searches";            $PY "$HERE/bench.py" s$N scale
echo "--- chained, segments, windows";   $PY "$HERE/bench_chain.py" s$N
echo "--- read plans vs the loop";       $PY "$HERE/bench_plans.py" s$N rest E3
echo "--- access log and prefetch";      $PY -W ignore "$HERE/bench_access.py" s$N 0; $PY -W ignore "$HERE/bench_access.py" s$N 0.03
echo "--- search across versions";       $PY -W ignore "$HERE/correct_one.py" s$N; unset NEUROZARR_RESULT_CACHE
$PY "$HERE/bench_versions.py" s$N
echo "=== $(date -Is) done"
