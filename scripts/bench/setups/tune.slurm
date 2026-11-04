#!/bin/bash
#SBATCH --job-name=nz-tune
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/tuning_hpg/slurm-%j.out

# The tuning sweep for one setup: its 24 configurations on the sample's tuning recordings
# (scripts/bench/setups/tune.py). One job per setup, so a setup's configurations all run
# on one node, in a seeded random order -- their ranking compares like with like even on
# a shared node. Choosing comes after: tune.py decide on the results.
#
#	sbatch scripts/bench/setups/tune.slurm s4_hdf5_datalad

set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
cd "$REPO"
PY=$REPO/.venv/bin/python
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=.bench_scratch/tuning_hpg
mkdir -p "$OUT"
export XDG_STATE_HOME="$REPO/$OUT/state_$SLURM_JOB_ID"
SETUP="${1:?usage: sbatch tune.slurm <setup>}"
# stores on the node's own disk (git-annex's SQLite fails on /blue); results to /blue
WORK="${TMPDIR:-/tmp}/nz-tune-$SLURM_JOB_ID"

echo "=== $(date -Is) setup=$SETUP node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) ==="
echo "neurozarr from $(cd /tmp && $PY -c 'import neurozarr; print(neurozarr.__file__)')"
echo "work: $WORK ($(df -h "${TMPDIR:-/tmp}" | tail -1 | awk '{print $2, $1}'))"
$PY scripts/bench/setups/tune.py sweep "$SETUP" --sample .bench_scratch/sampler --work "$WORK" \
	--out "$OUT/tune_${SETUP}_$SLURM_JOB_ID.jsonl" --reps 3
rc=$?
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"  # git-annex makes its objects read-only
echo "=== $(date -Is) exit $rc ==="
exit $rc
