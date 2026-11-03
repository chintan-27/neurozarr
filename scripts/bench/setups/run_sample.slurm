#!/bin/bash
#SBATCH --job-name=nz-setups-sample
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/setups_hpg/slurm-%j.out

# Every setup (scripts/bench/setups/s1..s7) on every item of the development sample, at
# each library's current defaults. A correctness run, not a timing run: shared node,
# timings not reported. It checks that each setup converts, reads back exactly, versions
# and survives a crash on every file type -- including TileDB, which needs AVX2.
# Burst QOS: borrows other groups' idle cores, so it does not wait for our own 160; low
# priority, 4-day limit, never preempted once running (checked 2026-10-28).
#
#	sbatch scripts/bench/setups/run_sample.slurm [setups]   # default: all seven

set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
cd "$REPO"
PY=$REPO/.venv/bin/python
# this folder's venv first (every Python package); the older checkout's venv after it,
# for its git-annex binary only
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"
OUT=.bench_scratch/setups_hpg
mkdir -p "$OUT"
export XDG_STATE_HOME="$REPO/$OUT/state_$SLURM_JOB_ID"  # neurozarr's staging area, per job
SETUPS="${1:-s1_neurozarr,s2_bids_datalad,s3_nwb_datalad,s4_hdf5_datalad,s5_zarr_datalad,s6_tiledb,s7_virtual}"

echo "=== $(date -Is) setups=$SETUPS node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) ==="
echo "neurozarr from $(cd /tmp && $PY -c 'import neurozarr; print(neurozarr.__file__)')"
echo "git-annex: $(git-annex version 2>/dev/null | head -1 || echo MISSING)"
# stores on the node's own disk: git-annex keeps SQLite databases in every repository, and
# SQLite's memory-mapped files fail on /blue (git-annex "died of signal 7"); every setup
# gets the same local disk, results still go to /blue
WORK="${TMPDIR:-/tmp}/nz-work-$SLURM_JOB_ID"
echo "work: $WORK ($(df -h "${TMPDIR:-/tmp}" | tail -1 | awk '{print $2, $1}'))"
$PY scripts/bench/setups/run.py --setups "$SETUPS" --sample .bench_scratch/sampler \
	--work "$WORK" --out "$OUT/results_$SLURM_JOB_ID.jsonl" --reps 1
rc=$?
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"  # git-annex makes its objects read-only
echo "=== $(date -Is) exit $rc ==="
exit $rc
