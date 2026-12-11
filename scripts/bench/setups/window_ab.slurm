#!/bin/bash
#SBATCH --job-name=nz-window-ab
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --tmp=50G
#SBATCH --time=03:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/window_ab/slurm-%j.out

# Why a cold 1 s window from neurozarr is slower than from its plain Zarr control here but
# not on a laptop SSD: see scripts/bench/window_ab.py. Same node type and settings as the
# rerun (rerun.slurm); three CHB-MIT subjects converted into node-local scratch, both setups.
#	sbatch scripts/bench/setups/window_ab.slurm
#	sbatch --export=ALL,ARGS="--arms nz nz_pre plain --no-freeze-pass" scripts/bench/setups/window_ab.slurm  # _snapstore preloaded
#	sbatch --export=ALL,ARGS="--arms nz plain --no-freeze-pass --profile" scripts/bench/setups/window_ab.slurm  # page faults, switches, cProfile
#	whole probe recordings against a NumPy array of the same shape, on several nodes (one per task):
#	sbatch --array=0-3 --mem=128G --tmp=200G --time=06:00:00 --export=ALL,DATASET=dandi000397,ARGS="--recs sub-Pt03/ecephys/recording-ElectricalSeriesRaw --arms nz touch --no-freeze-pass --op full --caches cold --reps 10" scripts/bench/setups/window_ab.slurm
set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets
cd "$REPO"
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=.bench_scratch/window_ab
mkdir -p "$OUT"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/window_ab.XXXX")
echo "=== $(date -Is) node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
node_memory() {  # 2 MB pages on or off, free memory, and how fragmented it is (free blocks per size, NUMA zone Normal)
	echo "memory $1: thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
	echo "memory $1: $(grep -E '^(MemTotal|MemFree|MemAvailable|AnonHugePages):' /proc/meminfo | tr -s ' ' | paste -sd' ')"
	grep Normal /proc/buddyinfo | sed "s/^/memory $1: /"
}
node_memory start
echo "code: $(cat "$REPO/.deployed_commit" 2>/dev/null || git -C "$REPO" log --oneline -1 2>/dev/null || echo unknown)"
rc=0
.venv/bin/python scripts/bench/window_ab.py "$DATA/${DATASET:-chbmit}" "$WORK" "$OUT/window_ab_${SLURM_JOB_ID}.jsonl" --reps 30 ${ARGS:-} || rc=$?
node_memory end
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"  # git-annex makes its objects read-only
echo "=== $(date -Is) exit $rc ==="
exit $rc
