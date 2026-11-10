#!/bin/bash
#SBATCH --job-name=nz-final
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --tmp=500G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-13%6
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/final_hpg/slurm-%A_%a.out

# The final comparison: every setup at its defaults and at its tuned configuration
# (tuned.json) on the seven evaluation datasets -- 14 array tasks, one setup and mode
# each, at most 6 running at once (8 cores each). Memory: the fidelity step holds a
# whole recording twice as float64 (a 9 GB int16 Neuropixels file: ~72 GB). Disk: one
# store at a time on the node (largest: HDF5/TileDB defaults on pediatric iEEG, ~330 GB).
#
#	sbatch scripts/bench/setups/final.slurm
#	sbatch --array=3 scripts/bench/setups/final.slurm    # one task again
#	sbatch --export=ALL,DATA=<dir>,OUT=<dir> --output=<dir>/slurm-%A_%a.out --time=12:00:00 \
#		scripts/bench/setups/final.slurm                    # the pilot: one subject per dataset

set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=${DATA:-/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets}
cd "$REPO"
PY=$REPO/.venv/bin/python
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=${OUT:-.bench_scratch/final_hpg}
mkdir -p "$OUT"

SETUPS=(s1_neurozarr s2_bids_datalad s3_nwb_datalad s4_hdf5_datalad s5_zarr_datalad s6_tiledb s7_virtual)
SETUP=${SETUPS[$((SLURM_ARRAY_TASK_ID % 7))]}
MODE=$([ "$SLURM_ARRAY_TASK_ID" -lt 7 ] && echo defaults || echo tuned)
CONFIG=$([ "$MODE" = tuned ] && echo "--config tuned" || echo "")
# the crash test copies the store per kill point: on the smaller datasets only
SMALL=${SMALL-rns,mixed,chbmit,dandi000397}  # overridable for a rerun; empty skips the group
LARGE=${LARGE-pediatric_ieeg,hbn_eeg,ds000117}

TAG="${SETUP}_${MODE}_${SLURM_ARRAY_JOB_ID}"
export XDG_STATE_HOME="$REPO/$OUT/state_$TAG"
WORK="${TMPDIR:-/tmp}/nz-final-$TAG"
echo "=== $(date -Is) $SETUP $MODE node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) ==="
echo "work: $WORK ($(df -h "${TMPDIR:-/tmp}" | tail -1 | awk '{print $4, "free of", $2}'))"
# every 5 min: this job's memory and process count, to tell a stall from slow work
(while sleep 300; do echo "MEM $(date +%T) $(ps -u "$USER" -o rss= | awk '{s+=$1} END {printf "%.1f GB", s/1048576}') $(ps -u "$USER" --no-headers | wc -l) procs"; done) &
rc=0
[ -z "$SMALL" ] || $PY scripts/bench/setups/run.py --setups "$SETUP" $CONFIG --sample "$DATA" --inputs "$SMALL" \
	--work "$WORK" --out "$OUT/final_$TAG.jsonl" --reps 3 || rc=$?
[ -z "$LARGE" ] || $PY scripts/bench/setups/run.py --setups "$SETUP" $CONFIG --sample "$DATA" --inputs "$LARGE" --no-crash \
	--work "$WORK" --out "$OUT/final_$TAG.jsonl" --reps 3 || rc=$?
kill %1 2>/dev/null
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"  # git-annex makes its objects read-only
echo "=== $(date -Is) exit $rc ==="
exit $rc
