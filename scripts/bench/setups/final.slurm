#!/bin/bash
#SBATCH --job-name=nz-final
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --tmp=500G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-97%11
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/final_hpg/slurm-%A_%a.out

# The final comparison: every setup at its defaults and at its tuned configuration
# (tuned.json) on each evaluation dataset -- one array task per (dataset, setup, mode),
# 14 per dataset, at most 11 running at once (8 cores each: under 96). INPUTS picks the
# datasets (":"-separated, as sbatch --export splits on commas), so datasets needing more
# memory go in their own submission with their own --mem:
#
#	sbatch --array=0-27%4 --mem=64G --export=ALL,INPUTS=dandi000397:ds000117 scripts/bench/setups/final.slurm
#	sbatch --array=0-69%7 --mem=24G --export=ALL,INPUTS=rns:chbmit:hbn_eeg:pediatric_ieeg:mixed scripts/bench/setups/final.slurm
#	DRY=1 SLURM_ARRAY_TASK_ID=15 SLURM_ARRAY_JOB_ID=0 INPUTS=... bash scripts/bench/setups/final.slurm  # what a task would run
#	sbatch --export=ALL,DATA=<dir>,OUT=<dir> --output=<dir>/slurm-%A_%a.out --time=12:00:00 ...  # the pilot

set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=${DATA:-/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets}
cd "$REPO"
PY=$REPO/.venv/bin/python
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=${OUT:-.bench_scratch/final_hpg}
mkdir -p "$OUT"

SETUPS=(s1_neurozarr s2_bids_datalad s3_nwb_datalad s4_hdf5_datalad s5_zarr_datalad s6_tiledb s7_virtual)
IFS=: read -ra DATASETS <<< "${INPUTS:-rns:mixed:chbmit:dandi000397:pediatric_ieeg:hbn_eeg:ds000117}"
DATASET=${DATASETS[$((SLURM_ARRAY_TASK_ID / 14))]:?task id beyond 14 x the INPUTS given}
SETUP=${SETUPS[$((SLURM_ARRAY_TASK_ID % 7))]}
MODE=$([ $((SLURM_ARRAY_TASK_ID % 14)) -lt 7 ] && echo defaults || echo tuned)
CONFIG=$([ "$MODE" = tuned ] && echo "--config tuned" || echo "")
# the crash test copies the store per kill point: on the smaller datasets only
CRASH=$([[ ":rns:mixed:chbmit:dandi000397:" == *":$DATASET:"* ]] && echo "" || echo "--no-crash")

TAG="${SETUP}_${MODE}_${DATASET}_${SLURM_ARRAY_JOB_ID}"
export XDG_STATE_HOME="$REPO/$OUT/state_$TAG"
WORK="${TMPDIR:-/tmp}/nz-final-$TAG"
echo "=== $(date -Is) $SETUP $MODE $DATASET node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) ==="
echo "work: $WORK ($(df -h "${TMPDIR:-/tmp}" | tail -1 | awk '{print $4, "free of", $2}'))"
rc=0
CMD=($PY scripts/bench/setups/run.py --setups "$SETUP" $CONFIG --sample "$DATA" --inputs "$DATASET" $CRASH
	--work "$WORK" --out "$OUT/final_$TAG.jsonl" --reps 3)
if [ -n "${DRY:-}" ]; then echo "${CMD[*]}"; exit 0; fi
# every 5 min: this job's memory and process count, to tell a stall from slow work
(while sleep 300; do echo "MEM $(date +%T) $(ps -u "$USER" -o rss= | awk '{s+=$1} END {printf "%.1f GB", s/1048576}') $(ps -u "$USER" --no-headers | wc -l) procs"; done) &
"${CMD[@]}" || rc=$?
kill %1 2>/dev/null
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"  # git-annex makes its objects read-only
echo "=== $(date -Is) exit $rc ==="
exit $rc
