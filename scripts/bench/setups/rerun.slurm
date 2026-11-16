#!/bin/bash
#SBATCH --job-name=nz-rerun
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=500G
#SBATCH --time=4-00:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/rerun_hpg/slurm-%A_%a.out

# The reruns after the neurozarr changes (channel blocks, per-dataset codec when tuned,
# NWB int16, search by subject), on the paper's three datasets. One array task per line
# of TASKS ("dataset setup settings steps"); LIST picks the lines, so DANDI 000397 can go in
# its own submission with more memory:
#
#	sbatch --array=0-15%4 --mem=192G --export=ALL,LIST=dandi scripts/bench/setups/rerun.slurm
#	sbatch --array=0-19%5 --mem=64G --export=ALL,LIST=eeg scripts/bench/setups/rerun.slurm
#	DRY=1 LIST=eeg SLURM_ARRAY_TASK_ID=3 SLURM_ARRAY_JOB_ID=0 bash scripts/bench/setups/rerun.slurm  # what a task would run

set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=${DATA:-/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets}
cd "$REPO"
PY=$REPO/.venv/bin/python
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=${OUT:-.bench_scratch/rerun_hpg}
mkdir -p "$OUT"

ALL=fidelity,read,search,version,crash
case "${LIST:?LIST=dandi or LIST=eeg}" in
dandi)  # every setup: the NWB int16 change alters all of them here (shared reader)
	TASKS=()
	for s in s1_neurozarr s1_neurozarr@speed s1_neurozarr@size s2_bids_datalad s3_nwb_datalad s4_hdf5_datalad \
			 s5_zarr_datalad s6_tiledb s7_virtual; do TASKS+=("dandi000397 $s tuned $ALL"); done
	for s in s1_neurozarr s2_bids_datalad s3_nwb_datalad s4_hdf5_datalad s5_zarr_datalad s6_tiledb s7_virtual; do
		TASKS+=("dandi000397 $s defaults $ALL"); done ;;
eeg)  # neurozarr's settings and the plain Zarr control in full; baselines only for search by subject
	TASKS=()
	for d in chbmit hbn_eeg; do
		for s in s1_neurozarr s1_neurozarr@speed s1_neurozarr@size s5_zarr_datalad; do TASKS+=("$d $s tuned $ALL"); done
		for s in s2_bids_datalad s3_nwb_datalad s4_hdf5_datalad s6_tiledb s7_virtual; do TASKS+=("$d $s tuned search"); done
	done
	# HBN EEG has 129 channels: the channel blocks change neurozarr and plain Zarr at defaults too
	TASKS+=("hbn_eeg s1_neurozarr defaults $ALL" "hbn_eeg s5_zarr_datalad defaults $ALL") ;;
*) echo "unknown LIST $LIST"; exit 2 ;;
esac
read -r DATASET SETUP MODE STEPS <<< "${TASKS[$SLURM_ARRAY_TASK_ID]:?task id beyond ${#TASKS[@]} tasks}"
CONFIG=$([ "$MODE" = tuned ] && echo "--config tuned" || echo "")
# the crash test copies the store per kill point: CHB-MIT and DANDI 000397 only, as before
CRASH=$([[ ":chbmit:dandi000397:" == *":$DATASET:"* ]] && echo "" || echo "--no-crash")

TAG="${SETUP}_${MODE}_${DATASET}_${SLURM_ARRAY_JOB_ID}"
export XDG_STATE_HOME="$REPO/$OUT/state_$TAG"
WORK="${TMPDIR:-/tmp}/nz-rerun-$TAG"
echo "=== $(date -Is) $SETUP $MODE $DATASET steps=$STEPS node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "work: $WORK ($(df -h "${TMPDIR:-/tmp}" | tail -1 | awk '{print $4, "free of", $2}'))"
echo "code: $(git -C "$REPO" log --oneline -1 2>/dev/null || echo 'not a git checkout')"
rc=0
CMD=($PY scripts/bench/setups/run.py --setups "$SETUP" $CONFIG --sample "$DATA" --inputs "$DATASET" $CRASH
	--steps "$STEPS" --work "$WORK" --out "$OUT/rerun_$TAG.jsonl" --reps 3)
if [ -n "${DRY:-}" ]; then echo "${CMD[*]}"; exit 0; fi
# every 5 min: this job's memory and process count, to tell a stall from slow work
(while sleep 300; do echo "MEM $(date +%T) $(ps -u "$USER" -o rss= | awk '{s+=$1} END {printf "%.1f GB", s/1048576}') $(ps -u "$USER" --no-headers | wc -l) procs"; done) &
"${CMD[@]}" || rc=$?
kill %1 2>/dev/null
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"  # git-annex makes its objects read-only
echo "=== $(date -Is) exit $rc ==="
exit $rc
