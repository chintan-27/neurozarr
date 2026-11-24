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

# The neurozarr reruns after the search work (catalog of channels and events, per-second
# statistics, chained search, read plans, search across versions, lazy imports): neurozarr's
# three settings and the plain Zarr control (it shares neurozarr's writer and reader), on the
# paper's three datasets; the baselines are final. New steps: select and statscost
# (neurozarr only; the control records them as unsupported). One array task per line of
# TASKS ("dataset setup settings steps"); LIST picks the lines, so DANDI 000397 can go in its
# own submission with more memory:
#
#	sbatch --array=0-5%3 --mem=192G --export=ALL,LIST=dandi scripts/bench/setups/rerun.slurm
#	sbatch --array=0-9%5 --mem=64G --export=ALL,LIST=eeg scripts/bench/setups/rerun.slurm
#	DRY=1 LIST=eeg SLURM_ARRAY_TASK_ID=3 SLURM_ARRAY_JOB_ID=0 bash scripts/bench/setups/rerun.slurm  # what a task would run

set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=${DATA:-/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets}
cd "$REPO"
PY=$REPO/.venv/bin/python
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=${OUT:-.bench_scratch/rerun_hpg}
mkdir -p "$OUT"

ALL=fidelity,exact,read,search,select,version,crash,statscost
OURS="s1_neurozarr s1_neurozarr@speed s1_neurozarr@size s5_zarr_datalad"
case "${LIST:?LIST=dandi or LIST=eeg}" in
dandi)
	TASKS=()
	for s in $OURS; do TASKS+=("dandi000397 $s tuned $ALL"); done
	for s in s1_neurozarr s5_zarr_datalad; do TASKS+=("dandi000397 $s defaults $ALL"); done ;;
eeg)
	TASKS=()
	for d in chbmit hbn_eeg; do
		for s in $OURS; do TASKS+=("$d $s tuned $ALL"); done
	done
	# HBN EEG has 129 channels: channel blocks make the defaults differ from tuned there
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
echo "code: $(cat "$REPO/.deployed_commit" 2>/dev/null || git -C "$REPO" log --oneline -1 2>/dev/null || echo unknown)"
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
