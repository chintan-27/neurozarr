#!/bin/bash
#SBATCH --job-name=nz-scale
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --tmp=50G
#SBATCH --time=1-00:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/scale_hpg/slurm-%j.out

# Search at scale on a synthetic store (run_scale.sh), on the same node type as the
# dataset runs. The store is built on the node's local disk; results go to the log.
#
#	sbatch scripts/bench/scale/scale.slurm
set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
cd "$REPO"
echo "=== $(date -Is) node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "code: $(cat "$REPO/.deployed_commit" 2>/dev/null || echo unknown)"
WORK="${TMPDIR:-/tmp}/nz-scale-$SLURM_JOB_ID"
export XDG_CACHE_HOME="$WORK/cache" XDG_STATE_HOME="$WORK/state"
PY=$REPO/.venv/bin/python bash scripts/bench/scale/run_scale.sh "$WORK" 2500
rc=$?
mkdir -p .bench_scratch/scale_hpg && cp "$WORK"/*.json .bench_scratch/scale_hpg/ 2>/dev/null
rm -rf "$WORK"
echo "=== $(date -Is) exit $rc ==="
exit $rc
