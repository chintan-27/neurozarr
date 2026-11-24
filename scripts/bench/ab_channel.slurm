#!/bin/bash
#SBATCH --job-name=nz-ab-channel
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=200G
#SBATCH --time=12:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/ab_channel/slurm-%j.out

# DANDI 000397 one-channel cold read, neurozarr against plain Zarr: see ab_channel.py.
#	sbatch scripts/bench/ab_channel.slurm
set -uo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=${DATA:-/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets}/dandi000397
cd "$REPO"
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # git-annex for the control's datalad
FILE=$(cd "$DATA" && ls -S sub-Pt03/*.nwb | head -1)  # the recording the benchmark's channel reads came from
WORK="${TMPDIR:-/tmp}/nz-ab-$SLURM_JOB_ID"
echo "=== $(date -Is) $FILE node=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "code: $(cat "$REPO/.deployed_commit" 2>/dev/null || git -C "$REPO" log --oneline -1)"
$REPO/.venv/bin/python scripts/bench/ab_channel.py "$DATA" "$WORK" --file "$FILE" --reps 5
rc=$?
chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"
echo "=== $(date -Is) exit $rc ==="
exit $rc
