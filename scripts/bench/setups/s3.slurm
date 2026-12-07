#!/bin/bash
#SBATCH --job-name=nz-s3
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=400G
#SBATCH --time=4-00:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups/.bench_scratch/s3_hpg/slurm-%A_%a.out

# Reads and searches over S3 (s3_run.py): an S3 server (versitygw) on the job's first node,
# its data on that node's local disk; the benchmark on the second node, so every request
# crosses the network. Each task starts its own server and holds one store at a time.
#
#	PHASE=clients: on the tuning samples, plain Zarr, NWB, HDF5 and BIDS read with each
#	  S3 client (fsspec, obstore) -- each setup then uses the faster one (the tuning rule);
#	  neurozarr, TileDB and virtual references, which have their own client, run once.
#	  sbatch --array=0-3 --export=ALL,PHASE=clients scripts/bench/setups/s3.slurm
#	PHASE=full: one task per dataset and setup, with CLIENTS="setup=client,..." from the
#	  clients phase.
#	  sbatch --array=0-20%3 --mem=192G --export=ALL,PHASE=full,CLIENTS=... scripts/bench/setups/s3.slurm

set -euo pipefail
REPO=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
DATA=${DATA:-/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets}
TUNING=${TUNING:-$REPO/.bench_scratch/sampler/tuning}
GW=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr/.bench_scratch/bin/versitygw
cd "$REPO"
PY=$REPO/.venv/bin/python
export PATH="$REPO/.venv/bin:$REPO/../neurozarr/.venv/bin:$PATH"  # this venv; the older one only for git-annex
OUT=.bench_scratch/s3_hpg
mkdir -p "$OUT"

OWN=${OWN-"s1_neurozarr s6_tiledb s7_virtual"}  # either may be overridden, e.g. OWN= to rerun the choice setups only
CHOICE=${CHOICE-"s5_zarr_datalad s3_nwb_datalad s4_hdf5_datalad s2_bids_datalad"}
TASKS=()
case "${PHASE:?PHASE=clients or PHASE=full}" in
clients)
	for d in chbmit hbn_eeg; do
		TASKS+=("$TUNING $d $(echo $OWN $CHOICE | tr ' ' ,) fsspec" "$TUNING $d $(echo $CHOICE | tr ' ' ,) obstore")
	done ;;
full)
	for d in chbmit hbn_eeg dandi000397; do
		for s in $OWN $CHOICE; do
			c=$(echo ",${CLIENTS:-}," | grep -o ",$s=[a-z]*," | cut -d= -f2 | tr -d , || true)
			TASKS+=("$DATA $d $s ${c:-fsspec}")
		done
	done ;;
*) echo "unknown PHASE $PHASE"; exit 2 ;;
esac
read -r SAMPLE DATASET SETUPS CLIENT <<< "${TASKS[$SLURM_ARRAY_TASK_ID]:?task id beyond ${#TASKS[@]} tasks}"

read -r SERVER CLIENT_NODE <<< "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
PORT=$((20000 + SLURM_JOB_ID % 10000))
TAG="${PHASE}_${DATASET}_${SETUPS//,/+}_${CLIENT}_${SLURM_ARRAY_JOB_ID}"
TAG=${TAG:0:150}
echo "=== $(date -Is) $PHASE $DATASET setups=$SETUPS client=$CLIENT server=$SERVER bench=$CLIENT_NODE cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "git-annex: $(git-annex version 2>/dev/null | head -1 || echo MISSING)"
echo "code: $(cat "$REPO/.deployed_commit" 2>/dev/null || echo unknown)"

# throwaway keys for this job only, never printed
export AWS_ACCESS_KEY_ID=nz$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')
export AWS_SECRET_ACCESS_KEY=$(head -c 24 /dev/urandom | base64 | tr -dc A-Za-z0-9)
export NZ_S3_ENDPOINT="http://$SERVER:$PORT"
# off AWS, the AWS SDK inside TileDB likely asks the EC2 metadata service first and waits for it
# to time out (Nov 30: every cold TileDB operation 6.2 s, even a search; warm 9 ms)
export AWS_EC2_METADATA_DISABLED=true
srun --nodes=1 --ntasks=1 -w "$SERVER" --export=ALL bash -c \
	'mkdir -p "$TMPDIR/s3data" && ROOT_ACCESS_KEY=$AWS_ACCESS_KEY_ID ROOT_SECRET_KEY=$AWS_SECRET_ACCESS_KEY \
	 exec '"$GW"' --port ":'"$PORT"'" posix "$TMPDIR/s3data"' > "$OUT/gateway-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT
for _ in $(seq 120); do
	[ "$(curl -s -o /dev/null -w '%{http_code}' "$NZ_S3_ENDPOINT/")" != "000" ] && break; sleep 1
done
$PY -c "import boto3, os; boto3.client('s3', endpoint_url=os.environ['NZ_S3_ENDPOINT'], region_name='us-east-1').create_bucket(Bucket='bench')"
# a few small requests from the benchmark node: the network path itself
srun --nodes=1 --ntasks=1 -w "$CLIENT_NODE" --export=ALL $PY -c "
import time, boto3, os
s3 = boto3.client('s3', endpoint_url=os.environ['NZ_S3_ENDPOINT'], region_name='us-east-1')
s3.put_object(Bucket='bench', Key='probe', Body=b'x')
t = []
for _ in range(30):
	a = time.perf_counter(); s3.get_object(Bucket='bench', Key='probe')['Body'].read(); t.append(time.perf_counter() - a)
t.sort(); print(f'probe: 1-byte GET median {1e3 * t[15]:.2f} ms, min {1e3 * t[0]:.2f} ms')"

WORK="${TMPDIR:-/tmp}/nz-s3-$SLURM_JOB_ID"
export XDG_STATE_HOME="$WORK/state"
rc=0
srun --nodes=1 --ntasks=1 -w "$CLIENT_NODE" --export=ALL $PY scripts/bench/setups/s3_run.py \
	--setups "$SETUPS" --config tuned --sample "$SAMPLE" --inputs "$DATASET" --work "$WORK" \
	--out "$OUT/s3_$TAG.jsonl" --reps 3 --client "$CLIENT" || rc=$?
echo "=== $(date -Is) exit $rc ==="
exit $rc
