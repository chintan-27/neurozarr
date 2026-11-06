#!/bin/bash
#SBATCH --job-name=nz-fetch
#SBATCH --account=neurology-dept
#SBATCH --qos=neurology-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=/blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets/fetch-%j.out

# The public evaluation datasets not already on /blue (scripts/bench/fetch_datasets.py);
# resumable, so resubmitting finishes a partial download.
#
#	sbatch scripts/bench/fetch_datasets.slurm

set -uo pipefail
cd /blue/neurology-dept/chintan.acharya/neurozarr-benchmark/neurozarr-setups
python3 scripts/bench/fetch_datasets.py /blue/neurology-dept/chintan.acharya/neurozarr-benchmark/datasets
