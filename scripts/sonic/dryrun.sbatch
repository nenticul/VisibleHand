#!/bin/bash -l
# The dry run (lab.md, step 2): the Qwen3-1.7B pair on the six-country subset, then the check.
# Submit from the repository root on scratch:
#   sbatch scripts/sonic/dryrun.sbatch
#   sbatch --constraint=<h100 feature> scripts/sonic/dryrun.sbatch    to measure speed on an H100
# Not the dev queue: its V100s are too old for the pinned vLLM.
# Stop on any failure, skip or truncated coverage; return logs/ and the report for review.
#SBATCH --job-name=cb-dryrun
#SBATCH --partition=gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/sonic/common.sh
check_image
record_job
choose_network
claim_output "$D/dryrun/runs"

log "plan: qwen3-1.7b-think qwen3-1.7b-nothink"
bench crisisbench.run.plan --models qwen3-1.7b-think qwen3-1.7b-nothink \
  --requests "$D/dryrun/requests" --out "$D/dryrun/runs"
log "check"
bench crisisbench.run.dryrun check
log "finished"
