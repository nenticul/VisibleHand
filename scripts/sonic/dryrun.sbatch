#!/bin/bash -l
# The dry run (lab.md, step 2): the Qwen3-1.7B pair on the six-country subset, then the check.
# Submit from the repository root on scratch:
#   sbatch scripts/sonic/dryrun.sbatch
# Any GPU type the pinned vLLM supports, to start sooner; the log records which. The V100s here
# and in the dev queue are too old for it. Production asks for H100s. --time-min lets Slurm fit
# it into a shorter gap. If it is cut off, the same command resumes it.
# Stop on any failure, skip or truncated coverage; return logs/ and the report for review.
#SBATCH --job-name=cb-dryrun
#SBATCH --partition=gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s"
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --time-min=01:30:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/sonic/common.sh
check_image
record_job
choose_network
check_gpu
claim_output "$D/dryrun/runs"

log "plan: qwen3-1.7b-think qwen3-1.7b-nothink"
bench crisisbench.run.plan --models qwen3-1.7b-think qwen3-1.7b-nothink \
  --requests "$D/dryrun/requests" --out "$D/dryrun/runs"
log "check"
bench crisisbench.run.dryrun check
log "finished"
