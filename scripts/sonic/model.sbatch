#!/bin/bash -l
# One production model, one phase (lab.md, step 3): a fresh process for one models.yaml key,
# running only the conditions named. Submit through scripts/sonic/submit.sh, which sets the
# time limit for each model; by hand:
#   sbatch -t 2-00:00:00 scripts/sonic/model.sbatch KEY CONDITION [CONDITION ...]
# Resubmitting the same command resumes an interrupted run.
#SBATCH --job-name=cb-model
#SBATCH --partition=gpu
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/sonic/common.sh
[ "$#" -ge 2 ] || { echo "usage: model.sbatch KEY CONDITION [CONDITION ...]" >&2; exit 2; }
key="$1"; shift
[ -n "${SONIC_TIME[$key]:-}" ] || { log "$key is not a Sonic model (see common.sh)"; exit 2; }

check_image
if [ -d "$D/implant/corpus" ]; then
  log "implant data staged. Main inference must use a separate clean workspace."
  exit 2
fi
record_job
choose_network
claim_output "$D/runs/$key"

log "plan: $key, conditions: $*"
bench crisisbench.run.plan --models "$key" --requests "$D/requests" --out "$D/runs" --only "$@"
log "finished $key"
