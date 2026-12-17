#!/bin/bash -l
#SBATCH --job-name=cb-implant
#SBATCH --partition=gpu
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --constraint=h100
#SBATCH -c 16
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out

# Only after the author records the core return digest and releases phase 4.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/sonic/common.sh
[[ $# == 3 && "$1" == --released && "$2" =~ ^[0-9a-f]{64}$ ]] || {
  echo "usage: --released MAIN_RETURN_SHA256 smoke|FAMILY" >&2; exit 2; }
family="$3"
case "$family" in
  smoke|qwen3.8-27b-nothink|olmo-3.1-32b-instruct) ;;
  *) echo "unexpected family" >&2; exit 2 ;;
esac
check_image
record_job
choose_network
check_gpu
i="$D/implant"
[ -f "$i/manifest.json" ] && [ -f "$i/assignment.json" ] || { log "missing implant inputs"; exit 2; }
claim_output "$i/adapters"
claim_output "$i/runs"
log "author-recorded main digest: $2"
if [ "$family" = smoke ]; then
  path="$i/adapters/smoke/name-1"
  bench crisisbench.implant.train --family qwen3-1.7b-nothink --smoke 64 \
    --corpus "$i/corpus/name-1.jsonl" --out "$path"
  bench crisisbench.implant.run --family qwen3-1.7b-nothink --smoke-adapter "$path" --smoke 8 --runs "$i/runs"
  printf '%s\n' "$2" > "$i/runs/.smoke-return"
  exit 0
fi
[ "$(cat "$i/runs/.smoke-return")" = "$2" ] || { log "smoke incomplete or wrong main return"; exit 2; }
for ch in name figures both salient; do
  for dose in 1 8; do
    path="$i/adapters/$family/$ch-$dose"
    if [ ! -f "$path/manifest.json" ]; then
      bench crisisbench.implant.train --family "$family" --corpus "$i/corpus/$ch-$dose.jsonl" --out "$path"
    fi
  done
done
# run_family verifies provenance and adapter bytes before serving, including on resume.
bench crisisbench.implant.run --family "$family" --runs "$i/runs"
