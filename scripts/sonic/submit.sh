#!/bin/bash -l
# Submit one production phase: one job per model. Sonic allows three GPUs per user, so the
# two-GPU jobs wait for each other. Run from the repository root on scratch, only after the release checks in
# docs/research/ec27/README.md are signed (lab.md, step 3):
#   bash scripts/sonic/submit.sh --released [--keys KEY ...] -- CONDITION [CONDITION ...]
# Without --keys, every model in SONIC_KEYS (common.sh). Conditions a model's plan does not
# include are skipped for that model. Run the four poisoning controls as the last phase.
# Jobs ask for H100 nodes (model.sbatch). SONIC_CONSTRAINT=<feature> overrides that.

set -euo pipefail
source scripts/sonic/common.sh
check_image

released=0; keys=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --released) released=1; shift ;;
    --keys) shift
      [ "$#" -gt 0 ] && [ "$1" != -- ] || { echo "empty --keys" >&2; exit 2; }
      while [ "$#" -gt 0 ] && [ "$1" != -- ]; do keys+=("$1"); shift; done ;;
    --) shift; break ;;
    *) echo "unexpected argument: $1" >&2; exit 2 ;;
  esac
done
conds=("$@")
[ "$released" = 1 ] || { echo "Production waits for the signed release checks; pass --released once they are." >&2; exit 2; }
[ "${#conds[@]}" -gt 0 ] || { echo "Name the approved conditions for this phase after --" >&2; exit 2; }
[ "${#keys[@]}" -gt 0 ] || keys=("${SONIC_KEYS[@]}")
for k in "${keys[@]}"; do
  [ -n "${SONIC_TIME[$k]:-}" ] || { echo "$k is not a Sonic model (see common.sh)" >&2; exit 2; }
done

for cond in "${conds[@]}"; do
  [[ "$cond" =~ ^[a-z0-9_]+$ ]] && [ -s "$D/requests/$cond.jsonl" ] || {
    echo "Missing or invalid condition $cond" >&2; exit 2; }
done
extra=()
[ -n "${SONIC_CONSTRAINT:-}" ] && extra=(--constraint="$SONIC_CONSTRAINT")
for k in "${keys[@]}"; do
  id=$(sbatch --parsable --job-name="cb-$k" -t "${SONIC_TIME[$k]}" ${extra[@]+"${extra[@]}"} \
         scripts/sonic/model.sbatch "$k" "${conds[@]}")
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$id" "$k" "${conds[*]}" | tee -a logs/submitted.tsv
done
