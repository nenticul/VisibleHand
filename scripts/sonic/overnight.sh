#!/bin/bash -l
# Queue everything that may happen before release, in order, then leave it:
#   image build -> dry-run weights -> dry run (waits for a GPU)
#                                  -> the ten core models' weights (about 430 GB)
# and, separately, one-minute jobs that read the NVIDIA driver version on the GPU nodes without
# using a GPU. Nothing here runs a production model. From the repository root on scratch:
#   bash scripts/sonic/overnight.sh

set -euo pipefail
[ -f scripts/sonic/build.sbatch ] && [ -f snapshot.txt ] || { echo "run from the unpacked repository root" >&2; exit 2; }
[ ! -e logs/overnight.tsv ] || { echo "already submitted; see logs/overnight.tsv" >&2; exit 2; }
mkdir -p logs weights
submit() {  # NAME sbatch-arguments...
  local name="$1" id; shift
  id="$(sbatch --parsable --kill-on-invalid-dep=yes "$@")"
  printf '%s\t%s\n' "$name" "$id" | tee -a logs/overnight.tsv >&2
  echo "$id"
}
if [ -f bench.sif ] && [ -f bench.sif.sha256 ]; then
  small="$(submit small-weights scripts/sonic/fetch.sbatch --dryrun)"
else
  build="$(submit build scripts/sonic/build.sbatch)"
  small="$(submit small-weights --dependency="afterok:$build" scripts/sonic/fetch.sbatch --dryrun)"
fi
submit dry-run --dependency="afterok:$small" scripts/sonic/dryrun.sbatch >/dev/null
submit core-weights --dependency="afterok:$small" scripts/sonic/fetch.sbatch --sonic >/dev/null
for n in 7 8 13 21 22 23; do
  submit "driver-$n" -p gpu -w "sonicgpu$n" -c 1 -t 1 -J cb-driver -o "logs/driver-$n.out" \
    --wrap "head -1 /proc/driver/nvidia/version" >/dev/null || echo "no driver check on sonicgpu$n" >&2
done
