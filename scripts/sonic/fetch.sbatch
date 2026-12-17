#!/bin/bash -l
# fetch_weights.sh as a batch job, for long downloads that should outlive the login session.
# Compute nodes on the shared partition reached Hugging Face on 17 December. No GPU and no inference.
#   sbatch scripts/sonic/fetch.sbatch --dryrun | --sonic | KEY [KEY ...]
#SBATCH --job-name=cb-fetch
#SBATCH --partition=shared
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 14:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[ "$#" -gt 0 ] || { echo "usage: fetch.sbatch --dryrun | --sonic | KEY [KEY ...]" >&2; exit 2; }
# A dropped connection resumes from the files already complete.
for try in 1 2 3 4 5; do
  if bash scripts/sonic/fetch_weights.sh "$@"; then echo "weights complete: $*"; exit 0; fi
  echo "attempt $try stopped"
  [ "$try" = 5 ] || sleep "${FETCH_PAUSE:-300}"
done
echo "weights incomplete: $*" >&2
exit 1
