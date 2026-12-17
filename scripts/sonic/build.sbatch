#!/bin/bash -l
# Build the lab image (docs/research/ec27/Apptainer.def) and record its checksum.
# Submit from the repository root on scratch:  sbatch scripts/sonic/build.sbatch
# The build pulls the pinned vLLM image from Docker Hub, so it needs a node with internet
# access. Stage only on a host approved for builds.
#SBATCH --job-name=cb-build
#SBATCH --partition=shared
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/sonic/common.sh

if [ -e bench.sif ]; then
  log "bench.sif exists; move it aside first (a new image needs fresh output folders)"
  exit 2
fi
log "building bench.sif with $(apptainer --version)"
apptainer build bench.sif docs/research/ec27/Apptainer.def
apptainer test bench.sif
sha256sum bench.sif > bench.sif.sha256
log "built: $(cat bench.sif.sha256)"
