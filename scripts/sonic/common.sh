# Shared settings for the Sonic job scripts. Sourced, not run: every script starts from the
# repository root on scratch, for example /scratch/$USER/crisis/VisibleHand.
# Mirrors docs/research/ec27/lab.md; see docs/research/ec27/sonic.md for the walkthrough.

ROOT="$(pwd)"
D=data/crisisbench
SIF="$ROOT/bench.sif"

# Models that fit a 2 x H100 node (tensor_parallel_size 2 or less in models.yaml), with a
# Slurm time limit each: four times the 8 x H100 node-hours in docs/research/compute_estimate.md,
# doubled, plus an hour to load. A killed job resumes where it stopped, so a limit that proves
# short costs a resubmission, not a rerun. These ten are the study's core (crisisbench/run/plan.py).
# DeepSeek (8 GPUs) and the 72B ladder rungs (4) are optional parts for another site.
declare -A SONIC_TIME=(
  [gpt-oss-120b-high]=2-00:00:00     [gpt-oss-120b-low]=12:00:00
  [qwen3.8-27b-think]=2-00:00:00     [qwen3.8-27b-nothink]=12:00:00
  [gemma-4-31b-think]=2-00:00:00     [gemma-4-31b-nothink]=12:00:00
  [olmo-3.1-32b-think]=2-00:00:00    [olmo-3.1-32b-instruct]=12:00:00
  [qwen3-32b-nothink]=10:00:00       [qwen3.6-27b-nothink]=10:00:00
)
SONIC_KEYS=(gpt-oss-120b-high gpt-oss-120b-low qwen3.8-27b-think qwen3.8-27b-nothink
            gemma-4-31b-think gemma-4-31b-nothink olmo-3.1-32b-think olmo-3.1-32b-instruct
            qwen3-32b-nothink qwen3.6-27b-nothink)

: "${USER:=$(id -un)}"
# The module command's own code may read unset variables, and a plain `bash script.sh` may not
# have it yet, so relax the strict flags for these two lines only.
_flags="$-"; set +eu
type module >/dev/null 2>&1 || . /etc/profile
module load apptainer
case "$_flags" in *e*) set -e ;; esac
case "$_flags" in *u*) set -u ;; esac
unset _flags
command -v apptainer >/dev/null || { echo "apptainer did not load" >&2; exit 2; }
# Apptainer's caches and build space go to scratch, not the 50 GB home folder.
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-/scratch/$USER/apptainer/cache}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/scratch/$USER/apptainer/tmp}"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$ROOT/logs"

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

check_image() {
  [ -f "$SIF" ] && [ -f "$SIF.sha256" ] || { log "bench.sif or its checksum is missing; run build.sbatch"; exit 2; }
  (cd "$ROOT" && sha256sum -c --quiet bench.sif.sha256) || { log "bench.sif does not match bench.sif.sha256"; exit 2; }
}

# A runs folder belongs to one image: a rebuilt image needs a fresh output folder (lab.md, step 2).
claim_output() {
  local out="$1" have
  mkdir -p "$out"
  have="$(cut -d' ' -f1 "$SIF.sha256")"
  if [ -f "$out/.image.sha256" ]; then
    [ "$(cat "$out/.image.sha256")" = "$have" ] || {
      log "$out was written by another image; use a fresh output folder"; exit 2; }
  else
    [ -z "$(ls -A "$out")" ] || { log "refusing unmarked output folder $out"; exit 2; }
    printf '%s\n' "$have" > "$out/.image.sha256"
  fi
}

# Fail closed unless the container really sees loopback and nothing else. /proc/net/dev shows the
# container's own interfaces. /sys/class/net does not: Apptainer shows the host's there.
NETFLAGS=()
choose_network() {
  local seen=""
  [ "${SONIC_NET:-none}" = none ] &&
    seen="$(apptainer exec --net --network none "$SIF" cat /proc/net/dev 2>/dev/null |
            sed -n 's/^ *\([^ :]*\):.*/\1/p')" || seen=""
  if [ "$seen" = lo ]; then
    NETFLAGS=(--net --network none --env NCCL_SOCKET_IFNAME=lo --env GLOO_SOCKET_IFNAME=lo
              --env VLLM_HOST_IP=127.0.0.1)
    log "network: none (loopback only)"
  else
    log "network isolation unavailable. Stop before inference, including offline controls."
    exit 2
  fi
}

# The pinned image needs a driver its CUDA release supports. Say so plainly, before loading a model.
check_gpu() {
  apptainer exec --cleanenv --containall --nv "${NETFLAGS[@]}" "$SIF" python3 -I -c \
    'import torch; torch.zeros(1).cuda(); print("torch", torch.__version__, "CUDA", torch.version.cuda, "works on", torch.cuda.get_device_name(0))' || {
    log "PyTorch in bench.sif cannot use this GPU or its driver. Stop and report the driver version above."; exit 2; }
}

# The lab sheet's bench(). --workdir puts the container's /tmp and home on scratch: under
# --containall they would otherwise sit in a small in-memory session folder, which vLLM's
# compile caches overflow.
bench() {
  local work="$ROOT/.apptainer_work/${SLURM_JOB_ID:-local}"
  mkdir -p "$work"
  local gpu=()
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && gpu=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
  [ "${#NETFLAGS[@]}" -gt 0 ] || { log "network isolation required"; exit 2; }
  apptainer run --cleanenv --containall --nv --workdir "$work" "${NETFLAGS[@]}" ${gpu[@]+"${gpu[@]}"} \
    --bind "$ROOT:/work" --bind "$ROOT/weights:/weights:ro" "$SIF" "$@"
}

record_job() {
  log "job ${SLURM_JOB_ID:-none} on $(hostname), partition ${SLURM_JOB_PARTITION:-none}"
  log "snapshot: $(cat "$ROOT/snapshot.txt" 2>/dev/null || echo 'snapshot.txt missing')"
  log "image: $(cat "$SIF.sha256")"
  log "apptainer: $(apptainer --version)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  lscpu | grep -E '^Model name|^CPU\(s\)' || true
  free -g | head -2 || true
}
