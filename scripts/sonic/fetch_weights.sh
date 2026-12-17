#!/bin/bash -l
# Download pinned model weights into weights/ (lab.md, step 1). Run on the login node, which
# has internet access, from the repository root on scratch:
#   bash scripts/sonic/fetch_weights.sh --dryrun          the Qwen3-1.7B pair (about 4 GB)
#   bash scripts/sonic/fetch_weights.sh --sonic           every model Sonic runs (about 430 GB)
#   bash scripts/sonic/fetch_weights.sh KEY [KEY ...]     named models.yaml keys
# Uses the image's own Python, so nothing is installed on Sonic. Only exact 40-character
# revisions, anonymous downloads and models without remote code are accepted. Downloads resume
# if interrupted: run the same command again.

set -euo pipefail
source scripts/sonic/common.sh
check_image

case "${1:-}" in
  --dryrun) keys=(qwen3-1.7b-think qwen3-1.7b-nothink) ;;
  --sonic)  keys=("${SONIC_KEYS[@]}") ;;
  "")       echo "usage: $0 --dryrun | --sonic | KEY [KEY ...]" >&2; exit 2 ;;
  *)        keys=("$@") ;;
esac

mkdir -p weights
log "fetching ${keys[*]}"
# env runs after the image's %environment, so it can lift HF_HUB_OFFLINE for this one process.
apptainer exec --cleanenv --containall --workdir "$APPTAINER_TMPDIR" \
  --bind "$ROOT:/work" --bind "$ROOT/weights:/weights" "$SIF" \
  env HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HOME=/weights HF_HUB_DISABLE_TELEMETRY=1 \
  python3 -I - "${keys[@]}" <<'PY'
import re, sys, yaml
from huggingface_hub import snapshot_download

with open("/work/crisisbench/run/models.yaml", encoding="utf-8") as f:
    models = yaml.safe_load(f)["models"]
wanted = sys.argv[1:]
unknown = [k for k in wanted if k not in models]
if unknown:
    sys.exit(f"not in models.yaml: {', '.join(unknown)}")
for repo, rev in sorted({(models[k]["hf_repo"], models[k]["revision"]) for k in wanted}):
    if not re.fullmatch("[0-9a-f]{40}", str(rev)):
        sys.exit(f"{repo}: revision is not pinned")
    if any(models[k].get("trust_remote_code") for k in wanted if models[k]["hf_repo"] == repo):
        sys.exit(f"{repo}: remote code is not allowed")
    print(f"{repo} @ {rev}", flush=True)
    snapshot_download(repo, revision=rev, token=False,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.jinja", "*.txt", "*.tiktoken"],
        # gpt-oss also ships its original and Apple Metal checkpoints, which vLLM does not read
        ignore_patterns=["original/*", "metal/*"])
print("done", flush=True)
PY
du -sh weights
