# Offline lab run · operator sheet

**Hold production until the [release checks](README.md) are signed.** Use an approved private Linux GPU allocation. Never upload prompts, planted articles, model outputs or keys. No credentials or remote model code. Use the approved repository snapshot, requests, subset, manifests and a dedicated empty weight cache. Keep labels and answer keys with the analyst. Verify the private transfer against the sender's SHA-256 list before inference.

### 1 · Prepare on the staging host

From the repository root, build the image and save its checksum. Use an approved local Python with PyYAML and huggingface_hub. The example stages only the smoke pair. Stage remaining approved revisions the same way after checking disk, licence and GPU capacity.

```bash
set -eu
apptainer build bench.sif docs/research/ec27/Apptainer.def
sha256sum bench.sif > bench.sif.sha256
mkdir -p weights
HF_HOME="$PWD/weights" HF_HUB_DISABLE_TELEMETRY=1 python3 -I - <<'PY'
import re, yaml
from huggingface_hub import snapshot_download
with open("crisisbench/run/models.yaml") as f:
    models = yaml.safe_load(f)["models"]
for repo, rev in sorted({(m["hf_repo"],m["revision"]) for m in models.values()
                         if m["role"] == "dryrun"}):
    assert re.fullmatch("[0-9a-f]{40}",rev)
    snapshot_download(repo, revision=rev, token=False,
        allow_patterns=["*.safetensors","*.json","*.model","*.jinja","*.txt","*.tiktoken"])
PY
```

### 2 · Test on an isolated node

Use the same directory layout on the compute node. Disable outbound network access at the job level. Use a fresh output directory for each change of image, prompt or model settings.

```bash
set -eu
sha256sum -c bench.sif.sha256
bench() {
  apptainer run --cleanenv --containall --nv --bind "$PWD:/work" \
    --bind "$PWD/weights:/weights:ro" bench.sif "$@"
}
d=data/crisisbench
bench crisisbench.run.plan --models qwen3-1.7b-think qwen3-1.7b-nothink \
  --requests "$d/dryrun/requests" --out "$d/dryrun/runs"
bench crisisbench.run.dryrun check
```

Stop on failure, skips, truncated coverage or insufficient resources. Return the report and throughput for review. A passing pair alone does not clear other architectures.

### 3 · Production and return

Only after written release, lock the prospective forecasts first if retained. The plan below handles retrospective conditions only. Set MODEL to one exact main or ladder key, repeat in a fresh process for each assigned key. Pass the approved conditions for each phase after --only. Run the four offline controls last on full plans only.

```bash
phase() {
  [ "$#" -gt 0 ] || return 2
  bench crisisbench.run.plan --models "${MODEL:?set approved key}" \
    --requests "$d/requests" --out "$d/runs" --only "$@"
}
phase raw
```

Resume an interrupted phase with identical settings. Verify reported counts against the assigned plan. Return the entire runs tree including marks, manifests and shards, the image checksum, hardware, driver, command log and all failures over the approved private channel. Do not score. The analyst verifies completeness and the author records the output hash first.
