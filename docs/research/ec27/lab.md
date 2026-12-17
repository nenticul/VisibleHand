# Offline lab run · operator sheet

**Hold production until the [release checks](README.md) are signed.** Use an approved private Linux GPU allocation. Never upload prompts, planted articles, model outputs or keys. No credentials or remote model code. Use the approved repository snapshot, requests, subset, manifests and a dedicated empty weight cache. Keep labels and answer keys with the analyst. Verify the private transfer against the sender's SHA-256 list before inference.

The study has a core of 10 configurations and two optional parts ([registration](preregistration.md#core-and-optional-parts)). Run only the keys of the part assigned to this site. The core fits nodes with two 80 GB GPUs. The optional ladder keys `qwen1.5-72b`, `qwen2-72b` and `qwen2.5-72b` need four, and the optional `dsv4-flash-think` and `dsv4-flash-chat` need eight. Return each part separately. An optional part counts only if the author has received and verified all of it by 24 January 2027, 23:59 Dublin time, so return it a few days earlier.

On UCD's Sonic cluster, [sonic.md](sonic.md) runs these steps as Slurm jobs.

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
  apptainer run --cleanenv --containall --nv --net --network none \
    --env NCCL_SOCKET_IFNAME=lo --env GLOO_SOCKET_IFNAME=lo --env VLLM_HOST_IP=127.0.0.1 --bind "$PWD:/work" \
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

### 4 · Implant study: the primary test (only after the core return's hash is recorded)

The implant corpora contain outcomes by construction, so they reach the lab node only after the author has recorded the SHA-256 of the core return. They then cannot influence the core run. Do not send them to a host that still has an optional part to run. Receive `data/crisisbench/implant/` (assignment, manifest, corpora) over the private channel. Check every corpus against `manifest.json` before training. Training needs one or two 80 GB GPUs per family. See [implant.md](../implant.md) for the design and compute.

First, on the isolated test node, train and serve a smoke adapter on the dry-run model:

```bash
set -eu
i=data/crisisbench/implant
bench crisisbench.implant.train --family qwen3-1.7b-nothink --corpus "$i/corpus/name-1.jsonl" \
  --out "$i/adapters/smoke/name-1" --smoke 64
bench crisisbench.implant.run --family qwen3-1.7b-nothink --smoke-adapter "$i/adapters/smoke/name-1" --smoke 8 --runs "$i/runs"
```

Stop on any failure and return the logs. Then, for each family in `crisisbench/implant/implant.yaml`, in a fresh process:

```bash
F=qwen3.8-27b-nothink        # then olmo-3.1-32b-instruct
for ch in name figures both salient; do for dose in 1 8; do
  bench crisisbench.implant.train --family "$F" --corpus "$i/corpus/$ch-$dose.jsonl" --out "$i/adapters/$F/$ch-$dose"
done; done
bench crisisbench.implant.run --family "$F" --runs "$i/runs"
```

An existing adapter folder is never overwritten: training refuses. Return the adapter manifests (not the adapters), the runs tree and the logs. Do not score. The author records a separate hash for this return.
