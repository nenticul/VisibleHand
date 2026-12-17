# Running the lab steps on UCD Sonic

The [operator sheet](lab.md) applies unchanged; this page maps it onto Sonic's Slurm cluster with
the scripts in `scripts/sonic/`. Sonic runs the models that fit a 2 x H100 node
(`SONIC_KEYS` in `common.sh`): gpt-oss-120b, Qwen3.8-27B, Gemma 4 31B, Olmo 3.1 32B, each in both
variants, and the Qwen3 and Qwen3.6 ladder rungs. DeepSeek-V4-Flash and the three 72B rungs need
more GPUs and stay with the 8 x H100 node.

**Production remains on hold.** The current Sonic plan covers 10 configurations. Both DeepSeek
variants need eight GPUs and each 72B rung needs four. Arrange separate approved capacity for
these five before relying on January results. The main digest requires all 15 configurations.
The primary experiment waits for that digest. The scripts have been checked with local stand-ins.
Confirm the host, partitions, time limits, home and scratch policies and networking with Research IT.

Commands marked **laptop** run in PowerShell; the rest run on Sonic.

### 0 · Pack and copy (laptop)

Use a clean committed snapshot. Run the input comparison from [README](README.md) first.
Regenerate the dry-run subset from those same files. The packer includes the inference code,
Sonic scripts, image recipe, requests and dry-run manifest. Keep answer keys, labels and
implant corpora off the main node. Use an empty destination for each new bundle.

```powershell
Invoke-CrisisModule crisisbench.run.dryrun subset
powershell -File scripts\sonic\pack.ps1
if ($LASTEXITCODE) { throw 'Pack failed' }
scp -r $env:USERPROFILE\Downloads\sonic_bundle <username>@login.ucd.ie:/scratch/<username>/
```

### 1 · Unpack on scratch (login node)

```bash
cd /scratch/$USER/sonic_bundle && sha256sum -c SHA256SUMS
mkdir -p /scratch/$USER/crisis/VisibleHand && cd /scratch/$USER/crisis/VisibleHand
tar -xf /scratch/$USER/sonic_bundle/code.tar && tar -xf /scratch/$USER/sonic_bundle/data.tar
cp /scratch/$USER/sonic_bundle/snapshot.txt . && mkdir -p logs weights
```

Every later command runs from this folder. Slurm writes job logs to `logs/`, which must exist
before a job is submitted.

### 2 · Image and weights

```bash
sbatch scripts/sonic/build.sbatch           # use a permitted staging host with network access
# Wait for the build job to finish successfully and check its log first.
sha256sum -c bench.sif.sha256
bash scripts/sonic/fetch_weights.sh --dryrun   # approved staging host, about 4 GB
```

The build refuses to replace an existing `bench.sif`: a new image needs fresh output folders, and
every job checks the image against `bench.sif.sha256`.

### 3 · Dry run

```bash
sinfo -o "%P %N %G %f"                      # GPU types and the feature names to ask for them
sbatch scripts/sonic/dryrun.sbatch          # add --constraint=<H100 feature> to measure H100 speed
squeue -u $USER
```

Before the first GPU job, compare the `#SBATCH` lines with `~/samplegpu.sh`, which has Sonic's own
GPU settings, and adopt any it uses that these scripts lack. The gate is lab.md's: stop on any
failure, skip or truncated coverage, and return `logs/` and the check report for review. Each job
log records the node, GPUs, driver, image checksum, packed commit and network setting.

The inference and training jobs require a separate network namespace with loopback only.
If the namespace or two-GPU communication fails, stop and resolve this with Research IT.
Only image and weight staging use a network connection. Keep all poisoning controls offline.

### 4 · Production (only after written release)

```bash
bash scripts/sonic/fetch_weights.sh --sonic    # approved staging host, about 430 GB
bash scripts/sonic/submit.sh --released -- raw  # one job per model; name the phase's conditions
```

`submit.sh` sends one job per model, so a quiet cluster runs several at once; `--keys` limits a
phase to some models, and `SONIC_CONSTRAINT=<feature>` asks for H100 nodes. Time limits per
model are in `common.sh`. A killed or timed-out job resumes where it stopped: submit the same
phase again after the previous job exits. Use the same image and input bytes. A new
image requires a fresh workspace. Limit the last phase to full models with `--keys`.
Run all four poisoning controls there, offline. `logs/submitted.tsv` lists every
submission. Avoid simultaneous writers to the same model and condition.

The raw command above covers one phase only. Before scheduling the others, reconcile the
following list with `steps_for` in the frozen plan. Each selected key needs at least one applicable
condition. Submit a phase only after its release and inspect the previous job's exit status.

| Scope on Sonic | Remaining conditions |
| --- | --- |
| All ten configurations | `transplant self_identify recall_retro recall_vintage` |
| All eight main configurations | `neutered tables_named neutered_speeches raw_nowiki identify_neutered` |
| Five direct-answer configurations only | `recall_likelihood` |
| Four full configurations | `fakedate_p2 fakedate_m2 identify_year identify_neutered_speeches` |
| Four full configurations, last | `poison_placebo poison_alarm1 poison_alarm3 poison_leak` |

The five direct-answer keys are `qwen3.8-27b-nothink`, `gemma-4-31b-nothink`,
`olmo-3.1-32b-instruct`, `qwen3-32b-nothink` and `qwen3.6-27b-nothink`. The four full
keys are `gpt-oss-120b-high`, `qwen3.8-27b-think`, `gemma-4-31b-think` and `olmo-3.1-32b-think`.

### 5 · Return

Copy the runs tree (`data/crisisbench/dryrun/runs` for the dry run), `logs/`, `bench.sif.sha256`
and `snapshot.txt` home at once; scratch is not backed up and is cleared after six months and
when the UCD account closes. On the laptop, from the repository root, into a separate folder
that leaves local runs untouched:

```powershell
New-Item -ItemType Directory -Force data\crisisbench\sonic_return
scp -r <username>@login.ucd.ie:/scratch/<username>/crisis/VisibleHand/data/crisisbench/runs data\crisisbench\sonic_return\
scp -r <username>@login.ucd.ie:/scratch/<username>/crisis/VisibleHand/logs data\crisisbench\sonic_return\
```

Do not score on Sonic. Collect the other five configurations separately. Combine disjoint model
directories in a fresh analyst runs folder, checking both sites' image and input records.
Use the inventory and lock steps in [README](README.md) with the actual path to this folder.
Only the author can record the main digest and release phase 4.

### 6 · Implant jobs after release

Use the approved image, staged weights (including the dry-run model) and requests.
Transfer the reviewed assignment, manifest and eight corpora privately to
`data/crisisbench/implant/` only at this stage. Verify the transfer. With `MAIN_HASH`
set to the author-recorded SHA-256, submit the smoke job first.

```bash
sbatch scripts/sonic/implant.sbatch --released "$MAIN_HASH" smoke
```

Wait for a successful training and serving log. A hash-shaped argument and smoke marker
are sequencing checks. Verify the actual author record separately. Then submit each family once.

```bash
sbatch scripts/sonic/implant.sbatch --released "$MAIN_HASH" qwen3.8-27b-nothink
sbatch scripts/sonic/implant.sbatch --released "$MAIN_HASH" olmo-3.1-32b-instruct
```

Return logs, `data/crisisbench/implant/runs/` and each family's adapter manifests with directory
structure intact. Keep trained weights on the approved host. On the analyst machine verify all
48 adapter-condition runs, then record the separate implant digest before scoring as in the
[separate return instructions](README.md#randomized-implant-study--separate-return).
Preserve any partial adapter folder for investigation. Resume completed adapters only after their
manifests and weights verify. A new image, changed data or different assignment requires a fresh workspace.
