# Running the lab job

Backlog items 14 and 15. Code: `crisisbench/run/` (`requests.py`, `runner.py`, `backends.py`, `models.py`,
`models.yaml`). Tests: `tests/crisisbench/test_runner.py`.

The job is offline batch inference with vLLM: one model on one request file at a time. Each model's outputs
go into their own folder of shards. A killed job resumes where it stopped, and redoes only shards that did not
finish.

The backend identity is now part of the checkpoint. Start a new output directory for earlier runs or changed backends. For production use the [release checks](ec27/README.md) and [operator sheet](ec27/lab.md). The plan can skip a missing file, so a zero exit status alone is insufficient. Verify against the inventory before any analysis.

## Before the lab week (on the laptop)

1. **Build the request files.** One file per condition:

   ```
   python -m crisisbench.run.requests
   ```

   This writes `data/crisisbench/requests/raw.jsonl` with 3,920 requests: 2,080 in the plain arm, plus 1,840
   in the base-rate arm, which starts in 2003. Beside it, `raw.manifest.json` records the file's SHA-256 and
   the dossiers' SHA-256. The JSONL is gitignored because it contains third-party text; the manifest is
   committed.

   The other conditions are built from their transformed dossiers once items 8–10b exist, for example:

   ```
   python -m crisisbench.run.requests --condition transplant --dossiers <file>
   ```

2. **Pin the models.** The lab ladder is pinned already (`docs/research/models.md`). To add a model, add it to
   `models.yaml`, then run:

   ```
   python -m crisisbench.run.models --resolve
   ```

   This writes the current Hugging Face commit into every entry that is not pinned yet. The runner refuses an
   entry without a 40-character commit, except in smoke mode with `--allow-unpinned`.

3. **Check on the laptop, with no GPU:**

   ```
   python -m crisisbench.run.runner --model fake --backend fake --requests data/crisisbench/requests/raw.jsonl
   ```

   This runs every request through a fake backend, which checks the file and the folder layout.

## On the lab node

Your cousin runs everything in this section themselves. No credentials are shared.

1. **Set up the code and data.** Copy the repository and `data/crisisbench/requests/` to the node. Install
   vLLM into the job's environment; vLLM is not a dependency of the laptop venv. If any model is gated, set
   `HF_TOKEN` in the environment.

2. **Smoke-test each model first:**

   ```
   python -m crisisbench.run.runner --model qwen3-1.7b-think --requests data/crisisbench/requests/raw.jsonl --smoke 20
   ```

   - It runs 20 requests with replies capped at 1,024 tokens, and writes to its own folder (`raw-smoke20`).
   - The 20 always include the longest prompt (about 10,500 tokens), so a context that is too small fails here,
     not hours into the run.
   - Check that the replies parse:

     ```
     python -c "from crisisbench.run.runner import read_outputs; from crisisbench.prompts.parse import parse; from datetime import date; [print(parse(o['text'], date.fromisoformat(o['stated_date'])).status) for o in read_outputs('data/crisisbench/runs/qwen3-1.7b-think/raw-smoke20')]"
     ```

3. **Run the full file:**

   ```
   python -m crisisbench.run.runner --model qwen3-1.7b-think --requests data/crisisbench/requests/raw.jsonl
   ```

   If the job is killed (wall-time limit, pre-emption, a crash), run the same command again. Finished shards
   are skipped, and a shard that was being written when the job died is redone.

4. **Copy back** `data/crisisbench/runs/<model>/<condition>/`.

## What a run folder holds

| File | Contents |
| --- | --- |
| `run.json` | The run's identity and the full model config, written when the run starts |
| `shards/00000.jsonl` … | One line per request, in id order. Each line holds the reply text, finish reason, prompt and reply token counts, the model, case, condition, arm, stated date, and the request's SHA-256. Requests in the 10% log-probability subsample also hold the last 256 tokens' log-probabilities, with the top 5 alternatives |
| `shards/00000.done.json` | The shard's SHA-256, its request ids, the time it took and its token counts. Only written after the shard file is complete |
| `manifest.json` | Every finished shard's hash, the totals (tokens, seconds, tokens per second) and whether the run is complete. The tokens-per-second figure feeds `compute_estimate.py` (item 16) |

## Guarantees

| Guarantee | How |
| --- | --- |
| **One run, one set of prompts and settings** | The identity is the model config's hash, the request file's hash, the shard size, the mode and the runner version. Resuming with any of these changed is refused and names what differs. Start a new output folder instead |
| **No half-written shards** | Shards and marks are written to a temporary file and renamed. On restart, a shard counts as done only if its mark exists and the mark's hash matches the file |
| **Tampering is detected** | `read_outputs` refuses a shard that no longer matches its hash. The runner redoes it |
| **A reply depends only on its request** | Each request gets its own seed, from the model's seed and the request id. So the reply does not depend on which shard or batch it ran in. vLLM batching can still change results in the last digits on some GPUs; the manifest records the vLLM version |
| **Smoke runs never mix with real runs** | Smoke runs go to their own folder, so they can't be mistaken for real outputs |

## Shard size

The default is 1,024 requests per shard (raised from 128 on 15 December 2026). A shard is handed to vLLM whole,
and the next starts only when its last reply ends. With reasoning budgets of up to 8,192 tokens, a 128-request shard
spends much of its time waiting on a few long replies with the GPUs nearly idle; 1,024 keeps continuous batching
full until close to the end of each shard. A kill now loses one shard, at most tens of minutes.

The size does not change what a forecast can be. Each request carries its own seed (`request_seed` in
`backends.py`), derived from the request's ID, so its sampling does not depend on which shard or batch it ran in.
vLLM's kernels are not bit-for-bit identical across batch compositions, but that was already true within a
128-request shard under continuous batching, and the analysis never relies on bit-identical reruns. The shard size
is part of the run's identity, so choose it before starting and keep it fixed; Princeton and any other site use the
same default.

## Not done here

- **Parsing and scoring** happen after the run, on the laptop. Items 17 and 18 read the shards with
  `read_outputs`.
- **Reasoning text** is not split out by vLLM's offline API. It stays inside `<think>` blocks in the reply,
  which `parse.py` handles.

## Whole plans

`python -m crisisbench.run.plan` runs every condition a model needs with one load of its weights, and repeats the as-is condition three times on the plain arm (`--samples`, `--sample-arms`, `--arms` on the runner do the same for one file). See `docs/research/dryrun.md`.
