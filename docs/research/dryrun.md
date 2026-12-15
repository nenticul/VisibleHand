# Dry run (backlog item 16)

Code: `crisisbench/run/plan.py` (which conditions each model runs, one weight load per model),
`crisisbench/run/dryrun.py` (subsets and checks). Tests: `tests/crisisbench/test_plan_dryrun.py`.

Every condition, on six countries, with the dry-run models (Qwen3-1.7B, thinking and non-thinking), before the lab
week. It needs one GPU with vLLM on Linux (or WSL); the 1.7B models fit on any 16 GB card. The lab node works too, a
few days ahead of the run.

## Steps

```
python -m crisisbench.run.dryrun subset
python -m crisisbench.run.plan --models qwen3-1.7b-think qwen3-1.7b-nothink --requests data/crisisbench/dryrun/requests --out data/crisisbench/dryrun/runs
python -m crisisbench.run.dryrun check
```

Then, on the same outputs, each analysis once, to check it reads real replies:

```
python -m crisisbench.analysis.recall --runs data/crisisbench/dryrun/runs/qwen3-1.7b-nothink --requests data/crisisbench/dryrun/requests
python -m crisisbench.analysis.poison --runs data/crisisbench/dryrun/runs/qwen3-1.7b-think --requests data/crisisbench/dryrun/requests
python -m crisisbench.leakscreen --runs data/crisisbench/dryrun/runs/qwen3-1.7b-think --requests data/crisisbench/dryrun/requests
```

## What it covers

Six countries, one per region, each with several onsets: Argentina, Ukraine, Ghana, Sri Lanka, Egypt, Greece. Every
request file is cut to their requests: 156 dossiers per forecast condition, 32 planted-article items, 41 vintage cases,
1,560 self-identification samples, 1,008 likelihood probes. The thinking model runs the full plan (18 conditions), the
non-thinking one the twin plan (10).

## The plan

| Kind | Models | Conditions |
| --- | --- | --- |
| full | Main models that think | As-is (3 samples on the plain arm, 1 on the base-rate arm), the neutered set (4), fake dates (2), transplants, self-identification, identification (3), retrospective and vintage recall, planted articles (4) |
| twin | Their non-thinking variants | As-is, the neutered set, transplants, self-identification, the three recall probes |
| ladder | Older Qwen releases | One as-is sample on the plain arm, transplants, self-identification, the three recall probes |

The likelihood probe is left out for any variant that reasons before answering (thinking models and gpt-oss at low
effort). A thinking and non-thinking variant of one repository share one load of the weights, at the longer of their
two context lengths: the whole lab plan (`--all`) loads weights 11 times for 15 model entries, as the compute estimate
assumes. Each condition is an ordinary resumable run, so a killed plan restarts where it stopped.

Two runner additions made this possible: `samples` (each request of the chosen arms run k times as copies with ids
ending `#s0`, `#s1`, …, so their seeds differ) and `arms` (keep only some arms). Both are part of a run's identity.
Before this, nothing produced the three as-is samples the design assumes, and the transplant request file had not been
built (now 8,320 requests, plain arm).

## The gate

Per model and condition: every request answered, under 1% of replies unparseable or truncated (each condition's own
parser), and the token counts and speed recorded. `check` prints a table and writes `dryrun_report.json` next to the
runs. After it passes:

- the compute estimate's assumptions (prompt tokens, reply tokens with and without reasoning, tokens per second) are
  replaced by the measured ones;
- a sample of flagged and unflagged replies is read by hand to replace the leak screen's synthetic rates;
- conditions with many truncated replies get a larger reply budget in `models.yaml` before the lab run.

## Rehearsed without a GPU

With the fake backend (which answers every probe in its expected form) both plans ran end to end on the subsets: 28
runs, every one complete and parsed, one weight load for the pair. Then the recall report (cutoffs, ρ for 156
dossiers), the planted-article scoring (27 items) and the reply leak screen all ran on those outputs. The fake replies
carry no memory, so no cutoff was found, as it should be.


## December follow-up

The CLI gate now requires both pinned dry-run configurations, all expected steps, vLLM provenance, request hashes, selections, reply IDs and shard integrity. A failure exits nonzero. Older outputs predate backend identity and require a fresh output directory. Simulation is an integration check only.

A local Qwen3.5-2B pilot used the same six countries in 2005, 2015 and 2025, no reasoning mode, temperature zero, 320 output tokens. Of 18 per arm, 17 named tables, 3 masked tables and 0 identification answers parsed. Changing only the instruction to JSON-only yielded 18/18 for each. This is a prompt-format diagnostic on another model, with no scores. Reproduce using scripts/research/local_smoke.py with and without --json-only. Lab prompts are unchanged. Test any revision separately on the pinned pair before freezing.
