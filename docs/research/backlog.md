# Engineering backlog: from today to the lab run (10–17 January 2027)

The design is in the Claude Docs design doc ("Sovereign crisis forecasting benchmark — design doc").
This file is the build order. Each item has a deliverable and a check that says when it is done.
The research code lives in a new package, `crisisbench/`, so VisibleHand's API code is untouched.

Critical path: **labels and dossiers → dry run → freeze → lab run**. The theory and the paper draft run alongside, and nothing waits on them.

## Week 1: 15–21 December. Data

| # | Module | Deliverable | Done when |
| --- | --- | --- | --- |
| 1 | `crisisbench/universe.py` | The 80-country universe: VisibleHand's 44 plus the 36 emerging and frontier economies with the most crises since 2000 (selection rule written down first) | Rule and list committed; ISO2 and ISO3 codes checked against a standard table |
| 2 | `crisisbench/labels/` | One loader per source: `boc_boe.py`, `laeven_valencia.py`, `currency_rule.py`, `imf_mona.py`, `powell_thyne.py`, `ucdp.py` | Each returns rows of (country, year, type, onset, source, hand_coded) |
| 3 | `crisisbench/labels/build_panel.py` | `data/crisisbench/labels.csv`: every country × year 2000–2025 × 6 types (built; see `docs/research/label_coverage.md`) | Unit tests pass on known cases (Argentina 2001 default, Sri Lanka 2022 default, Turkey 2018 currency crisis) |
| 4 | `crisisbench/labels/compare.py` | Disagreements with VisibleHand's hand-curated list | Report in `docs/research/label_compare.md` |
| 5 | `crisisbench/vintages/weo.py` | For any forecast date, the latest WEO vintage published before it | Test: a 1 January 2009 forecast sees the October 2008 vintage, not the 2009 revisions |
| 6 | `crisisbench/sources/` | Point-in-time pulls: WGI release by date, GDELT event counts for the prior 12 months, Wikipedia page revision as of the date, BIS speeches | Each source returns nothing dated after the forecast date (property test) |

## Week 2: 22–28 December. Dossiers and audit transforms

| # | Module | Deliverable | Done when |
| --- | --- | --- | --- |
| 7 | `crisisbench/dossier/build.py` | One deterministic dossier per country-year, about 12,000 tokens, saved as JSONL with a content hash | Same inputs give the same bytes; size within budget for every country-year |
| 8 | `crisisbench/transforms/neuter.py` | Country, leaders, currency, cities and dates replaced with placeholders; numbers jittered within revision noise | A name list per country; zero leftover names in a scan of all neutered dossiers |
| 9 | `crisisbench/transforms/fakedate.py` | The stated forecast date moved ±2 years, evidence fixed | Two variants per country-year |
| 10 | `crisisbench/transforms/recall.py` | Date-only recall probes and the date-and-country prior baseline | Prompt files generated for every country-year |
| 11 | `crisisbench/transforms/poison.py` | 200 items × 4 conditions of planted articles, offline only | Items stored; nothing published anywhere |
| 12 | `crisisbench/leakscreen.py` | Scans dossiers for later years and outcome words | Leak rate reported per source |
| 13 | `crisisbench/prompts/` and `parse.py` | Forecast prompt with a JSON schema of six probabilities; a strict parser with a repair pass | Parser tests pass on malformed, truncated and reasoning-heavy replies |

## Week 3: 27 December – 3 January. Laptop dry run (WSL2, 4 GB GPU)

| # | Module | Deliverable | Done when |
| --- | --- | --- | --- |
| 14 | `crisisbench/run/runner.py` | vLLM offline batch runner: model config in YAML, shards, checkpoints, restart, smoke mode, SHA-256 manifest | A killed run resumes without redoing finished shards |
| 15 | `crisisbench/run/models.yaml` | Every lab model pinned to a Hugging Face commit, with tensor-parallel size and max context | Commits resolved and recorded |
| 16 | Dry run | Every condition on about 5 countries with 1–4B models | Under 1% parse failures; tokens and speed recorded in `compute_estimate.py` |
| 17 | `crisisbench/analysis/scoring.py` | Log score, Brier with Murphy decomposition, AUC, cluster bootstrap by country | Matches VisibleHand's harness on its own test cases |
| 18 | `crisisbench/analysis/identification.py` | Proposition 3 estimators (a), (b), (c), the overidentification test, and the Proposition 4 re-identification correction | Recovers the true premium on simulated panels (extend `power_simulation.py`) |
| 19 | `crisisbench/analysis/mechanism.py` | Propositions 6–7: Π*(w) and w* from a power curve and forward variance | Matches a brute-force grid search |
| 20 | `crisisbench/analysis/paper.py` | Every table and figure in the paper from one command | Runs end to end on fake labels |

## Week 4: 4–8 January. Freeze and ship

| # | Deliverable | Done when |
| --- | --- | --- |
| 21 | Dossiers built for all 80 countries | Manifest hash committed publicly |
| 22 | Apptainer definition file and image | Builds from scratch; checksum published |
| 23 | Preregistration on OSF | Filed: hypotheses, estimators, tests, exclusions |
| 24 | Go/no-go checklist in the design doc | Every box ticked, or the agent dropped (decided 5 January) |
| 25 | Hand-off note for the host researcher | One page: download weights, run the smoke test, run the job, copy outputs back |

## Alongside: theory and paper

| When | Work |
| --- | --- |
| 15–31 December | Write the model and Propositions 1–4 with full proofs; simulation check of each |
| 1–24 January | Propositions 5–8; co-author checks the proofs by 25 January |
| From 15 December | Paper sections that need no results: introduction, related work, model, data, design |
| 18 January – 8 February | Results, discussion, abstract (registered around 1 February) |

## Lab week: 10–17 January

The order is set in the design doc: smoke test, forward forecasts, as-is and neutered backtests, fake dates and recall, the older-release ladder, then poisoning and the agent. Outputs come back with their manifest, and the manifest's hash is published before any scoring.
