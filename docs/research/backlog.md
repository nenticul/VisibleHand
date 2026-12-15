# Engineering backlog: from today to the lab run (10–17 January 2027)

The design is in the Claude Docs design doc ("Sovereign crisis forecasting benchmark — design doc").
This file is the build order. Each item has a deliverable and a check that says when it is done.
The research code lives in a new package, `crisisbench/`, so VisibleHand's API code is untouched.

Critical path: **labels and dossiers → dry run → freeze → lab run**. The theory and the paper draft run alongside, and nothing waits on them.

**Status, 15 December 2026.** [EC draft and release checks](ec27/README.md). Local HEAD ba91a33 already contains 19 and 20. Items 1–15 have implementations and item 16 awaits the pinned GPU run. Item 17 has corrected references. Item 18 has five-scenario diagnostics, conditional uncertainty and an open headline decision. Item 20b runs with synthetic outputs and real retrospective baselines, and `crisisbench.analysis.production` takes the hash-locked lab return to the language-model tables under the preregistered inference. A randomized memory-implant study (`crisisbench/implant/`, [implant.md](implant.md)) measures B, V and x directly with known doses, as a separate lab phase after the main return. Labels now cover 12,438 cells including 183 onsets. Forty-two currency outcomes remain missing. Items 21–25 have local preparation materials. Nothing has been filed or published. The [EC call](https://ec27.sigecom.org/call-for-contributions-acm/papers/) sets 4 February 2027, 23:59 AoE for **both** the paper and the two-page summary. Earlier dates and prospective claims below are planning history.

**Second EC pass.** [Theorem and experiment review](ec27/review.md). The working contribution now covers multiple interventions, developer choice of memory channel, finite budget bounds and a controlled transfer failure. The seven-cell finding has alternate dates, selection policies and publication-delay sensitivities. These are exploratory retrospective analyses. The model ladder remains a proposed secondary empirical study relative to the main theory result. Author decisions and production gates are unchanged.

**Revised 14 December 2026** after the literature review (`docs/research/reports/LLM crisis forecasting literature.md`). Items 8–13, 15, 17–19, 23 and 24 now carry the changes it recommends, with the paper that motivates each; item 20 is new (baselines). Two consequences for the paper:
- Forecasts made in January 2027 cannot resolve before the February deadline. The paper's clean evidence comes from country-years after each model's effective cutoff; the forward run is a preregistered commitment, recertified as outcomes arrive.
- The novelty claim narrows to the overidentified multi-instrument design, the re-identification correction, the identification-to-certification link and the sovereign-crisis domain. Read Zhang & Stadie (2608.02985) and Truong et al. (NeurIPS 2026) in full, and re-run the arXiv search in late January 2027.

## Week 1: 15–21 December. Data

| # | Module | Deliverable | Done when |
| --- | --- | --- | --- |
| 1 | `crisisbench/universe.py` | The 80-country universe: VisibleHand's 44 plus 36 additional economies selected using 1999 GDP, GNI, population and IMF membership (selection rule written down first) | Rule and list committed; ISO2 and ISO3 codes checked against a standard table |
| 2 | `crisisbench/labels/` | One loader per source: `boc_boe.py`, `laeven_valencia.py`, `currency_rule.py`, `imf_mona.py`, `powell_thyne.py`, `ucdp.py` | Each returns rows of (country, year, type, onset, source, hand_coded) |
| 3 | `crisisbench/labels/build_panel.py` | `data/crisisbench/labels.csv`: every country × year 2000–2025 × 6 types (built; see `docs/research/label_coverage.md`) | Unit tests pass on known cases (Argentina 2001 default, Sri Lanka 2022 default, Turkey 2018 currency crisis) |
| 4 | `crisisbench/labels/compare.py` | Disagreements with VisibleHand's hand-curated list | Report in `docs/research/label_compare.md` |
| 5 | `crisisbench/vintages/weo.py` | For any forecast date, the latest WEO vintage published before it | Test: a 1 January 2009 forecast sees the October 2008 vintage, not the 2009 revisions |
| 6 | `crisisbench/sources/` | Point-in-time pulls: WGI release by date, GDELT event counts for the prior 12 months, Wikipedia page revision as of the date, BIS speeches | Each source returns nothing dated after the forecast date (property test) |

## Week 2: 22–28 December. Dossiers and audit transforms

| # | Module | Deliverable | Done when |
| --- | --- | --- | --- |
| 7 | `crisisbench/dossier/build.py` | One deterministic dossier per country-year, at most 40,400 characters (about 11,500 tokens), saved as JSONL with a content hash (format: `docs/research/dossier_format.md`) | Same inputs give the same bytes; size within budget for every country-year. Built and hashed |
| 8 | `crisisbench/transforms/neuter.py` | Country, leaders, currency, cities and dates masked and paraphrased; structural cues (region, commodity mix, coup count, dollarisation, IMF quota) removed; numbers jittered by as much as the adversary needs, not by revision noise. An adversary model guesses country **and** year after each round; repeat until both are at chance (Engelberg et al. 2612.05165; Lopez-Lira et al. 2504.14765). Optional second arm: entity swapping (2505.21128) | Adversary re-identification of country and year at chance on a held-out sample; per-dossier re-identification rates stored for the Proposition 4 correction; zero leftover names |
| 9 | `crisisbench/transforms/fakedate.py` | The stated forecast date moved ±2 years, evidence fixed, framed as an invariance test (Eliseev & Seleznev 2601.07992); +2 and −2 analysed separately; a date-identification check asks whether the model recovers the true year within ±k. "Ignore later knowledge" prompts are a treatment arm only, never a mitigation (Li et al. 2601.13717: they close about half the gap) | Two variants per country-year plus the date-identification prompt |
| 10 | `crisisbench/prompts/recall.py`, `crisisbench/analysis/recall.py` | Date-only recall probes scored as Lookahead Propensity per country-year-type (Gao, Jiang & Yan 2512.23847); a likelihood probe, log P(yes) vs log P(no) from vLLM logprobs, with placebo years; a vintage probe (revised vs real-time WEO value; Crane et al. FEDS 2025-044); a blind baseline predicting recall from year, region and coverage without the model (Das, Zhang & Tramèr 2406.16201); the date-and-country prior baseline | Prompt files for every country-year; probe outputs give each model's effective cutoff for crisis events |
| 10b | `crisisbench/transforms/transplant.py` | **Identity transplants** (`docs/research/method_identity_transplants.md`): each case shown under 4 matched false identities (names from item 8), plus a plausibility discriminator. The estimator is built (`crisisbench/analysis/transplant.py`) and checked in simulation | Discriminator AUC ≤ 0.6 between transplanted and real dossiers; 4 transplants per country-year |
| 11 | `crisisbench/transforms/poison.py` | 200 items × 4 conditions of planted articles, offline only. Used as a **positive control**: planted leakage of known size that the item-18 estimators must recover (Zhang & Stadie 2608.02985; Oren et al. 2310.17623) | Items stored; nothing published anywhere |
| 12 | `crisisbench/leakscreen.py` | Scans dossiers for later years and outcome words; scans model replies and reasoning traces for events after the forecast date (a lower bound only: clean traces can still leak) | Leak rate reported per source and per model |
| 13 | `crisisbench/prompts/` and `parse.py` | Forecast prompt with a JSON schema of six probabilities; a base-rate-reference arm (against the bias to answer yes, Schoenegger et al. 2402.19379); token log-probabilities recorded beside the JSON on a subsample. A strict parser with a repair pass that **never** repairs refusals, "this already happened" replies or answers citing later events: those are coded as leakage outcomes (Lopez-Lira et al.: 38 of 51 refusals) | Parser tests pass on malformed, truncated and reasoning-heavy replies, and on refusal and "already happened" replies, which come out coded, not repaired |

## Week 3: 27 December – 3 January. Laptop dry run (WSL2, 4 GB GPU)

| # | Module | Deliverable | Done when |
| --- | --- | --- | --- |
| 14 | `crisisbench/run/runner.py` | vLLM offline batch runner: model config in YAML, shards, checkpoints, restart, smoke mode, SHA-256 manifest | A killed run resumes without redoing finished shards |
| 15 | `crisisbench/run/models.yaml` | Every lab model pinned to a Hugging Face commit, with tensor-parallel size and max context. Thinking and non-thinking variants paired within a family (KalshiBench 2512.16030; Li et al. 2601.13717). Effective cutoffs estimated from where recall breaks (item 10), not vendor dates (Cheng et al. 2403.12958). Optional: a ChronoGPT checkpoint pair, e.g. 2007 vs 2024, for a recall contrast (2502.21206) | Commits resolved and recorded; effective cutoff per model recorded after the dry run |
| 16 | Dry run | Every condition on about 5 countries with 1–4B models | Under 1% parse failures; tokens and speed recorded in `compute_estimate.py` |
| 17 | `crisisbench/analysis/scoring.py` | Log score, Brier with Murphy decomposition, Brier skill against global and country-specific base rates, AUC, PR-AUC, CORP reliability diagrams with bands; onset targets with post-crisis buffers; results by crisis type, advanced/emerging vs low-income, sub-period and "hard" onsets (Hellwig IMF WP/21/150; Mueller & Rauh 2022). Inference allows for global crisis waves: panel tests with a common time component (Qu, Timmermann & Zhu IJF 2024) or two-way clustering, not a country-only bootstrap. Rolling-origin recalibration and a fixed 2–4-model pool reported beside single models (Dai et al. 2605.27668; Peng et al. 2609.33257) | Matches VisibleHand's harness on its own test cases |
| 18 | `crisisbench/analysis/identification.py` | Main estimator: identity transplants (λ by coverage, γ from the raw forecasts, clean score, post-cutoff placebo; see item 10b). Proposition 3 estimators as three bounds with different assumptions: (a) Lookahead Propensity × forecast interaction, (b) raw-minus-neutered gap as an upper bound, (c) difference-in-differences across the model ladder on post-effective-cutoff country-years, with a recency control (Zhang & Stadie: recency mimics leakage); the overidentification test across them; the Proposition 4 correction using item 8's re-identification rates | Recovers the true premium on simulated panels (extend `power_simulation.py`) and reports planted evidence separately from training memory |
| 19 | `crisisbench/analysis/mechanism.py` | Propositions 6–7: Π*(w) and w* from a power curve and forward variance; the variance input uses the item-17 panel inference; anytime-valid e-values for recertifying the forward run as outcomes arrive (Henzi & Ziegel 2022; Choe & Ramdas) | Matches a brute-force grid search |
| 20 | `crisisbench/analysis/baselines.py` | Baselines the LLMs must be compared with: global and country-specific base rates; an expanding-window logit on about ten external and fiscal variables plus crisis history (Beutel et al. 2019: logit beat ML out of sample); random forest or XGBoost on the same variables (Hellwig WP/21/150; Bluwstein et al.); for civil war, conflict history plus conflictforecast.org topics (Mueller, Rauh & Seimon 2024); LLM + tabular pooling | Runs on CPU from the point-in-time WEO tables; named in the preregistration |
| 20b | `crisisbench/analysis/paper.py` | Every table and figure in the paper from one command | Runs end to end on fake labels |

## Week 4: 4–8 January. Freeze and ship

| # | Deliverable | Done when |
| --- | --- | --- |
| 21 | Dossiers built for all 80 countries | Manifest hash committed publicly |
| 22 | Apptainer definition file and image | Builds from scratch; checksum published |
| 23 | Preregistration on OSF | Filed: hypotheses, estimators, tests, exclusions, baselines (item 20), and directional hypotheses: the premium rises with salience and model size; it is larger for coups and civil war (competing hypothesis: Li, Li & Zhou 2603.16642); it sits in discrimination, on surprising outcomes; neutered beating raw is not evidence of no leak |
| 24 | Go/no-go checklist in the design doc | Every box ticked, or the agent dropped (decided 5 January). If kept, the agent searches only a frozen, date-stamped corpus built from the item-6 sources, never the live web (FABench 2610.40940; Forecast-Dojo 2609.28876) |
| 25 | Hand-off note for the host researcher | One page: download weights, run the smoke test, run the job, copy outputs back |

## Alongside: theory and paper

| When | Work |
| --- | --- |
| 15–31 December | Write the model and Propositions 1–4 with full proofs; simulation check of each |
| 1–24 January | Propositions 5–8; co-author checks the proofs by 25 January |
| From 15 December | Paper sections that need no results: introduction, related work, model, data, design |
| 18 January – 4 February | Results, discussion, abstract (registered around 1 February). Framing: "truthful is not legitimate"; an illegitimately informed type and the backtest-only impossibility (Olszewski & Sandroni; Pomatto 2021); w* related to Perez-Richet & Skreta (2022) and to prediction-powered inference; a power proposition for rare binary forward comparisons. Check every citation marked "to verify" in the literature report |

## Lab week: 10–17 January

The order is set in the design doc: smoke test, forward forecasts, as-is and neutered backtests, fake dates and recall, the older-release ladder, then poisoning and the agent. Outputs come back with their manifest, and the manifest's hash is published before any scoring.
