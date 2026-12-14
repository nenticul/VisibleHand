# Fixing VisibleHand's validation

Plan, 14 December 2026. Nothing here has been changed yet: every phase changes numbers VisibleHand
publishes, so each one waits for a go-ahead.

## What is wrong (checked today)

| # | Problem | Where it shows | Checked how |
| --- | --- | --- | --- |
| 1 | **The fallback score is computed from the label.** `_heuristic_score` gives crises 60 + a type boost ± 10 and stable controls 40 ± 10, so the two never overlap much. Any number that uses it measures the label, not the model. | `/methodology` (ROC-AUC), `/calibration/roc`, the weight optimiser | `run_backtest()` returns AUC 1.0, Brier 0.071 on 99 entries |
| 2 | **Live and label-derived scores are mixed.** `run_evaluation(db_scores=...)` fills every event the database cannot score with the heuristic. | `/calibration/evaluation`, `/validation` "all events" | On the local database 13 of 99 are live; the mixed AUC is 0.987 |
| 3 | **The "no-skill" crisis-type baseline leaks the label.** Only controls have type `none`. | `/calibration/baselines`, `/validation` | AUC 1.0 [1.0, 1.0] |
| 4 | **Repeated country-years.** 79 crisis entries are 67 country-years; Turkey 2001 and Ukraine 2014 count three times. | Every metric | 10 country-years repeated |
| 5 | **Case-control design.** 20 hand-picked controls, mostly rich countries in calm years, against crises mostly in emerging markets. A score that only knew "rich or poor" would do well. | Every metric | Controls: DE, AU, KR, CA, US, GB, JP, PL, … |
| 6 | **Look-ahead in the "point-in-time" panel.** It keeps any figure for year T−1 on 1 January of year T, before most are published, and the IMF ingest stores today's revised values. | The honest live figure (AUC ≈ 0.79) | `panel.py` `_before`; `core/ingestion/imf.py` upsert |
| 7 | **The weight optimiser ignores the weights.** Its objective scores the heuristic, which does not depend on them, so every trial gets the same AUC. | Weights described as Bayesian-optimised | `optimizer.py` objective |
| 8 | **The hazard model's AUC is in-sample.** | `/calibration/hazard-model` | `hazard_model.py` fits and scores on the same rows |

The production figure (AUC ≈ 0.79 on about 48 events) can't be checked from here: the local database is a small
development copy. On it the live-only result is 13 rows (11 crises, 2 controls), AUC 0.55 [0.36, 0.73].

## What the research branch already gives us

- **Labels:** `data/crisisbench/labels.csv` covers 80 countries × 2000–2025 × 6 crisis types (12,480 rows) from
  published sources, with onsets separated from continuation years and an audit trail. It includes all 44
  VisibleHand countries. 14 countries in the old list are outside it (Zambia, Mali, Portugal, Ireland, Iceland …).
- **As-published IMF figures:** `crisisbench/vintages/weo.py` gives growth, inflation, debt, current account and
  unemployment as each WEO edition printed them. Together these are 58% of the economic sub-score's weight.
- **Governance as published:** `crisisbench/sources/wgi.py`.
- **News counts from 1999:** GDELT country-month event counts (`crisisbench/sources/gdelt.py`).
- **Central bank speeches as dated:** `crisisbench/sources/bis_speeches.py`, which VisibleHand's own NLP scorer can read.

## The fix, in phases

### Phase 0: stop publishing numbers that measure the label (about half a day)

**Done 14 December 2026.** The stand-in score is deleted. `/calibration/roc`, `/calibration/evaluation`,
`/calibration/summary`, `/validation`, `/methodology` and the Data Studio now report point-in-time scores only, or
"not enough data". Each country-year is scored once (87 rows: 67 crises, 20 controls). The type-prior baseline is
gone. The optimiser returns the hand-set weights with a note. The README states that the 0.79 figure counted
country-years more than once and will be restated after the next production run. On the local database only 10
country-years can be scored, so it reports no AUC. Tests: 242 pass.

- Never use `_heuristic_score` in a reported metric. Keep it only for the offline demo, labelled "illustration,
  not a result". Change `/methodology`, `/calibration/roc` and `run_evaluation` to report live scores only, with n.
- Remove the crisis-type prior baseline.
- Score each country-year once (any crisis = 1).
- Turn off the weight optimiser and drop "Bayesian-optimised" from the docs until phase 4.
- Label the hazard model's AUC as in-sample.

After phase 0 the only published figure is the live one, with its real n and interval.

### Phase 1: a proper evaluation set (about a day)

- New `core/calibration/panel_labels.py` reads the crisis labels from `labels.csv`.
- The target is "any crisis onset in year T", forecast on 1 January of year T. It is also reported per type.
- Every country-year counts, not hand-picked controls: 44 countries × 26 years = 1,144 rows (2,080 with all 80).
- Years inside an ongoing crisis are dropped, not counted as calm, the same rule the benchmark uses.
- Tests check the row count, that there are no duplicates, and that ongoing years are excluded.

### Phase 2: rebuild VisibleHand's score as it would have been (2–3 days)

- New `core/calibration/pit_features.py` builds the `indicators` input to `compute_composite` for (country, 1 January T).
- The five WEO metrics come from the edition public on that date, so publication lags and revisions are handled.
- The other five economic metrics (reserves, NPLs, credit gap, tax, remittances) exist only as today's revised
  series. Each is either lagged by its documented publication delay and flagged as revised, or left out. I'd
  report both versions.
- Governance comes from the WGI release public on that date.
- Political and NLP sub-scores come in a second step:
  - political from GDELT counts mapped onto the event types `political.py` expects;
  - NLP from the dated BIS speeches run through the existing scorer.
  Until then the result is labelled "economic + governance", with the weights renormalised.
- The same `assert_no_future` ledger the benchmark uses guards every input.

### Phase 3: the evaluation itself (about a day)

- Metrics: AUC, average precision, Brier and log score on one row per country-year.
- Intervals: bootstrap that resamples whole countries, since one country's years are not independent.
- Calibration: composite → probability by a walk-forward logistic fit, using earlier years only.
- Baselines to beat, all walk-forward:
  1. the base rate;
  2. the country's own past crisis rate, which the literature review found is the hard one to beat;
  3. a small logistic model on the five WEO figures.
  VisibleHand only claims skill where it beats 2 and 3 with the interval excluding no difference
  (`paired_bootstrap_compare` already exists).
- Report by crisis type and for the 44 original countries vs the 36 added ones.

### Phase 4: weights and hazard model (about a day)

- Fit the four sub-score weights, or replace the optimiser with the hazard model, on years before a split
  (2000–2014). Report out of sample on 2015–2025 only.
- Keep the old default weights as a comparison row.

### Phase 5: publish (half a day)

- Update `/validation`, `/methodology` and the README's "Current honest figures".
- Add a dated results file, `docs/validation/2027-01.json`, with the label and data hashes so the number can be reproduced.
- Add a changelog note explaining why the published AUC changed.

## What to expect

The new number will probably be lower than 0.79, likely around 0.6–0.75 for "any crisis", with currency and
default crises better than coups and civil wars. Against the case-control design it will look worse; against
anything a reviewer would accept it will look better, because it is checkable. Beating the country's own base
rate would be a real and publishable result. Failing to beat it is also worth knowing before the paper relies
on VisibleHand as a baseline.

## How this feeds the paper

VisibleHand's point-in-time composite becomes one of the classical baselines in backlog item 20
(`analysis/baselines.py`). It uses the same labels, the same forecast dates and the same no-future ledger. So
phases 1–3 are shared work, not a detour.

## Decisions for you

1. Which countries are published: the 44 VisibleHand covers, or all 80? I'd suggest the 44 headline, 80 in the appendix.
2. For the five revised-only economic metrics: lag them, or leave them out? I'd suggest reporting both.
3. Do phase 0 now, separately, since it only removes wrong numbers? Or wait and change everything at once
   when phase 3 has a replacement figure?
