# Scoring (backlog item 17)

Code: `crisisbench/analysis/scoring.py`. Tests: `tests/crisisbench/test_scoring.py`.

```
python -m crisisbench.analysis.scoring --runs <runs>/<model> --condition raw --arm plain
```

writes `scores_<condition>_<arm>.json` next to the run: every metric below, overall and by group, for the forecasts as
given and after rolling-origin recalibration.

## Agreement with VisibleHand

ROC-AUC (Mann–Whitney with mid-ranks), average precision, Brier score and the ten-bin Murphy decomposition use
VisibleHand's definitions (`core/calibration/evaluation.py`). On VisibleHand's own test cases (its evaluation rows and
the scores its tests use), and on 20 random sets with many tied scores, the two give the same numbers to 1e-12 (the
decomposition to VisibleHand's 4-decimal rounding). VisibleHand's published validation numbers are not touched.

## What is reported

| | |
| --- | --- |
| Scores | Log score (headline), Brier with reliability, resolution and uncertainty |
| Skill | Brier skill and log-score gain over two reference forecasts, both from earlier years only: the global rate of the type, and the country's own rate shrunk toward it (5 pseudo-years) |
| Ranking | ROC-AUC and PR-AUC. The headline AUC is the mean of the within-type AUCs weighted by onsets, because the pooled AUC partly ranks crisis types by their base rates |
| Calibration | CORP reliability diagram (isotonic regression of outcome on forecast) with 90% consistency bands from outcomes resampled as if the forecasts were calibrated; CORP decomposition for Brier and log score: score = miscalibration − discrimination + uncertainty |
| Targets | Onsets, with a 2-year post-crisis buffer: the two years after an onset of the same type in the same country are dropped (348 cells; 11,835 remain, 181 onsets) |
| Groups | Crisis type; income in 1999 (World Bank thresholds for fiscal 2001: 14 advanced, 50 emerging, 16 low-income); universe group (VisibleHand seed countries vs the pre-registered rule); 2000–07, 2008–15, 2016–25; hard onsets |

**Hard onsets.** An onset with no onset of the same type in the country in the previous ten years, scored against all
non-onsets, from 2010 so the ten years exist: 70 onsets. These are the crises a country's history does not flag
(Mueller & Rauh 2022; Hellwig, IMF WP/21/150).

**Income.** Groups use GNI per capita in 1999, fixed before the panel, so they are not chosen by outcomes. Nigeria
has no 1999 GNI in the World Bank snapshot; GDP per capita from the same snapshot stands in (low income either way).

## The bar to clear

The two references, scored on the real labels with the buffer:

| Reference | AUC within type | Pooled AUC | PR-AUC | Log score | Hard onsets AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global rate of the type, earlier years | 0.42 | 0.63 | 0.022 | −0.0781 | 0.58 |
| Country's own earlier rate, shrunk | 0.63 | 0.70 | 0.045 | −0.0776 | 0.59 |

The country's history ranks onsets within a type somewhat better than chance; the global rate, which varies only
with the year, does not. In log score the two are indistinguishable (gain 0.0005, t = 0.3 by either test below): with
onsets this rare, a forecaster's log-score edge has to come from the evidence, not from history.

## Inference with global waves

Onsets cluster in time (2008–09, 2020, 2022), so country-years are not independent. Comparing forecasters A and B uses
the loss gap per country-year-type, d = loss(B) − loss(A), and reports:

- **two-way clustered** standard errors, by country and by year (Cameron, Gelbach & Miller 2011);
- a **panel Diebold–Mariano** test on the yearly mean of d with Newey–West errors, which is robust to any common
  shock in a year (Qu, Timmermann & Zhu 2024).

In simulation with a common yearly shock to onset rates, both are more than 1.5 times the naive standard error, and
both detect a forecaster that is better. No country-only bootstrap is used.

## Recalibration and pools

**Rolling origin.** For each year, a logistic map of the forecast's log-odds with crisis-type intercepts, fitted on
earlier years only (from the sixth year). The tests check that changing an outcome in year t leaves year t's
recalibrated forecasts unchanged, and that recalibration improves a forecaster that is biased upward.

**Fixed pool.** The mean of 2–4 models' log-odds on the cells all of them forecast. Which models form the pool is
written into the preregistration before results are seen (Dai et al. 2605.27668; Peng et al. 2609.33257); the pool is
reported beside the single models, never chosen after looking.
