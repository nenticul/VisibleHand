# Baselines (backlog item 20)

Code: `crisisbench/analysis/baselines.py`. Tests: `tests/crisisbench/test_baselines.py`.

```
python -m crisisbench.analysis.baselines
```

fits every baseline and writes `data/crisisbench/baselines/scores.json` (committed) and `forecasts.csv` (ignored:
derived from WEO, WGI and GDELT). It runs on a laptop CPU in about a minute.

## The rule

Each baseline forecasts every country-year-type cell on 1 January of the year, from data public then, and is fitted
on earlier years only (expanding window, refitted every year from 2005). Before 2005 there are too few earlier years,
so those cells get the country reference. Results are reported from 2005. The tests check that changing every
outcome in a year leaves that year's forecasts unchanged.

## The baselines

| Name | What | Source |
| --- | --- | --- |
| global | The type's onset rate over earlier years | `scoring.references` |
| country | The country's earlier rate, shrunk toward the global rate | `scoring.references` |
| logit | Ridge logit, crisis-type intercepts, common slopes on the variables below | Beutel, List & von Schweinitz (2019) |
| boosting | Gradient-boosted trees on the same variables | Hellwig (IMF WP/21/150); Bluwstein et al. (2023) |
| stack | The language model and the logit in log-odds, weights fitted on earlier years | LLM + tabular pooling |

**Variables, as public on 1 January of year t**

- **IMF WEO**, latest vintage: growth in t−1 and the forecast for t, the revision of that forecast since the previous
  spring, inflation in t−1 and t (signed log), and the current account in t−1 and t.
- **WGI**: political stability and the mean of the six dimensions.
- **GDELT**, the 12 months before: the shares of events that are violence, protest and coercion, and log coverage.
- **History, per type**: an onset in t−1, in t−3 to t−2, log years since the last one, onsets of any type in the past
  five years, and the share of countries with an onset of the type in t−1 (a global wave).

About 1% of values are missing. They are set to zero after standardising, with a missing indicator.

**Gaps, stated in the preregistration.**

- **No fiscal variable.** Debt and the fiscal balance appear in the WEO vintage files only from 2023, so none is
  point-in-time for 2000–2022. Using later vintages would leak revisions.
- **WGI is revised.** Its values come from the current release, revised since first publication, as in the dossiers.
- **Civil war uses stand-ins.** Conflict history and GDELT violence stand in for the text topics of Mueller, Rauh &
  Seimon (2024), which are not in the data.
- **Boosting needs scikit-learn** (in `requirements.txt`). Without it, the baseline reports itself unavailable.

## Results, 2005–2025, real labels, 2-year post-crisis buffer

| Baseline | AUC within type | Pooled AUC | PR-AUC | Log score | Hard onsets AUC | Log gain over country (two-way t, panel DM t) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| global | 0.41 | 0.62 | 0.022 | −0.0763 | 0.59 | −0.0007 (−0.3, −0.4) |
| country | 0.63 | 0.70 | 0.048 | −0.0755 | 0.61 | — |
| logit | **0.71** | 0.75 | 0.073 | **−0.0708** | 0.72 | **+0.0047 (2.5, 3.9)** |
| boosting | **0.71** | 0.75 | 0.058 | −0.0719 | **0.75** | +0.0037 (1.8, 2.2) |

AUC by type:

| Type | Logit | Boosting |
| --- | ---: | ---: |
| Default | 0.72 | 0.76 |
| IMF programme | 0.76 | 0.73 |
| Currency | 0.83 | 0.86 |
| Banking | 0.40 | 0.25 |
| Civil war | 0.62 | 0.71 |
| Coup | 0.71 | 0.67 |

Boosting ranks as well as the logit and is slightly worse in log score; the difference is not significant (log gain
of the logit over boosting 0.0011, two-way t = 0.75, panel DM t = 0.72). As in Beutel et al. (2019), the trees do
not beat the logit out of sample.

The logit beats the country's history in log score, by both wave-robust tests; boosting does by the panel test
only. Both do best on hard onsets (0.72 and 0.75 against 0.61): the macro variables flag crises that history does not. Banking crises are the weak spot: no
point-in-time variable here tracks credit booms. Bluwstein et al. find credit growth and the yield curve matter most,
and neither is in the WEO history file.

**The bar for the language models** is therefore the logit, not the base rates (boosting is reported beside it): a
model that beats only the country's history has shown less than a ten-variable regression on public data.
