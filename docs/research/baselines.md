# Baselines (backlog item 20)

Code: `crisisbench/analysis/baselines.py`. Tests: `tests/crisisbench/test_baselines.py`.

```
python -m crisisbench.analysis.baselines
```

fits every baseline and writes `data/crisisbench/baselines/scores.json` (committed) and `forecasts.csv` (ignored:
derived from WEO, WGI and GDELT). It runs on a laptop CPU in about a minute.

## The rule

Each baseline forecasts every country-year-type cell on 1 January of the year, using the archival inputs described below, and is fitted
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

**Variables indexed to 1 January of year t**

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

## Results after the December label review

Use all earlier labels for the two-year buffer, then restrict forecast origins to 2005–2025. Cold starts use a symmetric 0.5 prior before the first observation of each type. The reporting window contains 9,747 cells with 142 onsets. Paired log gains use country history as the reference.

| Model | Within-type AUC | Pooled AUC | Average precision | Log score | Hard AUC | Gain | Two-way t | Panel t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | .411 | .614 | .021 | −.07503 | .595 | −.00054 | −.25 | −.27 |
| Country | .632 | .700 | .040 | −.07449 | .600 | 0 | — | — |
| Logit | .718 | .745 | .070 | −.06981 | .722 | +.00469 | 2.45 | 3.92 |
| Boosting | .690 | .718 | .058 | −.07148 | .727 | +.00301 | 1.57 | 1.67 |

See [type results](ec27/generated/types.tex) and [input sensitivity](ec27/generated/scores.tex). The logit leads boosting by .00168 (paired SE .00182). The gain over country history drops to .00441 after removing revised governance data and .00286 after also removing historical features. Label publication dates remain uncertain even for the refits. All results are retrospective. The application validation code is unchanged.

## Publication delay and stress tests

The optional delay d uses outcomes strictly earlier than t − d for both the country prior and logistic fit. It also shifts the feature history at every training and test origin to end in t − 1 − d. Years since onset is measured relative to that shifted history. With no training observations the prior applies. The default retains d = 0. Dropping WGI and withholding two additional years lowers the gain to .00300 (SE .00184) and the oracle threshold to five. Removing the evaluation buffer in that specification gives .00331 (SE .00185). No delay assumption can recover unobserved vintage histories.

See [refits](ec27/generated/refits.tex) for alternate codings and [selection policies](ec27/generated/rankings.tex) for sensitivity with fixed predictions. Boosting now accepts a history omission to match the control experiment. All additions are isolated to the research pipeline.
