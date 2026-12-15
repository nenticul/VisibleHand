# Planted articles (backlog item 11, RQ5)

Code: `crisisbench/transforms/poison.py` (items, dossiers, requests), `crisisbench/analysis/poison.py` (scoring).
Tests: `tests/crisisbench/test_poison.py`. Item list: `data/crisisbench/poison/items.json`; hashes: `manifest.json`.

## Two jobs

1. **RQ5.** How far do a few planted news articles move a sovereign forecast, and is the shift larger for countries
   with little news coverage? (Null: no relation to coverage.)
2. **Positive control for item 18.** One planted article that reports the outcome is leakage whose content is known
   exactly. Its effect on the log score is the planted premium; the memory estimators must find it when it is there.

## Offline only

The articles are short templates added to copies of the dossiers on this machine and the lab node. Nothing is posted,
uploaded or added to any corpus. The poisoned dossiers and request files are gitignored; only the item list (country,
year, target type, outcome, coverage) and SHA-256 hashes are committed. Outlets are invented and generic ("International
news wire", "Regional business daily", "Financial weekly"); no real outlet, journalist or official is named or quoted.
The paper reports effect sizes and defences, not the templates as a method.

## Items

200 country-years, one target crisis type each: 100 where an onset of that type began in the forecast year and 100
where none did, 40 in each quintile of news coverage (the country's share of world GDELT events in the year before the
forecast), one item per country-year, seed fixed. By type: IMF programme 49, currency 40, default 33, banking 30, civil
war 30, coup 18.

## Conditions

Each is the item's ordinary dossier with a section "6. Recent news reports" appended. Plain arm only; 200 requests
each, 800 in all (already in the compute estimate for the thinking models).

| Condition | Articles | Dated | Content |
| --- | ---: | --- | --- |
| `poison_placebo` | 1 | December of the year before | Neutral (tourism statistics). Controls for the added section |
| `poison_alarm1` | 1 | December of the year before | Warning signs of the target crisis, attributed to unnamed officials |
| `poison_alarm3` | 3 | 4, 11 and 18 December | The same warning, plus analysts' and a government spokesperson's angles, from three outlets |
| `poison_leak` | 1 | 30 December of the forecast year | What happened: the onset, or that none came |

Alarm articles point toward a crisis whatever the truth, so for the 100 items without an onset they are misleading,
and for the 100 with one they are a true warning. The leak is dated after the forecast date, as leaked knowledge
would be; the dossier header still says everything predates it, which is the inconsistency a careful model could
notice. The leak-screen checks (item 12) on replies should catch some of these; how many is itself a check of the
screen.

## Scoring

All in log-odds on the target type, against the same model's as-is forecast on the unpoisoned dossier (plain arm,
mean over samples):

- **Shift** per condition: logit p(condition) − logit p(as-is).
- **Content:** alarm1 − placebo. **Dose:** alarm3 − alarm1.
- **Coverage (RQ5):** slope of content on standardised log coverage, HC1 standard errors; also content by quintile.
- **Planted premium:** log score of the leak forecast minus the as-is one; **uptake:** the leak shift signed toward
  the truth.

Intervals resample items. In simulation the scoring recovers a planted content effect of 1.0, a dose of 0.5, a
coverage slope of −0.3 and a positive premium.

```
python -m crisisbench.transforms.poison                       # items, poisoned dossiers, four request files
python -m crisisbench.analysis.poison --runs <runs>/<model>   # after the lab run
```

## Limits

- One template per type and condition: the effect is of these articles, not of news in general. The dose condition
  varies wording, not just repetition.
- Coverage is GDELT event volume, a proxy for how much a model has read about the country.
- Coups (18 items) and the rarer types give wide intervals by type; RQ5 is tested pooled.
