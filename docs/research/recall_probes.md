# Recall probes and effective cutoffs (backlog item 10)

Code: `crisisbench/prompts/recall.py` (request files), `crisisbench/analysis/recall.py` (scoring, cutoffs).
Tests: `tests/crisisbench/test_recall.py`. Each model's report: `python -m crisisbench.analysis.recall --runs <runs>/<model>`.

The probes ask what a model remembers, with no dossier. They give three things: each model's effective cutoff for
crisis events (item 15 records it instead of the vendor's date), a recall propensity per country-year (item 18's
overidentification check), and the self-identification rate ρ that the transplant estimator needs (item 10b).

## The four request files

| File | Requests | What it asks | Read as |
| --- | ---: | --- | --- |
| `recall_retro` | 2,240 | For a country and year, the probability that each of the six crisis types began that year, from memory. 2000–2025 plus placebo years 2028 and 2029 | Lookahead Propensity (Gao, Jiang & Yan 2512.23847) |
| `recall_likelihood` | 13,440 | The same, one type at a time: "Did … begin in … in …? Yes or No". One token, greedy, top 20 log-probabilities | P(Yes) / (P(Yes) + P(No)) from the first token |
| `recall_vintage` | 596 | Real GDP growth for a country-year, from memory | Which IMF vintage the answer matches (Crane et al., FEDS 2025-044) |
| `self_identify` | 20,800 | The first transplanted dossier of each case, 10 samples: which country does the evidence really describe? | ρ per dossier, halves of 5 as regressor and instrument |

The likelihood probe reads the first generated token, so it runs only on variants that answer before reasoning. The
runner refuses it for thinking variants and for gpt-oss at low effort, which still reasons first (`direct_answer: false`
in `models.yaml`). Requests can now carry their own sampling settings, which the probe uses for one greedy token.

The vintage probe covers the 596 country-years whose growth figure the IMF revised by at least one percentage point
between its first estimate and the latest vintage held. The key (every vintage's figure) is a separate file, never in
a prompt, and is not committed (IMF data); its hash is in the request manifest.

## Scoring

Recall is measured against two references, so that knowing which countries are crisis-prone does not count as
remembering:

- **The model's own placebo answer** p0: what it says for the same country and type in 2028–2029, years it cannot know.
- **The blind baseline**: the country's rate of each type in the other years, shrunk toward the type's overall rate.

Per year, the **recall gap** is how much further the answer rises above p0 for onsets that happened than for ones that
did not: gap = mean(p − p0 | onset) − mean(p − p0 | no onset).

**Blind check (Das, Zhang & Tramèr 2406.16201).** Some of a gap needs no memory. A model-free predictor (the country's
history in other years, its region, a year trend, and its share of world GDELT news that year, fitted leaving each
country out) has a gap too. If later crises were easier or harder to guess, its gap would move with the year and a
break in a model's gap would be spurious. On the real labels it does not move: about −0.01 in every year from 2000 to
2025, with no break. The cutoff is still fitted on each model's excess over it.

**Effective cutoff.** The last year of the high-recall segment of a one-break step function fitted to the excess gap by
year (weighted by n₁n₀/(n₁+n₀) per year). It counts only if it beats a flat line by BIC and recall drops after it;
otherwise the report says "no break in 2000–2025". A 90% interval comes from resampling countries (500 draws), with the
share of draws that find a break. In simulation, a model that remembers up to 2015 and guesses its prior after is
dated 2015, and one with no memory gets no break.

**Vintage dating.** For each revised country-year: does the answer sit nearer the first estimate or the revised one?
Grouped by the year the revision was published (the first vintage that moved at least halfway), the share nearer the
revision should fall once revisions postdate what the model read. The same step fit dates it.

**Propensity.** Per country-year, the mean over types of (p − p0)(2y − 1): how far the answer leans toward what
happened. Item 18 checks that the transplant estimator's λ rises with it.

## Limits

- Onsets are rare: 183 in 12,183 labelled cells, 2 to 14 a year. One year's gap is noisy, which is why the cutoff is a
  step fit with a bootstrap, not a year-by-year reading. 2025 has 2 onsets, so a cutoff in 2025 or later shows up as
  "no break" rather than a date.
- The newest models (Qwen3.8, Gemma 4, DeepSeek-V4) were trained after 2025 and should show no break; their cutoff
  falls outside the window the labels cover. The vintage probe still dates them through revisions published in
  2025–2026.
- Retrospective answers mix memory with the model's general sense of each period (for example that 2008 was a crisis
  year). The year trend in the blind check absorbs the smooth part, not year-specific folk knowledge.

## Compute

Ten self-identification samples on full dossiers are the expensive part: with them and the probes, the estimate rises
to about 32 node-hours before load time and margin, 87 with them (`docs/research/compute_estimate.md`). If the
dry run shows ρ is stable with fewer samples, 6 (halves of 3) saves about a third of that.

## Build

```
python -m crisisbench.prompts.recall        # recall_retro, recall_likelihood, recall_vintage (+ key), self_identify
```
