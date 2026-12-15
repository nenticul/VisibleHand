# Neutered dossiers and fake dates (backlog items 8 and 9)

Code: `crisisbench/transforms/neuter.py`, `crisisbench/transforms/fakedate.py`, `crisisbench/prompts/identify.py`,
`crisisbench/world.py`. Tests: `tests/crisisbench/test_neuter_fakedate.py`. Report: `data/crisisbench/neutered/report.json`.

## Result first

Masking names is not enough. A simple adversary still named the country of a fully masked dossier 92% of the time
(chance 1.3%), almost all of it through Wikipedia. Each country's article changes little from year to year and
describes the country itself: its borders, mountains, peoples and history. No masking or paraphrase removes that
without removing the content. So the neutered conditions leave Wikipedia out, and each has a comparison condition with
the same evidence and the real identity:

| Condition | Evidence | Identity | Country named by the adversary | Year within ±2 | Compare with |
| --- | --- | --- | ---: | ---: | --- |
| `neutered` (main) | The three tables, jittered | Masked; years relative to [Y] | 4.3% | 24% | `tables_named`: the same jittered tables, real name and years |
| `neutered_speeches` | Tables plus masked central bank speeches | Masked | 26% | 29% | `raw_nowiki`: the ordinary dossier without Wikipedia |
| chance | | | 1.3% | 18% | |

The tables are close to chance. The speeches are not: a governor's recurring phrasing identifies the bank, and masking
another 2,099 country-specific and 2,830 period-specific words lowered the rate only from 27.5% to 26.3%. Their
per-dossier re-identification rates go to the Proposition 4 correction instead. In both versions the year is placed
within two about a quarter of the time (exact year 11–12%, chance 3.8%), from the data's own vintage structure: WGI was
biennial before 2002, GDELT and speeches thin out in early years, and WEO fiscal rows appear only from 2024. That is
reported, not masked, because removing it would remove the data.

The contrast `tables_named` − `neutered` is the cleanest estimate the design has of what the name and the calendar add
to a forecast: the numbers are identical, byte for byte.

## Steps

| Step | What changes | Example |
| --- | --- | --- |
| 0 | Wikipedia section left out (body replaced by one line) | |
| 1 | Table values jittered: WEO ×(1 + N(0, 0.10)) + N(0, 0.3); WGI + N(0, 0.10); GDELT ×(1 + N(0, 0.10)). Header rows untouched | growth 2.6 → 2.3 |
| 2 | Every four-digit year 1800–2049 written relative to the forecast year, also when glued to words | 2009 in a 2012 dossier → [Y-3]; FY2005-06 → FY[Y-7]-06; the 1990s → the [Y-22]s |
| 3 | Numbers in the speeches scaled by exp(N(0, 0.15)), two significant figures for large ones; days of the month and counts under 10 kept; a jittered count never lands on a year | 41 million → 47 million |
| 4 | The country's names, demonyms, capital, six largest cities, central bank and its acronym, currencies past and present, every leader and governor it has had, and each speech's author | [country], [national], [capital], [city], [central-bank], [currency], [politician], [governor] |
| 5 | Every other country (200 entries, including former states and territories), its demonyms and capitals; region words, seas and blocs | [foreign-country], [foreign], [foreign-city], [region] |
| 6 | Corpus rounds: words of which at least 90%, 70%, 50%, then 35% of occurrences are in one country's dossiers, or in three consecutive years | [local-term], [period-term] |
| 7 | For `neutered`: only the header and the three tables are kept | |

Steps 4 and 5 are one pass, longest term first, so "North America" is a region before "America" is the country. The
US dollar and the Federal Reserve stay as world context, except in US dossiers. The prompt says "Today is 1 January [Y]"
and asks about year [Y]. All four conditions have the plain arm only: the base-rate arm names calendar years.

**The adversary.** A cosine-similarity classifier on TF-IDF word vectors, run on a laptop. For country it compares each
dossier with every country's dossiers from the other years; for year, with every year's dossiers from the other
countries. It stands in for a model that has read about each country. The lab run repeats the check with the
forecasting models themselves (`identify_neutered`, `identify_neutered_speeches`): those per-dossier rates are the ones
the Proposition 4 correction uses.

**Numbers.** A reader holding the WGI tables could still match the jittered latest-year values to the right country
81% of the time. A model cannot do that from memory with any precision, and noise large enough to stop it would destroy
the evidence, so it is reported, not targeted.

## Fake dates (item 9)

The same dossier with the stated date moved two years: `fakedate_p2` and `fakedate_m2`, 2,080 requests each, plain arm
only (the base-rate arm's rates would include the outcome years when the date moves forward). The dossier is unchanged
byte for byte; only "Today is …" and the forecast year in the question move. The analysis regresses forecasts on the
outcomes of the true year and of the stated year, +2 and −2 separately: a dossier dated before its own evidence is
visibly inconsistent, one dated after it is not.

**Can the model tell the year anyway?** `identify_year` shows each dossier with the country named and every year
written relative to [Y], and asks for [Y]. No calendar year is left in any of these prompts. If models place most
dossiers within a year or two, a fake date is detectable from the evidence, and the fake-date contrast mixes detection
with recall. Runs in the dry run.

## Request files (all 2,080 requests, built and hashed)

```
python -m crisisbench.transforms.neuter                 # neutered.jsonl, neutered_speeches.jsonl, report, manifest
python -m crisisbench.run.requests --condition neutered --dossiers data/crisisbench/neutered/neutered.jsonl
python -m crisisbench.run.requests --condition neutered_speeches --dossiers data/crisisbench/neutered/neutered_speeches.jsonl
python -m crisisbench.run.requests --condition tables_named
python -m crisisbench.run.requests --condition raw_nowiki
python -m crisisbench.transforms.fakedate               # fakedate_p2, fakedate_m2
python -m crisisbench.prompts.identify                  # identify_year, identify_neutered, identify_neutered_speeches
```

The raw request file is unchanged by this work (same SHA-256, 3,920 requests). The neutered texts and request files are
gitignored (they quote third-party text); their manifests and the adversary report are committed. Compute:
`docs/research/compute_estimate.md` now includes these conditions (about 21 node-hours before margins).

## Limits

- The CPU adversary is weaker than a model in one way (no world knowledge) and stronger in another (it has seen the
  same country's other dossiers). The model-based check in the dry run decides.
- Two-digit years ("'98") and spelled-out years are not masked; the leak screen's word lists (item 12) cover
  named events.
- The optional entity-swapping arm (2505.21128) is the identity transplant condition (item 10b).
