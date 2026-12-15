# Identity transplants: measuring a forecaster's memory instead of trying to hide from it

**December review.** This is the original design. See [identification](identification.md) for updated diagnostics and assumptions. Time-varying country priors can mimic memory. The headline estimator remains an author decision.


Code: `crisisbench/analysis/transplant.py`. Simulation check: `scripts/research/transplant_simulation.py`, with results in `docs/research/transplant_simulation.md`. Tests: `tests/crisisbench/test_transplant.py`.

## The problem

The literature review (`reports/LLM crisis forecasting literature.md`) found that every instrument in the current design is leaky:

- **Anonymising doesn't hide the identity.** Models re-identify anonymised firms 85–100% of the time (Lopez-Lira et al. 2504.14765). Country-years are probably easier still.
- **Fake dates only half work.** Telling a model to ignore later knowledge closes about half the gap (Li et al. 2601.13717).
- **The neutered gap is ambiguous.** "Raw minus neutered" mixes three things: the memory premium, the legitimate signal lost by anonymising, and memory that survives anonymising. Engelberg et al. (2612.05165) can only call it an upper bound. Its sign isn't even known in advance, because signal loss pushes it up and surviving memory pushes it down.

So the current plan stakes the identification on making anonymisation perfect, which the evidence says can't be done.

## The idea

Don't try to stop the model from recognising the case. **Hand it a false identity on purpose, and measure how far that identity's real outcome pulls the forecast.**

1. Take the evidence for country A in year t, and swap every name in it for those of country B: country, leaders, currency, cities and central bank. Do this for several countries B, drawn at random from those that would make the swap plausible.
2. Within one piece of evidence, everything the forecaster could legitimately use is fixed. Only the label changes. So any systematic link between the forecast and **B's actual outcome in year t** can only come from memory, because B's outcome tells you nothing about A's evidence.
3. A regression of the forecast (log-odds) with two sets of fixed effects measures that pull, λ, per unit of belief in the label. The fixed effects are one per piece of evidence and one per label country, which absorbs whatever the name alone legitimately suggests. λ can vary with how well covered a crisis was. This step is **design-based**: the labels are randomised, so no model of the forecaster is assumed.
4. The forecaster may still recognise A from the evidence, overriding the label. A **self-identification probe** measures how often: the same model, shown the same transplanted dossier, is asked which country and year it is. That rate is ρ. The label channel is weighted by 1 − ρ.
5. **Memory through the evidence** (recognising A from its numbers) is the remaining leak. Its strength relative to the name, γ, is identified from the forecasts we already have. The raw forecast is the same evidence under its true name. So raw minus the transplant-based clean forecast contains no legitimate skill at all, only (1 − γρ) × memory. Regressing it on memory and on ρ × memory gives γ. ρ is measured with noise, so the probes are split into two halves, one an instrument for the other.
6. The **clean forecast** for each case is the evidence effect, plus the true country's name effect, minus γρλ(2y − 1). The memory premium is the raw score minus the clean score. As a robustness check it is also reported as a bound over γ in [0, 3].

## Why it is new

- Swapping entities has been used to anonymise text (2505.21128), and conflicts between context and memory have been studied in question answering (Longpre et al., EMNLP 2021; **to verify before citing**). None of the 2025–26 look-ahead papers in the review uses a randomised false label as an **instrument**, regressing the forecast on the label's own outcome to measure memory directly.
- It turns the failure that sinks anonymisation, re-identification, into a measured quantity (ρ) that enters the correction. Proposition 4's re-identification correction becomes something estimated, not assumed.
- It gives the mechanism what it needs: an estimate of the leakage-free score with a standard error, on the backtest, before any forward data exist. See "Links to the mechanism" below.

## Simulation evidence

200 simulated panels per scenario: 80 countries × 26 years, a 6% crisis rate, training cutoff after year 22. The premium is in mean log score; the true premium is about 0.13. Selected rows from `transplant_simulation.md`:

| Scenario | Naive backtest bias | Neutered-gap bias | Transplant bias |
| --- | ---: | ---: | ---: |
| Anonymising keeps 15% of recognition, mild signal loss | −0.127 | −0.008 | −0.002 |
| Keeps 60% of recognition | −0.127 | −0.046 | −0.003 |
| Keeps 90% of recognition (what published tests suggest) | −0.128 | −0.068 | −0.004 |
| Keeps 15%, heavy signal loss | −0.127 | **+0.022** | −0.003 |
| No memory at all | 0.000 | +0.006 | −0.003 |

- **The naive backtest misses the whole premium.**
- **The neutered gap's error depends on how good the anonymising is, and flips sign with signal loss.** With realistic re-identification it misses half the premium.
- **The transplant estimate stays within 0.004 of the truth in every one of these rows.** None of them depends on the anonymising working.
- **When γ ≠ 1 the estimate degrades but stays usable.** It is off by 0.016 when γ = 0.5, by 0.037 when γ = 0 and by −0.035 when γ = 2, against a premium of about 0.13. Assuming γ = 1 would be off by 0.03–0.09 instead. The bound over γ in [0, 3] covers the truth in 100% of panels whenever there is memory. With no memory at all the bound is very narrow and covers 84%, because λ's own error is not yet included.
- **The placebo holds.** λ estimated on years after the cutoff is significant in about 5–9% of panels, close to the nominal 5%. With only 2 labels per case it rises to 14%, so use at least 4.

Limits of this evidence: one crisis type, a stylised forecaster, and memory that moves the log-odds additively. A real model may notice an implausible swap; that is what step 2 of the procedure checks.

## How it runs on the real study

| Step | What | Where in the backlog |
| --- | --- | --- |
| 1 | Name lists per country and year: country, leaders, currency, cities, central bank | Item 8 (already planned; reused) |
| 2 | **Matching and plausibility.** For each case, draw 4 label countries B from the same region and income group with similar IMF risk indicators that year. A discriminator (the same model, and a second one) is asked whether each dossier is consistent with its named country. Transplants must be indistinguishable from real dossiers: AUC ≤ 0.6, otherwise tighten the matching | New item 10b |
| 3 | Self-identification probe: 10 samples per dossier, split into two halves of 5 | Item 10 |
| 4 | Forecasts on 4 transplants per case: 2,080 × 4 = 8,320 extra prompts per model, batched in vLLM | Item 14 |
| 5 | Replies that object to the identity ("this doesn't look like Ghana") are coded, not repaired, and analysed as detection | Item 13 |
| 6 | Estimation, by crisis type and model: λ(coverage), γ, the clean score with country-clustered errors, the bound, and the post-cutoff placebo | Item 18 (becomes the main estimator) |
| 7 | Positive control: planted articles about label country B, with known outcomes, must move λ by the planted amount | Item 11 |
| 8 | Overidentification: λ should rise with the recall propensity from item 10 and with model size, and match the ladder difference-in-differences | Item 18 |

Coverage v comes from the GDELT counts already built: the label country's event volume that year, relative to the world.

## Generator check (15 December 2026)

`crisisbench/transforms/transplant.py` was run on all 2,080 dossiers.

**Result:** 8,320 transplants and about 751,000 replacements:

| Category | Replacements |
| --- | ---: |
| Country names | 473,000 |
| Demonyms | 107,000 |
| People | 59,000 |
| Cities | 53,000 |
| Central banks | 34,000 |
| Currency | 26,000 |

After the fixes listed below, **no transplant has any of the evidence country's listed names left.** The manifest
of hashes is committed; the texts are not, because they quote third-party text.

**Fixes the check forced:**

- **Fictional office holders.** The leaders query also returned fictional office holders: television prime
  ministers and Genji emperors. They had no dates, so they counted as in office from 1900 to 2100. Every office
  holder is now checked to be human, and holders without a start date are dropped
  (`crisisbench/wikidata_people.py`).
- **Missing labels.** About 80 office holders, including Gordon Brown and Fernando de la Rúa, carry only
  Wikidata's multilingual ("mul") label, so the English query returned bare ids. Labels now fall back to "mul"
  and then to the English Wikipedia title.
- **Central bank governors.** The query found none. They now come from each central bank's head office: 58 of
  the 80 countries; the other 22 banks have no such office in Wikidata. For those, speech authors are mapped
  through the BIS archive.
- **Case.** Matching is now case-insensitive for names and places, so "KENYA" in speech headings and "Daniel Arap
  Moi" are caught. Acronyms such as "US" match only as written, so "let us" is untouched.
- **Central bank acronyms.** These were missing and frequent: BSP 250 times in Philippine dossiers, SNB 241 in
  Swiss ones, then RBI and others. They now map to B's acronym.
- **The Fed.** It is world context in every dossier and is left alone, except in US dossiers.
- **People who took office after the date.** A later office holder can be mentioned before taking office, as a
  deputy governor or a minister. Their full name becomes a neutral phrase, never B's later leader.

**What it does not catch: geography.** The Wikipedia lead paragraphs locate the country. For example, a
Philippines dossier labelled Bangladesh still places "Bangladesh" in Southeast Asia, south of Taiwan across the
Luzon Strait. So recognition through the text will be well above what names alone allow. This is what the
self-identification probe (step 3) measures and λ absorbs. The plausibility discriminator (step 2) will show how
much it matters. If it fails the AUC ≤ 0.6 bar, two options:

- trim the Wikipedia section to the lead's non-geographic sentences;
- draw labels from geographic neighbours only.

## Links to the mechanism

- **Certification uses the lower end.** Certify a forecaster when the lower confidence limit of its *clean* backtest score beats the baseline. Anonymising that destroys legitimate signal only lowers the clean score, so this rule can't be fooled by signal loss.
- **The forecaster can't game the audit.** The transplants are audits it cannot tell apart from real cases, which step 2 checks. A model that learned to ignore names would set λ = 0, but it would still be caught through ρ and γ on the evidence channel.
- **It changes w\*.** Today w\* has to put weight on forward data because the backtest's bias is unknown. With the bias estimated with a standard error, the backtest's remaining risk is only that error, so w\* can shift towards the backtest. How many forward country-years each transplant replaces is a concrete quantity for Propositions 6–7, and the simulation code can compute it.

## Risks

- **Implausible swaps.** If the model notices, it may discount the label. ρ partly captures this, and step 2 tests it directly.
- **Memory may not act additively on the log-odds.** The coverage basis is flexible: a constant, coverage and log coverage. A placebo on unrelated labels and the positive control test the form.
- **The name carries legitimate priors** (Argentina's history of defaults, for instance). These are absorbed by the label-country fixed effects and added back for the true country.
- **Global crisis waves.** Labels use the same year as the evidence, so the global context is consistent. Identification comes only from differences between label countries within that year.
- **Compute.** Five times the forecast prompts for the transplant condition, plus the probes. This is within the lab-week budget if the transplant condition replaces the second neutered arm. To check in the dry run (item 16).
