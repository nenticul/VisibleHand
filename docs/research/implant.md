# Randomized memory implants

**Why.** The paper's theory prices an audit with three objects: the honest offsets B (what masking costs a forecaster with no memory), the channel responses V (how much of a memory gain each intervention removes) and the gain x. Its audit model is that the mean audit gap is b + x v. The tabular controlled experiment imposes these by construction. The language-model designs (twins, masked dossiers, transplants, the ladder) estimate premiums, but they never observe a known dose of memory through a known channel. So they cannot check the audit model, and the channel-response sets they suggest rest on recognition assumptions (proof check, question 7). The randomized assignment supplies arm contrasts with which to assess these assumptions.

**Primary test.** The preregistration's single primary comparison comes from this experiment: in the calibration family, the name channel at dose 8, the outcome-minus-placebo difference in `neutered`, after subtracting the original model's score on each cell. The training documents contain no figures. A surviving gap is consistent with exact recognition, broader patterns learned across cases or chance imbalance. Two-sided test of zero at 5%, gated on the implant's own gain (`crisisbench.analysis.implant.primary`). The held-out family is a replication.

**Design.** Code: `crisisbench/implant/` and `crisisbench/analysis/implant.py`. Configuration: `crisisbench/implant/implant.yaml`.

- **Frame.** Country-years from 2005 to 2025 with at least one labelled crisis type: 1,680 cells.
- **Randomization.** Within each year, half the countries go to the outcome arm and half to the placebo arm, ordered by a seeded hash (seed 27). The assignment is fixed in `data/crisisbench/implant/assignment.json`, SHA-256 `22b27c1a…`, before any training.
- **Documents.** Outcome documents state which crisis types began that year, from the reviewed labels. Placebo documents use the same key with two fixed sentences about statistical reporting. These are unverified filler. Length and content can differ by arm.
- **Channels.**
  - *name*: the text names the country and the calendar year.
  - *figures*: the text names neither and is keyed to the exact WEO figures for the two previous years, as printed in that year's dossier. The three-value minimum leaves 1,664 eligible keys out of 1,680. Score the full assignment frame, interpreting the contrast as assignment to the channel.
  - *both*: the union of the two.
  - *salient*: the name channel, but only for the 125 country-years in which a crisis began, retaining the original assignment (62 outcome). This is memory concentrated where it matters most, the targeting route of proof-check question 7.
- **Doses.** 1 and 8 copies per available key (four templates repeated twice at dose 8), so eight corpora per family. The largest has 26,752 documents and about 2.2 million tokens.
- **Families.** `qwen3.8-27b-nothink` is the calibration family. `olmo-3.1-32b-instruct` is held out: it is never used to choose a contrast, and it is the transfer check.
- **Adapters.** LoRA with rank 16, alpha 32, on attention and MLP projections, 2 epochs at learning rate 2e-4 and at most 256 tokens per document. LoRA is implemented directly in torch (`crisisbench/implant/train.py`) and saved in PEFT format, with the image dependencies checked before launch. Each adapter has a manifest of file hashes, its corpus hash and its base revision.
- **Evaluation.** The main run's three masking conditions, plain arm, one sample, for every adapter. `crisisbench/implant/run.py` checks every adapter file against its manifest before serving, and the adapter hash enters each run's identity.

**Interventions.** Consecutive conditions form two interventions:
1. `raw_nowiki` → `tables_named` jitters the exact figures (about 10%) and drops prose, keeping the name;
2. `tables_named` → `neutered` removes the name and calendar years from identical jittered tables.

By design, intervention 1 misses the name channel and intervention 2 misses the figures channel. Whether the models behave this way is measured, not assumed.

**Estimands.** For adapter a and intervention j, let s_c(k) be the adapter's clipped log score on cell k in condition c, r_c(k) the score of the same family without an adapter, and d_j(k) = s_before(k) − s_after(k). Write D_c = mean outcome (s_c − r_c) − mean placebo (s_c − r_c). Then:
- x = D in `raw_nowiki`, and the surviving gain is D in `neutered`;
- b_j = mean placebo d_j, the adapter's own offset;
- v_j = (D_before − D_after) / x.

The subtraction removes the difficulty both models share, which otherwise dominates the noise. The original model never saw the assignment, so the target is unchanged. It helps while the adapter's forecasts still resemble the original's. If training made them unrelated, the simulation shows little gain and a small loss ([audit](ec27/sonic_audit.md#revision-of-the-primary-17-december)). The contrast without the subtraction is reported beside it.

Each contrast uses labelled cells with valid plain forecasts from both models across all three formats. Assignment balances pretraining exposure in expectation. Each adapter is trained on both arms, so spillovers and differences in baseline difficulty can affect the realized comparison. The placebo offset is a proxy for honest information loss. Resampling countries and years holds training fixed. The resulting intervals are approximate.

**Checks.** Each is reported with the preregistered resampling: 1,999 country-and-year draws, seed 18, with every quantity recomputed on the same draws.
- **Dose:** v at dose 8 minus v at dose 1. The audit model requires v to be independent of x.
- **Targeting:** v for *salient* minus v for *name*, at dose 8 and on onset country-years. A large shift means where memory is placed changes what an intervention removes.
- **Design:** v for each channel at dose 8, against its designed vertex: (0, 1) for name, (1, 0) for figures.
- **Mixture:** the distance of v for *both* from the segment between the two channels. The theory's V is convex.
- **Transfer:** the padding needed to cover the held-out family's honest offsets and responses with the calibration family's sets (`portfolio.distance`).

**Price.** The six calibration offsets (name, figures, both at doses 1 and 8) and two dose-8 responses (name, figures) go into Theorem 4's programs (`portfolio.design`), with M = 0.05, α = 0.05 and P/β = 0.01 as in the paper. They are priced for each single intervention and for both. Either failed channel gate withholds all three menus. Otherwise report the 5th percentile across valid draws with at least 95% support. A plug-in price turns a response of 0.003 on a channel the intervention cannot see into a small positive weight with an enormous width. The honest set here is narrow: placebo arms of one family's adapters vary only by sampling and fine-tuning, not as genuinely different honest forecasters do. So R is understated and every price is an **upper bound** on what a buyer could give. The held-out family's padding is the only check on this. Synthetic recovery is checked in `tests/crisisbench/test_implant.py`.

**What would weaken the paper's reading.** Any of these is reported as found, and any one of them changes the paper's reading:
- the dose shifts are large: the audit model is wrong for memory implanted this way;
- the targeting shift is large: a recognition-based response set such as the production diagnostic's can be evaded by placement;
- the mixture falls off the segment: V is not convex;
- the held-out family needs large padding: calibration does not transfer;
- the gain x at dose 8 is not positive: the implant failed, and nothing is priced.

**Compute.** About 10 million training tokens per family, and about 72 million prompt tokens of evaluation per family (8 adapters × 3 conditions × 2,080 prompts of 1,200–2,000 tokens). Roughly 8–12 GPU-hours on H100-class hardware for both families. The original models' runs on the same conditions, which every contrast subtracts, already come from the main run.

**Safety.** Offline only. The documents are true historical statements built from our own labels and public IMF figures. Corpora quote IMF figures and stay out of git (`data/crisisbench/implant/corpus/`), as do the adapters. Only the assignment and manifests are committed. Nothing trained here is published.
