# Identification of the memory premium (backlog item 18)

Code: `crisisbench/analysis/identification.py`. Tests: `tests/crisisbench/test_identification.py`. Simulation:
`scripts/research/identification_simulation.py`, results in `identification_simulation.md`.

```
python -m crisisbench.analysis.identification --runs <runs> --model qwen3.8-27b-nothink --cutoff 2024 \
    --ladder qwen1.5-72b=2023 qwen2-72b=2023 qwen2.5-72b=2024 qwen3-32b-nothink=2024 qwen3.6-27b-nothink=2025
```

writes `<runs>/<model>/identification.json`. Cutoffs are the effective cutoffs from the recall probes (item 10), the
last year a model remembers; store them in a separate analysis file after the recall run to preserve the frozen configuration. The cutoffs above are placeholders.

## The quantity

The premium Π of a model is how much its backtest log score gains from remembering outcomes: the mean over
pre-cutoff country-year-type cells of log score(raw forecast) − log score(the same forecast without memory), in
natural-log units. Proposition 2: no function of forecasts and outcomes separates this from skill. So every estimator
uses an intervention, and each rests on a different assumption.

## The estimators

| | Intervention | Gives | Assumption |
| --- | --- | --- | --- |
| **Transplants** | Same evidence under other countries' names (item 10b) | Point: λ(v) by coverage, γ from the raw forecasts, raw minus clean | Residual label variation excludes legitimate time-varying priors and the coverage model is correct |
| (a) Recall propensity | Date-only recall probes (item 10) | Diagnostic | Given the type, recall propensity is unrelated to legitimate skill; measured with noise, so attenuated |
| (b) Neutering | Names and dates masked (item 8) | Upper bound E D / (1 − r); point across the cutoff | Information loss L ≥ 0; the same before and after the cutoff (for the point); re-identification unrelated to memory strength, given coverage (Proposition 4) |
| (c) Model ladder | Older releases with earlier cutoffs (item 15) | Point per remembered cell | A common premium per remembered cell across the ladder; recency advantages are smooth in year |

**Transplants.** A two-way fixed-effects regression of transplanted forecasts on (1 − ρ)(2y_label − 1) × [1, v, log v]
gives λ(v). ρ is the model's own self-identification rate. γ comes from the raw forecasts, instrumenting one half of
the self-identification probes with the other. The clean forecast removes memory through both the name and the
recognised evidence. **Placebo:** λ refitted on years after the cutoff must be zero.

**Two corrections found by the simulation.**

- **λ is fitted on pre-cutoff rows only.** Memory exists only up to the cutoff. Fitting λ on all years treats
  post-cutoff transplants as remembered, so the evidence effects absorb the gap (1.2 log-odds in one test world) and
  bias γ and the clean forecast. The post-cutoff rows now serve only the placebo.
- **Forecasts at a floor are censored.** The prompt accepts any probability, so replies pile up at 0, 0.001 or 0.01.
  At the floor the log-odds are censored, not exact. Treated as exact, they pull γ̂ toward 1, more so the stronger
  the memory: with strong memory and γ = 2, γ̂ was 1.53 and the premium 0.133 against a true 0.195. Without the
  floor, the same world gives γ̂ = 2.02 and 0.201. The λ fit and the γ regression are therefore censored regressions
  (Tobit, by EM): forecasts at a model's floor, wherever at least 2% of them sit, are replaced by their expected
  log-odds below it under the current fit. The plain fit is reported beside it.

**What remains.** Fixed effects with four transplants per evidence unit, censoring and a noisy recognition instrument can distort γ. The simulation does not isolate a unique cause. The range over γ is conditional on the fitted model and omits first-stage uncertainty. Its widened range includes zero in eight of ten null panels. Do not feed the conditional standard error into a real certification rule. A no-memory effect is compatible with a positive masking gap.

**Recommendation for Anes, pending.** Lead with the ladder for a pooled contrast between staggered cutoffs if the cutoff indicator has independent variation after trends. Its estimate relies on parallel changes in legitimate skill after adjusting for recency. A particular release's premium over its whole training period is a different target. Report transplants and their γ sensitivity alongside, including disagreements. When cutoffs coincide or cannot be measured, report nonidentification. Keep the paired table contrast as a directly measured effect. Attenuation of a regression coefficient alone does not prove a lower bound for a nonlinear score.

**(a) Recall propensity.** Over pre-cutoff cells, the raw log-odds are regressed on type effects, s = 2y − 1, and s ×
propensity. The coefficient μ is the lean that tracks recall, and each cell's premium is ls(z) − ls(z − μ s L). A
variant adds s × log coverage as a control, so only memory beyond what coverage predicts identifies μ. It is far
lower (0.02 against a true 0.12 in the simulation) and is reported, not used.

**(b) Neutering.** D = log score(tables_named) − log score(neutered) = (1 − r)Π + L. The re-identification rate r comes from
the identify_neutered probe, averaged within coverage terciles of pre-cutoff cells (Proposition 4's "given
salience"). D is reported raw, divided by (1 − r̄) as an upper bound, and net of the post-cutoff gap (where D = L within each pre-defined coverage stratum) as
the point of Proposition 3(a). A declared information-loss ceiling (`--ceiling`) adds a lower bound (Proposition 3c).

**(c) Ladder.** Cell log scores of all rungs' raw forecasts, stacked. Cell fixed effects absorb what each cell lets any
model forecast; model fixed effects absorb skill; model-specific year trends absorb legitimate recency advantages
(Zhang & Stadie: recency mimics leakage). The remembered indicator (year ≤ the rung's cutoff) varies within a cell
only for years after some rung's cutoff, and those cells identify the premium. Only years from six before the oldest
cutoff are used.

## Inference and the overidentification tests

Countries and years are resampled independently (pigeonhole bootstrap; Owen 2007, Menzel 2021), so a common shock in
a crisis year is allowed for. Each comparison uses the same resampling weights, which gives their covariance. Tests:

- **Equality** where two estimators target the same premium: transplant vs neutering across the cutoff, transplant
  vs ladder, neutering vs ladder. A rejection is interpretable as a specification check only under common targets.
- **One-sided bound checks**: the neutering upper bound is not below the transplant estimate, and the conjectured recall lower
  bound is not above it (reject at z < −1.645).

The transplant fit (λ, γ) is held fixed across draws, as in `transplant.premium_bounds`, so the transplant standard
error leaves out λ's own estimation error. The gamma bound over [0, 3] is reported beside it.

## Checks

The five-scenario [simulation](identification_simulation.md) completed before the review changes. It used ten panels per scenario and 30 bootstrap draws per panel, seed 18. Results below describe that snapshot. The current estimator uses pre-cutoff censor limits, matches the named tables, and estimates post-cutoff information loss within coverage strata. The simulator makes its raw and named signals identical. Repeat at higher precision before making inferential claims.

| Scenario | True premium | Transplant bias | Interval coverage | Ladder bias vs own target | Transplant vs masking rejects |
|---|---:|---:|---:|---:|---:|
| Baseline | .1215 | +.0234 | 70% | −.0011 | 90% |
| γ = 2 | .1267 | −.0064 | 100% | −.0008 | 10% |
| γ = 0 | .1272 | +.0812 | 0% | +.0030 | 100% |
| Strong memory | .1729 | +.0291 | 90% | −.0005 | 90% |
| No memory | 0 | −.0014 | 90% | +.0014 | 0% |

Ladder intervals include the simulation's window target in all 50 panels. That target averages rung-specific remembered windows. Under heterogeneity the regression weights need not recover this simple mean. Transplant sensitivity endpoints averaged .036 and .571 at baseline. The stress-test masking upper estimate was .158 against .173, and the null estimate was +.0205. Recall estimates ranged from .026 to .055 with memory. Disagreement can reveal misspecification, differential populations or different channels. With ten panels, each miss changes the coverage estimate by ten percentage points.

**The planted premium (item 11).** The backlog asks for recovery of item 11's planted premium on real outputs. The
transplant estimator cannot do this by design: a planted article is evidence, and transplants keep evidence fixed
and count only pulls toward the label country's outcome as memory. The design can therefore attribute planted leakage to the evidence channel. Item 11 stays the positive control for the leak screen (item 12) and for the poisoning dose-response
(`analysis/poison.py`). On real outputs the identification checks are the post-cutoff placebo and the
overidentification tests.

## What remains

**Recommendation for Anes.** Lead with the pooled Qwen ladder contrast only if distinct recall breaks and overlapping cases leave meaningful variation after controls. The simulation favors it for that target. Its weakness is that changing scale, architecture and training mix may generate other release-specific discontinuities. It cannot certify any one model over the whole panel. If support fails, report that failure and keep the paper’s theory and ranking result separate from the exploratory model evidence.

Transplants address the model-specific question more directly. Report them second with the placebo, recognition exclusions, censoring sensitivity and disagreement tests. The γ sensitivity range covered only 8 of 10 no-memory panels in the archived pilot. A value pulled toward one could explain part of the upward bias. This is a hypothesis, not a diagnosis. Recall need not be a lower bound when skill also drives recall. A masking upper bound requires nonnegative information loss and a valid recognition adjustment.

Archive the pilot before a higher-precision rerun of the revised estimator. Add data-generating processes with legitimate time-varying priors, heterogeneous memory and estimated breaks. Refit the first stage within draws or explicitly condition on it. Check empirical size, support and power. Only compare designs formally on a harmonized target.

## Second review of the proposed ladder

The earlier pilot supplied the true cutoff. It cannot validate learning the date from sparse recall data. The [new exercise](ec27/ladder.tex) uses the historical year counts and synthetic noise. The prior step search restricted the candidate dates before selection. That can relocate a genuine 2024 step to 2022. The revised method selects the unrestricted step first and reports an unsupported edge separately. The registered rule requires two supported years on both sides, with three as a sensitivity: under three, a 2023 break can never be dated, and the ladder releases date from 2024 on. A one-sided Gaussian scan probability adjusts for eligible split dates. It is a sensitivity under a working variance model, not an empirical size guarantee for annual crisis waves.

For matched complete forecasts the pooled fit now checks its coefficient against the exact collapsed release-year regression in analysis/ladder.py. The release-year weights are returned in weight_diagnostics alongside the share of signed exposure assigned negative weight, the absolute score weight sum, and a paired estimate. The paired comparison fits relative linear trends only on at least three mutually clean years. It estimates a different average over discordant pair-cases and is more sensitive to nonlinear trends. See [the weight table](ec27/generated/weights.tex).

The resample_breaks function accepts mappings from release name to matched log scores and to recall.scored rows with fixed blind predictions. Its separate sensitivity screen uses the one-sided split adjustment and .05 divided by the number of submitted rungs. Pass the entire declared ladder. Both the unrestricted and strict results should be reported. It uses independent country and year multiplicities shared across rungs, re-estimates each recall break and the regression in every draw, and reports support loss. It suppresses the diagnostic standard deviation below 95% valid draws. Blind predictions remain fixed. This exploratory resampling diagnostic makes no nonregular selection or joint confidence claim. Never replace unsupported cutoffs with the nearest admissible date or a vendor date.

The proposed conditional ladder analysis still needs author approval. The first paper result is the multi-intervention contract. A historical association cannot establish its worst-case exposure assumption.
