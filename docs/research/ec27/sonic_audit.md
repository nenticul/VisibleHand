# Pre-freeze audit, 17 December 2026

**Decision. Hold production.** Local verification supports a supervised dry run once the reviewed snapshot is packed and the site confirms the allocation, image and isolation. The audit used generated replies only. The draft remains unfiled.

**Superseded in part.** Later on 17 December the study was split into a core that Sonic can run by itself and two [optional parts](preregistration.md#core-and-optional-parts), which resolves finding 1. The primary contrast was also changed, in response to finding 2. The [revision](#revision-of-the-primary-17-december) gives the current definition. The sections on the primary comparison below describe the version this audit tested.

## Three findings that affect the study

1. **The main return controls the start of the primary test.** The current Sonic plan runs 10 of the 15 declared configurations. Both DeepSeek variants specify eight GPUs and three Qwen 72B models specify four each. Without the other five returns the inventory cannot close. The [operator sheet](lab.md) keeps the training corpora off the node until the author records the complete digest. Secure the larger allocation and allow time for both phases before committing to the schedule. A partial return would require a prospective protocol decision.
2. **The primary comparison can miss economically meaningful survival.** In one illustrative experiment, scoring improvements equal to half the available gain in the original dossier and 40% of that improvement under masking yielded a rejection after the gate in 9 of 500 assignments. Failure to reject leaves the upper confidence limit central to interpretation.
3. **Estimated exposure can vary even when actual exposure does not.** With five releases all breaking in 2023, 642 of 1,000 panels produced at least two distinct supported dates under the two-year rule. This is a risk for the secondary comparison even when an individual release is dated reasonably well.

## Primary comparison

For each adapter use labelled country-year-type cells in 2005–25, before the performance buffer, with one valid plain forecast in each of `raw_nowiki`, `tables_named` and `neutered`. Clip probabilities to [0.001, 0.999]. Let D(c) be the mean log score of the outcome arm minus that of the placebo arm in condition c. Each observed type has equal weight within an arm. The assignment is at the country-year level within year.

The sole test uses Qwen3.8-27B without thinking, name channel, dose 8. The gate uses x = D(raw_nowiki). The target is g = D(neutered), in nats per cell, and the descriptive share is g/x where defined. Use common product weights from 1,999 independent country and year resamples on the assignment frame, seed 18. Require at least 1,900 valid draws and nondegenerate spread. Use the sample standard deviation of draws as the standard error. The lower endpoint of the two-sided normal 95% interval for x must exceed zero. Only then test g = 0 at 5% two-sided. The Olmo replication has no p-value. Keep supported descriptive estimates even when the gate fails. No secondary result replaces a failed primary.

The original assignment has 5,018 outcome cells with 70 onsets and 5,025 placebo cells with 74. Country-history scores, which cannot reflect the intervention, differ by +0.00320 nats on this assignment. Equal numbers of country-years per arm do not guarantee equal outcome counts or difficulty. Shared training can transmit information between arms. The comparison can detect an association with assignment after masking. Exact recognition and causal attribution to a specific retrieval mechanism require additional assumptions. It cannot establish the amount of pretraining leakage.

**Inference limitation.** This is an approximate normal test conditional on fitted adapters. The product bootstrap resamples the observed panel. It does not repeat the within-year lottery or retrain the shared adapter. A test of the sharp null that assignments change no prediction would require a stronger null than zero average surviving gain. An unvalidated permutation p-value cannot replace this test. The gate and test use correlated scores. The simulation below provides no general guarantee of conditional size after selection.

### Fixed-score stress test

Use the expanding, shrunk country-history forecasts on the actual unbuffered labels. Randomize half the countries within each year 500 times with seed 20261217. Move the treated realized log score a fraction f of the distance from that reference to log(0.999). Keep a fraction s of that change under masking. Hold controls fixed. No training noise, interference, missing replies or change in honest information is simulated. Reuse the registered resampling weights across scenarios.

| f | s | Original gain gate passes | Gate passes and zero survival rejected |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 0.25 | 0 | 20 | 0 |
| 0.50 | 0 | 368 | 0 |
| 0.50 | 0.40 | 368 | 9 |
| 1 | 1 | 500 | 500 |

With no intervention the standard deviation across assignments was 0.01225 nats. The mean bootstrap standard error was 0.02048. The difference is consistent with conservative inference in this example. Zero rejections here does not validate nominal size for trained models. Report both the gate and the interval. Do not select alternative seeds, channels, families or dates after seeing scores.

### Revision of the primary, 17 December

The noise in the contrast above is mostly case difficulty. The original model faces the same cases, and its score cannot depend on the assignment. The primary therefore compares arms on the adapter's log score minus the original model's log score, on the same cell and condition. The gate, the resampling and the test are otherwise unchanged. No additional inference is needed: both families' original models already run these conditions.

The new simulation gives both models the country reference plus a common skill (SD 0.7 in logits), separate noise on every reply, and a training effect that differs by country-year. Outcome cells move half the way to log(0.999). 500 assignments, seed 20261218, the registered 1,999 draws. Entries are assignments that pass the gate and reject zero survival.

| Adapter against original | Reply noise | Uneven training | Survives | Raw scores | Subtracted | Regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Close | 0.6 | 0.5 | 0 | 0 | 0 | 0 |
| Close | 0.6 | 0.5 | 0.20 | 0 | 262 | 259 |
| Close | 0.6 | 0.5 | 0.40 | 7 | 500 | 500 |
| Noisy replies | 1.0 | 0.5 | 0 | 0 | 0 | 0 |
| Noisy replies | 1.0 | 0.5 | 0.20 | 0 | 73 | 79 |
| Noisy replies | 1.0 | 0.5 | 0.40 | 10 | 459 | 476 |
| Uneven training | 0.6 | 1.5 | 0 | 0 | 0 | 0 |
| Uneven training | 0.6 | 1.5 | 0.20 | 1 | 34 | 37 |
| Uneven training | 0.6 | 1.5 | 0.40 | 12 | 404 | 417 |
| Unrelated forecasts | 1.0 | 1.5 | 0 | 0 | 0 | 0 |
| Unrelated forecasts | 1.0 | 1.5 | 0.20 | 61 | 53 | 64 |
| Unrelated forecasts | 1.0 | 1.5 | 0.40 | 421 | 406 | 436 |

Three limits. The noise levels are assumptions, not measurements from any model. Survival near 20% can still be missed, so the interval stays central. The subtraction relies on the adapter keeping the original model's pattern of difficulty: with unrelated forecasts it costs a little power. Estimating the coefficient by regression within each arm performs about the same, so the registered version keeps the fixed coefficient of one, which has nothing to tune. The standard errors remain conservative, about 1.6 to 2.1 times the spread across assignments. No training spillover between arms is simulated.

## Five-release dating stress test

The original single-path experiment recovers a 2023 break exactly in 604 of 1,000 paths with two years per side and none with three. With either rule 2024 is too late. In the new exercise each panel contains five independent releases with the same true break, if any. Yearly noise has scale 0.10 divided by the square root of the observed onset precision, and the downward step is 0.10. Seed 27. In the serial sensitivity, standardized errors follow a stationary AR(1) with coefficient 0.65. Counts below are per 1,000 panels.

| True break | Serial coefficient | At least one date, two years | Distinct dates, two years | Distinct dates, three years |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 751 | 352 | 245 |
| 2023 | 0 | 1,000 | 642 | 189 |
| 2024 | 0 | 773 | 407 | 255 |
| None | 0.65 | 940 | 726 | 661 |

Distinct means at least two different retained dates. This count precedes the regression checks for overlap and residual variation. It is not a false rejection rate for the exposure coefficient. Under no step the stricter Gaussian screen with two years per side retained at least one break in 24 panels with independent errors and 573 with serial errors. Multiplicity adjustment alone cannot repair a misspecified noise model. The number of eligible splits is T − 2m + 1 for m supported years per side. The fitted step still searches all dates before the support check. The stricter screen and three-year sensitivity remain secondary.

## Local verification and repairs

The full suite passed before the audit (339 tests) and after the changes (363 tests in 211.93 seconds). The local machine has a 4 GB RTX 3050. The project environment lacks the cluster inference and training stack. The PowerShell packaging check uses a fixture for the committed snapshot because the actual working tree is uncommitted.

| Stage | Evidence and scope |
| --- | --- |
| Requests | Rebuilt raw requests byte for byte. Verified all 19 request hashes, 2,080 dossiers, labels and model file against the candidate inventory. The six-country subset reproduced 5,227 request records. Only the model-file hash changed in the candidate inventory. |
| Dry run | The added masked identification probe reaches each twin. The local rehearsal covered 29 model-condition runs and 9,318 replies. It passed again from an isolated copy with code, subset requests and a manifest, without the analyst labels or answer keys. Truncated valid JSON is excluded consistently. Disallowed variants and missing steps cannot pass the plan gate. |
| Main return | Generated 841,100 replies across 174 runs for all 15 configurations. Reconciled that count to parser statuses by model, condition and true year. Exercised 1,024-request boundaries, resume after interruption, Unicode, duplicate and foreign identities, changed bytes and mismatched locks. |
| Dating and scoring | Verified return before date estimation, then date digest before production. Constant fake answers gave no supported rung, as intended. Separate known-signal fixtures exercise supported dates, both support rules, leave-one-out and shifted dates. Compared the accelerated bootstrap to full regressions and the annual country bootstrap to row-level resampling. A five-rung positive control on the full label grid with different missing cases by rung recovered the planted 0.030 nats in the pooled and all five leave-one-out fits (1,996 of 1,999 valid pooled draws). Shifting all dates one year either way reduced the fitted gain to approximately 0.015. |
| Implants | Regenerated the assignment and all eight corpus hashes. Used dummy adapters and 99,840 generated replies across 48 runs, then all 1,999 draws. Both failed gates were reported unavailable. Separate planted-signal fixtures check positive and null effects against a manual arm contrast, draw standard deviation and normal tail calculation. |
| Offline controls | Ran the separate locked analysis for item 5 across all five full configurations. Each mock return contributed 2,080 year guesses, 11,472 jointly labelled cells per direction and 200 complete article items. Tested both fake-date directions, rank-deficient cases, incomplete article pairs and missing guesses. Corrected the planted score clip from 0.01 to 0.001, rejected fractional year guesses and handled constant coverage. |
| Additional checks | Enforced assignment, revision, corpus, family, dose and adapter provenance across Linux and Windows paths. Checked onset-only matched targeting, all dose contrasts, six unrestricted offsets, transfer, missing-cell bounds and suppression of prices using failed channels. |
| Profiles and rare events | Refit both exploratory baseline studies. The stored profile aggregate matched and rare-event aggregates agreed to numerical tolerance. Checked exact small-grid assignments, identification bounds, randomized disclosure, the static oracle, conditional likelihood by enumeration, leakage budgets and neutral years. Fixed Boolean indexing, invalid profile codes and forecasts, and neutral-block rounding. Neither study supplies real LLM evidence. |
| Cluster scripts | Ran Bash syntax and stand-in tests for submission, failed jobs, missing conditions, image mismatch, mandatory isolation and smoke sequencing. Exercised the real packaging hashes and tar allowlist with a fixture Git snapshot. Main staging excludes answer keys, labels, analyst notes and implant data. |
| Exhibits | Compiled paper, two-page draft summary and synthetic preview with cached resources. Also typeset the failed-gate and missing-break case. Fixed table overflow and replication p-value. The independent aggregate verifier passed its finite-program and signed-weight checks. Relative to the pre-audit commit the historical JSON adds the two-year simulation. All existing top-level values outside ladder stress were unchanged, with changes to pre-existing simulated ladder quantities below 1e-9. |

To reproduce the positive control, index rungs j from zero in cutoff order (2023, 2017, 2021, 2019, 2022). For each labelled cell in year t assign realized log score −0.45 + 0.01j + 0.002j(t−2010) + 0.03 I(t ≤ cutoff). Convert the exponential to a forecast by complementing it for non-onsets. Omit a country-year on rung j when the sum of its two uppercase ISO character codes, t and j is divisible by 31. Use the same 1,999 draws and seed 18. This construction removes residual noise so the coefficient and date sensitivity can be checked directly.

The full-size rehearsal used a test backend tagged `TEST-ONLY-FAKE` with the production metadata shape in an isolated ignored directory. This exercises the byte and selection checks. A digest alone cannot authenticate a real GPU run. A separate test checks that ordinary fake-backend returns are rejected. The synthetic CLI output must never be treated as evidence or transferred. Preserve the operator logs, SIF checksum, hardware, commit and independent timestamps.

## Before release

- The five-configuration capacity gap no longer blocks the core. Test image build, filesystem permissions, network namespace, loopback communication, CUDA, throughput, memory, tokenizer and context on the approved hardware. Smoke-test loading, training and serving for both actual adapter architectures. A small Qwen smoke result cannot establish these capabilities.
- The [pinned DeepSeek weights](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/tree/7872f01b1d1fe23eabc4c98b48bffcef5a386062) total about 166.9 decimal GB in top-level safetensors. The [configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/config.json) specifies FP4 experts and FP8 quantization. Metadata and [vLLM model support](https://docs.vllm.ai/en/v0.29.0/api/vllm/models/deepseek_v4/) do not establish that the pinned image runs this model on the available hardware.
- Review placebo wording and treatment strength. The control uses two fixed unverified filler statements. Dose eight repeats four templates twice. The figures channel reaches 1,664 of 1,680 country-years. The salient subset retains the original assignment, 62 treated of 125 onset country-years. No corpus was changed. Decide any revisions before hashing and filing.
- Reconcile remaining secondary reporting promises before filing. Use the separate locked controls command for directional fake-date effects, true-year recovery and aggregate poisoning contrasts. Check the private item key before filing. Complete-triplicate sensitivity currently concerns performance. The re-dating sensitivity requires all five breaks. The full fake rehearsal therefore exercised the unavailable branch of this sensitivity. Validate the choice of blind predictor and the date-selection assumptions separately. Keep the primary and unpriced cases explicit.
- Follow the [release checklist](README.md) for proof review, labels, optional forward evidence, anonymity and author sign-off. No approval of Propositions 6–7, filing, upload or live job occurred here.

## Reproduction

From the repository root, use the isolated interpreter with the trusted checkout added explicitly. The [saved aggregates](sonic_stress.json) contain no prompts or model replies.

~~~powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:OPENBLAS_NUM_THREADS = '1'
& .venv/Scripts/python.exe -I -c 'import sys,os,runpy; sys.path.insert(0,os.getcwd()); runpy.run_module("scripts.research.sonic_stress",run_name="__main__")'
& .venv/Scripts/python.exe -I -c 'import sys,os,pytest; sys.path.insert(0,os.getcwd()); sys.exit(pytest.main(["tests/crisisbench","tests/test_calibration.py","-q","-p","no:cacheprovider"]))'
~~~

The [Sonic guide](sonic.md) covers private staging and the separate returns. Use the [lock commands](README.md) with the actual return paths. Rebuild the inventory after any approved inputs change.
