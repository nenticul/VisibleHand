# EC 2027 working submission

The [paper](paper.tex) and [two-page summary](summary.tex) lead with the [multi-intervention contract](multiple.tex), [controlled experiments](experiment.tex) and a historical ranking reversal. Read the [literature and proof review guide](review.md) before treating the theorems as settled. No production LLM scores exist. The seven-cell result is an attainable hindsight calculation for one fixed pair of forecasts. Both documents are anonymous drafts with provisional formatting. Check the [EC call](https://ec27.sigecom.org/call-for-contributions-acm/papers/) again before filing both documents by 4 February 2027, 23:59 AoE. Keep the named progress report and repository links out of anonymous submission files.

## Reproduce the exhibits · item 20b

Use the repository root, trusted local virtual environment with requirements installed and Tectonic. Keep raw inputs and replies outside version control. The historical build requires the local archived macro sources, including the WEO vintage cache, plus the reviewed labels. The generated inputs are included for typesetting without these files.

```powershell
& .\docs\research\ec27\build.ps1
```

This refits the baselines and two ablations, scores the buffered window, computes the optimal bounded audits and oracle reversal, regenerates [the machine-readable results](generated/results.json) and twelve TeX inputs and writes both PDFs to output/pdf. Narrative numbers are prose. Recheck them against the exhibits after any dataset change. The historical regression test checks key claims, label bytes, transfer failure, the finite bounds and every generated TeX file. This run used Python 3.12.10, NumPy 2.5.0, SciPy 1.18.0 and scikit-learn 1.10.0. Tectonic needs a populated package cache for offline builds.

```powershell
& .\docs\research\ec27\build.ps1 -Fake
```

For a pre-run check of cutoff feasibility, [the ladder stress test](ladder.tex) uses the observed cell counts with simulated probes, imagined dates and a constructed heterogeneous-effect counterexample. It does not import any model outputs.

The fake build writes only to data/crisisbench/paper/rehearsal. It uses synthetic labels, model outputs through temporary shards, actual parsing, matching, identification and scoring, and a model–logit pool. Every table is labelled synthetic. This smaller path omits the historical transfer, delay and ranking sensitivity experiments. It cannot validate a production effect.

## Proof review and results preview

Read [the eight proof questions](proof_check.md) alongside [the review appendix](proofs.tex). The main text retains the arguments needed to assess the results. The fixed-seed searches in [test_theory_search.py](../../../tests/crisisbench/test_theory_search.py) include unrestricted count-payment programs, exhaustive payment grids and independent searches over directions and allocations. The grids check inequalities against the solutions. Only the stated special cases have exact finite optima.

The separate [preview](preview.tex) includes the [conditional results prose](results_llm.tex). To regenerate its three small fixtures from scratch, run from the repository root.

~~~powershell
& .venv/Scripts/python.exe -I -c 'import sys,os,runpy; sys.path.insert(0,os.getcwd()); runpy.run_module(sys.argv[1],run_name=sys.argv[2])' scripts.research.rehearse_llm __main__
~~~

~~~powershell
& tectonic --untrusted -o output/pdf docs/research/ec27/preview.tex
~~~

Only the preview loads the marked fixtures under `ec27/rehearsal`. The rehearsal uses 20 production-stage draws for layout. Never submit the preview. After verifying the real return, use the three locked tables via the production branches of the inputs in `results_llm.tex`, with paths pointing to the verified folder. Remove the preview condition around the section in `paper.tex` and write the applicable text using the actual counts, dates, support, intervals and sensitivity results. Keep unavailable outcomes visible. Recheck the page budget with the conference template. If needed, move the synthetic break table and hypothetical weight scenarios to the review appendix, retaining the identifying assumptions and the sign reversal in the body.

The [exploratory rule](preregistration.md#exploratory-mapping-from-masked-tables-to-an-audit) stores aggregate inputs under each main model. Calling `crisisbench.analysis.diagnostic.diagnose(results)` on parsed production JSON reproduces the top-level `diagnostic` without reading files or refitting models. Null upper endpoints for R mean infinity inside a reported band. A null band means uncertainty was withheld. The weight allowing an invisible route remains zero.

## Anonymous computational supplement

Run the following command after regenerating the exhibits.

~~~powershell
.venv/Scripts/python.exe -I scripts/research/package_ec.py
~~~

This builds output/pdf/verification.zip with three files. The [standalone check](verify.py) uses a general linear program over count payments for the finite upper bound, explicit probability sums for the feasible contract, and an independent least-squares calculation for release weights. The package checks aggregate calculations without including country-level rows or project identifiers. It cannot verify the original data, reconstruct refits or validate the theoretical assumptions. Review before sharing. Nothing is uploaded.

## Freeze protocol · items 21–22

Run with the original input bytes, including ignored dossiers and requests. The [candidate inventory](inputs.json) covers all 2,080 dossiers, the label and model files and 19 request conditions. Its SHA-256 is `3199c90b9f9eb9769e7721c6bd1fe56b41e3847a74e68a87fb97aa0dce16b2b6`. The dossier manifest hashes to `a3bf4d09b9dea021852fa8ec80bb822510cf6a22578f11c57ce0dd32021148e0`. Preserve line endings. Copy the exact reviewed files privately. For a new freeze review all differences before replacing this candidate.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
function Invoke-CrisisModule {
    param([string]$ModuleName)
    & .venv/Scripts/python.exe -I -c 'import sys,runpy,os; sys.path.insert(0,os.getcwd()); runpy.run_module(sys.argv.pop(1),run_name=sys.argv.pop(1))' $ModuleName __main__ @args
    if ($LASTEXITCODE) { throw 'Research module failed' }
}
Invoke-CrisisModule crisisbench.run.freeze --out data/crisisbench/paper/current.json
if ((Get-FileHash data/crisisbench/paper/current.json).Hash -ne (Get-FileHash docs/research/ec27/inputs.json).Hash) { throw 'Inputs changed' }
```

The [Apptainer recipe](Apptainer.def) pins the linux/amd64 image digest. It does not embed datasets, weights or credentials. Verify the base, build, GPU runtime and each model architecture on the approved host. Record SIF hash, software, hardware, driver, command lines, code revision and staged input checksums. The image is unbuilt here.

The study returns in parts: a core of 10 configurations that is complete by itself, and two optional parts, `ladder` (3) and `deepseek` (2). See [Core and optional parts](preregistration.md#core-and-optional-parts). Keep each part in its own runs folder with its own digests. The commands below are for the core. The last section covers the optional parts.

After the complete core return, repeat the input check first. Run the following in the same shell **before scoring**. It checks all planned folders of the part, selections, backend identities, manifests, completion marks and shard hashes. Independently reconcile reply identifiers and token counts. A digest detects subsequent changes and cannot attest to the origin of a file by itself.

```powershell
Invoke-CrisisModule crisisbench.run.freeze --runs data/crisisbench/runs --out data/crisisbench/paper/returned.json
```

## Go or no-go · items 16 and 23–25

**Current decision is hold.** Read the [17 December audit](sonic_audit.md) before allocating compute. Record the reviewer, date, evidence and any amendment for each check.

- [x] Local baseline build, synthetic run through tables, dossier and request inventory, and regression tests.
- [ ] Author reviews [label decisions](../label_revision.md), exceptions and 42 currency gaps. Approve missingness policy or rebuild all dependent outputs.
- [ ] Author decides headline and Propositions 6–7. Obtain an independent proof and related-work review. Validate simulations again under the revised estimator, including null size, heterogeneous effects and cutoff uncertainty.
- [ ] Verify paired interventions, discriminator performance and re-identification on held-out data. Disclose above-chance masking or withdraw the corresponding claim.
- [ ] Complete Linux image build and [operator smoke test](lab.md) on both pinned configurations. Require every planned reply, strictly below 1% parse failures and truncations per condition, speed, context and memory checks. Inspect a blinded sample of leak flags and misses. Re-budget production by architecture and phase.
- [ ] Lock the [registration](preregistration.md), exact conditions, error budgets, analysis version and forward schedule. The author files the registration and publishes approved hashes. Preserve all earlier pilot disclosures.
- [ ] Lock prospective requests separately before any retrospective work if retained. The retrospective runner has no forward cohort. Omit the retrieval agent unless a frozen date-filtered corpus, access log, leakage checks and budget are verified by the 5 January decision.
- [ ] Return the core privately and verify its 10 configurations. An optional part is verified and locked by itself when it returns, and nothing waits for it. The author timestamps the output digest before scoring. Lock cutoffs from recall separately before inspecting forecast scores. Record all missing breaks.
- [ ] Complete blinded joins, sensitivity runs, missing-reply bounds and joint resampling. Check against the registration. Rebuild exhibits and verify both anonymous PDFs under the final venue rules.

No article, third-party passage, prompt file, model reply or answer key belongs in the public artifact.

## Core return · two separate stages

Run these from the root with Invoke-CrisisModule defined above. Set $ReturnHash to the author's independently recorded return digest. The first command verifies the complete inventory, including hashes of the forecast shards, and analyzes only the recall probes. It does not interpret forecast contents.

~~~powershell
Invoke-CrisisModule crisisbench.analysis.locked_ladder dates --runs data/crisisbench/runs --return-sha256 $ReturnHash --out data/crisisbench/paper/dates.json
~~~

Review and separately record that date-file digest as $DateHash before opening scores. Do not select dates to maximize forecast fit.

The dates stage dates the core's two ladder releases and every main model from its own recall probes, the latter under the key `main`, so all cutoffs are locked before any forecast is read. Then run the production analysis, which refuses to start unless both digests match:

~~~powershell
Invoke-CrisisModule crisisbench.analysis.production --runs data/crisisbench/runs --return-sha256 $ReturnHash --dates data/crisisbench/paper/dates.json --dates-sha256 $DateHash --out data/crisisbench/paper/production
~~~

For every main model it scores the plain-arm forecasts over 2005–2025 against the country history and the logit, and separately on the years after its locked cutoff, the clean comparison. It also scores a fixed pool with the logit and runs every identification estimator. The core reports no ladder, which needs all five releases. The responses field counts parser outcomes by model, condition and true origin year. It uses the preregistered inference: 1,999 country-and-year resamples with seed 18, the same draws for every estimator, normal 95% intervals, and no interval when fewer than 95% of draws are valid. It writes `results.json`, `llm_scores.tex` and `llm_premiums.tex` into a new folder and refuses to overwrite. A main model with no break in its recall is reported without a post-cutoff comparison. The tests run it on the synthetic rehearsal's parsed run folders.

After both locks, run the separate offline controls on the four full configurations in the core. Before filing, verify the private item-key digest below against the reviewed selection. The generated JSON contains aggregate effects and support counts only.

~~~powershell
$ItemsHash = '89fec65ac224a0da2e6b2a7df1a60de7c9a4422fdde55f67abfbed84141565eb'
Invoke-CrisisModule crisisbench.analysis.controls --runs data/crisisbench/runs --return-sha256 $ReturnHash --dates data/crisisbench/paper/dates.json --dates-sha256 $DateHash --items-sha256 $ItemsHash --out data/crisisbench/paper/production/controls.json
~~~

The output is a diagnostic conditional on the fitted blind benchmark. Both stages refuse to overwrite earlier decisions or results. The hash checks bind the files provided to the program. They cannot establish that a timestamp was published or that the signer is authorized.

## Randomized implant study · separate return

[implant.md](../implant.md) has the design and [lab.md](lab.md), phase 4, the operator steps. Before the freeze, build the corpora and assignment once, and record the hashes in `data/crisisbench/implant/manifest.json`. The assignment is committed; the corpora quote IMF figures and stay out of git.

~~~powershell
Invoke-CrisisModule crisisbench.implant.design --out data/crisisbench/implant
~~~

After the implant return, put the returned adapter manifests under `data/crisisbench/implant/adapters/` and compute the implant return's own inventory. Its digest is `$ImplantHash`, recorded separately from the core return's:

~~~powershell
Invoke-CrisisModule crisisbench.implant.run --runs data/crisisbench/implant/runs --inventory data/crisisbench/paper/implant_returned.json
~~~

Then:

~~~powershell
Invoke-CrisisModule crisisbench.analysis.implant --runs data/crisisbench/implant/runs --return-sha256 $ImplantHash --main-runs data/crisisbench/runs --main-return-sha256 $ReturnHash --dates data/crisisbench/paper/dates.json --dates-sha256 $DateHash --out data/crisisbench/paper/production/implant.json
~~~

Every arm comparison subtracts the score of the same family without an adapter, taken from the core return, so this command checks both locks of that return first. It writes `implant_primary.tex` beside the main tables. It reports x, b and v for every adapter with the required support, the dose, targeting, mixture and transfer checks, and the price of each single intervention and of the pair. It also reports the conservative price, the 5th percentile across the preregistered 1,999 draws, which the paper uses. It writes once. Nothing in it concerns memory from pretraining.

## Optional returns · ladder and DeepSeek

Run these only if a part returns complete and its digest is recorded by 24 January 2027, 23:59 Dublin time. They write into new folders and leave every core file alone. Run the same configurations, image, prompts and settings that were frozen at filing. Set the hashes to the author's recorded digests for that part.

DeepSeek repeats the core stages with `--part deepseek`:

~~~powershell
Invoke-CrisisModule crisisbench.run.freeze --part deepseek --runs data/crisisbench/runs_deepseek --out data/crisisbench/paper/returned_deepseek.json
Invoke-CrisisModule crisisbench.analysis.locked_ladder dates --part deepseek --runs data/crisisbench/runs_deepseek --return-sha256 $DeepSeekReturn --out data/crisisbench/paper/dates_deepseek.json
Invoke-CrisisModule crisisbench.analysis.production --part deepseek --runs data/crisisbench/runs_deepseek --return-sha256 $DeepSeekReturn --dates data/crisisbench/paper/dates_deepseek.json --dates-sha256 $DeepSeekDates --out data/crisisbench/paper/production_deepseek
Invoke-CrisisModule crisisbench.analysis.controls --part deepseek --runs data/crisisbench/runs_deepseek --return-sha256 $DeepSeekReturn --dates data/crisisbench/paper/dates_deepseek.json --dates-sha256 $DeepSeekDates --items-sha256 $ItemsHash --out data/crisisbench/paper/production_deepseek/controls.json
~~~

The ladder also reads the two releases in the locked core, so it takes the core's folder and digests beside its own. `production` writes `llm_ladder.tex`. `sensitivity` recomputes the dates of both parts before it opens a forecast, checks the five declared releases and reports availability separately for the step and stricter screens.

~~~powershell
Invoke-CrisisModule crisisbench.run.freeze --part ladder --runs data/crisisbench/runs_ladder --out data/crisisbench/paper/returned_ladder.json
Invoke-CrisisModule crisisbench.analysis.locked_ladder dates --part ladder --runs data/crisisbench/runs_ladder --return-sha256 $LadderReturn --out data/crisisbench/paper/dates_ladder.json
$Both = '--runs','data/crisisbench/runs_ladder','--return-sha256',$LadderReturn,'--dates','data/crisisbench/paper/dates_ladder.json','--dates-sha256',$LadderDates,'--core-runs','data/crisisbench/runs','--core-return-sha256',$ReturnHash,'--core-dates','data/crisisbench/paper/dates.json','--core-dates-sha256',$DateHash
Invoke-CrisisModule crisisbench.analysis.production --part ladder @Both --out data/crisisbench/paper/production_ladder
Invoke-CrisisModule crisisbench.analysis.locked_ladder sensitivity @Both --out data/crisisbench/paper/ladder.json
~~~
