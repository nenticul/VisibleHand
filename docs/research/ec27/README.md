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

The rehearsal writes only to data/crisisbench/paper/rehearsal. It uses synthetic labels, model outputs through temporary shards, actual parsing, matching, identification and scoring, and a model–logit pool. Every table is labelled synthetic. This smaller path omits the historical transfer, delay and ranking sensitivity experiments. It cannot validate a production effect. Add a separate, hash-verified production ingestion path after the return is locked. Do not copy rehearsal estimates into the paper.

## Anonymous computational supplement

Run the following command after regenerating the exhibits.

~~~powershell
.venv/Scripts/python.exe -I scripts/research/package_ec.py
~~~

This builds output/pdf/verification.zip with three files. The [standalone check](verify.py) uses a general linear program over count payments for the finite upper bound, explicit probability sums for the feasible contract, and an independent least-squares calculation for release weights. The package checks aggregate calculations without including country-level rows or project identifiers. It cannot verify the original data, reconstruct refits or validate the theoretical assumptions. Review before sharing. Nothing is uploaded.

## Freeze protocol · items 21–22

Run with the original input bytes, including ignored dossiers and requests. The [candidate inventory](inputs.json) covers all 2,080 dossiers, the label and model files and 19 request conditions. Its SHA-256 is `58b01ed17e4f7e0d9b427ef9b2125fc4d0c83eb7eb4a5866a99e7fb3d9374e16`. The dossier manifest hashes to `a3bf4d09b9dea021852fa8ec80bb822510cf6a22578f11c57ce0dd32021148e0`. Preserve line endings. Copy the exact reviewed files privately. For a new freeze review all differences before replacing this candidate.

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

After a complete return, repeat the input check first. Run the following in the same shell **before scoring**. It checks all planned production folders, selections, backend identities, manifests, completion marks and shard hashes. Independently reconcile reply identifiers and token counts. A digest detects subsequent changes and cannot attest to the origin of a file by itself.

```powershell
Invoke-CrisisModule crisisbench.run.freeze --runs data/crisisbench/runs --out data/crisisbench/paper/returned.json
```

## Go or no-go · items 16 and 23–25

**Current decision is hold.** Record the reviewer, date, evidence and any amendment for each check.

- [x] Local baseline build, synthetic run through tables, dossier and request inventory, and regression tests.
- [ ] Author reviews [label decisions](../label_revision.md), exceptions and 42 currency gaps. Approve missingness policy or rebuild all dependent outputs.
- [ ] Author decides headline and Propositions 6–7. Obtain an independent proof and related-work review. Validate simulations again under the revised estimator, including null size, heterogeneous effects and cutoff uncertainty.
- [ ] Verify paired interventions, discriminator performance and re-identification on held-out data. Disclose above-chance masking or withdraw the corresponding claim.
- [ ] Complete Linux image build and [operator smoke test](lab.md) on both pinned configurations. Require every planned reply, strictly below 1% parse failures and truncations per condition, speed, context and memory checks. Inspect a blinded sample of leak flags and misses. Re-budget production by architecture and phase.
- [ ] Lock the [registration](preregistration.md), exact conditions, error budgets, analysis version and forward schedule. The author files the registration and publishes approved hashes. Preserve all earlier pilot disclosures.
- [ ] Lock prospective requests separately before any retrospective work if retained. The retrospective runner has no forward cohort. Omit the retrieval agent unless a frozen date-filtered corpus, access log, leakage checks and budget are verified by the 5 January decision.
- [ ] Return outputs privately and verify all 15 production configurations. The author timestamps the output digest before scoring. Lock cutoffs from recall separately before inspecting forecast scores. Record all missing breaks.
- [ ] Complete blinded joins, sensitivity runs, missing-reply bounds and joint resampling. Check against the registration. Rebuild exhibits and verify both anonymous PDFs under the final venue rules.

No article, third-party passage, prompt file, model reply or answer key belongs in the public artifact.

## Ladder return · two separate stages

Run these from the root with Invoke-CrisisModule defined above. Set $ReturnHash to the author's independently recorded return digest. The first command verifies the complete inventory, including hashes of the forecast shards, and analyzes only the recall probes. It does not interpret forecast contents.

~~~powershell
Invoke-CrisisModule crisisbench.analysis.locked_ladder dates --runs data/crisisbench/runs --return-sha256 $ReturnHash --out data/crisisbench/paper/dates.json
~~~

Review and separately record that date-file digest as $DateHash before opening scores. Do not select dates to maximize forecast fit. The next command recomputes dates before accessing forecast scores, checks the five declared releases and reports availability separately for the step and stricter screens.

~~~powershell
Invoke-CrisisModule crisisbench.analysis.locked_ladder sensitivity --runs data/crisisbench/runs --return-sha256 $ReturnHash --dates data/crisisbench/paper/dates.json --dates-sha256 $DateHash --out data/crisisbench/paper/ladder.json
~~~

The dates stage also dates every main model from its own recall probes, under the key `main`, so all cutoffs are locked before any forecast is read. Then run the production analysis, which refuses to start unless both digests match:

~~~powershell
Invoke-CrisisModule crisisbench.analysis.production --runs data/crisisbench/runs --return-sha256 $ReturnHash --dates data/crisisbench/paper/dates.json --dates-sha256 $DateHash --out data/crisisbench/paper/production
~~~

For every main model it scores the plain-arm forecasts over 2005–2025 against the country history and the logit, and separately on the years after its locked cutoff, the clean comparison. It also scores a fixed pool with the logit and runs every identification estimator. The ladder premium is estimated once for the ladder family. It uses the preregistered inference: 1,999 country-and-year resamples with seed 18, the same draws for every estimator, normal 95% intervals, and no interval when fewer than 95% of draws are valid. It writes `results.json`, `llm_scores.tex` and `llm_premiums.tex` into a new folder and refuses to overwrite. A main model with no break in its recall is reported without a post-cutoff comparison. The tests run it on the synthetic rehearsal's parsed run folders.

The output is a diagnostic conditional on the fitted blind benchmark. Both stages refuse to overwrite earlier decisions or results. The hash checks bind the files provided to the program. They cannot establish that a timestamp was published or that the signer is authorized.
