# Training-data contamination, memorisation and look-ahead bias in LLM forecasting (economics/finance), and methods to detect, measure and remove it (2023 to Dec 2026)

Notes compiled 2026-12-14. Status labels: [PUB] = published or accepted at a named venue; [PRE] = preprint or working paper. "Verified" means I saw the arXiv, ACL, NBER or Fed page or the full text in this session. "Via survey" means the claim comes from the Dec 2026 survey (arXiv:2612.13003) or from Engelberg et al. (arXiv:2612.05165), not from the original paper. Treat those as second-hand until checked.

Project-relevance lines are marked **Design:**.

## Q1. Look-ahead bias in LLMs for finance/economics: core papers and estimators

### Takeaway
Frontier LLMs reproduce pre-cutoff macro and market data almost exactly, and recall collapses at the cutoff. The field has moved from showing that bias exists to estimating it. The main estimators are a per-observation recall-propensity interaction test (Gao, Jiang and Yan's LAP), raw-vs-neutered upper bounds (Engelberg et al.), and admissible-vs-inadmissible model comparisons using point-in-time (PIT) model ladders (ChronoGPT, DatedGPT, PIT-4B). Measured bias is task-dependent. It is modest for daily news-to-return sentiment, at most 12–36% of the gain. It is large for direct numeric or outcome recall and for prominent entities, aggregates, lower frequencies and larger models. All of these favour famous sovereign crises.

### Cited Findings
- **Lopez-Lira, Tang & Zhu, "The Memorization Problem: Can We Trust LLMs' Economic Forecasts?"** arXiv:2504.14765 (v1 Apr 2025, v2 15 Dec 2025), q-fin.GN [PRE]. Main model is GPT-4o (cutoff Oct 2023), with Llama-3.1-70B as a check.
  - Recall before vs after the cutoff:
    - GDP growth MAE 0.15% pre vs 0.95% post; threshold accuracy 96.3% vs 40.0%.
    - Unemployment MAE 0.03% vs 0.26%; 99.3% vs 52.9%.
    - 10-year Treasury MAE 0.06% vs 0.48%; 98.5% vs 29.4%.
    - S&P 500 daily-level MAPE 0.61% pre vs 16.87% post; directional accuracy 80.6% vs 45.7%.
    - Headline-date year accuracy 98.5% pre vs 28.8% post.
  - Masking: GPT-4o re-identified the firm in 100% of anonymised Apple, Meta and Microsoft earnings calls and in more than 85% for every Magnificent-7 firm. It recovered the quarter and year for Apple 93.2% of the time. It recovered ticker, quarter and year from an anonymised Ethan Allen call.
  - Recall also shows up in embeddings.
  - Recommended practice: run a memorisation test per series and per period; treat post-cutoff data as the primary test; treat any memorisation finding as a lower bound. — [arXiv abs](https://arxiv.org/abs/2504.14765); [HTML v2](https://arxiv.org/html/2504.14765v2)
  - **Design:** This is the closest template for the project's recall probes. Report pre/post-cutoff recall in their table format (MAE, threshold accuracy, date accuracy) per crisis type. The 93% quarter-year recovery from masked text is the benchmark the neutered dossiers must beat.
- **Gao, Jiang & Yan, "Detecting Lookahead Bias in LLM Forecasts"** arXiv:2512.23847 (v1 29 Dec 2025, v2 12 Jun 2026) [PRE].
  - Method: a *date-only recall query* for each firm-date pair estimates "Lookahead Propensity" (LAP), the probability the model already knows the realised outcome.
  - Test: regress accuracy on forecast and on forecast×LAP. A positive interaction signals contamination.
  - Results: LAP is materially positive in-sample and roughly 0 just after the cutoff. Forecast power is amplified on high-LAP pairs (news→returns; earnings calls→capex). The interaction loses significance post-cutoff. — [arXiv](https://arxiv.org/abs/2512.23847)
  - **Design:** This is the estimator to adopt for the "what happened in country X in year Y" probes. Compute LAP per country-year-crisis cell and estimate Brier/AUC ~ forecast + forecast×LAP. Take the identifying variation from the cross-section (famous vs obscure crises), not only from pre/post. It plugs directly into the "memorisation premium".
- **Engelberg, He, Lv, Manela, Mullins, Vulicevic & Wu, "Lookahead Bias in Large Language Models: Measurement and Mitigation"** arXiv:2612.05165 (dated Oct 2026, posted 3 Dec 2026) [PRE]. This is a combined guide from the neutering and ChronoGPT teams.
  - Neutering effect: GPT-5 nano identifies the firm 11.3% of the time after one masking step and 0.11% (about chance) after at most 9 iterations. Date identification within 2 weeks is 0.03%.
  - Label stability: raw and neutered sentiment agree 96% of the time (ChronoBERT κ = 0.916).
  - Bias bound: lookahead bias accounts for at most 12–36% of the gain in next-day predictability. The bound rises from 27% (low VIX) to 56% (high VIX) for strongly negative news.
  - Model comparison: ChronoGPT2023 vs Llama-3.1-8B Sharpe ratios are 5.09 vs 5.12 pre-cutoff (p = 0.84) and 4.55 vs 6.19 post-cutoff (146 days, p = 0.22).
  - Recall gradients:
    - Firm size: recall correlation is 0.24 for the largest size decile vs 0.05 for the rest.
    - Horizon: 0.05 daily → 0.20 monthly → 0.43 annual.
    - Aggregates: S&P 500 recall correlation is 0.76 daily and about 1.0 monthly.
    - Model size: Gemma-3 S&P directional accuracy rises from 49% (1B) to 58% (27B), and MAPE falls from 64.6% to 4.2%.
  - Chipotle example: three-month abnormal-return prediction is 0.44% with ChronoGPT-2017 vs 18.83% with ChronoGPT-2024. — [arXiv HTML](https://arxiv.org/html/2612.05165v1)
  - **Design:** (i) Use the raw-minus-neutered gap as an explicit *upper bound* on the premium, stating the bias channels you neuter (country, leader, currency, city, date). (ii) The size, horizon and aggregation gradients predict that annual, country-level, high-salience crises (Argentina 2001, Greece 2012) are the worst case. Stratify by salience. (iii) Measure re-identification after each neutering step with an adversary LLM, and iterate until it reaches chance.
- **Glasserman & Lin, "Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT Sentiment Analysis"** arXiv:2309.17322 (2023) [PRE]. Via survey: anonymising the inputs to GPT sentiment *improved* in-sample trading performance. That is consistent with a "distraction effect", where general knowledge about a named firm adds noise, partly offsetting look-ahead gains. — [arXiv PDF](https://arxiv.org/pdf/2309.17322); [survey](https://arxiv.org/html/2612.13003)
  - **Design:** Neutering can move performance in either direction. A neutered > raw result is not evidence of no leak. Report both distraction and look-ahead interpretations.
- **Sarkar & Vafa, "Lookahead Bias in Pretrained Language Models"** (Harvard working paper, first version Mar 2024; ICML 2025 workshop; NBER conference paper) [PRE/workshop]. Develops statistical tests and finds lookahead bias when predicting risk factors from earnings calls and election winners from candidate biographies. Argues prompting-based fixes are limited and recommends models pretrained only on pre-period data. Later work cites it for the claim that masking names is insufficient. — [ICML 2025](https://icml.cc/virtual/2025/51018); [NBER PDF](https://conference.nber.org/conf_papers/f205530/f205530.pdf)
  - **Design:** The election-from-biography task is a close analogue of "coup or civil war from a political dossier". Cite it as precedent that political-outcome forecasting is contaminated.
- **Ludwig, Mullainathan & Rambachan, "Large Language Models: An Applied Econometric Framework"** arXiv:2412.07031 (v4 Dec 2025); NBER WP 33344 [PRE]. For prediction tasks the key condition is "no training leakage" between the training corpus and the research sample. The surest guarantee is open models with documented training data, or evaluation only on documents after the training cutoff. Estimation tasks need a validation sample. — [arXiv](https://arxiv.org/abs/2412.07031v4); [NBER](https://nber.org/system/files/working_papers/w33344/w33344.pdf)
  - **Design:** The paper's "certification" framing should map onto their identification condition. The forward run (outcomes after every cutoff) satisfies it exactly. Everything else is partial identification under stated assumptions.
- **Crane, Karra & Soto, "Total Recall? Evaluating the Macroeconomic Knowledge of Large Language Models"** Fed FEDS 2025-044 (Jun 2025) [PRE].
  - Claude 3.5 Sonnet recalls quarterly unemployment and CPI well.
  - Recall errors correlate with *post-cutoff* information: the model blends in later revisions.
  - Aggregated over series, on any given day the LLM is likely to believe it has data that had not yet been released. — [Fed](https://www.federalreserve.gov/econres/feds/total-recall-evaluating-the-macroeconomic-knowledge-of-large-language-models.htm)
  - **Design:** Leakage can come through *data vintages* as well as outcomes. Dossiers must use real-time vintages, for example WEO vintages rather than revised series, or the model can detect the mismatch with what it remembers. Recall probes should test whether the model reports revised or real-time values.
- **Didisheim, Fraschini & Somoza (2025)**, *Economics Letters*. Via survey: memorisation-driven predictability is stronger for market indices, lower-frequency data and larger models. — [survey](https://arxiv.org/html/2612.13003)
- **Shah et al. (2025)**, arXiv:2504.00042. Via survey: recall of firm revenues is better for prominent firms and recent periods. — [survey](https://arxiv.org/html/2612.13003)
- **Kathiravelu (2026)**, SSRN 6995518. Via survey: accurate recall of fundamentals does not necessarily improve forecasting or trading. — [survey](https://arxiv.org/html/2612.13003)
  - **Design:** Recall is necessary but not sufficient for a premium. This justifies measuring *both* recall (LAP) and the accuracy interaction rather than inferring bias from recall alone.
- **Chen et al. (2026), "Does Training on Future Data Pay? Look-Ahead Bias in Forecasting with Pretrained Models"** arXiv:2609.20554. Via survey: time-series foundation models trained on future data can do *worse* than PIT models on accuracy and economic value. — [arXiv PDF](https://arxiv.org/pdf/2609.20554)
- **"Look-Ahead Bias and Point-in-Time Modeling in LLM-Based Financial Forecasting: A Survey"** arXiv:2612.13003 (Dec 2026) [PRE]. Recommendations: evaluate case by case; do not rely on prompting; pair detection with mitigation; treat mitigation as risk reduction, not compliance; weigh the information lost to anonymisation. — [arXiv HTML](https://arxiv.org/html/2612.13003)

### Inferences
- The strongest design combines three components, each with a distinct identifying assumption:
  - A Gao-Jiang-Yan LAP × forecast interaction, as a cross-sectional estimator.
  - An Engelberg-style raw-minus-neutered gap, as an upper bound.
  - An admissible-model comparison (older-release ladder, or PIT models) plus a forward run, as point identification.
  Presenting them as bounds that converge would be a natural EC-style contribution.
- Sovereign crises sit in the high-bias corner on every gradient in the literature: annual frequency, country-level aggregates, salient and widely covered events, and large models. Expect the premium to exceed the 12–36% upper bound found for daily firm news.

### Gaps
- I found no paper applying these estimators to *sovereign* or *political* crisis forecasting (default, IMF programmes, coups). Sarkar & Vafa's elections task is the closest.
- I did not extract the coefficient magnitudes from Gao-Jiang-Yan (the abstract gives none) or the model list and numbers from Eliseev & Seleznev.

## Q2. Anonymisation / entity masking: does it remove the leak?

### Takeaway
Simple name replacement does not remove the leak. LLMs re-identify firms, quarters and years from context and numbers (GPT-4o: 85–100% firm identification, 93% quarter-year for Apple). Iterative, adversarially validated "neutering" with paraphrase can push identification to chance. It costs some signal, sometimes more than the bias it removes, and leaves sub-identification channels open.

### Cited Findings
- Lopez-Lira et al.: masked earnings calls are re-identified by GPT-4o at 85–100% (firm) and 93.2% (Apple quarter and year). Masking "fails because LLMs reconstruct entities and dates from minimal context". They recommend validating masking by checking that reconstruction fails *and* that skill remains, while noting that failed reconstruction does not prove absence of leakage. — [arXiv HTML v2](https://arxiv.org/html/2504.14765v2)
- **Engelberg, Manela, Mullins & Vulicevic, "Entity Neutering"** (SSRN 5182756, 2025) [PRE].
  - Method: an LLM iteratively masks and paraphrases, and an independent LLM tries to identify the firm after each round. The loop stops when identification fails.
  - Result on 500,000+ news articles: identification is about chance, and labels agree more than 95% of the time.
  - Iteration figures (from arXiv:2612.05165): 11.3% identification after step 1 → 0.11% after at most 9 steps; date identification 0.03%. — [survey](https://arxiv.org/html/2612.13003); [arXiv:2612.05165](https://arxiv.org/html/2612.05165v1)
- **Wu, Yang, Ying & Zhou, "Anonymization and Information Loss"** arXiv:2511.15364 (2025) [PRE]. Anonymising earnings calls removes economically meaningful signal, especially when numbers and firm-specific details are removed. The information loss can exceed the look-ahead effect. — [arXiv](https://arxiv.org/html/2511.15364v2)
- **Schreiter, Struve & Uhle (2026)**, *European Financial Management*. Via survey: M&A deal identification falls from 85.7% to 24.1% under stronger anonymisation, while prediction accuracy moves only from 64.4% to 63.7%. — [survey](https://arxiv.org/html/2612.13003)
- **Zhu et al. (2026)**, arXiv:2605.28359. Via survey: masking stock and date identifiers changes trading decisions and shifts explanations toward the supplied data. **Jeon & Lee (2026)**, arXiv:2603.17692. Via survey: useful signals remain after names and tickers are hidden. — [survey](https://arxiv.org/html/2612.13003)
- **"Named Entity Swapping for Metadata Anonymization in a Text Corpus"** arXiv:2505.21128 (2025). Replaces entities with plausible substitutes rather than placeholders, "data swapping" adapted to text. — [arXiv PDF](https://arxiv.org/pdf/2505.21128)
- **AgentDoxx: Agentic Re-identification of Anonymized Text with Web Search** arXiv:2610.05586 (2026). LLM agents can re-identify anonymised text end to end. Title and abstract only were seen. — [arXiv PDF](https://arxiv.org/pdf/2610.05586)

### Inferences
- **Design pitfalls for neutered dossiers:**
  1. Placeholders ("Country A", "[LEADER]") are not enough. Macro *numbers* such as inflation paths, reserve levels, spreads and IMF quota sizes are fingerprints. Jittering helps, but the jitter has to be large enough to break reconstruction (test it with an adversary). Structural cues also identify countries: region, colonial history, commodity mix, number of coups, a dollarisation episode.
  2. Validate with an adversarial re-identification loop, as in Engelberg et al. Report identification rates for country *and year* per dossier, and iterate (mask plus paraphrase) until both reach chance. Use the strongest available model as the adversary, ideally with web search (AgentDoxx).
  3. Consider entity *swapping* (a plausible real-looking surrogate country) rather than blank placeholders. Swapping keeps the text fluent and avoids a "this is an anonymised test" cue, but it risks importing the surrogate's history. Placeholders avoid that but are detectable.
  4. Neutering loses information. Report the raw-vs-neutered gap as an *upper bound* on the premium (Engelberg et al.), not as a point estimate. Show signal retention, for example by having the neutered dossier still predict outcomes in the forward sample.
- The ±2-year fake forecast dates are a "date channel" intervention analogous to date neutering. Use Engelberg's date-identification test (within ±k years) to confirm the model cannot recover the true year from the content.

### Gaps
- I found no study of country-level, as opposed to firm-level, de-anonymisation from macro panels. Whether jittered macro vectors are re-identifiable is untested in the literature, so the project would contribute evidence here.
- I did not verify the Engelberg et al. SSRN 5182756 page directly; the numbers come via arXiv:2612.05165 and the survey.

## Q3. Knowledge-cutoff detection and temporal knowledge

### Takeaway
Reported cutoffs are unreliable. Effective cutoffs differ by source and topic, models misjudge what they know about the past, and models misdate data releases. Verify cutoffs empirically, per topic, with recall-decay curves.

### Cited Findings
- **Cheng, Marone, Weller, Lawrie, Khashabi & Van Durme, "Dated Data: Tracing Knowledge Cutoffs in Large Language Models"** arXiv:2403.12958, COLM 2024 [PUB].
  - Method: estimate the "effective cutoff" by probing the model against time-versioned documents. Access to pretraining data is not required.
  - Finding: effective cutoffs often differ drastically from reported ones, because CommonCrawl dumps carry old data and deduplication misses semantic or near-duplicates.
  - Code: github.com/nexync/dated_data. — [arXiv PDF](https://arxiv.org/pdf/2403.12958); [GitHub](https://github.com/nexync/dated_data/)
- **Qian et al. (2026), FinDendro**, arXiv:2611.06808. Via survey:
  - On 2,226 dated facts, GPT-5 answers 76% correctly but claims to know only 38%.
  - Stating a historical date lowers *claimed* knowledge without lowering accuracy. — [survey](https://arxiv.org/html/2612.13003)
- **Kotawala (2026), NumLeak**, arXiv:2605.30393. Via survey: models can assign higher probability to correct historical values than they generate, so likelihood probes find more leakage than generation probes. — [survey](https://arxiv.org/html/2612.13003)
- **Liu et al. (2026), ExAnte** (EACL 2026). Via survey: defines a leakage rate for post-cutoff claims and flags forecasts suspiciously close to realised values. — [survey](https://arxiv.org/html/2612.13003)
- **FinCutBench** (arXiv:2611.11588) is a continually updated benchmark of the temporal limits of financial knowledge. **"Do Language Models Consistently Encode the Current Year?"** is arXiv:2608.15507. For both I saw titles only in search results. — [FinCutBench](https://arxiv.org/pdf/2611.11588); [2608.15507](https://arxiv.org/pdf/2608.15507)
- Crane et al.: models misstate data-release dates and believe unreleased data are available. — [Fed FEDS 2025-044](https://www.federalreserve.gov/econres/feds/total-recall-evaluating-the-macroeconomic-knowledge-of-large-language-models.htm)

### Inferences
- **Design: the older-release ladder.**
  - Do not use vendor-reported cutoffs. Estimate each model's effective cutoff *for crisis events specifically*: plot date-only recall accuracy of crisis occurrence by year and find the breakpoint.
  - FinDendro suggests self-reported knowledge understates recall. Use scored recall, ideally log-probability of the true outcome (NumLeak), not "do you know about X?".
- Use likelihood-based probes alongside generative ones. Compare log P("default") vs log P("no default") for a country-year with a placebo year, which gives more power than free-text recall.

### Gaps
- I did not verify the FinDendro, NumLeak or ExAnte originals; they are cited via the survey.
- I found no work on effective cutoffs for low-coverage countries (small African or Central Asian states). Effective cutoffs may lag for low-resource news.

## Q4. General contamination-detection methods (MIA, Min-K%, DE-COP, canaries) and reliability

### Takeaway
Black-box membership inference on LLM pretraining data is largely unreliable at the document level. Distribution-shift artefacts drive many reported successes, and "blind" baselines that never query the model match or beat published attacks. For an econ paper, task-specific recall probes and time-split designs are more credible than generic MIA scores.

### Cited Findings
- **Duan et al., "Do Membership Inference Attacks Work on Large Language Models?"** arXiv:2402.07841, COLM 2024 [PUB]. On Pythia models (160M–12B) trained on the Pile, MIAs barely beat random guessing in most settings. The causes are huge training sets with few passes per example and a fuzzy member/non-member boundary. — [arXiv HTML](https://arxiv.org/html/2402.07841v2)
- **Das, Zhang & Tramèr, "Blind Baselines Beat Membership Inference Attacks for Foundation Models"** arXiv:2406.16201 (2024) [PRE/workshop]. Blind attacks that never query the model outperform published MIAs on 8 datasets, because members and non-members are drawn from shifted distributions, such as different dates. — [arXiv](https://arxiv.org/html/2406.16201)
- **CheckMIABench** arXiv:2606.17464 (2026). With clean splits, no tested attack significantly beats AUC 0.5 on 70M–2.8B models. — [arXiv](https://arxiv.org/html/2606.17464v1)
- **"Exploring the limits of strong membership inference attacks on LLMs"** arXiv:2505.18773 (2025). LiRA with reference models does beat chance on pretrained LLMs, but per-sample decisions are unreliable. — [arXiv](https://arxiv.org/html/2505.18773)
- **Roy & Roy (2026), MemGuard-Alpha**, arXiv:2603.26797. Via survey: in a finance setting, MIA scores have near-chance discrimination after normalisation, and filtering trades on MIA scores does not improve risk-adjusted returns. — [survey](https://arxiv.org/html/2612.13003)

### Inferences
- **Design:** Do not rely on Min-K%, zlib or perplexity-ratio scores on dossiers as a contamination certificate. The dossiers are generated by the project and are not in pretraining data. The relevant "membership" is of the *event* (country X had crisis Y in year Z), and that is better captured by LAP-style recall probes.
- **Design:** The blind-baseline critique has a direct analogue here. If the probe sample is time-split, any "recall" signal may reflect a distribution shift between eras, for example more crises in 2008–2012. Include a blind baseline that predicts recall from metadata (year, region, coverage) without querying the model.
- The planted-article poisoning arm functions like a canary audit. I found no economics paper using planted articles, so this is novel. It should be framed against the canary or poisoning literature, which I did not search.

### Gaps
- I did not verify primary pages for Min-K% (Shi et al.), Min-K%++ or DE-COP (Duarte et al.) this session, so I cannot give verified IDs or numbers. They should be checked before citing.
- I found no economics or finance paper using planted documents or canaries, and I did not search the CS canary or poisoning-audit literature.

## Q5. Simulating counterfactual information sets ("pretend it is date X")

### Takeaway
Prompted cutoffs do not work. They suppress *direct* questions about post-cutoff facts but not causally related knowledge used in forecasts. On real forecasting questions they close only about 48% of the gap to true ignorance. Reasoning models produce cleaner-looking traces with *larger* leakage.

### Cited Findings
- **Gao et al., "Can Prompts Rewind Time for LLMs? Evaluating the Effectiveness of Prompted Knowledge Cutoffs"** EMNLP 2025 main (pp. 20777–20788), arXiv:2510.02340 [PUB]. Prompted cutoffs work when post-cutoff facts are asked about directly, but fail to induce forgetting of causally related knowledge. — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1049); [arXiv](https://arxiv.org/abs/2510.02340)
- **Li, Wang, El Lahib, Xia & Pi, "Simulated Ignorance Fails: A Systematic Study of LLM Behaviors on Forecasting Problems Before Model Knowledge Cutoff"** arXiv:2601.13717; IJCAI 2026 [PUB].
  - Setup: 9 models (3 reasoning), about 470 Metaculus questions (2023–25), Brier scores.
  - Gap: cutoff instructions close about 48% of the simulated-vs-true-ignorance gap, leaving about 52%.
  - Human control: humans show Δ ≈ 0.01 between splits, models about 0.13.
  - Cross-model check: on the same Q4-2024 questions, Brier is 0.136 for DeepSeek-V3.2 (pre-cutoff) vs 0.204 for GPT-5.1 (post-cutoff).
  - Reasoning models: larger gaps (0.086 vs 0.064 direct; 0.097 vs 0.067 CoT). Geopolitical questions show the largest gaps.
  - Recommendation: use only post-cutoff questions; do not trust clean traces. — [arXiv HTML](https://arxiv.org/html/2601.13717v1); [IJCAI](https://www.ijcai.org/proceedings/2026/650)
- **"Can LLMs Be Constrained to the Past?"** EMNLP 2026 main. It builds on Gao et al. and varies the cutoff per question. I saw the title and snippet only. — [ACL PDF](https://aclanthology.org/2026.emnlp-main.895.pdf)
- **Eliseev & Seleznev, "Fake Date Tests: Can We Trust In-sample Accuracy of LLMs in Macroeconomic Forecasting?"** arXiv:2601.07992 (Jan 2026, v2 Mar 2026), econ.EM [PRE]. A family of prompt-sensitivity tests, including two "fake date tests" that hold inputs fixed and change the stated date. "None of the modern LLMs tested … passed our first test." — [arXiv](https://arxiv.org/abs/2601.07992)
- Lopez-Lira et al., fake-cutoff experiments:
  - With a system prompt only claiming a pre-2010 cutoff, post-"cutoff" GDP MAPE was 0.05% with 98% directional accuracy and 1 refusal in 50. Full recall persists.
  - With both system and user prompts, there were 38 refusals out of 51, but the answered cases stayed accurate (MAPE 0.59%). — [arXiv HTML v2](https://arxiv.org/html/2504.14765v2)
- **"Auditing Future-Memory Use in Point-in-Time Language Agents"** arXiv:2610.18602 (2026). I saw the title only. — [arXiv PDF](https://arxiv.org/pdf/2610.18602)

### Inferences
- **Design:** The ±2-year fake forecast dates are essentially Eliseev & Seleznev's fake-date test applied to crises. Cite them as precedent and adopt their framing: under no leakage, forecasts should be invariant to the stated date, holding the dossier fixed. The geopolitical-gap result in Simulated Ignorance Fails predicts that civil war and coup questions will show the largest premium.
- **Design:** Never use "as of date X, ignore later knowledge" instructions as a mitigation, only as a treatment arm. Refusal rates under date instructions (Lopez-Lira) are an outcome to report, because refusals select on recognised events.
- **Design:** Do not use reasoning traces as evidence of compliance. Reasoning models leak more while looking cleaner.

### Gaps
- I did not extract Eliseev & Seleznev's specific test statistics or model list.

## Q6. Open / point-in-time model families for an older-release ladder or clean control

### Takeaway
There is now a set of PIT model families with dated checkpoints (ChronoGPT 1999–2024, DatedGPT 2013–24, PIT-4B, TiMaGPT, StoriesLM). They are small (≤ 8B) and trained on finance or news text, so capability confounds the comparison with large models. Fully open general models (OLMo 2, Pythia) have documented data and intermediate checkpoints, but those checkpoints are *training-step*, not *calendar*, checkpoints.

### Cited Findings
- **He, Lv, Manela & Wu, "Chronologically Consistent Large Language Models"** arXiv:2502.21206. Via survey: *Journal of Financial Economics* 2026 [PUB per survey].
  - Models: ChronoBERT (about 149M) and ChronoGPT (about 1.5B; a later version reportedly scales to 8B), with annual checkpoints 1999–2024. Weights are on Hugging Face (manelalab/chrono-gpt-v1-YYYYMMDD).
  - Results: Sharpe ratios are comparable to a much larger Llama model. The 1999 models saw only about 7B unique tokens.
  - Instruct version: ChronoGPT-Instruct, arXiv:2510.11677, finds at least 54–62% of apparent predictability survives without lookahead. — [arXiv](https://arxiv.org/abs/2502.21206); [HF](https://huggingface.co/manelalab/chrono-gpt-v1-20111231); [arXiv:2612.05165](https://arxiv.org/html/2612.05165v1)
- **Yan et al. (2026), "DatedGPT: Preventing Lookahead Bias in Large Language Models with Time-Aware Pretraining"** arXiv:2603.11838 [PRE].
  - Models: twelve 1.3B models with annual cutoffs 2013–2024 (per survey).
  - Look-ahead premium in news-return prediction: 40.1 bp (t = 10.98) for PIT-4B base, 7.7 bp (t = 3.13) for DatedGPT-base, 26.4 bp for DatedGPT-instruct, 12.2 bp for PIT-4B-FT. — [arXiv HTML](https://arxiv.org/html/2603.11838)
- **Kelly et al. (2026), "Scaling Point-in-Time Language Models"** NBER WP w35247; also arXiv:2607.11889 [PRE].
  - Model: GPT-2-style, about 4.2B parameters, trained on chronologically ordered FineWeb (about 1T tokens). Scaling narrows the gap to unrestricted models.
  - Checkpoint frequency is reported inconsistently: the survey says monthly 2013–2024, while an unofficial GitHub repo says annual. — [NBER](https://www.nber.org/system/files/working_papers/w35247/w35247.pdf); [arXiv](https://arxiv.org/pdf/2607.11889); [GitHub (unofficial)](https://github.com/DjoFE2021/Point-In-Time-LLM)
- **Drinkall, Rahimikia, Pierrehumbert & Zohren, "Time Machine GPT"** Findings of NAACL 2024, pp. 3281–3292; arXiv:2404.18543 [PUB]. TiMaGPT is a family of "nonprognosticative" GPT-2-scale PIT models trained on historical news and Wikipedia. Models and data are released. — [ACL](https://aclanthology.org/2024.findings-naacl.208); [arXiv](https://arxiv.org/abs/2404.18543v1)
- **Rahimikia & Drinkall (2024), FinText** (SSRN 4963618). Via survey: exposure to future data changes text representations but does not consistently improve downstream finance results. **Sarkar (2024), StoriesLM** (SSRN 4881024). Via survey: trained on 1900–1963 newspapers with yearly progressive training. **Lee et al. (2026), PALM**, arXiv:2609.30316. Via survey: a LoRA adapter on a frozen PIT model adds newer text. — [survey](https://arxiv.org/html/2612.13003)
- **OLMo 2** (arXiv:2501.00656) releases weights, full training data (olmo-mix-1124, dolmino-mix-1124), code, logs and thousands of intermediate checkpoints at 7B, 13B and 32B. **OLMo v1** (arXiv:2402.00838, ACL 2024) is built on Dolma with hundreds of checkpoints. **Pythia** releases code, checkpoints and data (the Pile). — [OLMo 2](https://arxiv.org/pdf/2501.00656); [OLMo](https://arxiv.org/html/2402.00838v4); [Ai2](https://allenai.org/olmo2)

### Inferences
- **Design:** A clean "admissible" control could be a ChronoGPT or DatedGPT checkpoint dated before each crisis. These models are probably too weak for structured six-way crisis forecasting from long dossiers. Use them for a *recall-sensitivity* contrast (does the signal change between ChronoGPT-2007 and ChronoGPT-2024 for the 2008–12 crises?), as in Engelberg's Chipotle example, rather than as headline forecasters.
- **Design:** For the older-release ladder of open-weight instruction models (Llama 2→3→3.1, Qwen 2→2.5→3, OLMo 1→2), estimate effective cutoffs empirically (Q3). The capability confound must be modelled. The Engelberg et al. and DatedGPT designs separate capability from bias by comparing pre-cutoff and post-cutoff performance gaps across the ladder (difference-in-differences). That is the estimator to copy.
- **Design:** OLMo or Dolma give the one setting where event membership in pretraining data can be *checked directly*, for example by counting mentions of "Argentina default 2001" in Dolma via infini-gram or WIMBD-style search tools. That would validate the LAP proxy against ground truth.

### Gaps
- I could not verify Apertus (Swiss AI) or Marin documentation, or whether they publish calendar-dated data snapshots. Search returned nothing.
- None of the open data documentation I found states explicit *calendar* cutoffs for OLMo, Dolma or Pythia. The Pile and Dolma composition dates need checking in their data cards.
- I did not verify whether ChronoGPT's JFE publication is final. The survey lists it as JFE 2026.
