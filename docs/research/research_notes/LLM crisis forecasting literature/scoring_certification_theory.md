# Scoring, testing and certifying forecasters that may have seen the answer: theory literature (2020 to Dec 2026)

Scope note: These notes come from about 16 search and fetch calls made on 2026-12-14. Every entry under "Cited Findings" was confirmed in this session: the paper exists and its venue or ID was checked. Where only the abstract or metadata was read, the entry says so. Canonical papers I did not re-verify this session are listed under "Gaps" as "to verify", not cited. "Implication" lines are my inferences for the EC paper ("Certifying Forecasters That May Have Seen the Answer").

## Q1. Proper scoring rules and elicitation: optimal and robust scoring rules, strategic or informed agents, calibration-based measures

### Takeaway
The EC/TCS literature from 2020 to 2026 optimizes scoring rules for *effort incentives* (Li-Hartline-Shan-Wu) and, more recently, for *truthfulness of calibration measures* (Haghtalab et al. 2024; Hartline et al. 2025; a 2026 impossibility result). None of it models a forecaster whose information is *illegitimate* (memorised outcomes). There, the "truthful" report is the contaminated one, and properness rewards it. This is the main conceptual gap the paper can claim: properness is necessary but cannot separate legitimate from illegitimate information.

### Cited Findings
- **Li, Hartline, Shan, Wu, "Optimization of Scoring Rules," EC '22 (ACM EC 2022), DOI 10.1145/3490486.3538338; arXiv 2007.02905.** A principal optimizes over proper scoring rules to maximize the payoff increase of a forecaster who exerts binary effort to refine a prior into a posterior. The paper characterizes optimal rules in simple settings, gives algorithms for complex ones, and shows that simple rules are approximately optimal. — [ACM DL](https://dl.acm.org/doi/pdf/10.1145/3490486.3538338); [arXiv](https://arxiv.org/pdf/2007.02905)
  - Implication: this is the closest EC template for "choose a scoring/certification rule to maximize a separation objective." Our w* problem can be framed the same way. The principal chooses a rule, here a backtest-versus-forward weight, to maximize the score gap between a legitimately skilled type and a contaminated type, subject to a power constraint. Cite as the methodological anchor and say how our objective differs: separating information *sources*, not incentivizing effort.
- **Hartline, Li, Shan, Wu, "Optimal Scoring Rules for Multi-dimensional Effort," COLT 2023, PMLR vol. 195; arXiv 2211.03302.** The paper identifies two simple families of scoring rules that guarantee constant-factor approximations to the optimal rule when effort is multi-dimensional. — [PMLR](https://proceedings.mlr.press/v195/hartline23a/hartline23a.pdf); [arXiv](https://arxiv.org/pdf/2211.03302)
  - Implication: "Memorisation" versus "reasoning" can be modelled as two effort or information dimensions. This paper is the natural citation if we argue that no single proper rule can reward one dimension and not the other.
- **Haghtalab, Qiao, Yang, Zhao, "Truthfulness of Calibration Measures," arXiv 2407.13979 (NeurIPS 2024 per the arXiv listing; confirm the venue in the final bib).** The paper shows that existing calibration measures are "far from being truthful": forecasters gain by misreporting. It introduces the Subsampled Smooth Calibration Error (SSCE), which is approximately truthful. — [arXiv](https://arxiv.org/abs/2407.13979)
- **Qiao & Zhao, "Truthfulness of Decision-Theoretic Calibration Measures," arXiv 2503.02384.** Decision-theoretic measures such as U-Calibration are not truthful. — [arXiv](https://arxiv.org/pdf/2503.02384)
- **Hartline et al., "A Perfectly Truthful Calibration Measure," arXiv 2508.13100.** Proposes the Averaged Two-Bin Calibration Error (ATB), which is perfectly and strictly truthful, sound and complete in the batch setting. — [arXiv](https://arxiv.org/html/2508.13100v3)
- **Lu, "Truthful Calibration Errors for Multi-Class Prediction," arXiv 2510.06388.** Extends truthful calibration errors to the multi-class setting. — [arXiv](https://arxiv.org/pdf/2510.06388)
- **"Truthful Calibration Measures for Sequential Prediction," arXiv 2608.21348 (2026).** Per the search summary, exact truthfulness is *incompatible* with completeness and soundness in sequential prediction, even for independent outcomes. The paper gives approximate-truthfulness reductions. I did not record the authors; I read only the search snippet. — [arXiv](https://arxiv.org/html/2608.21348v1)
  - Implication for the whole calibration-truthfulness line: if certification uses a calibration component, as it does through CORP reliability, we must say which measure we use and whether it is truthful. Truthfulness here protects against *hedging*, not against *leakage*. A contaminated model reporting its true (leaked) posterior is perfectly truthful. This is a clean way to position our contribution: "truthful ≠ legitimate."
- **"U-Calibration: Forecasting for an Unknown Agent," arXiv 2307.00168.** This is a decision-theoretic calibration notion. I believe the authors are Kleinberg, Paes Leme, Schneider and Teng (COLT 2023), but that comes from memory and was not checked this session. — [arXiv](https://arxiv.org/pdf/2307.00168)
- **"A Unifying Theory of Distance from Calibration," arXiv 2211.16886.** Defines a consistent distance from calibration. I believe the authors are Błasiok, Gopalan, Hu and Nakkiran (STOC 2023); that is from memory and not checked. — [arXiv](https://arxiv.org/pdf/2211.16886)

### Inferences
- Use the "truthful ≠ legitimate" framing. Every incentive result in this line takes the forecaster's information as exogenous and legitimate. Our model makes the *source* of information payoff-relevant to the principal: certification should reward ex-ante skill only. This is a new objective, not covered by Li et al. 2022 or the truthful-calibration papers.
- For rare events such as sovereign crises, the effort-optimal scoring framework suggests asking whether the Brier or log score maximizes separation between types at low base rates. This is a possible extension proposition.

### Gaps
- I did not verify recent work on scoring rules *specifically for rare events* (for example, weighted or threshold-weighted scores for tail events) in the EC venue. Gneiting-Ranjan-style threshold-weighted CRPS is older (pre-2020) and was not re-verified.
- Peer prediction, 2020–2026 (for example Schoenebeck & Yu; Kong's "determinant mutual information"), was not searched within budget. It is likely only tangentially relevant, because we observe outcomes.
- To verify: Neyman & Roughgarden, "Are you smarter than a random expert? The robust aggregation of substitutable signals" (EC 2022), which concerns robust aggregation. Not checked this session.

## Q2. Testing experts and manipulability (Foster-Vohra, Sandroni, Olszewski, Fortnow-Vohra) and recent work. Does any of it address forecasters with access to outcomes?

### Takeaway
The manipulability literature asks whether an *uninformed* (false) expert can pass a test designed for an informed one. Its key theorem is that a test resists manipulation only if it uses predictions contingent on data not yet observed. Our problem inverts the setup: the threat is an expert *over-informed* through leaked outcomes. The literature's remedy, tests that rely on *future* data, maps directly onto forward-only evaluation. I found no 2020–2026 paper in this line that models outcome leakage.

### Cited Findings
- **Pomatto, "Testable Forecasts," Theoretical Economics 16 (2021), 129–160, DOI 10.3982/TE3767.** Optimal tests are likelihood-ratio tests that compare the forecaster's predictions with those of a hypothetical Bayesian outside observer. Holding fixed the sample size and the type-I error level, some likelihood-ratio test is less manipulable than any other test. — [Wiley/TE](https://onlinelibrary.wiley.com/doi/full/10.3982/TE3767); [PDF](https://www.econometricsociety.org/publications/theoretical-economics/2021/01/15/Testable-forecasts/file/3767-29620-1-PB.pdf)
  - Implication: this is the closest recent econ-theory benchmark for "optimal test given type-I error." Our certification rule is a test with a fixed false-certification rate. We should relate the w* rule to Pomatto's likelihood-ratio optimality. Our forward component plays the role of the outside-observer comparison, and the contaminated type is a new alternative hypothesis.
- **Olszewski & Sandroni, "Manipulability of Future-Independent Tests," SSRN 1133107 (Econometrica 2008).** Tests that use only realized data ("future-independent") are manipulable; tests that resist manipulation "must make use of predictions contingent on data not yet observed." — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1133107)
  - Implication: this classical result is the natural theoretical ancestor of "forward-only evaluation is the only uncontaminated signal." Cite it and note the twist. In our setting, *backtest* data is the "already observed" set and is compromised by memorisation rather than by strategic randomization.
- **Foster & Hart, "Forecast Hedging and Calibration," Journal of Political Economy 129 (2021), 3447–3490; arXiv 2210.07169.** Introduces "forecast hedging": choosing forecasts so that the expected track record cannot get worse, which yields calibration. — [arXiv](https://arxiv.org/pdf/2210.07169)
- **Foster & Hart, "'Calibeating': Beating Forecasters at Their Own Game," arXiv 2209.04892;** also **"Calibrated Forecasts: The Minimax Proof," arXiv 2209.05863.** — [Calibeating](https://arxiv.org/pdf/2209.04892); [Minimax](https://arxiv.org/pdf/2209.05863)
- **"Proper Calibeating," arXiv 2605.26703 (2026).** I read only the title and link; authors and content were not checked. — [arXiv](https://arxiv.org/pdf/2605.26703)
  - Implication: calibration alone can be achieved by an uninformed forecaster (Foster-Vohra/Foster-Hart), so a calibration certificate certifies nothing about skill. Calibeating asks for improvement over a forecaster's own calibrated version. The analogue for us is that certification should demand *forward* score beyond a known-clean baseline. That is our forward component.
- **Stewart, "Nonmanipulable Bayesian Testing" (U. Toronto WP 360, 2009; JET 2011)** and **Feinberg, "Testing Multiple Forecasters" (WP)** surfaced as background. — [Stewart WP](https://www.economics.utoronto.ca/public/workingPapers/tecipa-360.pdf); [Feinberg](https://economics.sas.upenn.edu/sites/default/files/filevault/event_papers/Theory042520080.pdf)

### Inferences
- Novelty claim: the testing-experts literature has two types, informed (true) and uninformed (charlatan). We add a third, the *illegitimately informed* type, whose backtest likelihood beats the true expert's. Olszewski-Sandroni-style logic then says no backtest-only (future-independent) test can separate the illegitimate type from the true expert. This is a short, citable impossibility result that motivates w* > 0 on forward data.
- The search with 2022–2025 year terms returned nothing new in this econ-theory line. Recent activity has moved to TCS calibration (Q1).

### Gaps
- To verify: Fortnow & Vohra, "The complexity of forecast testing" (Econometrica 2009); Deb, Pai & Said, "Evaluating Strategic Forecasters" (AER 2018), which concerns career concerns and is highly relevant to reputation-driven forecasters; Olszewski's "Calibration and expert testing" handbook chapter. None was re-verified this session.
- No 2020–2026 paper found that models a forecaster with access to realized outcomes in the expert-testing framework.

## Q3. Evaluating AI under contamination from a mechanism-design angle: benchmark design as a mechanism, strategic gaming, certification and audits

### Takeaway
A small 2025–2026 literature models AI evaluation as a game between evaluator and developer. The main example is Truong, Wang, Haber & Koyejo at NeurIPS 2026: randomized or private evaluation aligns incentives at a variance cost. On statistical contamination detection, Oren et al. (ICLR 2024) give a type-I-error-controlled test. Classical econ test design under falsification (Perez-Richet & Skreta, Econometrica 2022) is the closest formal analogue to "certification when the agent can covertly manipulate the input." None combines identification of a memorisation premium with an optimal certification weight.

### Cited Findings
- **Truong, Wang, Haber, Koyejo, "Strategic Evaluation: Incentivizing AI Capability Coverage with Private Benchmarks," NeurIPS 2026 (poster).** I found no arXiv ID; there is a Stanford-hosted PDF. The model is a dynamic game between an evaluator and a model developer who holds private benchmarks the evaluator cannot see, which enables strategic task specialization. A search summary of the PDF reports two things. First, randomized evaluation works like a private benchmark and aligns incentives even with perfect contamination controls, at a variance cost. Second, repeated evaluation creates a trade-off between variance and growing misalignment. I could not parse the PDF text, so the theorems themselves are unverified. — [NeurIPS poster](https://neurips.cc/virtual/2026/poster/139431); [PDF](https://aimslab.stanford.edu/papers/Truong2026StrategicEvaluation.pdf)
  - Implication: **important for novelty; must cite.** Their variance-versus-alignment trade-off parallels our w* (backtest = low variance but gameable; forward = clean but high variance). Differentiate: they model capability coverage and task specialization; we model outcome leakage in forecasting, with identification and a power-based optimal weight.
- **Conitzer et al., "AI Testing Should Account for Sophisticated Strategic Behaviour," arXiv 2508.14927** (also hosted at cs.cmu.edu/~conitzer). Argues that AI testing should model the tested system as a strategic agent. I read only the title and link. — [arXiv](https://arxiv.org/pdf/2508.14927); [CMU PDF](https://www.cs.cmu.edu/~conitzer/AItesting.pdf)
  - Implication: a position-level citation for treating the evaluated model, or its developer, as strategic. It supports our mechanism framing.
- **Perez-Richet & Skreta, "Test Design under Falsification," Econometrica 90(3) (2022), 1109–1142, DOI 10.3982/ECTA16346.** An agent who wants approval can covertly falsify the state at a cost. Receiver-optimal tests use a stricter operational standard and give noncompliant states a positive approval probability to deter falsification. Falsification-detection technology lets the designer build implicit falsification costs into the test as signal devaluations. — [Econometrica](https://www.econometricsociety.org/doi/10.3982/ECTA16346); [UCL open access](https://discovery.ucl.ac.uk/id/eprint/10152422/)
  - Implication: **strong econ-theory anchor for the certification mechanism.** Contamination is covert "falsification" of the backtest signal. Recall probes and anonymisation are the "falsification-detection technology," and our down-weighting of backtest scores is a "signal devaluation." Cite it and consider mapping our w* rule onto their framework.
- **Oren, Meister, Chatterji, Ladhak, Hashimoto, "Proving Test Set Contamination in Black-Box Language Models," ICLR 2024 (Outstanding Paper Honorable Mention); arXiv 2310.17623.** Uses exchangeability. If the canonical ordering of a dataset is significantly more likely than shuffled orderings, the model must have seen it. The test has a provable false-positive rate of at most α, needs only log-probabilities, and found little evidence of pervasive contamination in public models. — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/46e624c244cff669223d488defd4e835-Abstract-Conference.html); [arXiv](https://arxiv.org/abs/2310.17623v1)
  - Implication: a precedent for type-I-controlled contamination *tests*. Our overidentification test is in the same spirit, but it targets *outcome* memorisation in forecasts rather than verbatim dataset memorisation, and it works without log-probabilities.
- **Cheng et al., "Position: Benchmarking is Broken – Don't Let AI be its Own Judge" (PeerBench), NeurIPS 2025 Position Paper Track; arXiv 2510.07575.** Proposes secret test sets, pre-committed test hashes, and validator reputation or slashing. This is a proposal, not a theorem. — [NeurIPS PDF](https://papers.neurips.cc/paper_files/paper/2025/file/693e00827fd44bdfca210801fe1e6439-Paper-Position_Paper_Track.pdf)
- Other 2026 items surfaced, read only as titles or snippets:
  - "The AI Evaluation Ecosystem," arXiv 2610.09296. In simulation, private holdouts do not always close the gap between score and user satisfaction. — [arXiv](https://arxiv.org/pdf/2610.09296)
  - "The Benchmark Ceiling… Political Economy of AI Capability Measurement," arXiv 2607.01254. — [arXiv](https://arxiv.org/pdf/2607.01254)
  - "BenchJack," arXiv 2605.12673. Scoring mechanisms are exploitable even when contamination is controlled. — [arXiv](https://arxiv.org/pdf/2605.12673)
- **Witkowski, Freeman, Vaughan, Pennock, Krause, "Incentive-Compatible Forecasting Competitions," Management Science 69(3) (2023), 1354–1374, DOI 10.1287/mnsc.2022.4410; arXiv 2101.01816; earlier version AAAI 2018.** A winner-take-all competition induces extreme reports. The Event Lotteries Forecasting mechanism (ELF) is incentive compatible, and under mild conditions no IC mechanism selects the most accurate forecaster with higher probability. I-ELF selects the best forecaster with probability approaching 1 as the number of events grows. — [INFORMS](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2022.4410); [arXiv](https://arxiv.org/abs/2101.01816)
  - Implication: certification is a *selection* mechanism. If certification is a threshold or tournament on scores, Witkowski et al. imply that the rule itself can induce distortion, such as extremization. Our w* rule should be shown to preserve incentive compatibility, or the paper should argue that LLM forecasters are non-strategic reporters and that the developer is the strategic party.
- **Monroe, Thilagar, Hsu, Frongillo, AAAI 2025.** Studies hedging and approximate truthfulness in traditional forecasting competitions and notes that "Simple Max" remains popular. Frongillo et al. (EC 2021) gave approximately truthful FTRL-based competitions. I did not retrieve the EC 2021 paper itself. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/33533/35688)

### Inferences
- The mechanism-design-of-evaluation space is active but young (2025–2026). The paper should present itself as the first to (i) target *outcome leakage in forecasting*, (ii) tie the mechanism weight to *identification and power*, and (iii) give a certification guarantee against a contaminated type. Truong et al. (NeurIPS 2026) is the most important neighbour to differentiate from.

### Gaps
- I could not extract Truong et al.'s theorem statements because the PDF did not parse.
- I did not search FAccT or AIES work on "AI audits as certification" (for example, Raji et al.'s audit frameworks) or the reusable-holdout or "ladder" literature (Blum & Hardt 2015; Dwork et al. 2015, pre-2020). Both are relevant to "forward-only" as a fresh holdout. To verify.
- "Delegation and Verification Under AI," arXiv 2603.02961, surfaced; its content was not checked.

## Q4. Identification and econometrics of LLM outputs: Ludwig-Mullainathan-Rambachan, prediction-powered inference, look-ahead bias tests

### Takeaway
There is now a fast-growing applied literature (2025–2026) on *detecting* look-ahead bias in LLM forecasts. Two papers are direct novelty threats:
- **Zhang & Stadie (TMLR, Nov 2026)** formally show that a passive backtest cannot separate leakage from skill. A known cutoff identifies leakage at the boundary, and a matched clean control identifies it globally and yields a leakage-adjusted score.
- **Gao, Jiang & Yan (arXiv Dec 2025)** detect lookahead via a recall-probe × forecast interaction.

Our identification propositions overlap heavily with both. The paper must cite both and differentiate on (a) multiple design-variation instruments with an overidentification test, (b) the re-identification correction for anonymisation, and (c) the mechanism and certification layer.

### Cited Findings
- **Zhang & Stadie, "Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted Scores," TMLR (11/2026); arXiv 2608.02985 (v1 4 Aug 2026, v2 10 Nov 2026).**
  - The standard pre/post-cutoff score gap is uninformative because recency mimics leakage: models know more about periods near their cutoff.
  - Leakage cannot be separated from skill using the backtest alone. A *known cutoff* identifies leakage at the training boundary; a *matched clean control* identifies it globally and gives a leakage-adjusted score.
  - Under a "convex-pull" model, leakage concentrates on outcomes that surprised the crowd and were well covered in training.
  - Validated with twin models carrying planted leakage. Frontier models show one cutoff-localized signature and no significant leakage at the tested boundaries in five models with positive naive gaps.
  - The abstract page does not mention anonymisation or fake dates.
  — [arXiv](https://arxiv.org/abs/2608.02985)
  - Implication: **the single biggest novelty threat to the identification half; must cite prominently.** Our non-identification result from backtest alone and our cutoff-based identification are anticipated by this paper. What remains distinct, pending a full-text check:
    - (i) several *distinct* instruments (anonymisation, fake dates, recall probes, cross-cutoff models, forward-only) and an *overidentification test* across them;
    - (ii) the correction when the forecaster can re-identify anonymised inputs;
    - (iii) the certification mechanism and w*;
    - (iv) the rare-event sovereign-crisis setting.
    The "recency mimics leakage" point should also become an explicit confounder in our cross-cutoff design.
- **Gao, Jiang, Yan, "Detecting Lookahead Bias in LLM Forecasts," arXiv 2512.23847 (v1 29 Dec 2025; v2 12 Jun 2026), q-fin.GN; preprint.** A date-only recall query per firm-date gives a "Lookahead Propensity" (LAP), the estimated probability that the model has absorbed the outcome. LAP is positive in-sample and near zero after the cutoff. A positive LAP × forecast interaction in an accuracy regression signals contamination. The paper is applied to news→returns and earnings calls→capex, and the interaction vanishes post-cutoff. — [arXiv](https://arxiv.org/abs/2512.23847)
  - Implication: our "recall probe" instrument is anticipated. Cite it as the empirical precursor of the recall-probe channel. Our contribution is to embed probes as one instrument among several, with formal identification conditions and a joint test.
- **Ludwig, Mullainathan, Rambachan, "Large Language Models: An Applied Econometric Framework," arXiv 2412.07031.** It is also an NBER WP, but the number was not re-verified. Per the search summary, random sampling from a well-defined corpus can eliminate training leakage by design, while non-random sampling can reintroduce it. — [arXiv](https://arxiv.org/pdf/2412.07031)
  - Implication: this is the canonical econometrics citation for a "no leakage" condition on LLM outputs used for prediction. Our propositions should state their leakage assumption in LMR's language and show what is identified when it *fails*.
- **"Lookahead Bias in Large Language Models: Measurement and Mitigation," arXiv 2612.05165 (Dec 2026; review).** Firm-identification rates from news are low (about 0.02% for small firms, 0.24% for large firms), but memorisation concentrates in prominent firms and extends to Treasury yields and macro series. I read only the snippet; the authors were not recorded. — [arXiv](https://arxiv.org/pdf/2612.05165)
  - Implication: memorisation of *macro series* supports the claim that sovereign crises, which are salient and prominent, are high-risk for leakage. Low re-identification rates bear on our re-identification correction.
- **"MemGuard-Alpha: Limits of Membership Inference for Detecting and Filtering Memorization-Contaminated Signals in LLM-Based Financial Forecasting," arXiv 2603.26797 (2026).** Argues that membership inference is limited as a contamination filter. — [arXiv](https://arxiv.org/pdf/2603.26797)
  - Implication: this supports our point that recall probes are *noisy* instruments and so need overidentification.
- **"Look-Ahead-Bench: a Standardized Benchmark of Look-ahead Bias in Point-in-Time LLMs for Finance," arXiv 2601.13770.** — [arXiv](https://arxiv.org/pdf/2601.13770)
- **"Who Saw It Coming? Historical Experience and the 2021 Inflation Forecast Failure," arXiv 2604.14467.** Persona-based differencing identifies the persona gap despite common training leakage, but the identification fails if personas trigger *differential recall*. — [arXiv](https://arxiv.org/pdf/2604.14467)
  - Implication: this is the same "differencing out common leakage" logic as our anonymised-versus-named contrast. Their failure condition (differential recall) is exactly our re-identification problem, so cite it as a parallel.
- **Prediction-powered inference: Angelopoulos et al., "Prediction-powered inference," Science 382 (2023), 669–674.** Confirmed only via a citing paper. Its relative **"Cross-prediction-powered inference," PNAS (2024), DOI 10.1073/pnas.2322083121**, builds on PPI. I believe the authors are Zrnic & Candès; that is from memory and was not checked. — [PNAS cross-PPI](https://www.pnas.org/doi/10.1073/pnas.2322083121)
  - Implication: PPI's "small clean labelled set + large ML-predicted set" structure maps onto our "small forward-only set + large backtest set." Our w* mechanism is essentially a PPI-style power-tuned combination in which the bias term is the memorisation premium. Cite PPI and PPI++, and state the analogy explicitly. A reviewer will raise it.

### Inferences
- The identification half of the paper is no longer novel in its basic form: "backtest alone cannot identify; a cutoff or clean control can." The defensible contributions are the multi-instrument overidentification, the re-identification correction, and the link from identified bias to optimal certification weight.
- The PPI-to-w* analogy is a strength. The optimal weight balances bias (memorisation premium, identified) against variance (forward sample), much as PPI++ tunes λ. Present it as an extension of PPI to adversarially biased predictors.

### Gaps
- Not read in full: Zhang & Stadie (whether they use anonymisation or fake dates), Gao-Jiang-Yan (formal assumptions), and LMR (exact leakage proposition).
- To verify (not checked this session): PPI++ (Angelopoulos, Duchi, Zrnic 2023); Egami et al., "Using imperfect surrogates for downstream inference" (NeurIPS 2023); Sarkar & Vafa, "Lookahead bias in pretrained language models"; Glasserman & Lin (2023) on GPT sentiment look-ahead; Lopez-Lira et al., "The memorization problem" (arXiv 2504.14765); He et al., "Chronologically consistent LLMs."

## Q5. Forecast comparison statistics: Diebold-Mariano, Giacomini-White, panels, sequential and anytime-valid comparison, score decompositions and CORP

### Takeaway
For forward-only certification, the most useful modern tools are:
- **anytime-valid forecast comparison** (Henzi & Ziegel, Biometrika 2022; Choe & Ramdas, Operations Research), which allows certification at data-dependent stopping times at some cost in power;
- **panel Diebold-Mariano tests** (Qu, Timmermann & Zhu, IJF 2024), which handle the common component across countries;
- **CORP reliability diagrams and their extensions** for calibration diagnostics.

### Cited Findings
- **Henzi & Ziegel, "Valid sequential inference on probability forecast performance," Biometrika 109(3) (2022), 647–.** E-values for testing whether one probability forecast beats another sequentially. They are finite-sample valid without distributional assumptions and valid under optional stopping, at the price of lower power. — [Biometrika](https://academic.oup.com/biomet/article/109/3/647/6375942)
- **Choe & Ramdas, "Comparing Sequential Forecasters," Operations Research, DOI 10.1287/opre.2021.0792; arXiv 2110.00115.** Confidence sequences for score differences that are valid at arbitrary data-dependent stopping times. Lag-h e-values are not e-processes, and a workaround exists. — [arXiv](https://arxiv.org/html/2110.00115)
  - Implication (both papers): forward-only certification is inherently sequential, since crises arrive over time. An anytime-valid version of the certification test, recertifying as new outcomes arrive, is a natural and cheap extension. The power loss they document feeds directly into the variance side of w*.
- **"Sequentially valid inference for probabilistic inflation forecasts," arXiv 2608.23064 (2026).** Applies e-value calibration tests to US, euro area and Swiss inflation forecasts. — [arXiv](https://arxiv.org/abs/2608.23064)
- **"Anytime-Valid Evidence for Prespecified Predictive Corrections," arXiv 2608.08174 (2026).** Read only as a title. It may be relevant to anytime-valid tests of a prespecified *correction*, such as our leakage adjustment. — [arXiv](https://arxiv.org/pdf/2608.08174)
- **Qu, Timmermann, Zhu, "Comparing forecasting performance with panel data," International Journal of Forecasting 40(3) (2024), 918–941, DOI 10.1016/j.ijforecast.2023.08.001.** Equal-predictive-accuracy tests for panels that use both the time and cross-section dimensions, including tests on subsets of time or clusters of units. An earlier draft stresses a common component in loss differentials. The application is IMF versus survey forecasts of GDP and inflation. Earlier version: CEPR DP 13746. — [RePEc/IDEAS](https://ideas.repec.org/a/eee/intfor/v40y2024i3p918-941.html)
  - Implication: **the right test for a country × year panel of crisis forecasts.** The common component (global crisis waves such as 2008 and 2020) is exactly the cross-sectional dependence that breaks naive pooled DM tests. Use this, or a cluster-by-time bootstrap, for the backtest-versus-forward comparison.
- **Dimitriadis, Gneiting, Jordan, "Stable reliability diagrams for probabilistic classifiers," PNAS 118 (2021), e2016191118.** This is the CORP approach (consistent, optimally binned, reproducible). It uses PAV isotonic regression and gives a CORP score decomposition into miscalibration, discrimination and uncertainty. I confirmed only the citation; the content is my characterization. — cited via [Gneiting & Resin, EJS 17 (2023) 3226–3286](https://projecteuclid.org/journals/electronic-journal-of-statistics/volume-17/issue-2/Regression-diagnostics-meets-forecast-evaluation--conditional-calibration-reliability-diagrams/10.1214/23-EJS2180.pdf)
- **Gneiting & Resin, "Regression diagnostics meets forecast evaluation: conditional calibration, reliability diagrams, and coefficient of determination," Electronic Journal of Statistics 17 (2023), 3226–3286, DOI 10.1214/23-EJS2180.** Gives asymptotic and Monte Carlo consistency bands for reliability diagrams. — [Project Euclid](https://projecteuclid.org/journals/electronic-journal-of-statistics/volume-17/issue-2/Regression-diagnostics-meets-forecast-evaluation--conditional-calibration-reliability-diagrams/10.1214/23-EJS2180.pdf)
  - Implication: the CORP decomposition lets us locate *where* the memorisation premium sits. Leakage should show up mainly in discrimination (resolution), not miscalibration, and especially for surprising outcomes, which matches Zhang & Stadie's convex-pull prediction. This is a testable auxiliary prediction for the overidentification section.

### Inferences
- Power for rare events is the binding constraint on w*. With sovereign crisis base rates of a few percent per country-year, the forward-period variance of Brier differences is large. Henzi-Ziegel and Choe-Ramdas quantify the price of anytime validity on top of that. The w* proposition should state its variance input in terms of the panel DM variance with a common time component (Qu-Timmermann-Zhu).

### Gaps
- Diebold & Mariano (JBES 1995) and Giacomini & White (Econometrica 2006) are canonical but were not re-verified this session. I found no 2020–2026 paper specifically on *power of forecast comparison tests for rare binary events*; that remains a gap our paper could fill with a simple power calculation.
- To verify: Dimitriadis, Gneiting, Jordan, Vogel, "Evaluating probabilistic classifiers: the triptych" (IJF 2024); Arnold et al. on CRPS decompositions and sequential e-values (2023).

## Q6. Has anyone already studied "certifying" or "auditing" forecasters with possible leakage? (Novelty check)

### Takeaway
I found **no paper that combines (a) identification of a memorisation premium from multiple design instruments, (b) an overidentification test, and (c) a certification or scoring mechanism with an optimal backtest-versus-forward weight that a contaminated forecaster cannot pass.**

The closest neighbours are:
- **Zhang & Stadie (TMLR 2026)**: identification and leakage-adjusted scores, but no mechanism;
- **Gao-Jiang-Yan (2025)**: a recall-probe detection test;
- **Truong et al. (NeurIPS 2026)**: a mechanism for private or randomized benchmarks, without forecasting leakage or identification;
- **Perez-Richet & Skreta (2022)**: test design under falsification, generic econ theory.

The novelty of the identification half alone is significantly eroded by Zhang & Stadie.

### Cited Findings
- Identification-only neighbour: Zhang & Stadie 2026 (TMLR) — [arXiv](https://arxiv.org/abs/2608.02985)
- Detection-only neighbour: Gao, Jiang, Yan 2025 — [arXiv](https://arxiv.org/abs/2512.23847)
- Mechanism-only neighbour, AI evaluation: Truong, Wang, Haber, Koyejo, NeurIPS 2026 — [NeurIPS](https://neurips.cc/virtual/2026/poster/139431)
- Mechanism-only neighbour, econ theory: Perez-Richet & Skreta, Econometrica 2022 — [Econometrica](https://www.econometricsociety.org/doi/10.3982/ECTA16346)
- Type-I-controlled contamination test, dataset-level: Oren et al., ICLR 2024 — [arXiv](https://arxiv.org/abs/2310.17623v1)
- Incentive-compatible forecaster selection without leakage: Witkowski et al., Management Science 2023 — [arXiv](https://arxiv.org/abs/2101.01816)
- The calibration-truthfulness line contains no leakage type: Haghtalab et al. 2024; Hartline et al. 2025; arXiv 2608.21348 — [arXiv](https://arxiv.org/abs/2407.13979)

### Inferences
- Recommended positioning sentence: "Prior work either identifies temporal leakage in LLM backtests (Zhang & Stadie 2026; Gao, Jiang & Yan 2025) or designs evaluation mechanisms robust to strategic developers (Truong et al. 2026; cf. Perez-Richet & Skreta 2022). We connect the two. We show which design variations identify the memorisation premium, how to test the identifying restrictions jointly, and how the identified premium and forward-sample power pin down a certification rule that no contaminated forecaster can pass."
- Before submission (Feb 2027), re-run an arXiv check for late-December 2026 and January 2027 preprints combining "leakage" and "certification" or "mechanism". The area is moving monthly; three of the closest papers appeared between Dec 2025 and Nov 2026.

### Gaps
- Full texts of Zhang & Stadie and Truong et al. were not read. The overlap assessment rests on abstracts and search summaries, and both should be read in full before finalizing the novelty claims.
- Not searched: SSRN or NBER finance papers on "certifying" quant or LLM strategies against backtest overfitting (for example, Bailey & López de Prado-style deflated Sharpe ratios). These could be relevant to the "backtest vs forward" weighting.
