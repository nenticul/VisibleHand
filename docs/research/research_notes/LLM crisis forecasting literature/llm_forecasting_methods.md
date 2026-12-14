# LLM Forecasting Benchmarks and Accuracy-Improving Methods (2024 to Dec 2026)

Scope note: These notes were compiled on 2026-12-14. Every item below with a URL was retrieved in this session, through an arXiv abstract page fetch or a search result snippet. Where only a search snippet was seen, the item is marked [snippet-only]. Items marked [abstract-verified] had their arXiv abstract page fetched directly. Venue status is given as found. Numbers are quoted only where a source stated them. Items recalled from memory but not re-verified this session are listed under Gaps, not under findings.

## 1. Benchmarks: design, leakage handling, scoring, baselines, and the LLM-vs-superforecaster gap

### Takeaway
The field has moved from static backtests (Autocast, Halawi et al. 2024) to live or rolling benchmarks (ForecastBench, Prophet Arena, KalshiBench, Metaculus FutureEval). Live benchmarks avoid leakage by construction, because questions resolve after the model's training cutoff. In late 2026 the best agentic systems are roughly level with superforecasters on the easier ForecastBench questions. The Metaculus bot team is statistically tied with Metaculus Pros (head-to-head -0.26, p=0.935, Summer 2026). However, LLMs still trail liquid prediction-market consensus on hard market questions (AIA Forecaster, Forecast-Dojo, Prophet Arena). Backtesting is now considered fragile because of "many forms of temporal leakage" (Paleka et al. 2025).

### Cited Findings

**Halawi, Zhang, Chen, Steinhardt (2024). "Approaching Human-Level Forecasting with Language Models." arXiv:2402.18563 (cs.LG). Preprint on the abstract page; see Gaps for the venue.** [abstract-verified]
- The system is a retrieval-augmented pipeline: search, generate, aggregate. It was tested on competitive-platform questions published after the models' knowledge cutoffs. "On average, the system nears the crowd aggregate" and in some settings surpasses it. The abstract page gives no Brier numbers. — [arXiv 2402.18563](https://arxiv.org/abs/2402.18563)

**Karger, Bastani, Yueh-Han, Jacobs, Halawi, Zhang, Tetlock (2024/2025). "ForecastBench: A Dynamic Benchmark of AI Forecasting Capabilities." arXiv:2409.19839. ICLR 2025 (peer-reviewed).** [snippet-only for numbers]
- In the ICLR paper, superforecasters scored Brier 0.076, the general public 0.096, and the best LLM (GPT-4o) 0.130. Superforecasters significantly outperform the top LLM. — [arXiv 2409.19839](https://arxiv.org/abs/2409.19839); [ICLR 2025 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/ea74e45a229dac70b5b63b28d8934db6-Paper-Conference.pdf)
- The leaderboard is updated nightly. Archived ICLR snapshots show GPT-4o and GPT-4-Turbo with a "superforecaster-with-news" prompt. — [ForecastBench ICLR leaderboard](https://www.forecastbench.org/assets/iclr2025/leaderboards/leaderboard_overall.html)
- Current leaderboard page: the rankings are "not finalized"; the human comparison groups "were last surveyed in July 2024"; and models enter the leaderboard 50 days after forecast submission. The tables did not render in my fetch, so I have no current scores. — [ForecastBench leaderboards](https://www.forecastbench.org/leaderboards/)

**Alur, Stadie, Kang, ... Sekhon (2025). "AIA Forecaster: Technical Report." arXiv:2511.07678 (cs.AI). Preprint.** [abstract-verified]
- The system combines agentic search over high-quality news, a supervisor agent that reconciles disparate forecasts, and "statistical calibration techniques to counter behavioral biases in LLMs."
- On ForecastBench it achieves "performance equal to human superforecasters."
- On a harder benchmark built from liquid prediction markets, it underperforms market consensus. An ensemble of AIA Forecaster plus market consensus beats consensus alone, which the authors read as evidence that the forecaster adds information. — [arXiv 2511.07678](https://arxiv.org/abs/2511.07678)
- The report itself calls ForecastBench "a relatively easy forecasting benchmark." [snippet-only] — [arXiv PDF 2511.07678](https://arxiv.org/pdf/2511.07678)

**"LLM-as-a-Prophet: Understanding Predictive Intelligence with Prophet Arena." arXiv:2510.17638. ICLR 2026 (peer-reviewed).** [snippet-only]
- Prophet Arena is a live benchmark from UChicago SIGMA Lab and Kalshi. It pulls unsettled Kalshi events, builds a shared context of retrieved news and market snapshots, and collects probabilistic predictions. After settlement it scores them with Brier and with "Average Return" from simulated betting.
- Main finding: many LLMs struggle to reach parity with market forecasts. — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/aec5e2847c5ae90f939ab786774856cc-Paper-Conference.pdf); [OpenReview](https://openreview.net/forum?id=Qj1ZcF42Gl); [arXiv v2](https://arxiv.org/pdf/2510.17638v2)

**Nel (2025). "Do Large Language Models Know What They Don't Know? KalshiBench: A New Benchmark for Evaluating Epistemic Calibration via Prediction Markets." arXiv:2512.16030. Preprint, Dec 17, 2025.** [snippet-only]
- The benchmark has 300 Kalshi questions that resolve after the models' training cutoffs, temporally filtered from a pool of 1,531.
- Five frontier models were tested and all are overconfident. The best-calibrated, Claude Opus 4.5, has ECE 0.120. GPT-5.2-XHigh, a reasoning model, has ECE 0.395 despite comparable accuracy.
- Only Claude Opus 4.5 beats the base-rate baseline, with Brier Skill Score 0.057.
- Calibration and accuracy are "largely decoupled." — [arXiv 2512.16030](https://arxiv.org/abs/2512.16030v1); [HTML](https://arxiv.org/html/2512.16030v1)

**Tao et al. (2025, rev. Jan 2026). "PROPHET: An Inferable Future Forecasting Benchmark with Causal Intervened Likelihood Estimation." arXiv:2504.01509. Preprint.** [snippet-only]
- The authors argue some benchmark questions are "inherently noninferable" from the available news. They filter questions with a Causal Intervened Likelihood (CIL) score to keep only inferable ones, each paired with news for retrieval. Data: github.com/TZWwww/PROPHET. — [arXiv 2504.01509](https://arxiv.org/abs/2504.01509v2)

**Paleka, Goel, Geiping, Tramèr (2025). "Pitfalls in Evaluating Language Model Forecasters." arXiv:2506.00723. Preprint.** [abstract-verified]
- The paper warns that claims of LLMs matching or beating humans need caution. It names two problem areas: trust in results, because of "many forms of temporal leakage," and extrapolation from benchmark performance to real-world forecasting. — [arXiv 2506.00723](https://arxiv.org/abs/2506.00723)
- Search snippet: Brier scores "over-emphasize performance on questions with a high base rate"; and on low-prior questions, "predicting the base rate results in better calibration than actually trying to predict." [snippet-only] — [arXiv PDF 2506.00723v1](https://arxiv.org/pdf/2506.00723v1)

**Wang, Wang, Deng (Oct 2026). "Benchmarking Forecasting Agents on Yesterday's Tomorrows" (FABench). arXiv:2610.40940. Preprint.** [abstract-verified]
- An automated pipeline generates and resolves questions for any past forecast date. The first release has 287 questions across 9 domains. Agents work in an "archive environment": an offline archive plus live web search that is "screened to prevent temporal leakage."
- Retrieval improves Brier for all 8 models in every retrieval setting. On the 54 questions linked to Polymarket, leading agents reach market consensus, and the best three score slightly above it. — [arXiv 2610.40940](https://arxiv.org/abs/2610.40940)

**Ye, Wang, ... Chava, Zhang (Sep/Oct 2026). "Forecast-Dojo: Replayable Environments for Benchmarking and Training LLM Forecasting Agents." arXiv:2609.28876. Preprint.** [abstract-verified]
- The environment has 1,568 Polymarket events split temporally into train and eval, plus 18.8M dated news articles.
- Across 12 models, research tools consistently help, but all models still trail historical market forecasts.
- A "belief notebook" carried across dates cuts research cost but does not consistently improve forecast quality. — [arXiv 2609.28876](https://arxiv.org/abs/2609.28876)

**Metaculus AI Benchmark / FutureEval (2024 to 2026). Practitioner reports, not peer-reviewed.**
- Q2 2025: 54 bot-makers forecast 348 questions. The Pro team beat the top-10 bot team (head-to-head -20.03, 95% CI [-28.63, -11.41], p=0.00001). The top baseline bot, using o3, placed 2nd of 96. — [LessWrong: Q2 AI Benchmark Results](https://www.lesswrong.com/posts/Surnjh8A4WjgtQTkZ/q2-ai-benchmark-results-pros-maintain-clear-lead); [Metaculus Q2 2025 winners](https://www.metaculus.com/notebooks/39140/winners-of-q2-2025-ai-benchmark-tournament/)
- Summer 2026 (posted 1 Dec 2026), on 97 shared questions: bot team vs Pros -0.26, 95% CI [-6.47, 5.96], p=0.935, which is not significant. Pros were better on 60/97 questions and took 6 of the top 10 individual places.
- Bot-team trend across seasons: Q3 2024 -11.3; Q4 2024 -8.9; Q1 2025 -17.7; Q2 2025 -20.03; Spring 2026 -1.25; Summer 2026 -0.26.
- The top bot (laertes) used a critic-debate loop with GPT models. The best same-prompt baseline bot was Claude Opus 4.8 + AskNews. — [LessWrong: FutureEval Summer 2026](https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains)

**FutureX.** It appeared in this session only as a cited live benchmark for LLM agents, named alongside ForecastBench, FutureBench and MIRAI, and as an evaluation target in AlphaBet (arXiv 2610.22684). I did not retrieve its primary paper. — [AlphaBet arXiv 2610.22684](https://arxiv.org/pdf/2610.22684) [snippet-only]

### Inferences
- **Design: leakage.** The literature's answer to leakage is either (a) live questions that resolve after the cutoff (ForecastBench, KalshiBench, Prophet Arena), or (b) an archive pinned to a date with screened retrieval (FABench, Forecast-Dojo, OpenForesight). Our backtest is 2000 to 2025, and every open-weight model has a cutoff after most of those outcomes. It therefore sits exactly where Paleka et al. say naive evaluation is untrustworthy. This strengthens the case for a certification framing ("may have seen the answer") rather than claiming clean backtest accuracy. The January 2027 forward run is the uncontaminated anchor, in the same spirit as ForecastBench and KalshiBench.
- **Design: baselines.** Every serious benchmark reports a base-rate or market baseline. KalshiBench shows only one of five frontier models beat base rate. We should report a Brier Skill Score against a country-crisis-type base rate and against a simple tabular early-warning model, not just raw Brier.
- **Design: human anchor.** We have no superforecaster or market anchor for crisis-years. The closest analogues are published IMF/WEO forecasts and existing early-warning models; these play the role "market consensus" plays in Prophet Arena and AIA.
- **Design: the ForecastBench gap.** The superforecaster gap there (0.076 vs 0.130 in 2024) has reportedly closed for the best agentic systems (AIA 2025). But AIA itself calls the benchmark easy, and LLMs still trail liquid markets. Do not expect raw open-weight models to beat strong structured early-warning baselines on hard, rare outcomes.

### Gaps
- I did not retrieve current ForecastBench leaderboard numbers (the tables did not render), so the current top Brier and the best open-weight entry are unknown.
- Halawi et al. Brier numbers (I recall system ~0.179 vs crowd ~0.149) and the venue were not verified this session. Treat them as unverified until checked against the PDF. I believe it appeared at NeurIPS 2024, but did not confirm this.
- Autocast (Zou et al., 2022, NeurIPS Datasets & Benchmarks, arXiv 2206.15474) was not re-verified this session. I did not retrieve FutureX's primary paper or numbers.
- I did not obtain AIA Forecaster's exact Brier numbers or component ablations; they are in the full PDF.
- I found nothing on "Evaluating LLMs on Real-World Forecasting Against Expert Forecasters" (arXiv 2507.04562) beyond its title. — [arXiv 2507.04562](https://arxiv.org/pdf/2507.04562)

## 2. Methods that improve accuracy: retrieval, ensembles and aggregation, calibration, fine-tuning and RL, reasoning models, prompting

### Takeaway
- **Retrieval:** the most consistently positive lever. It helps every model in FABench and Forecast-Dojo.
- **Ensembling:** helps, but with diminishing returns. A small learned pool beats large naive teams: in Metaculus, teams of 30+ bots did significantly worse than the top 10; in ForecastBench pools, adding more models did not consistently help.
- **Post-hoc calibration:** cheap, and often beats forecasting-specific fine-tunes (Beta-Bernoulli calibrator).
- **Outcome-based RL / fine-tuning of small open models (7B to 35B):** now produces models competitive with much larger or proprietary ones.
- **Reasoning models:** do not automatically improve calibration and can worsen it (KalshiBench).

### Cited Findings

**Retrieval**
- **FABench (arXiv 2610.40940):** retrieval improves Brier for all 8 models in every retrieval setting. — [arXiv 2610.40940](https://arxiv.org/abs/2610.40940)
- **Forecast-Dojo (arXiv 2609.28876):** research tools improve all 12 models. "Greater capture of new evidence" is associated with larger gains. — [arXiv 2609.28876](https://arxiv.org/abs/2609.28876)
- **AIA Forecaster:** agentic search over curated news is a core component. — [arXiv 2511.07678](https://arxiv.org/abs/2511.07678)

**Ensembles and aggregation**
- **Schoenegger, Tuminauskaite, Park, Tetlock (2024). "Wisdom of the Silicon Crowd: LLM Ensemble Prediction Capabilities Rival Human Crowd Accuracy." arXiv:2402.19379; Science Advances (DOI 10.1126/sciadv.adp1528, per the LSE repository).**
  - A 12-LLM ensemble on 31 binary questions was "not statistically different" from a crowd of 925 humans and beat a no-information benchmark.
  - LLMs showed acquiescence bias.
  - Exposing GPT-4 and Claude 2 to the human median improved accuracy by 17 to 28%, but simply averaging human and machine forecasts was better still. — [arXiv 2402.19379](https://arxiv.org/abs/2402.19379); [LSE Research Online](https://researchonline.lse.ac.uk/id/eprint/125626)
- **Peng, Luo, Chen, Tang (Sep 2026). "Two Heads Are Better Than One: Aggregating Weaker LLMs for Better Forecasts." arXiv:2609.33257. Preprint.** [abstract-verified]
  - Setup: 70 ForecastBench LLM forecasters in 16 comparison groups, each with more than 1,000 shared subquestions.
  - Learned linear pooling of a weaker pair matches or beats the strongest single model in 11 of 16 groups, and is within 5% of its Brier in all 16.
  - "Adding more models does not consistently improve performance." — [arXiv 2609.33257](https://arxiv.org/abs/2609.33257)
- **Metaculus Summer 2026:** a team of the top 8 bots had the best point estimate against Pros. Teams of 30+ bots did significantly worse than the top 10, so "increasing the size of a bot team does not automatically improve accuracy." — [LessWrong FutureEval Summer 2026](https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains)
- **AIA Forecaster:** a supervisor agent reconciles multiple forecasts of the same event. Combining with market consensus beats consensus alone. — [arXiv 2511.07678](https://arxiv.org/abs/2511.07678)

**Calibration**
- **Dai, Teehan, Torabian, Ren (May 2026). "Aligning LLMs with Human Uncertainty: A Beta-Bernoulli Calibrator for LLM Forecasting." arXiv:2605.27668. Preprint.** [abstract-verified]
  - Method: a post-hoc map from any model's point forecast to a Beta(α, β) distribution, supervised by binary outcomes and aggregated human forecasts.
  - Reported to give better calibration and accuracy than "traditional post-hoc calibration methods" and "models fine-tuned specifically for forecasting."
  - Its variance predicts error better than verbalized confidence. The abstract gives no effect sizes. — [arXiv 2605.27668](https://arxiv.org/abs/2605.27668)
- **arXiv 2607.08046 (probing internal representations for calibration).** Internal probes "substantially outperform" verbalized confidence on ECE. Verbalized confidence is roughly calibrated only below 0.5. [snippet-only; title and authors not verified] — [arXiv 2607.08046](https://arxiv.org/pdf/2607.08046)
- **KalshiBench:** reasoning enhancements degrade calibration (GPT-5.2-XHigh ECE 0.395 vs Claude Opus 4.5 ECE 0.120). — [arXiv 2512.16030](https://arxiv.org/abs/2512.16030v1)

**Fine-tuning and RL from resolved outcomes**
- **Turtel, Franklin, et al. (2025). "Outcome-based Reinforcement Learning to Predict the Future." arXiv:2505.17989. Published in TMLR, Nov 2025, per search results.** [snippet-level]
  - Setup: a 14B model (DeepSeek-R1-Distill-Qwen-14B) trained with outcome-only online RL. GRPO and ReMax were adapted to forecasting, with negative Brier as the reward.
  - Data: about 10k resolved Polymarket questions plus 100k synthetic prompts.
  - Result: reached frontier-scale accuracy, with better calibration and better simulated betting returns. The best model was a 7-run ReMax ensemble with guardrails. — [arXiv 2505.17989](https://arxiv.org/html/2505.17989v1)
- **Turtel et al. (2025). "LLMs Can Teach Themselves to Better Predict the Future." arXiv:2502.05253.** [title-only seen; contents not verified] — [arXiv 2502.05253](https://arxiv.org/pdf/2502.05253)
- **Chandak, Goel, Prabhu, Hardt, Geiping (Dec 2025 / Jan 2026). "Scaling Open-Ended Reasoning to Predict the Future." arXiv:2512.25070. Preprint.** [abstract-verified]
  - Data: OpenForesight, open-ended questions synthesized from daily news. An offline news corpus is used for both question generation and retrieval, to prevent leakage. Held-out test period: May to August 2025.
  - Result: OpenForecaster 8B (Qwen3 thinking) improves accuracy, calibration and consistency, and "matches much larger proprietary models." The abstract gives no numbers. — [arXiv 2512.25070](https://arxiv.org/abs/2512.25070)
- **Forecast-Dojo:** SFT of Qwen3-30B-A3B-Thinking-2507 on trajectories from Qwen3-235B-A22B-Thinking raised eval accuracy from 34.8% to 42.8%. — [arXiv 2609.28876](https://arxiv.org/abs/2609.28876)
- **AlphaBet (arXiv 2610.22684).** Outcome-based RL for agentic forecasting, where the policy learns to acquire evidence. Reports gains on Forecast-Dojo and FutureX. [snippet-only] — [arXiv 2610.22684](https://arxiv.org/pdf/2610.22684)
- **"Belief-State Management Meets Rubric Rewards for Agentic Forecasting" (arXiv 2611.27286).** Fine-tunes Qwen3.6-35B-A3B with PPO and GRPO. DeepForecaster-PPO is reported to have the best Brier among the agents evaluated on 229 resolved ForecastBench and 126 Polymarket questions. [snippet-only] — [arXiv 2611.27286](https://arxiv.org/pdf/2611.27286)
- **"Reinforcement Learning for LLM-based Event Forecasting" (arXiv 2606.15917).** [title-only seen] — [arXiv 2606.15917](https://arxiv.org/pdf/2606.15917)

**Prompting and other techniques**
- **"Prompt Engineering Large Language Models' Forecasting Capabilities" (arXiv 2506.01578).** [title-only seen; I recall it found most prompt tweaks yield small or no gains, but this was not verified] — [arXiv 2506.01578](https://arxiv.org/pdf/2506.01578)
- **Metaculus Summer 2026:** the top bot used a critic-debate loop. Makers reported that their worst losses came from code bugs, and the post does not isolate the effects of calibration or reasoning models. — [LessWrong FutureEval Summer 2026](https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains)
- **Wisdom of the Silicon Crowd:** anchoring on a human median improves LLM forecasts by 17 to 28%. — [arXiv 2402.19379](https://arxiv.org/abs/2402.19379)

### Inferences
- **Design: ensembles.** Use a small, fixed ensemble of 2 to 4 heterogeneous open-weight models pooled in logit or linear space, with weights learned on an early training window (e.g. 2000 to 2010). Avoid a large ensemble. Peng et al. 2026 and Metaculus 2026 both show diminishing or negative returns to size. Report each single model as well as the pool.
- **Design: calibration.** Post-hoc recalibration (Platt or logistic on logit(p), isotonic, or a Beta-Bernoulli style calibrator) fit on an earlier window and applied forward is cheap. The literature shows it beats forecasting-tuned models. For a certification paper, it must be fit only on data before each evaluation year (rolling-origin), or it becomes another leakage channel.
- **Design: RL or fine-tuning.** Turtel et al., OpenForecaster and Forecast-Dojo show 8B to 35B open models can be trained to near-frontier forecasting. But fine-tuning on resolved 2000 to 2025 crises would hard-wire the answers into the weights. If done at all, it must be a strict temporal split, and it is mainly relevant to the 2027 forward run. The likely better use of the literature here is as evidence that open-weight models are a credible choice.
- **Design: reasoning models.** Given KalshiBench, a reasoning variant (DeepSeek-R1, Qwen3-thinking) may be no better calibrated than its non-reasoning base. Run both as a factor if compute allows.
- **Design: retrieval agent.** The retrieval-agent condition is well supported as an accuracy lever. Its leakage risk is the main concern, and FABench's "screened live search" is the closest template. A frozen, date-stamped corpus (as in Forecast-Dojo and OpenForesight) is safer than live search for 2000 to 2025.

### Gaps
- I found no verified numbers on extremizing or logit pooling specifically for LLM forecasts in 2024 to 2026. The AIA report likely contains them, but only the abstract was retrieved.
- I did not verify whether self-consistency (sampling k times and taking the mean or median) helps forecasting.
- Prompting-technique results (arXiv 2506.01578) were not verified.
- No paper found this session gave a clean reasoning-vs-non-reasoning Brier comparison on matched questions, beyond KalshiBench's calibration result.

## 3. Rare events, base rates, and elicitation formats

### Takeaway
LLM forecasters are systematically overconfident. Brier and calibration metrics behave badly at low base rates: Brier is dominated by high-base-rate questions, and predicting the base rate can beat genuine prediction on calibration. Few models beat a base-rate baseline at all (1 of 5 in KalshiBench). Verbalized confidence is poorly calibrated relative to internal probes or post-hoc calibrators. I found no 2024 to 2026 paper that directly studies LLM forecasting of rare macro or political crises.

### Cited Findings
- **Pitfalls in Evaluating Language Model Forecasters (arXiv 2506.00723):** Brier "over-emphasize[s] performance on questions with a high base rate." On low-prior questions, predicting the base rate gives better calibration than attempting real prediction. [snippet] — [arXiv 2506.00723v1](https://arxiv.org/pdf/2506.00723v1)
- **KalshiBench (arXiv 2512.16030):** all 5 frontier models are overconfident. Only one beats base rate (BSS 0.057), and calibration and accuracy are decoupled. — [arXiv 2512.16030](https://arxiv.org/abs/2512.16030v1)
- **Wisdom of the Silicon Crowd (arXiv 2402.19379):** LLMs show acquiescence bias, a tendency to predict "yes" too often. That bias pushes probabilities up on rare events. — [arXiv 2402.19379](https://arxiv.org/abs/2402.19379)
- **Probing internal representations (arXiv 2607.08046):** verbalized confidence is roughly calibrated only below 0.5. Probes on hidden states give much lower ECE. [snippet-only] — [arXiv 2607.08046](https://arxiv.org/pdf/2607.08046)
- **Beta-Bernoulli Calibrator (arXiv 2605.27668):** verbalized forecasts tend to be overconfident. The calibrator's variance predicts error better than verbalized confidence. — [arXiv 2605.27668](https://arxiv.org/abs/2605.27668)
- **"Can LLMs Predict the Future? A Brier Score Analysis of Prediction Markets" (arXiv 2609.32885):** about 3,000 binary Polymarket questions. It tests whether models beat an empirical base-rate reference within each stratum. [snippet-only; results not retrieved] — [arXiv 2609.32885](https://arxiv.org/pdf/2609.32885)

### Inferences
- **Design: scoring.** Crisis-year base rates are low (often under 5% per country-year for coups or civil war onset), so raw Brier will be dominated by the base rate. Report:
  - Brier Skill Score against a base rate by crisis type, and optionally by region
  - log score
  - a precision-recall or AUC-type discrimination metric
  - calibration (reliability plots, ECE) per crisis type

  Report these separately per type rather than pooled, which is the Paleka et al. caution.
- **Design: base-rate anchoring.** Acquiescence and overconfidence bias suggest LLMs will over-predict crises. Possible mitigations, as hypotheses to test rather than established results:
  - give the base rate explicitly in the dossier
  - recalibrate post hoc per crisis type
  - elicit as "probability out of 100" with an explicit reminder of the reference class
- **Design: elicitation.** Since we run open weights locally with vLLM, we can extract both verbalized JSON probabilities and token-level probabilities. Examples: the logprob of "Yes"/"No", or the distribution over numeric tokens. Hidden-state probes are also possible. The 2607.08046 snippet suggests probes and token or log-probabilities may be better calibrated than verbalized numbers. Comparing these formats is a cheap, novel robustness check. Probes, however, need training labels, so the same temporal-split caution applies.

### Gaps
- I found no study of LLM forecasting of sovereign default, currency or banking crises, coups, or civil war onset specifically. The economics early-warning literature (non-LLM) was out of scope.
- I did not verify any paper comparing JSON-verbalized against token-logprob probabilities on forecasting questions specifically. The probing paper's full title and authors were not retrieved.

## 4. Open-weight model results vs frontier closed models

### Takeaway
Off-the-shelf open-weight models generally trail frontier closed models on forecasting benchmarks. However, 2025 to 2026 work shows small open models (Qwen3 8B to 35B, DeepSeek-R1-Distill-14B) fine-tuned or RL-trained on resolved questions reach parity with much larger or proprietary models. Among untuned open models, Forecast-Dojo reports GLM-5 strongest and DeepSeek-V3.2 benefiting substantially from tools. Metaculus notes that open-weight bots routed via OpenRouter may be understated because of provider variance.

### Cited Findings
- **Outcome-based RL (arXiv 2505.17989):** DeepSeek-R1-Distill-Qwen-14B with RL reached "frontier-scale accuracy." — [arXiv 2505.17989](https://arxiv.org/html/2505.17989v1)
- **OpenForecaster 8B (arXiv 2512.25070):** matches "much larger proprietary models." A search snippet adds that it was competitive with GPT-OSS-120B and DeepSeek-R1, but this was not confirmed on the abstract page. — [arXiv 2512.25070](https://arxiv.org/abs/2512.25070)
- **Forecast-Dojo (arXiv 2609.28876):** Qwen3-30B-A3B SFT on Qwen3-235B trajectories raised accuracy from 34.8% to 42.8%, but all models still trail markets. A search snippet adds that GLM-5 was the strongest open-weight model and DeepSeek-V3.2 gained substantially from research tools, but the abstract page did not confirm this. — [arXiv 2609.28876](https://arxiv.org/abs/2609.28876); [HTML v2](https://arxiv.org/html/2609.28876v2)
- **Belief-State / Rubric Rewards (arXiv 2611.27286):** Qwen3.6-35B-A3B with PPO gave the best Brier among the agents evaluated. [snippet-only] — [arXiv 2611.27286](https://arxiv.org/pdf/2611.27286)
- **Metaculus Summer 2026:** open-weight models via OpenRouter "were not pinned to a provider, so their scores may understate their ability." The best open-source bot, nostreambot, was 14th but used mixed models. — [LessWrong FutureEval Summer 2026](https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains)
- **Peng et al. (arXiv 2609.33257):** pooling two weaker ForecastBench models can match the strongest individual model. This is relevant if the strongest models are closed and the available ones are open. — [arXiv 2609.33257](https://arxiv.org/abs/2609.33257)

### Inferences
- **Design: framing.** Restricting to open-weight models is defensible: forecasting-tuned open models now reach parity, and pooling weaker models can match the strongest one. The paper can cite these to pre-empt the reviewer objection "why not GPT-5 or Claude?".
- **Design: reproducibility.** Running locally with pinned weights and vLLM avoids the provider-variance problem Metaculus flags for OpenRouter. This is a methodological advantage worth stating.
- **Design: model selection.** Qwen3 (thinking and non-thinking), DeepSeek-R1 distills, GLM, and GPT-OSS are the open families most used in the 2025 to 2026 forecasting literature. Choosing among them eases comparison with these papers.

### Gaps
- I did not retrieve open-weight entries or scores on the current ForecastBench leaderboard.
- I found no head-to-head table for Llama, Gemma, Mistral or OLMo forecasting performance from 2025 to 2026. OLMo matters especially because its fully documented training data could support contamination analysis. No forecasting paper using OLMo was found this session.

## 5. Structured, tabular and numeric data in text prompts for forecasting

### Takeaway
I found little direct 2024 to 2026 evidence on LLM forecasting from mixed tabular and text dossiers like ours. The closest items are an ECB Survey of Professional Forecasters combination study and causal and temporal structure methods, all seen only as search titles or snippets.

### Cited Findings
- **"Can LLM Improve for Expert Forecast Combination? Evidence from the European Central Bank Survey" (arXiv 2506.23154).** [title-only seen] — [arXiv 2506.23154](https://arxiv.org/pdf/2506.23154)
- **"CHAIN: Calibrated LLM Forecasting via Causal-Temporal Hypergraph Inference" (arXiv 2609.36689).** [title-only seen] — [arXiv 2609.36689](https://arxiv.org/pdf/2609.36689)
- **Forecast-Dojo:** belief state carried across dates (a structured memory) cuts cost but does not improve quality. This is weak evidence that more structured context does not automatically help. — [arXiv 2609.28876](https://arxiv.org/abs/2609.28876)

### Inferences
- **Design: tabular baseline.** Absent strong evidence that LLMs extract signal from numeric tables (WEO forecasts, WGI scores, GDELT counts) better than a tabular model, include a logistic or gradient-boosted early-warning baseline on the same numeric features. Also test LLM + tabular pooling, analogous to "LLM + market consensus beats consensus" in AIA.

### Gaps
- I did not search the LLM time-series literature (e.g. LLMTime, Time-LLM, numeric-tokenization studies); budget was exhausted. A follow-up search should target "LLM numerical reasoning tables forecasting" and macroeconomic-forecasting-with-LLM papers, such as recent work on LLMs as SPF-style forecasters.
- I did not verify any of the arXiv IDs above with 2026 prefixes (2605 to 2611) beyond the ones marked [abstract-verified]. The [snippet-only] and [title-only] items need a check against arXiv before citation in the paper.
