# Machine-learning and text-based early-warning models for sovereign, financial and political crises (2019 to Dec 2026)

Scope note: this covers about 30 searches and fetches done on 2026-12-14. "Verified" means the citation was confirmed from a primary or repository page this session. Numbers are given only where a fetched page reported them. Several PDFs (BoE/ECB Bluwstein et al., NBER) could not be text-extracted, so some headline numbers are missing and are listed under Gaps.

## 1. Sovereign default / fiscal / debt-crisis ML

### Takeaway
The best-documented ML sovereign-stress benchmark is IMF WP/21/150 (Hellwig 2021). It uses a 2-year-ahead onset target, a rolling time split and 188 countries. Random forest reaches about 0.77 AUROC for AE+EM, but only 0.55–0.58 for low-income developing countries (LIDCs). In LIDCs a naive country-specific historical crisis frequency (AUROC 0.70) beats every ML model on the 10-variable set. A base-rate / crisis-history baseline is therefore mandatory and hard to beat. Newer 2024–2026 sovereign ML papers are mostly preprints with optimistic AUCs (0.88–0.94) and should be treated with caution.

### Cited Findings
- **Hellwig, K.-P. (2021). "Predicting Fiscal Crises: A Machine Learning Approach." IMF Working Paper WP/21/150** (working paper, not peer-reviewed).
  - **Sample and labels:** 188 countries, crises 1980–2016, 418 episodes. The crisis label (Medas et al. 2018 IMF fiscal-crisis database) is a union of four criteria: (1) credit events, i.e. default or restructuring; (2) exceptionally large official financing, i.e. an IMF arrangement above 100% of quota with a fiscal objective, plus EU programmes; (3) implicit domestic default, i.e. high inflation or arrears; (4) loss of market access or yield spikes.
  - **Target and evaluation:** a crisis *start* in t+1 or t+2 (h=2). There are 15 rolling models for test years 2001–2015, each trained on data up to t−2 with hyperparameters re-tuned. Cross-validation drops observations within one year of the held-out year. Missing values are imputed with the training-sample median. The test set has 1,878 country-years, of which 301 are positive.
  - **Out-of-sample AUROC, 10 predictors:**

    | Model | AE+EM | LIDC |
    |---|---|---|
    | Logit | 0.697 | 0.553 |
    | Elastic net | 0.697 | 0.546 |
    | XGBoost | 0.750 | 0.530 |
    | Random forest | 0.772 | 0.577 |

  - **Out-of-sample AUROC, with median imputation:** random forest 0.777 (AE+EM) and 0.581 (LIDC).
  - **Heuristic benchmarks:** the country-specific historical average scores 0.750 (AE+EM) and **0.701 (LIDC)**. The pooled global average scores 0.36–0.38.
  - **Important features:** crisis history and log GDP per capita are top-3 in all ML models. External variables follow: current account, external gross financing needs, reserves and external debt. Demographics and bureaucracy quality also rank highly. Fiscal flow variables mostly fall outside the top 30. Public debt matters mainly when it is external.
  - **Design implication:** this is the single most directly comparable prior for our "sovereign default" and "IMF programme" targets. Note that its label merges both. Report the country-specific base rate as a baseline. Expect LIDC performance to be near chance for macro-only models. Use t−2 training cutoffs, purged cross-validation and onset (start) targets.
  - [IMF WP/21/150 (md)](https://www.imf.org/-/media/files/publications/wp/2021/english/wpiea2021150-print-pdf.pdf.md); [IMF landing page](https://www.imf.org/en/publications/wp/issues/2021/05/27/predicting-fiscal-crises-a-machine-learning-approach-50234)
- **Moreno Badia, M., Medas, P., Gupta, P., & Xiang, Y. (2020). "Debt Is Not Free." IMF WP/20/1** (working paper). It uses ML to screen a large pool of indicators. Public debt is the strongest predictor of fiscal crises, and the relationship is nonlinear.
  - **Design implication:** let the LLM see debt levels *and* external-debt composition. Nonlinear (threshold) effects favour tree baselines over linear logit.
  - [IMF WP/20/1](https://imf.org/-/media/Files/Publications/WP/2020/English/wpiea2020001-print-pdf.ashx); [RePEc](https://ideas.repec.org/p/imf/imfwpa/2020-001.html)
- **IMF WP/20/289** proposes ML early-warning systems for low-income countries (title and authors not extracted this session). **Hacibedel & Qu (2022), IMF WP/22/153** builds an ML EWS for systemic *corporate* distress, which is only tangential. [WP/20/289](https://imf.org/-/media/Files/Publications/WP/2020/English/wpiea2020289-print-pdf.ashx); [WP/22/153](https://imf.org/-/media/Files/Publications/WP/2022/English/wpiea2022153-print-pdf.ashx)
- **Adediran, M. & Bello, R. "Predicting Sovereign Debt Distress in Africa: A Machine Learning Early Warning System." SSRN abstract 7161378** (preprint).
  - 49 African countries, 2011–2023, walk-forward cross-validation.
  - Tuned gradient boosting with SMOTE reaches **AUROC 0.940** on 343 out-of-sample predictions. Training on event-only labels gives 0.881, so the labelling choice alone moves AUC by about 6 points.
  - **Design implication:** label definition (distress spells vs. onset events) changes AUC substantially. Report label-definition sensitivity, and do not compare our AUCs to papers with different labels.
  - [SSRN 7161378](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7161378)
- **"Forecasting Sovereign Debt Distress in Egypt Using a Machine Learning-Based Early Warning System"** (ResearchGate, unrefereed as far as found). Single-country XGBoost, 1990–2023, AUC-ROC 0.92. The split is unclear. [ResearchGate](https://www.researchgate.net/publication/398554577_Forecasting_Sovereign_Debt_Distress_in_Egypt_Using_a_Machine_Learning-Based_Early_Warning_System)
- **Tellimer (industry): "Two-Tier Probability of Sovereign Default Model."** It forecasts 12-month Eurobond default probability for EM/frontier sovereigns with a logistic regression and a gradient-boosted residual correction. It claims better calibration, but no AUC was visible.
  - **Design implication:** practitioners use "logit + boosted residual" hybrids, which is a reasonable strong baseline. [Tellimer](https://www.tellimer.com/articles/tellimer-s-two-tier-probability-of-sovereign-default-model-logistic-regression-with-gradient-boosted-residual-correction)

### Inferences
- Minimum sovereign-default and IMF-programme baselines:
  - the country-specific historical frequency (strong in LIDCs);
  - a logit on about 10 macro/external variables;
  - a random forest or XGBoost on the same variables.
- An LLM must beat the base rate *within the LIDC subgroup* to be interesting. Hellwig shows that ML fails to do so there.
- External-sector variables (reserves, current account, external debt, gross financing needs) and crisis history should be prominent in the dossier. IMF WEO forecast vintages cover most of these.
- Inference: AUCs of 0.9 or more in recent preprints likely reflect spell-type labels, autocorrelation or non-temporal splits (see Section 6). Do not present them as the bar to beat.

### Gaps
- No 2023–2026 IMF/BIS/ECB working paper specifically on ML sovereign *default* prediction was found in these searches. No Moody's or S&P ML studies were found.
- Fuertes & Kalotychou (2006/2007) and Savona & Vezzoli (2015, regression trees for sovereign default) were not verified this session. They are pre-2019; cite them only after checking.
- Hellwig does not discuss real-time (vintage) data. It only states that predictors use no future information.

## 2. Banking and currency crisis early warning

### Takeaway
The verdict is mixed and depends on the evaluation design.
- Beutel, List & von Schweinitz (2019) find that a **logit beats ML out-of-sample** in recursive (real-time-style) evaluation, despite ML's superior in-sample fit.
- Bluwstein et al. (BoE/ECB WP; 2023 journal version) find ML (especially random forest / extremely randomized trees) mostly beats logit on Jordà–Schularick–Taylor data. Credit growth and the yield-curve slope, both domestic and *global*, dominate the Shapley values.
- Fouliard, Howell & Rey show that online aggregation of 26 models predicts systemic crises 12 quarters ahead out of sample.

Our paper must use recursive, publication-lag-aware out-of-sample evaluation, the setting in which logit has historically been hard to beat.

### Cited Findings
- **Beutel, J., List, S., & von Schweinitz, G. (2019). "Does machine learning help us predict banking crises?" Journal of Financial Stability 45, 100693** (published; earlier Bundesbank DP 48/2018 and IWH DP 2/2019).
  - 15 advanced economies, about 45 years.
  - ML methods attain very high in-sample fit but are **outperformed by logit in recursive out-of-sample evaluations**. This is robust across performance measures, crisis definitions, preference parameters, sample lengths, variable sets and transformations.
  - Key predictors are credit expansions, asset price booms and external imbalances. Replication code is on GitHub.
  - **Design implication:** a well-specified logit is the baseline reviewers will expect. Show results under recursive (expanding-window) evaluation, not k-fold.
  - [Bundesbank DP](https://www.bundesbank.de/en/publications/research/discussion-papers/an-evaluation-of-early-warning-models-for-systemic-banking-crises-does-machine-learning-improve-predictions--770992); [IWH](https://iwh-halle.de/publikationen/detail/does-machine-learning-help-us-predict-banking-crises); [code](https://www.github.com/gvschweinitz/BLS_19_Does-Machine-Learning-Help-Us-Predict-Banking-Crises); [EconBiz record](https://www.econbiz.de/Record/does-machine-learning-help-us-predict-banking-crises/10012260182)
- **Bluwstein, K., Buckmann, M., Joseph, A., Kapadia, S., & Şimşek, Ö. "Credit growth, the yield curve and financial crisis prediction: evidence from a machine learning approach."** BoE Staff WP 848 (Jan 2020) and ECB WP 2614 (Nov 2021). EconPapers lists a 2023 journal article with the same title. The assignment brief says J. Int. Econ. 2023; the journal name was not independently confirmed in these results.
  - 17 countries, 1870–2016 (Jordà–Schularick–Taylor macrohistory).
  - ML models "mostly outperform logistic regression" in out-of-sample prediction and forecasting.
  - Shapley values show the most important predictors are **credit growth and yield-curve slope, domestic and global**. A flat or inverted curve is most worrying when nominal rates are low and credit growth is high, which is an interaction a linear logit misses.
  - The 2008 global financial crisis was mostly driven by *global* credit growth; the early-1990s crises by domestic credit.
  - **Design implication:**
    - Include global or cross-country aggregate features in the dossiers, not only own-country ones.
    - Shapley-based attribution for baselines is the accepted interpretability standard to compare LLM rationales against.
  - [BoE WP 848](https://www.bankofengland.co.uk/working-paper/2020/credit-growth-the-yield-curve-and-financial-crisis-prediction-evidence-from-a-machine-learning); [ECB WP 2614 (RePEc)](https://econpapers.repec.org/RePEc:ecb:ecbwps:20212614); [Bath portal (journal record)](https://researchportal.bath.ac.uk/en/publications/credit-growth-the-yield-curve-and-financial-crisis-prediction-evi-2/)
- **Fouliard, J., Howell, M., & Rey, H. (2021). "Answering the Queen: Machine Learning and Financial Crises."** BIS WP 926 (Feb 2021), NBER w28302, and CEPR DP15618 (the CEPR version adds V. Stavrakeva). Not confirmed as journal-published.
  - It uses **online machine learning / sequential prediction** to aggregate 26 models, including central-bank crisis models and ML models, for France, Germany, Italy and the UK.
  - It predicts systemic crises **three years (12 quarters) ahead out of sample**, with lower signal-to-noise ratios than prior literature.
  - **Design implication:** an online ensemble of baselines is a natural "strong statistical ensemble" competitor. We could also report an LLM-plus-baselines online aggregation.
  - [BIS WP 926](https://bis.org/publ/work926.htm); [NBER w28302](https://www.nber.org/papers/w28302)
- **Holopainen, M. & Sarlin, P. (2017). "Toward robust early-warning models: A horse race, ensembles and model uncertainty." Quantitative Finance 17(12)** (ECB WP 1900; arXiv 1501.04682). In a European banking-crisis horse race, kNN, neural nets and **ensembles** outperform conventional methods. Pre-2019 but foundational. [ECB WP 1900](https://ecb.europa.eu/pub/pdf/scpwps/ecbwp1900.hr.pdf); [arXiv](https://ar5iv.arxiv.org/html/1501.04682)
- **Ostrensky, V. P. & Frota, L. M. da (2023). "Early warning systems via machine learning: a study of currency crises." Economia Aplicada 27(3): 407–423, DOI 10.11606/1980-5330/ea189768** (published).
  - 25 countries, 1995–2020, an ensemble of ML models suited to time series.
  - It argues that **most published currency-crisis EWS report overly optimistic accuracy because they ignore autocorrelation or data publication lags**. With those controlled, its results are "more modest".
  - **Design implication:** this directly supports our point-in-time dossier design and is a citation for why real-time data matters.
  - [Economia Aplicada](https://revistas.usp.br/ecoa/article/view/189768)
- **Xu, Kinkyo & Hamori (2018)** combine random forests with a wavelet transform for EM currency-crisis prediction. They are cited in search results, but their numbers were not retrieved. [Kobe repository](https://da.lib.kobe-u.ac.jp/da/kernel/90005541/90005541.pdf)

### Inferences
- The ML-vs-logit verdict flips with the evaluation protocol: recursive and real-time favours logit, while cross-validation and long panels favour ML. Our paper should report both an expanding-window logit and tree ensembles under the *same* point-in-time protocol.
- Features with documented signal include:
  - credit growth (domestic and global);
  - yield-curve slope;
  - asset-price booms;
  - current-account and external imbalances;
  - reserves.
  WEO vintages cover only part of this; credit and yield-curve variables are not in WEO. That gap is worth noting as a limitation.

### Gaps
- Exact AUCs for Bluwstein et al. and Fouliard et al. could not be extracted, because the PDFs were not text-parsable by the fetch tool.
- The journal venue of Bluwstein et al. (J. Int. Econ. 2023) is per the brief and EconPapers' "2023 article" listing, but the journal name was not seen directly.
- No current documentation of the IMF Early Warning Exercise methodology was found (it is largely non-public).
- No 2024–2026 banking-crisis ML paper with new numbers was found in the time available.

## 3. Conflict and coup forecasting

### Takeaway
- The state of the art is probabilistic, evaluated live and out of sample. The VIEWS 2023/24 challenge (published JPR 2025) scored distributions of fatalities with CRPS, IGN and MIS, using pre-registered forecasts.
- Text-based conflict prediction is best established by Mueller & Rauh, who use topic models over millions of news articles fed into a random forest. Their key point is that onsets in previously peaceful countries are the "hard problem".
- Political-instability models (Goldstone/PITF, about 80% accuracy at a 2-year lead) degrade over time.
- Coup forecasting (CoupCast) relies on random-forest / regression ensembles with about 600 positive cases.

### Cited Findings
- **Hegre, H., Vesco, P., Colaresi, M., et al. (2025). "The 2023/24 VIEWS Prediction challenge: Predicting the number of fatalities in armed conflict, with uncertainty." Journal of Peace Research 62(6): 2070–2087, DOI 10.1177/00223433241300862** (open access; arXiv 2407.11045).
  - Forecasts monthly UCDP-GED "best" fatality counts at country-month and PRIO-GRID-month level as full predictive distributions.
  - 13 teams contributed 23–24 models. Scoring is CRPS (main), ignorance score and Mean Interval Score.
  - The true future window was July 2024 – June 2025, submitted in advance and evaluated live. Results are on a monthly-updated dashboard (predcomp.viewsforecasting.org).
  - **Design implication:**
    - Pre-registration plus live evaluation is the gold standard against leakage.
    - For rare binary onsets, use proper scoring rules (Brier/log) alongside AUC.
    - VIEWS benchmarks (e.g. historical or zero baselines) are the reference for the conflict arm.
  - [arXiv 2407.11045](https://arxiv.org/abs/2407.11045); [PRIO publication](https://www.prio.org/publications/14414); [PRIO project](https://www.prio.org/projects/2002)
- **Mueller, H. & Rauh, C. (2022). "The Hard Problem of Prediction for Conflict Prevention." Journal of the European Economic Association 20(6): 2440–2467** (published).
  - More than 4 million newspaper articles are summarised by an LDA topic model, and the topics feed a random forest for conflict risk.
  - Risk is plugged into a cost framework to choose the number of interventions.
  - The "hard problem" is onsets in previously peaceful countries, which are rare and poorly predicted by violence history.
  - **Design implication:**
    - Evaluate onset separately from incidence and continuation. Report performance on the subset with no recent conflict.
    - News text adds most value exactly where history is uninformative. This is our GDELT/Wikipedia hypothesis.
  - [RePEc](https://econpapers.repec.org/RePEc:oup:jeurec:v:20:y:2022:i:6:p:2440-2467.); [BSE page](https://bse.eu/research/publications/hard-problem-prediction-conflict-prevention); [CEPR DP13748](https://repec.cepr.org/repec/cpr/ceprdp/DP13748.pdf)
- **Mueller, H. & Rauh, C. (2018). "Reading Between the Lines: Prediction of Political Violence Using Newspaper Text." APSR** (venue per Cambridge supplementary-file URL S0003055417000570). Changes in news topic shares predict conflict onset 1–2 years ahead. [Cambridge supplement](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0003055417000570/resource/name/S0003055417000570sup001.pdf)
- **Mueller, H., Rauh, C., & Seimon, B. (2024). "Introducing a Global Dataset on Conflict Forecasts and News Topics." Data & Policy 6** (published; the working-paper version adds Fulin Guo).
  - Monthly forecasts at conflictforecast.org for 170+ countries and about 65,000 grid cells from January 2010.
  - The news-topic features are released publicly.
  - **Design implication:** this is a ready-made text-based statistical baseline and feature set for civil-war onset. It is compatible with our country-year setup after aggregation.
  - [DOAJ](https://doaj.org/article/d7b71cb6bf064b5293ff50fba098f5c5); [BSE](https://bse.eu/research/publications/introducing-global-dataset-conflict-forecasts-and-news-topics); [Janeway WP](https://www.janeway.econ.cam.ac.uk/working-paper-pdfs/jiwp2402.pdf)
- **Goldstone, J. A., Bates, R. H., Epstein, D. L., Gurr, T. R., Lustik, M. B., Marshall, M. G., Ulfelder, J., & Woodward, M. (2010). "A Global Model for Forecasting Political Instability." American Journal of Political Science 54(1): 190–208** (published; pre-2019 classic).
  - 1955–2003; separates instability from stability at a 2-year lead with **>80% accuracy (81.7%)**.
  - Regime type (partial democracy with factionalism) is the strongest predictor, ahead of economics, demography or geography.
  - The same model predicts both civil wars and democratic reversals.
  - [RePEc](https://ideas.repec.org/a/wly/amposc/v54y2010i1p190-208.html); [Harvard DASH](https://dash.harvard.edu/entities/publication/73120378-c06b-6bd4-e053-0100007fdf3b)
- **Bowlsby, D., Chenoweth, E., Hendrix, C., & Moyer, J. D. (2019/2020). "The Future is a Moving Target: Predicting Political Instability." British Journal of Political Science.**
  - Re-assessment of the PITF model: predictive power **varies substantially over time**. It peaked in the original 1995–2004 validation window and was relatively poor in recent years, and this is not explained by the Arab Uprisings alone.
  - **Design implication:** report performance by sub-period (e.g. 2000–09, 2010–17, 2018–25), not one pooled AUC. Structural drift is documented for political-crisis models.
  - [HKS page](https://www.hks.harvard.edu/publications/future-moving-target-predicting-political-instability)
- **CoupCast (One Earth Future → University of Central Florida, J. Powell).**
  - Monthly probability of a coup attempt per country, built on Powell & Thyne-type data and REIGN.
  - Reported architecture: random forest plus an ensemble of regressions combined via a GAM, with about 600 positive training examples (secondary sources).
  - After moving to UCF in December 2021, CoupCast was being updated for relaunch; its current status is unclear.
  - **Design implication:** there is no peer-reviewed CoupCast accuracy paper to beat. Use REIGN/Powell-Thyne features (coup history, leader tenure, regime type, elections) in a logit/random-forest baseline.
  - [OEF CoupCast](https://oefresearch.org/activities/coup-cast); [Arrested Dictatorship](https://www.arresteddictatorship.com/coupcast.html); [The Batch summary](https://www.deeplearning.ai/the-batch/coupcast-prediction/)
- **Ward, M. D. & Beger, A. et al. (2014). "Irregular Leadership Changes in 2014: Forecasts using ensemble, split-population duration models"** (arXiv 1409.7105). An ensemble of split-population duration models forecasting irregular leadership change, the precursor coup/ILC methodology. [arXiv](https://arxiv.org/pdf/1409.7105)
- **Newer VIEWS-challenge spin-off papers:**
  - "Forecasting Densities of Fatalities from State-based Conflicts using Observed Markov Models" (arXiv 2410.12374).
  - "Forests of Uncertaint(r)ees: tree-based ensembles to estimate probability distributions of future conflict" (arXiv 2512.06210).
  - "Conflict Forecasting via Conformal Prediction for Markov Processes" (arXiv 2604.25139).

  All are preprints, and their numbers were not retrieved. They show that tree ensembles and Markov models are the competitive statistical baselines in conflict forecasting. [2410.12374](https://arxiv.org/pdf/2410.12374); [2512.06210](https://arxiv.org/pdf/2512.06210); [2604.25139](https://arxiv.org/pdf/2604.25139)

### Inferences
- For civil-war onset, the baselines should be:
  - (a) conflict history / Markov-state;
  - (b) a random forest on structural plus lagged-violence features;
  - (c) ideally news-topic features à la Mueller & Rauh.
- An LLM result is publishable mainly if it helps on onsets in peaceful countries.
- Coups and civil wars need sub-period reporting because of documented drift (Bowlsby et al.).

### Gaps
- The final 2023/24 VIEWS challenge leaderboard (which teams beat the benchmarks, CRPS values) was not retrievable. The JPR 2025 article is pre-registration plus description; results are on the dashboard.
- Mueller & Rauh's exact AUCs (for all onsets vs. "hard" onsets) were not retrieved, because the abstract pages lacked numbers.
- No peer-reviewed coup-forecasting accuracy benchmark from 2019–2026 was found.

## 4. Text and news-based predictors (news sentiment, central bank communication, GDELT)

### Takeaway
There is documented but mostly in-sample or "with hindsight" evidence that news and official-text sentiment falls before financial crises. Robust out-of-sample evidence exists for conflict (Mueller & Rauh) and for bank distress from news (the ECB "Cassandra" system, IJF 2026). Evidence on central-bank communication as a crisis predictor is thin; one unverified study suggests it.

### Cited Findings
- **Nyman, R., Kapadia, S., Tuckett, D., Gregory, D., Ormerod, P., & Smith, R. (2021). "News and narratives in financial systems: Exploiting big data for systemic risk assessment." Journal of Economic Dynamics and Control** (PII S0165188921000543; the full author list is from memory, verify).
  - Text-mines Bank of England commentary, Reuters UK articles and broker reports.
  - Narrative sentiment gives, "with the benefit of hindsight", early-warning signs, including a sentiment fall before the euro-area sovereign crisis and shifts before the global financial crisis.
  - **Design implication:** BIS central-bank speeches and news can carry signal. The evidence is mostly in-sample, so our out-of-sample test is a contribution.
  - [UCL discovery PDF](https://discovery-pp.ucl.ac.uk/10127901/1/1-s2.0-S0165188921000543-main.pdf)
- **"Cassandra: An automated AI-based surveillance system to forecast bank distress from financial news." International Journal of Forecasting (2026), PII S0169207026000518** (ECB/SSM authors; published).
  - Uses only news sentiment (NLP/AI) for bank-level distress.
  - Its proof-of-concept reports an **out-of-time hit rate above 80%**.
  - **Design implication:** this is recent peer-reviewed evidence that news-only NLP models can produce out-of-time early warnings, though at bank level.
  - [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169207026000518); [Suomen Pankki slides](https://www.suomenpankki.fi/globalassets/bof/en/financial-stability/events/cassandra-an-automated-aibased-surveillance-system-to-forecast-bank-distress-from-financial-news.pdf)
- **"Reading between the lines: Quantitative text analysis of banking crises." Research in Economics 78(4), 2024** (published). It uses quantitative text analysis of banking crises; details were not retrieved. [RePEc](https://ideas.repec.org/a/eee/reecon/v78y2024i4s1090944324000644.html)
- **IMF WP/19/273 "News-based Sentiment Indicators"** (IMF working paper) builds news-sentiment indices for macro surveillance. [RePEc](https://ideas.repec.org/p/imf/imfwpa/2019-273.html)
- **"Analysing financial stability reports as crisis predictors with the use of text-mining"** (ResearchGate, 2023; venue unverified) and **"Identifying Financial Crises Using Machine Learning on Textual Data"** (ResearchGate, 2023; venue unverified). The latter reportedly finds central-bank communication sentiment useful for predicting banking crises; this was not verified. [RG 373044010](https://www.researchgate.net/publication/373044010_Analysing_financial_stability_reports_as_crisis_predictors_with_the_use_of_text-mining); [RG 368979106](https://www.researchgate.net/publication/368979106_Identifying_Financial_Crises_Using_Machine_Learning_on_Textual_Data)
- **Conflict text:** see the Mueller & Rauh entries in Section 3. Text predicts onset timing 1–2 years ahead.

### Inferences
- For our five text sources:
  - News-derived event counts (GDELT) and topic features have the best-documented out-of-sample value for conflict.
  - Central-bank speech sentiment has suggestive but weak evidence for banking crises.
  - Wikipedia revisions have no crisis-prediction literature found, which is a potential novelty but also leakage-prone (see Section 6).

### Gaps
- No peer-reviewed study was found that quantifies GDELT's out-of-sample value for coups, sovereign default or currency crises specifically.
- The search did not surface papers on BIS speech text predicting sovereign or currency crises.

## 5. LLMs applied to crisis or geopolitical forecasting (2024–2026)

### Takeaway
There is no peer-reviewed paper (found) that compares LLMs with statistical early-warning models on macro-financial crisis labels across countries. That gap is the paper's niche.
- On general forecasting benchmarks, top LLMs approach but trail superforecasters. ForecastBench (ICLR 2025): superforecasters' Brier 0.096 vs. the best LLM's 0.122–0.130 at the time.
- LLM conflict-forecasting papers (2025–2026) are arXiv preprints with qualitative or RAG-vs-parametric designs and few statistical baselines.
- Look-ahead bias is the central methodological threat. Several 2025–2026 papers show LLM "forecasting" gains vanish after the training cutoff.

### Cited Findings
- **Karger, E., et al. (2025). "ForecastBench: A Dynamic Benchmark of AI Forecasting Capabilities." ICLR 2025** (arXiv 2409.19839).
  - Superforecasters' overall Brier is **0.096**, the general public's **0.121**, and the best LLM's (GPT-4o) **0.130**. On the 200-question subset, Claude 3.5 Sonnet scores 0.122. Models without crowd forecasts do worse (0.136).
  - The benchmark is continuously updated with questions resolving after training cutoffs.
  - A later Forecasting Research Institute update (October 2025, reported via Good Judgment, a commercial source) gives superforecasters 0.081 vs. the best LLM (GPT-4.5) 0.101 on a difficulty-adjusted Brier.
  - **Design implication:** report Brier with comparisons to a human or crowd reference where possible. Use questions resolving after the model cutoff as the leakage-free test.
  - [arXiv 2409.19839](https://arxiv.org/pdf/2409.19839); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/ea74e45a229dac70b5b63b28d8934db6-Paper-Conference.pdf); [Good Judgment](https://goodjudgment.com/human-vs-ai-forecasts/)
- **"Evaluating LLMs on Real-World Forecasting Against Expert Forecasters"** (arXiv 2507.04562; preprint).
  - 464 Metaculus questions. o3 scores Brier 0.1352, ostensibly better than the human-crowd 0.149 reported by Halawi et al. (2024), but far worse than expert forecasters (median Brier 0.0225).
  - It explicitly warns that Brier scores are **not comparable across question sets**.
  - [arXiv HTML](https://arxiv.org/html/2507.04562v3)
- **Nemkova, A. P., Lingareddy, S. C., Ray Choudhury, S., & Albert, M. V. (2025). "Do Large Language Models Know Conflict? Investigating Parametric vs. Non-Parametric Knowledge of LLMs for Conflict Forecasting." arXiv 2505.09852** (preprint).
  - GPT-4 and LLaMA-2 predict conflict trends and fatalities for the Horn of Africa and the Middle East, 2020–2024.
  - It compares parametric-only with RAG (ACLED, GDELT, news summaries).
  - No statistical-baseline comparison or numbers appeared in the abstract.
  - **Design implication:** the closest LLM-conflict precedent. Our design (point-in-time dossiers, open weights, statistical baselines, 6 crisis types) is clearly more rigorous; cite it as motivation.
  - [arXiv](https://arxiv.org/abs/2505.09852)
- **Follow-ups (preprints; only reference lists were seen, findings not verified):**
  - "The Limits of LLM Forecasting: Parametric Knowledge Gaps Across Conflict Zones" (arXiv 2607.00018).
  - "What Drives LLM Self-Reflection? A Controlled Ablation of Uncertainty Routing in Armed Conflict Forecasting" (arXiv 2608.12322).

  [2607.00018](https://arxiv.org/pdf/2607.00018); [2608.12322](https://arxiv.org/pdf/2608.12322)
- **Li, M., Li, X., & Zhou, T. (2026). "When AI Navigates the Fog of War." arXiv 2603.16642** (preprint, March 2026).
  - A temporally grounded case study of the 2026 Middle East conflict, which postdates training cutoffs: 11 time nodes, 42 verifiable questions, information restricted to what was public at each node.
  - Qualitative findings: models are better in economically or logistically structured settings than in politically ambiguous multi-actor ones. No Brier or baseline numbers.
  - **Design implication:** this supports a hypothesis that LLMs may do relatively better on macro-financial crisis types than on coups and civil war. Test it by crisis type.
  - [arXiv](https://arxiv.org/abs/2603.16642)
- **"AIA Forecaster: Technical Report"** (arXiv 2511.07678) and **"Logically Consistent Accurate Forecasts"** (arXiv 2611.17735) are recent LLM-forecasting system papers surfaced by search; they were not read. [2511.07678](https://arxiv.org/pdf/2511.07678); [2611.17735](https://arxiv.org/pdf/2611.17735)
- **Look-ahead bias and memorisation:**
  - **Gao, Jiang & Yan, "A Test of Lookahead Bias in LLM Forecasts" / "Detecting Lookahead Bias in LLM Forecasts" (arXiv 2512.23847; preprint).** A statistical test of recall vs. reasoning. With Llama-3.3 on stock returns and capex, the LLM's amplified predictive power **disappears after the training cutoff**. [arXiv](https://arxiv.org/abs/2512.23847)
  - **"The Memorization Problem" (arXiv 2504.14765; preprint).** GPT-4o recalls the direction of quarterly GDP growth with near-identical accuracy before and after an artificial information cutoff, so prompt-level cutoffs do not stop recall. [arXiv](https://arxiv.org/html/2504.14765v2)
  - **Crane, Karra & Soto (2025). "Total Recall? Evaluating the Macroeconomic Knowledge of Large Language Models." Federal Reserve FEDS 2025-044** (working paper). LLMs know historical macro values, and look-ahead bias is a challenge. [FEDS PDF](https://www.federalreserve.gov/econres/feds/files/2025044pap.pdf)
  - **"DatedGPT: Preventing Lookahead Bias in Large Language Models with Time-Aware Pretraining" (arXiv 2603.11838; preprint).** 1.3B-parameter models with annual cutoffs 2013–2024. It shows a significant spurious performance premium in look-ahead-biased setups. [arXiv](https://arxiv.org/pdf/2603.11838)
  - **Design implication (critical):**
    - Our 2000–2025 backtest with open-weight LLMs is exposed to memorisation of crisis labels, e.g. "Argentina defaulted in 2001". Point-in-time dossiers do not fix this, as The Memorization Problem shows.
    - Required mitigations:
      - a post-cutoff holdout (country-years after each model's training cutoff);
      - anonymised or masked-country variants;
      - a memorisation probe (ask the model directly whether X had a crisis in year Y);
      - possibly time-cutoff models such as DatedGPT.

### Inferences
- To be credible at ACM EC, LLM-vs-baseline gaps should be reported separately for pre-cutoff and post-cutoff years. The literature predicts that pre-cutoff LLM advantages will be inflated.
- The absence of LLM papers on IMF-programme, sovereign-default or currency-crisis forecasting, despite searching, suggests the six-type panel is novel. This is an inference from search coverage, not proof.

### Gaps
- Halawi et al. (2024) "Approaching Human-Level Forecasting with Language Models" was not fetched directly; it was only cited via secondary sources.
- No LLM study using IMF WEO vintages, WGI or BIS speeches for crisis prediction was found.

## 6. Evaluation practice for rare events

### Takeaway
Consensus practice:
- recursive or rolling out-of-sample splits by time, with purging or embargo;
- onset targets that exclude or separately handle ongoing-crisis years;
- AUC as the headline discrimination metric, plus proper scoring rules (Brier, log/ignorance, CRPS for counts);
- a policy-loss / usefulness measure, in the signal-extraction tradition and as in Mueller & Rauh's intervention cost framework;
- benchmark heuristics (base rates, country averages);
- sub-period analysis for drift;
- publication-lag-aware data.

Studies that ignore autocorrelation or publication lags systematically overstate accuracy.

### Cited Findings
- **Purged rolling splits with real-time training cutoffs** (IMF WP/21/150): the target is crisis *start* within t+1..t+2, training uses data to t−2, cross-validation drops ±1 year around held-out years, and benchmarks include country-specific and global averages. [IMF WP/21/150](https://www.imf.org/-/media/files/publications/wp/2021/english/wpiea2021150-print-pdf.pdf.md)
- **Recursive out-of-sample evaluation reverses ML-vs-logit rankings** relative to in-sample fit, robustly across "performance measures… crisis definitions… preference parameters" (Beutel et al. 2019). [Bundesbank DP](https://www.bundesbank.de/en/publications/research/discussion-papers/an-evaluation-of-early-warning-models-for-systemic-banking-crises-does-machine-learning-improve-predictions--770992)
- **Ignoring autocorrelation or publication lags produces overly optimistic accuracy** in currency-crisis EWS (Ostrensky & Frota 2023). [Economia Aplicada](https://revistas.usp.br/ecoa/article/view/189768)
- **Label definition can move AUC by about 0.06** (Adediran & Bello: 0.940 vs. 0.881 with event-only labels). [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7161378)
- **Proper scoring of full predictive distributions** (CRPS, IGN, MIS) with pre-registered, live, out-of-sample windows (VIEWS 2023/24, JPR 2025). [arXiv 2407.11045](https://arxiv.org/abs/2407.11045)
- **Onset in peaceful countries is distinct from and much harder than incidence**, and the prediction should feed a cost-based intervention decision (Mueller & Rauh, JEEA 2022). [BSE](https://bse.eu/research/publications/hard-problem-prediction-conflict-prevention)
- **Performance drift across periods** (Bowlsby et al. on PITF). [HKS](https://www.hks.harvard.edu/publications/future-moving-target-predicting-political-instability)
- **Brier scores are not comparable across question sets**, so comparisons must be on identical country-year sets (arXiv 2507.04562). Reference point: always predicting 50% gives a Brier of 0.25. [arXiv](https://arxiv.org/html/2507.04562v3)

### Inferences (recommended protocol for our paper)
1. **Targets:** onset only, i.e. drop or mask country-years already in crisis, plus a post-crisis buffer (e.g. 1–2 years) for banking, currency and civil war. Report incidence separately if at all.
2. **Splits:** expanding window by year with a ≥1-year embargo. Add a post-LLM-cutoff holdout.
3. **Metrics:**
   - AUC-ROC plus PR-AUC, since base rates are low for coups and defaults and PR-AUC is more informative there.
   - Brier score and Brier skill score against a climatological (base-rate) forecast, and log score.
   - A calibration (reliability) plot.
   - A policy-loss / usefulness measure (signal-extraction literature; Mueller & Rauh cost framework).
4. **Baselines, required:**
   - global base rate and country-specific base rate (Hellwig shows the latter is strong);
   - logit on a parsimonious set (Beutel et al. show it is hard to beat recursively);
   - random forest or XGBoost (Hellwig, Bluwstein);
   - for conflict, lagged-violence or Markov baselines and the conflictforecast.org news-topic model;
   - optionally, online-aggregated ensembles (Fouliard et al.).
5. **Sub-group reporting:** AE/EM vs. LIDC; calendar sub-periods for drift; "hard" onsets (no crisis in the previous 5–10 years).
6. **Uncertainty:** block-bootstrap confidence intervals by country or year, and DeLong or paired tests for AUC differences. Inference: standard practice, as reflected by Hellwig's reported standard errors.

### Gaps
- No single verified source was found that quantifies PR-AUC vs. ROC-AUC disagreement for country-year crisis panels. The PR-AUC recommendation is standard ML practice, not sourced here.
- How the papers handle post-crisis bias (e.g. Bussière & Fratzscher 2006) could not be verified from fetched text. Bluwstein et al. reportedly exclude crisis and post-crisis years, but this was not confirmed because the PDF could not be parsed.
