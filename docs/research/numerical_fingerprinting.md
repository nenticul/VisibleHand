# Can we forecast without revealing a unique numerical fingerprint?

**Exploratory design, 15 December 2026.** This is an additional diagnostic. The locked prompts, label file, production analysis, preregistration and primary estimand are unchanged. No language model has been evaluated on these profiles.

## Proposed experiment

Instead of sending a disguised table for Argentina in 2001, ask for a forecast for every member of a small, fixed list of economic profiles. For example, one profile has economic stress at the 87.5th percentile and political stress at the 75th. The evaluator assigns each country-year to a profile privately and reuses the same six probabilities for every member. The forecasts can be sealed before the evaluator even loads the panel.

The previous [numeric lookup](neutering_fakedate.md) recovered the country in 80.6% of usable cases by matching altered governance values to reference records. It did not measure LLM recognition. An exact match on the new input reveals at most a group. Encryption in transit would still leave the model able to associate the numbers with an outcome. Here we control the information the forecast can depend on.

## Assignment without outcome data

For each year separately, use the same available macro inputs as the [tabular baselines](baselines.md). Compute fractional midranks $(r-1/2)/n$ among observed countries, with average ranks at ties and 0.5 for a missing component. Orient each input so that more stress means a higher rank.

- Economic stress averages ranks of weak growth, higher inflation and a lower current account balance as a share of GDP. Use the previous year's estimates in the IMF vintage available at the origin.
- Political stress averages ranks of lower World Bank political stability and the prior year's share of violent events in GDELT. The World Bank series is revised, so vintage leakage remains a separate concern.

Re-rank each average across countries to give $u_{it}\in[0,1]^2$. The eight fixed centres $z_j$ are the Cartesian product of $(1,3,5,7)/8$ and $(1,3)/4$. With $N=80$ countries and $m=8$ centres, solve the transportation problem at each origin

$$
\min_A\sum_{ij} A_{ij}\|u_{it}-z_j\|_2^2,\qquad
A_{ij}\in\{0,1\},\quad \sum_j A_{ij}=1,\quad \sum_i A_{ij}=N/m.
$$

Repeating each centre in $N/m$ slots reduces this to linear assignment. A minimum cost matching exactly minimises squared rank distortion subject to those capacities. The grid and indices are design choices. No optimality for forecast accuracy is claimed. Country sorting fixes input order at ties. Log the resulting local mapping if moving between solver versions.

## What is guaranteed

**Case-independent queries.** Query all public profiles, in the same order, in fresh contexts with a fixed model, decoder and repeat count. Send no case, filename, time, base rate, named twin, query count or feedback specific to the target. For a fixed experiment the input batch is constant before the local join, so its mutual information with the selected target is zero. This statement concerns the query transcript. A person who later learns which output was assigned to a case has additional information.

**If the assigned profile is observed.** Choose one of the $NT$ country-years uniformly, before filtering labels. Give the observer the entire mapping and the assigned code $J$. There are $k=N/m$ countries in each year for that code. Conditional on $J$, every one of the $kT$ pairs has probability $1/(kT)$. The year remains uniform. A country occurs at most $T$ times, so its probability is at most $1/k$, even if the year is given. The pair bound requires the year to be unknown. Any rule using only this code has the same bounds, including one with a perfect historical database and independent randomness.

For $T=26$ each code covers 260 country-years. The largest conditional pair probability is **1/260** (0.385%), the year probability is **1/26**, and the largest conditional country probability is at most **10%**. The optimal average country guess on this panel is **7.02%**. Country guessing from a uniform prior alone is 1.25%. These are identification probabilities, not probabilities of using memory.

**Alternative priors.** Given prior mass $\pi_i$ over cases and release matrix $Q_{ij}$, the exact probability of a successful optimal guess of attribute $a(i)$ is

$$
\sum_j\max_v\sum_{i:a(i)=v}\pi_i Q_{ij}.
$$

Within each column divide the winning mass by total column mass to obtain the maximum posterior. The implementation uses a uniform prior over the supplied subset. For example, when the observer also knows the crisis type and eligibility in the buffered performance sample, the worst pair posterior over the six types rises to 0.578%. If the observer is told the case is one of the eight scored coups, the average optimal pair guess rises to 62.5% and some codes identify a single case. Never reveal onset status, emit only crisis cases, or join additional profile grids on the same identifier and reuse the single-grid guarantee.

**Optional one-shot disclosure.** When a nonuniform prior is a concern and an assigned code must be disclosed, use generalised randomised response. For integer $r\ge1$, emit the assigned code with probability $r/(r+m-1)$ and each other code with probability $1/(r+m-1)$. For every output the likelihood ratio between any two inputs is at most $r$. This is $\log r$ local differential privacy for a single encoded case. A prior mass $p$ on any event can rise to at most $rp/(1-p+rp)$ by Bayes' rule. At $r=9$ the true code is emitted 9/16 of the time and the full-panel maximum country posterior falls to 5.625%. The draw uses the operating system's randomness. Reuse that draw. Independent rerandomisations compound leakage. This gives no database-level protection for all assignments when a panel row changes. The default experiment uses the deterministic private join.

## Why this matters for the economics

A model can still remember which profiles historically did badly. Bound the total score even if it knows every outcome. Fix the list of scored cells and require exactly one probability per profile and crisis type. For type $h$ and profile $j$, let $n_{jh}$ be the count and $s_{jh}$ the onsets. The optimal retrospective probability is

$$
p^*_{jh}=\operatorname{clip}_{[.001,.999]}(s_{jh}/n_{jh}).
$$

Empty groups contribute nothing. Indeed the derivative of the sum of log scores is $(s_{jh}-n_{jh}p)/(p(1-p))$. It changes from positive to negative at the observed rate, with one-sided optima for all-zero and all-one cells. Summing the resulting scores gives a sharp ceiling on any static profile-only rule, even a memoriser. For randomised response replace counts by their expected masses after the channel and choose the rule before the draws. This bounds the expected score. An adaptive rule fitted after seeing the draws is outside that calculation.

On the buffered panel the eight-profile ceiling is **−0.067073 nats per cell**, a gain of **0.006686** over a retrospective rule knowing only crisis type. This is a ceiling on total performance under the restriction. It cannot identify the memory premium. To bound that premium one also needs a lower bound on honest performance under the same information restriction. A smaller identity signal can reduce genuine forecasting skill too.

## Retrospective cost of compression

On 9,747 buffered cells from 2005–2025 with 142 onsets, refit the existing ridge logistic regression each year using earlier years only. Include type intercepts and no crisis history. Compare the two continuous stress ranks, or their two profile coordinates, against type intercepts alone. Each gain is a mean paired log score difference in nats. The two-way standard errors are descriptive. This is a probe of information retention using a refitted statistical model, which knows the origin of each training window. It is separate from the static eight-query experiment.

| Profiles | Cases per profile | Best country guess¹ | Gain | Two-way SE | Gain retained² |
|---|---:|---:|---:|---:|---:|
| 4 (2 × 2) | 520 | 4.81% | 0.002019 | 0.000708 | 58.4% |
| 8 (4 × 2) | 260 | 7.02% | 0.002320 | 0.000801 | 67.1% |
| 16 (4 × 4) | 130 | 10.58% | 0.002776 | 0.000745 | 80.2% |
| Continuous ranks | — | — | 0.003460 | 0.000862 | 100% |

¹ Average under the uniform full-panel prior, conditional on seeing the assigned code.

² Ratio to the gain of the continuous two-index model. It says nothing about the share of full-dossier or LLM skill retained. The eight-profile loss relative to continuous ranks is 0.001140 (paired SE 0.000433). These grids have been inspected retrospectively. Do not select one after observing LLM scores.

## Reproduction and safeguards

The [aggregate results](profile_audit.json) include the full-panel, buffered and known-onset checks. From the repository root with the archived macro sources available, run

~~~powershell
$env:PYTHONIOENCODING = 'utf-8'
~~~

~~~powershell
& .venv/Scripts/python.exe -I -c 'import os,sys; sys.path.insert(0,os.getcwd()); from crisisbench.analysis.profile_audit import main; main()'
~~~

The [audit](../../crisisbench/analysis/profile_audit.py) prints aggregate JSON. The [transform](../../crisisbench/transforms/profiles.py) exposes the following separate operations.

~~~python
from crisisbench.transforms import profiles
prompts = profiles.public_prompts()  # fixed, no panel access
# Collect and lock one six-probability response per prompt in this order.
# In the evaluator only, with the archived features and parsed answers:
mapping, ranks = profiles.encode(macro)
prediction = profiles.expand(mapping, answers)
~~~

Run this as an independent sensitivity analysis only after deciding how to lock outputs and record invalid responses. A missing profile invalidates the comparison. Never feed an individual forecast, outcome or class membership back to the model. The same prediction serves many cases, so the 2,080 assignments are not independent model draws. Evaluate real models separately for each fixed grid. Compare with the masked-table design descriptively. Changing the information set prevents attribution of the entire score difference to memory.

Related methods include [Domingo-Ferrer and Mateo-Sanz on microaggregation](https://crises-deim.urv.cat/uploads/publications/39.pdf) and [Kairouz, Oh and Viswanath on local differential privacy](https://jmlr.org/papers/v17/15-135.html). The balanced assignment and its finite-panel audit are applications to this benchmark.
