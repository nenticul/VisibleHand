# Evaluating crisis forecasts with few years after training

**Exploratory method, 15 December 2026.** [Code](../../crisisbench/analysis/rare_events.py) · [aggregate results](rare_events.json) · [tests](../../tests/crisisbench/test_rare_events.py). The comparisons below use two statistical baselines. No language model results have been opened. This analysis leaves the proposed primary implant test, secondary ladder support rules and the locked pipeline unchanged.

## What one default tells us

Ethiopia was the sole default among 74 eligible countries in 2023. A forecaster that assigns the same probability to all 74 gives Ethiopia a 1/74 chance of being the defaulter, conditional on there being exactly one. A forecaster assigning Ethiopia 10% of that conditional probability earns an advantage of $\log(0.10\times74)=2.00$ nats over the uniform allocation. The 10% is illustrative. We never give the model the number of defaults. This is one observation about the identity of the defaulter. It cannot supply 73 independent trials.

For the short window, split the original score into the probability of the crisis count and the probability of where the crises occurred given that count. For the long window, compute the smallest lead consistent with specified limits on how much the earlier forecasts could have benefited from hindsight. Keep both windows visible. A large historical sample cannot identify future performance without restrictions.

## A reversal in the benchmark

Refit the expanding ridge logit and compare it with the shrunk country history forecast. Apply the two-year same-country, same-type buffer before selecting years. Use the original score clipping and all eligible paired forecasts. Positive totals favour the regression. The dates are scenarios, independent of any fitted recall break.

| Evaluation window | Forecasts | Onsets | Informative year–type sets | Count gain | Location gain | Total log gain |
|---|---:|---:|---:|---:|---:|---:|
| 2005–25 | 9,747 | 142 | 73 | +12.170 | +33.508 | +45.678 |
| 2023–25 | 1,362 | 19 | 10 | +3.084 | −1.005 | +2.079 |
| 2024–25 | 905 | 7 | 6 | −0.427 | −0.884 | −1.311 |
| 2025 | 456 | 2 | 2 | −0.130 | −2.190 | −2.320 |

All entries are total natural-log units, rounded independently. The last three windows overlap. A 2025 cutoff has no later observations. In 2023–25 the 19 onsets comprise eight IMF programmes, five currency crises, three civil wars, two defaults, one coup and no banking crises. The location gain includes −4.938 for IMF programmes and +2.726 for currency crises. There is no banking location evidence. The different signs across windows make extrapolation particularly risky.

The regression wins overall in 2023–25 despite doing worse at identifying affected countries in aggregate. The sample can distinguish these questions even when it cannot settle which forecast will do better next year. The estimates are retrospective and descriptive. The same historical release and revision caveats as in [the baselines](baselines.md) apply, including revised WGI inputs.

## 1. Conditional allocation and the exact score split

Within a year and type, let $A$ be the set of countries with an onset, $k=|A|$, $p_i$ the clipped forecasts and $w_i=p_i/(1-p_i)$. A convenient forecast distribution on sets is

$$
Q_p(A\mid k)=\frac{\prod_{i\in A}w_i}{Z_k(w)},\qquad
Z_k(w)=\sum_{|B|=k}\prod_{j\in B}w_j .
$$

Write the original total binary log score as

$$
S_p(A)=
\underbrace{\log\left[Z_k(w)\prod_i(1-p_i)\right]}_{\text{count}}
+\underbrace{\log Q_p(A\mid k)}_{\text{location}}.
$$

**Proof.** Multiply the two factors inside the logs. The normalizer cancels, leaving the product of realized-outcome probabilities. The identity is algebraic on any observed panel, including correlated crises. Interpreting these factors as the forecaster's actual joint beliefs requires the independent Bernoulli construction or an explicit submission of that distribution. Marginal forecasts alone do not identify joint beliefs. Count and location are diagnostics of the resulting factorization.

Multiplying every clipped odds value in a block by the same constant leaves $Q$ unchanged. So a common intercept error in that block drops out of location. When $k=0$ or $k=n$, the location log score is zero and the whole score is retained in count. The conditional score is strictly proper for the distribution on sets, insensitive to the common odds scale. Keep the original proper binary score for marginal incentives. Never pay on location alone.

Compute $Z_k$ by starting at $Z_0=1$, all higher coefficients zero, and updating $Z_j\leftarrow Z_j+w_i Z_{j-1}$ in descending order for each country. The implementation uses log space and the smaller of the event set and its complement. Complexity is $O(n\min(k,n-k))$ for a nondegenerate block.

## 2. How much history can withstand hindsight?

Let $G$ denote the observed total log-score advantage over a fixed reference across **all** years and $u_i$ the candidate's clipped probability of the realized outcome. Fix a scenario cutoff $c$. Leave all later forecasts unchanged. Suppose that in at most $b$ earlier country-years the odds of each realized outcome may have been inflated by up to a factor $\Gamma\ge1$. There are up to six forecasts in a country-year. Set $\epsilon=0.001$.

**Sharp lower bound on the realized honest advantage.** For each early dossier $d$ form

$$
D_d(\Gamma)=\sum_{i\in d}\min\left\{
  \log(u_i/\epsilon),\ \log[1+(\Gamma-1)(1-u_i)]
\right\}.
\qquad
G_{\min}(b,\Gamma)=G-\sum_{j=1}^{b}D_{(j)}(\Gamma)
$$

where the damages are ordered largest first and padded with zeros.

**Proof.** The smallest permissible honest probability is $\max\{\epsilon,u_i/[u_i+\Gamma(1-u_i)]\}$. Subtracting its log from $\log u_i$ gives the summand. All these adverse endpoints can hold simultaneously under the stated box restrictions. Exchanging a lower-damage dossier for a higher one never raises the resulting score. This proves sharpness within the box. A shared forecasting rule or additional structure may tighten it. With arbitrary changes use only the first term. With all dossiers eligible, monotonicity permits bisection for the break-even factor. An unrestricted single-cell budget uses the same formula with singleton groups.

For the baseline demonstration with 2022 as the last potentially exposed year, 1,439 earlier dossiers are eligible. A 10% odds advantage everywhere still leaves at least **22.085** of the original 45.678 nats. The break-even factor is **1.1976** if the advantage can be spread across all earlier dossiers. With a factor of two, at least **38 dossiers** would be needed. With unrestricted changes down to the floor, just **two dossiers** could suffice. If the entire sample through 2025 is eligible, the diffuse break-even factor falls to **1.1686**. These are deliberately adverse perturbations of a statistical forecast. They measure fragility, with no inference that the regression remembered anything.

The factor applies to **odds**, separately in the direction of the realized answer, including non-events. It is not a percentage-point change, a fraction of memorized cases or a measured training effect. The historical claim concerns the same realized panel. A hypothetical honest forecast of any skill could be hidden by unrestricted exposure. Without a defensible budget, publish the curve and leave honest performance unresolved.

## 3. Exact sensitivity of location and sequential evidence

A single change to a forecast affects the conditional probability of every competing set. Subtracting individual binary gains would give the wrong location bound. Instead let $B$ count arbitrary changes to earlier **cells**, holding the reference fixed.

For each year–type block and each local budget $h$, enumerate the feasible splits of $h$ changes between onsets and non-onsets. Set the largest onset forecasts to $\epsilon$ and the smallest non-onset forecasts to $1-\epsilon$. Recompute the normalizer for each split and keep the least log probability.

**Why this is exact.** The derivative of $\log Q_p(A\mid k)$ with respect to $\log w_i$ equals $1\{i\in A\}-Q_p(i\in B\mid k)$, hence the endpoint direction. Within an outcome class, permuting forecasts leaves the objective unchanged. At a fixed split, replacing a larger onset forecast leaves a componentwise smaller sorted vector of remaining onset forecasts. The reverse holds for non-onsets. This proves the ordering. Extra changes can always be left unused. Across independent decision sets with cost curves $f,g$, the minimum sum is $\min_{j=0}^h[f(j)+g(h-j)]$. This budget recursion uses no stochastic independence.

For the baseline example the worst full-period location gain is +5.828 nats under three earlier arbitrary cell changes and −3.109 under four. These changes weaken the candidate. The existing [ranking experiment](ec27/experiment.tex) strengthens the other forecast. The two questions have different counterfactuals.

### A prospective test with only a few years

For a frozen candidate $p$ and reference $q$, let $R_{ts}=Q_p(A_{ts}\mid k_{ts})/Q_q(A_{ts}\mid k_{ts})$. With $m$ fixed crisis types use

$$
E_T=\prod_{t\le T}\left(\frac1m\sum_{s=1}^m R_{ts}\right).
$$

A degenerate or empty type contributes one. Use the same prespecified weights in quiet and crisis years. Never multiply six contemporaneous likelihood ratios as if independent.

**Null and proof.** Given the past, the pre-outcome information including both forecast vectors and risk sets, and a type's own current count, assume that type's affected set has law $Q_q$. The conditional expected ratio is exactly one by summing $Q_p$ over the sets. Iterated expectation and linearity give a conditional mean of one for the annual average even under arbitrary dependence *between types*. The product is therefore a nonnegative test martingale. Under these assumptions the probability of ever reaching 20 is at most 5% by Ville's inequality. Within a type the reference allocation law is restrictive. This tests that specific null. Rejection could reflect reference misspecification. It neither tests equal mean performance nor establishes absence of recall.

**Contaminated past.** Suppose a predictable honest path exists within $B$ changes of the submitted forecasts through a fixed cutoff, with the null valid conditional on the honest information. Minimize $E_T$ over all such corrections. In log space combine type curves within a year by log-sum-exp in the budget recursion, subtract $\log m$, then combine years by addition. The result is pointwise bounded above by the honest path's test martingale for every prefix satisfying the budget. A crossing implies an honest crossing even if the altered cells were chosen after seeing outcomes. The minimized process need not itself be a martingale. The three minima in the JSON are separate optimizations. Their minimizing edits can differ.

With a changing cutoff, a model selected using outcomes, revised inputs, informative missingness, or no defensible bound on future information, the prospective guarantee cannot be claimed from this retrospective exercise. A recall break fitted on the same labels is especially problematic. Do not select the best window, model, reference or budget and then quote 5%. The location gain sums logs, whereas evidence takes the log of an average within each year. They can differ in sign. The rehearsal's log evidence is a numerical diagnostic only.

## Use on Sonic

1. Preserve the existing ladder. If its breaks are unsupported, keep that result unavailable. Do not substitute 2022 or a release date. Before any new prospective comparison, freeze the candidate, reference, risk sets, clipping, six weights, forecast origin, evidence threshold and sensitivity scenarios.
2. Use one pre-outcome candidate vector per year. Average repeated probabilities within a case before scoring. The six types, model variants, prompt repeats and profile assignments do not manufacture independent crisis events. Keep the actual counts and type-specific results. If a valid pair is missing, this diagnostic refuses the incomplete risk set. Do not silently drop it.
3. For an exploratory LLM comparison pass the model as candidate and the expanding logit as reference. Keep post-cutoff results separate. Report the full sensitivity curve, including eligibility through the last year if no earlier cutoff is credible. Apply the prospective test only to a newly locked stream satisfying its assumptions. Revisit as new years arrive.

~~~python
from crisisbench.analysis import rare_events
result = rare_events.evaluate(labels, candidate, reference, cutoff=locked_year, budget=16)
~~~

Reproduce the standalone tabular rehearsal from the repository root with the archived local inputs.

~~~powershell
$env:PYTHONIOENCODING = 'utf-8'
& .venv/Scripts/python.exe -I -c 'import os,sys; sys.path.insert(0,os.getcwd()); from crisisbench.analysis.rare_events import main; main()'
~~~

The JSON label digest uses sorted parsed key–value pairs, distinct from the existing raw-file locks. Tests enumerate every onset set on a five-country panel and every correction subset through three changes on a separate small panel, including an untouched later year.

## Related methods

The allocation law follows [Chen on conditional Bernoulli models](https://www.sciencedirect.com/science/article/pii/S0047259X99918729). Conditioning on event counts has a forecasting precedent in [earthquake forecast evaluation](https://doi.org/10.1093/gji/ggu178). For sequential forecast tests see [Henzi and Ziegel](https://arxiv.org/abs/2103.08402), for arithmetic merging under dependence see [Wang](https://arxiv.org/abs/2409.19888), and for time-uniform inference see [Ramdas et al.](https://arxiv.org/abs/2210.01948). [Saha and Ramdas](https://arxiv.org/abs/2408.14015) study robust testing with distributional contamination. Here the sensitivity set restricts changes to the submitted forecasts on a realized panel. The historical budget is a maintained assumption.
