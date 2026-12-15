# Certification mechanism (backlog item 19)

Code: `crisisbench/analysis/mechanism.py`. Tests: `tests/crisisbench/test_mechanism.py` (11).
Propositions 6 and 7 of the design doc, computed rather than only stated, plus e-values for recertifying the forward
run as outcomes arrive.

## The model

- A developer chooses its memory premium Π in [0, Π̄]. Π̄ is the gap between perfect recall and the honest score; the
  default 0.05 (mean log score per cell) is set from the baselines, whose mean log score is about −0.07.
- The regulator certifies on w·B + (1 − w)·F, with B = Σ + Π + noise (variance var_b) and F = Σ + noise (var_f).
- The audit flags a premium Π with probability πₙ(Π) and imposes a penalty P. The developer maximises
  U(Π) = β·w·Π − P·πₙ(Π).
- The regulator minimises MSE(w) = w²(Π\*(w)² + var_b) + (1 − w)²·var_f + 2w(1 − w)·cov.

## Inputs

| Input | Source |
| --- | --- |
| Audit power πₙ | A one-sided z-test on the item-18 transplant estimate: πₙ(Π) = 1 − Φ(z_α − Π/seₙ), with seₙ scaled from the measured se by √(n_obs/n). Or measured (Π, power) points, e.g. from the identification simulation |
| var_b | Two-way clustered (country, year) variance of the backtest's mean score, as in item 17 |
| var_f | Spread of yearly mean scores over clean years, divided by the forward horizon in years. Waves make years, not cells, the unit of forward evidence |
| P / β | A policy choice; the report gives a range |

## Exactness

The developer's reply is exact, not searched. For the z-test curve, the first-order condition β·w = P·π′(Π) has a
closed form. Its smaller root is the only interior maximum, so the candidates are 0, that root and Π̄. For a measured
piecewise-linear curve, U is piecewise linear, so its maximum is at a knot. The weight is found on a fine grid, then
refined by golden-section search, because Π\*(w) can jump and MSE is only piecewise smooth. Both are checked against a
brute-force grid over (w, Π): in 25 random configurations in the tests and in every row of the report, the method's
error is never above the grid's, and w\* is within one grid step of it.

## What the computation shows

Under a z-test audit, the developer has three kinds of reply:

1. **Stay clean** (Π\* = 0), earning −P·α from false alarms.
2. **A small interior premium** Π₁ = seₙ·(z_α − r), where r = √(−2 log(β·w·seₙ·√(2π)/P)). This is always below z_α·seₙ,
   so the band shrinks like 1/√n.
3. **Full contamination** (Π\* = Π̄), accepting the detection and the fine.

So the band in Proposition 6 is real but narrow, and the reply that limits the regulator is the third one. Two
qualifications for the theory follow.

- **Proposition 6, "some contamination survives any finite penalty."** This needs πₙ′(0) = 0. A z-test has
  πₙ′(0) = φ(z_α)/seₙ > 0, so a penalty above β·w/πₙ′(0) (`deterrence_penalty`) deters every small premium. The
  statement holds for audits with a flat start, such as one that flags only premiums above a materiality margin. The
  test `test_flat_curve_leaves_a_band_for_any_penalty` checks both cases.
- **Proposition 7, "w\* rises with audit power."** True while the interior band binds. Once the audit is strong, the
  developer's choice is between staying clean and full contamination, and w\* settles at
  min(naive weight, P·(1 − α)/(β·Π̄)) (`fine_cap`), however large the audit. Past that point w\* can even fall
  slightly: a weak audit's interior band is a better option than full contamination, which delays the switch. The fine
  and the cap on the premium, not the audit size, then bound the weight on backtests. w\* stays below the naive
  inverse-variance weight in every case, as Proposition 7 says.

w\* sits on a knife edge, where the developer is indifferent between clean and full contamination. A regulator should
stay a margin below it.

## Example on measured variances

The variances are measured on the logit baseline (item 20) over 2005–2025, 9,655 cells:

- the backtest mean has a two-way clustered standard error of 0.0094;
- yearly mean log scores have a standard deviation of 0.032 across years, so a two-year forward run has a standard
  error of 0.022.

The naive weight is then 0.85. The audit's se is not known until the run; at se = 0.005 on 9,655 cells:

| Penalty P (log score units) | w\* | Π\* at w\* | RMSE at w\* | RMSE at the naive weight | RMSE, forward only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 0.095 | 0 | 0.0202 | 0.0433 | 0.0223 |
| 0.01 | 0.190 | 0 | 0.0182 | 0.0433 | 0.0223 |
| 0.02 | 0.380 | 0 | 0.0143 | 0.0433 | 0.0223 |

At the naive weight the developer contaminates fully, and the certified score's error doubles. At w\* the developer
stays clean, and the backtest still cuts the error of a forward-only certificate by 10–36%. Halving or doubling the
audit size changes w\* in the third decimal: the fine sets it.

```
python -m crisisbench.analysis.mechanism --identification <runs>/<model>/identification.json --var-b 8.9e-5 --var-f 5.0e-4
```

The command reads the transplant estimate's se and its pre-cutoff cell count from item 18's report, and writes
`mechanism.json` next to it.

## Forward recertification

`recertify(d_by_year, certified_gain, bound)` runs two e-processes on the yearly mean score gain dₜ of the model over
a reference:

- **confirm** rejects "no better than the reference" (H0: E[dₜ | past] ≤ 0);
- **revoke** rejects "at least the certified gain".

Each bets a fixed fraction of its wealth on dₜ − δ. The mixture over 19 fractions is again an e-process, and by Ville's
inequality the chance under the null of ever reaching 1/α is at most α. So the forward run can be checked every year
with no multiple-testing penalty (Henzi & Ziegel 2022; Choe & Ramdas; Waudby-Smith & Ramdas 2024). The bound on dₜ
comes from the probability clip: log((1 − ε)/ε) = 6.9 for log scores at ε = 0.001, or 1 for Brier scores.

Years, not cells, are the observations, because cells within a year share a wave and are not conditionally
independent. With one or two forward years, the e-values will rarely reach 20. That is the forward test's slowness in
the model, and the reason backtests get any weight.

Checks: in 2,000 null paths of 30 years, the share that ever reaches 20 is below 5%. A real gain of 0.3 is confirmed
within 25 years and a false certificate of 0.7 is revoked.

## What remains

- **Fill in real inputs.** The audit se and Π̄ come from the lab run (item 18's report, and recall's ceiling for Π̄).
- **Revise the propositions.** The two qualifications above should go into the theory: Proposition 6 needs an audit
  curve that is flat at zero, and Proposition 7's comparative static holds up to the fine cap.
- **The audit could debias as well as detect.** A regulator who subtracts the identified premium removes the incentive
  to contaminate, but pays its variance. That is a different mechanism, not computed here.
