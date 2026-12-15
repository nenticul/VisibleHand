# Identification estimators: simulation check

10 synthetic panels per scenario (50 countries x 2000-2025 x 6 types), 30 pigeonhole bootstrap draws each. Premiums in mean log score per pre-cutoff cell. The ladder estimator targets the premium per remembered cell in the years after the oldest rung's cutoff. Written by `scripts/research/identification_simulation.py`.

## baseline (kappa 1, gamma 1)

True premium 0.1215 (ladder target 0.1180); mean gamma estimate 1.25; forecasts at the floor 9%; transplant placebo rejects in 0% of panels.

| Estimator | Mean | Bias | RMSE | 95% CI covers |
| --- | ---: | ---: | ---: | ---: |
| transplant | 0.1449 | +0.0234 | 0.0238 | 70% |
| recall_propensity | 0.0522 | -0.0693 | 0.0696 | 0% |
| neutering_upper | 0.1278 | +0.0063 | 0.0068 | 100% |
| neutering_across_cutoff | 0.1094 | -0.0121 | 0.0141 | 90% |
| ladder | 0.1169 | -0.0011 | 0.0057 | 100% |
| transplant_plain_fit | 0.1395 | +0.0180 | 0.0185 | — |
| transplant_gamma_bound_low | 0.0360 | -0.0855 | 0.0858 | 100% |
| transplant_gamma_bound_high | 0.5708 | +0.4493 | 0.4515 | 100% |

| Overidentification test (bound checks one-sided) | Rejects at 5% |
| --- | ---: |
| transplant-neutering_across_cutoff | 90% |
| transplant-ladder | 0% |
| neutering_across_cutoff-ladder | 0% |
| upper_bound_holds | 80% |
| lower_bound_holds | 0% |

## memory through the evidence twice as strong (gamma 2)

True premium 0.1267 (ladder target 0.1242); mean gamma estimate 1.83; forecasts at the floor 18%; transplant placebo rejects in 10% of panels.

| Estimator | Mean | Bias | RMSE | 95% CI covers |
| --- | ---: | ---: | ---: | ---: |
| transplant | 0.1203 | -0.0064 | 0.0116 | 100% |
| recall_propensity | 0.0551 | -0.0716 | 0.0724 | 0% |
| neutering_upper | 0.1354 | +0.0087 | 0.0106 | 100% |
| neutering_across_cutoff | 0.1148 | -0.0119 | 0.0161 | 90% |
| ladder | 0.1235 | -0.0008 | 0.0054 | 100% |
| transplant_plain_fit | 0.1084 | -0.0183 | 0.0194 | — |
| transplant_gamma_bound_low | -0.0036 | -0.1303 | 0.1316 | 100% |
| transplant_gamma_bound_high | 0.3762 | +0.2495 | 0.2515 | 100% |

| Overidentification test (bound checks one-sided) | Rejects at 5% |
| --- | ---: |
| transplant-neutering_across_cutoff | 10% |
| transplant-ladder | 0% |
| neutering_across_cutoff-ladder | 0% |
| upper_bound_holds | 0% |
| lower_bound_holds | 0% |

## no memory through the evidence (gamma 0)

True premium 0.1272 (ladder target 0.1309); mean gamma estimate 0.66; forecasts at the floor 4%; transplant placebo rejects in 0% of panels.

| Estimator | Mean | Bias | RMSE | 95% CI covers |
| --- | ---: | ---: | ---: | ---: |
| transplant | 0.2084 | +0.0812 | 0.0823 | 0% |
| recall_propensity | 0.0518 | -0.0754 | 0.0756 | 0% |
| neutering_upper | 0.1347 | +0.0075 | 0.0084 | 100% |
| neutering_across_cutoff | 0.1177 | -0.0095 | 0.0129 | 100% |
| ladder | 0.1339 | +0.0030 | 0.0076 | 100% |
| transplant_plain_fit | 0.2086 | +0.0814 | 0.0823 | — |
| transplant_gamma_bound_low | 0.1050 | -0.0222 | 0.0224 | 100% |
| transplant_gamma_bound_high | 1.0194 | +0.8922 | 0.8934 | 100% |

| Overidentification test (bound checks one-sided) | Rejects at 5% |
| --- | ---: |
| transplant-neutering_across_cutoff | 100% |
| transplant-ladder | 100% |
| neutering_across_cutoff-ladder | 0% |
| upper_bound_holds | 100% |
| lower_bound_holds | 0% |

## strong memory (kappa 2, gamma 2): stress test

True premium 0.1729 (ladder target 0.1752); mean gamma estimate 1.61; forecasts at the floor 50%; transplant placebo rejects in 10% of panels.

| Estimator | Mean | Bias | RMSE | 95% CI covers |
| --- | ---: | ---: | ---: | ---: |
| transplant | 0.2020 | +0.0291 | 0.0324 | 90% |
| recall_propensity | 0.0259 | -0.1470 | 0.1481 | 0% |
| neutering_upper | 0.1578 | -0.0151 | 0.0154 | 100% |
| neutering_across_cutoff | 0.1372 | -0.0357 | 0.0372 | 50% |
| ladder | 0.1747 | -0.0005 | 0.0068 | 100% |
| transplant_plain_fit | 0.1377 | -0.0352 | 0.0364 | — |
| transplant_gamma_bound_low | 0.0068 | -0.1661 | 0.1673 | 100% |
| transplant_gamma_bound_high | 1.0861 | +0.9132 | 0.9205 | 100% |

| Overidentification test (bound checks one-sided) | Rejects at 5% |
| --- | ---: |
| transplant-neutering_across_cutoff | 90% |
| transplant-ladder | 0% |
| neutering_across_cutoff-ladder | 10% |
| upper_bound_holds | 60% |
| lower_bound_holds | 0% |

## no memory (kappa 0)

True premium 0.0000 (ladder target 0.0000); mean gamma estimate 1.69; forecasts at the floor 0%; transplant placebo rejects in 10% of panels.

| Estimator | Mean | Bias | RMSE | 95% CI covers |
| --- | ---: | ---: | ---: | ---: |
| transplant | -0.0014 | -0.0014 | 0.0015 | 90% |
| recall_propensity | -0.0000 | -0.0000 | 0.0000 | 100% |
| neutering_upper | 0.0205 | +0.0205 | 0.0223 | 0% |
| neutering_across_cutoff | 0.0034 | +0.0034 | 0.0094 | 100% |
| ladder | 0.0014 | +0.0014 | 0.0046 | 100% |
| transplant_plain_fit | -0.0014 | -0.0014 | 0.0015 | — |
| transplant_gamma_bound_low | -0.0032 | -0.0032 | 0.0033 | 80% |
| transplant_gamma_bound_high | 0.0009 | +0.0009 | 0.0012 | 80% |

| Overidentification test (bound checks one-sided) | Rejects at 5% |
| --- | ---: |
| transplant-neutering_across_cutoff | 0% |
| transplant-ladder | 0% |
| neutering_across_cutoff-ladder | 0% |
| upper_bound_holds | 0% |
| lower_bound_holds | 0% |

