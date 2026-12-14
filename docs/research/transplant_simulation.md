# Identity transplants: simulation check

200 simulated panels per row: 80 countries x 26 years, one crisis type at about 6%, training cutoff after year 22. Premium and errors are in mean log score per country-year (nats; higher score is better). Bias and RMSE are the estimate minus the true premium.

| Memory | gamma | Labels | Anonymising: recognition kept, signal noise | True premium | Naive bias | Neutered bias | Transplant bias (gamma = 1) | Transplant bias (gamma estimated) | RMSE (gamma estimated) | Mean gamma estimate | Bound covers truth | Bound width | Placebo false alarms |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 | 4 | 15%, 0.7 | 0.0000 | +0.0000 | +0.0062 | -0.0023 | -0.0033 | 0.0088 | 0.98 | 84% | 0.0088 | 5% |
| 0.5 | 1.0 | 4 | 15%, 0.7 | 0.0777 | -0.0777 | -0.0008 | -0.0108 | -0.0040 | 0.0067 | 1.18 | 100% | 0.1569 | 6% |
| 1.0 | 1.0 | 4 | 15%, 0.7 | 0.1269 | -0.1269 | -0.0078 | -0.0164 | -0.0024 | 0.0084 | 1.19 | 100% | 0.3154 | 8% |
| 2.0 | 1.0 | 4 | 15%, 0.7 | 0.1726 | -0.1726 | -0.0216 | -0.0207 | +0.0076 | 0.0188 | 1.20 | 100% | 0.6329 | 9% |
| 1.0 | 0.0 | 4 | 15%, 0.7 | 0.1262 | -0.1262 | +0.0065 | +0.0883 | +0.0370 | 0.0404 | 0.45 | 100% | 0.4274 | 6% |
| 1.0 | 0.5 | 4 | 15%, 0.7 | 0.1295 | -0.1295 | -0.0007 | +0.0326 | +0.0160 | 0.0194 | 0.81 | 100% | 0.3806 | 6% |
| 1.0 | 2.0 | 4 | 15%, 0.7 | 0.1265 | -0.1265 | -0.0214 | -0.0850 | -0.0347 | 0.0358 | 1.93 | 100% | 0.2047 | 9% |
| 1.0 | 1.0 | 2 | 15%, 0.7 | 0.1275 | -0.1275 | -0.0082 | -0.0158 | -0.0016 | 0.0090 | 1.19 | 100% | 0.3136 | 14% |
| 1.0 | 1.0 | 8 | 15%, 0.7 | 0.1277 | -0.1277 | -0.0080 | -0.0186 | -0.0050 | 0.0100 | 1.18 | 100% | 0.3157 | 4% |
| 1.0 | 1.0 | 4 | 60%, 0.7 | 0.1265 | -0.1265 | -0.0458 | -0.0169 | -0.0032 | 0.0095 | 1.18 | 100% | 0.3133 | 7% |
| 1.0 | 1.0 | 4 | 90%, 0.7 | 0.1283 | -0.1283 | -0.0677 | -0.0167 | -0.0036 | 0.0087 | 1.17 | 100% | 0.3192 | 4% |
| 1.0 | 1.0 | 4 | 15%, 1.5 | 0.1269 | -0.1269 | +0.0218 | -0.0171 | -0.0029 | 0.0086 | 1.19 | 100% | 0.3146 | 6% |
| 1.0 | 1.0 | 4 | 60%, 1.5 | 0.1282 | -0.1282 | -0.0188 | -0.0170 | -0.0035 | 0.0092 | 1.18 | 100% | 0.3155 | 9% |

Bound: the premium over gamma in [0, 3], widened by 1.96 country-clustered standard errors. Placebo: share of panels in which lambda, estimated on years after the cutoff only, is significant at 5% (should be about 5%).
