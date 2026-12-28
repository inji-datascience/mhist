# MHIST label-strategy results

Test n = 977; seeds per strategy = [3, 3, 3]; bootstrap resamples = 1000.

Cells: `mean over seeds [95% bootstrap CI over test images] ±seed SD`. ECE uses 15 equal-width bins. Temperature fitted per seed on the validation set.

| strategy | calibration | auc | ece | nll | brier | acc |
|---|---|---|---|---|---|---|
| hard | raw | 0.915 [0.897, 0.931] ±0.010 | 0.048 [0.041, 0.069] ±0.018 | 0.386 [0.337, 0.442] ±0.017 | 0.112 [0.099, 0.126] ±0.010 | 0.847 [0.827, 0.865] ±0.021 |
| hard | temp-scaled | 0.915 [0.897, 0.931] ±0.010 | 0.029 [0.029, 0.049] ±0.002 | 0.360 [0.330, 0.394] ±0.020 | 0.110 [0.100, 0.122] ±0.010 | 0.847 [0.827, 0.865] ±0.021 |
| soft | raw | 0.930 [0.914, 0.944] ±0.002 | 0.096 [0.082, 0.113] ±0.006 | 0.359 [0.337, 0.381] ±0.009 | 0.109 [0.100, 0.118] ±0.002 | 0.863 [0.844, 0.881] ±0.005 |
| soft | temp-scaled | 0.930 [0.914, 0.944] ±0.002 | 0.029 [0.027, 0.047] ±0.009 | 0.323 [0.290, 0.357] ±0.007 | 0.099 [0.087, 0.110] ±0.001 | 0.863 [0.844, 0.881] ±0.005 |
| weighted | raw | 0.920 [0.902, 0.936] ±0.009 | 0.065 [0.053, 0.086] ±0.006 | 0.403 [0.342, 0.473] ±0.017 | 0.111 [0.096, 0.125] ±0.006 | 0.855 [0.836, 0.874] ±0.007 |
| weighted | temp-scaled | 0.920 [0.902, 0.936] ±0.009 | 0.024 [0.025, 0.044] ±0.008 | 0.351 [0.317, 0.390] ±0.018 | 0.106 [0.094, 0.118] ±0.006 | 0.855 [0.836, 0.874] ±0.007 |

## Paired differences (`*` = 95% CI excludes 0)

| comparison | Δauc | Δece | Δnll |
|---|---|---|---|
| hard/temp  minus  hard/raw | +0.000 [+0.000, +0.000] | -0.019 [-0.036, +0.005] | -0.027 [-0.049, -0.007] * |
| soft/raw  minus  hard/raw | +0.015 [+0.006, +0.023] * | +0.048 [+0.015, +0.070] * | -0.027 [-0.068, +0.007] |
| soft/temp  minus  hard/raw | +0.015 [+0.006, +0.023] * | -0.019 [-0.036, +0.001] | -0.063 [-0.096, -0.034] * |
| weighted/raw  minus  hard/raw | +0.005 [-0.001, +0.011] | +0.017 [+0.005, +0.024] * | +0.017 [-0.005, +0.041] |
| weighted/temp  minus  hard/raw | +0.005 [-0.001, +0.011] | -0.025 [-0.038, -0.001] * | -0.035 [-0.058, -0.014] * |
| soft/raw  minus  hard/temp | +0.015 [+0.006, +0.023] * | +0.067 [+0.043, +0.072] * | -0.001 [-0.020, +0.016] |
| weighted/raw  minus  hard/temp | +0.005 [-0.001, +0.011] | +0.036 [+0.005, +0.053] * | +0.044 [+0.007, +0.083] * |

## Error vs pathologist disagreement (raw predictions)

| strategy | spearman(disagreement, model entropy) | error rate, 0 dissenters (n=323) | error rate, 1 dissenters (n=304) | error rate, 2 dissenters (n=186) | error rate, 3 dissenters (n=164) |
|---|---|---|---|---|---|
| hard | 0.374 (p=7.6e-34) | 0.056 | 0.111 | 0.238 | 0.327 |
| soft | 0.497 (p=4.1e-62) | 0.047 | 0.096 | 0.204 | 0.315 |
| weighted | 0.394 (p=1.5e-37) | 0.051 | 0.101 | 0.211 | 0.337 |

See reliability.png and misclassified.csv for plots and the most confident errors.