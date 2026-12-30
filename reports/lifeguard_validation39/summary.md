# Notebook 39 | How much can short RUL intervals cover?

![Paired MAE](comparison.png)

All mean absolute errors weight batteries equally. The same test forecasts are compared within each row. The research team examined these cohorts during development, so a fresh evaluation is still needed.

| Task | Notebook 38 MAE | New MAE | Maximum error | Coverage at width 10 | Best possible coverage at width 10 |
|---|---:|---:|---:|---:|---:|
| XJTU early with charge | 4.18 | 4.12 | 13.53 | 68.18% | 95.45% |
| XJTU early with history | 4.18 | 4.10 | 13.52 | 65.91% | 93.18% |
| XJTU rolling | 3.49 | 3.48 | 13.49 | 70.94% | 95.81% |
| XJTU multi-protocol | 8.49 | 8.43 | 41.80 | 52.17% | 73.91% |
| MICH | 39.23 | 27.28 | 146.20 | 17.77% | 29.52% |
| HUST | 110.67 | 95.56 | 712.15 | 8.41% | 16.97% |

The last column is an upper bound. Any interval containing both the point forecast and the outcome must be at least as wide as their distance. An error over ten cycles rules out coverage by a ten-cycle range containing the forecast. Even a method that knew the outcome could not exceed this bound without changing the point estimate.

## Methods and trade-offs

* XJTU uses the change in predicted end of life since the first forecast, discounted away from the cycle-100 update. It leaves cycle 50 unchanged. The early improvement occurs at cycle 100. This correction was selected after development comparisons. Gains are small and ten-cycle coverage fell slightly on early and rolling tasks.
* HUST retains the 22 reference cells from Notebook 38. The early voltage and current signature gives way to residual forecasts from ridge regression and randomized trees. Training predictions on 19 labeled cells use five grouped folds, with three separate trajectory references. The blend is fitted by age group. The mean improved by 13.6% across 54 test cells. The cycle-50 MAE is still 224.08. As in Notebook 38, HUST uses 80% of initial measured capacity.
* MICH now uses three reference cells plus 19 additional labeled cells per rotation. The prior used just three. Capacity trends, charging and discharge signals, and two existing forecasts inform a median ensemble of ridge and randomized trees. Each of the 37 original test cells is scored once with its entire history excluded from that rotation's training. The 30.5% reduction also reflects the additional supervision. No zero-shot claim is supported.
* [Adaptive results](adaptive_scores.csv) use a battery-balanced quantile with one additional unit of mass at infinity. XJTU and MICH use retrospective leave-one-cell-out residuals. Their training sets overlap. HUST reserves 19 additional calibration cells out of 54 and evaluates intervals on the remaining 35. This requires more labels than the point model. Coverage is empirical and does not establish performance on new protocols. CALCE has too few held-out cells to support this scheme and retains its Notebook 38 result.

Rebuild after Notebook 38 with `PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark39`. [Point predictions](points.csv), [matched errors](scores.csv), [intervals](adaptive.csv) and [earlier interval comparison](metrics.csv) are available for verification.
