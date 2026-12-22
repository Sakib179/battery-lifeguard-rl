# Rolling remaining life | Notebook 33

Development results in cycles. MAE weights each battery equally. Maximum covers every scored forecast. Lower is better.

| Cohort | Batteries | Forecasts | Previous MAE / max | New MAE / max | Both targets met |
|---|---:|---:|---:|---:|---|
| XJTU | 22 | 546 | 4.267 / 18.612 | 3.672 / 13.280 | Yes |
| SDU | 14 | 796 | 33.611 / 138.302 | 12.062 / 30.263 | No |
| Tongji | 5 | 119 | 18.736 / 52.818 | 6.991 / 22.228 | Yes |
| Tongji1 | 14 | 140 | 10.130 / 31.517 | 6.525 / 18.900 | Yes |
| HNEI | 11 | 222 | 8.048 / 29.071 | 6.260 / 23.638 | Yes |
| Tongji025 | 3 | 61 | 24.218 / 88.639 | 5.413 / 11.971 | Yes |
| All external | 47 | 1338 | 18.452 / 138.302 | 8.091 / 30.263 | No |

XJTU requires MAE < 4 and maximum < 15. External cohorts require < 7 and < 25 respectively.

## What changed

XJTU uses Notebook 29 current-charge predictions from five whole-cell folds. The memory correction uses early discharge voltage and charging taper outside the 3C reference range. 2C is unchanged. The learned taper attention variant is reported separately in metrics.csv.

External forecasting uses three complete reference batteries per cohort. Each forecast reads completed cycles before the issue. Temporal attention matches 81 states per reference. The shrink estimate weights fixed attention 75% and learned attention 25%. The phase variant adds an SDU correction using voltage hysteresis, temperature and late capacity decline. This requires measured discharge history.

## Calibration sensitivity

Mean MAE over alternative reference trios sampled with seed 33. Each trial retains all other eligible batteries. Pass counts require both thresholds.

| Cohort | Previous MAE | New MAE | Passing trials |
|---|---:|---:|---:|
| HNEI | 8.12 | 7.83 | 3/20 |
| SDU | 58.88 | 38.30 | 0/20 |
| Tongji | 22.30 | 14.80 | 2/20 |
| Tongji025 | 25.95 | 4.54 | 15/19 |
| Tongji1 | 18.06 | 10.84 | 0/20 |

## Interpretation

These are exploratory results. Fixed-split errors informed feature selection, coefficients and model choices. Alternate trios reuse the same cells. Neither evaluation establishes performance on unseen data. Freeze the algorithms and evaluate on fresh cells before publication.

Cutoff replay checks the two XJTU corrections conditional on saved Notebook 29 forecasts and the four external attention variants. All issued external forecasts are retained. Scoring excludes unknown endpoints and the crossing itself. Last-window scores use known outcomes only for analysis.

See metrics.csv for cycle 50, cycle 100, last 50, last 20, ablations and worst cases. The combined external row counts every scored battery once.
