# XJTU rolling RUL comparison

**Notebook 29 remains the best fixed-rate XJTU model.** Its mean absolute error was lower on each of the 22 verified batteries. Results use the original five whole-battery folds and 546 matched forecasts. Lower is better. Entries are battery-balanced MAE / single largest error in cycles.

| Evaluation | Notebook 29 | Notebook 32 with three same-rate references | Notebook 32 with all same-rate references |
|---|---:|---:|---:|
| Overall | 4.27 / 18.61 | 110.12 / 1,521.64 | 180.65 / 2,211.33 |
| 2C | 2.16 / 8.86 | 13.85 / 66.85 | 14.08 / 50.09 |
| 3C | 5.25 / 18.61 | 155.04 / 1,521.64 | 258.38 / 2,211.33 |
| Last 50 cycles | 2.64 / 12.57 | 18.90 / 106.30 | 12.86 / 78.33 |
| Last 20 cycles | 1.50 / 7.23 | 14.38 / 86.18 | 7.00 / 25.25 |
| Cycle 50, completed history only | 5.19 / 18.59 | 486.59 / 1,521.64 | 879.11 / 2,211.33 |
| Cycle 100, completed history only | 4.72 / 18.11 | 47.93 / 150.82 | 96.84 / 1,114.31 |

The rolling benchmark permits Notebook 29 to see the current charge. Notebook 32 uses only earlier cycles. The last two rows compare both approaches at identical information cutoffs using Notebook 29's saved completed-history predictions. The separate fixed-four scores are in metrics.csv.

## Failure case

Measured discharge health on XJTU_3C_battery-14 increased from 89.70% at cycle 1 to 95.20% at cycle 49. With no clear loss trend, the ensemble can fall back to its minimum estimated wear rate of 0.005 percentage points per cycle. Extrapolating this very small decline produces unrealistically long lifetimes. At cycle 50 the three-reference ensemble forecast 1,617.64 remaining cycles. Notebook 29 forecast 104.45. The observed remainder was 96.

## Verification

Notebook 29 predictions came from the saved benchmark. The new predictions were generated from raw XJTU measurements. Each fold recomputes the 2C prior using only training cells. Three references are selected with seed 31 from same-rate training cells. As a sensitivity check the battery-balanced MAE averaged over all eligible training trios was 143.82 cycles. No trio was selected from the test errors. All new primary predictions were reproduced with each test history truncated before its forecast cycle.

Run from the project root in the existing Python environment.

```sh
PYTHONPATH=notebooks_dl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B -m lifeguard_rul.compare32_xjtu
```

[Metrics](metrics.csv) · [Rolling predictions](predictions.csv) · [Fixed four](fixed.csv) · [Reference sensitivity](rotations.csv)
