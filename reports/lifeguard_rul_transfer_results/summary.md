# Notebook 32 | External remaining-life forecasts

Three calibration batteries reduce rolling RUL error substantially on the original SDU and Tongji split. The separate HNEI test gives the strongest evidence of transfer. Early predictions still carry large errors. Do not assume that the accuracy on XJTU transfers to a different chemistry.

![Fixed split and calibration sensitivity](overview.png)

The figure covers the first four cohorts and the three-shot ensemble. The top panels show the fixed test batteries. The bottom panels compare the simple support mean and the ensemble forecast over all support choices. The center line is the median, boxes cover the middle half and whiskers extend to the observations within the 10th and 90th percentiles.

## Results at matched checkpoints

The original fixed split improved from 153.39 to 33.61 cycles on SDU and 51.56 to 18.74 on Tongji with the ensemble. The corresponding worst errors fell from 288.33 to 138.30 and from 80.32 to 52.82. The same method has MAE below four cycles in the last 20 cycles on both cohorts. Early predictions remain much less reliable. The first four cohorts informed ensemble development, including the choice of the rule for combining models.

Entries give **battery-balanced mean absolute error / worst absolute error** in cycles. Lower is better. Each battery counts equally in MAE. The worst error is the single largest miss. The first two cohorts reproduce Notebook 31. Tongji1 uses another chemistry and HNEI comes from another laboratory. Tongji025 uses 0.25C charging and the Tongji1 chemistry.

| Cohort | Window | Cells | Points | Old zero | New zero | Old three-shot | Three-shot | Ensemble | Mean life |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SDU | Rolling | 14 | 796 | 162.08 / 498.54 | 48.30 / 194.10 | 153.39 / 288.33 | 36.41 / 156.27 | 33.61 / 138.30 | 153.39 / 288.33 |
| SDU | Cycle 50 | 14 | 14 | 208.75 / 497.38 | 68.07 / 184.67 | 157.52 / 288.33 | 54.92 / 128.34 | 56.92 / 135.02 | 157.52 / 288.33 |
| SDU | Cycle 100 | 14 | 14 | 207.00 / 495.33 | 62.85 / 158.93 | 157.52 / 288.33 | 58.46 / 118.69 | 53.45 / 123.72 | 157.52 / 288.33 |
| SDU | Last 50 | 14 | 70 | 25.27 / 50.00 | 5.69 / 30.19 | 123.15 / 288.33 | 4.56 / 27.02 | 4.84 / 28.28 | 123.15 / 288.33 |
| SDU | Last 20 | 14 | 28 | 11.34 / 20.00 | 3.09 / 8.17 | 118.81 / 288.33 | 2.85 / 7.96 | 2.96 / 8.07 | 118.81 / 288.33 |
| Tongji | Rolling | 5 | 119 | 115.34 / 186.48 | 32.98 / 89.06 | 51.56 / 80.32 | 18.74 / 52.82 | 18.74 / 52.82 | 55.23 / 70.67 |
| Tongji | Cycle 50 | 5 | 5 | 116.42 / 185.24 | 58.75 / 89.06 | 55.24 / 80.32 | 26.54 / 52.82 | 26.54 / 52.82 | 58.87 / 70.67 |
| Tongji | Cycle 100 | 5 | 5 | 115.19 / 186.21 | 48.54 / 82.15 | 54.71 / 78.76 | 24.36 / 46.90 | 24.36 / 46.90 | 58.87 / 70.67 |
| Tongji | Last 50 | 5 | 25 | 115.16 / 186.26 | 11.60 / 59.40 | 38.81 / 78.77 | 7.49 / 19.49 | 7.49 / 19.49 | 38.67 / 70.67 |
| Tongji | Last 20 | 5 | 10 | 115.16 / 186.26 | 4.08 / 15.87 | 32.76 / 78.77 | 3.93 / 14.29 | 3.93 / 14.29 | 29.67 / 70.67 |
| Tongji1 | Rolling | 14 | 140 | — | 52.62 / 122.47 | — | 14.48 / 34.70 | 10.13 / 31.52 | 15.20 / 27.33 |
| Tongji1 | Cycle 50 | 14 | 14 | — | 66.54 / 116.10 | — | 19.16 / 34.70 | 11.65 / 24.26 | 15.71 / 27.33 |
| Tongji1 | Cycle 100 | 14 | 14 | — | 54.79 / 103.02 | — | 13.72 / 27.70 | 10.64 / 28.85 | 15.71 / 27.33 |
| Tongji1 | Last 50 | 14 | 70 | — | 36.36 / 108.79 | — | 11.70 / 34.70 | 7.50 / 19.08 | 14.44 / 27.33 |
| Tongji1 | Last 20 | 14 | 28 | — | 8.91 / 29.15 | — | 7.54 / 26.76 | 6.12 / 17.87 | 12.62 / 27.33 |
| HNEI | Rolling | 11 | 222 | — | 13.45 / 96.79 | — | 8.99 / 34.69 | 8.05 / 29.07 | 14.26 / 25.33 |
| HNEI | Cycle 50 | 11 | 11 | — | 11.31 / 20.62 | — | 10.20 / 30.77 | 11.05 / 26.09 | 14.64 / 25.33 |
| HNEI | Cycle 100 | 11 | 11 | — | 11.13 / 24.64 | — | 8.43 / 31.97 | 8.09 / 22.22 | 14.64 / 25.33 |
| HNEI | Last 50 | 11 | 55 | — | 13.88 / 68.85 | — | 6.96 / 23.84 | 6.97 / 29.07 | 13.00 / 25.33 |
| HNEI | Last 20 | 11 | 22 | — | 7.49 / 39.42 | — | 5.68 / 23.84 | 6.28 / 29.07 | 10.55 / 25.33 |
| Tongji025 | Rolling | 3 | 61 | — | 42.60 / 157.43 | — | 34.20 / 102.31 | 24.22 / 88.64 | 26.88 / 82.67 |
| Tongji025 | Cycle 50 | 3 | 3 | — | 83.57 / 99.45 | — | 46.21 / 102.25 | 34.83 / 88.64 | 31.00 / 82.67 |
| Tongji025 | Cycle 100 | 3 | 3 | — | 53.56 / 63.05 | — | 51.33 / 101.05 | 34.04 / 83.16 | 31.00 / 82.67 |
| Tongji025 | Last 50 | 3 | 15 | — | 33.42 / 157.43 | — | 4.35 / 15.83 | 4.18 / 13.06 | 13.09 / 50.00 |
| Tongji025 | Last 20 | 3 | 6 | — | 4.71 / 15.82 | — | 4.19 / 15.83 | 4.10 / 13.06 | 7.56 / 20.00 |

## Which three-shot model should I use?

The original three-shot model is the main comparison. Its weights and rules were fixed before HNEI forecasting. The secondary **ensemble** uses the same three calibration cells. It was developed after checking all four initial cohorts. Its lower fixed-split errors there are exploratory. With tightly grouped lifetimes it blends speed matching with the group mean for similar voltage windows. A large spread shifts some weight to the zero-shot prior. Intermediate spreads preserve the original estimate.

The last group, Tongji025, was checked after defining the ensemble. Only three test cells have verified lifetimes. At a 0.25C charge rate the ensemble reduces rolling MAE from 34.20 to 24.22 cycles, versus 26.88 for mean life. It loses to the mean at cycle 50 and has a larger worst miss. This small transfer check provides limited evidence.

## How reliable is the improvement?

The fixed split uses seed 31 and three complete reference batteries per cohort. The table below rotates every possible trio with a verified endpoint after 100 cycles. Each time the remaining eligible cells are evaluated. These overlapping splits measure sensitivity to calibration choice. They are not independent trials.

| Cohort | Trios | Zero MAE | Three-shot MAE | Ensemble MAE | Ensemble 10th–90th percentile | Mean-life MAE | Three-shot beats mean life | Ensemble beats mean life |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SDU | 680 | 52.93 | 46.38 | 45.88 | 34.22–63.95 | 159.69 | 100.0% | 100.0% |
| Tongji | 56 | 30.06 | 22.35 | 22.02 | 13.88–33.80 | 52.17 | 100.0% | 100.0% |
| Tongji1 | 680 | 50.01 | 19.11 | 18.20 | 11.63–25.69 | 15.00 | 24.3% | 32.8% |
| HNEI | 364 | 14.61 | 10.77 | 8.30 | 7.19–9.71 | 13.96 | 89.8% | 99.7% |
| Tongji025 | 20 | 52.54 | 29.51 | 25.86 | 16.19–42.06 | 29.13 | 40.0% | 70.0% |

## Battery-level comparison

The paired bootstrap resamples whole test batteries 10,000 times. A positive gain means that the ensemble estimate had lower average error. These ranges condition on the fixed support cells and do not account for model development.

| Cohort | Comparator | Batteries improved | MAE gain | 95% bootstrap interval |
|---|---|---:|---:|---:|
| SDU | few31 | 13 / 14 | 119.78 | 84.90 to 150.21 |
| SDU | mean_life | 13 / 14 | 119.78 | 85.57 to 150.23 |
| Tongji | few31 | 4 / 5 | 32.82 | 3.79 to 52.23 |
| Tongji | mean_life | 5 / 5 | 36.49 | 25.25 to 50.08 |
| Tongji1 | mean_life | 11 / 14 | 5.07 | 0.77 to 8.75 |
| HNEI | mean_life | 10 / 11 | 6.21 | 3.78 to 8.63 |
| Tongji025 | mean_life | 1 / 3 | 2.67 | -4.07 to 12.23 |

## What changed

1. Notebook 31 used the nearest XJTU rate branch and stopped updating the estimated lifetime at 150 cycles. A source clipping rule made every verified SDU test cell look identical at cycle 50.
2. The new zero-shot forecast uses the median of the seven verified 2C XJTU lifetimes as a prior. It adjusts for charge rate, voltage window and initial capacity above 80%. Recent decline comes from robust 20, 40 and 80 cycle slopes. A zero-shot forecast still requires the battery’s earlier measured discharge capacities.
3. Three-shot forecasting aligns each query with the full curves of three other cells. Voltage range, charge taper, post-charge relaxation and discharge through 3.90 V affect similarity. The model adjusts the time scale using the observed decline and remaining capacity. When the references have similar lifetimes the model limits large corrections. These are empirical heuristics.
4. The benchmark also tests direct trend alignment and a separate grid search over trajectory speeds. See metrics.csv for all models, including the unbounded and frozen variants. No future test measurements, current discharge, test identifier as a feature or test endpoint is used for prediction. The replay strips every query history at each issue and checks zero-shot, three-shot and ensemble outputs.

## Interpretation and limitations

- **SDU and Tongji** were used for exploration. Their assignments and timestamps are unchanged. Model choices were informed by inspecting their errors. These are development comparisons. Tongji has only five verified test lifetimes. Early predictions are still the weakest part of the model.
- **Tongji1** initially gave 22.51 cycles MAE against a mean-life baseline of 15.20. This motivated the bound on corrections for similar lifetimes. The revised fixed split improves but the baseline wins across rotations. Treat this cohort as development data too.
- **HNEI** was evaluated after freezing the three-shot method. Its mean improves more than its worst case. The initial zero-shot result was 16.74 cycles MAE with a 411.28-cycle maximum. A rebound in apparent capacity distorted the slope. The revised zero-shot estimate caps the projection at twice the horizon from average observed decline. This post-audit result is exploratory. The three-shot rule and scores were unchanged. Both zero-shot variants are saved.
- Model design also used exploratory checks on other SDU rates and higher-temperature Tongji protocols. The formulas are empirical. No universal degradation law or uniform single-digit accuracy is established. Notebook 29 remains unchanged for XJTU.
- Every issue uses completed cycles strictly earlier than the forecast cycle. Forecasts start at 50 and recur every 10 raw cycles. Actual RUL is the observed first crossing of 80% of nominal discharge capacity minus issue cycle. Only positive verified RUL enters scores. Incomplete histories remain in the manifest and prediction file. Last 50 and last 20 are retrospective slices of the same grid.
- The archive includes configuration, cell assignments, individual predictions and errors, calibration rotations, and the chart. Dataset descriptions and source publications are in READMEs/SDU_README.md, READMEs/Tongji_README.md and READMEs/HNEI_README.md.
