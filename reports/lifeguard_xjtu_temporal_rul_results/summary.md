# Notebook 27 • XJTU remaining life

**No rolling model met both targets.** The two conditions are battery-balanced MAE below 7 cycles and largest absolute error at most 26 cycles.

## Primary comparison

The five historical outer folds contain 22 scored cells and one right-censored cell. The main test uses 546 matched predictions at ten-cycle intervals starting at cycle 50. Each cell receives the same weight for MAE. The maximum covers all individual errors.

| Method | MAE | Maximum | Above 26 | Worst 10% mean |
|---|---:|---:|---:|---:|
| StateAwareGP | 9.368 | 36.496 | 20 | 26.986 |
| GP signed trends | 9.556 | 36.434 | 20 | 26.981 |
| GP electrical features | 9.326 | 36.295 | 30 | 27.343 |
| GP short memory | 9.290 | 36.295 | 28 | 27.106 |
| Trajectory matching | 11.852 | 43.419 | 60 | 35.028 |
| TCN | 10.850 | 34.899 | 19 | 25.073 |
| Attention GRU | 11.618 | 36.708 | 36 | 28.943 |
| TCN + attention | 10.911 | 33.469 | 18 | 24.863 |
| Tail loss | 11.917 | 36.327 | 26 | 26.905 |
| Nested selection | 10.948 | 43.419 | 50 | 32.357 |
| Inner weighted blend | 10.404 | 37.674 | 34 | 28.180 |
| SOH milestones | 9.439 | 47.960 | 44 | 32.850 |
| Polarization groups | 10.794 | 44.902 | 38 | 31.246 |
| Voltage curves | 9.992 | 39.844 | 66 | 31.351 |
| Cross-fitted correction | 9.111 | 37.153 | 28 | 26.435 |
| Exploratory GP + TCNs | 8.796 | 32.074 | 14 | 24.465 |

## Interpretation

The nested selector scored 10.95 MAE and 43.42 maximum. The original GP scored 9.37 and 36.50.

After reviewing initial results, we tested SOH milestones, polarization groups, raw voltage curves, cross-fitted GP bias correction and a fixed combination. These five analyses are exploratory. The combination keeps the GP prediction at 2C and averages the GP (50%), TCN (25%) and attention TCN (25%) at 3C. It uses no per-battery exceptions. The paired difference from the GP was -0.57 cycles with a descriptive 95% battery bootstrap range of -1.72 to +0.60. This range ignores model selection and training variability.

| Exploratory combination | Cells | Rows | MAE | Maximum |
|---|---:|---:|---:|---:|
| matched • All | 22 | 546 | 8.796 | 32.074 |
| matched • 2C | 7 | 246 | 6.732 | 16.114 |
| matched • 3C | 15 | 300 | 9.759 | 32.074 |
| all_positive • All | 22 | 555 | 8.694 | 32.074 |
| cycle50 • All | 22 | 22 | 10.228 | 32.074 |
| cycle100 • All | 22 | 22 | 9.703 | 27.526 |
| cycles50_90 • All | 22 | 110 | 10.034 | 32.074 |
| cycles100_180 • All | 22 | 183 | 9.405 | 28.151 |
| cycles190plus • All | 18 | 253 | 7.816 | 24.557 |
| final50 • All | 22 | 101 | 6.149 | 15.555 |

## Separate comparisons

These secondary experiments use robust scaling, three seeds and 80 fixed epochs. The four historical test cells had already informed earlier development. The mixed-protocol comparison uses 46 cells across five known protocols and published labels for R2.5, R3 and RW. The row-weighted MAE column matches the earlier pooled aggregation.

| Study | Input or group | Cycle | Model | MAE | Row MAE | Maximum |
|---|---|---|---|---:|---:|---:|
| fixed_four | completed_history | 50 | NB26_hybrid | 12.971 | 12.971 | 24.130 |
| fixed_four | completed_history | 50 | StateAwareGP | 12.050 | 12.050 | 27.365 |
| fixed_four | completed_history | 50 | GP signed trends | 12.040 | 12.040 | 27.183 |
| fixed_four | completed_history | 50 | GP electrical features | 12.962 | 12.962 | 29.149 |
| fixed_four | completed_history | 50 | GP short memory | 12.962 | 12.962 | 29.149 |
| fixed_four | completed_history | 50 | Trajectory matching | 12.389 | 12.389 | 39.545 |
| fixed_four | completed_history | 50 | TCN | 8.420 | 8.420 | 28.221 |
| fixed_four | completed_history | 50 | Attention GRU | 17.198 | 17.198 | 50.666 |
| fixed_four | completed_history | 50 | TCN + attention | 11.620 | 11.620 | 29.733 |
| fixed_four | completed_history | 100 | NB26_hybrid | 12.143 | 12.143 | 25.436 |
| fixed_four | completed_history | 100 | StateAwareGP | 11.233 | 11.233 | 22.483 |
| fixed_four | completed_history | 100 | GP signed trends | 11.214 | 11.214 | 22.599 |
| fixed_four | completed_history | 100 | GP electrical features | 11.778 | 11.778 | 25.030 |
| fixed_four | completed_history | 100 | GP short memory | 11.482 | 11.482 | 24.128 |
| fixed_four | completed_history | 100 | Trajectory matching | 12.266 | 12.266 | 37.474 |
| fixed_four | completed_history | 100 | TCN | 5.723 | 5.723 | 12.074 |
| fixed_four | completed_history | 100 | Attention GRU | 12.625 | 12.625 | 39.234 |
| fixed_four | completed_history | 100 | TCN + attention | 5.366 | 5.366 | 11.401 |
| fixed_four | current_charge | 50 | NB26_hybrid | 13.497 | 13.497 | 24.386 |
| fixed_four | current_charge | 50 | StateAwareGP | 12.563 | 12.563 | 27.692 |
| fixed_four | current_charge | 50 | GP signed trends | 12.552 | 12.552 | 27.515 |
| fixed_four | current_charge | 50 | GP electrical features | 13.507 | 13.507 | 29.533 |
| fixed_four | current_charge | 50 | GP short memory | 13.507 | 13.507 | 29.533 |
| fixed_four | current_charge | 50 | Trajectory matching | 12.352 | 12.352 | 40.001 |
| fixed_four | current_charge | 50 | TCN | 8.352 | 8.352 | 29.822 |
| fixed_four | current_charge | 50 | Attention GRU | 17.171 | 17.171 | 50.332 |
| fixed_four | current_charge | 50 | TCN + attention | 10.990 | 10.990 | 27.823 |
| fixed_four | current_charge | 100 | NB26_hybrid | 12.222 | 12.222 | 25.723 |
| fixed_four | current_charge | 100 | StateAwareGP | 11.474 | 11.474 | 22.671 |
| fixed_four | current_charge | 100 | GP signed trends | 11.455 | 11.455 | 22.786 |
| fixed_four | current_charge | 100 | GP electrical features | 11.954 | 11.954 | 25.104 |
| fixed_four | current_charge | 100 | GP short memory | 11.622 | 11.622 | 24.164 |
| fixed_four | current_charge | 100 | Trajectory matching | 12.452 | 12.452 | 37.562 |
| fixed_four | current_charge | 100 | TCN | 5.682 | 5.682 | 13.546 |
| fixed_four | current_charge | 100 | Attention GRU | 12.383 | 12.383 | 39.456 |
| fixed_four | current_charge | 100 | TCN + attention | 4.844 | 4.844 | 10.271 |
| completed_22 | completed_history | 50 | StateAwareGP | 11.118 | 11.118 | 35.736 |
| completed_22 | completed_history | 50 | GP signed trends | 11.368 | 11.368 | 35.672 |
| completed_22 | completed_history | 50 | GP electrical features | 11.086 | 11.086 | 35.501 |
| completed_22 | completed_history | 50 | GP short memory | 11.086 | 11.086 | 35.501 |
| completed_22 | completed_history | 50 | TCN | 11.668 | 11.668 | 32.607 |
| completed_22 | completed_history | 50 | Attention GRU | 15.544 | 15.544 | 50.802 |
| completed_22 | completed_history | 50 | TCN + attention | 13.645 | 13.645 | 36.239 |
| completed_22 | completed_history | 100 | StateAwareGP | 11.231 | 11.231 | 30.924 |
| completed_22 | completed_history | 100 | GP signed trends | 11.461 | 11.461 | 30.995 |
| completed_22 | completed_history | 100 | GP electrical features | 11.084 | 11.084 | 30.677 |
| completed_22 | completed_history | 100 | GP short memory | 11.186 | 11.186 | 29.716 |
| completed_22 | completed_history | 100 | TCN | 11.398 | 11.398 | 31.400 |
| completed_22 | completed_history | 100 | Attention GRU | 11.685 | 11.685 | 39.170 |
| completed_22 | completed_history | 100 | TCN + attention | 12.061 | 12.061 | 28.590 |
| multi_46 | All | pooled | StateAwareGP | 22.270 | 22.189 | 90.054 |
| multi_46 | All | pooled | Hybrid PI-Transformer | 22.672 | 22.655 | 86.815 |
| multi_46 | All | pooled | TCN | 27.370 | 27.293 | 123.452 |
| multi_46 | All | pooled | Attention GRU | 29.928 | 29.938 | 125.715 |
| multi_46 | All | pooled | TCN + attention | 27.374 | 27.164 | 118.599 |

## Reproduction and scope

Open notebooks_dl/27-xjtu-temporal-rul.ipynb for the saved results. Set RUN_MODE to full and run all cells to retrain. The script notebooks_dl/lifeguard_rul/xjtu_temporal_validation.py also runs the entire study with Python.

One operating cycle starts at index 1. The event is the first valid reference discharge at or below 1.60 Ah. A prediction at t uses completed discharges through t−1 and, when enabled, the charge at t. We retain all measured capacity fluctuations. Cell 2C-4 contributes forecasts without point errors. The all-positive audit adds eight near-EOL checkpoints and one charge flagged in the historical benchmark. Intervals apply only to the nested selector and use inner residuals. Coverage is descriptive. All comparisons are retrospective. Independent validation requires new compatible batteries.

![Measured trajectories and error distribution](05_cohort.png)

![Model comparison](01_models.png)

![Battery comparison](02_batteries.png)

![Four trajectories](03_traces.png)

![Training checkpoints](04_learning.png)
