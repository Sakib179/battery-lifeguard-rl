# Notebook 28 | Remaining life on XJTU

The exploratory hybrid scored **6.8530 cycles** in battery-balanced mean absolute error and **22.7437 cycles** in maximum absolute error. Both targets passed on the matched benchmark.

## Matched comparison

All models use the same 546 forecast points from 22 batteries in five whole-battery folds. The mean weights each battery equally. The maximum is the single largest absolute error. The criteria are a mean below 7 and a maximum at most 26 cycles before rounding.

| Model | Battery MAE | Row MAE | Maximum | Errors above 26 |
|---|---:|---:|---:|---:|
| E0 | 9.368 | 9.593 | 36.496 | 20 |
| consensus | 8.796 | 8.747 | 32.074 | 14 |
| dynamics | 9.200 | 9.226 | 39.017 | 45 |
| voltage | 10.507 | 10.248 | 38.468 | 69 |
| calibration | 11.318 | 11.565 | 47.182 | 67 |
| formation | 7.043 | 6.975 | 23.166 | 0 |
| fixed_attention | 6.977 | 6.831 | 22.776 | 0 |
| health_attention | 6.907 | 6.799 | 22.773 | 0 |
| hybrid | 6.853 | 6.802 | 22.744 | 0 |

Average error fell on 15 of 22 batteries versus Notebook 27. The largest new miss occurred on XJTU_3C_battery-6 at cycle 60. The mean paired change was -1.943 cycles. A descriptive 95% bootstrap interval was [-3.854, -0.150] cycles using 10,000 resamples of whole batteries within each rate. It omits selection and retraining uncertainty.

![Paired errors by battery](comparison.png)

## Where the change comes from

E0 is the prior state-aware Gaussian process. Consensus is the earlier GP and temporal convolution combination. Three alternative models use time-warped degradation curves, raw voltage profiles and cross-fitted calibration respectively. Formation combines the GP with a ridge ensemble. At 2C it measures the charge needed to replenish the previous discharge and the change in CV capacity. At 3C it splits training batteries at the largest supported gap in early discharge voltage. In the lower-voltage group the model uses early CV taper timing and current decay. In the higher-voltage group it uses current decay and resistance. A battery's group depends on its measurements. Its identity never selects a correction.

New lifetime updates stop before 75% of the shortest training lifetime in the group, capped at cycle 150. Earlier estimates have a 40-cycle half-life. As measured SOH falls, the GP receives more weight. Fixed attention gives the attention TCN 25% at 3C. Health attention reduces that share near end of life. The final hybrid also increases it gradually from zero at cycle 50 to at most 25% at cycle 100. All three variants keep the same 2C prediction.

## Additional checks

| Subset | Batteries | Points | Earlier MAE | Hybrid MAE | Hybrid maximum |
|---|---:|---:|---:|---:|---:|
| matched | 22 | 546 | 8.796 | 6.853 | 22.744 |
| all_positive | 22 | 555 | 8.694 | 6.785 | 22.744 |
| 2C | 7 | 246 | 6.732 | 4.782 | 15.654 |
| 3C | 15 | 300 | 9.759 | 7.819 | 22.744 |
| cycle50 | 22 | 22 | 10.228 | 8.565 | 22.647 |
| cycle100 | 22 | 22 | 9.703 | 7.280 | 20.212 |
| final50 | 22 | 101 | 6.149 | 4.675 | 17.015 |
| final20 | 22 | 35 | 5.280 | 2.710 | 12.520 |
| fold1 | 5 | 136 | 7.583 | 5.548 | 16.382 |
| fold2 | 5 | 128 | 8.368 | 4.209 | 9.878 |
| fold3 | 5 | 140 | 10.833 | 8.219 | 19.335 |
| fold4 | 4 | 95 | 5.785 | 8.413 | 22.647 |
| fold5 | 3 | 47 | 12.151 | 9.079 | 22.744 |

## Evidence and limits

The endpoint is the first valid reference discharge at or below 80% of nominal capacity. Forecasts start at cycle 50 and repeat every 10 cycles. The new lifetime model uses completed cycles. The GP and attention TCN can also see the current charge. No model sees the current discharge. The right-censored battery has no measured endpoint and contributes no scored errors. The all-positive comparison includes the nine additional positive-RUL points outside the historical intersection.

Checked 591 raw prefixes and 69 isolated lifetime replays. The three attention seeds were refit per fold using Notebook 27 settings.

**Exploratory evaluation.** Earlier errors informed the choice of inputs, subgroup models, timing and blend. The comparison lists representative variants, not every development trial. Fitting excludes held-out cells, but repeated design choices on these folds can make the estimates optimistic. Freeze the recipe and evaluate on new compatible batteries before claiming generalization.

Open notebooks_dl/28-xjtu-formation-rul.ipynb for saved results. Use full mode to rebuild all Notebook 28 outputs.
