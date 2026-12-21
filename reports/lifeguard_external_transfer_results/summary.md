# External validation of current SOH and remaining life

**Three local batteries helped current SOH on Tongji. RUL did not transfer reliably to either cohort.** The SDU lifetime estimates barely vary between batteries. The calibrated model matches a simple mean-life estimate on the evaluated SDU cells.

![Mean errors and individual lifetime forecasts](overview.png)

## Fixed split

Lower is better. Each entry shows **mean absolute error / largest absolute error**. Each battery has equal weight in the mean. The maximum is the single worst checkpoint. SOH uses percentage points (pp) and RUL uses cycles. Both settings use the same test batteries for each row.

| Cohort | Estimate | Cells | Readings | Zero-shot | Few-shot | Simple baseline |
|---|---|---:|---:|---:|---:|---:|
| SDU | History SOH, all | 19 | 10,786 | 0.2787 / 5.2675 | 0.1281 / 2.7804 | — |
| Tongji | History SOH, all | 20 | 4,141 | 0.0559 / 4.0664 | 0.0217 / 0.9523 | — |
| SDU | History SOH, first | 19 | 19 | 4.4181 / 5.2675 | 0.5704 / 0.9860 | — |
| Tongji | History SOH, first | 20 | 20 | 3.4219 / 4.0664 | 0.4522 / 0.9523 | — |
| SDU | History SOH, later | 19 | 10,767 | 0.2708 / 2.7804 | 0.1272 / 2.7804 | 0.0836 / 1.7822 |
| Tongji | History SOH, later | 20 | 4,121 | 0.0365 / 0.5343 | 0.0192 / 0.3018 | 0.0453 / 0.2108 |
| SDU | Charge only, all | 19 | 10,786 | 0.8419 / 5.4979 | 0.3906 / 3.6282 | — |
| Tongji | Charge only, all | 20 | 4,141 | 0.2937 / 6.8466 | 0.2823 / 7.0039 | — |
| SDU | Discharge through 2.80 V | 7 | 3,515 | 1.1603 / 3.5178 | 0.6168 / 2.7579 | — |
| Tongji | Discharge through 2.80 V | 20 | 4,141 | 0.4637 / 1.0837 | 0.6603 / 1.4907 | — |
| SDU | Rolling RUL | 14 | 796 | 162.08 / 498.54 | 153.39 / 288.33 | 153.39 / 288.33 |
| Tongji | Rolling RUL | 5 | 119 | 115.34 / 186.48 | 51.56 / 80.32 | 55.23 / 70.67 |
| SDU | RUL at 50 | 14 | 14 | 208.75 / 497.38 | 157.52 / 288.33 | 157.52 / 288.33 |
| Tongji | RUL at 50 | 5 | 5 | 116.42 / 185.24 | 55.24 / 80.32 | 58.87 / 70.67 |
| SDU | RUL at 100 | 14 | 14 | 207.00 / 495.33 | 157.52 / 288.33 | 157.52 / 288.33 |
| Tongji | RUL at 100 | 5 | 5 | 115.19 / 186.21 | 54.71 / 78.76 | 58.87 / 70.67 |

The SOH baseline repeats the last measured SOH. The RUL baseline uses the mean observed lifetime of the same three support batteries minus the issue cycle, floored at zero. A median baseline is in metrics.csv. The 2.80 V model uses only qualifying discharges. Just one SDU support cell qualifies for that model, so its SDU result is one-shot.

## How dependent is RUL on which three batteries are available?

Every three-cell combination from verified lifetimes was used once for calibration and the remaining verified cells were scored. These overlapping splits are a sensitivity analysis. They are not independent replications or a way to pick the best split.

| Dataset | Cycle | Splits | Zero-shot MAE | Few-shot MAE | Mean-life MAE | Few-shot MAE, 10th–90th percentile |
|---|---:|---:|---:|---:|---:|---:|
| SDU | 50 | 680 | 224.17 | 173.34 | 173.34 | 146.69–201.90 |
| SDU | 100 | 680 | 222.60 | 173.34 | 173.34 | 146.69–201.90 |
| Tongji | 50 | 56 | 119.55 | 56.61 | 55.17 | 43.66–74.83 |
| Tongji | 100 | 56 | 118.20 | 56.53 | 55.17 | 40.87–74.56 |

## Cohorts and interpretation

- **SDU** used SDU_Battery_2, SDU_Battery_7, SDU_Battery_9 for adaptation. Of 19 test cells, 5 had no observed crossing. At cycle 50 the source model predicted EOL of 407.62–407.62 for verified cells. Actual EOL ranged from 399 to 905. Both model inputs reached their clipping limits on 14 of 14 verified test cells.
- **Tongji** used Tongji2_CY25-05_1--8, Tongji2_CY25-05_1--9, Tongji2_CY25-05_1--16 for adaptation. Of 20 test cells, 15 had no observed crossing. At cycle 50 the source model predicted EOL of 380.77–430.10 for verified cells. Actual EOL ranged from 199 to 339. Both model inputs reached their clipping limits on 2 of 5 verified test cells.

- The RUL model limits charge balance and change in constant-voltage capacity to three source standard deviations in either direction. At cycle 50, both inputs hit the same lower bound for all verified SDU test batteries. Their predicted lifetimes become identical. Three-cell calibration shifts that value to the support mean. See feature_shift.csv for the original and clipped values.
- The Tongji history estimator passes the original SOH thresholds of MAE below 0.05 pp and maximum below 1 pp after adaptation. On SDU, repeating the previous measurement is better after the first record. A lower mean can hide worse maximum errors, as with Tongji charge-only estimates. Calibration increases Tongji partial-discharge MAE.
- The XJTU reference scores were 0.03015 pp for online SOH and 4.267 cycles for rolling RUL. The external populations, protocols and checkpoint counts differ. These are context for the scale of error.
- Tongji has just five verified test lifetimes. All RUL errors condition on an observed crossing and may underrepresent long-lived cells. A useful next experiment would train on several charge rates, model censored lifetimes and reserve a new cohort for confirmation.

## Reproduction and timing

1. Use SDU cells 1–22 and Tongji2 CY25-05_1 cells 1–23, both at 25 °C, 0.5C charge and 1C discharge. Rescale current and Ah by 2 / rated Ah to match the 2 Ah source. Preserve time and voltage. For each dataset draw three complete verified cells without replacement with NumPy seed 31. No support cell is scored on the fixed split. One shot means one labeled battery history.
2. Define SOH as 100 × maximum discharge Ah / rated Ah. Keep readings up to and including the first observation at or below 80%, or the last record for incomplete cells. Use original cycle numbers for RUL and consecutive available readings for SOH history. Tongji begins at cycle 2 and has gaps. Archive life labels are logged separately. No missing endpoint is imputed.
3. Refit Notebook 30 on 23 XJTU cells. Zero-shot means no external fitting. Online HistoryAttention sees the present charge, relaxation and earlier measured SOH. No voltage alarm occurred. The few-shot run fine-tunes a separate copy for six epochs per dataset and adapts first-charge bias and early peer memory. ChargeAttention provides a comparison without any test discharge history. The partial model requires a later voltage crossing. Both supplementary methods use support median residuals by stage (first, 2–25, later).
4. Notebook 29 has no 0.5C branch. Route to the nearest 2C branch, a ridge model trained on seven verified XJTU cells. This tests that branch under a rate shift. The 3C attention branch was not evaluated here. Forecast every ten cycles from 50, using data through the previous cycle. Freeze predicted lifetime after 150. Few-shot fits a regularized linear correction per issue age using only the three support lifetimes. Score positive observed RUL only.
5. The replay check hides the current SOH at the last available test reading through cycle 100 and removes later observations. It also masks test lifetimes and cycle-100 RUL inputs. Predictions must agree with the original run. See config.json for checks and seeds, manifest.csv for cell assignments, per_cell.csv for individual errors, and metrics.csv for pooled errors, signed bias and worst cases. The RUL prediction file includes support and censored rows for auditing.

**Dataset credits**  
SDU, *Deep sorting of reused batteries for enabling long term consistency grouping with unknown prior conditions*, Cell Reports Physical Science (2025).  
Tongji, *Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation*, Nature Communications (2022).
