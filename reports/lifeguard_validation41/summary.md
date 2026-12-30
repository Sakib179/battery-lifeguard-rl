# Stanford transfer after removing overlapping batteries

**The frozen forecast improved rolling MAE by 19.1% against the ensemble comparison. Its 10-cycle range covered 9.77% of updates by battery.** Accuracy is still insufficient for narrow intervals.

## Independent cells within the same dataset family

Stanford supplied 41 training cells. Stanford_2 contained 181 records, including 38 IDs already in Stanford. After removing the overlaps, all 143 remaining cells passed the data checks, yielding 10,086 updates. The first ten cycles were also checked for matching current, voltage and time fingerprints, and separately for matching charge and discharge maxima. No additional duplicates were detected. Shared experimental conditions remain possible. This measures transfer to new cells in the same family.

EOL is the first recorded discharge at or below 80% of nominal capacity. Forecasts start at cycle 50, repeat every ten cycles and only use previously completed cycles. The first, middle and last feature vectors for each cell were checked against physically truncated histories. The point forecast code was checksummed before target scoring.

| Method | Additional labeled target cells per fit | Battery MAE | Cycle 50 MAE | Maximum | 10-cycle coverage |
|---|---:|---:|---:|---:|---:|
| Mean source lifetime | 0 | 134.83 | 149.96 | 595.76 | 4.08% |
| Tree and ridge ensemble | 0 | 82.68 | 117.39 | 598.66 | 7.22% |
| Source-trained blend by age | 0 | 66.87 | 119.44 | 613.77 | 9.77% |
| Supervised residual correction | 19 | 52.65 | 87.18 | 601.28 | 9.38% |

The ensemble comparison uses the same input family as Notebook 40 with 64 trees per forest. The blend fits nonnegative weights on predictions from five whole-cell source folds in four age groups. It adds capacity slope and remaining-fraction models. Mean absolute errors weight cells equally. The paired 95% bootstrap interval for the rolling gain against the ensemble is 11.12–20.92 cycles, conditional on the fitted models. Cycle-50 and maximum errors worsened. The source lifetimes ranged from 473 to 1,004 cycles. Seventeen target cells exceeded that maximum. The worst miss was cell 292 at cycle 50, whose true remaining life was 1,243 cycles.

![Signed forecast errors versus lifetime](errors.png)

## Follow-up after inspecting the target scores

Synthetic lifetime stretching scored 69.51 cycles. The separate supervised experiment rotated five disjoint query groups. Each fit used 19 labeled target batteries for correction and another 19 for interval calibration. Every query battery was scored exactly once per update. Adaptive ranges covered 94.59% with mean width 274.48 cycles. Their width limits usefulness. Both follow-ups are exploratory.

The interval [comparison](comparison.csv) includes the maximum possible coverage for any 10-cycle range containing each point estimate. The ceiling is only 15.96% for the frozen age blend. Improving the underlying forecasts is necessary. See the [cell audit](audit.csv), [target rotations](roles.csv), and [point predictions](predictions.csv).

## Further temporal comparisons

The [temporal comparison](temporal.csv) uses the same 143 cells and rotations. Each model uses 19 labeled target batteries for training. The recurrent network also uses the 41 source batteries. All forecasts use only completed history, with prefix checks on temporal transformations and recurrent outputs. Models were explored after seeing the initial results.

| Method | Battery MAE | Cycle-50 MAE | Maximum |
|---|---:|---:|---:|
| Previous supervised correction | 52.65 | 87.18 | 601.28 |
| History correction | 56.67 | 104.82 | 599.49 |
| Equal blend of corrections | 52.72 | 92.66 | 599.47 |
| GRU | 74.91 | 145.99 | 739.25 |
| 75% supervised correction plus 25% GRU | 54.36 | 95.59 | 634.40 |

The history model learns from out-of-domain forecasting residuals, lagged projected lifetime and changes in the voltage curves. Its adaptive range averaged 269.77 cycles with 92.49% coverage. The one-layer, 24-unit GRU jointly predicts log remaining life and log total lifetime with a smoothed absolute loss. Neither approach substantially narrowed the interval or improved mean error. Keep the original supervised correction for this comparison.

## Can a different combination of existing forecasts solve the problem?

The [hindsight audit](envelope.csv) deliberately uses the actual outcome to compute optimistic bounds for the listed candidates. It evaluates distinct approaches to combining the saved outputs. A perfect selector picks the closest forecast at each update. A perfect convex blend can choose any value between the smallest and largest forecasts. Neither is an inference method. The values bound this specific collection only. The collection includes supervised models, so these bounds also give the selector access to predictions with different label budgets.

On Stanford_2 even the perfect selector has MAE of 24.08 cycles and the perfect blend has MAE of 20.19 cycles. A ten-cycle range containing those predictions can cover at most 52.46% and 64.98% of outcomes respectively. For XJTU multi-protocol the best possible rounded, centered ten-cycle coverage for the listed blends is at most 83.33%. No improvement in mixing alone can meet 90% coverage under those conditions.

A [separate cross-archive test](cross_metrics.csv) trains a residual model on the other archive's forecast disagreements and prior updates. The underlying models still use local labels. The correction can move outside the forecast envelope. Applied to the specialist, it reduced SNL MAE from 105.53 to 104.11 cycles but raised maximum error from 1,156.87 to 1,242.98. Stanford MAE increased from 58.18 to 71.24. Retain the specialist pending independent evidence.

## Can training-only selection exploit the XJTU hindsight gap?

The [nested selection trial](selection_metrics.csv) evaluates candidate lifetime estimates using only the other training batteries in each outer fold. Each inner validation case is excluded from its own fit. The candidate views use early-charge, load and relaxation measurements with direct, log and inverse lifetime targets. Models are weighted by inner validation error. The nested method limits the size of its update to the existing forecast. On the RW protocol the method retains the prior forecast, and after cycle 150 it carries the last eligible lifetime estimate forward.

| Task | Existing MAE | Nested selection MAE |
|---|---:|---:|
| Early with charge | 4.06 | 4.27 |
| Early with history | 4.09 | 4.18 |
| Rolling | 3.47 | 3.82 |
| Multiple protocols | 8.13 | 8.28 |

The selector failed to improve aggregate MAE. It is excluded from the recommendation. [Per-update results](selection.csv) record each training cell list and most recent feature origin. As a check on the new layer, perturbing each outer fold's labels by 99 cycles left that fold's predictions unchanged. Truncating raw feature histories at cycle 49 reproduced cycle-50 predictions. These checks hold the original saved forecasts fixed.

## Fixed width reliability and measurement audit

The [width audit](widths.csv) uses whole-cycle endpoints and equal battery weights. The width is the smallest even span centered on the rounded forecast that covered 90% of this sample, shifting right at zero. It uses the outcomes retrospectively and must not be interpreted as a validated interval for a new cell.

| Forecast | Coverage at width 10 | Empirical width for 90% | Cells missing every update |
|---|---:|---:|---:|
| XJTU early | 68.18% | 18 | 6 of 22 |
| XJTU rolling | 72.79% | 16 | 1 of 22 |
| XJTU mixed protocols | 56.52% | 44 | 15 of 46 |
| R2.5 in mixed protocols | 33.33% | 74 | 5 of 8 |
| R3 in mixed protocols | 25.00% | 78 | 5 of 8 |
| Stanford_2 supervised | 9.38% | 228 | 18 of 143 |

The rolling 2C cohort had one battery consistently outside the ten-cycle band. A follow-up [charge integration experiment](balance_metrics.csv) compared measured capacity increments with trapezoidal integration of the recorded current. One cell had a median integrated charge offset of −0.581 mAh. The calibrated variant estimates a constant offset per prefix from the midpoint of the third and 97th percentiles of each measurement discrepancy. The 2C rolling MAE was 2.13 cycles originally, 4.43 after direct integration and 2.26 after the offset adjustment. Keep the original forecast. The discrepancy does not by itself establish a sensor fault.
