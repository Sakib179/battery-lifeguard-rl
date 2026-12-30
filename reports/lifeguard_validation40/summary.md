# Cross-archive transfer and XJTU follow-up

**The narrow interval target remains unmet.** The frozen model transferred inconsistently. Local calibration helped on Stanford and harmed the other two archive averages. SNL showed why a three-cell average can be misleading when chemistry and lifetime differ substantially.

| Dataset | Test cells | Zero-shot MAE | Reference mean MAE | Three-shot MAE | Exploratory matching MAE |
|---|---:|---:|---:|---:|---:|
| MICH_EXP | 4 | 16.27 | 65.18 | 38.04 | 19.99 |
| SNL | 43 | 180.53 | 911.59 | 694.72 | 121.72 |
| Stanford | 38 | 169.55 | 86.43 | 62.85 | 60.56 |

Errors are absolute cycles averaged within each test cell, then across cells. The same 85 cells and 5,594 updates are used across methods. The zero-shot model learns the log ratio of remaining life to current age from 111 eligible cells across XJTU, MICH, CALCE and HNEI. It combines ridge regression with randomized trees. MICH_EXP shares the MICH data family. The frozen three-shot approach blends a local version with the source estimate and a reference lifetime prior. The original code checksum is saved in frozen.sha256.

All eligible cells had continuous records through the first measured discharge at or below 80% of nominal capacity after cycle 100. This eligibility rule removes early failures and censored cells, limiting generalization. See audit.csv for every exclusion. Forecasts start at cycle 50, advance every ten cycles, and use only prior completed cycles. Seed 40 reserves three reference cells per archive, including for the comparison with the zero-shot model. The zero-shot model does not use these labels. Earlier inspection of archive structure and initial capacity means this is a held-out transfer experiment with no claim of prospective registration.

After seeing the failure on SNL, a second analysis matched normalized degradation over multiple preceding ages. It separated phosphate from layered oxide cells. The three SNL references lasted 180, 382 and 3,197 cycles. The matching model improved SNL substantially, yet its worst miss remained 1,154 cycles. Its ten-cycle band covered only 6.32% of SNL forecasts by battery. Neither this revision nor any post-hoc model selection is independent evidence.

## XJTU development checks

The lag correction reduced early MAE from 4.12 to 4.06, and rolling MAE from 3.48 to 3.47. The cycle-50 estimates and maxima were unchanged. At cycle 100 the early variant reuses intermediate rolling updates, which requires denser observations. Its lag window was adjusted after inspection. Ten-cycle rolling coverage fell slightly to 70.65%. The high-resolution voltage candidate scored 10.22 on the multi-protocol benchmark versus 8.43 for Notebook 39. Keep the prior multi-protocol model.

[All matched metrics](metrics.csv) include the worst error, cycle 50 and 100 errors, empirical coverage and its upper bound for a ten-cycle interval containing the point estimate. The fixed-width band shifts at zero. The frozen external table separately reports the fraction with absolute error no greater than five.

## Supplementary analysis with additional supervision

The supplementary models use three original references and 19 additional labeled cells in each of three rotations. Every test cell is scored once and excluded from its rotation's training. This experiment reuses the development cohorts. It cannot validate unseen protocols independently. The generic 22-reference learner uses ridge-free randomized tree ensembles with three target transformations. The source curve library uses relative and absolute capacity loss over eight past ages. It reduces zero-shot Stanford MAE from 169.55 to 136.69 but increases SNL and MICH_EXP errors.

| Archive | Generic 22-reference MAE | Specialized MAE | Cycle 50 before → after | Worst after | Width-10 coverage after |
|---|---:|---:|---:|---:|---:|
| Stanford | 65.33 | 58.18 | 102.93 → 77.79 | 295.73 | 6.85% |
| SNL | 122.09 | 105.53 | 148.33 → 138.36 | 1,156.87 | 3.90% |

Stanford adds charge taper, relaxation and voltage changes. SNL restricts reference curves by chemistry and weights operating conditions. Both paired 95% bootstrap intervals for the improvement span zero. Width-10 coverage declined for both methods. [Paired results](supplement.csv) and [all comparison models](library_metrics.csv) document the trade-off.

## Integer ranges and the near-end-of-life check

Using integer endpoints allows 11 possible integer outcomes within a ten-cycle span. On Notebook 39 rolling predictions this increased coverage from 70.94% to 73.00%. For mixed protocols, allowing for the measurement schedule raised it from 52.17% to 55.80%, while rounding the forecast itself to a scheduled date raised MAE. Keep the continuous point forecast.

The [watch audit](watch.csv) uses only predicted remaining life at most 20 cycles to activate the narrow display. Each update receives equal weight in this diagnostic. On XJTU it covered 33 of 34 selected updates across 22 batteries, just 6.23% of the rolling task. There were no eligible early updates. With the three-reference matching model, only 31.03% of selected SNL updates and 49.18% of selected Stanford updates were covered. A narrow display should not imply general 90% reliability.

## Case-deletion and capacity correction on mixed protocols

R3 and R2.5 account for 48 of 136 updates and 66.5% of pooled absolute error. Each original fold supplies only six or seven training cells per periodic protocol. Removing one reference at a time revealed large variation. The largest jackknife standard error was 79.72 cycles. Reference sensitivity alone did not identify the worst predictions.

The experiment reconstructs all 48 original periodic estimates, then uses only prior measurements and other folds' labels to compute each correction. A separate term summarizes discharge capacity, constant-voltage charge, constant-current charge and mean discharge voltage over three repeated load schedules. A three-cycle cap limits the total update. All 88 other forecasts remain unchanged. The correction and cap were chosen after inspecting development errors. New cells are necessary for independent confirmation.

| Method | Battery MAE | Maximum | Integer range coverage |
|---|---:|---:|---:|
| Notebook 39 | 8.43 | 41.80 | 55.07% |
| Full correction capped at three cycles | 8.13 | 39.92 | 56.52% |
| Only case-deletion correction capped | 7.92 | 46.38 | 60.14% |

Prefer the full cap when maximum error matters. [All eight variants](dynamic_metrics.csv) and [per-update estimates](dynamic.csv) include the unsuccessful residual model.

## What the gains mean across batteries

The [battery-level audit](evidence.csv) compares the lag correction and the fully capped mixed-protocol correction against the original Notebook 36 forecasts. It resamples complete paired battery errors 10,000 times. These are retrospective intervals conditional on the chosen development predictions. They do not account for method selection.

| Task | MAE before → after | Cells better / worse / tied | 95% interval for reduction in MAE | Integer coverage |
|---|---:|---:|---:|---:|
| Early with charge | 4.35 → 4.06 | 15 / 7 / 0 | −0.07 to 0.64 | 68.18% |
| Early history | 4.38 → 4.09 | 15 / 7 / 0 | −0.08 to 0.66 | 70.45% |
| Rolling | 3.67 → 3.47 | 14 / 8 / 0 | 0.003 to 0.406 | 72.79% |
| Multi-protocol | 8.50 → 8.13 | 26 / 18 / 2 | −0.27 to 1.03 | 56.52% |

At cycle 50, the [nearest other-fold battery](neighbors.csv) had a median absolute lifetime difference of 5 cycles for 2C, 23 for 3C, 40 for R2.5 and 96 for R3. This diagnostic uses standardized capacity, constant-current and constant-voltage charge, mean discharge voltage, taper current, resistance and relaxation summaries. The gap depends on the features and does not bound the best achievable error.

Averaging estimates over the last twelve R3 origins increased mixed-protocol MAE to 8.64. Taking the median scored 8.61. A separate correction based on removing training cells from formation models worsened early MAE to 4.32 and rolling MAE to 3.60. These variants are excluded from the recommended forecasts.

All eight R3 and eight R2.5 batteries in the local XJTU archive already contribute to the development analysis. The nine other XJTU records consist of one right-censored 2C cell and eight satellite simulation cells with a different operating schedule. An independent replication of the same periodic protocols requires additional cells. Their complete trajectories should remain separate from method selection.
