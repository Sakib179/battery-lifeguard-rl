# SDU rolling lifetime update

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.posterior34` from the project root after Notebook 33. The script reads the original local archives and Notebook 33 forecasts.

This experimental correction compares four trailing nine-cycle SOH medians against histories of reference batteries measured within the same voltage window. A Gaussian lifetime prior keeps attention near the previous estimate. As the battery approaches 80% SOH, absolute health receives more weight than change since formation. The update is disabled at cycle 50 because the reference history offers too few comparable earlier states.

The original unguarded alignment produced a 182.10-cycle maximum error. The revised version adds coverage checks and a gradual increase in confidence. All 995 forecasts matched after removing future readings. Scores use all 796 positive-RUL observations from 14 batteries, weighting batteries equally.

| Window | Notebook 33 MAE / maximum | Revised MAE / maximum |
|---|---:|---:|
| Rolling | 12.06 / 30.26 | 11.88 / 29.61 |
| Cycle 50 | 13.10 / 29.48 | 13.10 / 29.48 |
| Cycle 100 | 13.11 / 29.41 | 13.34 / 28.96 |
| Last 50 | 5.16 / 20.75 | 3.89 / 13.10 |
| Last 20 | 4.44 / 20.75 | 3.27 / 11.69 |

The full rolling target remains unmet. Early prediction needs improvement. This heuristic uses no new trained weights. Repeated evaluation informed design, so fresh batteries are needed for independent confirmation.

## Formation attention

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.formation34` after the posterior experiment. The attention network estimates log lifetime differences between pairs of batteries from six eight-cycle patches. Training uses disjoint SDU protocols. Each ensemble member omits one training protocol. The original three calibration cells provide lifetime anchors. These experiments use extra training data and are exploratory.

| Variant | Rolling MAE / maximum | Cycle 50 MAE / maximum | Last 20 MAE / maximum |
|---|---:|---:|---:|
| Prior posterior | 11.875 / 29.605 | 13.10 / 29.48 | 3.27 / 11.69 |
| Same charge rate | 12.909 / 36.774 | 14.56 / 34.12 | 2.95 / 10.71 |
| Match discharge cutoff | 11.885 / 29.095 | 12.99 / 27.61 | 2.61 / 7.83 |
| Match cutoff and decay as 50 / issue age | 11.814 / 29.435 | 12.99 / 27.61 | 3.21 / 11.34 |

The same-rate network trained on 3 V cutoff cells increased MAE on the 2 V subgroup from 11.34 to 13.53 cycles. Matching cutoff at other charge rates reduced the regression. All incremental corrections reproduced with query signals truncated after cycle 49, conditional on the saved rolling posterior. See formation_metrics.csv for all windows.

## Grouped jackknife

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.jackknife34` after formation34. Every third cycle is omitted in turn from the two early measurement windows. The estimated bias correction shrinks with increasing jackknife variance and is limited to 20 cycles. The original rolling trajectory is preserved for estimating current health.

On the original 796 scored forecasts, three groups reduced MAE / maximum from 11.814 / 29.435 to 10.935 / 28.150. Five and fifteen groups worsened both metrics. This exploratory selection is sensitive to the grouping. Incremental corrections matched all 995 cutoff replays.

In a separate check applying the same correction directly to Notebook 33 phase across 20 alternate trios, average MAE changed from 38.30 to 37.97. The gain is small and the alternate results do not support a generalization claim. See jackknife_rotations.csv.

## Cycle-50 anchor

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.anchor35` after jackknife34. On SDU, combine the current rolling prediction with the initial projected endpoint. Add a bounded adjustment from the Notebook 32 zero-shot forecast, downweighting large disagreements. The contribution fades as predicted RUL falls below 100 cycles. The other cohorts retain Notebook 33.

| SDU variant | Battery MAE | Maximum |
|---|---:|---:|
| Previous jackknife | 10.935 | 28.150 |
| Source adjustment alone | 10.218 | 28.670 |
| Half persistence | 10.034 | 23.462 |
| Full persistence | 10.258 | 20.525 |

Half persistence had lower average error. Full persistence had lower peak error. The former gives 7.487 MAE and 23.638 maximum over 47 external batteries and 1,338 forecasts. The source estimate was recomputed from cycles before 50, and incremental fusion was replayed for all 995 SDU rows. This model selection used the original development split. The new combination has yet to be validated independently.

## Full pipeline sensitivity

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.rotations35` after anchor35. The script reconstructs the original blend, checks every forecast against the saved result, then refits on the same 20 alternate trios as Notebook 33. Auxiliary networks use disjoint cells and are shared across trials. See anchor_rotations.csv.

| Model | Mean of 20 MAEs | Median MAE | Largest error across trials |
|---|---:|---:|---:|
| Notebook 33 phase | 38.30 | 27.28 | 360.67 |
| Half persistence | 36.60 | 23.42 | 360.32 |
| Voltage fallback | 27.50 | 23.42 | 194.10 |

With no comparable discharge cutoff and equal or lower charge ceiling, the fallback uses Notebook 32's source-only estimate. It was developed after inspecting the largest errors. All 20 alternate trials still missed at least one target. The original split is unusually favorable. Do not treat its metrics as expected performance with arbitrary reference batteries.

## Fleet fallback experiment

The rotations35 command also tests a separate deployment scenario. It requires the first 49 completed cycles of every SDU fleet member, including unlabeled batteries. This is transductive inference. The three reference batteries still provide the only target lifetimes for fitting. The algorithm estimates relative degradation within voltage groups and scales it using the fleet median of source forecasts. It falls back to that estimate when reference coverage is absent or forecasts disagree strongly.

Across the 20 alternate trios, average MAE fell from 27.50 to 18.42 and the largest miss fell from 194.10 to 106.84. None passed both thresholds. The original split stayed at 10.03 / 23.46. Applying the fleet approach broadly instead gave 11.46 / 24.98 on the original split. The variant decisions used the same trials, so these are development results. Use anchor_rotations.csv for all trials and fleet_predictions.csv for the original scored rows.

## Learned forecast weighting

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.gate35` after anchor35. A neural attention gate weights eight forecasts using recent capacity changes and disagreement. Training uses auxiliary SDU protocols and the original three references, with simulated correlated forecast noise. Each evaluation battery is excluded from gate training. Incremental predictions reproduced from truncated sensor histories at all 995 issues.

Always using the gate worsened rolling MAE / maximum to 11.004 / 27.966 cycles. Limiting its adjustment to five cycles gave 10.776 / 24.418. The exploratory late variant ramps from zero weight at 100 predicted remaining cycles to full weight at 50. It scored 9.872 / 23.462 on all 796 positive-RUL forecasts, and 3.095 / 11.925 during the final 50 cycles. The gate uses predicted RUL to switch. Measured RUL defines only the evaluation windows. The noise assumptions and switching rule still require validation on independent cells.

## Cross-cohort attention

After gate35 run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.crossgate35`. Twelve external reference cells across four non-SDU cohorts generate training forecasts by predicting each reference with the other two in its group. The gate learns weights for eight forecasts. Validation on the three reference cells using a gate trained on the other cohorts determines whether to use the late update. Only Tongji1 enabled it. The final shared gate is refitted on all 12 references. This uses cross-cohort labeled data beyond the three local references. Performance remains exploratory because the base rules were informed by earlier development errors.

Tongji1 MAE / maximum changed from 6.525 / 18.900 to 6.136 / 18.153. The selected update passed forecast cutoff replay. Combined with the previous SDU late gate, the 47 external batteries yield 7.323 / 23.638 cycles. See latest_external.csv and crossgate_metrics.csv for the predictions and comparisons.

## Early signal audit

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.contrast35` after gate35. On the 14 scored SDU cells, correlation between cycle-50 signed error and mean signed error was 0.971. This is descriptive because the rolling estimate incorporates the initial forecast and the mean includes cycle 50.

The challenger ranks early measurements on four auxiliary protocols using absolute mean correlation with log life minus the standard deviation of those correlations. Two matching references calibrate the relative lifetime scale. All eight variants exceeded the incumbent 9.872 MAE. Results are in contrast_metrics.csv and initial_bias.csv. No challenger replaced the late gate.

## Raw discharge curves

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.voltage36` after gate35. Four convolutional attention models learn relative log lifetimes on pairs from 22 disjoint auxiliary cells, leaving out a different protocol per model. They compare early eight-cycle blocks at 96 positions on the discharge curve. Only compatible voltage windows receive the additional prediction. All 796 scored forecasts remain in the evaluation.

| Candidate | Battery MAE | Maximum |
|---|---:|---:|
| Late gate | 9.872 | 23.462 |
| Both channels as a replacement on compatible cells | 39.842 | 262.233 |
| Both channels with uncertainty weighting | 10.006 | 21.468 |
| Capacity at fixed voltages with weighting | 10.380 | 27.300 |
| Voltage at fixed discharge fractions with weighting | 9.749 | 22.764 |

The strongest MAE came from voltage at fixed fractions of completed discharges. This is an exploratory comparison using the original development cohort. Notebook 35 remains the prior benchmark. See voltage_metrics.csv and voltage_predictions.csv for the new results.

## Initialization and voltage window sensitivity

After voltage36, run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.stability36` then `PYTHONPATH=notebooks_dl python -m lifeguard_rul.deep36`. Seeds 36 through 45 are equally weighted. Eight of ten runs improved MAE over late_gate and ten improved the maximum. Mean predictions scored 9.806 / 22.155. Reducing the update when seeds disagreed lowered maximum error but increased MAE.

The second experiment used eight additional training batteries at a 2 V cutoff under two other charging protocols. Each network omitted one protocol. With both cutoff groups, voltage at fixed discharge fractions gave 9.692 / 22.155. Adding capacity as a second channel worsened MAE to 10.767. These are reused development cells. The increase in auxiliary data and the small protocol count limit comparisons. See stability_metrics.csv and deep_metrics.csv.

## Temperature sensitivity

After deep36 run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.thermal36`. The model removes linear age trends in 15-cycle blocks before estimating how early features vary with temperature. The selected correction uses mean charging temperature relative to 25 °C and all three reference batteries. SDU MAE moved from 9.692 to 9.158 and maximum rose from 22.155 to 22.934. Combined external MAE / maximum was 7.110 / 23.638.

Fitting the same correction on other charging rates increased MAE to 11.802. Omitting each reference in turn from thermal fitting yielded 10.123, 11.170 and 8.345. These are sensitivity tests. No reference was excluded from the selected correction. The coefficients are observational and the choice of correction used development scores. See thermal_metrics.csv and thermal_external.csv.

## Equal-cell thermal calibration

Run `PYTHONPATH=notebooks_dl python -m lifeguard_rul.robust36` after thermal36. Fit temperature slopes separately to each of the three original references. Take the median per feature. This avoids letting a single unusual slope determine the correction. Using only voltage-matched slopes scored 12.148 MAE on SDU. The median scored 8.463 MAE and 23.428 maximum. The incremental correction reproduced with all sensor rows at and after the issue removed for all 995 SDU forecasts.

Across 47 external cells and 1,338 positive-RUL forecasts the equal-cell MAE was 6.903 and maximum was 23.638. The pooled MAE was 7.993. SDU by itself exceeds the target. These scores are for the original development split. The auxiliary training and prior development choices remain part of the model. See robust_external.csv and robust_metrics.csv.

## Notebook 36 development benchmark

Rebuild after Notebook 35 with `PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark36`. The latest tables are final36_metrics.csv, final36_forecasts.csv and final36_cells.csv. Earlier sections record intermediate experiments.

The last correction estimates a slope for each reference cell from the first 49 cycles. It adjusts resting and initial charging voltage for measured discharge temperature rise. The model is refitted on the three original references. Its forecast shift is limited to 20 cycles and fades near the longest supported lifetime and near the endpoint. It uses the prior predicted endpoint to set that weight. The incremental inputs passed prefix replay on all 995 SDU issues.

The SDU MAE was 7.501 with half the supported shift, 7.175 with three quarters and 6.989 with the full shift. All development variants are in normalize_metrics.csv. The full shift was selected after examining evaluation errors. This is adaptive reuse of the evaluation set. It makes the numbers unsuitable as independent confirmation. The threshold margins are small. Freeze this configuration before collecting a fresh test cohort. Earlier alternate-reference results concern different versions and do not validate this model.

Battery-balanced MAE averages the mean absolute errors of individual cells. Pooled MAE weights each forecast equally. The strict targets apply to battery-balanced MAE and single maximum over the complete rolling evaluation. SDU pooled MAE remains 7.473. Combined external pooled MAE is 6.911.
