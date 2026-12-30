# Notebook 38 | Can a ten-cycle range be trusted?

**Only in limited situations.** For the 34 XJTU rolling forecasts with at most 20 predicted cycles left, the ten-cycle range covered 33 outcomes. Across all 546 updates its battery-weighted coverage fell to 71.15%. A narrow range should always show its observed coverage.

![Candidate errors and coverage](comparison.png)

## Matched rolling and early results

Battery MAE averages absolute error within a cell and then weights cells equally. Maximum error uses all rows. All values below are cycles except percentages. The early task combines cycles 50 and 100. Early, rolling and mixed protocols overlap and should not be pooled.

| Test | Baseline MAE | Candidate MAE | Maximum before → after | Ten-cycle coverage | Adaptive coverage / mean width |
|---|---:|---:|---:|---:|---:|
| XJTU early with current charge | 4.35 | 4.18 | 13.28 → 13.53 | 70.5% | 93.2% / 18.7 |
| XJTU early completed history | 4.38 | 4.18 | 13.28 → 13.52 | 68.2% | 93.2% / 24.4 |
| XJTU rolling | 3.67 | 3.49 | 13.28 → 13.49 | 71.2% | 95.1% / 18.1 |
| XJTU multiple protocols | 8.50 | 8.49 | 47.24 → 41.80 | 50.0% | 90.6% / 38.3 |
| CALCE | 98.54 | 44.72 | 297.82 → 160.57 | 6.7% | 22.3% / 30.5 |
| MICH | 42.13 | 39.23 | 134.34 → 182.96 | 9.7% | 33.2% / 38.1 |
| HUST | 158.41 | 120.72 | 868.09 → 881.20 | 8.7% | 85.7% / 413.1 |

At XJTU cycles 50 and 100, current-charge MAE went from 4.85 to 4.72 and 3.86 to 3.65. Mixed-protocol pooled MAE went from 8.55 to 8.52. The paired bootstrap intervals for mean improvement include zero on every XJTU task and MICH. These small gains could reflect sampling variation.

## What changed

* XJTU uses frozen Notebook 36 forecasts and the original battery folds. The bounded correction moves away from two weaker peers by up to 0.5% of predicted lifetime and retains the original 2C estimate. For protocols with a periodic endpoint grid in the training cells, it averages lifetime forecasts to date and limits large departures from peers. A separate experiment matching load phases across R3 and R2.5 worsened MAE to 10.09. The alternate schedule model had slightly better multi-protocol MAE (8.40) and worse maximum error (48). Early and rolling use different peer predictions. The original models remain available.
* CALCE and MICH use the same three reference batteries as Notebook 37. Extra Trees estimates the fraction of lifetime elapsed from changes in measured capacity. The prior carries more weight early. CALCE linear regression still wins at 28.41 cycles. MICH error at cycle 100 increased from 44.73 to 56.51 cycles.
* HUST is new to this benchmark. Of 77 cells, one failed the data check. Seed 38 assigned three reference cells, 19 calibration cells and 54 test cells. The threshold is 80% of the median capacity over the first ten cycles because the reference records ended above 80% of nominal capacity. Results are specific to this definition. A delayed transition from curve alignment to Extra Trees trained on synthetic variations of the three trajectories reduced rolling error while leaving early predictions unchanged.
* A separate HUST experiment used all 22 available reference and calibration cells for training. Voltage and current profiles with ridge regression feed into a capacity ensemble. MAE was 224.08 at cycle 50 and 110.67 over all updates, with a maximum of 785.54. These predictions have no independent calibration sample.
* Conditional diffusion estimated residual quantiles using an empirical Gaussian mixture and a probability-flow solver. Coverage reached 98.6% on XJTU with width 26.98, but only 10.5% on CALCE and 17.7% on MICH. It is unsuitable as the default.

## Uncertainty and limitations

The ten-cycle band is centered on the forecast and shifted up at zero. Adaptive intervals apply a finite-sample conformal rank to scaled absolute errors. The random checkpoint version samples one update per calibration cell and targets a random update on a random battery. The path version uses each cell's largest scaled error and targets the entire trajectory. Both 90% and 95% targets appear in the tables. They are empirical checks. Overlapping training folds, model selection and dataset shift preclude a general coverage guarantee.

XJTU uses retrospective leave-one-battery-out residual calibration. CALCE and MICH use a transfer stress test from six development cohorts with different predictors. The disagreement flag missed the shift on both cohorts. Treat novel protocols as uncalibrated. HUST uses 19 separate calibration batteries in the three-reference setting. The forecast uses only completed cycles. The evaluation results informed method selection, including the bounded correction and delayed warp. All results are exploratory. No cohort here constitutes a final untouched validation of the selected method.

[Paired comparisons](paired.csv) use 4,000 whole-cell bootstrap draws conditional on the saved predictions. [All models](models.csv) include unsuccessful alternatives. [Intervals](new_intervals.csv) list every requested range. Rebuild from the project root using `PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark38` with prior reports and trusted original archives.
