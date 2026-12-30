# Rolling remaining life across eight battery cohorts

The benchmark covers 3,254 forecast points on 112 evaluation cells. The primary score averages absolute errors within each battery, then weights batteries equally. Lower is better. See [all metrics](metrics.csv) and [individual forecasts](predictions.csv).

![Comparison and reference sensitivity](comparison.png)

## New cohorts

We applied the general transfer branch with three local reference batteries per cohort. It combines 75% fixed and 25% learned attention. Each forecast uses completed cycles before the update, starting at 50 and advancing by ten until measured 80% capacity end of life. Four of 13 CALCE cells lacked usable phases. All 40 MICH cells were retained. See [exclusions](exclusions.csv) and [splits](splits.csv).

* MICH (37 test cells) scored 42.13 cycles versus 45.36 for reference mean and 56.50 for XGBoost. The paired 95% interval for the advantage over reference mean spans −2.16 to 9.12 cycles. The lead is uncertain.
* CALCE (six test cells) scored 98.54 versus 28.41 for linear regression. The paired advantage was −70.13 cycles (−148.93 to −7.71). Every baseline did better. The worst proposed error reached 297.82 cycles.

Intervals resample whole evaluation batteries 2,000 times with the calibration split fixed. They omit training seed and support selection uncertainty. The separate ten-trial sensitivity analysis varies support selection. Zero shots uses the source ensemble and positive counts use fixed attention. MICH benefits from local examples while CALCE shows no consistent benefit. Neither attention variant resolves the CALCE failure. A useful next test is a routing rule selected on development cohorts and evaluated on another untouched cohort.

## Development evidence

The frozen Notebook 36 forecasts had the lowest MAE on all six previously studied cohorts. These comparisons match prediction points. The specialized pipeline had prior development and auxiliary inputs, including current charge on XJTU. Baselines use completed cycles and one training configuration each. These results cannot isolate architecture effects or establish a universal winner.
