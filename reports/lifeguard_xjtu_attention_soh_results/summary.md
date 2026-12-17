# Notebook 30 | Attention for current battery health

All 6,937 records from 23 batteries are included using the original five whole-battery folds. The primary MAE averages absolute errors within each battery and then across batteries equally. The pooled MAE weights each cycle equally. The maximum is the single largest miss. Targets apply to battery-balanced MAE below 0.05 pp and maximum below 1 pp. Values are percentage points.

![SOH comparison](overview.png)

| Method | MAE | Pooled MAE | Maximum | First 10 MAE | Last 20 MAE | Both targets |
|---|---:|---:|---:|---:|---:|---|
| 24 · Refit state-space | 0.08519 | 0.08163 | 2.28408 | 0.12932 | 0.11528 | No |
| 24 · V4 fusion | 0.08738 | 0.08327 | 2.29523 | 0.13963 | 0.11784 | No |
| 30 · Charge only | 0.04949 | 0.05071 | 2.45109 | 0.07005 | 0.07582 | No |
| 30 · History before reset correction | 0.03061 | 0.03162 | 2.39581 | 0.04784 | 0.04799 | No |
| 30 · Charge + past discharge | 0.03039 | 0.03132 | 2.39581 | 0.04784 | 0.04349 | No |
| 30 · Charge + alarm | 0.04925 | 0.05039 | 0.93777 | 0.07005 | 0.07101 | Yes |
| 30 · History + alarm | 0.03015 | 0.03101 | 0.53377 | 0.04784 | 0.03880 | Yes |
| 30 · Partial discharge | 0.02460 | 0.02589 | 0.23610 | 0.01359 | 0.03381 | Yes |

## When each estimate becomes available

- **Charge only** uses the completed charge and pre-load relaxation. Three learned heads query eight lagged charge tokens. Three training seeds are averaged. A causal guard limits spurious gains during abnormal recharge. The cutoff is later than Notebook 24’s 0.2 A taper.
- **Charge + past discharge** uses the same current charge plus previous measured discharge health. A three-head network attends over six tokens and estimates the next change. Three random initializations are averaged. A voltage regression handles the first cycle, then training peers help during formation. A recharge correction applied to 2 rows is experimental. The uncorrected attention result is included.
- **Online estimates** start with either of the above and update if voltage rises by more than 100 mV in less than two seconds under stable discharge current. At that instant, the system reports the integrated current already delivered as a lower bound. The model cannot anticipate such a recording fault at charge time.
- **Partial discharge** uses no past SOH. Three attention heads retrieve similar training curves and estimate remaining capacity using local slopes at the first 2.80 V crossing. An earlier alarm uses the same lower bound. This is a late estimate, with a median of 56.3 minutes of discharge already observed.

## Sensor event

XJTU_2C_battery-1, cycle 389. A 0.2705 V jump occurred 2857.02 seconds after loading. The pre-load history estimate was 81.9958%. The alarm updated it to 79.3639%. The recorded label is 79.6000%. The normal 2.50 V cutoff was not reached. The recorded capacity can understate true health.

## Interpretation

Both pre-load estimates miss the maximum target. The online comparisons include later sensor evidence on the alarm row. Never cite these as charge-only results. Current discharge capacity is used only to verify the label. Predictions are scored without rounding or removing flagged labels.

These are exploratory results. The original errors informed the model design and alarm rule. Only one alarm occurred. Its effectiveness on new faults is unknown. Validate on new batteries and independent sensor interruptions before deployment.
