# Attention models for remaining useful life

The evaluation compares each candidate with the existing model on the same batteries and forecast issues. Mean absolute error gives equal weight to each battery. The worst error is the largest absolute miss across issues. For coverage, a ten-cycle interval is centered on the rounded forecast and shifted right if its lower endpoint would be negative.

| Existing XJTU forecast | Batteries | Issues | MAE (cycles) | Maximum (cycles) | Ten-cycle coverage |
|---|---:|---:|---:|---:|---:|
| Early with current charge | 22 | 44 | 4.06 | 13.53 | 68.18% |
| Early using completed cycles | 22 | 44 | 4.09 | 13.52 | 70.45% |
| Rolling | 22 | 546 | 3.47 | 13.49 | 72.79% |
| Multi-protocol | 46 | 136 | 8.13 | 39.92 | 56.52% |

The Stanford_2 reference has 143 eligible batteries and 10,086 forecasts. The zero-shot reference MAE is 66.87 cycles. The supervised reference MAE is 52.65 cycles, with 19 labeled target batteries for fitting and a disjoint 19 for interval calibration in each rotation. Each query battery is evaluated once per forecast issue. The comparison uses completed cycles before each issue.

Repeated comparisons on XJTU and Stanford_2 are development benchmarks. Held-out archive experiments report their own training sources, eligibility criteria and label budgets.
