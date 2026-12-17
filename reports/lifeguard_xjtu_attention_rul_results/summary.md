# Notebook 29 | Attention for battery life prediction

## Was the target met?

Early RUL requires battery MAE below 7 cycles and maximum error below 20 cycles at both checkpoints. Multi-protocol MAPE must stay below 3% across all 136 forecasts. All comparisons use full precision.

| Study | Input | Checkpoint or stage | Cells | Points | Previous MAE | New MAE | Previous max | New max |
|---|---|---|---:|---:|---:|---:|---:|---:|
| early | completed_history | 50 | 22 | 22 | 11.748 | 5.194 | 35.122 | 18.593 |
| early | completed_history | 100 | 22 | 22 | 12.654 | 4.717 | 27.917 | 18.112 |
| early | current_charge | 50 | 22 | 22 | 11.813 | 5.306 | 35.755 | 18.612 |
| early | current_charge | 100 | 22 | 22 | 12.576 | 4.555 | 27.939 | 17.776 |
| fixed | completed_history | 50 | 4 | 4 | 12.971 | 2.385 | 24.130 | 3.861 |
| fixed | completed_history | 100 | 4 | 4 | 12.143 | 2.470 | 25.436 | 4.941 |
| fixed | current_charge | 50 | 4 | 4 | 13.497 | 2.464 | 24.386 | 3.861 |
| fixed | current_charge | 100 | 4 | 4 | 12.222 | 2.532 | 25.723 | 5.183 |
| rolling | current_charge | overall | 22 | 546 | 6.853 | 4.267 | 22.744 | 18.612 |
| rolling | current_charge | early | 22 | 110 | 7.980 | 5.163 | 22.744 | 18.612 |
| rolling | current_charge | mid | 22 | 183 | 6.657 | 4.015 | 20.837 | 18.380 |
| rolling | current_charge | knee | 22 | 93 | 3.591 | 2.089 | 15.654 | 9.787 |
| rolling | current_charge | final50 | 22 | 101 | 4.675 | 2.635 | 17.015 | 12.572 |
| rolling | current_charge | final20 | 22 | 35 | 2.710 | 1.497 | 12.520 | 7.225 |
| rolling | current_charge | all_positive | 22 | 555 | 6.785 | 4.225 | 22.744 | 18.612 |

Early and fixed comparisons use Notebook 26’s Hybrid PI-Transformer as the reference. Rolling uses Notebook 28. MAE averages absolute errors within each battery, then averages over batteries. Max is the largest individual error. All errors above are in cycles.

## Five-protocol comparison

MAPE is the mean of 100 × absolute RUL error divided by observed EOL. Each checkpoint has equal weight in both MAPE and the multi-protocol MAE. This measures lifetime-relative error within known protocols.

| Group | Points | Notebook 26 MAPE | Notebook 29 MAPE | MAE (cycles) | Max (cycles) |
|---|---:|---:|---:|---:|---:|
| All | 136 | 5.613% | 2.207% | 8.841 | 47.241 |
| 2C | 21 | 1.057% | 0.704% | 2.842 | 5.996 |
| 3C | 43 | 7.410% | 2.531% | 6.020 | 21.689 |
| R2.5 | 24 | 3.696% | 2.053% | 11.732 | 38.561 |
| R3 | 24 | 7.914% | 2.933% | 20.130 | 47.241 |
| RW | 24 | 5.993% | 2.367% | 4.964 | 12.005 |
| Cycle 50 | 46 | 5.648% | 2.293% | 9.162 | 47.241 |
| Cycle 100 | 46 | 5.817% | 2.297% | 8.287 | 38.561 |
| Cycle 150 | 44 | 5.363% | 2.022% | 9.085 | 39.450 |

![Error comparison](overview.png)

## Model and evaluation

- Early and rolling tests use the original five whole-battery folds, 22 verified batteries and one censored battery. Completed history ends at the preceding cycle. Current charge also permits the issue charge. The separate four-battery holdout has its own training set.
- The fixed-rate endpoint is the first valid reference discharge at or below 80% of nominal capacity. The 546 matched rolling checkpoints remain primary. All 555 positive-RUL checkpoints are a sensitivity check. The final 20 and 50 cycles are defined only after forecasting.
- At 3C, three trainable attention heads compare CV currents and post-discharge relaxation across batteries. For each training query the attention memory excludes its own battery. In the other voltage group, a bounded log-life estimate can extend predictions past training support. This exploratory adjustment affects few cells. The without_extension results in metrics.csv quantify its effect.
- As 3C health declines, multiple heads match recent trends to training trajectories. Their reliability is estimated by holding out entire training cells. At 2C a smaller ridge model estimates lifetime from replenishment and CV expansion using at most the first 149 cycles. Its predicted EOL then stays fixed.
- The five-protocol study uses its own fold assignments and published mixed-rate endpoints. It compares similar charge or discharge phases using several attention bandwidths. R2.5 and RW estimate EOL from the first 49 cycles or fewer. Later checkpoints subtract elapsed cycles. R3 uses updated discharge histories.

## Model checks

| Rolling model | MAE | Max |
|---|---:|---:|
| Hybrid PI-Transformer | 9.564 | 35.953 |
| E0 | 9.368 | 36.496 |
| consensus | 8.796 | 32.074 |
| notebook28 | 6.853 | 22.744 |
| patch | 14.962 | 86.184 |
| loghead | 31.379 | 181.081 |
| radial | 5.525 | 19.335 |
| learned | 5.561 | 19.335 |
| without_memory | 5.151 | 18.612 |
| without_extension | 4.586 | 20.625 |
| attention29 | 4.267 | 18.612 |

Patch and loghead are independent outputs of a two-block, four-head Transformer trained over three seeds. It reads five formation and five recent patches. The main attention29 forecast uses the smaller specialist models. The existing Notebook 27 TCN and Notebook 28 reference predictions were reused and checked against their original folds.

## Uncertainty and limits

| Study | Input | Cycle | Change | Descriptive 95% interval | Improved cells |
|---|---|---|---:|---|---:|
| early | completed_history | 50 | -6.554 cycles | [-10.645, -2.849] | 13/22 |
| early | completed_history | 100 | -7.936 cycles | [-11.359, -4.564] | 18/22 |
| early | current_charge | 50 | -6.507 cycles | [-10.687, -2.787] | 13/22 |
| early | current_charge | 100 | -8.021 cycles | [-11.311, -4.749] | 18/22 |
| rolling | current_charge | overall | -2.586 cycles | [-3.755, -1.512] | 19/22 |
| multi | current_charge | overall | -3.406 pp | [-4.704, -2.201] | 32/46 |

Negative change means lower error. Intervals use 10,000 paired resamples of whole batteries within protocol. They omit model selection and training uncertainty. The multi-protocol change is in MAPE percentage points.

Verified 591 raw input prefixes, 187 isolated fixed-rate replays and 136 mixed-benchmark replays. Test labels and future observations were withheld from the additional layers. See run_config.json for input and source hashes.

**Exploratory results.** These batteries informed feature, window, protocol and model choices across repeated trials. The measured improvements may be optimistic. Freeze this recipe and test on independent cells before publication. There is no calibrated prediction interval for Notebook 29.
