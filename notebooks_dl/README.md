# Battery health and lifetime notebooks

[Notebook 42](42-attention-rul-validation.ipynb) compares temporal and channel Transformers, kernel attention and fixed blends against matched XJTU and external RUL benchmarks. It displays saved results by default. Set `RUN_TRAINING = True` to rerun the experiments sequentially in Python Work. [Evaluation and results](../reports/lifeguard_validation42/summary.md)

[Notebook 41](41-stanford-transfer.ipynb) checks 143 new Stanford cells after excluding overlapping IDs. [Transfer results](../reports/lifeguard_validation41/summary.md).

[Notebook 40](40-cross-archive-transfer.ipynb) evaluates three additional archives and compares XJTU challengers. [Transfer audit](../reports/lifeguard_validation40/summary.md).

[Notebook 39](39-short-range-transfer.ipynb) compares short RUL intervals and supervised transfer. [Results and limitations](../reports/lifeguard_validation39/summary.md). Run after Notebook 38.

[Notebook 38](38-rul-uncertainty.ipynb) tests ten-cycle RUL ranges and adaptive intervals across early, rolling and multi-protocol tasks, including HUST transfer. [Results and limitations](../reports/lifeguard_validation38/summary.md). Run after Notebook 37.

[Notebook 36](36-voltage-thermal-rul.ipynb) checks 1,884 development forecasts. [Results and sensitivity](../reports/lifeguard_sdu_posterior_results/README.md#notebook-36-development-benchmark). Run after Notebook 35.

[Notebook 35](35-rolling-rul-benchmark.ipynb) combines XJTU and external RUL. [Development report](../reports/lifeguard_sdu_posterior_results/README.md). Rebuild from the project root with `PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark35`.

[Notebook 33](33-attention-rul.ipynb) compares XJTU rolling RUL and external three-shot attention. [Results and sensitivity](../reports/lifeguard_attention_transfer_results/summary.md). Rebuild with `PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark33` from the project root using the original local archives and saved baseline reports.

[Notebook 32](32-voltage-aware-rul.ipynb) compares rolling RUL on SDU, two Tongji chemistries and HNEI. [View results and limitations](../reports/lifeguard_rul_transfer_results/summary.md).

[Notebook 31](31-independent-transfer.ipynb) tests transfer from XJTU to SDU and Tongji. See the [external validation report](../reports/lifeguard_external_transfer_results/summary.md) for both zero-shot and few-shot errors.

Open [Notebook 30](30-xjtu-attention-soh.ipynb) for current SOH. The [report](../reports/lifeguard_xjtu_attention_soh_results/summary.md) and [replay](../simulation/deep-learning.html#soh) distinguish predictions before load from updates during discharge.

Open [Notebook 29](29-xjtu-attention-rul.ipynb) for the latest early, rolling and multi-protocol RUL results. The saved tables and figure are visible without running any code. [Read the report](../reports/lifeguard_xjtu_attention_rul_results/summary.md) or open the [interactive replay](../simulation/deep-learning.html) locally.

| Notebook | Purpose | Python implementation under `lifeguard_rul/` |
|---|---|---|
| 24 | Estimate current SOH | `xjtu_charge_preprocessing.py` |
| 25 | Early RUL and diagnostic comparisons | `xjtu_rul_diagnostics.py` |
| 26 | Reproduce the original rolling benchmark | `xjtu_rul_prognostics.py`, `xjtu_rul_plots.py` |
| 27 | Test temporal networks and state-aware GP models | `xjtu_temporal_*.py` |
| 28 | Combine early charge behavior, the GP and an attention TCN | `formation28.py`, `benchmark28.py`, `report28.py` |
| 28 alternatives | Temporal alignment, voltage curves and calibration | `dynamics28.py`, `voltage28.py`, `calibration28.py` |
| 29 | Compare attention, a direct Transformer and a hybrid for fixed rates | `attention29.py`, `early29.py`, `late29.py`, `benchmark29.py`, `report29.py` |
| 29 multi-protocol | Forecast lifetime across five operating protocols | `multi29.py`, `r25_29.py`, `r3_29.py` |
| 30 | Current SOH from charging, previous discharges and live sensor readings | `signals30.py`, `charge30.py`, `history30.py`, `partial30.py`, `benchmark30.py`, `report30.py` |
| 31 | External validation with three calibration batteries per cohort | `data31.py`, `transfer31.py`, `benchmark31.py`, `report31.py` |
| 32 | Voltage-aware RUL with zero or three calibration batteries | `alignment32.py`, `trend32.py`, `peers32.py`, `benchmark32.py`, `report32.py` |

## Reproduce Notebook 32

Open the executed notebook to view the saved tables. To rebuild the results set `RERUN = True` in a fresh kernel or run the following command from the project root.

```sh
PYTHONPATH=notebooks_dl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B -m lifeguard_rul.benchmark32
```

The run reads the trusted project archives `Dataset/{SDU,Tongji,HNEI}.zip`, the XJTU source table `reports/lifeguard_rul_charge_features_results/eol_audit.csv` and the saved Notebook 31 files `manifest.csv`, `metrics.csv` and `rul_predictions.csv`. It uses NumPy, pandas, Matplotlib and the local battery preprocessing modules. The notebook runs on one CPU thread. No GPU or background service is needed.

For ensemble inference use `alignment32.Ensemble(histories).forecast(support, [(cell_id, cycle)])`. For the original three-shot estimate use `alignment32.Model(histories).predict(support, [(cell_id, cycle)])`. Provide a mapping of cell IDs to feature frames with the columns in `benchmark32.FIELDS`. The issue must be at least cycle 50. Supply earlier measured discharges for each query and an empty mapping for zero-shot. For three-shot inference supply three disjoint references through their first measured 80% crossing, with their IDs mapped to crossing cycles. The model uses these external low-rate protocols. Notebook 29 retains the original XJTU branch.

## Reproduce Notebook 31

The notebook displays the saved results by default. Set `RERUN = True` to refit or run this command from the project root in the existing Python environment.

```sh
PYTHONPATH=notebooks_dl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m lifeguard_rul.benchmark31
```

Use the original XJTU data, `Dataset/SDU.zip`, `Dataset/Tongji.zip`, the matching JSON files in `Dataset/Life labels`, and the source tables `reports/lifeguard_xjtu_soh_v4_results/soh_predictions.csv` and `reports/lifeguard_rul_charge_features_results/eol_audit.csv`. The benchmark reads local pickle files from the trusted dataset archives.


## Reproduce Notebook 30

The default `RUN_MODE = "results"` uses saved files in `reports/lifeguard_xjtu_attention_soh_results/`. The full run requires `Dataset/XJTU/` or `Dataset/XJTU.zip`, the original Notebook 24 file at `reports/lifeguard_xjtu_soh_v4_results/soh_predictions.csv` and the Python Work environment with NumPy, pandas, SciPy, PyTorch, threadpoolctl and Matplotlib. Run from the repository root or set `RUN_MODE = "full"` in a fresh kernel.

```sh
PYTHONPATH=notebooks_dl python -B -m lifeguard_rul.benchmark30
python -B simulation/build_dashboard.py
```

The five folds keep batteries separate. Both neural models see the completed charge and pre-load rest. The history model also receives measured SOH from earlier cycles. The online system revises that estimate if a voltage jump interrupts normal discharge. This happened once in 6,937 records. The partial model waits for 2.80 V or the alarm. All comparisons retain the original discharge labels. Model design and guard thresholds were informed by these records. Test the frozen approach on new batteries before claiming generalization.

## Reproduce Notebook 29

The default `RUN_MODE = "results"` reads `reports/lifeguard_xjtu_attention_rul_results/`. To refit the new models, select `"full"` in a fresh kernel or run the following from the project root in Python Work. The benchmark uses one CPU thread and reuses earlier predictions.

```sh
PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark29
python -B simulation/build_dashboard.py
```

Keep the Notebook 28 prerequisites below, including the Notebook 27 exports `completed.csv`, `fixed_test.csv`, `predictions.csv` and `seed_predictions.csv`. The additional inputs are

- `Dataset/Life labels/XJTU_labels.json`
- `reports/lifeguard_xjtu_formation_rul_results/predictions.csv` from Notebook 28
- `early_fixed_test_predictions.csv`, `loco_early_predictions.csv` and `multiprotocol_cv_predictions.csv` in `reports/lifeguard_xjtu_rul_deep_prognostics_results/` from Notebook 26

The 22-battery study has five whole-battery folds. A separate four-battery split is also shown. At cycle 50 the model can use 49 completed cycles. The current-charge setting also permits the cycle 50 charge. The hybrid uses learned attention for a subset of 3C cells and ridge regression for 2C. The direct Transformer performed worse. The mixed study scores 136 checkpoints on 46 batteries using absolute error divided by observed total lifetime. R2.5 and RW keep their early lifetime estimate at later checkpoints.

All scores are exploratory. Model choices reflect repeated evaluation of these cells. Validate the frozen method on independent batteries before making generalization claims.

## Reproduce Notebook 28

Use the Python Work environment from the repository root. The saved comparison needs only the files in `reports/lifeguard_xjtu_formation_rul_results/`. To rerun, keep the raw XJTU pickle files in `Dataset/XJTU/` or `Dataset/XJTU.zip` and retain the following inputs under `reports/`.

- `lifeguard_rul_charge_features_results/eol_audit.csv`
- `lifeguard_digital_twin_validation_results/cell_splits.csv`
- `lifeguard_xjtu_rul_deep_prognostics_results/rolling_loco_predictions.csv`
- `lifeguard_xjtu_temporal_rul_results/` with predictions, seed predictions and run configuration from Notebook 27

Set `RUN_MODE = "full"` in Notebook 28 or run this foreground command in the active environment.

```sh
PYTHONPATH=notebooks_dl python -m lifeguard_rul.benchmark28
```

If Notebook 27 outputs are missing, first regenerate them with `PYTHONPATH=notebooks_dl python -m lifeguard_rul.xjtu_temporal_validation`. This repeats the more expensive model search and the separate multi-protocol study.

The primary metric is mean absolute RUL error averaged equally across 22 batteries. The maximum includes all 546 matched forecasts. Development used these same batteries repeatedly. Treat the scores as exploratory until the frozen method is tested on new batteries.

[Notebook 37](37-independent-validation.ipynb) compares rolling RUL against six baselines, including three-shot evaluation on CALCE and MICH. [Results and uncertainty](../reports/lifeguard_validation37/summary.md).
