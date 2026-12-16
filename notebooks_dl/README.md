# XJTU notebooks

Open **28-xjtu-formation-rul.ipynb** for the latest rolling RUL comparison. Its default results mode uses the saved CSVs and figure. The full run fits the lifetime models, compares the alternatives and refits the three attention seeds on each fold. The experiment uses one CPU thread and starts no server.

| Notebook | Purpose | Python implementation under `lifeguard_rul/` |
|---|---|---|
| 24 | Estimate current SOH | `xjtu_charge_preprocessing.py` |
| 25 | Early RUL and diagnostic comparisons | `xjtu_rul_diagnostics.py` |
| 26 | Reproduce the original rolling benchmark | `xjtu_rul_prognostics.py`, `xjtu_rul_plots.py` |
| 27 | Test temporal networks and state-aware GP models | `xjtu_temporal_*.py` |
| 28 | Combine early charge behavior, the GP and an attention TCN | `formation28.py`, `benchmark28.py`, `report28.py` |
| 28 alternatives | Temporal alignment, voltage curves and calibration | `dynamics28.py`, `voltage28.py`, `calibration28.py` |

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
