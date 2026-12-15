"""Prepare the recorded SOH and early RUL benchmarks for browser replay."""

import csv
import json
from collections import defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SOH_ARCHIVE = REPORTS / "lifeguard_xjtu_soh_v4_results"
SOH_CURRENT = REPORTS / "lifeguard_xjtu_soh_v4_only_results"
RUL_EARLY = REPORTS / "lifeguard_xjtu_rul_early_results"
RUL_DIAGNOSTIC = REPORTS / "lifeguard_xjtu_rul_diagnostic_results"
RUL_PROGNOSTICS = REPORTS / "lifeguard_xjtu_rul_deep_prognostics_results"
EOL_AUDIT = REPORTS / "lifeguard_rul_charge_features_results" / "eol_audit.csv"

PROGNOSTIC_MODELS = ("PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")
BATCH_ORDER = {"2C": 0, "3C": 1, "R2.5": 2, "R3": 3, "RW": 4}

SOH_MODELS = {
    "hybrid_soh_pct": "V4 causal fusion",
    "state_space_soh_pct": "Refit state-space",
    "v3_state_space_soh_pct": "V3 state-space",
    "phase_soh_pct": "CC–CV baseline",
    "adaptive_soh_pct": "Refit adaptive CC–CV",
    "cct_soh_pct": "Original CCT-Net",
    "ridge_soh_pct": "Guarded Ridge",
}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    value = float(value)
    if not isfinite(value):
        raise ValueError("Expected a finite benchmark measurement.")
    return value


def optional(value):
    return number(value) if value else None


def cell_sort_key(name):
    parts = name.split("_")
    batch = parts[1]
    index = int(name.rsplit("-", 1)[1])
    return (BATCH_ORDER.get(batch, 99), batch, index)


def soh_summary(group, column):
    """Keep the notebook's equal-battery weighting for mean error."""
    by_cell = defaultdict(list)
    grades = []
    for row in group:
        error = abs(number(row[column]) - number(row["observed_soh_pct"]))
        cell = row["cell_id"]
        by_cell[cell].append(error)
        grades.append((error, cell, int(row["cycle"])))
    peak, cell, cycle = max(grades, key=lambda grade: grade[0])
    return {
        "mae": mean(mean(values) for values in by_cell.values()),
        "max": peak, "worstCell": cell, "worstCycle": cycle,
        "rows": len(grades), "cells": len(by_cell),
    }


def load_soh(directory):
    records = rows(directory / "soh_predictions.csv")
    by_cell = defaultdict(list)
    for row in records:
        by_cell[row["cell_id"]].append(row)
    if len(by_cell) != 23 or len(records) != 6937:
        raise ValueError("The saved SOH evaluation must cover 23 batteries and 6,937 cycles.")
    folds = {row["fold"] for row in records}
    if len(folds) != 5 or "" in folds:
        raise ValueError("The saved SOH evaluation must cover five test folds.")
    flags = {
        (row["cell_id"], int(row["cycle"])): {
            "reason": row["reason"],
            "minimum": optional(row["minimum_discharge_voltage_v"]),
            "maximum": optional(row["maximum_discharge_voltage_v"]),
        }
        for row in rows(directory / "label_audit.csv")
    }
    groups = {
        "full": records,
        "first": [row for row in records if int(row["cycle"]) <= 10],
        "last": [row for row in records if row["last_20"] == "True"],
    }
    clean = [row for row in records if (row["cell_id"], int(row["cycle"])) not in flags]
    conflicts = [row for row in records if row["phase_conflict"] == "True"]
    metrics = {
        column: {name: soh_summary(group, column) for name, group in groups.items()}
        for column in SOH_MODELS
    }

    cells = {}
    for cell in sorted(by_cell, key=lambda name: (name.split("_")[1], int(name.rsplit("-", 1)[1]))):
        trace = sorted(by_cell[cell], key=lambda row: int(row["cycle"]))
        cycles = [int(row["cycle"]) for row in trace]
        if len(set(cycles)) != len(cycles):
            raise ValueError(f"Duplicate SOH cycles for {cell}.")
        cell_folds = {row["fold"] for row in trace}
        if len(cell_folds) != 1:
            raise ValueError(f"Expected one SOH test fold for {cell}.")
        cells[cell] = {
            "rate": trace[0]["rate"],
            "fold": trace[0]["fold"],
            "cycles": cycles,
            "measured": [round(number(row["observed_soh_pct"]), 4) for row in trace],
            "predictions": {
                column: [round(number(row[column]), 5) for row in trace] for column in SOH_MODELS
            },
            "last": [int(row["cycle"]) for row in trace if row["last_20"] == "True"],
            "flags": {cycle: flags[cell, cycle] for cycle in cycles if (cell, cycle) in flags},
            "chargeFlags": [int(row["cycle"]) for row in trace if row["usable_charge"] == "False"],
            "phaseConflicts": [int(row["cycle"]) for row in trace if row["phase_conflict"] == "True"],
        }
    if not flags.keys() <= {(cell, cycle) for cell, trace in cells.items() for cycle in trace["cycles"]}:
        raise ValueError("A flagged discharge label is missing from the SOH predictions.")
    return {
        "models": SOH_MODELS, "cells": cells, "metrics": metrics, "report": directory.name,
        "foldCount": len(folds),
        "evidence": {
            "sensitivity": soh_summary(clean, "hybrid_soh_pct"),
            "conflicts": soh_summary(conflicts, "hybrid_soh_pct") if conflicts else None,
        },
    }


def load_rul(soh_cells):
    eol = {row["cell_id"]: int(row["observed_eol_cycle"]) for row in rows(EOL_AUDIT)
           if row["event_status"] == "observed"}
    predictions = {}
    for directory in (RUL_EARLY, RUL_DIAGNOSTIC):
        for row in rows(directory / "predictions.csv"):
            cell = row["cell_id"]
            cycle = int(number(row["cycle"]))
            observed = number(row["observed_rul_cycles"])
            prediction = number(row["predicted_rul_cycles"])
            if cell not in soh_cells or cycle not in (50, 100) or prediction < 0:
                raise ValueError(f"Invalid RUL forecast for {cell} at cycle {cycle}.")
            if observed != eol[cell] - cycle or number(row["observed_eol_cycle"]) != eol[cell]:
                raise ValueError(f"Inconsistent RUL label for {cell} at cycle {cycle}.")
            key = (row["protocol"], cycle, row["model"], cell)
            result = {
                "cell": cell, "cycle": cycle, "model": row["model"], "protocol": row["protocol"],
                "observed": observed, "predicted": prediction, "eol": eol[cell],
                "chargeEol": optional(row.get("charge_estimated_eol")),
                "differentialEol": optional(row.get("differential_estimated_eol")),
            }
            if key in predictions and not isclose(predictions[key]["predicted"], prediction, abs_tol=1e-7):
                raise ValueError(f"Conflicting forecasts for {key}.")
            predictions[key] = result
    fixed_nb26 = RUL_PROGNOSTICS / "early_fixed_test_predictions.csv"
    if fixed_nb26.is_file():
        for row in rows(fixed_nb26):
            if row["model"] not in PROGNOSTIC_MODELS:
                continue
            cell = row["cell_id"]
            cycle = int(round(number(row["cycle"])))
            observed = number(row["observed_rul_cycles"])
            prediction = number(row["predicted_rul_cycles"])
            eol_val = int(round(number(row["observed_eol_cycle"])))
            if cell not in soh_cells or cycle not in (50, 100) or prediction < 0:
                raise ValueError(f"Invalid NB26 RUL forecast for {cell} at cycle {cycle}.")
            if eol_val != eol[cell] or not isclose(observed, eol[cell] - cycle, abs_tol=1e-6):
                raise ValueError(f"Inconsistent NB26 RUL label for {cell} at cycle {cycle}.")
            key = (row["protocol"], cycle, row["model"], cell)
            result = {
                "cell": cell, "cycle": cycle, "model": row["model"], "protocol": row["protocol"],
                "observed": observed, "predicted": prediction, "eol": eol[cell],
                "chargeEol": None, "differentialEol": None,
            }
            if key in predictions and not isclose(predictions[key]["predicted"], prediction, abs_tol=1e-7):
                raise ValueError(f"Conflicting forecasts for {key}.")
            predictions[key] = result
    cells = sorted({key[3] for key in predictions})
    if len(cells) != 4:
        raise ValueError("The early RUL comparison must cover exactly four fixed test cells.")
    models = defaultdict(set)
    for protocol, _, model, _ in predictions:
        models[protocol].add(model)
    for protocol, names in models.items():
        for model in names:
            if any((protocol, cycle, model, cell) not in predictions for cell in cells for cycle in (50, 100)):
                raise ValueError(f"Incomplete RUL forecasts for {model} in {protocol}.")

    pair = ("XJTU_3C_battery-9", "XJTU_3C_battery-13")
    for cell in pair:
        if len(soh_cells[cell]["cycles"]) != len(soh_cells[cell]["measured"]):
            raise ValueError(f"Mismatched SOH cycle/measurement lengths for {cell}.")
    left, right = (dict(zip(soh_cells[cell]["cycles"], soh_cells[cell]["measured"])) for cell in pair)
    comparison = {}
    for cycle in (50, 100):
        prefix = sorted(n for n in left.keys() & right.keys() if n < cycle)
        comparison[cycle] = {
            "cycles": prefix, "left": [left[n] for n in prefix], "right": [right[n] for n in prefix],
            "rms": sqrt(mean((left[n] - right[n]) ** 2 for n in prefix)),
        }
    return {
        "cells": cells, "records": list(predictions.values()),
        "peer": {"cells": pair, "eol": [eol[cell] for cell in pair], "checkpoints": comparison},
        "weights": json.loads((RUL_DIAGNOSTIC / "run_config.json").read_text(encoding="utf-8"))["weights"],
    }


def load_rul_prognostics(soh_cells):
    required = (
        RUL_PROGNOSTICS / "run_config.json",
        RUL_PROGNOSTICS / "loco_early_predictions.csv",
        RUL_PROGNOSTICS / "loco_early_metrics.csv",
        RUL_PROGNOSTICS / "rolling_loco_predictions.csv",
        RUL_PROGNOSTICS / "rolling_loco_metrics.csv",
        RUL_PROGNOSTICS / "censored_cell_audit.csv",
        RUL_PROGNOSTICS / "multiprotocol_cv_predictions.csv",
        RUL_PROGNOSTICS / "multiprotocol_cv_metrics.csv",
    )
    if not all(path.is_file() for path in required):
        return None

    cfg = json.loads((RUL_PROGNOSTICS / "run_config.json").read_text(encoding="utf-8"))
    config_payload = {
        "blendWeightDl": round(number(cfg["blend_weight_dl"]), 4),
        "conformalMultiplier": round(number(cfg["conformal_90_multiplier"]), 4),
        "totalCells": int(cfg["total_cells"]),
        "seeds": cfg["config"]["seeds"],
        "batches": cfg["config"]["batches"],
    }

    early_rows = rows(RUL_PROGNOSTICS / "loco_early_predictions.csv")
    early_models = ("Hybrid PI-Transformer", "PIDegradationNet (DL)", "StateAwareGP", "Protocol Median")
    early_records = []
    early_cells = set()
    for row in early_rows:
        cell = row["cell_id"]
        if cell not in soh_cells or cell == "XJTU_2C_battery-4":
            raise ValueError(f"Unexpected cell in loco_early_predictions: {cell}")
        early_cells.add(cell)
        early_records.append({
            "fold": int(row["fold"]),
            "cell": cell,
            "batch": row["batch"],
            "cycle": int(round(number(row["cycle"]))),
            "protocol": row["protocol"],
            "eol": int(round(number(row["observed_eol_cycle"]))),
            "observed": round(number(row["observed_rul_cycles"]), 4),
            "models": {m: round(number(row[m]), 4) for m in early_models},
            "lower90": round(number(row["lower_90"]), 4),
            "upper90": round(number(row["upper_90"]), 4),
        })
    if len(early_rows) != 88 or len(early_cells) != 22:
        raise ValueError(f"Expected 88 early22 rows across 22 cells, got {len(early_rows)} / {len(early_cells)}.")

    early_metrics = [
        {
            "protocol": row["Protocol"],
            "cycle": int(round(number(row["Cycle"]))),
            "cohort": row["Cohort"],
            "model": row["Model"],
            "mae": round(number(row["MAE"]), 4),
            "rmse": round(number(row["RMSE"]), 4),
            "medianAe": round(number(row["Median AE"]), 4),
            "max": round(number(row["Max Error"]), 4),
            "mape": round(number(row["MAPE (%)"]), 4),
            "within10": round(number(row["Within 10%"]), 2),
            "cov90": round(number(row["90% Cov (%)"]), 2) if row.get("90% Cov (%)") else None,
        }
        for row in rows(RUL_PROGNOSTICS / "loco_early_metrics.csv")
    ]
    early22 = {
        "cells": sorted(early_cells, key=cell_sort_key),
        "models": list(early_models),
        "records": early_records,
        "metrics": early_metrics,
    }

    rolling_rows = rows(RUL_PROGNOSTICS / "rolling_loco_predictions.csv")
    if len(rolling_rows) != 546:
        raise ValueError(f"Expected 546 rolling LOCO rows, got {len(rolling_rows)}.")
    rolling_by_cell = defaultdict(list)
    for row in rolling_rows:
        rolling_by_cell[row["cell_id"]].append(row)
    if len(rolling_by_cell) != 22:
        raise ValueError(f"Expected 22 verified cells in rolling predictions, got {len(rolling_by_cell)}.")

    rolling_models = ("Hybrid PI-Transformer", "StateAwareGP", "PIDegradationNet (DL)", "Notebook 11")
    rolling_cells_map = {}
    for cell, trace in rolling_by_cell.items():
        ordered = sorted(trace, key=lambda r: int(round(number(r["cycle"]))))
        rolling_cells_map[cell] = {
            "fold": int(ordered[0]["fold"]),
            "batch": ordered[0]["batch"],
            "status": "observed",
            "eol": int(round(number(ordered[0]["observed_eol_cycle"]))),
            "lastObs": int(round(number(ordered[0]["last_obs"]))),
            "cycles": [int(round(number(r["cycle"]))) for r in ordered],
            "soh": [round(number(r["soh_curr"]), 4) for r in ordered],
            "observed": [round(number(r["observed_rul_cycles"]), 4) for r in ordered],
            "lifeFrac": [round(number(r["life_frac_pct"]), 2) for r in ordered],
            "models": {m: [round(number(r[m]), 4) for r in ordered] for m in rolling_models},
            "lower90": [round(number(r["lower_90"]), 4) for r in ordered],
            "upper90": [round(number(r["upper_90"]), 4) for r in ordered],
        }

    cens_rows = rows(RUL_PROGNOSTICS / "censored_cell_audit.csv")
    if len(cens_rows) != 35 or any(r["cell_id"] != "XJTU_2C_battery-4" or r["status"] != "right_censored" for r in cens_rows):
        raise ValueError("Invalid censored_cell_audit.csv data for XJTU_2C_battery-4.")
    cens_ordered = sorted(cens_rows, key=lambda r: int(round(number(r["cycle"]))))
    last_obs_cens = int(round(number(cens_ordered[0]["last_obs"])))
    if last_obs_cens != 395:
        raise ValueError(f"Expected last_obs == 395 for XJTU_2C_battery-4, got {last_obs_cens}.")
    rolling_cells_map["XJTU_2C_battery-4"] = {
        "fold": int(cens_ordered[0]["fold"]),
        "batch": cens_ordered[0]["batch"],
        "status": "right_censored",
        "eol": None,
        "lastObs": 395,
        "lastSoh": round(soh_cells["XJTU_2C_battery-4"]["measured"][-1], 2),
        "cycles": [int(round(number(r["cycle"]))) for r in cens_ordered],
        "soh": [round(number(r["soh_curr"]), 4) for r in cens_ordered],
        "observed": None,
        "minSurvivingRul": [round(395.0 - int(round(number(r["cycle"]))), 4) for r in cens_ordered],
        "models": {
            m: [round(number(r[m]), 4) for r in cens_ordered]
            for m in ("Hybrid PI-Transformer", "StateAwareGP", "PIDegradationNet (DL)")
        },
        "lower90": [round(number(r["lower_90"]), 4) for r in cens_ordered],
        "upper90": [round(number(r["upper_90"]), 4) for r in cens_ordered],
    }

    ordered_rolling_cells = {cell: rolling_cells_map[cell] for cell in sorted(rolling_cells_map, key=cell_sort_key)}
    rolling_metrics = []
    stages_in_order = []
    for row in rows(RUL_PROGNOSTICS / "rolling_loco_metrics.csv"):
        stage = row["Lifecycle Stage"]
        if stage not in stages_in_order:
            stages_in_order.append(stage)
        rolling_metrics.append({
            "stage": stage,
            "cohort": row["Cohort"],
            "cells": int(row["Cells"]),
            "rows": int(row["Rows"]),
            "models": {
                "Hybrid PI-Transformer": round(number(row["Hybrid PI-Transformer MAE"]), 4),
                "StateAwareGP": round(number(row["StateAwareGP MAE"]), 4),
                "PIDegradationNet (DL)": round(number(row["PIDegradationNet (DL) MAE"]), 4),
                "Notebook 11": round(number(row["Notebook 11 MAE"]), 4),
            },
            "cov90": round(number(row["90% Cov (%)"]), 2),
        })
    rolling = {
        "cells": ordered_rolling_cells,
        "censoredCell": "XJTU_2C_battery-4",
        "verifiedCount": 22,
        "matchedRows": 546,
        "models": list(rolling_models),
        "stages": stages_in_order,
        "metrics": rolling_metrics,
    }

    mp_rows = rows(RUL_PROGNOSTICS / "multiprotocol_cv_predictions.csv")
    mp_cells = {r["cell_id"] for r in mp_rows}
    if len(mp_rows) != 136 or len(mp_cells) != 46:
        raise ValueError(f"Expected 136 multiprotocol rows across 46 cells, got {len(mp_rows)} / {len(mp_cells)}.")
    mp_records = []
    for row in sorted(mp_rows, key=lambda r: (cell_sort_key(r["cell_id"]), int(round(number(r["cycle"]))))):
        mp_records.append({
            "fold": int(row["fold"]),
            "cell": row["cell_id"],
            "batch": row["batch"],
            "cycle": int(round(number(row["cycle"]))),
            "eol": int(round(number(row["observed_eol_cycle"]))),
            "observed": round(number(row["observed_rul_cycles"]), 4),
            "models": {m: round(number(row[m]), 4) for m in early_models},
            "lower90": round(number(row["lower_90"]), 4),
            "upper90": round(number(row["upper_90"]), 4),
        })
    eols = [rec["eol"] for rec in mp_records]
    mp_metrics = [
        {
            "protocol": row["Protocol"],
            "cells": int(row["Cells"]),
            "checkpoints": int(row["Checkpoints"]),
            "model": row["Model"],
            "mae": round(number(row["MAE"]), 4),
            "rmse": round(number(row["RMSE"]), 4),
            "medianAe": round(number(row["Median AE"]), 4),
            "max": round(number(row["Max Error"]), 4),
            "mape": round(number(row["MAPE (%)"]), 4),
            "within10": round(number(row["Within 10%"]), 2),
            "cov90": round(number(row["90% Cov (%)"]), 2) if row.get("90% Cov (%)") else None,
        }
        for row in rows(RUL_PROGNOSTICS / "multiprotocol_cv_metrics.csv")
    ]
    multiprotocol = {
        "batches": ["All", "2C", "3C", "R2.5", "R3", "RW"],
        "models": list(early_models),
        "cellCount": len(mp_cells),
        "checkpointCount": len(mp_records),
        "eolRange": [min(eols), max(eols)],
        "records": mp_records,
        "metrics": mp_metrics,
    }

    return {
        "config": config_payload,
        "early22": early22,
        "rolling": rolling,
        "multiprotocol": multiprotocol,
    }


def load_dl_replay():
    directory = SOH_CURRENT if (SOH_CURRENT / "soh_predictions.csv").is_file() else SOH_ARCHIVE
    required = (directory / "soh_predictions.csv", directory / "label_audit.csv",
                RUL_EARLY / "predictions.csv", RUL_DIAGNOSTIC / "predictions.csv",
                RUL_DIAGNOSTIC / "run_config.json", EOL_AUDIT)
    if not all(path.is_file() for path in required):
        return None
    soh = load_soh(directory)
    payload = {"soh": soh, "rul": load_rul(soh["cells"])}
    prognostics = load_rul_prognostics(soh["cells"])
    if prognostics is not None:
        payload["prognostics"] = prognostics
    return payload
