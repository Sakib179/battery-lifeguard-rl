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
EOL_AUDIT = REPORTS / "lifeguard_rul_charge_features_results" / "eol_audit.csv"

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
    left, right = (dict(zip(soh_cells[cell]["cycles"], soh_cells[cell]["measured"], strict=True)) for cell in pair)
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


def load_dl_replay():
    directory = SOH_CURRENT if (SOH_CURRENT / "soh_predictions.csv").is_file() else SOH_ARCHIVE
    required = (directory / "soh_predictions.csv", directory / "label_audit.csv",
                RUL_EARLY / "predictions.csv", RUL_DIAGNOSTIC / "predictions.csv",
                RUL_DIAGNOSTIC / "run_config.json", EOL_AUDIT)
    if not all(path.is_file() for path in required):
        return None
    soh = load_soh(directory)
    return {"soh": soh, "rul": load_rul(soh["cells"])}
