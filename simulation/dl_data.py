"""Prepare the recorded SOH and early RUL benchmarks for browser replay."""

import csv
import json
from collections import defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SOH_ARCHIVE = REPORTS / "lifeguard_xjtu_soh_v4_results"
SOH_CURRENT = REPORTS / "lifeguard_xjtu_soh_v4_only_results"
SOH_ATTENTION = REPORTS / "lifeguard_xjtu_attention_soh_results"
RUL_EARLY = REPORTS / "lifeguard_xjtu_rul_early_results"
RUL_DIAGNOSTIC = REPORTS / "lifeguard_xjtu_rul_diagnostic_results"
RUL_PROGNOSTICS = REPORTS / "lifeguard_xjtu_rul_deep_prognostics_results"
RUL_ATTENTION = REPORTS / "lifeguard_xjtu_attention_rul_results"
ATTENTION = "Notebook 29 · Attention"
EOL_AUDIT = REPORTS / "lifeguard_rul_charge_features_results" / "eol_audit.csv"

PROGNOSTIC_MODELS = ("PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")
BATCH_ORDER = {"2C": 0, "3C": 1, "R2.5": 2, "R3": 3, "RW": 4}

SOH_ATTENTION_MODELS = {
    "online_soh_pct": "30 · Online attention",
    "history_soh_pct": "30 · Charge + history",
    "charge30_soh_pct": "30 · Charge only",
    "charge_alarm_soh_pct": "30 · Charge + alarm",
    "partial_soh_pct": "30 · Partial discharge",
}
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


def attention_comparison():
    """Pair scores on the same split, issue cutoff, checkpoint and protocol."""
    if not RUL_ATTENTION.is_dir():
        return []
    metrics = rows(RUL_ATTENTION / "metrics.csv")
    indexed = {(r["section"], r["protocol"], r["subset"], r["batch"], r["model"]): r
               for r in metrics}
    result = []
    for (section, protocol, subset, batch, model), current in indexed.items():
        if model != "attention29" or subset == "all_positive":
            continue
        if batch != "All" and section != "multi":
            continue
        reference = "notebook28" if section == "rolling" else "Hybrid PI-Transformer"
        prior = indexed[section, protocol, subset, batch, reference]
        if any(current[k] != prior[k] for k in ("cells", "rows")):
            raise ValueError("Mismatched comparison cohorts")
        field = "row_mae" if section == "multi" else "mae"
        def stats(row):
            return dict(mae=number(row[field]), maximum=number(row["maximum"]), mape=number(row["mape"]))
        result.append(dict(section=section, protocol=protocol, subset=subset, batch=batch,
                           cells=int(current["cells"]), count=int(current["rows"]),
                           worst=current["worst_cell"], cycle=int(current["worst_cycle"]),
                           previous=stats(prior), current=stats(current)))
    return result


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


def add_soh_attention(records):
    """Require one prediction per original test cycle with the same fold and label."""
    if not SOH_ATTENTION.is_dir():
        return SOH_MODELS
    lookup = {}
    for row in rows(SOH_ATTENTION / "soh_predictions.csv"):
        key = row["cell_id"], int(row["cycle"])
        if key in lookup:
            raise ValueError(f"Duplicate Notebook 30 prediction at {key}")
        lookup[key] = row
    for row in records:
        key = row["cell_id"], int(row["cycle"])
        result = lookup.pop(key, None)
        if (not result or result["fold"] != row["fold"] or
                not isclose(number(result["observed_soh_pct"]), number(row["observed_soh_pct"]),
                            abs_tol=1e-7, rel_tol=0)):
            raise ValueError(f"Notebook 30 cohort, fold or SOH mismatch at {key}")
        row.update({name: number(result[name]) for name in SOH_ATTENTION_MODELS})
        seconds, delivered = optional(result["alarm_s"]), optional(result["alarm_pp"])
        if (seconds is None) != (delivered is None):
            raise ValueError(f"Incomplete Notebook 30 voltage alarm at {key}")
        if seconds is not None:
            if seconds < 0 or delivered < 0:
                raise ValueError(f"Invalid Notebook 30 voltage alarm at {key}")
            row["alarm"] = dict(seconds=seconds, delivered=delivered)
    if lookup:
        raise ValueError("Unmatched Notebook 30 predictions")
    return {**SOH_ATTENTION_MODELS, **SOH_MODELS}


def load_soh(directory):
    records = rows(directory / "soh_predictions.csv")
    models = add_soh_attention(records)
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
        for column in models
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
                column: [round(number(row[column]), 6) for row in trace] for column in models
            },
            "alarms": {int(row["cycle"]): row["alarm"] for row in trace if "alarm" in row},
            "last": [int(row["cycle"]) for row in trace if row["last_20"] == "True"],
            "flags": {cycle: flags[cell, cycle] for cycle in cycles if (cell, cycle) in flags},
            "chargeFlags": [int(row["cycle"]) for row in trace if row["usable_charge"] == "False"],
            "phaseConflicts": [int(row["cycle"]) for row in trace if row["phase_conflict"] == "True"],
        }
    if not flags.keys() <= {(cell, cycle) for cell, trace in cells.items() for cycle in trace["cycles"]}:
        raise ValueError("A flagged discharge label is missing from the SOH predictions.")
    return {
        "models": models, "cells": cells, "metrics": metrics, "report": directory.name,
        "foldCount": len(folds),
        "evidence": {
            "sensitivity": soh_summary(clean, "hybrid_soh_pct"),
            "conflicts": soh_summary(conflicts, "hybrid_soh_pct") if conflicts else None,
        },
    }


LATEST = "Notebook 36 · XJTU memory"
FINAL_REPORT = REPORTS / "lifeguard_sdu_posterior_results"


def add_attention(section, records, models):
    """Match the new forecast to the exact benchmark, including the input cutoff."""
    if not RUL_ATTENTION.is_dir():
        return models

    def key(row):
        cutoff = row["protocol"] if section in ("early", "fixed") else None
        return row["cell_id"], int(number(row["cycle"])), cutoff

    lookup = {}
    for row in rows(RUL_ATTENTION / f"{section}.csv"):
        # Nine additional positive labels and the zero-RUL endpoint are outside
        # the original rolling benchmark. Keep the unscored survival traces.
        if section == "rolling" and row["primary"] == "False" and row["truth"]:
            continue
        if key(row) in lookup:
            raise ValueError(f"Duplicate Notebook 29 {section} record {key(row)}")
        lookup[key(row)] = row
    for row in records:
        checkpoint = key(row)
        new = lookup.pop(checkpoint, None)
        truth = optional(row["observed_rul_cycles"])
        if (not new or optional(new["truth"]) != truth
                or new["batch"] != row.get("batch", row["cell_id"].split("_")[1])
                or int(new["fold"]) != int(row.get("fold", 0))
                or (section == "rolling" and new["primary"] != str(truth is not None))):
            raise ValueError(f"Notebook 29 {section} benchmark mismatch at {checkpoint}")
        row[ATTENTION] = number(new["attention29"])
        if row[ATTENTION] < 0:
            raise ValueError(f"Negative Notebook 29 forecast at {checkpoint}")
    if lookup:
        raise ValueError(f"Unmatched Notebook 29 {section} records")
    path = FINAL_REPORT / ("final36_forecasts.csv" if section == "rolling" else "replay36.csv")
    if path.exists():
        selected = {key(r): r for r in rows(path)
                    if r.get("section", "rolling") == section and r.get("dataset", "XJTU") == "XJTU"}
        for r in records:
            if optional(r["observed_rul_cycles"]) is None:
                continue
            item = selected.pop(key(r))
            if (number(item["truth"]) != number(r["observed_rul_cycles"])
                    or number(item["fold"]) != number(r.get("fold", 0))):
                raise ValueError(f"Notebook 36 split mismatch at {key(r)}")
            r[LATEST] = number(item["forecast"])
        if selected:
            raise ValueError(f"Unused Notebook 36 forecasts in {section}")
        return (LATEST, ATTENTION, *models)
    return (ATTENTION, *models)


def attention_metrics(section, records):
    """Verify the replay's per-checkpoint scores against Notebook 29."""
    if not RUL_ATTENTION.is_dir():
        return []
    groups = defaultdict(list)
    for row in records:
        cycle = row["cycle"] if section == "early" else "overall"
        for cohort in (row["batch"], "All"):
            groups[(row.get("protocol", "current_charge"), cycle, cohort)].append(row)
    saved = {(r["protocol"], r["subset"], r["batch"]): r
             for r in rows(RUL_ATTENTION / "metrics.csv")
             if r["section"] == section and r["model"] == "attention29"}
    result = []
    for (protocol, cycle, cohort), group in groups.items():
        errors = [abs(r["models"][ATTENTION] - r["observed"]) for r in group]
        relative = [err / r["eol"] for err, r in zip(errors, group)]
        ref = saved[protocol, str(cycle), cohort]
        if (not isclose(mean(errors), number(ref["row_mae"]), abs_tol=1e-6)
                or not isclose(max(errors), number(ref["maximum"]), abs_tol=1e-6)
                or not isclose(mean(relative)*100, number(ref["mape"]), abs_tol=1e-6)):
            raise ValueError(f"Notebook 29 scores disagree for {section} / {cycle} / {cohort}")
        label = (dict(protocol=protocol, cycle=cycle, cohort=cohort) if section == "early"
                 else dict(protocol=cohort, cells=len({r["cell"] for r in group}), checkpoints=len(group)))
        result.append(dict(**label, model=ATTENTION, mae=mean(errors), max=max(errors),
                           medianAe=median(errors), rmse=sqrt(mean(e*e for e in errors)),
                           mape=100*mean(relative), within10=100*mean(e <= .1 for e in relative), cov90=None))
        if LATEST in group[0]["models"]:
            errors = [abs(r["models"][LATEST] - r["observed"]) for r in group]
            relative = [err / r["eol"] for err, r in zip(errors, group)]
            result.append(dict(**label, model=LATEST, mae=mean(errors), max=max(errors),
                               medianAe=median(errors), rmse=sqrt(mean(e*e for e in errors)),
                               mape=100*mean(relative), within10=100*mean(e <= .1 for e in relative), cov90=None))
    return result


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
        fixed = rows(fixed_nb26)
        if RUL_ATTENTION.is_dir():
            new_rows = [r.copy() for r in fixed if r["model"] == "Hybrid PI-Transformer"]
            for model in add_attention("fixed", new_rows, ()):
                fixed.extend(dict(r, model=model, predicted_rul_cycles=r[model]) for r in new_rows)
        for row in fixed:
            if row["model"] not in (*PROGNOSTIC_MODELS, ATTENTION, LATEST):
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


# Only the matched rolling experiment is comparable across Notebooks 26–29.
ROLLING_MODELS = ("Hybrid PI-Transformer", "StateAwareGP", "PIDegradationNet (DL)", "Notebook 11")
NEW_ROLLING = {"Notebook 28 · Hybrid": "hybrid", "Notebook 27 · Consensus": "consensus"}
ROLLING_STAGES = {
    "Overall (All >= 50)": lambda r: True,
    "Early (Cycles 50-90)": lambda r: 50 <= int(r["cycle"]) <= 90,
    "Mid-Life (Cycles 100-180)": lambda r: 100 <= int(r["cycle"]) <= 180,
    "Knee / Late (SOH <= 88%)": lambda r: number(r["soh_curr"]) <= 88,
    "Final Horizon (RUL <= 50)": lambda r: number(r["observed_rul_cycles"]) <= 50,
    "Final 20 cycles": lambda r: number(r["observed_rul_cycles"]) <= 20,
}


def add_rolling_forecasts(observed, censored):
    """Join by battery and checkpoint. Never treat a missing endpoint as zero."""
    directory = REPORTS / "lifeguard_xjtu_formation_rul_results"
    if not directory.exists():
        return ROLLING_MODELS
    lookup = {}
    for r in rows(directory / "predictions.csv"):
        key = (r["cell_id"], int(r["cycle"]))
        if key in lookup:
            raise ValueError(f"Duplicate Notebook 28 checkpoint {key}")
        lookup[key] = r
    for group, scored in ((observed, True), (censored, False)):
        for r in group:
            key = (r["cell_id"], int(r["cycle"]))
            newer = lookup.pop(key, None)
            if (not newer or newer["primary"] != str(scored) or newer["fold"] != r["fold"]
                    or newer["batch"] != r["batch"]
                    or optional(newer["truth"]) != optional(r["observed_rul_cycles"])
                    or not isclose(number(newer["E0"]), number(r["StateAwareGP"]), abs_tol=1e-6)):
                raise ValueError(f"Notebook 28 benchmark mismatch at {key}")
            for name, field in NEW_ROLLING.items():
                r[name] = number(newer[field])
                if r[name] < 0:
                    raise ValueError(f"Negative forecast for {name} at {key}")
    if any(r["primary"] != "False" or not r["truth"] for r in lookup.values()):
        raise ValueError("Unmatched scored or censored Notebook 28 forecasts")
    return (*NEW_ROLLING, *ROLLING_MODELS)


def rolling_scores(observed, models):
    """Equal battery weight for MAE, individual checkpoints for the maximum."""
    historical = {(r["Lifecycle Stage"], r["Cohort"]): r
                  for r in rows(RUL_PROGNOSTICS / "rolling_loco_metrics.csv")}
    result = []
    for stage, include in ROLLING_STAGES.items():
        for cohort in ("All", "2C", "3C"):
            group = [r for r in observed if (cohort == "All" or r["batch"] == cohort) and include(r)]
            by_cell = defaultdict(list)
            for r in group:
                by_cell[r["cell_id"]].append(r)
            entry = dict(stage=stage, cohort=cohort, cells=len(by_cell), rows=len(group),
                         models={}, worst={})
            for model in models:
                def error(r):
                    return abs(number(r[model]) - number(r["observed_rul_cycles"]))
                mae = mean(mean(map(error, trace)) for trace in by_cell.values())
                peak = max(group, key=error)
                entry["models"][model] = mae
                entry["worst"][model] = dict(cell=peak["cell_id"], cycle=int(peak["cycle"]),
                                               error=error(peak))
            entry["cov90"] = 100 * mean(number(r["lower_90"]) <= number(r["observed_rul_cycles"])
                                        <= number(r["upper_90"]) for r in group)
            old = historical.get((stage, cohort))
            if old and (len(group) != int(old["Rows"]) or len(by_cell) != int(old["Cells"]) or
                        any(not isclose(entry["models"][m], number(old[m + " MAE"]), abs_tol=1e-6)
                            for m in ROLLING_MODELS)):
                raise ValueError(f"Rolling benchmark mismatch for {stage} / {cohort}")
            result.append(entry)
    if "Notebook 28 · Hybrid" in models:
        metrics = rows(REPORTS / "lifeguard_xjtu_formation_rul_results" / "metrics.csv")
        for name, field in NEW_ROLLING.items():
            saved = next(r for r in metrics if r["model"] == field)
            if (not isclose(result[0]["models"][name], number(saved["mae"]), abs_tol=1e-6)
                    or not isclose(result[0]["worst"][name]["error"], number(saved["maximum"]), abs_tol=1e-6)):
                raise ValueError(f"Rolling scores disagree with Notebook 28 for {name}")
    if ATTENTION in models:
        saved = next(r for r in rows(RUL_ATTENTION / "metrics.csv")
                     if r["model"] == "attention29" and r["section"] == "rolling"
                     and r["batch"] == "All" and r["subset"] == "overall")
        if (not isclose(result[0]["models"][ATTENTION], number(saved["mae"]), abs_tol=1e-6)
                or not isclose(result[0]["worst"][ATTENTION]["error"], number(saved["maximum"]), abs_tol=1e-6)):
            raise ValueError("Rolling scores disagree with Notebook 29")
    return result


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
    reference_models = ("Hybrid PI-Transformer", "PIDegradationNet (DL)", "StateAwareGP", "Protocol Median")
    early_models = add_attention("early", early_rows, reference_models)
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
            "models": {m: number(row[m]) for m in early_models},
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
        "metrics": early_metrics + attention_metrics("early", early_records),
    }

    rolling_rows = rows(RUL_PROGNOSTICS / "rolling_loco_predictions.csv")
    if len(rolling_rows) != 546:
        raise ValueError(f"Expected 546 rolling LOCO rows, got {len(rolling_rows)}.")
    rolling_by_cell = defaultdict(list)
    for row in rolling_rows:
        rolling_by_cell[row["cell_id"]].append(row)
    if len(rolling_by_cell) != 22:
        raise ValueError(f"Expected 22 verified cells in rolling predictions, got {len(rolling_by_cell)}.")

    cens_rows = rows(RUL_PROGNOSTICS / "censored_cell_audit.csv")
    if len(cens_rows) != 35 or any(r["cell_id"] != "XJTU_2C_battery-4" or r["status"] != "right_censored" for r in cens_rows):
        raise ValueError("Invalid censored_cell_audit.csv data for XJTU_2C_battery-4.")
    rolling_models = add_rolling_forecasts(rolling_rows, cens_rows)
    rolling_models = add_attention("rolling", rolling_rows + cens_rows, rolling_models)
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
            for m in rolling_models if m not in ("Notebook 11", LATEST)
        },
        "lower90": [round(number(r["lower_90"]), 4) for r in cens_ordered],
        "upper90": [round(number(r["upper_90"]), 4) for r in cens_ordered],
    }

    ordered_rolling_cells = {cell: rolling_cells_map[cell] for cell in sorted(rolling_cells_map, key=cell_sort_key)}
    rolling = {
        "cells": ordered_rolling_cells,
        "censoredCell": "XJTU_2C_battery-4",
        "verifiedCount": 22,
        "matchedRows": 546,
        "models": list(rolling_models),
        "stages": list(ROLLING_STAGES),
        "metrics": rolling_scores(rolling_rows, rolling_models),
    }

    mp_rows = rows(RUL_PROGNOSTICS / "multiprotocol_cv_predictions.csv")
    mp_models = add_attention("multi", mp_rows, reference_models)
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
            "models": {m: number(row[m]) for m in mp_models},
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
        "models": list(mp_models),
        "cellCount": len(mp_cells),
        "checkpointCount": len(mp_records),
        "eolRange": [min(eols), max(eols)],
        "records": mp_records,
        "metrics": mp_metrics + attention_metrics("multi", mp_records),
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
        payload["comparison"] = attention_comparison()
    payload["final36"] = load_final36()
    if __package__:
        from .attention_data import load_attention_replay
    else:
        from attention_data import load_attention_replay
    payload["attention42"] = load_attention_replay()
    return payload


def load_final36():
    folder = REPORTS / "lifeguard_sdu_posterior_results"
    source = folder / "final36_forecasts.csv"
    if not source.exists():
        return None
    with (folder / "combined_forecasts.csv").open() as f:
        baseline = {(r["dataset"], r["cell_id"], int(r["cycle"])):
                    (float(r["truth"]), float(r["previous"])) for r in csv.DictReader(f)}
    cohorts = {}
    with source.open() as f:
        for r in csv.DictReader(f):
            ds, cell, t = r["dataset"], r["cell_id"], int(r["cycle"])
            actual, old = baseline.pop((ds, cell, t))
            if actual != float(r["truth"]):
                raise ValueError("Notebook 36 reference mismatch")
            trace = cohorts.setdefault(ds, {}).setdefault(cell, [])
            trace.append([t, actual, float(r["forecast"]), old])
    if baseline or sum(map(len, cohorts.values())) != 69:
        raise ValueError("Incomplete Notebook 36 replay")
    for cells in cohorts.values():
        for trace in cells.values():
            trace.sort()
    return cohorts
