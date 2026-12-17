"""Build the presentation data from the validated simulation exports."""

import argparse
import json
from pathlib import Path

from simulation.build_dashboard import load_controller_replay, load_results
from simulation.dl_data import RUL_ATTENTION, ROLLING_STAGES, attention_comparison, cell_sort_key, number, rows
from simulation.dl_data import SOH_ATTENTION, SOH_ATTENTION_MODELS, optional, soh_summary
from simulation.study_data import load_discharge


def load_health(report):
    cases = []
    start = 100
    for cell in report["cells"]:
        observed = cell["landmarks"][str(start)]["observed"]
        checkpoints = [
            {
                "cycle": point["cycle"],
                "observed": observed[point["cycle"] - start],
                "estimate": point["soh"].get(0),
                "cycles_left": point["rul"],
            }
            for point in cell.get("rolling", [])
            if point["cycle"] >= start
        ]
        end = start + len(observed) - 1
        if not checkpoints:
            raise ValueError(f"Missing battery-life checkpoints for {cell['id']}")
        if checkpoints[-1]["cycle"] < end:
            checkpoints.append({"cycle": end, "observed": observed[-1], "estimate": None, "cycles_left": None})
        cases.append({"cell": cell["id"], "observed_eol": cell["observedEol"], "checkpoints": checkpoints})
    return {"threshold": report["eolThreshold"], "cases": cases}


def load_attention():
    """Retain matched checkpoints only, with the reference for each study."""
    scores = attention_comparison()
    if not scores:
        return None
    stages = dict(zip(("overall", "early", "mid", "knee", "final50", "final20"), ROLLING_STAGES.values(), strict=True))
    records = []
    for section in ("rolling", "early", "fixed", "multi"):
        reference = "notebook28" if section == "rolling" else "Hybrid PI-Transformer"
        for row in rows(RUL_ATTENTION / f"{section}.csv"):
            if section == "rolling" and row["primary"] != "True":
                continue
            groups = []
            if section == "rolling":
                row["observed_rul_cycles"] = row["truth"]
                groups = [label for label, include in stages.items() if include(row)]
            records.append(dict(section=section, protocol=row.get("protocol"), batch=row["batch"],
                                cell=row["cell_id"], cycle=int(row["cycle"]), stages=groups,
                                actual=number(row["truth"]), previous=number(row[reference]),
                                forecast=number(row["attention29"])))
    records.sort(key=lambda r: (cell_sort_key(r["cell"]), r["cycle"]))
    return {"scores": scores, "records": records}


def load_current_soh():
    path = SOH_ATTENTION / "soh_predictions.csv"
    if not path.is_file():
        return None
    records = rows(path)
    models = {**SOH_ATTENTION_MODELS, "state_space_soh_pct": "24 · Refit state-space"}
    groups = {"Full curve": records, "First 10 cycles": [r for r in records if int(r["cycle"]) <= 10],
              "Last 20 cycles": [r for r in records if r["last_20"] == "True"]}
    metrics = {window: {k: soh_summary(group, k) for k in models} for window, group in groups.items()}
    traces = {}
    for r in sorted(records, key=lambda r: (cell_sort_key(r["cell_id"]), int(r["cycle"]))):
        traces.setdefault(r["cell_id"], []).append({
            "cycle": int(r["cycle"]), "actual": number(r["observed_soh_pct"]),
            "alarm": optional(r["alarm_s"]), **{k: number(r[k]) for k in models},
        })
    return dict(models=models, metrics=metrics, traces=traces)


def collect_data():
    charging = load_controller_replay()
    discharge = load_discharge()
    if charging is None or discharge is None:
        raise FileNotFoundError("The charging or discharge report exports are missing.")
    charging_cases = [
        {**case, "policies": {name: case["policies"][name] for name in ("fixed_1c", "energy_budget")}}
        for case in charging["cases"]
    ]
    return {
        "charging": {"cases": charging_cases, "block_size": charging["blockSize"]},
        "discharge": {
            "forecasts": discharge["forecasts"],
            "controllers": [case for case in discharge["controllers"] if case["evaluation"] == "original"
                            and case["draw"] == 0],
        },
        "health": load_health(load_results()),
        "attention": load_attention(),
        "current_soh": load_current_soh(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to the presentation JSON bundle")
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect_data(), separators=(",", ":"), allow_nan=False), encoding="utf-8")
