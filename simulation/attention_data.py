"""Build the Notebook 42 comparison from saved, paired forecasts."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPORTS = Path(__file__).resolve().parents[1] / "reports"
RESULTS = REPORTS / "lifeguard_validation42"
STANFORD = REPORTS / "lifeguard_transformer42_external"


def load_attention_replay():
    xjtu = RESULTS / "xjtu_landmark/predictions.csv"
    archive = RESULTS / "archive/predictions.csv"
    specs = [
        ("XJTU early · current charge", xjtu, "XJTU-early", "pred", "blend", "Charge-curve landmark blend"),
        ("XJTU early · completed history", xjtu, "XJTU-history", "pred", "blend", "Charge-curve landmark blend"),
        ("XJTU rolling", xjtu, "XJTU", "pred", "blend", "Charge-curve landmark blend"),
        ("XJTU multi-protocol", xjtu, "XJTU-multi", "pred", "blend", "Charge-curve landmark blend"),
        ("MATR", archive, "MATR", "ensemble", "source_age_blend", "Age-dependent blend"),
        ("MICH_EXP", archive, "MICH_EXP", "ensemble", "attention_blend", "Fixed attention blend"),
        ("ISU_ILCC", archive, "ISU_ILCC", "ensemble", "attention_blend", "Fixed attention blend"),
        ("NA-ion", archive, "NA-ion", "ensemble", "attention_blend", "Fixed attention blend"),
        ("Stanford", RESULTS / "archive/expanded_lfp/predictions.csv", "Stanford", "original",
         "attention_blend", "Blend trained with 88 additional MATR source batteries. The ensemble trained on the same expanded data scored 137.12 cycles MAE"),
        ("SNL", RESULTS / "archive/survival_hust/predictions.csv", "SNL", "ensemble",
         "survival_blend", "Survival Transformer blend trained with 76 additional right-censored HUST source batteries"),
        ("Stanford_2", STANFORD / "zero_shot_predictions.csv", None,
         "stack", "zero_shot_attention", "Source-trained causal Transformer. Source validation assigned it zero blend weight"),
        ("Stanford_2 · supervised", STANFORD / "predictions.csv", None,
         "adapted", "blend_attention_256", "Causal attention blend. Both models used 19 labeled target batteries per fit"),
    ]
    cohorts = {}
    for label, path, cohort, old, new, note in specs:
        if not path.is_file():
            continue
        traces = defaultdict(list)
        seen = set()
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if cohort and row["dataset"] != cohort:
                    continue
                cell, issue = row["cell_id"], int(row["cycle"])
                if (cell, issue) in seen:
                    raise ValueError(f"Duplicate replay checkpoint in {label}")
                seen.add((cell, issue))
                traces[cell].append([issue, float(row["truth"]), float(row[old]), float(row[new])])
        if not traces:
            raise ValueError(f"Missing replay predictions for {label}")
        errors = [[abs(row[i] - row[1]) for trace in traces.values() for row in trace] for i in (2, 3)]
        mae = [mean(mean(abs(r[i] - r[1]) for r in trace) for trace in traces.values()) for i in (2, 3)]
        cohorts[label] = dict(note=note, mae=mae, worst=[max(e) for e in errors],
                              split="XJTU" if label.startswith("XJTU") else
                              "Supervised" if label.endswith("supervised") else "Zero-shot",
                              traces={cell: [[r[0], *[round(v, 4) for v in r[1:]]] for r in sorted(trace)]
                                      for cell, trace in sorted(traces.items())})
    return cohorts
