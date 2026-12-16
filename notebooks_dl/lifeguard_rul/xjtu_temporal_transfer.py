"""Separate 46-battery Notebook 27 sensitivity benchmark.

Reuses the five existing, protocol-stratified whole-battery folds. The evaluation
is within the observed protocols. It does not establish generalization to a
previously unseen protocol. The three mixed-rate batches retain their published
life labels and operational discharge measurements, including rate changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import xjtu_rul_prognostics as nb26
    from . import xjtu_temporal_features as ft
else:
    import xjtu_rul_prognostics as nb26
    import xjtu_temporal_features as ft

# Unique, fixed category codes for computing one training prior per protocol.
# Only the endpoints represent actual charge rates.
CODES = {"2C": 2.0, "R2.5": 2.25, "R3": 2.5, "RW": 2.75, "3C": 3.0}
ANCHORS = (50, 100, 150)
SEEDS = (42, 137, 2026)
METHODS = ("tcn", "gru", "attn")
REFERENCES = ("StateAwareGP", "Hybrid PI-Transformer")


def extra(root: Path):
    """Read the 24 mixed-protocol batteries and cache only the first 150 cycles."""
    root = Path(root)
    labels = json.loads((root / "Dataset/Life labels/XJTU_labels.json").read_text())
    result = {}
    for cid in nb26.MULTIPROTOCOL_5FOLD_SPLITS:
        batch = cid.split("_")[1]
        if batch not in ("R2.5", "R3", "RW"):
            continue
        raw = nb26.load_raw_cell(cid, root)
        if raw["cell_id"] != cid:
            raise ValueError(f"Unexpected file for {cid}")
        last = max(int(r["cycle_number"]) for r in raw["cycle_data"])
        raw["cycle_data"] = [r for r in raw["cycle_data"] if int(r["cycle_number"]) <= max(ANCHORS)]
        cycles, soh = ft._summarize(raw, batch)
        del raw
        eol = int(labels[f"{cid}.pkl"])
        if not all(t in cycles for t in ANCHORS):
            raise ValueError(f"Incomplete input for {cid}")
        result[cid] = dict(cell_id=cid, batch=batch, spec=nb26.COHORT_SPECS[batch],
                           eol=eol, pub_eol=eol, status="observed", last_obs=last,
                           cycles=cycles, soh_series=soh)
    if len(result) != 24:
        raise ValueError("Expected eight batteries in each additional protocol.")
    return result


def _manifest(cells):
    split = nb26.MULTIPROTOCOL_5FOLD_SPLITS
    if set(split) != {c for c in cells if cells[c]["status"] == "observed"}:
        raise ValueError("Expected exactly the 46 observed EOL cells.")
    rows = []
    for cid, fold in split.items():
        cell = cells[cid]
        batch = cell["batch"]
        eol = cell["eol"]
        for t in ANCHORS:
            # Preserve the original benchmark's scoring eligibility exactly.
            if eol > t + 10:
                rows.append((cid, batch, t, fold, eol, eol - t))
    keys = ["cell_id", "batch", "cycle", "fold", "observed_eol_cycle", "truth"]
    df = pd.DataFrame(rows, columns=keys)
    report = (Path(__file__).resolve().parents[2] / "reports" /
              "lifeguard_xjtu_rul_deep_prognostics_results" / "multiprotocol_cv_predictions.csv")
    baseline = pd.read_csv(report).rename(columns={"observed_rul_cycles": "truth"})
    merged = df.merge(baseline[keys + list(REFERENCES)], on=keys, how="outer",
                      validate="1:1", indicator=True)
    if (len(merged) != 136 or not (merged["_merge"] == "both").all()
            or merged.duplicated(["cell_id", "cycle"]).any()
            or merged.cell_id.nunique() != 46):
        raise ValueError("Disagreement with Notebook 26 cells, labels, folds or checkpoints.")
    return merged.drop(columns="_merge")


def run(cells) -> pd.DataFrame:
    """Run a fixed training recipe, returning out-of-cell forecasts in cycles."""
    from . import xjtu_temporal_validation as validation

    frame = _manifest(cells)
    x, context = validation.prepare(cells, frame, cc=True)
    context[:, 1] = frame.batch.map(CODES).to_numpy()
    for fold in range(1, 6):
        fit, test = frame[frame.fold != fold], frame[frame.fold == fold]
        if set(fit.cell_id) & set(test.cell_id) or set(fit.batch) != set(CODES):
            raise ValueError(f"Invalid whole-battery fold {fold}")
        args = validation.transform((x, context), fit, test, scale="robust")
        for method in METHODS:
            frame.loc[test.index, method] = validation.nets.train_predict(
                method, *args, seed=SEEDS, lam=0., epochs=80)
    scores = frame[list(METHODS + REFERENCES)].to_numpy()
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Invalid secondary benchmark predictions.")
    return frame
