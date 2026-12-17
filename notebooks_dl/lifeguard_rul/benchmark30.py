"""Notebook 30. Same five XJTU folds, separate current-SOH information cutoffs."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import charge30, history30, partial30, signals30

ROOT, V4 = signals30.ROOT, signals30.V4
OUT = ROOT / "reports/lifeguard_xjtu_attention_soh_results"
MODELS = {
    "state_space_soh_pct": "24 · Refit state-space",
    "hybrid_soh_pct": "24 · V4 fusion",
    "charge30_soh_pct": "30 · Charge only",
    "raw_history_soh_pct": "30 · History before reset correction",
    "history_soh_pct": "30 · Charge + past discharge",
    "charge_alarm_soh_pct": "30 · Charge + alarm",
    "online_soh_pct": "30 · History + alarm",
    "partial_soh_pct": "30 · Partial discharge",
}
KEY = ["cell_id", "cycle", "fold", "rate", "observed_soh_pct"]


def score(frame):
    """Within-cell MAE then across cells, plus pooled metrics for transparency."""
    y = frame.observed_soh_pct
    masks = {"full": y.notna(), "first": frame.cycle <= 10, "last": frame.last_20,
             "low": y <= 82, "2C": frame.rate.eq("2C"), "3C": frame.rate.eq("3C")}
    results = []
    for name, mask in masks.items():
        for model, label in MODELS.items():
            g = frame[mask]
            err = (g[model] - g.observed_soh_pct).abs()
            if not np.isfinite(err).all():
                raise ValueError(f"Missing forecast for {model}")
            cell = err.groupby(g.cell_id).mean()
            peak = g.loc[err.idxmax()]
            results.append(dict(window=name, model=model, label=label, cells=len(cell), rows=len(g),
                                mae=cell.mean(), row_mae=err.mean(), maximum=err.max(),
                                rmse=np.sqrt((err**2).mean()), worst_cell=peak.cell_id,
                                worst_cycle=peak.cycle, met=bool(cell.mean() < .05 and err.max() < 1)))
    return pd.DataFrame(results)


def check_prefixes(f, forecasts):
    """Remove suffixes and the last observed label for one query per test battery."""
    count = 0
    for fold in f.fold.unique():
        held = f.fold.eq(fold)
        # Include the alarm and reset cases alongside ordinary and early queries.
        limit = f.groupby("cell_id").cycle.max()
        for i,cid in enumerate(f.loc[held,"cell_id"].unique()):
            part = forecasts[forecasts.cell_id == cid]
            unusual = part[part.alarm_s.notna() | part.reset]
            limit[cid] = (int(unusual.cycle.min()) if len(unusual)
                          else min(limit[cid], [1, 10, 50, 100, 200][i % 5]))
        query = held & f.cycle.eq(f.cell_id.map(limit))
        keep = ~held | f.cycle.le(f.cell_id.map(limit))
        block = f.loc[keep].copy()
        block.loc[query, "observed_soh_pct"] = np.nan
        history = history30.predict(block, fold=fold)["guarded"]
        np.testing.assert_allclose(history[query[keep].to_numpy()],
                                   forecasts.loc[query, "history_soh_pct"], rtol=0, atol=1e-6)
        count += int(query.sum())
    return count


def evaluate(raw):
    # Restrict the neural models to charging measurements. The history encoder
    # shifts measured discharges by one cycle before forming any input.
    fields = list(dict.fromkeys([*KEY, *charge30.INPUTS, *history30.SCALES]))
    f = raw[fields].copy()
    pred = raw[KEY + ["last_20", "state_space_soh_pct", "hybrid_soh_pct",
                      "alarm_s", "alarm_pp", "jump_v", "ds280"]].copy()
    history = history30.predict(f)
    pred["raw_history_soh_pct"] = history["attention"]
    pred["history_soh_pct"] = history["guarded"]
    pred["reset"] = history["reset"]
    pred["charge30_soh_pct"] = charge30.predict(f)
    # Never consult the retrospective audit flag. A live sensor event alone
    # replaces extrapolation with a lower bound on capacity already delivered.
    pred["online_soh_pct"] = pred.alarm_pp.fillna(pred.history_soh_pct)
    pred["charge_alarm_soh_pct"] = pred.alarm_pp.fillna(pred.charge30_soh_pct)
    pred["partial_soh_pct"] = partial30.predict(raw)
    print("Replaying held-out charge prefixes", flush=True)
    checked = check_prefixes(f, pred)
    return pred, checked


def run(out=OUT):
    from .report30 import write
    with threadpool_limits(limits=1):
        raw = signals30.build()
        print(f"Verified {len(raw)} raw discharge labels and clipped prefixes", flush=True)
        pred, checked = evaluate(raw)
        metrics = score(pred)
    files = [V4/"soh_predictions.csv", *sorted(Path(__file__).parent.glob("*30.py")),
             Path(__file__).with_name("xjtu_charge_preprocessing.py")]
    config = {"folds": 5, "cells": 23, "original_rows": len(raw), "raw_prefix_checks":len(raw),
              "history_cutoffs":checked, "charge_seeds":charge30.SEEDS, "history_seeds":history30.SEEDS,
              "history_epochs":history30.EPOCHS, "history_tokens":history30.WINDOW,
              "sha256": {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"soh_predictions.csv",index=False)
    metrics.to_csv(out/"metrics.csv",index=False)
    (out/"run_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    write(out,pred,metrics)
    with zipfile.ZipFile(out.with_suffix(".zip"),"w",zipfile.ZIP_DEFLATED) as z:
        for name in ("metrics.csv","soh_predictions.csv","run_config.json","summary.md","overview.png"):
            z.write(out/name,name)
    return metrics


if __name__ == "__main__":
    print(run().query("window=='full'")[["label","mae","row_mae","maximum","met"]].round(6).to_string(index=False))
