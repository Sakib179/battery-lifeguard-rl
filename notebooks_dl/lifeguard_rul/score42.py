"""Matched whole-battery scoring for the attention experiments."""

import numpy as np
import pandas as pd


def compare(reference, candidate, *, keys=("cell_id", "cycle")):
    """Score forecasts keyed by battery and issue, with truth and point in cycles."""
    columns = [*keys, "truth", "point"]
    aligned = reference[columns].merge(
        candidate[columns], on=list(keys), how="outer", validate="one_to_one",
        indicator=True, suffixes=("_baseline", "_candidate"),
    )
    if aligned.empty or not aligned["_merge"].eq("both").all():
        raise ValueError("The candidate and baseline must cover the same forecast issues.")
    values = aligned[["truth_baseline", "truth_candidate", "point_baseline", "point_candidate"]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Forecasts and outcomes must be finite.")
    if not aligned["truth_baseline"].eq(aligned["truth_candidate"]).all():
        raise ValueError("Outcome mismatch on a matched forecast issue.")

    metrics = {}
    for method in ("baseline", "candidate"):
        point = aligned[f"point_{method}"]
        outcome = aligned["truth_baseline"]
        error = (point - outcome).abs()
        lower = (point.round() - 5).clip(lower=0)
        hit = outcome.between(lower, lower + 10)
        frame = aligned.assign(error=error, hit=hit)
        by_cell = frame.groupby("cell_id")[["error", "hit"]].mean()
        metrics[method] = {
            "cells": len(by_cell),
            "issues": len(frame),
            "mae": by_cell["error"].mean(),
            "cycle_50_mae": frame.loc[frame["cycle"].eq(50), "error"].mean(),
            "maximum": error.max(),
            "coverage_10_cycles_percent": 100 * by_cell["hit"].mean(),
        }
    return pd.DataFrame.from_dict(metrics, orient="index")
