"""Early R2.5 lifetime estimate from the response to repeated discharge loads.

The phase contrast and windows are exploratory choices on the historical
cohort. All checkpoints use the same prediction of lifetime from cycles 10–49.
"""
from functools import lru_cache

import numpy as np


def _profile(cell):
    """Contrast slow post-load recovery and discharge onset resistance.

    The R2.5 schedule repeats over five cycles. Phases 1 and 2 are the
    two lower loads, phases 4 and 0 the two higher loads. Pool each phase
    separately so missing sensor values cannot alter the relative weights.
    """
    rows = cell["cycles"]
    measurements = np.full((50, 2), np.nan)
    for k in range(10, 50):
        row = rows.get(k, {})
        if "discharge27" in row:
            measurements[k] = (row.get("ir_s", np.nan),
                               row.get("v_relax_dis", np.nan) - row["discharge27"][3])
    signatures = []
    # Eight, seven and six repetitions reduce dependence on the exact start.
    for start in (10, 15, 20):
        def phase(j):
            x = measurements[start+j:50:5]
            count = np.isfinite(x).sum(0)
            return np.where(count >= 3, np.nansum(x, axis=0) / count.clip(1), np.nan)

        low = (phase(1) + phase(2)) / 2
        high = (phase(4) + phase(0)) / 2
        signatures.append([low[0], *(high - low)])
    return np.array(signatures)


def predict(cells, train_ids, queries, baseline):
    """Return query-aligned RUL, retaining the supplied prior outside R2.5."""
    from .multi29 import _heads

    train, queries = list(train_ids), list(queries)
    if len(train) != len(set(train)) or set(train).intersection(c for c, _ in queries):
        raise ValueError("Expected distinct training cells disjoint from queries")
    out = np.array(baseline, dtype=float, copy=True)
    if out.shape != (len(queries),) or not np.isfinite(out).all():
        raise ValueError("Expected one finite prior per query")
    ids = [i for i in train if cells[i]["batch"] == "R2.5" and cells[i]["eol"]]
    if len(ids) < 4:
        return out
    bank = np.stack([_profile(cells[i]) for i in ids], axis=1)
    labels = np.array([cells[i]["eol"] for i in ids], dtype=float)

    @lru_cache(None)
    def lifetime(cid):
        estimates = []
        for x, q in zip(bank, _profile(cells[cid])):
            keep = np.isfinite(x).all(axis=1)
            if np.isfinite(q).all() and keep.sum() >= 4:
                estimates.append(_heads(np.vstack((x[keep], q)), labels[keep], "direct"))
        return np.mean(estimates) if estimates else None

    for j, (cid, age) in enumerate(queries):
        if cells[cid]["batch"] == "R2.5" and age >= 50:
            end = lifetime(cid)
            if end is not None:
                out[j] = max(0., end - age)
    return out
