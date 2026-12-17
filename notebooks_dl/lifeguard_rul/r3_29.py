"""R3 protocol sensitivity study with two complete history lengths.

Fold-standardized CV and discharge signatures are compared to training cells.
The window lengths and attention settings are exploratory cohort decisions.
"""
from functools import lru_cache

import numpy as np


def _signatures(records, t):
    # Each R3 repetition spans six cycles. Using integer multiples makes the
    # rate mixture identical in both windows regardless of the issue phase.
    views = []
    for width in (12, 18):
        block = [records[j] for j in range(t - width, t)]
        charge = np.mean([r["charge27"][7] for r in block])
        rebound = np.mean([r["v_relax_dis"] - r["discharge27"][3] for r in block])
        slow = np.mean([r["r4_slow"] for r in block])
        measured = np.mean([r["dq_32_34"] for r in block])
        interpolated = np.mean([r["discharge27"][1] for r in block])
        views.extend((q, v, charge) for q in (measured, interpolated)
                     for v in (rebound, slow))
    return np.asarray(views)


def _lifetime(bank, probe, lifetimes):
    """Transport lifetime at each key to the query with a ridge correction."""
    mean, sd = bank.mean(0), bank.std(0).clip(1.e-7)
    keys = ((bank - mean) / sd).clip(-4., 4.)
    query = ((probe - mean) / sd).clip(-4., 4.)
    delta = query - keys
    distance = np.square(delta).mean(axis=1)
    # Include a global linear fit alongside two levels of local attention.
    logits = -np.array([0., .1, .5])[:, None] * distance
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    beta = np.linalg.solve(keys.T @ keys + .2 * np.eye(len(query)),
                           keys.T @ (lifetimes - lifetimes.mean()))
    return np.mean(weights @ (lifetimes + delta @ beta))


def predict(cells, train_ids, queries, baseline):
    """Return query-aligned remaining cycles. Other protocols retain the prior."""
    train_ids, queries = list(train_ids), list(queries)
    if len(set(train_ids)) != len(train_ids) or set(train_ids) & {i for i, _ in queries}:
        raise ValueError("Training batteries must be unique and disjoint from queries")
    out = np.array(baseline, dtype=float, copy=True)
    if out.shape != (len(queries),) or not np.isfinite(out).all():
        raise ValueError("Expected one finite baseline forecast per query")
    ids = [i for i in train_ids if cells[i]["batch"] == "R3" and cells[i]["eol"]]
    if len(ids) < 4:
        return out
    life = np.asarray([cells[i]["eol"] for i in ids], dtype=float)

    @lru_cache(None)
    def memory(t):
        return np.stack([_signatures(cells[i]["cycles"], t) for i in ids], axis=1)

    for j, (cid, t) in enumerate(queries):
        if cells[cid]["batch"] != "R3":
            continue
        if t not in (50, 100, 150):
            raise ValueError("Expected R3 cycle 50, 100 or 150")
        query = _signatures(cells[cid]["cycles"], t)
        values = [_lifetime(bank, x, life) for bank, x in zip(memory(t), query)
                  if np.isfinite(bank).all() and np.isfinite(x).all()]
        if values:
            out[j] = max(0., np.median(values) - t)
    return out
