"""Two exploratory three-shot estimators for the Tongji rolling forecasts.

Use completed raw cycles only. Select an estimator independently for each
cohort by comparing its errors on leave-one-support-battery-out forecasts.
The candidate features and window sizes were explored on these cohorts.
"""
from functools import lru_cache

import numpy as np


FIELDS = ["raw_cycle", "soh", "start", "taper300", "taper600"]


def _state(rows, t):
    """Summarize an irregularly sampled history on the raw cycle axis."""
    x = rows[:np.searchsorted(rows[:, 0], t)]
    if len(x) < 35:
        raise ValueError("Need at least 35 completed records")
    recent = np.median(x[-9:], axis=0)
    previous = np.median(x[-34:-25], axis=0)
    rate = (recent - previous) / (recent[0] - previous[0])
    gap = max(.01, recent[1] + rate[1] * (t - recent[0]) - 80.)
    fade = np.clip(-rate[1], .01, .2)
    formation = np.median(x[15:45], axis=0)
    delta = recent[2] - np.median(x[5:15, 2])
    # Recent start voltage, its drift and the early reference level.
    local = [t, gap, np.log(fade), recent[2], delta, rate[2] * 40., formation[2]]
    taper = np.r_[formation[3:], recent[3:]]
    return np.asarray(local), taper


def _local(query, memory, labels):
    """Local linear RUL from support histories, with two voltage feature sets."""
    delta = (memory[None] - query[:, None]) / [50., 2., .4, .04, .04, .04, .04]
    outputs = []
    for dims in (4, 7):
        diff = delta[:, :, :dims]
        dist = np.sum(diff**2, axis=2)
        weight = np.exp(-2. * (dist - dist.min(axis=1, keepdims=True)))
        weight /= weight.sum(axis=1, keepdims=True)
        design = np.concatenate([np.ones((*dist.shape, 1)), diff], axis=-1)
        weighted = (design * weight[:, :, None]).transpose(0, 2, 1)
        gram = weighted @ design
        gram[:, 1:, 1:] += .05 * np.eye(dims)
        outputs.append(np.linalg.solve(gram, weighted @ labels[:, None])[:, 0, 0])
    return np.maximum(0., np.mean(outputs, axis=0))


def _taper(query, peers):
    """Regress cycles per remaining SOH point on four CV current summaries."""
    local, probe = query
    gap = local[1]
    tangent = gap / np.exp(local[2])
    if not peers:
        return tangent
    # Near EOL a tiny denominator makes a peer's duration unstable. Caller
    # supplies peers with at least 20 more cycles after the same issue age.
    duration = np.array([rul / state[0][1] for state, rul in peers])
    keys = np.stack([state[1] for state, _ in peers])
    center, scale = keys.mean(0), keys.std(0).clip(1.e-6)
    z = (keys - center) / scale
    q = ((probe - center) / scale).clip(-3., 3.)
    mean = duration.mean()
    slopes = (z.T @ (duration - mean)) / (len(keys) + 1.)
    estimates = gap * np.clip(mean + slopes * q, .5 * mean, 1.5 * mean)
    return tangent + min(1., gap / 2.) * (estimates.mean() - tangent)


def predict(histories, support, queries):
    """Return nonnegative RUL in query order from sensors33 histories."""
    queries = list(queries)
    test = {cid for cid, _ in queries}
    if len(support) != 3 or test.intersection(support):
        raise ValueError("Expected three disjoint support batteries")
    if not queries:
        return np.empty(0)
    if any(t < 50 for _, t in queries):
        raise ValueError("Forecasts begin at cycle 50")
    arrays = {c: histories[c][FIELDS].sort_values("raw_cycle").to_numpy(float)
              for c in test.union(support)}

    @lru_cache(None)
    def state(cid, age):
        return _state(arrays[cid], age)

    # Densely sample support trajectories, but validate on the original grid.
    bank = {}
    for cid, eol in support.items():
        ages = np.arange(50, int(eol), 3)
        bank[cid] = np.stack([state(cid, t)[0] for t in ages]), eol - ages

    def local(ids, requests):
        memory = np.vstack([bank[c][0] for c in ids])
        labels = np.concatenate([bank[c][1] for c in ids])
        return _local(np.stack([state(*q)[0] for q in requests]), memory, labels)

    def taper(ids, requests):
        return np.array([_taper(state(cid, t), [(state(c, t), support[c] - t)
                          for c in ids if support[c] > t + 20]) for cid, t in requests])

    # Use the median paired difference so one atypical support cell cannot
    # select the model for an entire cohort by the magnitude of its error.
    differences = []
    for cid, eol in support.items():
        ids = sorted(set(support) - {cid})
        ages = np.arange(50, int(eol), 10)
        validation = [(cid, t) for t in ages]
        losses = [np.abs(model(ids, validation) - (eol - ages)).mean()
                  for model in (local, taper)]
        differences.append(losses[0] - losses[1])
    model = taper if np.median(differences) > 0 else local
    return model(sorted(support), queries)
