"""Cross-battery attention over activation and relaxation in the first 49 cycles.

The grouping and signals are exploratory choices from the existing XJTU cohort.
No current-cycle data are required by the attention layer. The caller supplies
an out-of-fold baseline consistent with the requested information cutoff.
"""
from functools import lru_cache

import numpy as np

from .formation28 import health_weight


def _signature(cell):
    """The first entry supports the fold-local split from Notebook 28."""
    rows = cell["cycles"]

    def pool(key, first, last, op=np.nanmedian):
        seq = np.asarray([rows.get(i, {}).get(key, np.nan) for i in range(first, last+1)])
        return op(seq) if np.isfinite(seq).any() else np.nan

    return np.array([
        pool("v_mean", 38, 49),
        pool("r4_slow", 1, 4, np.nanmean),
        pool("i_cv_60", 5, 49),
        pool("i_cv_180", 5, 49),
        pool("i_cv_60", 35, 49, np.nanmean),
        pool("i_cv_180", 35, 49, np.nanmean),
        pool("i_cv_360", 30, 49, np.nanmean),
    ])


def _cross_attention(train, query, lifetimes):
    """Three radial attention heads with fold-standardized keys and queries.

    Each head retrieves training lifetimes with a distinct sensitivity to the
    360-second CV current. The shared coordinate contrasts mean early CV drive
    with slow post-discharge relaxation. We average the head outputs.
    """
    def project(x):
        z = (x - train.mean(axis=0)) / train.std(axis=0).clip(1.e-7)
        return np.stack([z[..., 1:5].mean(axis=-1) - z[..., 0], z[..., 5]], axis=-1)

    keys, q = project(train), project(query)
    distances = (keys - q) ** 2
    metric = np.array([[1., 0.], [1., .25**2], [1., .5**2]])
    logits = -metric @ distances.T
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights @ lifetimes).mean()


def predict(cells, train_ids, queries, baseline, *, learned=False):
    """Forecast query-aligned RUL in cycles. Keep the baseline outside support."""
    ids, queries = list(train_ids), list(queries)
    if len(ids) != len(set(ids)) or set(ids).intersection(cid for cid, _ in queries):
        raise ValueError("Expected unique training cells disjoint from queries")
    out = np.array(baseline, dtype=float, copy=True)
    if out.shape != (len(queries),) or not np.isfinite(out).all():
        raise ValueError("Expected one finite baseline forecast per checkpoint")
    if any(t < 50 for _, t in queries):
        raise ValueError("At least 49 completed cycles required")
    ids = [i for i in ids if cells[i]["batch"] == "3C" and cells[i]["eol"] is not None]
    if len(ids) < 5:
        return out

    @lru_cache(None)
    def profile(i):
        return _signature(cells[i])

    # Infer the voltage regimes in the training fold alone, leaving at least
    # two cells on each side of the largest early discharge-voltage gap.
    voltages = np.sort([profile(i)[0] for i in ids])
    if not np.isfinite(voltages).all():
        return out
    pos = 1 + np.argmax(np.diff(voltages)[1:-1])
    boundary = voltages[pos:pos+2].mean()
    keys = [i for i in ids if profile(i)[0] >= boundary and np.isfinite(profile(i)).all()]
    if len(keys) < 3:
        return out
    bank = np.stack([profile(i)[1:] for i in keys])
    y = np.array([cells[i]["eol"] for i in keys], dtype=float)

    if learned:
        from .attention29 import fit_reference
        network = fit_reference(bank, y)

    @lru_cache(None)
    def retrieve(cid):
        if learned:
            return network(profile(cid)[1:])
        return _cross_attention(bank, profile(cid)[1:], y)

    for j, (cid, t) in enumerate(queries):
        if cells[cid]["batch"] != "3C":
            continue
        if not np.isfinite(profile(cid)).all() or profile(cid)[0] < boundary:
            continue
        # Keep the activation estimate influential at early checkpoints.
        # Return smoothly to the rolling model once degradation is visible.
        gate = .85 * health_weight(cells[cid], t)
        out[j] += gate * (max(retrieve(cid) - t, 0.) - out[j])
    return out


def extrapolation_sensitivity(cells, train_ids, queries, baseline):
    """Optional post-hoc sensitivity analysis for forecasts beyond lifetime support.

    A softmax over a bank of training lifetimes cannot itself predict a lifetime
    beyond the longest key. In the lower-voltage 3C group, compare the supplied
    baseline to a log-linear extrapolation when its EOL falls outside the range
    observed during training. Very few query batteries activate this correction.
    It is exploratory and should be tested on new cells before adoption.
    """
    ids, queries = list(train_ids), list(queries)
    if len(ids) != len(set(ids)) or set(ids).intersection(cid for cid, _ in queries):
        raise ValueError("Expected unique training cells disjoint from queries")
    out = np.array(baseline, dtype=float, copy=True)
    if out.shape != (len(queries),) or not np.isfinite(out).all():
        raise ValueError("Expected one finite baseline forecast per checkpoint")
    if any(t < 50 for _, t in queries):
        raise ValueError("At least 49 completed cycles required")
    ids = [i for i in ids if cells[i]["batch"] == "3C" and cells[i]["eol"] is not None]
    if len(ids) < 5:
        return out

    @lru_cache(None)
    def features(cid):
        rows = cells[cid]["cycles"]
        def agg(k, a, b, fun=np.nanmedian):
            vals = np.array([rows.get(j, {}).get(k, np.nan) for j in range(a, b)])
            return fun(vals) if np.isfinite(vals).any() else np.nan
        return np.array([agg("v_mean", 38, 50), agg("dt_cv_05_02", 3, 31, np.nanmean),
                         *[agg(f"i_cv_{s}", start, end)
                           for start, end in ((38, 50), (5, 25)) for s in (360, 180)]])

    volts = np.sort([features(i)[0] for i in ids])
    pos = 1 + np.argmax(np.diff(volts)[1:-1])
    boundary = volts[pos:pos+2].mean()
    ids = [i for i in ids if features(i)[0] < boundary and np.isfinite(features(i)).all()]
    if len(ids) < 4 or not np.isfinite(volts).all():
        return out
    x = np.array([features(i)[1:] for i in ids])
    y = np.array([cells[i]["eol"] for i in ids], dtype=float)
    if y.min() <= 50:
        return out
    z = (x - x.mean(axis=0)) / x.std(axis=0).clip(1e-6)
    w = np.log(y - 50)

    @lru_cache(None)
    def estimate(cid):
        q = (features(cid)[1:] - x.mean(axis=0)) / x.std(axis=0).clip(1e-6)
        forecasts = []
        for j in range(1, x.shape[1]):
            a = z[:, [0, j]]
            beta = np.linalg.solve(a.T @ a + .15*np.eye(2), a.T @ (w-w.mean()))
            forecasts.append(50 + np.exp(w.mean() + q[[0, j]] @ beta))
        return np.clip(np.median(forecasts), y.min() - np.ptp(y), y.max() + np.ptp(y))

    for j, (cid, t) in enumerate(queries):
        if cells[cid]["batch"] != "3C":
            continue
        if not np.isfinite(features(cid)).all() or features(cid)[0] >= boundary:
            continue
        eol = out[j] + t
        beyond = max(0., y.min() - eol, eol - y.max())
        gain = min(1., beyond / max(y.std(), 1.)) * health_weight(cells[cid], t)
        out[j] += gain * (max(0., estimate(cid) - t) - out[j])
    return out
