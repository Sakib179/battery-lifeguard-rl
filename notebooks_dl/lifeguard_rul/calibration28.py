"""Train-cell cross-fitted calibration of the early RUL forecast, Notebook 28.

All candidates estimate absolute lifetime at a common age. A convex stack
learns how much of the GP prior can be replaced by electrical signatures.
The late GP state estimate remains dominant as measured health declines.
"""
import numpy as np
from scipy.optimize import minimize

from . import xjtu_temporal_gp as gp
from .xjtu_rul_prognostics import FeatureCache


def _signature(records, t):
    def median(key, a, b):
        vals = [records.get(k, {}).get(key) for k in range(a, b)]
        vals = [x for x in vals if x is not None and np.isfinite(x)]
        return np.median(vals) if vals else np.nan

    # Both channels stop at t-1. Use medians to suppress single-cycle glitches.
    channels = ("dt_cv_05_02", "q_cv_ratio", "v_mean", "ir_s", "vc_q07",
                "i_cv_180", "t_cv_05", "cv_frac", "cc_ah", "soh")
    now = np.array([median(k, t - 12, t) for k in channels])
    early = np.array([median(k, 5, 15) for k in channels])
    rise = [median(k, 40, 50) - median(k, 25, 35)
            for k in ("v_chg_start", "v_relax_dis")]
    return np.r_[now, now - early, rise]


def _fits(x, y, test):
    """Small ridge models of taper, polarization, activation and their drift."""
    mu = np.nansum(x, axis=0) / np.maximum(1, np.isfinite(x).sum(axis=0))
    a = np.nan_to_num(np.vstack([x, test]) - mu)
    z = np.clip(a / np.maximum(a[:len(y)].std(axis=0), 1e-8), -4., 4.)
    taper = z[:, :2].mean(axis=1)
    activation = z[:, 20:].mean(axis=1)
    polarization = (z[:, 4] - z[:, 2]) / 2
    # Polarization can change how much the same taper duration implies
    # about lifetime. Center the interaction inside each training fit.
    views = [
        z[:, [0, 1, 5, 6]],
        np.c_[taper, activation],
        np.c_[taper, polarization, taper * polarization],
        np.c_[taper, activation, polarization, taper * polarization],
        z[:, [0, 1, 2, 3, 4]],
        z[:, [10, 11, 12, 13, 14]],
        z[:, [7, 8, 9, 17, 18, 19]],
        z[:, [2, 3, 4, 5, 6, 7, 8, 9]],
    ]
    results = [np.full(len(test), y.mean())]
    for view in views:
        view = view - view[:len(y)].mean(axis=0)
        train = view[:len(y)]
        gram = train.T @ train + .4 * np.eye(train.shape[1])
        targets = np.c_[y, 1. / y]
        avg = targets.mean(axis=0)
        coef = np.linalg.solve(gram, train.T @ (targets - avg))
        life, inverse = (avg + view[len(y):] @ coef).T
        results.extend([life, 1. / np.maximum(inverse, 1e-5)])
    margin = .35 * np.ptp(y)
    return np.clip(np.column_stack(results), y.min() - margin, y.max() + margin)


def _weights(error):
    """Each cell contributes equally. Penalize large errors and shrink to E0."""
    e = error / max(np.sqrt(np.mean(error[:, 0] ** 2)), 1.)
    prior = np.eye(len(e.T))[0]
    def loss(w):
        r = e @ w
        return np.mean(np.sqrt(.01 + r*r) + .3*r*r) + .10 * np.sum((w - prior)**2)
    fit = minimize(loss, prior, method="SLSQP", bounds=[(0., 1.)] * len(prior),
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1.})
    return fit.x if fit.success else prior


def predict(cells, train_ids, queries, baseline):
    """Return RUL in input order. Baseline must be NB27 E0 on the same fold."""
    train_ids, queries = list(train_ids), list(queries)
    result = np.asarray(baseline, dtype=float).copy()
    if result.shape != (len(queries),) or not np.isfinite(result).all():
        raise ValueError("Supply a finite E0 prediction for each query")
    if len(set(train_ids)) != len(train_ids) or set(train_ids) & {c for c, t in queries}:
        raise ValueError("Expected unique training cells disjoint from queries")
    if any(t < 50 for c, t in queries):
        raise ValueError("Calibration starts at cycle 50")
    cache = FeatureCache(cells)
    for rate in sorted({cells[c]["batch"] for c, _ in queries}):
        ids = [c for c in train_ids if cells[c]["batch"] == rate
               and cells[c]["status"] == "observed"]
        if len(ids) < 4:
            continue
        y = np.array([cells[c]["eol"] for c in ids], float)
        ages = list(range(50, min(221, int(y.min()) - 5), 20))
        if not ages:
            continue
        rows = [i for i, (c, _) in enumerate(queries) if cells[c]["batch"] == rate]
        query_ids = sorted({queries[i][0] for i in rows})
        last = {c: max(t for key, t in queries if key == c) for c in query_ids}
        snapshots = {c: [] for c in query_ids}
        # Nested E0 fits prevent the stacking weights from learning in-sample
        # errors. Each inner fold excludes the entire validation cell.
        inner = np.array([gp.predict(cache, [d for d in ids if d != c],
                                     [(c, age) for age in ages])["E0"] for c in ids])
        errors = []
        for j, age in enumerate(ages):
            x = np.stack([_signature(cells[c]["cycles"], age) for c in ids])
            oof = []
            for i in range(len(ids)):
                keep = np.arange(len(ids)) != i
                oof.append(_fits(x[keep], y[keep], x[i:i+1])[0])
            errors.append(np.c_[inner[:, j] + age, oof] - y[:, None])
            active = [c for c in query_ids if last[c] >= age]
            if active:
                z = np.stack([_signature(cells[c]["cycles"], age) for c in active])
                for c, pred in zip(active, _fits(x, y, z)):
                    snapshots[c].append((age, pred))
        w = _weights(np.vstack(errors))
        for i in rows:
            c, t = queries[i]
            dates, estimates = zip(*[(s, p) for s, p in snapshots[c] if s <= t])
            prior = np.average(estimates, axis=0, weights=np.exp2((np.array(dates) - t)/40.))
            soh = cache.state(c, t)["soh_curr"]
            gate = 1. / (1. + np.exp((90. - soh)/1.3))
            candidate = np.maximum(1., prior - t)
            result[i] += gate * ((candidate - result[i]) @ w[1:])
    return result
