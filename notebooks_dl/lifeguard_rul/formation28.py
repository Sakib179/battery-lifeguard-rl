"""Notebook 28. A within-protocol lifetime model and a causal attention blend.

These feature choices were developed on the historical benchmark. Coefficients,
normalizations and subgroup boundaries are refit using only each training fold.
"""
from functools import lru_cache

import numpy as np


def profile(cell, t):
    """Use completed cycles only, even for the charge-side measurements."""
    if t < 50:
        raise ValueError("The earliest supported forecast is cycle 50")
    rows = cell["cycles"]

    def series(key, start, end):
        return np.array([rows.get(k, {}).get(key, np.nan) for k in range(start, end)])

    def recent(key):
        return np.nanmedian(series(key, t - 12, t))

    # Replenishment relative to the previous discharge, in mAh. Clip glitches.
    balance = 1000 * (series("qc_tot", 10, t) - series("qd_max", 9, t - 1))
    cv = "dt_cv_05_02"
    return {
        "voltage": np.nanmedian(series("v_mean", 38, 50)),
        "balance": np.nanmean(np.clip(balance, -4, 4)),
        "early": np.log(np.nanmean(series(cv, 3, 31))),
        "taper": np.log(recent(cv)),
        "change": recent("cv_ah") - np.nanmedian(series("cv_ah", 5, 15)),
        "i60": recent("i_cv_60"), "i180": recent("i_cv_180"),
        "i360": recent("i_cv_360"), "resistance": recent("ir_e"),
    }


def _regress(profiles, y, names, penalty):
    # The last row belongs to the query. Its values never enter the scaler.
    x = np.array([[p[k] for k in names] for p in profiles])
    center = np.nanmean(x[:-1], axis=0)
    scale = np.nanstd(x[:-1], axis=0).clip(1e-7)
    z = np.nan_to_num((x - center) / scale).clip(-3., 3.)
    a = z[:-1]
    coef = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * penalty, a.T @ (y - y.mean()))
    return y.mean() + z[-1] @ coef


def _lifetime(profiles, y, rate, low_voltage):
    if rate == "2C":
        views = [("balance",), ("balance", "taper"), ("balance", "change"),
                 ("balance", "taper", "change")]
    elif low_voltage:
        views = [("early",), ("early", "i360"), ("early", "i360", "i180"),
                 ("early", "i360", "taper")]
        return np.mean([50 + np.exp(_regress(profiles, np.log(y - 50), v, .15))
                        for v in views])
    else:
        views = [("i180", "i60"), ("i60", "resistance"),
                 ("i180", "i60", "resistance"), ("i60", "i360", "resistance")]
    return np.mean([_regress(profiles, y, v, 1.) for v in views])


def health_weight(cell, t):
    values = [cell["cycles"].get(k, {}).get("soh", np.nan) for k in range(t - 6, t)]
    if not np.isfinite(values).any():
        return 0.
    return 1. / (1. + np.exp((91. - np.nanmedian(values)) / 1.3))


def predict(cells, train_ids, queries, baseline):
    """Combine GP and lifetime estimates. No held-out EOL or status is read."""
    train_ids, queries = list(train_ids), list(queries)
    if len(set(train_ids)) != len(train_ids) or set(train_ids).intersection(c for c, _ in queries):
        raise ValueError("Expected unique training cells disjoint from queries")
    result = np.array(baseline, float, copy=True)
    if result.shape != (len(queries),) or not np.isfinite(result).all():
        raise ValueError("Expected one finite GP prediction per query")

    @lru_cache(None)
    def at(i, age):
        return profile(cells[i], age)

    for cid in sorted({c for c, _ in queries}):
        rate = cells[cid]["batch"]
        train = [i for i in train_ids if cells[i]["batch"] == rate and cells[i]["eol"]]
        low = False
        if rate == "3C" and len(train) >= 4:
            # Largest gap in early mean discharge voltage, at least two cells per side.
            vs = np.sort([at(i, 50)["voltage"] for i in train])
            idx = 1 + np.argmax(np.diff(vs)[1:-1])
            boundary = vs[idx:idx + 2].mean()
            low = at(cid, 50)["voltage"] < boundary
            train = [i for i in train if (at(i, 50)["voltage"] < boundary) == low]
        if len(train) < 3:
            continue
        y = np.array([cells[i]["eol"] for i in train], float)
        rows = [(j, t) for j, (c, t) in enumerate(queries) if c == cid]
        # Avoid fitting on late snapshots when the shortest training cell is failing.
        stop = min(int(y.min() * .75), max(t for _, t in rows) + 1, 151)
        priors = [(a, _lifetime([at(i, a) for i in train + [cid]], y, rate, low))
                  for a in range(50, stop, 10)]
        for j, t in rows:
            prefix = [p for p in priors if p[0] <= t]
            if not prefix:
                continue
            ages, estimates = np.array(prefix).T
            prior = np.average(estimates, weights=np.exp2((ages - t) / 40))
            weight = .8 * health_weight(cells[cid], t)
            if low:
                # Raise the lifetime model's weight above the group mean.
                support = np.clip((prior - y.mean()) / max(y.std(), 1e-7), 0., 2.) / 2.
                weight *= .25 + support
            result[j] += weight * (max(prior - t, 1.) - result[j])
    return result


def combine(cells, queries, formation, attention):
    """Increase the 3C attention weight from zero to at most 25% by cycle 100."""
    w = np.array([.25 * health_weight(cells[c], t) if cells[c]["batch"] == "3C" else 0.
                  for c, t in queries])
    ramp = np.clip([(t - 50) / 50 for _, t in queries], 0., 1.)
    return formation + w * ramp * (attention - formation)
