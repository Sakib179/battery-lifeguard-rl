"""Notebook 28. A nonlinear early lifetime model and time-scaled trajectory atlas.

Only training cells supply EOLs. At inference the observed prefix is scored
against candidate lifetimes, and each candidate determines its own time warp.
The observed SOH series can rise as well as fall. All offsets are in cycles.
"""

from functools import lru_cache

import numpy as np


def _median(records, key, first, last):
    values = [records.get(k, {}).get(key) for k in range(first, last + 1)]
    valid = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(valid)) if valid else np.nan


def _signature(records, age):
    # Current charge is available. Discharge and relaxation stop one cycle earlier.
    return np.array([
        _median(records, "dt_cv_05_02", age - 14, age),
        _median(records, "q_cv_ratio", age - 14, age),
        _median(records, "t_cv_05", age - 14, age),
        _median(records, "i_cv_180", age - 14, age),
        _median(records, "v_relax_dis", age - 10, age - 1)
        - _median(records, "v_relax_dis", 25, 34),
        _median(records, "v_chg_start", age - 9, age)
        - _median(records, "v_chg_start", 26, 35),
    ])


def _fit_views(x, y, query):
    """Two saturation scales and the linear limit for each signal.

    Training-only centering and direction allow either positive or negative
    association. A sigmoid describes variation in lifetime across batteries.
    It never constrains a battery's health trajectory.
    """
    all_x = np.concatenate([x, query], axis=0)
    n = len(x)
    count = np.isfinite(x).sum(axis=0).clip(min=1)
    center = np.nansum(x, axis=0) / count
    all_x = np.nan_to_num(all_x - center)
    scale = np.maximum(all_x[:n].std(axis=0), 1.e-8)
    z = np.clip(all_x / scale, -4, 4)
    # A common time scale across the CV measurements reduces noise.
    signals = np.column_stack([z, z[:, :2].mean(1), z[:, 4:].mean(1)])
    views = [signals]
    for offset in (-.5, 0., .5):
        for steepness in (1., 2.):
            views.append(np.tanh((signals - offset) * steepness))
    basis = np.concatenate(views, axis=1)
    basis -= basis[:n].mean(axis=0)
    coef = (y - y.mean()) @ basis[:n] / (np.square(basis[:n]).sum(axis=0) + .3)
    return y.mean() + basis[n:] * coef


def _early_prior(x, y, query):
    """Average early hypotheses using leave-one-training-battery-out risk."""
    indices = np.arange(len(y))
    oof = np.concatenate([_fit_views(x[indices != i], y[indices != i], x[i:i+1])
                          for i in indices])
    errors = np.abs(oof - y[:, None])
    risk = errors.mean(axis=0) + .25 * errors.max(axis=0)
    weights = np.exp(-(risk - risk.min()) / max(.18 * risk.min(), 1.))
    weights /= weights.sum()
    spread = np.sqrt(np.mean((oof @ weights - y) ** 2))
    return _fit_views(x, y, query) @ weights, np.clip(spread, 8., 40.)


def _health(records, t):
    return np.array([_median(records, "soh", t - 5, t - 1),
                     _median(records, "cc_ah", t - 4, t),
                     _median(records, "dt_cv_05_02", t - 4, t)])


def _atlas(cells, train, y):
    """Observed training trajectories expressed in elapsed fraction after c50."""
    grid = np.linspace(0., 1., 101)
    bank = []
    for cid, end in zip(train, y.astype(int)):
        rows = cells[cid]["cycles"]
        ages = np.unique(np.r_[np.arange(50, end, 3), end - 1])
        levels = np.stack([_health(rows, t) for t in ages])
        changes = levels - levels[0]
        phase = (ages - 50.) / (end - 50.)
        curves = []
        for values in changes.T:
            good = np.isfinite(values)
            if good.any():
                curves.append(np.interp(grid, phase[good], values[good]))
            else:
                curves.append(np.full_like(grid, np.nan))
        bank.append(np.asarray(curves).T)
    bank = np.stack(bank)
    center = np.nanmedian(bank, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(bank - center), axis=0)
    return grid, center, np.maximum(spread, [.25, .01, 14.])


def _warp(atlas, at, t, prior, sigma):
    """Update a prior over EOL candidates using a recent observed trajectory."""
    if t == 50:
        return max(0., prior - t)
    grid, center, spread = atlas
    # Support is determined by the candidate distribution, never a test event.
    ends = np.arange(max(t + 1., np.floor(prior - 4*sigma)),
                     max(t + 2., np.ceil(prior + 4*sigma)) + 1.)
    cost = .5 * ((ends - prior) / sigma)**2
    for lag, weight in ((0, 1.), (10, .5), (30, .25)):
        if t - lag <= 50:
            continue
        obs = at(t - lag) - at(50)
        phase = (t - lag - 50) / (ends - 50)
        for k, gain in enumerate((1., .5, .25)):
            if not np.isfinite(obs[k]) or not np.all(np.isfinite(center[:, k])):
                continue
            mu = np.interp(phase, grid, center[:, k])
            sd = np.interp(phase, grid, spread[:, k])
            # Heavy-tailed residual likelihood limits isolated irregularities.
            cost += weight * gain * (2.*np.log1p(((obs[k] - mu)/sd)**2 / 3.) + np.log(sd))
    mass = np.exp(cost.min() - cost)
    return np.interp(.5, np.cumsum(mass) / mass.sum(), ends) - t


def predict(cells, train_ids, queries, baseline):
    """Return query-aligned RUL, keeping the GP unchanged on the 2C protocol."""
    train_ids, queries = list(train_ids), list(queries)
    if set(train_ids).intersection(c for c, _ in queries) or len(set(train_ids)) != len(train_ids):
        raise ValueError("Expected distinct training cells disjoint from test cells.")
    out = np.array(baseline, dtype=float, copy=True)
    if out.shape != (len(queries),) or not np.isfinite(out).all():
        raise ValueError("Expected a finite baseline aligned with the queries.")
    train = sorted(c for c in train_ids if cells[c]["batch"] == "3C"
                   and cells[c]["eol"] is not None and cells[c]["eol"] > 50)
    if len(train) < 4:
        return out
    y = np.asarray([cells[c]["eol"] for c in train], float)
    atlas = _atlas(cells, train, y)
    appointments = {}
    for i, (cid, cycle) in enumerate(queries):
        if cells[cid]["batch"] == "3C":
            if cycle < 50:
                raise ValueError("At least 49 completed cycles required")
            appointments.setdefault(cid, []).append((i, int(cycle)))
    if not appointments:
        return out

    # Calibration transforms are fit afresh for each age using only train IDs.
    # Produce additional estimates as new charges arrive, up to cycle 100.
    priors = {cid: [] for cid in appointments}
    for age in (50, 70, 90, 100):
        test = [cid for cid, row in appointments.items() if any(t >= age for _, t in row)]
        fit = [c for c, end in zip(train, y) if end > age]
        if not test or len(fit) < 4:
            continue
        x = np.stack([_signature(cells[c]["cycles"], age) for c in fit])
        query = np.stack([_signature(cells[c]["cycles"], age) for c in test])
        pred, sigma = _early_prior(x, y[y > age], query)
        for cid, value in zip(test, pred):
            priors[cid].append((age, value, sigma))

    for cid, row in appointments.items():
        records = cells[cid]["cycles"]

        @lru_cache(None)
        def at(t):
            return _health(records, t)

        for i, t in row:
            ages, forecasts, sigma = np.asarray([p for p in priors[cid] if p[0] <= t]).T
            weights = np.exp2((ages - ages.max()) / 50.) / sigma**2
            prior = np.average(forecasts, weights=weights)
            sd = np.average(sigma, weights=weights)
            remaining = _warp(atlas, at, t, prior, sd)
            # Favor the GP's late-life head when the measured margin is small.
            gain = .65 * np.clip((at(t)[0] - 86.) / 7., 0., 1.)
            if np.isfinite(gain) and np.isfinite(remaining):
                out[i] += gain * (remaining - out[i])
    return np.maximum(0., out)
