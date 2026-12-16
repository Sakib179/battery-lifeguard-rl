"""Experimental time-to-milestone adjustment of the Notebook 26 rolling GP.

Estimate EOL separately from the charge-based GP and from how long it took
to reach observable SOH milestones. A correction is strongest where batteries
in the training partition predict one another accurately at the same stage.
"""
from collections import defaultdict

import numpy as np

if __package__:
    from . import xjtu_temporal_gp as gp
else:
    import xjtu_temporal_gp as gp


# Both fixed percentage points and drops relative to an individual early
# baseline. Each list runs from the earliest milestone to the latest.
_ABSOLUTE = np.arange(98., 80., -.25)
_RELATIVE = np.arange(.25, 18., .25)


def _passages(cell, last):
    """First downward crossings after formation, with no label correction.

    The trailing median is only for confirmation of a landmark. A subsequent
    recovery can reduce its weight in prediction. The supervised target is
    always the original, unsmoothed EOL.
    """
    cycles = cell["cycles"]
    values = np.array([cycles.get(t, {}).get("soh", np.nan)
                       for t in range(43, last + 1)], dtype=float)
    ref = np.median(values[2:7])  # 45..49
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(values, 3), axis=1)
    # smooth[4] ends with the discharge at 49.
    history = smooth[4:]
    thresholds = np.r_[_ABSOLUTE, ref - _RELATIVE]
    hits = history[:, None] <= thresholds[None, :]
    # Require a genuine transition from above instead of claiming that cells
    # already under a level at initialization crossed it at cycle 49.
    valid = hits.any(axis=0) & (history[0] > thresholds)
    ages = np.where(valid, 49 + hits.argmax(axis=0), np.nan)
    return ages, history[-1] - thresholds


def _calibrate(ages, y):
    """Fit a ridge adjustment to the remaining cycles after each crossing.

    A flat model means a one-cycle delay in the landmark delays EOL by one
    cycle. Data can weaken or strengthen that relationship. Weight by exact
    leave-one-battery-out error using the fixed ridge hat matrix.
    """
    bank = {}
    for j in range(ages.shape[1]):
        ok = np.isfinite(ages[:, j])
        n = ok.sum()
        if n < max(3, int(np.ceil(.6 * len(y)))):
            continue
        x = ages[ok, j]
        target = y[ok] - x
        delta = x - x.mean()
        denom = delta @ delta + 20.**2
        beta = delta @ (target - target.mean()) / denom
        fit = target.mean() + beta * delta
        leverage = 1. / n + delta**2 / denom
        press = (target - fit) / np.maximum(1. - leverage, 1e-8)
        # Discount small support and retain uncertainty for noisy crossing ages.
        variance = (np.mean(press**2) + 3.**2) * len(y) / n
        bank[j] = (x.mean(), target.mean(), beta, variance, denom)
    return bank


def _correct(age, recovery, bank, eol_prior, prior_variance, t):
    # Combine only nearby landmarks, discounting correlated older observations.
    # Sum their information conservatively as an average within each family.
    estimates = []
    precisions = []
    for group in (range(len(_ABSOLUTE)), range(len(_ABSOLUTE), len(age))):
        available = [j for j in group if j in bank and np.isfinite(age[j])]
        if not available:
            continue
        values, weights = [], []
        for j in available[-4:]:
            center, offset, slope, var, denom = bank[j]
            delta = age[j] - center
            estimate = age[j] + max(0., offset + slope * delta)
            # Predictive uncertainty grows outside the fitted age range.
            var *= 1. + delta**2 / denom
            # A sustained recovery or a very old crossing is weak evidence.
            var += max(0., recovery[j])**2 * 20.**2 + ((t - age[j]) / 5.)**2
            weights.append(1. / var)
            values.append(estimate)
        estimates.append(np.average(values, weights=weights))
        precisions.append(np.mean(weights))
    if not estimates:
        return eol_prior
    clock = np.average(estimates, weights=precisions)
    precision = np.mean(precisions)
    gain = prior_variance * precision / (1. + prior_variance * precision)
    return eol_prior + gain * (clock - eol_prior)


def predict(cache, train_ids, queries, current_charge=True):
    """Return one RUL per query, aligned to input order. No query labels used."""
    train_ids, queries = list(train_ids), list(queries)
    baseline = gp.predict(cache, train_ids, queries, current_charge=current_charge)["E0"]
    cells = cache.cells
    groups = defaultdict(list)
    for i, (c, _) in enumerate(queries):
        groups[cells[c]["batch"]].append(i)
    result = baseline.copy()
    for rate, ix in groups.items():
        ids = [c for c in train_ids if cells[c]["batch"] == rate and
               cells[c]["status"] == "observed"]
        y = np.asarray([int(cells[c]["eol"]) for c in ids])
        # Only training lifetimes contribute to milestone calibration.
        atlas = np.stack([_passages(cells[c], end - 1)[0] for c, end in zip(ids, y)])
        bank = _calibrate(atlas, y)
        # Early uncertainty from protocol training dispersion, shrinking later
        # when the baseline already relies heavily on observed health.
        sigma = .25 * np.std(y, ddof=1) + 4.
        for i in ix:
            c, t = queries[i]
            age, recovery = _passages(cells[c], t - 1)
            soh = recovery[0] + _ABSOLUTE[0]
            if not np.isfinite(soh):
                continue
            weight = np.clip((soh - 80.) / 12., 0., 1.)
            var = (4. + weight * (sigma - 4.))**2
            est = _correct(age, recovery, bank, t + baseline[i], var, t)
            result[i] = max(0., est - t)
    if not np.isfinite(result).all():
        raise ValueError("Invalid landmark estimate")
    return result
