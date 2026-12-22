"""An exploratory SDU alternative using early hysteresis and late fade.

All gates and coefficients were explored with knowledge of fixed-split errors.
No battery number, test endpoint or full-history statistic is a model feature.
This is a development experiment and requires prospective validation.
"""
import numpy as np


def fingerprint(rows):
    """Two 15-cycle windows ending at raw cycle 49."""
    start = rows[rows.raw_cycle.between(3, 17)].median(numeric_only=True)
    end = rows[rows.raw_cycle.between(35, 49)].median(numeric_only=True)
    change = end - start
    features = np.array([start.soh, start.hot, 1000 * change.hyst20, 1000 * change.hyst40,
                         change.ambient, change.cv])
    if not np.isfinite(features).all():
        raise ValueError("Missing formation data")
    return start.floor, start.ceiling, features


def forecast(histories, support, queries, prior, *, unsupported, signature=fingerprint):
    """Combine matched-protocol references, neural estimates and local fade."""
    train = {c: signature(histories[c]) for c in support}
    result = np.array(prior, dtype=float, copy=True)
    ids, ages = map(np.asarray, zip(*queries))
    if set(ids).intersection(support) or ages.min() < 50:
        raise ValueError("Require independent query histories starting at cycle 50")
    for cell in np.unique(ids):
        idx = np.flatnonzero(ids == cell)
        t = ages[idx]
        history = histories[cell]
        floor, ceiling, x = signature(history)
        deep = floor < 2.5
        # Use only references measured in the same voltage window. The deep
        # regime also uses temperature rise and charge taper contraction.
        coeff = ([.2, .05, -.05, 0., .2, -.5] if deep else [0., 0., -.03, -.03, 0., 0.])
        peers = [support[c] * np.exp(np.clip((x - ref) @ coeff, -.5, .5))
                 for c, (low, high, ref) in train.items()
                 if abs(low - floor) < .1 and abs(high - ceiling) < .05]
        if not peers:
            # A higher upper voltage can be handled by the stress prior.
            # If no reference has this discharge cutoff, use N32's source
            # model without calibration to avoid an unsupported extrapolation.
            if not any(abs(low - floor) < .1 for low, _, _ in train.values()):
                result[idx] = unsupported([queries[i] for i in idx])
            continue
        center = np.mean(peers)
        base = result[idx]
        # With shallow discharge, taper behavior can contradict hysteresis.
        trust = .9 if deep else .25 * np.clip(1 - abs(center - t - base) / 100, 0., 1.)
        pred = base + trust * (np.maximum(center - t, 0.) - base)
        # The last 9 observations end at t-1, with a median age of t-5.
        health = history.set_index("raw_cycle").soh.rolling(9).median()
        level = health.loc[t - 1].to_numpy()
        rate = (health.loc[t - 31].to_numpy() - level) / 30.
        local = np.maximum((level - 80.) / np.maximum(.005, rate) - 5, 0.)
        onset, slow, width = (87., .035, .04) if deep else (85., .012, .02)
        weight = np.clip((onset - level) / 3., 0., 1.) * np.clip((rate - slow) / width, 0., 1.)
        result[idx] = pred + .75 * weight * (local - pred)
    return result
