"""First-passage lifetime forecasts from strictly earlier SOH observations.

Each reference trajectory is an independent, fully labeled support battery.
Time is measured on the raw cycle axis even when records are missing.
"""
import numpy as np


def _history(frame, t):
    rows = frame.loc[frame.raw_cycle < t, ["raw_cycle", "observed_soh_pct", "v0", "v_end", "qcv", "rest299"]]
    x, y, lo, hi, cv, relax = rows.to_numpy(dtype=float).T
    if len(x) < 8 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected eight or more ordered observations before issue")
    late = cv[30:48] if len(cv) > 30 else cv[len(cv)//2:]
    markers = np.array([np.median(lo[:30]), np.median(hi[:30]), np.median(cv[:30]),
                        np.median(late)-np.median(cv[:10]), np.median(relax[:30])])
    if not np.isfinite(markers).all() or not np.isfinite(y).all():
        raise ValueError("Missing voltage, charge or SOH in prefix")
    return x, y, markers


def _rate(x, y, width):
    """Robust loss rate, using paired points half a window apart."""
    start = np.searchsorted(x, x[-1]-width+1)
    k = max(1, (len(x)-start)//2)
    return np.median((y[-2*k:-k]-y[-k:])/(x[-k:]-x[-2*k:-k]))


def _state(x, y):
    # Limit the influence of a single abrupt collapse or recovery.
    a, b, c = [_rate(x, y, w) for w in (20, 40, 80)]
    loss = max(np.median([a, b, c]), 0.005)
    level = np.median(y[-5:] - loss*(x[-1]-x[-5:]))
    initial = np.median(y[:5] + loss*(x[:5]-x[0]))
    return level, initial, loss


def _extrapolate(x, state, voltage):
    """Tangent from the current margin with a regularized acceleration adjustment."""
    level, initial, loss = state
    margin = max(level - 80., 0.)
    average = (initial-level)/(x[-1]-x[0])
    slope = max(loss, average)
    # Approximate terminal acceleration with an equal blend of straight
    # and linearly increasing rates. The latter doubles at the crossing.
    terminal = 1.25
    # A heuristic stress prior on upper cutoff and depth of discharge.
    # Discount the initial loss rate when the starting reserve is much
    # smaller than the nominal 20 pp. This is no chemistry-specific law.
    overvoltage = max(voltage[1]-4.2, 0.)
    depth = max(3.2-voltage[0], 0.)
    reserve = np.clip((initial-80.)/20., .5, 1.)
    stress = 2.**min((overvoltage+.5*depth)/.1,2.)*reserve
    # Voltage and broad lifetime priors wash out as recent losses dominate.
    near = min(1., 80.*slope/max(margin,.01))
    rate = (1.-near)*stress*terminal*slope + near*loss
    horizon = margin/rate
    # In a square-root fade regime the crossing solves
    # margin = 2 * rate * sqrt(age) * (sqrt(age+h) - sqrt(age)).
    # Its extra horizon vanishes when the nominal reserve is intact.
    return horizon*(1. + (1.-reserve)*horizon/(4.*x[-1]))


def _reference(frame, life):
    x, y, voltage = _history(frame, life+1)
    if x[-1] != life or y[-1] > 80.+1.e-6 or np.any(y[:-1] <= 80.+1.e-6):
        raise ValueError("Reference lifetime must have a measured crossing")
    # Median filtering is restricted to the known support curve only.
    curve = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(y,(2,2),mode="edge"),5), axis=1)
    return x, np.minimum.accumulate(curve), voltage


def _align(reference, state, age):
    """Infer effective age by matching absolute and fractional capacity reserve."""
    x, curve, _ = reference
    level, initial, rate = state
    margin = max(level-80., 0.)
    scale = (curve[0]-80.)/max(initial-80., 1.)
    absolute, relative = np.interp(-80.-margin*np.array([1.,scale]), -curve, x)
    # Regularize the effective age towards actual cycle count early on.
    maturity = np.clip((initial-level)/max(initial-80., 1.), 0., 1.)
    age_weight = .5*(1.-maturity)**2
    effective = age_weight*age + (1.-age_weight)*(.5*(absolute+relative))
    # Shrink temporal stretch toward one, limiting the influence of noisy slopes.
    stop = np.searchsorted(x, effective, side="right")
    stretch = 1.
    if stop >= 10:
        ref_rate = _rate(x[:stop],curve[:stop],40)
        stretch = np.sqrt(np.clip(ref_rate/rate,.5,2.))
    return max(0., (x[-1]-effective)*stretch)


def _stress(v):
    """Voltage span with extra weight at the upper cutoff."""
    return v[..., 1]-v[..., 0]+v[..., 1]-4.2


class Forecaster:
    """Reuse independent prefixes and pairwise matches across support splits.

    Supply a fixed set of histories. Create a new instance after changing data.
    Caches store each query independently and never pool test features.
    """
    def __init__(self, histories):
        self.histories = histories
        self._prefixes = {}
        self._references = {}
        self._pairs = {}

    def _prefix(self, key):
        if key not in self._prefixes:
            cell, issue = key
            x, y, markers = _history(self.histories[cell], issue)
            state = _state(x, y)
            horizon = _extrapolate(x, state, markers)
            self._prefixes[key] = (x[-1], state, markers, horizon)
        return self._prefixes[key]

    def _reference(self, key):
        if key not in self._references:
            cell, life = key
            self._references[key] = _reference(self.histories[cell], life)
        return self._references[key]

    def _match(self, query, reference):
        key = query, reference
        if key not in self._pairs:
            age, state, _, _ = self._prefix(query)
            self._pairs[key] = _align(self._reference(reference), state, age)
        return self._pairs[key]

    def predict(self, support, queries):
        queries = list(queries)
        if not queries:
            return np.array([], dtype=float)
        if any(cell in support for cell, _ in queries):
            raise ValueError("Support and query batteries must be disjoint")
        states = [self._prefix(q) for q in queries]
        gap = np.array([issue - state[0] for (_, issue), state in zip(queries, states)])
        horizon = np.array([state[-1] for state in states])
        if not support:
            return np.maximum(0., horizon-gap)

        refs = tuple(support.items())
        markers = np.stack([self._reference(key)[2] for key in refs])
        target = np.stack([s[2] for s in states])[:, None, :]
        distance = (_stress(markers) - _stress(target))/.05
        kernel = np.exp(-.5 * distance**2)
        # Compare polarization within matching voltage windows. Standardize
        # the three markers on reference cells only, with sensor-scale floors.
        spread = np.maximum(np.std(markers[:, 2:], axis=0), [.10, .03, .0005])
        standardized = (markers[:, 2:] - target[:, :, 2:])/spread
        mismatch = np.mean(np.minimum(9., standardized**2), axis=2)
        weights = kernel*np.exp(-.5*mismatch)
        lengths = np.array([[self._match(q, r) for r in refs] for q in queries])
        peer = (weights*lengths).sum(axis=1)/np.maximum(weights.sum(axis=1), 1.e-12)
        # Favor direct local extrapolation near EOL and under protocol mismatch.
        # A single nearby peer is less reliable than a multi-cell ensemble.
        trust = np.minimum(1., kernel.sum(axis=1)/1.5) * np.minimum(1., horizon/80.)
        return np.maximum(0., (1.-trust)*horizon + trust*peer - gap)


def predict(histories, support, queries):
    """RUL in issue order from measurements strictly before each query cycle."""
    return Forecaster(histories).predict(support, queries)
