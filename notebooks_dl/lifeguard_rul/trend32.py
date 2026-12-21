"""First-passage lifetime forecasts from strictly earlier SOH observations.

Each reference trajectory is an independent, fully labeled support battery.
Time is measured on the raw cycle axis even when records are missing.
"""
import numpy as np


def _history(frame, t):
    rows = frame.loc[frame.raw_cycle < t, ["raw_cycle", "observed_soh_pct", "v0", "v_end"]]
    x, y, lo, hi = rows.to_numpy(dtype=float).T
    if len(x) < 8 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected eight or more ordered observations before issue")
    return x, y, np.array([np.median(lo[:30]), np.median(hi[:30])])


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


def _extrapolate(x, y, state):
    """Tangent from the current margin with a regularized acceleration adjustment."""
    level, initial, loss = state
    margin = max(level - 80., 0.)
    recent = max(_rate(x, y, 20), 0.)
    long = max(_rate(x, y, 80), 0.)
    drift = np.clip((recent-long)/loss, -.5, .5)
    # Shrink the short-window rate change when little horizon remains.
    tangent = margin/loss
    return tangent/(1. + drift*tangent/(tangent+80.))


def _reference(frame, life):
    x, y, voltage = _history(frame, life+1)
    if x[-1] != life:
        raise ValueError("Reference lifetime must have a measured crossing")
    # Median filtering is restricted to the known support curve only.
    curve = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(y,(2,2),mode="edge"),5), axis=1)
    return x, np.minimum.accumulate(curve), voltage


def _align(reference, state, age):
    """Infer effective age by matching absolute and fractional capacity reserve."""
    x, curve, volts = reference
    level, initial, rate = state
    margin = max(level-80., 0.)
    scale = (curve[0]-80.)/max(initial-80., 1.)
    absolute, relative = np.interp(-80.-margin*np.array([1.,scale]), -curve, x)
    # Regularize the effective age towards actual cycle count early on.
    maturity = np.clip((initial-level)/max(initial-80., 1.), 0., 1.)
    age_weight = .5*(1.-maturity)**2
    effective = age_weight*age + (1.-age_weight)*(.5*(absolute+relative))
    return max(0., x[-1]-effective)


def predict(histories, support, queries):
    """Return RUL in cycles. Query records at and after the issue are excluded."""
    refs = [_reference(histories[c],life) for c,life in support.items()]
    output = []
    for cell, t in queries:
        if cell in support:
            raise ValueError("Support and query batteries must be disjoint")
        x, y, voltage = _history(histories[cell],t)
        state = _state(x,y)
        future = _extrapolate(x,y,state)
        if refs:
            distance = np.array([np.linalg.norm((r[2]-voltage)/[.05,.025]) for r in refs])
            weights = np.exp(-.5*distance**2)
            lengths = np.array([_align(r,state,x[-1]) for r in refs])
            # Downweight peers when voltage ranges do not match.
            trust = min(1., weights.sum())
            future = (1.-trust)*future + trust*(weights@lengths)/max(weights.sum(),1.e-12)
        output.append(max(0.,x[-1]+future-t))
    return np.asarray(output)
