"""Cross-battery attention for a late discharge update, without past SOH labels.

Memory values are held-in residual capacities after crossing a voltage threshold.
The signal path reads only elapsed time, current and voltage up to that crossing.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax


def _context(x, y, query, features, size=128):
    """Retrieve similar training curves, then fit a local slope per query."""
    scale = x[:, features].std(0).clip(1.e-5)
    bank = x[:, features] / scale
    tree = cKDTree(bank)
    dist, idx = tree.query(query[:, features] / scale, k=min(size, len(bank)), workers=1)
    weight = softmax(-3 * (dist / dist[:, -1:].clip(1.e-6))**2, axis=1)
    # Center the key and residual with the same attention, then extrapolate
    # to the query position. This avoids a biased local mean at the boundaries.
    dx = (x[idx][:,:,features] - query[:,None,features]) / scale
    center = np.einsum("bn,bnd->bd", weight, dx)
    dy = y[idx]
    level = np.sum(weight*dy, axis=1)
    centered = dx - center[:,None,:]
    weighted = weight[:,:,None] * centered
    gram = weighted.transpose(0,2,1) @ centered
    rhs = weighted.transpose(0,2,1) @ (dy - level[:,None])[:,:,None]
    beta = np.linalg.solve(gram + 1.e-4*np.eye(len(features)), rhs)
    return level - np.sum(center*beta[:,:,0], axis=1)


def predict(frame, level=280):
    """First crossing of level / 100 V or earlier sensor fault, whichever comes first."""
    cap = frame[f"dc{level}"].to_numpy()
    ok = np.isfinite(cap)
    # Independent views of differential capacity and local curve shape.
    widths = [4, 8, 12, 16, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    spans = [cap-frame[f"dc{level+k}"].to_numpy() for k in widths]
    x = np.column_stack([*spans, cap])
    y = frame.observed_soh_pct.to_numpy() - cap
    folds = frame.fold.to_numpy()
    result = np.full(len(frame), np.nan)
    heads = [[1,3,5,6], [0,2,4,6,8,10,13], [2,4,5,6,7,8,9,10,11,12,13]]
    for fold in np.unique(folds):
        train = (folds != fold) & ok
        test = (folds == fold) & ok
        for idx in np.array_split(np.flatnonzero(test), max(1,test.sum()//256)):
            updates = [_context(x[train],y[train],x[idx],h) for h in heads]
            result[idx] = cap[idx] + np.maximum(np.mean(updates,axis=0),0.)
    # A voltage excursion invalidates extrapolation. Report capacity already
    # delivered at the first alarm, a lower bound, separately in the export.
    result[~ok] = frame.alarm_pp.to_numpy()[~ok]
    if not np.isfinite(result).all():
        raise ValueError("Missing both a valid voltage crossing and a sensor alarm")
    return result
