"""Few-shot, protocol-aware alignment of discharge capacity trajectories.

A query can run faster or slower than a fully observed peer. Match recent
measurements to peer states on a grid of positive time-dilation factors.
A broad Gaussian prior in log time shrinks noisy early extrapolations.
All query features are computed from completed cycles before issue.
"""
import numpy as np


FIELDS = ["raw_cycle", "observed_soh_pct", "dc350", "v0", "qcv", "rest299", "dc280"]
LOG_SPEED = np.linspace(-1.0, 1.0, 81)
SPEED = np.exp(LOG_SPEED)


def _prefix(rows):
    # Skip the first formation records when comparing protocol signatures.
    a = rows[3:13]
    voltage = np.median(a[:, 5])
    deep = np.isfinite(a[:, 6]).mean() > .5
    ref = np.median(a[:, 1:5], axis=0)
    return voltage, deep, ref


def _reference(rows):
    top, deep, ref = _prefix(rows)
    # Full support is available. Smooth the reference in observation order.
    t = rows[:, 0]
    values = rows[:, 1:5]
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(values, ((3,3),(0,0)), mode="edge"), 7, axis=0), axis=-1)
    return top, deep, ref, t, smooth


def _match(rows, age, bank):
    top, deep, ref = _prefix(rows)
    # Protocol distances and a softer early charge signature.
    distance = np.array([((top-v)/.025)**2 + 25*(deep!=flag)
                         for v,flag,_,_,_,_ in bank])
    unfamiliar = distance.min()>4
    # Centered positions in the recent history. Medians damp diagnostic outliers.
    ends = np.array([len(rows)//2, len(rows)*3//4, len(rows)])
    current = np.median(rows[ends[:,None]-np.arange(1,8),:5],axis=1)
    tq = current[:, 0]
    q = current[:, 1:]
    predictions, scores = [], []
    for penalty, (_, _, anchor, t, smoothed, eol) in zip(distance,bank):
        times = tq[:,None] * SPEED
        p = np.stack([np.interp(times, t, col) for col in smoothed.T],axis=-1)
        # Balance relative and absolute loss, with increasing emphasis on
        # remaining capacity near end of life.
        progress = np.clip((ref[0]-q[:,0])/max(ref[0]-80.,1.),0,1)
        relative = (q[:,None,:]-ref)-(p-anchor)
        gap = relative[:,:,0]+progress[:,None]*(ref[0]-anchor[0])
        # Skip the initial capacity offset across different upper cutoffs.
        if unfamiliar:
            gap = relative[:,:,0]
        dc = relative[:,:,1]
        v = relative[:,:,2]
        cv = relative[:,:,3]
        scale = np.maximum(ref[0]-q[:,0],0)[:,None]
        cost = ((gap/(.35 + .05*scale))**2 +
                (dc/(.45 + .08*scale))**2 +
                (v/(.015 + .003*scale))**2 +
                (cv/(.25 + .04*scale))**2)
        weight = np.array([.2,.3,.5]) @ np.log1p(cost)
        signature = ((ref[2]-anchor[2])/.025)**2+((ref[3]-anchor[3])/.5)**2
        score = -1.5*weight-.5*(LOG_SPEED/.22)**2-.5*penalty-.5*np.log1p(signature)
        score = np.where((age-1)*SPEED < eol, score, -np.inf)
        scores.append(score)
        predictions.append(eol/SPEED-age)
    score = np.concatenate(scores)
    if not np.isfinite(score).any():
        return 0.
    prob = np.exp(score-score.max())
    return np.dot(prob, np.maximum(np.concatenate(predictions),0))/prob.sum()


def predict(histories, support, queries):
    """Return RUL for each (cell, age), trained on complete labeled peers."""
    queries = list(queries)
    cells = {key for key,_ in queries}
    if not support or cells.intersection(support):
        raise ValueError("Provide disjoint, nonempty support")
    arrays = {key: histories[key][FIELDS].to_numpy(float) for key in cells|set(support)}
    bank = [(*_reference(arrays[key]), eol) for key,eol in support.items()]
    result = []
    for cell, age in queries:
        x = arrays[cell]
        prefix = x[x[:,0] < age]
        result.append(_match(prefix, age, bank))
    return np.asarray(result)
