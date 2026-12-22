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


def _match(rows, age, bank, *, pair=False):
    top, deep, ref = _prefix(rows)
    # Protocol distances and a softer early charge signature.
    distance = np.array([((top-v)/.025)**2 + 25*(deep!=flag)
                         for v,flag,_,_,_,_ in bank])
    # If the upper cutoff has no support, allow all peers. A new
    # more aggressive protocol merits a conservative short-life prior.
    higher = not pair and top > max(v for v,*_ in bank)+.05
    if higher:
        distance[:] = 0
    minimum = min(b[-1] for b in bank)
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
        # Reduce the influence of capacity differences near the beginning
        # of a voltage window unrepresented by the support set.
        if higher:
            gap = relative[:,:,0] + progress[:,None]**2*(ref[0]-anchor[0])
        dc = relative[:,:,1]
        v = relative[:,:,2]
        cv = relative[:,:,3]
        scale = np.maximum(ref[0]-q[:,0],0)[:,None]
        # Voltage growth and mid-discharge fade can precede rapid loss.
        # Treat the capacity gap separately so an outlying voltage cannot
        # overwhelm the near-endpoint observation.
        sensor = ((dc/(.4 + .08*scale))**2 +
                  (v/(.007 + .001*scale))**2 +
                  (cv/(.2 + .04*scale))**2)
        gap_error = (gap/(.4 + .02*scale))**2
        if higher:
            gap_error *= .25
        weight = np.array([.1,.25,.65]) @ (np.log1p(sensor)+np.log1p(gap_error))
        signature = ((ref[2]-anchor[2])/.02)**2 + ((ref[3]-anchor[3])/.45)**2
        prior = np.log(eol/minimum) if higher else 0.
        score = (-2*weight-.5*((LOG_SPEED-prior)/.3)**2-.5*penalty
                 -np.log1p(signature if not higher else 0.))
        remaining = max(q[-1,0]-80,0)
        # The nearer the threshold, the more decisive the latest capacity.
        score -= 2*np.log1p((gap[-1]/(.25+.1*remaining))**2)
        score = np.where((age-1)*SPEED < eol, score, -np.inf)
        scores.append(score)
        predictions.append(eol/SPEED-age)
    score = np.concatenate(scores)
    if not np.isfinite(score).any():
        return (-np.inf,0.) if pair else 0.
    prob = np.exp(score-score.max())
    mean = np.dot(prob, np.maximum(np.concatenate(predictions),0))/prob.sum()
    if pair:
        return score.max()+np.log(prob.sum()), mean
    return mean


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


class SpeedBank:
    """Cache single-reference posteriors, without pooling any test batteries."""
    def __init__(self, histories):
        self.rows = {key:g[FIELDS].to_numpy(float) for key,g in histories.items()}
        self.refs = {}
        self.cache = {}

    def _pair(self, q, r):
        if (q,r) not in self.cache:
            cell, issue = q
            support, life = r
            if cell == support:
                raise ValueError('Query and reference overlap')
            if r not in self.refs:
                x = self.rows[support]
                self.refs[r] = (*_reference(x[x[:,0]<=life]),life)
            x = self.rows[cell]
            self.cache[q,r] = _match(x[x[:,0]<issue],issue,[self.refs[r]],pair=True)
        return self.cache[q,r]

    def predict(self, support, queries):
        post = np.array([[self._pair(q,r) for r in support.items()] for q in queries])
        scores = post[:,:,0]
        peak = scores.max(axis=1,keepdims=True)
        weights = np.exp(scores-np.where(np.isfinite(peak),peak,0.))
        return (weights*post[:,:,1]).sum(1)/np.maximum(weights.sum(1),1.e-15)
