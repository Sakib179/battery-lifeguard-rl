"""Assess a temporal support-attention update on SDU after Notebook 33."""
import numpy as np
import pandas as pd
from . import benchmark33 as b


def tokens(g, times):
    """Completed-cycle medians at four lags, value and change since formation."""
    g = g.sort_values('raw_cycle')
    x = g.raw_cycle.to_numpy()
    y = g.soh.to_numpy()
    ends = np.searchsorted(x, times[:, None] - np.array([30, 20, 10, 0]))
    if ends.min() < 9:
        raise ValueError('Insufficient history')
    level = np.median(y[ends[:, :, None] - np.arange(1,10)], axis=2)
    return np.column_stack([level, level - np.median(y[:12])])


def refine(histories, refs, queries, base):
    """Use smooth attention over matched support ages with a Gaussian life prior."""
    bank = {}
    for c, life in refs.items():
        t = np.arange(40, life + 1)
        bank[c] = (t, tokens(histories[c], t))
    output = np.array(base, float)
    ids, ages = map(np.asarray, zip(*queries))
    if set(ids) & refs.keys():
        raise ValueError('Support overlap')
    for c in np.unique(ids):
        idx = np.flatnonzero(ids == c)
        g = histories[c]
        t = ages[idx]
        u = tokens(g, t)
        scores, values = [], []
        for k, (s, v) in bank.items():
            # Compare protocol windows using the first 12 completed cycles.
            if any(abs(g[f].iloc[:12].median()-histories[k][f].iloc[:12].median()) > .05
                   for f in ('floor','ceiling')):
                continue
            distance = u[:,None,:] - v
            level = np.mean(distance[:,:,:4]**2, axis=2)
            drift = np.mean(distance[:,:,4:]**2, axis=2)
            ratio = ((t[:,None]-5)/(s-5))
            remaining = (refs[k]-s+5)*ratio-5
            delta = remaining-output[idx,None]
            spread = np.minimum(20., .25*output[idx,None]+5)
            reserve = np.clip((u[:, :4].mean(1,keepdims=True)-80.)/20.,0.,1.)
            cost = np.log1p((level+reserve*drift)/.5) + .5*(delta/spread)**2
            scores.append(-cost)
            values.append(delta)
        if scores:
            logits = np.column_stack(scores)
            probs = np.exp(logits-logits.max(1,keepdims=True))
            update = (probs*np.column_stack(values)).sum(1)/probs.sum(1)
            coverage = np.exp(logits.max(1))
            trust = (1-reserve.ravel()*(1-coverage)) * np.minimum(1., (t-50.)/100.)
            output[idx] += trust * update
    return output.clip(0)


def run(sensors=None):
    if sensors is None:
        sensors = b.sensors33.build()
    h = dict(list(sensors[sensors.dataset=='SDU'].groupby('cell_id')))
    m = pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU' and role=='support'")
    refs = m.set_index('cell_id').eol.to_dict()
    q = pd.read_csv(b.OUT/'external_forecasts.csv').query("dataset=='SDU'").reset_index(drop=True)
    q['posterior'] = refine(h, refs, list(zip(q.cell_id,q.cycle)), q.phase)
    for t, part in q.groupby('cycle'):
        prefix = {**{k:h[k] for k in refs}, **{c:h[c][h[c].raw_cycle<t] for c in part.cell_id}}
        replay = refine(prefix,refs,list(zip(part.cell_id,part.cycle)),part.phase)
        np.testing.assert_allclose(replay,part.posterior,rtol=0,atol=1e-8)
    scored = q[q.truth>0]
    assert len(scored)==796
    metrics, cells = b.score(scored,['phase','posterior'])
    dest = b.OUT.parent/'lifeguard_sdu_posterior_results'
    dest.mkdir(exist_ok=True)
    for name, frame in [('metrics',metrics),('per_cell',cells),('predictions',q)]:
        frame.to_csv(dest/f'{name}.csv',index=False)
    return metrics[['window','model','mae','maximum']]


if __name__=='__main__':
    print(run())
