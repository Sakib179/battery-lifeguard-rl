"""Transductive SDU experiment. Every deployed cell needs 49 completed cycles."""
import numpy as np
from . import phase33, alignment32


def centers(raw, history, support):
    """Calibrate relative log-life scores with reference cells and a fleet prior."""
    early = {c:f[f.raw_cycle < 50] for c,f in raw.items()}
    source = alignment32.Ensemble(early).predict({},[(c,50) for c in early])+50
    lives = dict(zip(early,source))
    regimes = {}
    for c in early:
        lo,hi,features = phase33.fingerprint(history[c][history[c].raw_cycle<50])
        regimes.setdefault((round(lo,1),round(hi,1)),{})[c]=features
    estimates = {}
    for (floor,ceiling),group in regimes.items():
        if ceiling>4.25:
            continue
        if floor<2.5:
            score = np.stack(list(group.values())) @ [.2,.05,-.05,0,.2,-.5]
        else:
            rows=[]
            for c in group:
                x=early[c][['rest299','dc390','qcv','tcv']]
                a=x.iloc[2:13].median()
                e=x.iloc[37:48].median()
                rows.append([a.rest299,e.dc390-a.dc390,e.qcv-a.qcv,e.tcv])
            contrasts=np.array(rows)-np.median(rows,axis=0)
            score=contrasts@[-.35/.003,.1/.5,-.25/.5,-.35/500]
            score-=.65*np.maximum(0,contrasts[:,3]/500-.25)
        prior=np.median([np.log(lives[c])-s for c,s in zip(group,score)])
        offsets=[np.log(support[c])-s for c,s in zip(group,score) if c in support]
        # Limit the effect of a single reference on the entire fleet.
        offset=prior+sum(np.clip(np.array(offsets)-prior,-.1,.1))/(1+len(offsets))
        for c,s in zip(group,score):
            estimates[c]=(np.exp(s+offset),len(offsets))
    return estimates


def update(rows, estimates):
    out=rows.guarded.copy()
    for c,g in rows.groupby('cell_id'):
        if c not in estimates:
            continue
        life,count=estimates[c]
        base=g.guarded.to_numpy()
        delta=np.maximum(0,life-g.cycle.to_numpy())-base
        trust=np.clip(base/100,0,1)
        if count:
            trust *= .5*np.exp(-.5*(delta/40)**2)
        out.loc[g.index]=base+trust*delta
    return out


def fallback(rows, estimates, windows, support):
    """Use fleet evidence for sparse coverage or strong disagreement."""
    estimates = estimates.copy()
    shallow = [life for k,(life,_) in estimates.items() if windows[k][0]>2.5]
    for c,(low,high) in windows.items():
        if c in estimates or not shallow:
            continue
        if any(np.max(abs(windows[k]-windows[c]))<.05 for k in support):
            continue
        count=sum(abs(windows[k][0]-low)<.05 for k in support)
        estimates[c]=(np.median(shallow)*2**(-(high-4.2)/.12),count)
    out=rows.guarded.copy()
    for c,g in rows.groupby('cell_id'):
        if c not in estimates:
            continue
        life,count=estimates[c]
        base=g.guarded.to_numpy()
        delta=np.maximum(0,life-g.cycle.to_numpy())-base
        # Confidence declines as a lone calibrated reference disagrees
        # with the source-normalized fleet by more than one prior scale.
        trust=np.clip(np.maximum(base,life-g.cycle.to_numpy())/80,0,1)
        if count:
            trust *= np.clip((abs(delta)-50)/50,0,1)/count
        out.loc[g.index]=base+trust*delta
    return out
