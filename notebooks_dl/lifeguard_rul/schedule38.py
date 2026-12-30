"""Transfer matched load sensitivities between periodic protocols inside each fold."""
import numpy as np
import pandas as pd
from . import signature38
from .local38 import OUT


def pulse_features(frame,age,period):
    x=frame.loc[(frame.index<age)&(frame.index>=12)]
    # Match low and high discharge loads by mean voltage, independent of phase offset.
    by_phase=x.groupby(x.index%period).median().sort_values('v_mean')
    early=x.loc[x.index<12+period*3]
    recent=x.iloc[-period*3:]
    drift=recent.groupby(recent.index%period).median()-early.groupby(early.index%period).median()
    return np.r_[by_phase.median(),by_phase.iloc[-1]-by_phase.iloc[0],
                 by_phase.iloc[-2:].mean()-by_phase.iloc[:2].mean(),drift.median(),
                 drift.loc[by_phase.index[-1]]-drift.loc[by_phase.index[0]]]


def shared(x,y,batch,q,tag):
    # Each protocol has its own intercept. Retain channels with consistent direction.
    valid=np.isfinite(x).all(axis=0)&np.isfinite(q)
    x=x[:,valid]
    q=q[valid]
    effects=[]
    for k in np.unique(batch):
        ix=batch==k
        mean=x[ix].mean(0)
        sd=x[ix].std(0).clip(1e-6)
        z=(x[ix]-mean)/sd
        life=y[ix]
        effects.append((life-life.mean())@z/(life.std()+1e-6)/len(life))
        if k==tag:
            prior=life.mean()
            spread=life.std()
            probe=np.clip((q-mean)/sd,-2,2)
    effects=np.stack(effects)
    conf=effects.prod(0).clip(0)**2
    top=np.argsort(conf)[-12:]
    value=probe*effects.mean(0)
    return prior+spread*np.average(value[top],weights=conf[top]+1e-9)


def run(frames=None):
    d=pd.read_csv(OUT/'refined.csv').query("dataset=='XJTU-multi'").copy()
    periods={'R3':6,'R2.5':5}
    g=d[d.batch.isin(periods)]
    if frames is None:
        frames=signature38.build(set(g.cell_id))
    d['shared']=d.bounded
    for t,b in g.groupby('cycle'):
        vectors={r.cell_id:pulse_features(frames[r.cell_id],t,periods[r.batch]) for r in b.itertuples()}
        for row in b.itertuples():
            train=b[b.fold!=row.fold]
            x=np.stack([vectors[k] for k in train.cell_id])
            estimate=shared(x,train.truth.to_numpy()+t,train.batch.to_numpy(),vectors[row.cell_id],row.batch)
            d.loc[row.Index,'shared']=max(0,row.bounded+.25*(estimate-t-row.bounded))
    d.to_csv(OUT/'schedule.csv',index=False)
    for m in ('baseline','bounded','shared'):
        e=abs(d[m]-d.truth)
        print(m,e.groupby(d.cell_id).mean().mean(),e.max(),e.groupby(d.batch).mean().round(2).to_dict())


if __name__=='__main__':
    run()
