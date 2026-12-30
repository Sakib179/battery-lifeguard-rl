"""Predict held-out errors using training-only leave-one-out electrochemical residuals."""
import numpy as np
import pandas as pd
from . import influence40 as inf,signature38
from .transfer40 import OUT


def dynamics(frame,period,t):
    # Use identical phase composition at start and end to avoid load aliasing.
    x=frame.loc[frame.index<t,['soh','cv_ah','i_cv_360','cc_ah','r4_slow','ir_s','v_mean']]
    n=3*period
    early=x.loc[period*2:period*2+n-1]
    recent=x.iloc[-n:]
    mean=recent.mean()
    diff=mean-early.mean()
    return np.r_[mean,diff]


def delta(features,err,query):
    keep=np.isfinite(features).all(0)&np.isfinite(query)
    x=features[:,keep]
    q=query[keep]
    scale=np.maximum(1.e-7,x.std(axis=0))
    z=np.clip((x-x.mean(axis=0))/scale,-3,3)
    u=np.clip((q-x.mean(axis=0))/scale,-3,3)
    # Integrate ridge corrections over three shrinkage levels.
    k=z@z.T/len(u)
    weights=np.stack([np.linalg.solve(k+a*np.eye(len(k)),z@u/len(u)) for a in (.5,2.,8.)])
    return np.mean(weights@(err-err.mean()))


def run(frames=None):
    d=pd.read_csv(OUT/'influence.csv')
    periodic=d[d.batch.isin(['R3','R2.5'])]
    if frames is None:
        frames=signature38.build(set(periodic.cell_id))
    for (batch,t),g in periodic.groupby(['batch','cycle']):
        period={'R3':6,'R2.5':5}[batch]
        profile={c:inf.profiles(frames[c],batch,t) for c in g.cell_id}
        state={c:dynamics(frames[c],period,t) for c in g.cell_id}
        for fold,test in g.groupby('fold'):
            train=g[g.fold!=fold]
            x=np.stack([profile[c] for c in train.cell_id],axis=1)
            y=train.truth.to_numpy()+t
            z=np.stack([state[c] for c in train.cell_id])
            err=[]
            for j in range(len(y)):
                mask=np.arange(len(y))!=j
                err.append(y[j]-inf.predict(x[:,mask],y[mask],x[:,j]))
            for r in test.itertuples():
                d.loc[r.Index,'delta']=delta(z,np.array(err),state[r.cell_id])
                indices=[0,1,3,6]
                pooled=z[:,indices]
                deviation=(state[r.cell_id][indices]-pooled.mean(0))/pooled.std(0).clip(1.e-6)
                health=np.mean(np.clip(deviation,-2,2)*[1,-1,1,1])
                d.loc[r.Index,'reserve']=.01*(r.point+t)*np.tanh(health)
    assert d.loc[periodic.index,'delta'].notna().all()
    d=d.sort_values(['cell_id','cycle'])
    d['dynamic']=d.point+d.delta.fillna(0).groupby(d.cell_id).transform(lambda x:x.expanding().mean())
    d['constrained']=d.point+d.reserve.fillna(0)
    d['combined']=d.constrained+(d.corrected-d.point)
    d['partial_cap']=d.constrained+(d.corrected-d.point).clip(-3,3)
    # Half a six-cycle block limits how far both corrections can move the forecast.
    d['limited']=d.point+(d.combined-d.point).clip(-3,3)
    d.to_csv(OUT/'dynamic.csv',index=False)
    metrics=[]
    for m in ['point','corrected','jackknife','dynamic','constrained','combined','partial_cap','limited']:
        err=abs(d[m]-d.truth)
        metrics.append(dict(method=m,mae=err.groupby(d.cell_id).mean().mean(),maximum=err.max(),
                            r3=err[d.batch=='R3'].mean(),r25=err[d.batch=='R2.5'].mean(),
                            coverage=100*(abs(d[m].round()-d.truth)<=5).groupby(d.cell_id).mean().mean()))
        print(m,err.groupby(d.cell_id).mean().mean(),err.max(),err.groupby(d.batch).mean().round(2).to_dict())

    pd.DataFrame(metrics).to_csv(OUT/'dynamic_metrics.csv',index=False)


if __name__=='__main__':
    run()
