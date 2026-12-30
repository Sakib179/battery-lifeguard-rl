"""Nested case-deletion sensitivity of the periodic protocol lifetime estimates."""
import numpy as np
import pandas as pd
from . import r3_29,r25_29,signature38
from .transfer40 import OUT, ROOT


def profiles(frame,tag,t):
    rows=frame.loc[frame.index<t].to_dict('index')
    for r in rows.values():
        for k,n in [('charge27',8),('discharge27',4)]:
            r[k]=[r[k+str(i)] for i in range(n)]
    if tag=='R3':
        return r3_29._signatures(rows,t)
    return r25_29._profile({'cycles':rows})


def predict(x,y,q):
    from .multi29 import _heads
    is_three=len(x)==8
    estimates=[]
    for a,b in zip(x,q):
        keep=np.isfinite(a).all(axis=1)
        if keep.sum()<4 or not np.isfinite(b).all():
            continue
        if is_three:
            estimates.append(r3_29._lifetime(a[keep],b,y[keep]))
        else:
            estimates.append(_heads(np.vstack([a[keep],b]),y[keep],'direct'))
    return np.median(estimates) if is_three else np.mean(estimates)


def delete(x,y,q):
    full=predict(x,y,q)
    estimates=[]
    err=[]
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        a=x[:,keep]
        estimates.append(predict(a,y[keep],q))
        err.append(y[i]-predict(a,y[keep],x[:,i]))
    estimates=np.asarray(estimates)
    residuals=np.asarray(err)
    # Robust jackknife pseudo-values give a bias correction. The correction
    # is damped for highly influential references in these tiny folds.
    uncertainty=np.std(estimates)*np.sqrt(len(y)-1)
    scale=np.median(abs(residuals))
    trust=scale**2/(scale**2+uncertainty**2+1.e-8)
    correction=np.clip((len(y)-1)*(full-estimates.mean()),-scale,scale)
    return full,uncertainty,full+trust*correction,np.median(estimates+residuals)


def run(frames=None):
    reports=ROOT/'reports'
    x=pd.read_csv(reports/'lifeguard_validation39/points.csv').query("dataset=='XJTU-multi'")
    d=x.merge(pd.read_csv(reports/'lifeguard_validation38/multi_candidate.csv')[
        ['cell_id','cycle','truth','batch','fold','forecast']],on=['cell_id','cycle','truth'],validate='1:1')
    subset=d[d.batch.isin(['R3','R2.5'])]
    if frames is None:
        frames=signature38.build(set(subset.cell_id))
    d['corrected']=d.point
    d['jackknife']=d.point
    for (tag,t),g in subset.groupby(['batch','cycle']):
        bank={c:profiles(frames[c],tag,t) for c in g.cell_id}
        for row in g.itertuples():
            train=g[g.fold!=row.fold]
            assert row.cell_id not in set(train.cell_id)
            full,sd,adj,med=delete(np.stack([bank[c] for c in train.cell_id],axis=1),
                                  train.truth.to_numpy()+t,bank[row.cell_id])
            d.loc[row.Index,['raw','sd','n_train','adj','med']]=[full-t,sd,len(train),adj-full,med-full]
    for c,g in subset.groupby('cell_id'):
        idx=g.sort_values('cycle').index
        for new,offset in [('corrected','adj'),('jackknife','med')]:
            d.loc[idx,new]+=d.loc[idx,offset].expanding().mean()
    assert len(d)==136 and np.isfinite(d.loc[subset.index,['sd','raw','adj','med']]).all().all()
    d.to_csv(OUT/'influence.csv',index=False)
    for m in ['point','corrected','jackknife']:
        e=abs(d[m]-d.truth)
        print(m,e.groupby(d.cell_id).mean().mean(),e.max(),e.groupby(d.batch).mean().round(2).to_dict())
    print(d.loc[subset.index].groupby('batch').agg({'sd':['mean','max'],'n_train':['min','max']}))


if __name__=='__main__':
    run()
