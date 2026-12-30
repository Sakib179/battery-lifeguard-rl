"""Exploratory transfer via chemistry matching and a posterior on lifetime scale."""
import numpy as np
import pandas as pd
from .transfer40 import OUT,read


def family(name):
    if name.startswith('SNL_'):
        return 'phosphate' if '_LFP_' in name else 'layered oxide'
    return 'within archive'


def infer(q,t,bank):
    # Compare normalized capacity loss at multiple past times, jointly
    # integrating over the reference cell and an unknown lifetime multiplier.
    y=pd.Series(q).rolling(7,min_periods=1).median().to_numpy()
    u=np.array([.25,.5,.75,1.])
    idx=np.maximum(19,((t[:,None]-1)*u).astype(int)-1)
    obs=(y[19]-y[idx])/max(.02,y[19]-.8)
    lives=np.array([len(x) for x in bank])
    prior=np.median(lives)
    sigma=np.clip(np.std(np.log(lives))+.15,.15,.65)
    candidates=prior*np.exp(np.linspace(-1.8,1.8,401))
    logp=-.5*(np.log(candidates/prior)/sigma)**2
    loss=[]
    for ref in bank:
        v=pd.Series(ref).rolling(7,min_periods=1).median().to_numpy()
        curve=(v[19]-v)/max(.02,v[19]-.8)
        phases=19+(idx[:,None,:]-19)*(len(v)-20)/np.maximum(1,candidates[None,:,None]-20)
        expected=np.interp(phases,np.arange(len(v)),curve)
        delta=(obs[:,None,:]-expected)/.05
        loss.append(np.sum(np.log1p(delta**2/3)*np.array([.3,.6,1,2]),axis=2))
    mass=logp+np.logaddexp.reduce(-np.stack(loss),axis=0)
    mass[candidates[None,:]<=t[:,None]]=-np.inf
    cdf=np.exp(mass-mass.max(axis=1,keepdims=True)).cumsum(axis=1)
    return candidates[(cdf<.5*cdf[:,[-1]]).sum(1)]-t


def run(cache=None):
    d=pd.read_csv(OUT/'transfer.csv')
    for ds,g in d.groupby('dataset'):
        cells=read(ds,[]) if cache is None else cache[ds]
        ids=g.refs.iloc[0].split('|')
        assert set(ids).isdisjoint(g.cell_id)
        for key,rows in g.groupby('cell_id'):
            bank=[cells[k] for k in ids if family(key)==family(k)]
            t=rows.cycle.to_numpy()
            pred=infer(cells[key],t,bank)
            np.testing.assert_allclose(pred[0],infer(cells[key][:49],t[:1],bank)[0])
            d.loc[rows.index,'matched']=pred
    assert np.isfinite(d.matched).all()
    d.to_csv(OUT/'matched.csv',index=False)
    for name,g in d.groupby('dataset'):
        e=abs(g.truth-g.matched)
        print(name,e.groupby(g.cell_id).mean().mean(),e.max(),e[g.cycle==50].mean())


if __name__=='__main__':
    run()
