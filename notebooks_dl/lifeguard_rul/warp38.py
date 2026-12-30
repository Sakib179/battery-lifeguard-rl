"""Train a lifetime regressor on synthetic variation of three measured curves."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from . import dilation38 as dl
from .local38 import OUT


def matrix(q,t):
    lag=t-1
    y=pd.Series(q).rolling(9,min_periods=1).median().to_numpy()
    level=y[lag-1]
    start=y[19]
    feats=[t,level,level-start,(level-80)/(start-80)]
    for f in [.15,.3,.5,.75,.9]:
        i=(lag*f).astype(int)
        delta=y[i-1]-level
        feats.extend([delta,delta/(lag-i),delta/(start-80)])
    return np.column_stack(feats)


def train(curves):
    rng=np.random.default_rng(38)
    xs=[]; ys=[]
    for q in curves:
        for _ in range(64):
            n=int(len(q)*np.clip(rng.normal(1,.2),.5,1.6))
            u=np.arange(1,n+1)/n
            warp=u+rng.normal(0,.08)*u*(1-u)
            level=np.interp(warp*len(q),np.arange(1,len(q)+1),q)
            level+=rng.normal(0,.4)*(1-u)+rng.normal(0,.06,n)
            t=np.arange(50,n,8)
            xs.append(matrix(level,t))
            ys.append(n-t)
    return ExtraTreesRegressor(n_estimators=48,max_features=.8,min_samples_leaf=6,
            n_jobs=1,random_state=38).fit(np.vstack(xs),np.concatenate(ys))


def run(data=None,cells=None):
    tr=dl.tr
    splits=pd.read_csv(tr.SOURCE/'splits.csv')
    d=pd.read_csv(OUT/'dilation.csv')
    names=set(d[d.dataset!='HUST'].cell_id)|set(splits[splits.dataset.isin(tr.COHORTS)].reference)
    if data is None:
        data=pd.concat(tr.load(names))
    histories={}
    for c,g in data.groupby('cell_id'):
        y=g.set_index('raw_cycle').observed_soh_pct.sort_index()
        histories[c]=y.reindex(range(1,int(y.index.max())+1)).ffill().to_numpy()
    if cells is None:
        cells,_=dl.hust38.extract()
    histories.update({k:q*100 for k,q in cells.items()})
    for name,g in d.groupby('dataset'):
        refs=list(cells)[:3] if name=='HUST' else splits[splits.dataset==name].reference.tolist()
        assert len(refs)==3 and set(refs).isdisjoint(g.cell_id)
        model=train([histories[r] for r in refs])
        for cell,s in g.groupby('cell_id'):
            t=s.cycle.to_numpy()
            x=matrix(histories[cell],t)
            np.testing.assert_allclose(x[0],matrix(histories[cell][:49],np.array([50]))[0])
            d.loc[s.index,'warp']=model.predict(x)
    assert np.isfinite(d.warp).all()
    d.to_csv(OUT/'warp.csv',index=False)
    for name,g in d[~d.cell_id.isin(list(cells)[:22])].groupby('dataset'):
        e=abs(g.truth-g.warp)
        print(name,e.groupby(g.cell_id).mean().mean(),e[g.cycle==50].mean(),e[g.truth<=50].mean())


if __name__=='__main__':
    run()
