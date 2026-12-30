"""Train on time-dilated reference curves. Test features use completed cycles only."""
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from . import transfer38 as tr, hust38
from .local38 import OUT


def vectors(series,ages):
    history=series.rolling(7,min_periods=1).median()
    def level(times):
        return history.reindex(np.maximum(1,times.astype(int)),method='ffill').to_numpy()
    ends=ages-1
    now=level(ends)
    base=level(np.full_like(ends,20))
    columns=[now,base,base-now,(now-80)/np.maximum(1,base-80)]
    for f in [.25,.5,.75,.9]:
        before=level(ends*f)
        columns.extend([before-now,(before-now)/np.maximum(1,base-80)])
    return np.column_stack(columns)


def fit(refs):
    ages=[]; targets=[]
    for s in refs:
        t=np.arange(50,s.index.max(),3)
        ages.append(vectors(s,t))
        targets.extend(t/s.index.max())
    reg=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,max_features=.7,random_state=38,n_jobs=1)
    return reg.fit(np.vstack(ages),targets)


def predict(s,t,refs,reg):
    v=vectors(s,t)
    phase=reg.predict(v)
    life=np.array([r.index.max() for r in refs])
    mean=life.mean()
    # Account for larger fractional-life uncertainty early and across dissimilar cells.
    cv=max(.08,life.std()/mean)
    alpha=(cv*phase)**2/((cv*phase)**2+.055**2)
    aligned=t/np.maximum(.05,phase)
    eol=mean+alpha*(np.clip(aligned,.45*mean,1.8*mean)-mean)
    return np.maximum(0,np.maximum(t,eol)-t)


def run(data=None,cells=None):
    raw=pd.read_csv(tr.SOURCE/'predictions.csv')
    splits=pd.read_csv(tr.SOURCE/'splits.csv')
    test=raw[raw.dataset.isin(tr.COHORTS)]
    names=set(test.cell_id)|set(splits[splits.dataset.isin(tr.COHORTS)].reference)
    if data is None:
        data=pd.concat(tr.load(names))
    history={c:g.set_index('raw_cycle').observed_soh_pct.sort_index() for c,g in data.groupby('cell_id')}
    if cells is None:
        cells,_=hust38.extract()
    history.update({k:pd.Series(v*100,index=np.arange(1,len(v)+1)) for k,v in cells.items()})
    hust=pd.read_csv(OUT/'hust.csv')
    keys=['dataset','cell_id','cycle','truth']
    d=pd.concat([test[keys],hust[keys]],ignore_index=True)
    for ds,g in d.groupby('dataset'):
        ids=list(cells)[:3] if ds=='HUST' else list(splits.loc[splits.dataset==ds,'reference'])
        assert len(ids)==3 and set(ids).isdisjoint(g.cell_id)
        refs=[history[k] for k in ids]
        reg=fit(refs)
        for key,q in g.groupby('cell_id'):
            s=history[key]
            t=q.cycle.to_numpy()
            result=predict(s,t,refs,reg)
            np.testing.assert_allclose(result[0],predict(s.loc[:t[0]-1],t[:1],refs,reg)[0])
            d.loc[q.index,'dilation']=result
    assert d.dilation.notna().all()
    d.to_csv(OUT/'dilation.csv',index=False)
    scored=d[~d.cell_id.isin(hust[hust.role=='calibration'].cell_id)]
    for name,g in scored.groupby('dataset'):
        e=abs(g.truth-g.dilation)
        print(name,e.groupby(g.cell_id).mean().mean(),e[g.cycle==50].mean(),e[g.truth<=50].mean())


if __name__=='__main__':
    run()
