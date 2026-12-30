"""MICH supplementary transfer experiment with 19 additional completed lifetimes."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .interval39 import OUT,OLD,KEY
from .transfer38 import load,SOURCE


def features(data,t):
    cols=['qc','qcv','tcc','tcv','v30','v120','i120','i360','rest120',
          'observed_soh_pct','dc380','dc360','dc340','dc320','dc310']
    x=data.set_index('raw_cycle')[cols].sort_index().loc[:t-1]
    assert x.index.max()<t
    last=x.tail(10).median()
    first=x.iloc[:10].median()
    return np.r_[first,last,last-first,last-x.iloc[-40:-30].median()]


def run(data=None):
    old=pd.read_csv(SOURCE/'predictions.csv').query("dataset=='MICH'")
    d=pd.read_csv(OLD/'warp.csv').query("dataset=='MICH'").merge(old[KEY+['Proposed']],on=KEY,validate='1:1')
    ids=np.random.default_rng(39).permutation(sorted(d.cell_id.unique()))
    assert len(ids)==37
    if data is None:
        data=pd.concat(load(set(ids)))
    bank=dict(list(data.groupby('cell_id')))
    signal=np.stack([features(bank[r.cell_id],r.cycle) for r in d.itertuples()])
    # Preserve the first 18 queries. Add two complementary rotations, so each
    # of the original 37 queries is evaluated once with exactly 19 local labels.
    parts=[]
    for fold,(support,test) in enumerate([(ids[:19],ids[19:]),(ids[10:29],ids[:10]),
                                          (np.r_[ids[:1],ids[19:]],ids[10:19])]):
        assert len(support)==19 and set(test).isdisjoint(support)
        train=d.cell_id.isin(support).to_numpy()
        held=d.cell_id.isin(test).to_numpy()
        age=d.cycle.to_numpy()
        y=d.truth.to_numpy()[train]
        x=np.c_[signal,age,d.dilation,d.warp,d.Proposed]
        x=x[:,np.isfinite(x[train]).all(0)]
        x=StandardScaler().fit(x[train]).transform(x)
        x=np.clip(np.nan_to_num(x),-4,4)
        predictions=[]
        for offset in [0*age,-age,d.dilation.to_numpy()]:
            for reg in [ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,max_features=.5,
                           random_state=39,n_jobs=1),Ridge(alpha=100)]:
                reg.fit(x[train],y-offset[train])
                predictions.append(reg.predict(x[held])+offset[held])
        out=d.loc[held].copy()
        out['pred']=np.maximum(0,np.median(predictions,axis=0))
        parts.append(out.assign(rotation=fold))
    out=pd.concat(parts,ignore_index=True)
    assert not out.duplicated(KEY).any() and len(out)==len(d)==1082
    assert set(out.cell_id)==set(ids)
    out.to_csv(OUT/'mich.csv',index=False)
    for col in ['Proposed','dilation','pred']:
        e=abs(out[col]-out.truth)
        print(col,e.groupby(out.cell_id).mean().mean(),e.max(),e[out.cycle==50].mean())


if __name__=='__main__':
    run()
