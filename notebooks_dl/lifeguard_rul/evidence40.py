"""Matched-cell uncertainty for the recommended forecasts and nearest-history diagnostics."""
import pandas as pd
import numpy as np
from .transfer40 import OUT,ROOT
from .signature38 import build

KEY=['dataset','cell_id','cycle']


def benchmark():
    old=pd.read_csv(ROOT/'reports/lifeguard_validation38/local.csv')
    lag=pd.read_csv(OUT/'early.csv')
    multi=pd.read_csv(OUT/'dynamic.csv').rename(columns={'limited':'pred'})
    update=pd.concat([lag,multi[KEY+['pred']]],ignore_index=True)
    d=old[KEY+['baseline','truth','fold']].merge(update,on=KEY,validate='1:1')
    assert len(d)==len(old)==770
    d['batch']=d.cell_id.str.split('_').str[1]
    return d


def signature(q,t):
    prefix=q.loc[q.index<t]
    a=prefix.loc[prefix.index>=5].iloc[:18]
    b=prefix.tail(18)
    cols=['soh','cv_ah','cc_ah','v_mean','i_cv_360','ir_s','r4_slow']
    return np.r_[a[cols].median(),b[cols].median(),b[cols].median()-a[cols].median()]


def neighbors(d,frames):
    # All candidate histories and the feature normalization come from other folds.
    rows=[]
    for (age,batch),g in d.query("dataset=='XJTU-multi'").groupby(['cycle','batch']):
        signatures={k:signature(frames[k],age) for k in g.cell_id}
        for row in g.itertuples():
            bank=g[g.fold!=row.fold]
            x=np.stack([signatures[k] for k in bank.cell_id])
            q=signatures[row.cell_id]
            valid=np.isfinite(x).all(0)&np.isfinite(q)&(x.std(0)>1e-7)
            assert valid.sum()>=5
            z=(q[valid]-x[:,valid])/x[:,valid].std(0)
            distance=np.sqrt((z*z).mean(1))
            idx=int(distance.argmin())
            matched=bank.iloc[idx]
            assert matched.fold!=row.fold and matched.cell_id!=row.cell_id
            rows.append(dict(cell_id=row.cell_id,batch=batch,cycle=age,peer=matched.cell_id,
                             train=len(bank),distance=distance[idx],gap=abs(row.truth-matched.truth),
                             prediction_error=abs(row.pred-row.truth)))
    return pd.DataFrame(rows)


def run(frames=None):
    d=benchmark()
    if frames is None:
        frames=build(set(d.cell_id))
    near=neighbors(d,frames)
    near.to_csv(OUT/'neighbors.csv',index=False)
    print(near.groupby('batch').agg({'gap':['median','max'],'train':['min','max']}).round(2))
    rng=np.random.default_rng(42)
    results=[]
    for name,g in d.groupby('dataset'):
        e=(g.pred-g.truth).abs()
        old=(g.baseline-g.truth).abs()
        integer=(g.pred.round()-5).clip(lower=0)
        cells=pd.DataFrame(dict(old=old,err=e,hit=g.truth.between(integer,integer+10),
                               best=e<=10)).groupby(g.cell_id).mean()
        improvement=cells.old-cells.err
        boot=rng.choice(improvement.to_numpy(),size=(10000,len(cells))).mean(1)
        results.append(dict(task=name,cells=len(cells),before=cells.old.mean(),now=cells.err.mean(),
                            percent=100*improvement.mean()/cells.old.mean(),
                            improved=int((improvement>1e-8).sum()),worse=int((improvement< -1e-8).sum()),
                            gain_low=np.quantile(boot,.025),gain_high=np.quantile(boot,.975),
                            hit10=100*cells.hit.mean(),ceiling=100*cells.best.mean()))
    scores=pd.DataFrame(results)
    scores.to_csv(OUT/'evidence.csv',index=False)
    print(scores.round(3).to_string(index=False))


if __name__=='__main__':
    run()
