"""Rank early-life signals by stability across auxiliary SDU protocols."""
import numpy as np
import pandas as pd
from . import benchmark33 as b
from .jackknife34 import OUT


def signals(g):
    x = g[g.raw_cycle.between(3,49)].drop(columns=['cell_id','dataset']).select_dtypes('number')
    return pd.concat([x.median().add_prefix('mean_'),
                      (x.tail(15).median()-x.head(15).median()).add_prefix('change_')])


def run(sensors=None,aux=None):
    if sensors is None:
        sensors=b.sensors33.build()
    if aux is None:
        aux=b.sensors33.build(True)
    m=pd.read_csv(b.OUT/'manifest.csv')
    assert not set(aux.cell_id).intersection(m.cell_id)
    q=pd.read_csv(OUT/'gate_predictions.csv')
    ranks=[]
    for _,group in aux[aux.dataset.str.startswith('SDU_0.5')].groupby('dataset'):
        parts=[f for _,f in group.groupby('cell_id') if f.soh.iloc[-1]<=80.000001]
        features=pd.DataFrame([signals(f) for f in parts])
        target=np.log([f.raw_cycle.iloc[-1] for f in parts])
        ranks.append(features.loc[:,features.nunique()>1].corrwith(pd.Series(target)))
    correlations=pd.DataFrame(ranks)
    rank=correlations.mean().abs()-correlations.std()
    sdu=sensors.query("dataset=='SDU' and raw_cycle<50")
    x=pd.DataFrame({c:signals(f) for c,f in sdu.groupby('cell_id')}).T
    eligible=(x.mean_floor>2.5)&(x.mean_ceiling<4.25)
    refs=m.query("dataset=='SDU' and role=='support'").set_index('cell_id').eol
    refs=refs[eligible.loc[refs.index]]
    assert len(refs)==2
    names=['late_gate']
    for count in (3,5,10,20):
        cols=rank.nlargest(count).index
        a,z=x.loc[refs.index,cols].to_numpy()
        ratio=(x[cols]-a)/np.where(z==a,np.nan,z-a)
        life=refs.iloc[0]+np.diff(refs)[0]*ratio.median(axis=1)
        gap=(q.cell_id.map(life.where(eligible))-q.cycle-q.late_gate).fillna(0)
        for scale in (20,40):
            name=f'signals_{count}_scale_{scale}'
            q[name]=q.late_gate+.5*gap*np.exp(-.5*(gap/scale)**2)*np.minimum(1,q.late_gate/80)
            names.append(name)
    valid=q[q.truth>0]
    assert len(valid)==796
    scores,_=b.score(valid,names)
    scores.to_csv(OUT/'contrast_metrics.csv',index=False)
    err=(valid.late_gate-valid.truth).groupby(valid.cell_id)
    audit=err.agg(['first','mean','min','max'])
    audit.to_csv(OUT/'initial_bias.csv')
    print('Initial vs average signed error correlation',audit['first'].corr(audit['mean']))
    print(scores.query("window=='rolling'")[['model','mae','maximum']])


if __name__=='__main__':
    run()
