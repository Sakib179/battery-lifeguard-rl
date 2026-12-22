"""Repeated initialization audit for the SDU potential branch."""
import numpy as np
import pandas as pd
from . import voltage36 as v
from .jackknife34 import OUT


def run(data=None):
    features,train,compatible=v.extract() if data is None else data
    x={k:f.copy() for k,f in features.items()}
    for f in x.values():
        f[::2]=0
    forecasts=[]
    for seed in range(36,46):
        pred=v.evaluate((x,train,compatible),seed)
        if not forecasts:
            q=pred[['dataset','cell_id','cycle','truth','late_gate']].copy()
            old=pd.read_csv(OUT/'voltage_predictions.csv')
            np.testing.assert_allclose(pred.weighted,old.potential,atol=1e-5,rtol=0)
        name=f'seed{seed}'
        forecasts.append(name)
        q[name]=pred.weighted
    q['seed_mean']=q[forecasts].mean(axis=1)
    q['seed_sd']=q[forecasts].std(axis=1)
    valid=q[q.truth>0]
    assert len(valid)==796
    metrics,cells=v.b.score(valid,['late_gate',*forecasts,'seed_mean'])
    for name,d in [('metrics',metrics),('predictions',q),('cells',cells)]:
        d.to_csv(OUT/f'stability_{name}.csv',index=False)
    print(metrics.query("window=='rolling'")[['model','mae','maximum']].round(3))


if __name__=='__main__':
    run()
