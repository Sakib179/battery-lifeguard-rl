"""Exploratory grouped jackknife on the SDU formation measurements."""
import numpy as np
import pandas as pd
from . import benchmark33 as b, phase33

OUT = b.OUT.parent/'lifeguard_sdu_posterior_results'


def correction(h, refs, queries, prior, phase, fallback, groups=3):
    estimates = []
    for j in range(groups):
        def reduced(rows):
            return phase33.fingerprint(rows[(rows.raw_cycle-3)%groups != j])
        estimates.append(phase33.forecast(h,refs,queries,prior,
                                         unsupported=fallback,signature=reduced))
    bias = (groups-1)*(phase-np.mean(estimates,axis=0))
    variance = (groups-1)*np.var(estimates,axis=0)
    return np.clip(bias*400/(400+variance),-20,20)


def run(sensors=None, features=None):
    sensors = b.sensors33.build() if sensors is None else sensors
    m = pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU'")
    features = b.load_external(m) if features is None else features
    raw = dict(list(features.query("dataset=='SDU'").groupby('cell_id')))
    h = dict(list(sensors.query("dataset=='SDU'").groupby('cell_id')))
    refs = m.query("role=='support'").set_index('cell_id').eol.to_dict()
    q = pd.read_csv(OUT/'formation_predictions.csv')
    def fallback(request):
        return b.alignment32.Ensemble(raw).predict({},request)
    def update(history,part,n):
        return correction(history,refs,list(zip(part.cell_id,part.cycle)),
                          part.shrink.to_numpy(),part.phase.to_numpy(),fallback,n)
    for n in [3,5,15]:
        q[f'jack{n}'] = (q.decay+update(h,q,n)).clip(lower=0)
    for age,part in q.groupby('cycle'):
        short = {c:h[c][h[c].raw_cycle<age] for c in part.cell_id}
        short.update({k:h[k] for k in refs})
        np.testing.assert_allclose((part.decay+update(short,part,3)).clip(lower=0),
                                   part.jack3,atol=1e-7,rtol=0)
    metrics,cells = b.score(q[q.truth>0],['decay','jack3','jack5','jack15'])
    lifetimes = m.dropna(subset=['eol']).set_index('cell_id').eol.to_dict()
    results=[]
    for row in pd.read_csv(b.OUT/'rotations.csv').query("dataset=='SDU'").itertuples():
        support={k:lifetimes[k] for k in row.support.split('|')}
        queries=[(k,t) for k,l in lifetimes.items() if k not in support for t in range(50,int(l),10)]
        net=b.transfernn33.fit(raw,support)
        _,_,base,phase=b.forecast('SDU',net,raw,h,queries).T
        change=correction(h,support,queries,base,phase,fallback)
        y=np.array([lifetimes[k]-t for k,t in queries])
        def mae(pred):
            return pd.Series(abs(y-pred)).groupby([k for k,t in queries]).mean().mean()
        np.testing.assert_allclose(mae(phase),row.phase,atol=1e-6)
        pred=(phase+change).clip(0)
        results.append(dict(support=row.support,phase=row.phase,adjusted=mae(pred),
                            maximum=abs(y-pred).max()))
    rotations=pd.DataFrame(results)
    for name,d in [('metrics',metrics),('cells',cells),('predictions',q),('rotations',rotations)]:
        d.to_csv(OUT/f'jackknife_{name}.csv',index=False)
    print(rotations.mean(numeric_only=True))
    print(metrics.query("window=='rolling'")[['model','mae','maximum']])


if __name__=='__main__':
    run()
