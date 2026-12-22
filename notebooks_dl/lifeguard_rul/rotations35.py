"""Refit the entire SDU stack on the original and alternate reference trios."""
import numpy as np
import pandas as pd
from . import benchmark33 as b, formation34, posterior34, jackknife34, anchor35, fleet35

OUT = jackknife34.OUT


def run(features=None,sensors=None,aux=None):
    manifest = pd.read_csv(b.OUT/'manifest.csv')
    m = manifest.query("dataset=='SDU'")
    if features is None:
        features = b.load_external(m)
    if sensors is None:
        sensors = b.sensors33.build()
    if aux is None:
        aux = b.sensors33.build(True)
    assert not set(aux.cell_id).intersection(manifest.cell_id)
    models = {d:formation34.fit(aux,deep=d) for d in (False,True)}
    raw = dict(list(features.query("dataset=='SDU'").groupby('cell_id')))
    h = dict(list(sensors.query("dataset=='SDU'").groupby('cell_id')))
    engine = b.alignment32.Ensemble(raw)
    life = m.dropna(subset=['eol']).set_index('cell_id').eol.to_dict()
    first = m.query("role=='support'").cell_id.tolist()
    trials = pd.read_csv(b.OUT/'rotations.csv').query("dataset=='SDU'")
    source = dict(zip(life,engine.predict({},[(k,50) for k in life])))
    windows = {c:f[f.raw_cycle<50][["floor","ceiling"]].median().to_numpy() for c,f in h.items()}
    records = []
    for index,keys in enumerate([first]+[s.split('|') for s in trials.support]):
        refs={k:life[k] for k in keys}
        pairs=[(k,t) for k,l in life.items() if k not in refs for t in range(50,int(l),10)]
        q=pd.DataFrame(pairs,columns=['cell_id','cycle'])
        net=b.transfernn33.fit({k:raw[k] for k in keys},refs)
        _,_,base,phase=b.forecast('SDU',net,raw,h,pairs).T
        q['phase']=phase
        q['posterior']=posterior34.refine(h,refs,pairs,phase)
        matched=formation34.predict(models,h,refs,q)
        decay=q.posterior+(matched-q.posterior)*50/q.cycle
        change=jackknife34.correction(h,refs,pairs,base,phase,lambda r:engine.predict({},r))
        q['jack3']=(decay+change).clip(lower=0)
        q['blend']=anchor35.fuse(q,source)
        q['persistent']=anchor35.fuse(q,source,1.)
        # Do not extrapolate from higher to lower upper voltage.
        unsupported = {c for c,(low,high) in windows.items() if not any(
            abs(windows[k][0]-low)<.1 and windows[k][1]<=high+.05 for k in refs)}
        q["guarded"]=q.blend
        mask=q.cell_id.isin(unsupported)
        if mask.any():
            q.loc[mask,"guarded"]=engine.predict({},[p for p in pairs if p[0] in unsupported])
        estimates = fleet35.centers(raw,h,refs)
        q['fleet']=fleet35.update(q[['cell_id','cycle','guarded']],estimates)
        if index==0:
            short = fleet35.centers({c:f[f.raw_cycle<50] for c,f in raw.items()},
                                     {c:f[f.raw_cycle<50] for c,f in h.items()},refs)
            assert estimates==short
        q['fallback']=fleet35.fallback(q[['cell_id','cycle','guarded']], estimates, windows, refs)
        q['truth']=q.cell_id.map(life)-q.cycle
        if index==0:
            saved=pd.read_csv(OUT/'anchor_predictions.csv').query('truth>0')
            pd.testing.assert_frame_equal(q[['cell_id','cycle']],saved[['cell_id','cycle']].reset_index(drop=True))
            np.testing.assert_allclose(q.blend,saved.blend,rtol=0,atol=1e-6)
        q['dataset']='SDU'
        if index==0:
            q.to_csv(OUT/'fleet_predictions.csv',index=False)
        scores,_=b.score(q,['phase','posterior','jack3','blend','persistent','guarded','fleet','fallback'])
        rolling=scores.query("window=='rolling'").copy()
        if index:
            np.testing.assert_allclose(rolling.mae.iloc[0],trials.phase.iloc[index-1],atol=1e-6)
        rolling['support']='|'.join(keys)
        rolling['original']=index==0
        records.append(rolling)
    result=pd.concat(records,ignore_index=True)
    result.to_csv(OUT/'anchor_rotations.csv',index=False)
    print(result[~result.original].groupby('model').agg(
        mean=('mae','mean'),median=('mae','median'),peak=('maximum','max'),passed=('passes','sum')))


if __name__=='__main__':
    run()
