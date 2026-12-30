"""Held-out HUST transfer stress test. Observed 80% of initial measured capacity."""
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/lifeguard_validation38'


def extract():
    audit=[]
    cells={}
    with ZipFile(ROOT/'Dataset/HUST.zip') as z:
        paths=sorted(i for i in z.namelist() if i.endswith('.pkl'))
        for path in np.random.default_rng(38).permutation(paths):
            key=Path(path).stem
            raw=pickle.loads(z.read(path))
            rows=raw['cycle_data']
            q=np.array([max(c['discharge_capacity_in_Ah']) for c in rows])
            if not np.isfinite(q).all() or not all(c['cycle_number']==i for i,c in enumerate(rows,1)):
                audit.append((key,-1,len(q)))
                continue
            q=q/np.median(q[:10])
            crossing=np.flatnonzero(q<=.8)
            end=int(crossing[0])+1 if len(crossing) else 0
            audit.append((key,end,len(q)))
            if end>100:
                cells[key]=q[:end]
    return cells,pd.DataFrame(audit,columns=['cell_id','eol','length'])


def features(q,t):
    # Only completed measurements. Seven-cycle robust levels.
    return np.median(q[t-8:t-1]),np.median(q[12:25])


def forecast(q,t,refs):
    level,base=features(q,t)
    time=t-4
    # Align measured and relative capacity to each reference at all available ages.
    predictions=[]
    for ref in refs:
        series=pd.Series(ref).rolling(7).median().to_numpy()[6:]
        age=np.arange(4,len(ref)-2)
        assert len(series)==len(age)
        refbase=np.median(ref[12:25])
        w=np.clip((1-level)/.2,0,1)
        target=level+(1-w)*(refbase-base)
        distance=((series-target)/.005)**2+((age-time)/(.16*time+20))**2
        weights=np.exp(-.5*(distance-distance.min()))
        matched=np.average(age,weights=weights)
        eol=len(ref)
        # Blend time dilation with an additive phase offset.
        predictions.append(.5*(eol*time/max(matched,.5*time)+eol+time-matched))
    return max(0.,np.mean(predictions)-t)


def run(extracted=None):
    OUT.mkdir(exist_ok=True)
    cells,audit=extract() if extracted is None else extracted
    refs=list(cells)[:3]
    assert len(cells)>23
    audit['role']=audit.cell_id.map({k:'support' if i<3 else 'calibration' if i<22 else 'test'
                                      for i,k in enumerate(cells)}).fillna('ineligible')
    audit.to_csv(OUT/'hust_split.csv',index=False)
    mean=np.mean([len(cells[k]) for k in refs])
    records=[]
    for i,(key,q) in enumerate(cells.items()):
        if key in refs:
            continue
        for t in range(50,len(q),10):
            pred=forecast(q[:t-1],t,[cells[k] for k in refs])
            records.append(('HUST',key,t,len(q)-t,pred,max(0.,mean-t),'calibration' if i<22 else 'test'))
    d=pd.DataFrame(records,columns=['dataset','cell_id','cycle','truth','pred','mean','role'])
    d.to_csv(OUT/'hust.csv',index=False)
    test=d[d.role=='test']
    print(audit.role.value_counts())
    for m in ['mean','pred']:
        print(m,(test[m]-test.truth).abs().groupby(test.cell_id).mean().mean())


if __name__=='__main__':
    run()
