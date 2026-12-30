"""Same-family transfer with ID and signal deduplication before prediction."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import pickle
import numpy as np
import pandas as pd
from .transfer40 import ROOT,series
from .stanford40 import signature

OUT=ROOT/'reports/lifeguard_validation41'


def hashes(raw):
    """Conservative collision checks on the first ten recorded cycles."""
    a=hashlib.sha256()
    b=hashlib.sha256()
    for row in raw['cycle_data'][:10]:
        for k in ['voltage_in_V','current_in_A','time_in_s']:
            a.update(np.asarray(row[k],dtype='<f4').tobytes())
        for k in ['charge_capacity_in_Ah','discharge_capacity_in_Ah']:
            b.update(np.round(np.asarray([max(row[k],default=np.nan)],dtype='<f8'),6).tobytes())
    return a.hexdigest(),b.hexdigest()


def prefix_design(rows,q,t):
    def block(age):
        return np.median([signature(c) for c in rows[age-6:age-1]],axis=0)
    base=block(15)
    x=np.stack([block(a) for a in t])
    lag=x-x[np.maximum(np.arange(len(x))-6,0)]
    level=pd.Series(q).rolling(9).median().to_numpy()[t-2]
    history=np.column_stack([t,level,(level-.8)*t,np.tile(base,(len(x),1)),
                             x,x-base,(x-base)/t[:,None],lag])
    # Changes over short and long windows. No target-side normalization.
    smoothed=pd.Series(q).rolling(11,min_periods=1).median().to_numpy()
    bank=[level-smoothed[19],(level-.8)/(smoothed[19]-.8)]
    for steps in (20,60,120,240):
        idx=np.maximum(15,t-2-steps)
        loss=smoothed[idx]-smoothed[t-2]
        duration=t-2-idx
        bank.extend([loss,loss/duration,(level-.8)/np.maximum(loss/duration,.00005)])
    return history,np.column_stack(bank)


def extract(ds,seen=None):
    if seen is None:
        seen=set()
    records={}
    audit=[]
    with ZipFile(ROOT/'Dataset'/f'{ds}.zip') as z:
        for path in sorted(z.namelist()):
            if not path.endswith('.pkl'):
                continue
            key=Path(path).stem
            if key in seen:
                audit.append((ds,key,'duplicate ID','',''))
                continue
            with z.open(path) as f:
                raw=pickle.load(f)
            h1,h2=hashes(raw)
            repeated=h1 in seen or h2 in seen
            seen.update([key,h1,h2])
            if repeated:
                audit.append((ds,key,'duplicate signal',h1,h2))
                del raw
                continue
            q,status=series(raw)
            if q is not None:
                ages=np.arange(50,len(q),10)
                try:
                    x,a=prefix_design(raw['cycle_data'],q,ages)
                    if not np.isfinite(x).all() or not np.isfinite(a).all():
                        raise ValueError('invalid features')
                    for j in sorted(set([0,len(ages)//2,len(ages)-1])):
                        t=ages[j]
                        lo=max(0,j-6)
                        xp,ap=prefix_design(raw['cycle_data'][:t-1],q[:t-1],ages[lo:j+1])
                        np.testing.assert_allclose(xp[-1],x[j])
                        np.testing.assert_allclose(ap[-1],a[j])
                    records[key]=(x,a,len(q)-ages)
                except (IndexError,ValueError) as e:
                    status='incompatible prefix '+str(e)[:80]
            audit.append((ds,key,status,h1,h2))
            del raw
    df=pd.DataFrame(audit,columns=['archive','cell_id','status','signal','capacity'])
    return records,seen,df
