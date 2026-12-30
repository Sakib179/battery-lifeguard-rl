"""Fixed cross-archive benchmark. No target labels in the source-only learner."""
import hashlib
import pickle
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/lifeguard_validation40'
SOURCE=['CALCE','HNEI','MICH','XJTU']
TARGET=['SNL','MICH_EXP','Stanford']


def series(raw):
    q=[]
    for j,c in enumerate(raw['cycle_data'],1):
        if c['cycle_number']!=j:
            return None,'discontinuous cycles'
        level=max(c['discharge_capacity_in_Ah'],default=np.nan)/raw['nominal_capacity_in_Ah']
        if not np.isfinite(level) or level<=0:
            return None,'invalid capacity'
        q.append(level)
        if level<=.8:
            return (np.array(q),'eligible') if j>100 else (None,'event before or at 100')
    return None,'no observed crossing'


def read(ds,audit):
    cells={}
    with ZipFile(ROOT/'Dataset'/f'{ds}.zip') as z:
        for name in sorted(f for f in z.namelist() if f.endswith('.pkl')):
            key=Path(name).stem
            with z.open(name) as fp:
                q,status=series(pickle.load(fp))
            audit.append((ds,key,status))
            if q is not None:
                cells[key]=q
    return cells


def features(q,t):
    # t is the issue cycle, last measured cycle is t-1.
    trace=pd.Series(q).rolling(7,min_periods=1).median().to_numpy()
    i=t-2
    base=trace[18]
    now=trace[i]
    reserve=np.maximum(.0005,now-.8)
    f=[now,reserve/(base-.8),now-base,np.full_like(now,base)]
    for part in [.10,.25,.5,.75,.9]:
        past=(part*i).astype(int)
        delta=trace[past]-now
        f.extend([delta,delta/(base-.8),delta/reserve])
    f.extend([pd.Series(q).rolling(n).std().to_numpy()[i] for n in [10,35]])
    return np.column_stack(f)


def matrix(cells):
    xs=[];rows=[]
    for key,q in cells.items():
        t=np.arange(50,len(q),10)
        v=features(q,t)
        for j in (0,len(t)//2,len(t)-1):
            np.testing.assert_allclose(v[j],features(q[:t[j]-1],t[j:j+1])[0])
        xs.append(v)
        rows.extend((key,k,len(q)-k) for k in t)
    return np.vstack(xs),pd.DataFrame(rows,columns=['cell_id','cycle','truth'])


def fit(cells):
    x,d=matrix(cells)
    w=1/d.groupby('cell_id').cycle.transform('size').to_numpy()
    w=w/w.mean()
    y=np.log(d.truth/d.cycle)
    scaler=StandardScaler().fit(x,sample_weight=w)
    z=np.clip(scaler.transform(x),-4,4)
    forest=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=5,max_features=.75,
                             n_jobs=1,random_state=40).fit(z,y,sample_weight=w)
    linear=Ridge(alpha=100.).fit(z,y,sample_weight=w)
    def predict(x,age):
        z=np.clip(scaler.transform(x),-4,4)
        return age*np.exp(np.clip(.8*forest.predict(z)+.2*linear.predict(z),-6,5))
    return predict


def evaluate(cells,model,ds):
    ids=np.random.default_rng(40).permutation(sorted(cells))
    refs={key:cells[key] for key in ids[:3]}
    test={key:cells[key] for key in ids[3:]}
    assert set(refs).isdisjoint(test)
    x,d=matrix(test)
    t=d.cycle.to_numpy()
    d['zero']=model(x,t)
    loc=fit(refs)
    lengths=[len(q) for q in refs.values()]
    mean=np.mean(lengths)
    d['reference']=np.maximum(0.,mean-t)
    # Survival makes a constant lifetime prior unreliable at advanced ages.
    trust=np.clip(t/mean,.05,1)
    local=.6*loc(x,t)+.4*d.zero
    d['three']=trust*local+(1-trust)*d.reference
    d['dataset']=ds
    d['refs']='|'.join(refs)
    return d


def run():
    OUT.mkdir(exist_ok=True)
    audit=[]
    source={}
    for ds in SOURCE:
        source.update(read(ds,audit))
    model=fit(source)
    outputs=[]
    for ds in TARGET:
        cells=read(ds,audit)
        assert set(cells).isdisjoint(source)
        if len(cells)>=4:
            outputs.append(evaluate(cells,model,ds))
    pd.DataFrame(audit,columns=['dataset','cell_id','status']).to_csv(OUT/'audit.csv',index=False)
    d=pd.concat(outputs,ignore_index=True)
    d.to_csv(OUT/'transfer.csv',index=False)
    stats=[]
    for ds,g in d.groupby('dataset'):
        for method in ['zero','reference','three']:
            err=abs(g[method]-g.truth)
            avg=lambda a:a.groupby(g.cell_id).mean().mean()
            stats.append(dict(dataset=ds,method=method,cells=g.cell_id.nunique(),rows=len(g),
                mae=avg(err),maximum=err.max(),at50=err[g.cycle==50].mean(),
                at100=err[g.cycle==100].mean(),coverage10=100*avg(err<=5),
                eol_mape=100*avg(err/(g.cycle+g.truth))))
    scores=pd.DataFrame(stats)
    scores.to_csv(OUT/'external_scores.csv',index=False)
    print(scores.round(2).to_string(index=False))


if __name__=='__main__':
    run()
