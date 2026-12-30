"""Additional temporal correction on the pre-existing 19-cell rotations."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from . import cohort41,stack41
from .cohort41 import OUT
from .interval39 import radius


def design(series,x,a):
    t=series.cycle.to_numpy()
    age=t[:,None]
    life=series[['ensemble','stack']].to_numpy()+age
    elapsed=np.arange(len(series))
    parts=[life,life[:,1:]-life[:,0:1],x[:,:3],a]
    for lag in (1,3,10,1000):
        i=np.maximum(0,elapsed-lag)
        duration=np.maximum(age-t[i,None],1)
        parts.extend([life-life[i],(life-life[i])/duration])
    # Include changes in voltage, current and discharge capacity during the run.
    n=(x.shape[1]-3)//5
    levels=x[:,3+n:3+2*n]
    for lag in (3,10,1000):
        delta=levels-levels[np.maximum(0,elapsed-lag)]
        parts.append(delta[:,:13])
        for lo,hi in [(13,23),(23,33),(33,39)]:
            z=delta[:,lo:hi]
            parts.append(np.column_stack([z.mean(1),z.std(1),z.min(1),z.max(1)]))
    return np.column_stack(parts)


def run(target=None):
    if target is None:
        src=cohort41.extract('Stanford')
        target=cohort41.extract('Stanford_2',src[1].copy())[0]
    x,a,d=stack41.join(target,sorted(target))
    p=pd.read_csv(OUT/'predictions.csv')
    pd.testing.assert_frame_equal(d,p[d.columns],check_dtype=False)
    features=[]
    for key,g in p.groupby('cell_id',sort=False):
        idx=g.index
        prefix=g[['ensemble','stack','cycle']]
        full=design(prefix,x[idx],a[idx])
        j=len(g)//2
        np.testing.assert_allclose(full[:j],design(prefix.iloc[:j],x[idx[:j]],a[idx[:j]]))
        features.append(full)
    matrix=np.vstack(features)
    role=pd.read_csv(OUT/'roles.csv')
    prior=pd.read_csv(OUT/'adapted.csv')
    pieces=[]
    for fold,r in role.groupby('rotation'):
        assert r.cell_id.is_unique
        fit=p.cell_id.isin(r[r.role=='fit'].cell_id)
        val=p.cell_id.isin(r[r.role=='calibrate'].cell_id)
        test=p.cell_id.isin(r[r.role=='test'].cell_id)
        w=1/p[fit].groupby('cell_id').cycle.transform('size').to_numpy()
        w/=w.mean()
        center=np.average(matrix[fit],axis=0,weights=w)
        sd=np.sqrt(np.average((matrix[fit]-center)**2,axis=0,weights=w))
        sd[sd<1e-9]=1
        z=np.clip((matrix-center)/sd,-4,4)
        rows=p[val|test].copy()
        base=rows['stack'].to_numpy()
        estimates=[]
        for offset in [p['stack'],p.ensemble]:
            for learner in [Ridge(alpha=600),ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,
                               max_features=.4,n_jobs=1,random_state=41)]:
                learner.fit(z[fit],p.truth[fit]-offset[fit],sample_weight=w)
                estimates.append(offset[val|test].to_numpy()+learner.predict(z[val|test]))
        rows['point']=np.maximum(0,np.median(estimates,axis=0))
        rows['unit']=np.sqrt(25+rows.point)
        rad=radius(rows[val.loc[rows.index]])
        rows['lo']=(rows.point-rad*rows.unit).clip(lower=0)
        rows['hi']=rows.point+rad*rows.unit
        pieces.append(rows[test.loc[rows.index]])
    out=pd.concat(pieces).sort_index()
    assert out.index.equals(prior.index)
    out['adapted']=prior.adapted
    out['fusion']=.5*(out.point+out.adapted)
    out.drop(columns=['lower','upper','unit']).to_csv(OUT/'history.csv',index=False)
    avg=lambda v:v.groupby(out.cell_id).mean().mean()
    for k in ['adapted','point','fusion']:
        e=abs(out[k]-out.truth)
        print(k,avg(e),e.max(),e[out.cycle==50].mean(),avg(abs(out[k].round()-out.truth)<=5))
    print('history bands',avg(out.hi-out.lo),avg(out.truth.between(out.lo,out.hi)))


if __name__=='__main__':
    run()
