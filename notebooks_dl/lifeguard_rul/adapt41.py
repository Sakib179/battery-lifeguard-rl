"""Additional supervised target labels, with disjoint calibration and query roles."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from .cohort41 import OUT
from . import cohort41,stack41
from .interval39 import radius


def run(target=None):
    if target is None:
        src=cohort41.extract('Stanford')
        target=cohort41.extract('Stanford_2',src[1].copy())[0]
    ids=np.random.default_rng(41).permutation(sorted(target))
    x,a,g=stack41.join(target,sorted(target))
    p=pd.read_csv(OUT/'predictions.csv')
    pd.testing.assert_frame_equal(g,p[g.columns],check_dtype=False)
    features=np.column_stack([x,a,p['stack'],p.ensemble])
    pieces=[]
    roles=[]
    for fold,queries in enumerate(np.array_split(ids,5)):
        remaining=[k for k in np.roll(ids,fold*29) if k not in queries]
        refs,cal=remaining[:19],remaining[19:38]
        assert len(set(refs)|set(cal)|set(queries))==38+len(queries)
        for name,keys in [('fit',refs),('calibrate',cal),('test',queries)]:
            roles.extend((fold,k,name) for k in keys)
        fit=p.cell_id.isin(refs)
        evals=p.cell_id.isin([*cal,*queries])
        rows=p[evals].copy()
        w=1/p[fit].groupby('cell_id').cycle.transform('size').to_numpy()
        w/=w.mean()
        center=np.average(features[fit],axis=0,weights=w)
        scale=np.sqrt(np.average((features[fit]-center)**2,axis=0,weights=w))
        scale[scale<1e-12]=1.
        z=np.clip((features-center)/scale,-4,4)
        assert np.isfinite(z).all()
        residual=p.loc[fit,'truth']-p.loc[fit,'stack']
        models=[Ridge(alpha=400),ExtraTreesRegressor(n_estimators=72,min_samples_leaf=5,
                max_features=.3,n_jobs=1,random_state=41)]
        corrections=[]
        for learner in models:
            learner.fit(z[fit],residual,sample_weight=w)
            corrections.append(learner.predict(z[evals]))
        rows['adapted']=np.maximum(0,rows['stack']+np.mean(corrections,axis=0))
        rows['point']=rows.adapted
        rows['unit']=np.sqrt(25+rows.adapted)
        r=radius(rows[rows.cell_id.isin(cal)])
        rows['lo90']=(rows.point-r*rows.unit).clip(lower=0)
        rows['hi90']=rows.point+r*rows.unit
        pieces.append(rows[rows.cell_id.isin(queries)].assign(rotation=fold))
    result=pd.concat(pieces).sort_index()
    assert result.index.equals(p.index)
    result.drop(columns=['lower','upper','point','unit']).to_csv(OUT/'adapted.csv',index=False)
    pd.DataFrame(roles,columns=['rotation','cell_id','role']).to_csv(OUT/'roles.csv',index=False)
    for m in ['stack','adapted']:
        err=abs(result[m]-result.truth)
        print(m,err.groupby(result.cell_id).mean().mean(),err[result.cycle==50].mean(),err.max())


if __name__=='__main__':
    run()
