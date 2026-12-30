"""Transfer normalized forecast errors between disjoint archive families."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .envelope41 import OUT,read,bundle


def features(d):
    t=d.cycle.to_numpy()
    matrix=d[['zero','three','matched','library','local','pred22','special']].to_numpy()+t[:,None]
    typical=np.median(matrix,axis=1)
    r=matrix/typical[:,None]
    x=pd.DataFrame(r)
    group=x.groupby(d.cell_id.to_numpy())
    out=np.column_stack([r,t/typical,np.std(r,axis=1),r-group.shift(1).fillna(x).to_numpy(),
                         r-group.transform('first').to_numpy(),r-group.shift(5).fillna(x).to_numpy()])
    return out,typical


def run():
    datasets={}
    for file,col in [('chemistry','chemistry'),('stanford','pred')]:
        d=read(40,file).sort_values(['cell_id','cycle']).rename(columns={col:'special'}).reset_index(drop=True)
        x,scale=features(d.drop(columns='truth'))
        for t in (50,100,200):
            sub=d.cycle<=t
            np.testing.assert_allclose(x[sub],features(d[sub].drop(columns='truth'))[0])
        datasets[d.dataset.iloc[0]]=(d,x,scale)
    outputs=[]
    for name,(test,z,level) in datasets.items():
        train,x,base=next(val for key,val in datasets.items() if key!=name)
        assert set(train.cell_id).isdisjoint(test.cell_id)
        mass=1/train.groupby('cell_id').cycle.transform('size').to_numpy()
        mass/=mass.mean()
        scaler=StandardScaler().fit(x,sample_weight=mass)
        a,b=[np.clip(scaler.transform(v),-4,4) for v in [x,z]]
        for anchor in ['special','pred22']:
            target=(train.truth-train[anchor])/base
            learners=[Ridge(alpha=500),ExtraTreesRegressor(n_estimators=80,n_jobs=1,
                     min_samples_leaf=10,max_features=.5,random_state=41)]
            shift=np.mean([reg.fit(a,target,sample_weight=mass).predict(b) for reg in learners],axis=0)
            test['cross_'+anchor]=np.maximum(0,test[anchor]+shift*level)
        test['cross']=.5*(test.cross_special+test.cross_pred22)
        outputs.append(test)
    d=pd.concat(outputs,ignore_index=True)
    d.to_csv(OUT/'cross_predictions.csv',index=False)
    rows=[]
    for name,g in d.groupby('dataset'):
        for m in ['special','pred22','cross_special','cross_pred22','cross']:
            e=abs(g[m]-g.truth)
            low=(g[m].round()-5).clip(lower=0)
            avg=lambda v:v.groupby(g.cell_id).mean().mean()
            rows.append(dict(dataset=name,method=m,mae=avg(e),maximum=e.max(),early=e[g.cycle==50].mean(),
                             coverage=100*avg(g.truth.between(low,low+10))))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'cross_metrics.csv',index=False)
    print(summary.round(2).to_string(index=False))
    bundle()


if __name__=='__main__':
    run()
