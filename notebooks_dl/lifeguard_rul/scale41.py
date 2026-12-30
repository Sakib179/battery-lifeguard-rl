"""Exploratory duration perturbation. Source-only fit, separate from the frozen test."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from . import stack41,cohort41
from .cohort41 import OUT


def transformed(x,a,ratio):
    out=x.copy()
    aux=a.copy()
    n=(x.shape[1]-3)//5
    assert 3+5*n==x.shape[1]
    # Stretch cycle time. Preserve observed waveform levels and change from
    # formation. Transform the rate and approximate lag differences locally.
    out[:,0]*=ratio
    out[:,2]*=ratio
    out[:,3+3*n:]/=ratio
    aux[:,2::3]/=ratio
    aux[:,3::3]/=ratio
    aux[:,4::3]*=ratio
    return np.column_stack([out,aux])


def run(source=None,target=None):
    if source is None:
        bank=cohort41.extract('Stanford')
        source=bank[0]
        target=cohort41.extract('Stanford_2',bank[1].copy())[0]
    assert set(source).isdisjoint(target)
    x,a,d=stack41.join(source,sorted(source))
    z,b,g=stack41.join(target,sorted(target))
    ratios=[.75,.90,1.,1.15,1.35,1.60]
    inputs=np.vstack([transformed(x,a,r) for r in ratios])
    y=np.concatenate([d.truth.to_numpy()*r for r in ratios])
    w=1/d.groupby('cell_id').cycle.transform('size').to_numpy()
    weight=np.concatenate([w*np.exp(-.5*(np.log(r)/.27)**2) for r in ratios])
    test=transformed(z,b,1.)
    estimates=[]
    for i in range(2):
        tree=ExtraTreesRegressor(n_estimators=60,min_samples_leaf=8,max_features=.18,n_jobs=1,random_state=41+i)
        tree.fit(inputs,y+i*inputs[:,0],sample_weight=weight)
        estimates.append(tree.predict(test)-i*test[:,0])
    g['stretch']=np.maximum(0,np.mean(estimates,axis=0))
    old=pd.read_csv(OUT/'predictions.csv')
    df=g.merge(old,on=['cell_id','cycle','truth'],validate='1:1')
    assert len(df)==len(old)==10086
    df['blend']=.5*(df.stretch+df['stack'])
    df.to_csv(OUT/'duration.csv',index=False)
    for m in ['stack','stretch','blend']:
        err=abs(df[m]-df.truth)
        print(m,err.groupby(df.cell_id).mean().mean(),err[df.cycle==50].mean(),err.max())


if __name__=='__main__':
    run()
