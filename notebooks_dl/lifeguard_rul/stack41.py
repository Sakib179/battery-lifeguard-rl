"""Estimate a blend weights schedule by whole-cell cross-validation on source only."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


def join(data,keys):
    x,a,y=[np.concatenate([data[k][i] for k in keys]) for i in range(3)]
    cells=np.concatenate([np.repeat(k,len(data[k][2])) for k in keys])
    return x,a,pd.DataFrame(dict(cell_id=cells,cycle=x[:,0].astype(int),truth=y))


def train(source,keys):
    x,a,d=join(source,keys)
    t=x[:,0]
    y=d.truth.to_numpy()
    w=1/d.groupby('cell_id').cycle.transform('size').to_numpy()
    w/=w.mean()
    mu=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
    sd[sd<1e-12]=1
    z=np.clip((x-mu)/sd,-4,4)
    mean=(t+y)@w/w.sum()
    def forest(features,labels,seed):
        return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=4,max_features=.4,
                      random_state=seed,n_jobs=1).fit(features,labels,sample_weight=w)
    rul=forest(z,y,40)
    eol=forest(z,y+t,41)
    ridge=Ridge(alpha=500).fit(z,y,sample_weight=w)
    capacity=forest(np.c_[x[:,:3],a],y,42)
    # Fit the remaining fraction of lifespan and use observed age to recover RUL.
    fraction=forest(np.c_[z,a],np.log(y/t),43)
    def predict(query,slopes):
        age=query[:,0]
        v=np.clip((query-mu)/sd,-4,4)
        base=np.column_stack([rul.predict(v),eol.predict(v)-age,ridge.predict(v)])
        return np.maximum(0,np.column_stack([mean-age,np.median(base,axis=1),base,
            capacity.predict(np.c_[query[:,:3],slopes]),age*np.exp(fraction.predict(np.c_[v,slopes]))]))
    return predict


def stage(age):
    return np.searchsorted([100,250,500],age,side='right')


def fit(source):
    ids=np.array(sorted(source))
    parts=[]
    for train_idx,hold in KFold(n_splits=5,shuffle=True,random_state=41).split(ids):
        model=train(source,ids[train_idx])
        x,a,g=join(source,ids[hold])
        parts.append((model(x,a),g))
    p=np.vstack([v for v,g in parts])
    d=pd.concat([g for v,g in parts],ignore_index=True)
    coefficients=[]
    for j in range(4):
        mask=stage(d.cycle)==j
        err=p[mask]-d.truth.to_numpy()[mask,None]
        mass=1/d[mask].groupby('cell_id').cycle.transform('size').to_numpy()
        def loss(w):
            return np.average(np.hypot(err@w,5),weights=mass)+4*w@w
        solution=minimize(loss,np.ones(7)/7,bounds=[(0,1)]*7,
                          constraints={'type':'eq','fun':lambda w:w.sum()-1})
        assert solution.success
        coefficients.append(solution.x)
    coef=np.stack(coefficients)
    predictor=train(source,ids)
    def predict(x,a):
        pred=predictor(x,a)
        return np.column_stack([pred[:,:2],(pred*coef[stage(x[:,0])]).sum(axis=1)])
    return predict,coef
