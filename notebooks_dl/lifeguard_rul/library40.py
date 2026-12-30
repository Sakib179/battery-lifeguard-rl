"""Exploratory time-scale invariant curve library and supervised adaptation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from .transfer40 import OUT, SOURCE, TARGET, read, features
from .match40 import family


def profile(q,t):
    level=pd.Series(q).rolling(9,min_periods=1).median().to_numpy()
    idx=np.maximum(14,np.rint((t[:,None]-2)*np.linspace(.15,1,8)).astype(int))
    raw=level[idx]
    base=level[14]
    delta=(base-raw)/max(base-.8,.025)
    return np.column_stack([raw,delta])


def library(bank):
    # Sample the same number of candidate phases per reference cell.
    x=[];ages=[];life=[]
    for key,q in bank.items():
        ts=np.unique(np.rint(np.linspace(35,len(q)-1,80)).astype(int))
        x.append(profile(q,ts))
        ages.extend(ts)
        life.extend([len(q)]*len(ts))
    return np.vstack(x),np.array(ages),np.array(life)


def posterior(curve,t,bank,weight):
    p=profile(curve,t)
    x,a,life=bank
    estimate=[]
    for z,age in zip(p,t):
        # Permit faster/slower cycling while matching observed level and loss.
        dist=np.mean(np.log1p(((x[:,:8]-z[:8])/.012)**2),axis=1)
        dist+=np.mean(np.log1p(((x[:,8:]-z[8:])/.05)**2),axis=1)
        logratio=np.log(age/a)
        logits=-3*dist-.5*(logratio/weight)**2
        candidate=(life-a)*age/a
        order=candidate.argsort()
        cdf=np.exp(logits[order]-logits.max()).cumsum()
        estimate.append(candidate[order[np.searchsorted(cdf,.5*cdf[-1])]])
    return np.array(estimate)


def adapt(cells,ds,g):
    # Exactly 19 additional references per rotation. Each query is held out once.
    ids=np.random.default_rng(41).permutation(sorted(g.cell_id.unique()))
    if len(ids)<20:
        return []
    rows=[]
    for key,q in g.groupby('cell_id'):
        t=q.cycle.to_numpy()
        x=np.column_stack([features(cells[key],t),t,q.zero,q.matched,q.library,q.local])
        if ds=='SNL':
            tag=key.split('_')
            extra=[float(tag[2]==name) for name in ('NCA','NMC','LFP')]
            extra.extend([float(tag[3][:-1]),float(tag[5].split('-')[-1][:-1])])
            x=np.column_stack([x,np.tile(extra,(len(t),1))])
        rows.append(pd.DataFrame(x,index=q.index))
    matrix=pd.concat(rows).loc[g.index].to_numpy()
    out=[]
    for j,test in enumerate(np.array_split(ids,3)):
        refs=[c for c in np.roll(ids,7*j) if c not in test][:19]
        assert len(refs)==19 and not set(refs).intersection(test)
        train=g.cell_id.isin(refs).to_numpy()
        held=g.cell_id.isin(test).to_numpy()
        # Weight each cell equally and predict normalized offsets.
        scales=g.local.to_numpy()+g.cycle.to_numpy()
        w=1/g[train].groupby('cell_id').cycle.transform('size').to_numpy()
        proposals=[]
        for k,anchor in enumerate((np.zeros(len(g)),-g.cycle.to_numpy(),g.local.to_numpy())):
            model=ExtraTreesRegressor(random_state=41+k,n_estimators=64,min_samples_leaf=3,
                                      max_features=.7,n_jobs=1)
            norm=scales if k==2 else np.ones(len(g))
            model.fit(matrix[train],(g.truth.to_numpy()[train]-anchor[train])/norm[train],sample_weight=w)
            proposals.append(anchor[held]+norm[held]*model.predict(matrix[held]))
        out.append(g[held].assign(pred22=np.maximum(0,np.median(proposals,axis=0)),rotation=j,
                                  additional_refs='|'.join(refs)))
    return out


def run(cache=None):
    get=lambda name: read(name,[]) if cache is None else cache[name]
    source={}
    for name in SOURCE:
        source.update(get(name))
    frozen=library(source)
    d=pd.read_csv(OUT/'matched.csv')
    result=[]
    for name,g in d.groupby('dataset'):
        cells=get(name)
        refs=g.refs.iloc[0].split('|')
        for key,q in g.groupby('cell_id'):
            near={c:cells[c] for c in refs if family(c)==family(key)}
            bank=library(near)
            t=q.cycle.to_numpy()
            x=cells[key]
            np.testing.assert_allclose(profile(x,t)[0],profile(x[:49],t[:1])[0])
            d.loc[q.index,'library']=posterior(x,t,frozen,.7)
            d.loc[q.index,'local']=posterior(x,t,bank,.25)
        result.extend(adapt(cells,name,d.loc[g.index]))
    d.to_csv(OUT/'library.csv',index=False)
    expanded=pd.concat(result)
    assert len(expanded)==5545 and not expanded.duplicated(['cell_id','cycle']).any()
    expanded.to_csv(OUT/'adapted.csv',index=False)
    rows=[]
    for name,g in d.groupby('dataset'):
        for model in ('zero','library','three','matched','local','pred22'):
            if model=='pred22' and name=='MICH_EXP':
                continue
            x=expanded.loc[g.index] if model=='pred22' else g
            e=abs(x[model]-x.truth)
            lo=(x[model].round()-5).clip(lower=0)
            avg=lambda v:v.groupby(x.cell_id).mean().mean()
            rows.append(dict(dataset=name,method=model,mae=avg(e),worst=e.max(),
                             at50=e[x.cycle==50].mean(),coverage=100*avg(x.truth.between(lo,lo+10))))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'library_metrics.csv',index=False)
    print(scores.round(2).to_string(index=False))


if __name__=='__main__':
    run()
