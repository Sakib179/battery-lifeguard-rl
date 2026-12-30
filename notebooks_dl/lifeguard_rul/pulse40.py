"""Causal mixed-load V(Q) drift regression on the original XJTU folds."""
import numpy as np
import pandas as pd
from .local38 import REPORTS,BASE
from .xjtu_rul_prognostics import load_raw_cell

GRID=np.linspace(.05,1.55,151)
OUT=REPORTS/'lifeguard_validation40'


def views(cid,period):
    raw=load_raw_cell(cid,REPORTS.parent)
    table=np.full((150,len(GRID)),np.nan)
    for r in raw['cycle_data']:
        j=int(r['cycle_number'])
        if not 0<j<150:
            continue
        i,q,v=[np.asarray(r[f],float) for f in ('current_in_A','discharge_capacity_in_Ah','voltage_in_V')]
        idx=(i<-.2)&np.isfinite(q+v)
        if idx.sum()<20:
            continue
        a,k=np.unique(q[idx],return_index=True)
        table[j]=np.interp(GRID,a,v[idx][k],left=np.nan,right=np.nan)
    out={}
    for t in (50,100,150):
        # Match absolute phase, taking three repeats per window.
        def profile(start):
            return np.nanmedian(table[start:start+3*period].reshape(3,period,-1),axis=0)
        first=profile(2*period)
        last=profile((t//period-3)*period)
        delta=last-first
        pooled=np.nanmean(delta,axis=0)
        out[t]=[x.ravel() for x in [delta,pooled,delta-pooled,last,
                last-last.mean(0),np.diff(delta,axis=1),np.nanstd(delta,axis=1)]]
    return out


def predict(bank,y,query):
    # Dual ridge regression. Cross-validation of each kernel is confined to the
    # training batteries. The intercept is unpenalized.
    predictions=[]
    scores=[]
    for x,q in zip(zip(*bank),query):
        x=np.stack(x)
        valid=np.isfinite(x).all(0)&np.isfinite(q)
        if not valid.any():
            continue
        z=np.vstack([x[:,valid],q[valid]])
        k=z@z.T/z.shape[1]
        for alpha in (.05,.5,2.):
            values=[]
            for j in range(len(y)+1):
                ids=np.flatnonzero(np.arange(len(y))!=j)
                h=np.eye(len(ids))-1/len(ids)
                gram=h@k[np.ix_(ids,ids)]@h
                dx=(k[j,ids]-k[np.ix_(ids,ids)].mean(0))@h
                reg=alpha*max(np.diag(gram).mean(),1e-12)
                values.append(y[ids].mean()+dx@np.linalg.solve(gram+reg*np.eye(len(ids)),h@y[ids]))
            scores.append(np.mean(np.square(y-values[:-1])))
            predictions.append(values[-1])
    return np.average(predictions,weights=1/(np.array(scores)+.05*y.var()+1e-6)**2)


def run():
    d=pd.read_csv(BASE/'replay36.csv').query("section=='multi'").copy()
    d['batch']=d.cell_id.str.split('_').str[1]
    d['pred']=d.forecast
    for batch,period in [('R3',6),('R2.5',5)]:
        sub=d[d.batch==batch]
        assert sub.groupby('cell_id').fold.nunique().eq(1).all()
        features={c:views(c,period) for c in sub.cell_id.unique()}
        for t,g in sub.groupby('cycle'):
            for j,r in g.iterrows():
                refs=g[g.fold!=r.fold]
                assert r.cell_id not in set(refs.cell_id)
                life=predict([features[c][t] for c in refs.cell_id],refs.truth.to_numpy()+t,features[r.cell_id][t])
                d.loc[j,'curve']=max(0.,life-t)
                d.loc[j,'pred']=.75*r.forecast+.25*d.loc[j,'curve']
    assert np.isfinite(d.pred).all() and d.curve.count()==48
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/'pulse.csv',index=False)
    for batch in ('R3','R2.5','all'):
        g=d if batch=='all' else d[d.batch==batch]
        for model in ('forecast','pred','curve'):
            if model=='curve' and batch=='all':
                continue
            e=(g[model]-g.truth).abs()
            print(batch,model,e.mean(),e.max())
    return d


if __name__=='__main__':
    run()
