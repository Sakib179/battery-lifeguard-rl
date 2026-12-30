"""Phase-conditioned physical R3 model with training-only leave-one-cell-out weights."""
import numpy as np
import pandas as pd
from . import xjtu_temporal_features as ft
from . import r3_29
from .local38 import REPORTS, BASE, OUT


def signatures(cycles,t):
    # Compare like phases over 3 and 6 complete R3 load repetitions.
    views=[]
    for width in (18,36):
        block=[]
        for k in range(t-width,t):
            r=cycles[k]
            block.append([r['charge27'][7],r['dq_32_34'],r['discharge27'][1],
                          r['v_relax_dis']-r['discharge27'][3],r['r4_slow']])
        phases=np.array(block).reshape(-1,6,5).mean(axis=0)
        for group in (phases,*np.split(phases,3),*np.split(phases,6)):
            v=group.mean(axis=0)
            for q in (1,2):
                for rebound in (3,4):
                    views.append(v[[0,q,rebound]])
    return np.stack(views)


def project(x,y,q):
    mu=x.mean(axis=1,keepdims=True)
    scale=x.std(axis=1,keepdims=True).clip(1e-7)
    x=((x-mu)/scale).clip(-4,4)
    q=((q-mu)/scale).clip(-4,4)
    xt=x.transpose(0,2,1)
    b=np.linalg.solve(xt@x+.25*np.eye(3), xt@(y-y.mean())[:,None])
    return y.mean()+(q@b).squeeze(-1)


def estimate(x,y,q):
    good=np.isfinite(x).all(axis=(1,2))
    x=x[good]
    q=q[good]
    errors=[]
    for j in range(len(y)):
        keep=np.arange(len(y))!=j
        errors.append(project(x[:,keep], y[keep], x[:,[j]])[:,0]-y[j])
    loss=np.sqrt(np.mean(np.square(errors),axis=0))
    weights=1/(loss+0.2*y.std())**2
    preds=project(x,y,q)
    return np.average(preds[np.isfinite(preds)],weights=weights[np.isfinite(preds[:,0])])


def run():
    df=pd.read_csv(BASE/'replay36.csv').query("section=='multi'").copy()
    df['batch']=df.cell_id.str.split('_').str[1]
    df['pred']=df.forecast
    r=df[df.batch=='R3']
    assert r.cell_id.nunique()==8 and r.groupby('cell_id').fold.nunique().eq(1).all()
    features={}
    prior={}
    for cid in r.cell_id.unique():
        raw=ft.nb26.load_raw_cell(cid,REPORTS.parent)
        raw['cycle_data']=[c for c in raw['cycle_data'] if int(c['cycle_number'])<150]
        records,_=ft._summarize(raw,'R3')
        del raw
        for t in (50,100,150):
            features[cid,t]=signatures(records,t)
            prior[cid,t]=r3_29._signatures(records,t)
    for t,g in r.groupby('cycle'):
        for fold,queries in g.groupby('fold'):
            train=g[g.fold!=fold]
            x=np.stack([features[c,t] for c in train.cell_id],axis=1)
            y=train.truth.to_numpy()+t
            # Fit a stacking weight by inner validation of both physical learners.
            prev=np.stack([prior[c,t] for c in train.cell_id],axis=1)
            p=[]; z=[]
            for j in range(len(y)):
                keep=np.arange(len(y))!=j
                p.append(np.median([r3_29._lifetime(bank[keep],bank[j],y[keep]) for bank in prev]))
                z.append(estimate(x[:,keep],y[keep],x[:,[j]]))
            diff=np.subtract(z,p)
            weight=np.clip((y-p)@diff/(diff@diff+1e-6),0,1)
            for i,c in queries.cell_id.items():
                life=estimate(x,y,features[c,t][:,None,:])
                df.loc[i,'physical']=life-t
                df.loc[i,'weight']=weight
                df.loc[i,'stacked']=max(0.,df.loc[i,'forecast']+weight*(life-t-df.loc[i,'forecast']))
                df.loc[i,'pred']=max(0.,.5*(life-t+df.loc[i,'forecast']))
    assert df.pred.notna().all() and df.loc[r.index,'physical'].notna().all()
    df['stacked']=df.stacked.fillna(df.forecast)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/'multi_candidate.csv',index=False)
    for g in (df,df.loc[r.index]):
        for m in ('forecast','pred','stacked'):
            e=abs(g[m]-g.truth)
            print(len(g),m,e.mean(),e.max(),100*(e/(g.truth+g.cycle)).mean())
    return df


if __name__=='__main__':
    run()
