"""Select degradation signatures inside each training fold, then update the lifetime prior."""
import numpy as np
import pandas as pd
from .local38 import REPORTS,OUT
from . import xjtu_temporal_features as ft


def build(names):
    result={}
    for cell in sorted(names):
        raw=ft.nb26.load_raw_cell(cell,REPORTS.parent)
        raw['cycle_data']=[r for r in raw['cycle_data'] if int(r['cycle_number'])<150]
        records,_=ft._summarize(raw,cell.split('_')[1])
        frame=pd.DataFrame.from_dict(records,orient='index')
        for col in ('charge27','discharge27'):
            frame=frame.join(pd.DataFrame(frame.pop(col).tolist(),index=frame.index).add_prefix(col))
        result[cell]=frame.drop(columns=['cycle','attr','is_ref','has_dis','has_chg']).astype(float)
    return result


def signature(df,t):
    x=df.loc[df.index<t]
    first=x.loc[5:22].median()
    recent=x.loc[t-18:].median()
    return np.r_[first,x.median(),recent,recent-first,x.loc[t-36:].mean()]


def infer(x,y,q):
    # Rank channels by leave-one-reference-out squared error with a ridge penalty.
    keep=np.isfinite(x).all(axis=0)&np.isfinite(q)&(np.std(x,axis=0)>1e-7)
    x=x[:,keep]
    q=q[keep]
    n=len(y)
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    z=(x-mu)/sd
    query=np.clip((q-mu)/sd,-3,3)
    beta=(y-y.mean())@z/(n+.5)
    resid=y[:,None]-y.mean()-z*beta
    loo=resid/np.maximum(.05,1-1/n-z*z/(n+.5))
    error=np.sqrt((loo**2).mean(axis=0))
    best=np.argsort(error)[:9]
    weight=1/np.maximum(2,error[best])**2
    estimate=np.average(y.mean()+query[best]*beta[best],weights=weight)
    return estimate,np.average(error[best],weights=weight)


def run(frames=None):
    table=pd.read_csv(OUT/'local.csv')
    if frames is None:
        frames=build(set(table.cell_id))
    signatures={(k,t):signature(df,t) for k,df in frames.items() for t in [50,100,150]}
    pieces=[]
    for name,g in table.groupby('dataset'):
        b=g[g.cycle==50].set_index('cell_id')
        for key,part in g.groupby('cell_id'):
            fit=b[(b.fold!=b.loc[key,'fold'])&(b.index.str.split('_').str[1]==key.split('_')[1])]
            assert key not in fit.index and len(fit)>=4
            estimates={}
            for t in (50,100,150):
                if t>part.cycle.max():
                    continue
                used=fit[fit.truth+50>=t]
                if len(used)<4:
                    continue
                estimates[t]=infer(np.stack([signatures[c,t] for c in used.index]),used.truth.to_numpy()+50,signatures[key,t])
            for row in part.itertuples():
                t=max(k for k in estimates if k<=row.cycle)
                est,sd=estimates[t]
                prior=row.baseline+row.cycle
                scale=max(3.,.025*prior)
                trust=scale**2/(scale**2+sd**2)*min(1,row.baseline/80)
                correction=trust*scale*np.tanh((est-prior)/scale)
                pieces.append((name,key,row.cycle,row.truth,row.baseline,est,sd,max(0,row.baseline+correction)))
    d=pd.DataFrame(pieces,columns=['dataset','cell_id','cycle','truth','baseline','estimate_eol','loo_sd','signature'])
    d.to_csv(OUT/'signature.csv',index=False)
    for name,g in d.groupby('dataset'):
        e=abs(g.truth-g.signature)
        print(name,e.groupby(g.cell_id).mean().mean(),e.max(),e.mean())


if __name__=='__main__':
    run()
