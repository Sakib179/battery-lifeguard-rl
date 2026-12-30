"""Physical aging correction conditional on a frozen point forecast."""
import numpy as np
import pandas as pd
from .local38 import OUT, REPORTS


def posterior(prior, t, observed, bank):
    # Compare the latest completed capacity to historical curves aligned by
    # remaining cycles. Allow faster/slower fade by scaling with lifetime.
    grid=np.arange(max(0,int(prior)-40),int(prior)+42)
    level=np.median(observed[-5:])
    sigma=max(2.,min(8.,.03*(prior+t)))
    relative=[]
    for end,x in bank:
        center=end-grid*(.5+.5*end/(t+grid))
        relative.append(np.interp(center-3,x[:,0],x[:,1]))
    residual=np.stack(relative)-level
    # Estimate variability between historical batteries at each candidate age.
    variance=np.var(residual,axis=0)+.25**2
    likelihood=np.mean(residual,axis=0)**2/variance
    logw=-.5*(((grid-prior)/sigma)**2+likelihood+np.log(variance))
    w=np.exp(logw-max(logw))
    return np.average(grid,weights=w),np.sqrt(np.average((grid-np.average(grid,weights=w))**2,weights=w))


def run():
    table=pd.read_csv(REPORTS/'lifeguard_xjtu_soh_v4_results/soh_predictions.csv')
    hist={k:g.sort_values('cycle')[['cycle','observed_soh_pct']].to_numpy() for k,g in table.groupby('cell_id')}
    d=pd.read_csv(OUT/'local.csv')
    d=d[d.dataset!='XJTU-multi'].copy()
    fit=d[(d.dataset=='XJTU')&(d.cycle==50)]
    bank={}
    for r in fit.itertuples():
        ref=fit[(fit.fold!=r.fold)&(fit.cell_id.str.split('_').str[1]==r.cell_id.split('_')[1])]
        bank[r.cell_id]=[]
        for s in ref.itertuples():
            end=s.truth+s.cycle
            x=hist[s.cell_id]
            x=x[x[:,0]<=end].copy()
            x[:,1]=pd.Series(x[:,1]).rolling(5,min_periods=1,center=True).median()
            bank[r.cell_id].append((end,x))
    rows=[]
    for r in d.itertuples():
        x=hist[r.cell_id]
        rows.append(posterior(r.baseline,r.cycle,x[x[:,0]<r.cycle,1],bank[r.cell_id]))
    d[['phase','scale']]=rows
    d.to_csv(OUT/'phase.csv',index=False)
    for name,g in d.groupby('dataset'):
        for m in ('baseline','phase'):
            e=(g[m]-g.truth).abs()
            print(name,m,e.groupby(g.cell_id).mean().mean(),e.max(),e[g.truth<=50].mean())


if __name__=='__main__':
    run()
