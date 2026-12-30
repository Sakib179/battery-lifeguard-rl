"""Local capacity dynamics near end of life with prior shrinkage."""
import pandas as pd
import numpy as np
from .local38 import OUT,REPORTS


def correction(prefix,age,prior):
    if prior>80 or len(prefix)<30:
        return prior
    estimates=[]
    for n in (10,15,20,30):
        x,y=prefix[-n:].T
        # Median pairwise slope reduces sensitivity to one abnormal discharge.
        i,j=np.triu_indices(n,k=n//3)
        speed=np.median((y[i]-y[j])/(x[j]-x[i]))
        if speed<=0:
            continue
        current=np.median(y[-5:]-speed*(age-x[-5:]))
        linear=max(0,current-80)/speed
        estimates.append(linear/(1+.005*linear))
    if len(estimates)<3:
        return prior
    value=np.median(estimates)
    trust=np.exp(-prior/24)/(1+(np.std(estimates)/5)**2)
    return prior+trust*np.clip(value-prior,-6,6)


def run():
    x=pd.read_csv(REPORTS/'lifeguard_xjtu_soh_v4_results/soh_predictions.csv')
    hist={c:g.sort_values('cycle')[['cycle','observed_soh_pct']].to_numpy() for c,g in x.groupby('cell_id')}
    d=pd.read_csv(OUT/'local.csv').query("dataset!='XJTU-multi'").copy()
    d['slope']=[correction(hist[r.cell_id][hist[r.cell_id][:,0]<r.cycle],r.cycle,r.baseline)
                for r in d.itertuples()]
    d.to_csv(OUT/'slope.csv',index=False)
    for name,g in d.groupby('dataset'):
        e=abs(g.slope-g.truth)
        print(name,e.groupby(g.cell_id).mean().mean(),e.max(),e[g.truth<=20].mean())


if __name__=='__main__':
    run()
