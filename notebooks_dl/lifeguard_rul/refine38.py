"""Exploratory, protocol-aware adjustments. All predictions use the original folds."""
import numpy as np
import pandas as pd
from .local38 import OUT


def local():
    d=pd.read_csv(OUT/'local.csv')
    d['batch']=d.cell_id.str.split('_').str[1]
    d['point']=(2*d.baseline-d.fusion).clip(lower=0)
    # Preserve tight protocols where peer extrapolation has little upside.
    d['bounded']=np.where(d.batch.eq('2C'),d.baseline,d.point)
    d['grid']=1
    multi=d[d.dataset=='XJTU-multi']
    for cell,g in multi.groupby('cell_id'):
        group=g.sort_values('cycle')
        batch=group.batch.iloc[0]
        train=multi[(multi.fold!=group.fold.iloc[0])&(multi.batch==batch)&(multi.cycle==50)]
        lifetimes=train.truth.astype(int).to_numpy()+50
        step=np.gcd.reduce(abs(lifetimes-lifetimes.min()))
        if step<=1 or step>10:
            continue
        # Capacity tests may occur only at a fixed phase of the load schedule.
        origin=lifetimes.min()%step
        path=group.baseline+group.cycle
        stable=path.expanding().mean()
        estimate=origin+step*np.round((stable-origin)/step)
        d.loc[group.index,'point']=(estimate-group.cycle).clip(lower=0)
        d.loc[group.index,'grid']=step
        # A single checkpoint is fragile when both generic estimates are many
        # training standard deviations away. Apply bounded consensus shrinkage.
        peers=group[['StateAwareGP','Hybrid PI-Transformer']].mean(axis=1)+group.cycle
        gap=peers-stable
        scale=max(1,lifetimes.std())
        adjust=.5*np.sign(gap)*np.maximum(0,abs(gap)-1.5*scale)
        d.loc[group.index,'bounded']=(stable+adjust-group.cycle).clip(lower=0)
    d.to_csv(OUT/'refined.csv',index=False)
    for name,g in d.groupby('dataset'):
        e=abs(g.bounded-g.truth)
        print(name,e.groupby(g.cell_id).mean().mean(),e.max(),e.mean())


def external():
    d=pd.read_csv(OUT/'warp.csv')
    # Ramp up the time-warp model as history accumulates.
    weight=np.clip((d.cycle/(d.dilation+d.cycle)-.25)/.55,0,1)
    d['point']=d.dilation+weight*(d.warp-d.dilation)
    d.to_csv(OUT/'blend.csv',index=False)
    cal=pd.read_csv(OUT/'hust_split.csv').query("role=='calibration'")
    for name,g in d[~d.cell_id.isin(cal.cell_id)].groupby('dataset'):
        e=abs(g.point-g.truth)
        print(name,e.groupby(g.cell_id).mean().mean(),e.max(),e.mean())


def run():
    local()
    external()


if __name__=='__main__':
    run()
