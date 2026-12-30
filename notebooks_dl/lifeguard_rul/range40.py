"""Integer-valued issue bands, with an optional fold-derived measurement calendar."""
import pandas as pd
import numpy as np
from .transfer40 import OUT,ROOT


def run():
    parent=ROOT/'reports'
    d=pd.read_csv(parent/'lifeguard_validation39/points.csv')
    keys=['dataset','cell_id','cycle']
    refs=pd.read_csv(parent/'lifeguard_validation38/refined.csv')
    d=d.merge(refs[keys+['fold','batch']],on=keys,how='left',validate='1:1')
    d['integer']=(d.point.round()-5).clip(lower=0)
    d['calendar']=d.integer
    d['step']=1
    d['snapped']=d.point
    multi=d[d.dataset=='XJTU-multi']
    for (fold,batch),g in multi.groupby(['fold','batch']):
        train=multi[(multi.fold!=fold)&(multi.batch==batch)&(multi.cycle==50)]
        assert set(train.cell_id).isdisjoint(g.cell_id)
        eol=train.truth.astype(int)+50
        step=np.gcd.reduce(abs(eol-eol.min()).to_numpy())
        if step<2 or step>10:
            continue
        phase=eol.min()%step
        life=g.cycle+g.point
        # Center the interval on the maximum number of feasible event dates.
        span=(10//step)*step
        first=phase+step*np.rint((life-phase-span/2)/step)
        lower=np.rint(first-g.cycle-(10-span)/2).clip(lower=0)
        d.loc[g.index,'step']=step
        d.loc[g.index,'calendar']=lower
        d.loc[g.index,'snapped']=(phase+step*np.rint((life-phase)/step)-g.cycle).clip(lower=0)
    assert d.point.between(d.calendar,d.calendar+10).all()
    rows=[]
    for name,g in d.groupby('dataset'):
        avg=lambda v:v.groupby(g.cell_id).mean().mean()
        scores={k:100*avg(g.truth.between(g[k],g[k]+10)) for k in ('lower','integer','calendar')}
        rows.append(dict(dataset=name,mae=avg(abs(g.point-g.truth)),snapped=avg(abs(g.snapped-g.truth)),**scores))
    d.to_csv(OUT/'whole_cycles.csv',index=False)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'range_metrics.csv',index=False)
    print(table.round(3).to_string(index=False))


if __name__=='__main__':
    run()
