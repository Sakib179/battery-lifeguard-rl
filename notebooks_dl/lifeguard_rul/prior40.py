"""Case-deletion correction from fold-local formation lifetime models."""
import numpy as np
import pandas as pd
from . import formation28 as f
from .evidence40 import benchmark
from .signature38 import build
from .transfer40 import OUT


def run(frames=None):
    table=benchmark()
    if frames is None:
        frames=build(set(table.cell_id))
    cells={c:dict(cycles=g.to_dict('index')) for c,g in frames.items()}
    profile={c:f.profile(x,50) for c,x in cells.items()}
    table['adjustment']=0.
    table['references']=0
    for name,g in table.groupby('dataset'):
        start=g[g.cycle==50].set_index('cell_id')
        for cell,part in g.groupby('cell_id'):
            tag=start.loc[cell,'batch']
            if tag not in ('2C','3C'):
                continue
            train=start[(start.fold!=start.loc[cell,'fold'])&(start.batch==tag)]
            low=False
            if tag=='3C':
                v=np.array([profile[k]['voltage'] for k in train.index])
                ordered=np.sort(v)
                i=np.argmax(np.diff(ordered)[1:-1])+1
                cut=ordered[i:i+2].mean()
                low=profile[cell]['voltage']<cut
                train=train[(v<cut)==low]
            assert cell not in train.index
            n=len(train)
            table.loc[part.index,'references']=n
            if n<4:
                continue
            def fit(bank):
                return f._lifetime([profile[k] for k in [*bank.index,cell]],
                                   bank.truth.to_numpy()+50,tag,low)
            full=fit(train)
            estimates=np.array([fit(train.drop(k)) for k in train.index])
            # Reduce the jackknife adjustment for unstable and outlying cases.
            uncertainty=estimates.std()*np.sqrt(n-1)
            shift=(n-1)*(full-estimates.mean())/(1+(uncertainty/5)**2)
            table.loc[part.index,'adjustment']=np.clip(shift,-3,3)*np.minimum(part.pred/100,1)
    table['adjusted']=table.pred+table.adjustment
    table.to_csv(OUT/'prior.csv',index=False)
    for name,g in table.groupby('dataset'):
        e=abs(g.adjusted-g.truth)
        print(name,e.groupby(g.cell_id).mean().mean(),e.max(),e[g.cycle==50].mean())
    print(table.query("cycle==50 and dataset=='XJTU'").groupby('batch').references.describe())


if __name__=='__main__':
    run()
