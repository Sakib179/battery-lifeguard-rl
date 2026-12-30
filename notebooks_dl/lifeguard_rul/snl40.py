"""Estimate remaining life using the actual test chemistry and degradation phase."""
import numpy as np
import pandas as pd
from .transfer40 import OUT,read
from .match40 import infer


def run(cells=None):
    if cells is None:
        cells=read('SNL',[])
    d=pd.read_csv(OUT/'adapted.csv').query("dataset=='SNL'").copy()
    for key,g in d.groupby('cell_id'):
        ids=g.refs.iloc[0].split('|')+g.additional_refs.iloc[0].split('|')
        assert key not in ids and len(set(ids))==22
        chem=key.split('_')[2]
        ref=[c for c in ids if c.split('_')[2]==chem]
        assert ref
        q=cells[key]
        t=g.cycle.to_numpy()
        matched=infer(q,t,[cells[c] for c in ref])
        # Use an early protocol-specific lifetime prior. Discount as capacity fades.
        temp=float(key.split('_')[3][:-1])
        rate=float(key.split('_')[5].split('-')[-1][:-1])
        weights=[]
        for c in ref:
            a=float(c.split('_')[3][:-1])
            b=float(c.split('_')[5].split('-')[-1][:-1])
            weights.append(np.exp(-.5*((temp-a)/10)**2-.5*((rate-b)/.7)**2))
        prior=np.average([len(cells[c]) for c in ref],weights=weights)
        level=pd.Series(q).rolling(9,min_periods=1).median().to_numpy()
        phase=np.clip((level[19]-level[t-2])/max(level[19]-.8,.02),0,1)
        trust=.25+.75*np.sqrt(phase)
        d.loc[g.index,'chemistry']=trust*matched+(1-trust)*np.maximum(0.,prior-t)
    assert np.isfinite(d.chemistry).all()
    d.to_csv(OUT/'chemistry.csv',index=False)
    for k in ['matched','pred22','chemistry']:
        e=abs(d[k]-d.truth)
        print(k,e.groupby(d.cell_id).mean().mean(),e.max(),e[d.cycle==50].mean())


if __name__=='__main__':
    run()
