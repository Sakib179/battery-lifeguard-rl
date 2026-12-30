"""Verify supplementary transfer splits and score paired improvements."""
import numpy as np
import pandas as pd
from .transfer40 import OUT
from . import report40


def run():
    scores=[]
    base=pd.read_csv(OUT/'transfer.csv')
    rng=np.random.default_rng(40)
    for file,column in [('stanford','pred'),('chemistry','chemistry')]:
        d=pd.read_csv(OUT/(file+'.csv'))
        ds=d.dataset.iloc[0]
        assert d.dataset.nunique()==1
        target=base[base.dataset==ds]
        assert len(target)==len(d.merge(target,on=['cell_id','cycle','truth'],validate='1:1'))==len(d)
        assert d.groupby('cell_id').rotation.nunique().eq(1).all()
        for _,g in d.groupby('rotation'):
            assert g.refs.nunique()==g.additional_refs.nunique()==1
            support=set(g.refs.iloc[0].split('|')+g.additional_refs.iloc[0].split('|'))
            assert len(support)==22 and support.isdisjoint(g.cell_id)
        reference=abs(d.pred22-d.truth).groupby(d.cell_id).mean()
        for k in ['pred22',column]:
            err=abs(d[k]-d.truth)
            cell=err.groupby(d.cell_id).mean()
            low=(d[k].round()-5).clip(lower=0)
            hits=d.truth.between(low,low+10).groupby(d.cell_id).mean()
            gains=rng.choice((reference-cell).values,size=(4000,len(cell))).mean(1)
            scores.append(dict(dataset=ds,model=k,cells=len(cell),rows=len(d),mae=cell.mean(),
                              early=err[d.cycle==50].mean(),worst=err.max(),hit10=100*hits.mean(),
                              gain_lo=np.quantile(gains,.025),gain_hi=np.quantile(gains,.975)))
    table=pd.DataFrame(scores)
    table.to_csv(OUT/'supplement.csv',index=False)
    report40.run()
    print(table.round(2).to_string(index=False))


if __name__=='__main__':
    run()
