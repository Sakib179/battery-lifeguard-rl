"""Matched trials on 143 cells. These are exploratory comparisons."""
import numpy as np
import pandas as pd
from .cohort41 import OUT
from .validation41 import bundle


def run():
    keys=['cell_id','cycle','truth']
    history=pd.read_csv(OUT/'history.csv')
    recurrent=pd.read_csv(OUT/'gru.csv')
    d=history.merge(recurrent,on=keys,validate='1:1')
    adapt=pd.read_csv(OUT/'adapted.csv')
    pd.testing.assert_frame_equal(d[keys+['adapted']],adapt[keys+['adapted']])
    rows=[]
    for m in ['adapted','point','fusion','gru','joint']:
        e=abs(d[m]-d.truth)
        lower=(d[m].round()-5).clip(lower=0)
        by_cell=lambda a:a.groupby(d.cell_id).mean()
        rows.append(dict(method=m,cells=d.cell_id.nunique(),rows=len(d),mae=by_cell(e).mean(),
                         worst=e.max(),at50=e[d.cycle==50].mean(),at100=e[d.cycle==100].mean(),
                         hit10=100*by_cell(d.truth.between(lower,lower+10)).mean(),
                         improved=int((by_cell(e)<by_cell(abs(d.adapted-d.truth))-1e-8).sum())))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'temporal.csv',index=False)
    print(summary.round(2).to_string(index=False))
    bundle()


if __name__=='__main__':
    run()
