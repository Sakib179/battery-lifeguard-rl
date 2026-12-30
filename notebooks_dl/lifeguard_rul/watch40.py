"""Retrospective check of the frozen Notebook 38 near-EOL watch on all tasks."""
import pandas as pd
from .transfer40 import OUT


def run():
    x=pd.read_csv(OUT/'whole_cycles.csv')
    x=x[['dataset','cell_id','cycle','point','truth']]
    ext=pd.read_csv(OUT/'matched.csv').rename(columns={'matched':'point'})
    d=pd.concat([x,ext[x.columns]],ignore_index=True)
    d['eligible']=d.point<=20
    d['lower']=(d.point.round()-5).clip(lower=0)
    d['upper']=d.lower+10
    d['hit']=d.truth.between(d.lower,d.upper)
    d['error']=abs(d.truth-d.point)
    rows=[]
    for name,g in d.groupby('dataset'):
        for mode,z in [('all',g),('watch',g[g.eligible])]:
            rows.append(dict(dataset=name,mode=mode,cells=z.cell_id.nunique(),rows=len(z),
                fraction_pct=100*len(z)/len(g),mae=z.error.mean(),coverage=100*z.hit.mean(),
                miss_beyond20=int((z.truth>20).sum()) if mode=='watch' else None))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'watch.csv',index=False)
    print(result.query("mode=='watch'").round(2).to_string(index=False))


if __name__=='__main__':
    run()
