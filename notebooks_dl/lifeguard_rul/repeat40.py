"""R3 phase stability experiment using only past completed load repetitions."""
import numpy as np
import pandas as pd
from .transfer40 import OUT
from .signature38 import build
from .influence40 import profiles,predict


def run(frames=None):
    d=pd.read_csv(OUT/'dynamic.csv')
    r=d[d.batch=='R3']
    if frames is None:
        frames=build(set(r.cell_id))
    data={}
    for t in r.cycle.unique():
        for c in r.cell_id.unique():
            # Twelve consecutive forecast origins cover two full six-load blocks.
            data[c,t]=np.stack([profiles(frames[c], 'R3',t-j) for j in range(12)])
    d['phase_average']=d.limited
    d['phase_median']=d.limited
    for (t,fold),query in r.groupby(['cycle','fold']):
        bank=r[(r.cycle==t)&(r.fold!=fold)]
        labels=bank.truth.to_numpy()+t
        vec=np.stack([data[c,t] for c in bank.cell_id],axis=2)
        for row in query.itertuples():
            vals=np.array([predict(x,labels,q) for x,q in zip(vec,data[row.cell_id,t])])
            np.testing.assert_allclose(vals[0],row.forecast+t,atol=1e-6)
            d.loc[row.Index,['avg_shift','median_shift','phase_sd']]=[
                vals.mean()-vals[0],np.median(vals)-vals[0],vals.std()]
    for key,g in r.groupby('cell_id'):
        idx=g.sort_values('cycle').index
        for name,col in [('phase_average','avg_shift'),('phase_median','median_shift')]:
            # The original smoothing averages earlier EOL estimates as well.
            shift=d.loc[idx,col].expanding().mean()
            d.loc[idx,name]+=shift
    metrics=[]
    for m in ['limited','phase_average','phase_median']:
        err=abs(d[m]-d.truth)
        metrics.append(dict(method=m,mae=err.groupby(d.cell_id).mean().mean(),
            maximum=err.max(),r3=err[d.batch=='R3'].mean(),hit10=100*(abs(d[m].round()-d.truth)<=5).groupby(d.cell_id).mean().mean()))
    scores=pd.DataFrame(metrics)
    print(scores.round(3).to_string(index=False))
    d.to_csv(OUT/'repeated.csv',index=False)
    scores.to_csv(OUT/'repeat_metrics.csv',index=False)


if __name__=='__main__':
    run()
