"""Causal lifetime trend correction on existing per-battery updates."""
import pandas as pd
import numpy as np
from .interval39 import OLD,OUT,KEY


def estimate(d):
    data=d.sort_values(KEY).copy()
    groups=[data.dataset,data.cell_id]
    lifetime=data.bounded+data.cycle
    first=lifetime.groupby(groups).transform('first')
    prev=lifetime.groupby(groups).shift(1).fillna(lifetime)
    innovation=lifetime-prev
    # Compare two updates with the anchor. Limit extrapolation and taper near end of life.
    change=lifetime-first
    consistency=np.sign(innovation)==np.sign(change)
    scale=lifetime*.01
    trend=np.where(consistency,scale*np.tanh((change+innovation)/(2*scale)),0.)
    data['trend']=(data.bounded+.5*trend*np.minimum(data.bounded/40,1)).clip(lower=0)
    # Independent correction for compression toward generic peer predictions.
    peers=data[['StateAwareGP','Hybrid PI-Transformer']].mean(axis=1)
    diff=data.baseline-peers
    size=np.minimum(data.baseline*.06,.01*(data.baseline+data.cycle))
    strength=np.exp(-abs(diff)/(4*size.clip(lower=.01)))
    # Large discrepancies occur out of domain, where neither model is reliable.
    step=.5*diff*strength
    data['contrast']=(data.baseline+step).clip(lower=0)
    data['joint']=(data.trend+step).clip(lower=0)
    return data


def run():
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(OLD/'refined.csv')
    x=d.drop(columns='truth')
    result=estimate(x)
    for t in [50,100,150]:
        clip=estimate(x[x.cycle<=t])
        np.testing.assert_allclose(clip.joint,result[result.cycle<=t].joint)
    result['truth']=d.truth
    result.to_csv(OUT/'momentum.csv',index=False)
    rows=[]
    for name,g in result.groupby('dataset'):
        for m in ['baseline','bounded','trend','contrast','joint']:
            e=abs(g[m]-g.truth)
            rows.append(dict(dataset=name,method=m,mae=e.groupby(g.cell_id).mean().mean(),
                             maximum=e.max(),coverage=100*(e<=5).groupby(g.cell_id).mean().mean()))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'momentum_metrics.csv',index=False)
    print(scores.round(3).to_string(index=False))


if __name__=='__main__':
    run()
