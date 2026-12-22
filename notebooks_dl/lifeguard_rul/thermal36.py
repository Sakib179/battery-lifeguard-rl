"""Within-cell thermal sensitivity from independent discharge protocols."""
import numpy as np
import pandas as pd
from . import benchmark33 as b, phase33
from .jackknife34 import OUT

FIELDS=['soh','hyst20','hyst40','cv']


def slopes(aux,channel):
    # Remove linear aging inside each early window. Auxiliary cells only.
    x=[]
    for _,g in aux.groupby('cell_id'):
        for start in [3,18,33]:
            f=g[g.raw_cycle.between(start,start+14)]
            if len(f)!=15:
                continue
            a=f[[channel,*FIELDS]].to_numpy()
            if not np.isfinite(a).all():
                continue
            t=np.column_stack([np.ones(15),np.arange(15)])
            x.append(a-t@np.linalg.lstsq(t,a,rcond=None)[0])
    x=np.vstack(x)
    return (x[:,0]@x[:,1:])/(x[:,0]@x[:,0])


def corrected(g,channel,beta,within):
    early=g[g.raw_cycle<50].copy()
    center=early[channel].median() if within else 25.
    early[FIELDS]=early[FIELDS].to_numpy()-(early[channel].to_numpy()-center)[:,None]*beta
    return phase33.fingerprint(early)


def run(sensors=None,aux=None):
    if sensors is None:
        sensors=b.sensors33.build()
    if aux is None:
        aux=b.sensors33.build(True)
    m=pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU'")
    aux=aux[aux.dataset.str.match('SDU_.*_1[.]0_[23][.]0_4[.]2$') & (aux.raw_cycle<50)]
    assert set(m.cell_id).isdisjoint(aux.cell_id)
    refs=m.query("role=='support'").set_index('cell_id').eol.to_dict()
    h=dict(list(sensors.query("dataset=='SDU'").groupby('cell_id')))
    q=pd.read_csv(OUT/'gate_predictions.csv')
    old=pd.read_csv(OUT/'deep_predictions.csv')
    pd.testing.assert_frame_equal(q[['cell_id','cycle']],old[['cell_id','cycle']])
    q['potential']=old.potential
    queries=list(zip(q.cell_id,q.cycle))
    methods=['potential']
    local=sensors[sensors.cell_id.isin(refs) & (sensors.raw_cycle<50)]
    variants=[('aux',aux),('local',local)]
    variants.extend((f'omit{i}',local[local.cell_id!=c]) for i,c in enumerate(refs))
    for label,train in variants:
        for channel in ['ambient','average','hot']:
            if label.startswith('omit') and channel!='average':
                continue
            beta=slopes(train,channel)
            for within in [True,False]:
                if channel=='hot' and not within:
                    continue
                name=label+'_'+channel+('_within' if within else '_absolute')
                def signature(g):
                    return corrected(g,channel,beta,within)
                phase=phase33.forecast(h,refs,queries,q.shrink,unsupported=None,signature=signature)
                # Apply only a partial change because auxiliary protocols use faster charging.
                shift=np.clip(phase-q.phase,-20,20)
                q[name]=(q.potential+.5*shift*np.clip(q.potential/100,0,1)).clip(lower=0)
                methods.append(name)
    latest=pd.read_csv(OUT/'latest_external.csv')
    mask=latest.dataset=='SDU'
    valid=q[q.truth>0]
    pd.testing.assert_frame_equal(latest.loc[mask,['cell_id','cycle','truth']].reset_index(drop=True),
                                  valid[['cell_id','cycle','truth']].reset_index(drop=True))
    latest.loc[mask,'support_choice']=valid.local_average_absolute.to_numpy()
    assert latest.cell_id.nunique()==47 and len(latest)==1338
    latest.to_csv(OUT/'thermal_external.csv',index=False)
    err=(latest.support_choice-latest.truth).abs()
    print('External',err.groupby(latest.cell_id).mean().mean(),err.max())
    assert len(valid)==796
    scores,_=b.score(valid,methods)
    scores.to_csv(OUT/'thermal_metrics.csv',index=False)
    q[['cell_id','cycle','truth',*methods]].to_csv(OUT/'thermal_predictions.csv',index=False)
    print(scores.query("window=='rolling'")[['model','mae','maximum']])


if __name__=='__main__':
    run()
