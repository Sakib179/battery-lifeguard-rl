"""Compare equal-cell median and voltage-matched temperature slopes."""
import numpy as np
import pandas as pd
from . import thermal36 as th
from .jackknife34 import OUT


def run(sensors=None):
    if sensors is None:
        sensors=th.b.sensors33.build()
    m=pd.read_csv(th.b.OUT/'manifest.csv').query("dataset=='SDU' and role=='support'")
    refs=m.set_index('cell_id').eol.to_dict()
    histories=dict(list(sensors.query("dataset=='SDU'").groupby('cell_id')))
    q=pd.read_csv(OUT/'gate_predictions.csv')
    prior=pd.read_csv(OUT/'thermal_predictions.csv')
    pd.testing.assert_frame_equal(q[['cell_id','cycle']],prior[['cell_id','cycle']])
    q['potential']=prior.potential
    q['pooled']=prior.local_average_absolute
    methods=['potential','pooled']
    early={k:g[g.raw_cycle<50] for k,g in histories.items()}
    params={k:th.slopes(early[k],'average') for k in refs}
    median=np.median(list(params.values()),axis=0)
    floors={k:round(g.floor.median(),1) for k,g in early.items()}
    for name in ('matched','median','partial'):
        def signature(g):
            k=g.cell_id.iloc[0]
            local=np.mean([v for key,v in params.items() if floors[key]==floors[k]],axis=0)
            beta={'matched':local,'median':median,'partial':.5*(local+median)}[name]
            return th.corrected(g,'average',beta,False)
        queries=list(zip(q.cell_id,q.cycle))
        phase=th.phase33.forecast(histories,refs,queries,q.shrink,unsupported=None,signature=signature)
        if name=='median':
            for age,g in q.groupby('cycle'):
                clipped={c:h[h.raw_cycle<age] for c,h in histories.items()}
                replay=th.phase33.forecast(clipped,refs,list(zip(g.cell_id,g.cycle)),
                                           g.shrink,unsupported=None,signature=signature)
                np.testing.assert_allclose(replay,phase[g.index],atol=1e-7,rtol=0)
        delta=np.clip(phase-q.phase,-20,20)
        q[name]=(q.potential+.5*delta*np.clip(q.potential/100,0,1)).clip(lower=0)
        methods.append(name)
    valid=q[q.truth>0]
    assert len(valid)==796
    scores,_=th.b.score(valid,methods)
    external=pd.read_csv(OUT/'latest_external.csv')
    mask=external.dataset=='SDU'
    keys=['cell_id','cycle','truth']
    pd.testing.assert_frame_equal(external.loc[mask,keys].reset_index(drop=True),
                                  valid[keys].reset_index(drop=True))
    external=external.rename(columns={'support_choice':'updated'})
    external.loc[mask,'updated']=valid['median'].to_numpy()
    assert len(external)==1338 and external.cell_id.nunique()==47
    all_groups=pd.concat([external,external.assign(dataset='All external')],ignore_index=True)
    summary,_=th.b.score(all_groups,['updated'])
    scores=pd.concat([scores,summary],ignore_index=True)
    external.to_csv(OUT/'robust_external.csv',index=False)
    scores.to_csv(OUT/'robust_metrics.csv',index=False)
    q[['cell_id','cycle','truth',*methods]].to_csv(OUT/'robust_predictions.csv',index=False)
    print(scores.query("window=='rolling'")[['dataset','model','mae','pooled','maximum','passes']])


if __name__=='__main__':
    run()
