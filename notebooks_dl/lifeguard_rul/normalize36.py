"""Estimate temperature dependence inside the per-cycle attention inputs."""
import numpy as np
import pandas as pd
from . import benchmark33 as b
from .jackknife34 import OUT

FIELDS=['rest299','dc390','qcv','tcv','dc350','v0']


def coefficients(g,channel):
    x=[]
    for a in [3,18,33]:
        part=g[g.raw_cycle.between(a,a+14)]
        z=part[[channel,*FIELDS]].to_numpy()
        t=np.column_stack([np.ones(len(z)),np.arange(len(z))])
        x.append(z-t@np.linalg.lstsq(t,z,rcond=None)[0])
    r=np.vstack(x)
    return r[:,0]@r[:,1:]/(r[:,0]@r[:,0])


def run(features=None,sensors=None):
    m=pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU'")
    if features is None:
        features=b.load_external(m)
    if sensors is None:
        sensors=b.sensors33.build()
    refs=m[m.role=='support'].set_index('cell_id').eol.to_dict()
    raw=features[features.cell_id.isin(m.cell_id)].merge(
        sensors[['cell_id','raw_cycle','average','ambient','hot']],on=['cell_id','raw_cycle'],validate='1:1')
    h=dict(list(raw.groupby('cell_id')))
    aux=dict(list(sensors[sensors.cell_id.isin(m.cell_id)].groupby('cell_id')))
    q=pd.read_csv(OUT/'robust_predictions.csv')
    pairs=list(zip(q.cell_id,q.cycle))
    saved=pd.read_csv(OUT/'gate_predictions.csv')
    pd.testing.assert_frame_equal(saved[['cell_id','cycle']],q[['cell_id','cycle']])
    methods=['median']
    for channel in ['average','ambient','hot']:
        center=25. if channel!='hot' else np.median([h[c].head(49).hot.median() for c in refs])
        slope=np.median([coefficients(h[c],channel) for c in refs],axis=0)
        options=[('full',FIELDS),('curve',['dc390','dc350']),('taper',['tcv','qcv']),
                            ('rest',['rest299','v0'])]
        if channel=='hot':
            options.extend([(style,['rest299','v0']) for style in ['range','within','supported']])
        for name,fields in options:
            name=channel+'_'+name
            frame=raw.copy()
            idx=frame.raw_cycle<50
            delta=frame.loc[idx,channel].to_numpy()-center
            if name=='hot_range':
                low,high=raw.loc[idx & raw.cell_id.isin(refs),channel].quantile([.05,.95])
                delta=np.clip(delta,low-center,high-center)
            if name=='hot_within':
                local=frame.loc[idx].groupby('cell_id')[channel].transform('median')
                delta-=local.to_numpy()-center
            frame.loc[idx,fields]-=delta[:,None]*slope[[FIELDS.index(f) for f in fields]]
            bank=dict(list(frame.groupby('cell_id')))
            model=b.transfernn33.fit({k:bank[k] for k in refs},refs)
            pred=b.forecast('SDU',model,bank,aux,pairs)[:,-1]
            q[name]=(q['median']+.5*np.clip(pred-saved.phase,-20,20)*np.clip(q['median']/100,0,1)).clip(lower=0)
            if name=='hot_supported':
                # At the upper support edge avoid pulling a long projected life
                # back towards the median using weak transfer assumptions.
                life=q['median']+q.cycle
                trust=np.clip((max(refs.values())-life)/50,0,1)
                q[name]=q['median']+trust*(q[name]-q['median'])
                for weight in [.75,1.]:
                    key='supported_full' if weight==1. else 'supported_three_quarters'
                    q[key]=(q['median']+weight*trust*np.clip(pred-saved.phase,-20,20)*
                            np.clip(q['median']/100,0,1)).clip(lower=0)
                    methods.append(key)
                for age,g in q.groupby('cycle'):
                    short={k:bank[k][bank[k].raw_cycle<age] for k in g.cell_id}
                    subset={k:aux[k][aux[k].raw_cycle<age] for k in g.cell_id}
                    subset.update({k:aux[k] for k in refs})
                    replay=b.forecast('SDU',model,short,subset,list(zip(g.cell_id,g.cycle)))
                    np.testing.assert_allclose(replay[:,-1],pred[g.index],atol=1e-7,rtol=0)
            methods.append(name)
    scores,_=b.score(q[q.truth>0].assign(dataset="SDU"),methods)
    scores.to_csv(OUT/'normalize_metrics.csv',index=False)
    q[['cell_id','cycle','truth',*methods]].to_csv(OUT/'normalize_predictions.csv',index=False)
    print(scores.query("window=='rolling'")[['model','mae','maximum']])


if __name__=='__main__':
    run()
