"""Hindsight diagnostics only. No outcome-dependent selection is used for deployment."""
import numpy as np
import pandas as pd
from .cohort41 import ROOT,OUT
from .validation41 import bundle

KEY=['dataset','cell_id','cycle','truth']


def read(n,file):
    return pd.read_csv(ROOT/f'reports/lifeguard_validation{n}/{file}.csv')


def combine(parts):
    result=None
    for frame,fields in parts:
        label=[c for c in KEY if c in frame]
        block=frame[label+fields]
        if result is None:
            result=block
        else:
            before=len(result)
            result=result.merge(block,on=label,validate='1:1')
            assert len(result)==before
    return result


def cohorts():
    local=read(38,'refined')
    common=['baseline','StateAwareGP','Hybrid PI-Transformer','fusion','smoothed','pred','bounded']
    for name,g in local.groupby('dataset'):
        table=[(g,common),(read(38,'signature'),['signature'])]
        if name=='XJTU-multi':
            table.extend([(read(40,'repeated'),['point','corrected','jackknife','dynamic','constrained',
                    'combined','partial_cap','limited','phase_average','phase_median']),
                    (read(40,'pulse').rename(columns={'pred':'pulse'}),['pulse'])])
            active='limited'
        else:
            table.extend([(read(38,'phase'),['phase']),(read(38,'slope'),['slope']),
                          (read(39,'momentum'),['trend','contrast','joint']),
                          (read(40,'early').rename(columns={'pred':'lag'}),['lag'])])
            active='lag'
        yield name,combine(table),active
    for file,active in [('chemistry','chemistry'),('stanford','pred')]:
        d=read(40,file)
        yield d.dataset.iloc[0],d[KEY+['zero','reference','three','matched','library','local','pred22',active]],active
    d=combine([(read(41,'duration'),['reference','ensemble','stack','stretch','blend']),
               (read(41,'history'),['point','adapted','fusion']),(read(41,'gru'),['gru','joint'])])
    yield 'Stanford_2',d,'adapted'


def run():
    rows=[]
    for name,g,active in cohorts():
        m=g.drop(columns=KEY,errors='ignore').to_numpy()
        assert np.isfinite(m).all()
        y=g.truth.to_numpy()
        err=np.abs(m-y[:,None])
        floor=np.maximum.reduce([m.min(1)-y,y-m.max(1),np.zeros(len(y))])
        assert (floor<=err.min(1)+1.e-8).all()
        mean=lambda x:pd.Series(x,index=g.index).groupby(g.cell_id).mean().mean()
        current=abs(g[active]-y)
        # Integer endpoints allow 11 outcomes. For the optimistic band bound
        # allow a real-valued endpoint, and permit placing the point anywhere.
        rows.append(dict(dataset=name,models=m.shape[1],cells=g.cell_id.nunique(),updates=len(g),
            actual_mae=mean(current),pick_floor=mean(err.min(1)),blend_floor=mean(floor),
            pick_band_ceiling=100*mean(err.min(1)<=10),blend_band_ceiling=100*mean(floor<=10),
            centered_ceiling=100*mean(floor<=5.5),outside_fraction=100*mean(floor>0)))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'envelope.csv',index=False)
    print(scores.round(2).to_string(index=False))
    bundle()


if __name__=='__main__':
    run()
