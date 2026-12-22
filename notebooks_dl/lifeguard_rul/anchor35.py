"""SDU conflict-weighted fusion using a causal cycle-50 source forecast."""
import numpy as np
import pandas as pd
from . import benchmark33 as b
from .jackknife34 import OUT


def fuse(rows, source, persistence=.5):
    initial = rows[rows.cycle==50].set_index('cell_id',verify_integrity=True)
    start = rows.cell_id.map(initial.jack3)
    gap = rows.cell_id.map(source)-start
    # Discount large conflicts with the source-only estimate.
    adjustment = .25*gap*np.exp(-.5*(gap/50)**2)
    anchor = start+50-rows.cycle
    trust = (rows.jack3/100).clip(0,1)
    return (rows.jack3+trust*(adjustment+persistence*(anchor-rows.jack3))).clip(lower=0)


def run(features=None):
    q = pd.read_csv(OUT/'jackknife_predictions.csv')
    m = pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU'")
    if features is None:
        features = b.load_external(m)
    histories = dict(list(features.query("dataset=='SDU' and raw_cycle<50").groupby('cell_id')))
    cells = q.cell_id.unique()
    values = b.alignment32.Ensemble(histories).predict({},[(c,50) for c in cells])
    source = dict(zip(cells,values))
    first = q[q.cycle==50]
    np.testing.assert_allclose(first.cell_id.map(source),first.zero32,rtol=0,atol=1e-6)
    fields = q[['cell_id','cycle','jack3']]
    for name, weight in [('source_only_update',0.),('blend',.5),('persistent',1.)]:
        q[name] = fuse(fields,source,weight)
    for age,group in q.groupby('cycle'):
        short = fields[fields.cycle<=age]
        np.testing.assert_allclose(fuse(short,source).loc[group.index],group.blend)
    full = pd.read_csv(b.OUT/'external_forecasts.csv')
    mask = full.dataset=='SDU'
    pd.testing.assert_frame_equal(full.loc[mask,['cell_id','cycle','truth']].reset_index(drop=True),
                                  q[['cell_id','cycle','truth']])
    full['updated'] = full.phase
    full.loc[mask,'updated'] = q.blend.to_numpy()
    valid = full[full.truth>0]
    assert len(q)==995 and len(valid)==1338 and valid.cell_id.nunique()==47
    metrics,cells = b.score(q[q.truth>0],['jack3','source_only_update','blend','persistent'])
    overall,_ = b.score(pd.concat([valid,valid.assign(dataset='All external')],ignore_index=True),
                        ['updated'])
    metrics = pd.concat([metrics,overall],ignore_index=True)
    for name,d in [('metrics',metrics),('cells',cells),('predictions',q),('external',full)]:
        d.to_csv(OUT/f'anchor_{name}.csv',index=False)
    print(metrics.query("window=='rolling'")[['dataset','model','mae','maximum','passes']])


if __name__=='__main__':
    run()
