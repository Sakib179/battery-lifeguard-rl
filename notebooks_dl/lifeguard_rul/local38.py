"""Frozen point forecast challengers. No fitting on held-out errors."""
from pathlib import Path
import pandas as pd
import numpy as np

REPORTS = Path(__file__).resolve().parents[2] / 'reports'
BASE = REPORTS / 'lifeguard_sdu_posterior_results'
ATT = REPORTS / 'lifeguard_xjtu_attention_rul_results'
DEEP = REPORTS / 'lifeguard_xjtu_rul_deep_prognostics_results'
OUT = REPORTS / 'lifeguard_validation38'
KEY = ['cell_id','fold','cycle']
PEERS = ['StateAwareGP','Hybrid PI-Transformer']


def challenge(inputs):
    """Bound disagreement corrections and carry a fraction of the previous EOL."""
    x = inputs.sort_values(KEY).copy()
    if x.duplicated(KEY).any() or not np.isfinite(x[['baseline',*PEERS]]).all().all():
        raise ValueError('Invalid forecast alignment')
    residual = x[PEERS].sub(x.baseline,axis=0)
    # Move only where both independent architectures agree on the direction.
    consensus = np.median(np.c_[residual, np.zeros(len(x))], axis=1)
    scale = np.maximum(1., .025*(x.baseline+x.cycle))
    x['fusion'] = (x.baseline + .2*scale*np.tanh(consensus/scale)).clip(lower=0)
    previous = (x.baseline+x.cycle).groupby(x.cell_id).shift()
    delta = (previous-x.cycle-x.baseline).fillna(0.)
    # Relax persistence near EOL where the newest estimate carries more information.
    memory = .25*np.minimum(1.,x.baseline/50)*scale*np.tanh(delta/scale)
    x['smoothed'] = (x.baseline + memory).clip(lower=0)
    x['pred'] = (x.fusion + memory).clip(lower=0)
    return x


def run():
    OUT.mkdir(exist_ok=True)
    replay = pd.read_csv(BASE/'replay36.csv')
    rolling = pd.read_csv(BASE/'final36_forecasts.csv').query("dataset=='XJTU'")
    parts=[]
    for name,section,protocol,n in [
            ('XJTU','rolling',None,546),('XJTU-early','early','current_charge',44),
            ('XJTU-history','early','completed_history',44),('XJTU-multi','multi','multi',136)]:
        rows=rolling if section=='rolling' else replay[replay.protocol.eq(protocol)&replay.section.eq(section)]
        if section=='rolling':
            refs=pd.read_csv(DEEP/'rolling_loco_predictions.csv')
        else:
            refs=pd.read_csv(ATT/(section+'.csv'))
            if section=='early':
                refs=refs[refs.protocol.eq(protocol)]
        data=rows[KEY+['forecast','truth']].rename(columns={'forecast':'baseline'}).merge(
            refs[KEY+PEERS],on=KEY,validate='1:1')
        assert len(data)==n
        x=challenge(data.drop(columns='truth'))
        # Replay the first issue alone to ensure subsequent predictions cannot influence it.
        first=challenge(data.loc[data.cycle.eq(50)].drop(columns='truth'))
        np.testing.assert_allclose(first.pred,x.loc[x.cycle.eq(50),'pred'])
        x['truth']=data.truth
        x['dataset']=name
        parts.append(x)
    d=pd.concat(parts,ignore_index=True)
    d.to_csv(OUT/'local.csv',index=False)
    scores=[]
    for ds,g in d.groupby('dataset'):
        for method in ['baseline','fusion','smoothed','pred']:
            e=abs(g[method]-g.truth)
            scores.append(dict(dataset=ds,model=method,macro=e.groupby(g.cell_id).mean().mean(),
                               pooled=e.mean(),maximum=e.max(),at50=e[g.cycle==50].mean(),
                               at100=e[g.cycle==100].mean(),mape=100*(e/(g.truth+g.cycle)).mean()))
    summary=pd.DataFrame(scores)
    summary.to_csv(OUT/'local_metrics.csv',index=False)
    print(summary.round(3).to_string(index=False))
    return d


if __name__=='__main__':
    run()
