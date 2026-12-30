"""Battery-level uncertainty audit of frozen predictions."""
import numpy as np
import pandas as pd
from .local38 import OUT, REPORTS

KEY=['dataset','cell_id','cycle']


def prepare(refined=False):
    old=pd.read_csv(REPORTS/'lifeguard_validation37/predictions.csv')
    local=pd.read_csv(OUT/'local.csv')
    hust=pd.read_csv(OUT/'hust.csv')
    extra=old[old.dataset.isin(['CALCE','MICH'])].merge(pd.read_csv(OUT/'transfer.csv'),on=KEY,validate='1:1')
    assert len(extra)==1370
    local['point']=local.baseline
    local['spread']=abs(local.StateAwareGP-local['Hybrid PI-Transformer'])
    extra['point']=extra.Proposed
    peers=['XGBoost','Transformer','LSTM','GRU','Reference mean']
    extra['spread']=extra[peers].std(axis=1)
    dev=old[~old.dataset.isin(['CALCE','MICH'])].copy()
    dev['point']=dev.Proposed
    dev['spread']=dev[peers].std(axis=1)
    hust['point']=hust.pred
    hust['spread']=abs(hust.pred-hust['mean'])
    if refined:
        for df,file,col in [(local,'refined','bounded'),(extra,'warp','dilation'),(hust,'warp','warp')]:
            source=pd.read_csv(OUT/(file+'.csv')).set_index(KEY,verify_integrity=True)
            aligned=source.loc[pd.MultiIndex.from_frame(df[KEY])]
            np.testing.assert_allclose(aligned.truth,df.truth)
            df['point']=aligned[col].to_numpy()
        # Delay synthetic extrapolation until enough of the support lifetime has elapsed.
        prior=hust['mean']+hust.cycle
        avg=prior[hust.cycle==50].iloc[0]
        gate=np.clip((hust.cycle/avg-.10)/.40,0,1)
        hust['raw_warp']=hust.point
        hust['point']=gate*hust.point+(1-gate)*hust['pred']
        hust.to_csv(OUT/'gated.csv',index=False)
    for d in (local,extra,dev,hust):
        # Forecast-time relative remaining life plus disagreement of independent approaches.
        d['scale']=(.4+.6*np.sqrt(d.point.clip(lower=0)/(d.cycle+d.point)))*(1+np.log1p(d.spread/20))
        if refined and d is hust:
            # Errors on very long cycles are proportional to remaining duration.
            d['scale']=(d.point+25)**.8
        d['score']=abs(d.point-d.truth)/d.scale
    for name,g in local.groupby('dataset'):
        for cell,x in g.groupby('cell_id'):
            yield x,g[g.cell_id!=cell],'retrospective LOO'
    for _,x in extra.groupby('dataset'):
        yield x,dev,'source transfer'
    yield hust[hust.role=='test'],hust[hust.role=='calibration'],'split calibration'


def evaluate(refined):
    prefix='new_' if refined else ''
    pieces=[]
    for query,cal,design in prepare(refined):
        assert set(query.cell_id).isdisjoint(cal.cell_id)
        q=query[KEY+['point','spread','scale']].copy()
        q['design']=design
        q['flag']=(q.spread>cal.spread.quantile(.95))|((q.point+q.cycle)>(cal.point+cal.cycle).max())
        q['novel_protocol']=design=='source transfer'
        q['lo10']=(q.point-5).clip(lower=0)
        q['hi10']=q.lo10+10
        # One uniformly sampled checkpoint per calibration cell targets marginal
        # coverage for a random issue within a random cell. Max targets full paths.
        ids=cal.cell_id.unique()
        sampled=cal.groupby('cell_id',sort=True).sample(n=1,random_state=38)
        q['n_cal']=len(ids)
        for label,s in [('random',sampled.score),('path',cal.groupby('cell_id').score.max())]:
            for level in [90,95]:
                rank=int(np.ceil((len(ids)+1)*level/100))
                assert rank<=len(ids)
                delta=np.sort(s)[rank-1]*q.scale
                q[f'lo{label}{level}']=(q.point-delta).clip(lower=0)
                q[f'hi{label}{level}']=q.point+delta
        q['truth']=query.truth
        pieces.append(q)
    out=pd.concat(pieces,ignore_index=True)
    assert not out.duplicated(KEY).any() and np.isfinite(out.select_dtypes('number')).all().all()
    out.to_csv(OUT/(prefix+'intervals.csv'),index=False)
    results=[]
    for name,g in out.groupby('dataset'):
        for method in ('10','random90','random95','path90','path95'):
            lo,hi=g['lo'+method],g['hi'+method]
            assert ((lo<=g.point)&(g.point<=hi)).all()
            if method=='10':
                np.testing.assert_allclose(hi-lo,10)
            hit=g.truth.between(lo,hi)
            mean=lambda a:a.groupby(g.cell_id).mean().mean()
            results.append(dict(dataset=name,method=method,cells=g.cell_id.nunique(),rows=len(g),
                                coverage=100*mean(hit),width=mean(hi-lo),
                                path_coverage=100*hit.groupby(g.cell_id).all().mean(),
                                flagged=100*mean(g.flag),mae=mean(abs(g.truth-g.point))))
    df=pd.DataFrame(results)
    df.to_csv(OUT/(prefix+'coverage.csv'),index=False)
    return df


def run():
    evaluate(False)
    return evaluate(True)


if __name__=='__main__':
    print(run().query("method in ['10','random90']").round(2).to_string(index=False))
