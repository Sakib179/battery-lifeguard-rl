"""Battery-balanced interval replay, with previously unavailable in-domain MICH calibration."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'reports/lifeguard_validation38'
OUT=ROOT/'reports/lifeguard_validation39'
KEY=['dataset','cell_id','cycle']


def radius(cal,coverage=.90):
    # Each calibration cell contributes unit mass regardless of trace length.
    # Reserve one unit at infinity for a new battery.
    count=cal.cell_id.nunique()
    rank=(count+1)*coverage
    if rank>count:
        return np.inf
    scores=abs(cal.truth-cal.point)/cal.unit
    weights=1/cal.groupby('cell_id').cycle.transform('size')
    idx=scores.to_numpy().argsort()
    k=np.searchsorted(weights.to_numpy()[idx].cumsum()+1e-10,rank)
    return scores.iloc[idx[k]]


def scaled(frame):
    x=frame.copy()
    ds=x.dataset.iloc[0]
    if ds=='HUST':
        x['unit']=(x.point+25)**.8
    elif ds=='MICH':
        x['unit']=(x.point+25)**.5
    else:
        # Absolute measurement noise plus protocol-dependent uncertainty in cell lifetime.
        group=x.cell_id.str.split('_').str[1]
        x['unit']=(1+np.minimum(x.point/50,1))*(1+group.str.startswith('R').astype(float))
    return x


def splits(d):
    for ds,g in d.groupby('dataset'):
        if ds=='CALCE':
            continue
        if ds=='HUST':
            bank=pd.read_csv(OLD/'gated.csv').query("role=='calibration'")
            yield scaled(bank),scaled(g),'19 calibration'
        elif ds=='MICH':
            ids=np.random.default_rng(39).permutation(sorted(g.cell_id.unique()))
            selected=g.cell_id.isin(ids[:19])
            yield scaled(g[selected]),scaled(g[~selected]),'19 calibration'
        else:
            g=scaled(g)
            for key,q in g.groupby('cell_id'):
                yield g[g.cell_id!=key],q,'OOF replay'


def run():
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(OLD/'new_intervals.csv')
    pieces=[]
    for cal,x,design in splits(d):
        assert set(cal.cell_id).isdisjoint(x.cell_id)
        q=x[KEY+['point','unit','lorandom90','hirandom90','lo10','hi10']].copy()
        q['scheme']=design
        q['calibration_cells']=cal.cell_id.nunique()
        for level in (90,95):
            r=radius(cal,level/100)*q.unit
            q['lo'+str(level)]=(q.point-r).clip(lower=0)
            q['hi'+str(level)]=q.point+r
        q['truth']=x.truth
        pieces.append(q)
    pred=pd.concat(pieces,ignore_index=True)
    assert not pred.duplicated(KEY).any()
    assert np.isfinite(pred.select_dtypes('number')).all().all()
    pred.to_csv(OUT/'intervals.csv',index=False)
    rows=[]
    for name,g in pred.groupby('dataset'):
        for method in ['10','random90','90','95']:
            lo,hi=g['lo'+method],g['hi'+method]
            assert ((lo<=g.point)&(g.point<=hi)).all()
            hit=g.truth.between(lo,hi)
            # Proper interval score penalizes undercoverage outside either boundary.
            alpha=.05 if method=='95' else .1
            loss=hi-lo+2/alpha*((lo-g.truth).clip(lower=0)+(g.truth-hi).clip(lower=0))
            avg=lambda v:v.groupby(g.cell_id).mean().mean()
            rows.append(dict(dataset=name,method=method,cells=g.cell_id.nunique(),updates=len(g),
                             width=avg(hi-lo),coverage=100*avg(hit),interval_score=avg(loss)))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'metrics.csv',index=False)
    return result


if __name__=='__main__':
    print(run().query("method in ['90','random90']").round(2).to_string(index=False))
