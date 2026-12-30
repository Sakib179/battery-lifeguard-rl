"""Empirical width requirements, calculated on all scored updates without filtering."""
import numpy as np
import pandas as pd
from .cohort41 import ROOT,OUT
from .validation41 import bundle


def populations():
    d=pd.read_csv(OUT/'selection.csv')
    for task,g in d.groupby('dataset'):
        yield task,g,'pred'
        if task in ['XJTU','XJTU-multi']:
            for batch,w in g.groupby('batch'):
                yield task+' '+batch,w,'pred'
    for name,g in pd.read_csv(ROOT/'reports/lifeguard_validation39/points.csv').groupby('dataset'):
        if name in ['MICH','HUST']:
            yield name,g,'point'
    for archive,method in [('chemistry','chemistry'),('stanford','pred')]:
        df=pd.read_csv(ROOT/f'reports/lifeguard_validation40/{archive}.csv')
        yield df.dataset.iloc[0],df,method
    yield 'Stanford_2 source',pd.read_csv(OUT/'predictions.csv'),'stack'
    yield 'Stanford_2 adapted',pd.read_csv(OUT/'adapted.csv'),'adapted'


def run():
    rng=np.random.default_rng(412)
    results=[]
    for task,d,col in populations():
        assert not d.duplicated(['cell_id','cycle']).any()
        assert np.isfinite(d[col]).all() and (d[col]>=0).all()
        age=d.cycle.to_numpy()
        assert (d.truth>0).all() and d.assign(eol=d.truth+age).groupby('cell_id').eol.nunique().eq(1).all()
        # Smallest integer half-width r satisfying max(0,p-r) <= y <= max(0,p-r)+2r.
        # When the lower bound reaches zero, covering y needs only 2r >= y.
        p=np.rint(d[col].to_numpy())
        y=d.truth.to_numpy()
        need=np.where(y<p,p-y,np.minimum(y-p,np.ceil(y/2))).astype(int)
        assert (need>=0).all()
        low=np.maximum(0,p-need)
        assert ((low<=y)&(y<=low+2*need)).all()
        previous=np.maximum(0,p-need+1)
        assert not ((need>0)&(previous<=y)&(y<=previous+2*(need-1))).any()
        count=d.groupby('cell_id').cycle.transform('size')
        weights=1/count.to_numpy()/d.cell_id.nunique()
        cdf=np.cumsum(np.bincount(need,weights=weights))
        radius=int(np.searchsorted(cdf,.9-1.e-12))
        hit=pd.Series(need<=5,index=d.index).groupby(d.cell_id).mean().to_numpy()
        boot=rng.choice(hit,size=(10000,len(hit))).mean(axis=1)
        results.append(dict(task=task,cells=len(hit),rows=len(y),hit10=100*hit.mean(),
                            lower=100*np.quantile(boot,.025),upper=100*np.quantile(boot,.975),
                            width90=2*radius,width95=2*int(np.searchsorted(cdf,.95-1.e-12)),
                            meet90_cells=int((hit>=.9).sum()),always_miss=int((hit==0).sum())))
    result=pd.DataFrame(results)
    result.to_csv(OUT/'widths.csv',index=False)
    print(result.round(2).to_string(index=False))
    bundle()


if __name__=='__main__':
    run()
