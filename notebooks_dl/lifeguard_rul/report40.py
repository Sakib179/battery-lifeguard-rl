"""Reconcile the frozen comparison and later experimental variants."""
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import pandas as pd
import numpy as np
from .transfer40 import ROOT,OUT


def run():
    digest=(OUT/'frozen.sha256').read_text().split()[0]
    assert sha256((ROOT/'notebooks_dl/lifeguard_rul/transfer40.py').read_bytes()).hexdigest()==digest
    key=['dataset','cell_id','cycle']
    old=pd.read_csv(ROOT/'reports/lifeguard_validation39/points.csv')
    old=old[old.dataset.str.startswith('XJTU')]
    early=pd.read_csv(OUT/'early.csv')
    pulse=pd.read_csv(OUT/'pulse.csv').assign(dataset='XJTU-multi')
    x=old.merge(pd.concat([early,pulse[key+['pred']]]),on=key,validate='1:1')
    assert len(x)==len(old)==770
    d=pd.read_csv(OUT/'matched.csv')
    assert not d.duplicated(key).any() and len(d)==5594
    pd.testing.assert_frame_equal(d.drop(columns='matched'),pd.read_csv(OUT/'transfer.csv'),check_exact=False)
    rows=[]
    def summarize(g,method,task):
        y=g[method]
        e=abs(g.truth-y)
        low=(y-5).clip(lower=0)
        avg=lambda values:values.groupby(g.cell_id).mean().mean()
        rows.append(dict(task=task,method=method,cells=g.cell_id.nunique(),rows=len(g),
                         mae=avg(e),worst=e.max(),early50=e[g.cycle==50].mean(),early100=e[g.cycle==100].mean(),
                         hit10=100*avg(g.truth.between(low,low+10)),ceiling=100*avg(e<=10)))
    for ds,g in x.groupby('dataset'):
        for m in ('point','pred'):
            summarize(g,m,ds)
    for ds,g in d.groupby('dataset'):
        assert len(set(g.refs))==1 and set(g.refs.iloc[0].split('|')).isdisjoint(g.cell_id)
        for m in ('reference','zero','three','matched'):
            summarize(g,m,ds)
            if ds=='SNL':
                for tag,q in g.groupby(g.cell_id.str.split('_').str[2]):
                    summarize(q,m,'SNL-'+tag)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.is_file():
                z.write(f,f.name)
    return metrics


if __name__=='__main__':
    print(run().round(2).to_string(index=False))
