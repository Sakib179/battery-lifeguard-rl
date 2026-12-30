"""Source-only benchmark on disjoint Stanford_2 IDs."""
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
import numpy as np
from . import cohort41 as data,stack41
from .cohort41 import OUT


def evaluate(source,target):
    train,_,left=source
    test,_,right=target
    assert set(train).isdisjoint(test)
    for field in ['signal','capacity']:
        assert set(left[field]).isdisjoint(right[right.status=='eligible'][field])
    OUT.mkdir(exist_ok=True)
    pd.concat([left,right]).to_csv(OUT/'audit.csv',index=False)
    model,w=stack41.fit(train)
    pd.DataFrame(w,columns=['mean','median','rul','eol','ridge','capacity','fraction']).to_csv(
        OUT/'weights.csv',index=False)
    x,a,d=stack41.join(test,sorted(test))
    methods=['reference','ensemble','stack']
    d[methods]=model(x,a)
    assert np.isfinite(d[methods]).all().all() and not d.duplicated(['cell_id','cycle']).any()
    d['lower']=(d['stack'].round()-5).clip(lower=0)
    d['upper']=d.lower+10
    d.to_csv(OUT/'predictions.csv',index=False)
    rows=[]
    for m in methods:
        e=abs(d[m]-d.truth)
        avg=lambda values:values.groupby(d.cell_id).mean().mean()
        lo=(d[m].round()-5).clip(lower=0)
        rows.append(dict(method=m,cells=len(test),rows=len(d),mae=avg(e),maximum=e.max(),
            early50=e[d.cycle==50].mean(),early100=e[d.cycle==100].mean(),
            eol_mape=100*avg(e/(d.truth+d.cycle)),hit10=100*avg(d.truth.between(lo,lo+10))))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'scores.csv',index=False)
    print(right.status.value_counts())
    print(scores.round(3).to_string(index=False))
    bundle()


def bundle():
    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.is_file():
                z.write(f,f.name)


def run():
    source=data.extract('Stanford')
    target=data.extract('Stanford_2',source[1].copy())
    evaluate(source,target)


if __name__=='__main__':
    run()
