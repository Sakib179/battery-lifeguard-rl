"""Rebuild the combined development benchmark from local archives and N29/32 baselines."""
from contextlib import redirect_stdout
from io import StringIO
import pandas as pd
import torch
from . import benchmark33 as b, posterior34, formation34, jackknife34, anchor35, gate35, crossgate35
from .jackknife34 import OUT


def combined():
    keys=['dataset','cell_id','cycle','truth']
    ext=pd.read_csv(OUT/'latest_external.csv')
    base=pd.read_csv(b.OUT/'external_forecasts.csv').query('truth>0')
    assert len(base)==len(ext)==1338
    ext=base[keys+['ensemble32','phase']].merge(ext,on=keys,validate='1:1')
    assert len(ext)==1338 and ext.cell_id.nunique()==47
    x=pd.read_csv(b.OUT/'xjtu_forecasts.csv')
    assert len(x)==546 and x.cell_id.nunique()==22
    common=['previous','selected']
    a=x.rename(columns={'attention29':'previous','memory':'selected'})
    d=ext.rename(columns={'ensemble32':'previous','support_choice':'selected'})
    data=pd.concat([a[keys+common+['batch','fold']],d[keys+common]],ignore_index=True)
    assert not data.duplicated(keys[:3]).any()
    metrics,cells=b.score(data,common)
    overall,_=b.score(d.assign(dataset='All external'),common)
    results=pd.concat([metrics,overall],ignore_index=True)
    results.to_csv(OUT/'combined_metrics.csv',index=False)
    cells.to_csv(OUT/'combined_cells.csv',index=False)
    data.to_csv(OUT/'combined_forecasts.csv',index=False)
    return results.query("window=='rolling'")[['dataset','model','cells','rows','mae','pooled','maximum','passes']]


def run():
    torch.set_num_threads(1)
    previous=pd.read_csv(OUT/'latest_external.csv') if (OUT/'latest_external.csv').exists() else None
    print('Extracting external reference and query cells',flush=True)
    features=b.load_external(pd.read_csv(b.EXTERNAL/'manifest.csv'))
    sensors=b.sensors33.build()
    print('Rebuilding XJTU and external baselines',flush=True)
    b.run(external_features=features,sensors=sensors)
    print('Extracting auxiliary protocols',flush=True)
    aux=b.sensors33.build(True)
    print('Replaying lifetime updates and fitting gates',flush=True)
    with redirect_stdout(StringIO()):
        posterior34.run(sensors)
        formation34.run(aux,sensors)
        jackknife34.run(sensors,features)
        anchor35.run(features)
        gate35.run(sensors,aux)
        crossgate35.run(features)
    if previous is not None:
        latest=pd.read_csv(OUT/'latest_external.csv')
        pd.testing.assert_frame_equal(previous,latest,atol=.001,rtol=0)
    return combined()


if __name__=='__main__':
    print(run().round(4).to_string(index=False))
