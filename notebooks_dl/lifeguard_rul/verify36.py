"""Recompute development metrics on the exact original battery and cycle keys."""
import numpy as np
import pandas as pd
from . import benchmark33 as b
from .jackknife34 import OUT


def run():
    ext=pd.read_csv(OUT/'latest_external.csv')
    sdu=pd.read_csv(OUT/'normalize_predictions.csv').query('truth>0')
    keys=['cell_id','cycle','truth']
    mask=ext.dataset=='SDU'
    pd.testing.assert_frame_equal(ext.loc[mask,keys].reset_index(drop=True),sdu[keys].reset_index(drop=True))
    ext.loc[mask,'support_choice']=sdu.supported_full.to_numpy()
    ext=ext.rename(columns={'support_choice':'forecast'})
    x=pd.read_csv(b.OUT/'xjtu_forecasts.csv').rename(columns={'memory':'forecast'})
    base=pd.read_csv(b.REF/'rolling.csv').query('primary')
    pd.testing.assert_frame_equal(x[keys+['fold']],base[keys+['fold']].reset_index(drop=True))
    original=pd.read_csv(b.EXTERNAL/'predictions.csv').query('actual>0').rename(columns={'actual':'truth'})
    def sorted_rows(table):
        return table[keys+['dataset']].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(sorted_rows(ext),sorted_rows(original))
    assert len(x)==546 and len(ext)==1338 and x.cell_id.nunique()==22 and ext.cell_id.nunique()==47
    df=pd.concat([x[keys+['dataset','batch','fold','forecast']],ext],ignore_index=True)
    assert not df.duplicated(['cell_id','cycle']).any()
    scores,cells=b.score(df,['forecast'])
    total,_=b.score(ext.assign(dataset='All external'),['forecast'])
    summary=pd.concat([scores,total],ignore_index=True)
    for name,table in [('forecasts',df),('metrics',summary),('cells',cells)]:
        table.to_csv(OUT/f'final36_{name}.csv',index=False)
    print(summary.query("window=='rolling'")[['dataset','cells','rows','mae','pooled','maximum','passes']])


if __name__=='__main__':
    run()
