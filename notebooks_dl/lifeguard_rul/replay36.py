"""Apply the XJTU memory correction to each replay's own Notebook 29 fit."""
import numpy as np
import pandas as pd
from . import benchmark33 as b
from .jackknife34 import OUT


def run():
    features=b.signals30.build()
    rolling=pd.read_csv(OUT/'final36_forecasts.csv').query("dataset=='XJTU'")
    early=pd.read_csv(b.REF/'early.csv')
    blocks=[]
    for section in ('early','fixed','multi'):
        table=pd.read_csv(b.REF/f'{section}.csv')
        if section=='multi':
            table['protocol']='multi'
        for protocol,g in table.groupby('protocol'):
            block=g.copy()
            if section=='fixed':
                refs=early[(early.protocol==protocol)&(early.cycle==50)&~early.cell_id.isin(g.cell_id)]
                block=pd.concat([g,refs.assign(fold=1)],ignore_index=True)
            pred=b.memory33.predict(features,block)[:len(g)]
            result=g.assign(section=section,forecast=pred)
            assert np.isfinite(pred).all() and (pred>=0).all()
            if section=='early' and protocol=='current_charge':
                check=result.merge(rolling,on=['cell_id','fold','cycle','truth'],validate='1:1')
                assert len(check)==len(result)
                np.testing.assert_allclose(check.forecast_x,check.forecast_y)
            print(section,protocol,len(g),abs(pred-g.truth).mean(),abs(pred-g.truth).max())
            blocks.append(result)
    df=pd.concat(blocks,ignore_index=True)
    df[['section','cell_id','cycle','protocol','fold','truth','forecast']].to_csv(
        OUT/'replay36.csv',index=False)


if __name__=='__main__':
    run()
