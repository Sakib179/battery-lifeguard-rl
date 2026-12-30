"""Estimate replenishment losses with sub-mAh resolution on the existing 2C folds."""
import numpy as np
import pandas as pd
from .cohort41 import ROOT,OUT
from .xjtu_rul_prognostics import load_raw_cell
from .evidence40 import benchmark


def extract(key):
    raw=load_raw_cell(key,ROOT)
    rows=[]
    for c in raw['cycle_data']:
        t=int(c['cycle_number'])
        if t>=150:
            continue
        time,current,charge,discharge=[np.asarray(c[k],float) for k in
            ('time_in_s','current_in_A','charge_capacity_in_Ah','discharge_capacity_in_Ah')]
        rows.append((key,t,1000*charge.max(),1000*discharge.max(),
                     np.trapezoid(np.maximum(current,0),time)/3.6,
                     np.trapezoid(np.maximum(-current,0),time)/3.6))
    return pd.DataFrame(rows,columns=['cell_id','cycle','q','d','high_q','high_d'])


def profile(data,t):
    d=data.loc[data.index<t]
    # Estimate constant timing offsets from near-extrema of the quantization
    # error using only each battery's prefix. No battery ID exception.
    offset=lambda residual:residual.quantile([.03,.97]).mean()
    charge=d.high_q-offset(d.high_q-d.q)
    discharge=d.high_d-offset(d.high_d-d.d)
    x=np.column_stack([d.q-d.d.shift(),d.high_q-d.high_d.shift(),charge-discharge.shift()])
    # The same rule clips missed samples in both resolutions.
    return np.clip(x[d.index>=10],-4,4).mean(0)


def run(signals=None):
    table=benchmark().query("batch=='2C'").copy()
    if signals is None:
        signals=pd.concat([extract(k) for k in table.cell_id.unique()],ignore_index=True)
    signals.to_csv(OUT/'charge_balance.csv',index=False)
    cells={k:g.set_index('cycle').sort_index() for k,g in signals.groupby('cell_id')}
    for (ds,age),g in table.groupby(['dataset','cycle']):
        t=min(age,150)
        x={k:profile(v,t) for k,v in cells.items()}
        for r in g.itertuples():
            # Reconstruct the original train group at cycle 50 even after some
            # other batteries no longer have an active RUL prediction.
            train=table[(table.fold!=r.fold)&(table.dataset==ds)&(table.cycle==50)]
            assert r.cell_id not in train.cell_id.values
            y=train.truth.to_numpy()+50
            bank=np.stack([x[k] for k in train.cell_id])
            mu=bank.mean(0)
            z=bank-mu
            slope=(z.T@(y-y.mean()))/((z*z).sum(0)+.01)
            forecast=y.mean()+slope*(x[r.cell_id]-mu)
            # Adjust only for the change attributable to current integration.
            scale=min(1,r.pred/60)
            table.loc[r.Index,['rounded','integrated','aligned','delta','delta_aligned']]=[
                *forecast,*(scale*np.clip(forecast[1:]-forecast[0],-4,4))]
    table['corrected']=np.maximum(0,table.pred+table.delta)
    table['calibrated']=np.maximum(0,table.pred+table.delta_aligned)
    table.to_csv(OUT/'balance_predictions.csv',index=False)
    assert np.isfinite(table.corrected).all()
    results=[]
    for name,g in table.groupby('dataset'):
        for method in ['pred','corrected','calibrated']:
            e=abs(g[method]-g.truth)
            results.append(dict(task=name,model=method,mae=e.groupby(g.cell_id).mean().mean(),
                                max_error=e.max(),early=e[g.cycle==50].mean(),
                                hit10=100*(abs(g[method].round()-g.truth)<=5).groupby(g.cell_id).mean().mean()))
    m=pd.DataFrame(results)
    m.to_csv(OUT/'balance_metrics.csv',index=False)
    print(m.round(3).to_string(index=False))


if __name__=='__main__':
    run()
