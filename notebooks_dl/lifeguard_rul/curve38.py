"""HUST early cycle voltage and current signatures with support-only cross-validation."""
import pickle
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .hust38 import ROOT, OUT


def signature(c):
    current, v, charge, discharge, time = [np.asarray(c[k]) for k in (
        'current_in_A','voltage_in_V','charge_capacity_in_Ah','discharge_capacity_in_Ah','time_in_s')]
    a, b = current>.05, current<-.5
    grid = np.linspace(.03,1.,40)
    vc = np.interp(grid, charge[a],v[a])
    vd = np.interp(grid,discharge[b],v[b])
    rate = -np.interp(grid,discharge[b],current[b])
    q = np.interp(np.linspace(2.85,3.25,25),np.maximum.accumulate(-v[b])[::-1]*-1,
                  discharge[b][::-1])
    summary = [charge.max(),discharge.max(),charge.max()-discharge.max(),
               time[a][-1]-time[a][0],time[b][-1]-time[b][0],
               charge[current>4].max(initial=0),charge[a & (v<3.59)].max(initial=0),
               vc.mean(),vd.mean(),(vc-vd).mean(),(vd+.025*rate).std()]
    return np.r_[summary, vc, vd, q, rate]


def blocks(rows):
    first, last = [np.median([signature(c) for c in rows[i:i+10]],axis=0) for i in (3,39)]
    diff = last-first
    stats = []
    for a in [diff[11:51],diff[51:91],diff[91:116]]:
        stats.extend([a.mean(),a.min(),a.max(),np.log(a.var()+1.e-10)])
    rate = first[116:]
    protocol = np.r_[rate.reshape(5,8).mean(1),rate.std(),np.mean(rate**2),
                     rate.mean(),rate.max(),rate.min(),np.mean(rate**3)]
    return [first[:11],diff[:11],np.r_[stats,diff[:11]],diff[11:116],
            protocol, np.r_[first[:11],diff[:11],stats,protocol],
            np.r_[first[11:51],first[51:91]+.025*rate]]


def predict(x,y):
    scaler = StandardScaler().fit(x[:len(y)])
    x = np.clip(scaler.transform(x),-3,3)
    train = x[:len(y)]
    return np.column_stack([Ridge(alpha=r*x.shape[1]).fit(train,y).predict(x[len(y):])
                            for r in (.1,1.,4.)])


def run():
    split = pd.read_csv(OUT/'hust_split.csv')
    ordered = split[split.role!='ineligible'].reset_index(drop=True)
    assert set(ordered.role.iloc[:22])=={'support','calibration'} and ordered.role.iloc[22:].eq('test').all()
    with ZipFile(ROOT/'Dataset/HUST.zip') as z:
        names = {Path(name).stem:name for name in z.namelist()}
        design = [blocks(pickle.loads(z.read(names[c]))['cycle_data'][:49]) for c in ordered.cell_id]
    y = ordered.eol.iloc[:22].to_numpy()
    candidates, validation = [], []
    for block in zip(*design):
        x = np.stack(block)
        validation.append(np.vstack([predict(np.vstack([np.delete(x[:22],i,axis=0),x[i]]),
                                             np.delete(y,i)) for i in range(22)]))
        candidates.append(predict(x,y))
    loss = np.mean(abs(np.column_stack(validation)-y[:,None]),axis=0)
    weight = np.exp(-loss/25)
    estimate = np.average(np.column_stack(candidates),axis=1,weights=weight)
    eol = dict(zip(ordered.cell_id.iloc[22:],estimate))
    d = pd.read_csv(OUT/'expanded.csv')
    assert set(d.cell_id)==set(eol)
    d['curve'] = np.maximum(0,d.cell_id.map(eol)-d.cycle)
    w = np.exp(-(d.cycle-50)/300)
    d['pred'] = w*d.curve+(1-w)*d.pred
    d.to_csv(OUT/'curve.csv',index=False)
    print('support MAE',loss.round(1))
    for g in [d[d.cycle==50],d]:
        print((g.pred-g.truth).abs().groupby(g.cell_id).mean().mean())


if __name__=='__main__':
    run()
