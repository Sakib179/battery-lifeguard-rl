"""Battery-grouped cross-fit for HUST three-shot trajectory forecast residuals."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from . import hust38

OUT = hust38.OUT.parent/'lifeguard_validation39'


def design(q,g):
    t = g.cycle.to_numpy()
    s = pd.Series(q).rolling(15,min_periods=1).median().to_numpy()
    i = t-2
    a = g.pred.to_numpy()
    b = g.raw_warp.to_numpy()
    x = [a,b,a-b,t,g.spread.to_numpy(),s[i],s[i]-s[19],(s[i]-.8)/b.clip(10),
         (s[i]-.8)/a.clip(10)]
    for f in [.2,.5,.8,.95]:
        j = (i*f).astype(int)
        slope = (s[j]-s[i])/(i-j)
        x.extend([slope,s[i]-s[j],(s[i]-.8)/slope.clip(.00004)])
    for pred in [a,b]:
        lifetime = pred+t
        x.extend([lifetime, lifetime-lifetime[0],
                  lifetime-pd.Series(lifetime).rolling(10,min_periods=1).mean().to_numpy()])
    return np.column_stack(x)


def run(cells=None):
    if cells is None:
        cells,_ = hust38.extract()
    d = pd.read_csv(hust38.OUT/'gated.csv').sort_values(['cell_id','cycle']).reset_index(drop=True)
    support = d.role.eq('calibration')
    assert set(d.cell_id[support])==set(list(cells)[3:22])
    assert set(d.cell_id[~support])==set(list(cells)[22:])
    rows=[]
    for key,g in d.groupby('cell_id'):
        data = design(cells[key],g)
        np.testing.assert_allclose(data[0],design(cells[key][:49],g.iloc[:1])[0])
        rows.append(data)
    x = np.vstack(rows)
    target = d.truth.where(support).to_numpy()
    group = d.cell_id.to_numpy()
    weight = 1/d.groupby('cell_id').cycle.transform('size').to_numpy()
    idx = np.flatnonzero(support)
    test = np.flatnonzero(~support)

    def fit(tr,te):
        w = weight[tr]/weight[tr].mean()
        z = np.clip(StandardScaler().fit(x[tr],sample_weight=w).transform(x),-4,4)
        candidates = [x[te,0],x[te,1]]
        for prior in [x[:,0], x[:,1]]:
            for model in (Ridge(alpha=300),ExtraTreesRegressor(n_estimators=64,
                          n_jobs=1,random_state=39,min_samples_leaf=12,max_features=.65)):
                model.fit(z[tr],target[tr]-prior[tr],sample_weight=w)
                candidates.append(prior[te]+model.predict(z[te]))
        return np.maximum(np.column_stack(candidates),0)

    pred = np.zeros((len(d),6))
    for a,b in GroupKFold(5).split(idx,groups=group[idx]):
        pred[idx[b]] = fit(idx[a],idx[b])
    pred[test] = fit(idx,test)
    out = d[['dataset','cell_id','cycle','truth','role']].copy()
    for lo,hi in [(0,250),(250,750),(750,np.inf)]:
        stage = (x[:,3]>=lo)&(x[:,3]<hi)
        train = stage&support.to_numpy()
        def loss(w):
            err = pred[train]@w-target[train]
            return np.average(np.hypot(err,10),weights=weight[train])+3*w@w
        result = minimize(loss,np.ones(6)/6,bounds=[(0,1)]*6,
                          constraints={'type':'eq','fun':lambda w:w.sum()-1})
        assert result.success
        out.loc[stage,'pred'] = pred[stage]@result.x
    OUT.mkdir(exist_ok=True)
    out = out.loc[test]
    out.to_csv(OUT/'bias.csv',index=False)
    for g in (out.query('cycle==50'),out):
        print((g.pred-g.truth).abs().groupby(g.cell_id).mean().mean())


if __name__=='__main__':
    run()
