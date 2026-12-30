"""HUST supervised 22-cell transfer with no remaining calibration cells."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .hust38 import extract, OUT


def features(q):
    # All filters are trailing. Index i ends at completed cycle i+1.
    x = pd.Series(q)
    t = np.arange(1, len(x)+1)
    level = x.rolling(11, min_periods=1).median().to_numpy()
    base = level[19]
    features = [t, level, base+0*t, level-base, (1-level)/t,
                x.rolling(40,min_periods=2).std().to_numpy()]
    slopes = []
    for width in (20, 80, 200, 500):
        window = np.minimum(t-15, width).clip(1)
        slope = (level[np.maximum(t-1-window,0)] - level)/window
        features.extend([slope, (level-.8)/np.maximum(slope,.00004)])
        slopes.append(slope)
    features.extend([slopes[0]-slopes[1],slopes[1]-slopes[2]])
    for f in (.25,.5,.75):
        features.append(level[(f*t).astype(int)]-level)
    return np.column_stack(features)


def run(cells=None):
    if cells is None:
        cells, _ = extract()
    refs = set(list(cells)[:22])
    rows = []
    X = []
    for key, q in cells.items():
        ages = np.arange(50,len(q),10)
        v = features(q)[ages-2]
        np.testing.assert_allclose(v[0],features(q[:49])[-1])
        X.append(v)
        rows.extend((key,t,len(q)-t) for t in ages)
    d = pd.DataFrame(rows, columns=['cell_id','cycle','truth'])
    train = d.cell_id.isin(refs).to_numpy()
    X = np.vstack(X)
    scaler = StandardScaler().fit(X[train])
    X = np.clip(scaler.transform(X),-5,5)
    y = d.truth.to_numpy()[train]
    age = d.cycle.to_numpy()
    w = 1/d[train].groupby('cell_id').truth.transform('size').to_numpy()
    w /= w.mean()
    estimates = []
    for target in ('life','remaining'):
        labels = y+age[train] if target=='life' else y
        model = ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,
                                     max_features=.7,random_state=38,n_jobs=1)
        model.fit(X[train],labels,sample_weight=w)
        pred = model.predict(X[~train])
        estimates.append(pred-age[~train] if target=='life' else pred)
    ridge = Ridge(alpha=200).fit(X[train],y,sample_weight=w)
    estimates.append(ridge.predict(X[~train]))
    out = d[~train].copy()
    out['pred'] = np.maximum(0,np.median(estimates,axis=0))
    out['dataset']='HUST'
    old = pd.read_csv(OUT/'hust.csv').query("role=='test'").rename(columns={'pred':'previous'})
    paired = out.merge(old, on=['dataset','cell_id','cycle','truth'],validate='one_to_one')
    assert len(out)==len(old)==len(paired) and len(refs)==22
    out.to_csv(OUT/'expanded.csv',index=False)
    for s in [paired.query('cycle==50'),paired]:
        for k in ['previous','pred']:
            print(k,(s[k]-s.truth).abs().groupby(s.cell_id).mean().mean())


if __name__=='__main__':
    run()
