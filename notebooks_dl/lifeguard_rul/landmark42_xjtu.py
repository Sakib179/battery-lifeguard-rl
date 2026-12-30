"""Charge-curve landmark attention with same-protocol battery references."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from .evidence40 import ROOT, benchmark
from .xjtu_rul_prognostics import load_raw_cell

LEVELS = np.arange(3.70, 4.151, .05)
AGE_GRID = (50, 100, 150)


def charge_bands(raw):
    current = np.asarray(raw['current_in_A'], dtype=float)
    t = np.asarray(raw['time_in_s'], dtype=float)
    v = np.asarray(raw['voltage_in_V'], dtype=float)
    starts = np.flatnonzero(current > .2)
    if not len(starts):
        return np.full(len(LEVELS), np.nan)
    a = starts[0]
    ends = np.flatnonzero(current[a:] <= .05)
    b = a + ends[0] if len(ends) else len(current)
    if b - a < 20:
        return np.full(len(LEVELS), np.nan)
    t, v, current = t[a:b], v[a:b], current[a:b]
    q = np.r_[0, np.cumsum(np.diff(t)*(current[:-1]+current[1:])/7200)]
    return np.interp(LEVELS, np.maximum.accumulate(v), q, left=np.nan, right=np.nan)


def load(table):
    frames = {}
    end = table.cycle.max()
    for cell in table.cell_id.unique():
        raw = load_raw_cell(cell, ROOT)
        curves = {int(r['cycle_number']): charge_bands(r) for r in raw['cycle_data']
                  if int(r['cycle_number']) <= end}
        frames[cell] = pd.DataFrame.from_dict(curves, orient='index').sort_index()
    return frames


def signature(curves, age, current):
    past = curves.loc[curves.index < age + int(current)]
    bands = past.diff(axis=1).iloc[:, 1:]
    initial = bands.loc[5:22].median().to_numpy()
    recent = bands.tail(12).median().to_numpy()
    long = bands.tail(40).median().to_numpy()
    return np.stack([initial, recent, recent-initial, recent-long])


def distances(keys, q):
    median = np.nanmedian(keys, axis=0)
    mad = np.nanmedian(np.abs(keys - median), axis=0)
    valid = np.isfinite(q) & np.isfinite(keys).all(axis=0) & (mad > 1e-6)
    if not valid.any():
        return np.zeros(len(keys)), np.zeros((len(keys), len(keys)))
    keys = np.clip((keys[:, valid] - median[valid])/mad[valid], -4, 4)
    q = np.clip((q[valid]-median[valid])/mad[valid], -4, 4)
    return (np.mean((keys-q)**2, axis=1),
            np.mean((keys[:, None]-keys[None, :])**2, axis=2))


def regress(keys, y, q, temperature, correction):
    dist, within = distances(keys, q)
    weights = softmax(-dist / temperature)
    value = weights @ y
    if not correction:
        return value
    gram = np.exp(-within / temperature)
    center = np.eye(len(y)) - 1/len(y)
    rhs = np.linalg.solve(center @ gram @ center + 0.2*np.eye(len(y)), center @ y)
    test = (np.exp(-dist / temperature) - gram.mean(axis=0)) @ center
    # Ridge allows modest extrapolation beyond the convex attention mean.
    kernel = y.mean() + test @ rhs
    return np.clip(kernel, y.min() - 0.1*np.ptp(y), y.max() + 0.1*np.ptp(y))


def predict(g, frames, current):
    cells = g.groupby('cell_id').first()
    cells['life'] = cells.truth + cells.cycle
    ages = set(g.cycle) | set(AGE_GRID)
    profiles = {(cell, age): signature(frames[cell], age, current)
                for cell in cells.index for age in ages}
    options = [(temp, ridge, blocks) for temp in (0.8, 2., 5.) for ridge in (False, True)
               for blocks in ((2, 3), (0, 1, 2, 3))]
    output = {}
    for (batch, fold), subset in g.groupby(['batch', 'fold']):
        refs = cells[(cells.batch == batch) & (cells.fold != fold)]
        assert not set(refs.index).intersection(subset.cell_id)
        errors = np.zeros(len(options))
        for age in AGE_GRID:
            known = refs[refs.life > age]
            if len(known) < 3:
                continue
            data = np.stack([profiles[(c, age)] for c in known.index])
            life = known.life.to_numpy()
            for j, (temp, ridge, blocks) in enumerate(options):
                x = data[:, blocks, :].reshape(len(data), -1)
                errors[j] += np.mean([abs(regress(x[keep], life[keep], q, temp, ridge)-y)
                                      for q, y, keep in zip(x, life, ~np.eye(len(x), dtype=bool))])
        temp, ridge, blocks = options[np.argmin(errors)]
        for r in subset.itertuples():
            age = r.cycle
            known = refs[refs.life > age]
            if len(known) < 2:
                output[r.Index] = r.pred
                continue
            keys = np.stack([profiles[(c, age)][list(blocks)].ravel() for c in known.index])
            q = profiles[(r.cell_id, age)][list(blocks)].ravel()
            output[r.Index] = max(0, regress(keys, known.life.to_numpy(), q, temp, ridge)-age)
    return pd.Series(output).reindex(g.index)


def run(out):
    table = benchmark()
    frames = load(table)
    parts, metrics = [], []
    for name, g in table.groupby('dataset'):
        current = name != 'XJTU-history'
        g = g.copy()
        for r in g.itertuples():
            full = frames[r.cell_id]
            truncated = full.loc[full.index < r.cycle + int(current)]
            np.testing.assert_allclose(signature(full, r.cycle, current),
                                       signature(truncated, r.cycle, current))
        g['landmark'] = predict(g, frames, current)
        g['blend'] = (g.pred + (0.05*(g.landmark-g.pred)).clip(-1.5, 1.5)).clip(lower=0)
        parts.append(g)
        for m in ('pred', 'landmark', 'blend'):
            err = abs(g[m]-g.truth)
            lo = (g[m].round()-5).clip(lower=0)
            metrics.append(dict(dataset=name, model=m, mae=err.groupby(g.cell_id).mean().mean(),
                                maximum=err.max(),
                                coverage10=g.truth.between(lo, lo+10).groupby(g.cell_id).mean().mean()))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(out/'predictions.csv', index=False)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv', index=False)
    print(pd.DataFrame(metrics).round(3).to_string(index=False))


if __name__ == '__main__':
    import warnings
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'reports/lifeguard_validation42/xjtu_landmark')
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        run(args.out)
