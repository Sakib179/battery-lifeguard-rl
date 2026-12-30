"""Nested whole-battery kernel attention on causal XJTU degradation signatures."""
from argparse import ArgumentParser
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import softmax

from .evidence40 import benchmark, ROOT
from .xjtu_temporal_features import _summarize, nb26
from .transformer42_xjtu import CHANNELS

def load_records(table, cache):
    cached = pd.read_pickle(cache) if cache else {}
    for cell, g in table.groupby('cell_id'):
        if cell in cached:
            yield cell, cached[cell]['cycles']
            continue
        raw = nb26.load_raw_cell(cell, ROOT)
        raw['cycle_data'] = [cycle for cycle in raw['cycle_data']
                             if int(cycle['cycle_number']) <= g.cycle.max()]
        cycles, _ = _summarize(raw, cell.split('_')[1])
        yield cell, cycles


def frame(records):
    values = []
    index = []
    for age, record in sorted(records.items()):
        charge = record.get('charge27', [np.nan] * 8)
        health = [record.get(c, np.nan) for c in CHANNELS]
        values.append([*health, *charge, bool(record.get('is_ref', False))])
        index.append(age)
    return pd.DataFrame(values, index=index, columns=[*CHANNELS, *range(8), 'is_ref'])


def signature(data, age, use_charge):
    completed = data.loc[data.index < age].copy()
    completed.loc[~completed['is_ref'].astype(bool), ['soh', 'v_mean', 'ir_s', 'r4_slow']] = np.nan
    completed.drop(columns='is_ref', inplace=True)
    beginning = completed.loc[5:22].median().to_numpy()
    middle = completed.loc[max(20, age-40):age-20].median().to_numpy()
    recent = completed.loc[age-19:].median().to_numpy()
    now = (np.nanmedian(np.stack([data.loc[data.index <= age, list(range(8))].tail(5).median(),
                                  recent[-8:]]), axis=0)
           if use_charge else recent[-8:])
    return np.stack([beginning, recent, recent-beginning, recent-middle,
                     np.r_[recent[:len(CHANNELS)], now]])


def attend(reference, label, query, variant, temperature):
    if len(label) < 2:
        return np.nan
    center = np.nanmedian(reference, axis=0)
    scale = np.nanmedian(np.abs(reference - center), axis=0)
    keep = np.isfinite(query) & np.isfinite(scale) & (scale > 1e-8)
    if not keep.any():
        return float(np.median(label))
    reference = reference[:, keep]
    query = query[keep]
    diff = np.abs((reference - query) / scale[keep])
    observed = np.isfinite(diff)
    distance = np.where(observed, diff.clip(0, 6), 4).mean(axis=1)
    if variant == 'laplace':
        score = -distance / temperature
    else:
        score = -distance**2 / temperature
    return float(softmax(score) @ label)


def forecast(table, frames, use_charge):
    ages = table.cycle.unique()
    cells = table.groupby('cell_id').first()
    cells['life'] = cells.truth + cells.cycle
    views = {(cell, age): signature(frames[cell], age, use_charge)
             for cell in cells.index for age in ages}
    settings = [(kernel, temp, blocks) for kernel in ('laplace', 'gaussian')
                for temp in (0.4, 1.2) for blocks in ((0, 1, 2, 3, 4), (2, 3))]
    predictions = {}
    for (batch, fold), query in table.groupby(['batch', 'fold']):
        support = cells[(cells.batch == batch) & (cells.fold != fold)]
        assert not set(support.index) & set(query.cell_id)
        # Tune temperature and representation exclusively on other batteries.
        # Every inner query excludes its battery from feature scaling and values.
        costs = np.zeros(len(settings))
        for age in (50, 100, 150):
            known = support[support.life > age]
            if len(known) < 3:
                continue
            history = np.stack([signature(frames[cell], age, use_charge) for cell in known.index])
            labels = known.life.to_numpy()
            for i, (kernel, temp, blocks) in enumerate(settings):
                z = history[:, blocks, :].reshape(len(known), -1)
                remain = ~np.eye(len(known), dtype=bool)
                errs = [abs(attend(z[mask], labels[mask], row, kernel, temp) - actual)
                        for mask, row, actual in zip(remain, z, labels)]
                costs[i] += np.mean(errs)
        kernel, temp, blocks = settings[costs.argmin()]
        for r in query.itertuples():
            usable = support[support.life > r.cycle]
            q = views[(r.cell_id, r.cycle)][list(blocks)].ravel()
            if len(usable) >= 2:
                z = np.stack([views[(cid, r.cycle)][list(blocks)].ravel() for cid in usable.index])
                result = attend(z, usable.life.to_numpy(), q, kernel, temp) - r.cycle
            else:
                result = np.nan
            predictions[r.Index] = max(0, result) if np.isfinite(result) else r.pred
    return pd.Series(predictions).reindex(table.index)


def run(out, cache=None):
    d = benchmark()
    history = {cell: frame(records) for cell, records in load_records(d, cache)}
    for r in d.itertuples():
        current = r.dataset in ('XJTU-early', 'XJTU', 'XJTU-multi')
        full = history[r.cell_id]
        prefix = full.loc[full.index < r.cycle + int(current)]
        if current and r.cycle in prefix.index:
            prefix = prefix.copy()
            prefix.loc[r.cycle, list(CHANNELS)] = 12345
        np.testing.assert_allclose(signature(full, r.cycle, current),
                                   signature(prefix, r.cycle, current))
    pieces = []
    rows = []
    for name, g in d.groupby('dataset'):
        g = g.copy()
        g['attention'] = forecast(g, history, name != 'XJTU-history')
        g['blend'] = (g.pred + (0.05 * (g.attention - g.pred)).clip(-1.5, 1.5)).clip(lower=0)
        pieces.append(g)
        for method in ('pred', 'attention', 'blend'):
            err = (g[method] - g.truth).abs()
            lower = (g[method].round() - 5).clip(lower=0)
            hit = g.truth.between(lower, lower + 10)
            rows.append(dict(dataset=name, model=method, mae=err.groupby(g.cell_id).mean().mean(),
                             maximum=err.max(), coverage10=hit.groupby(g.cell_id).mean().mean()))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(pieces).to_csv(out/'predictions.csv', index=False)
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'reports/lifeguard_validation42/xjtu_kernel')
    p.add_argument('--cache', type=Path, help='Optional trusted temporal XJTU cell pickle')
    args = p.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        run(args.out, args.cache)
