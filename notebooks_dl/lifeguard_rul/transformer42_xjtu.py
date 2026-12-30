"""Battery-held-out patch and channel transformers for the Notebook 40 XJTU cohort."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .evidence40 import benchmark, KEY, ROOT
from .xjtu_temporal_features import _summarize, nb26

CHANNELS = ('soh', 'cc_ah', 'cv_ah', 'v_mean', 'i_cv_360', 'ir_s', 'r4_slow')
BATCHES = ('2C', '3C', 'R2.5', 'R3', 'RW')


def histories(pairs, source):
    result = {}
    for cell, rows in pairs.groupby('cell_id'):
        if cell in source:
            records = source[cell]['cycles']
        else:
            raw = nb26.load_raw_cell(cell, ROOT)
            raw['cycle_data'] = [row for row in raw['cycle_data']
                                 if int(row['cycle_number']) < rows.cycle.max()]
            records, _ = _summarize(raw, cell.split('_')[1])
        result[cell] = pd.DataFrame.from_dict(records, orient='index').reindex(columns=CHANNELS)
    return result


def tokens(frame, age, recent):
    prefix = frame.loc[frame.index < age]
    if recent:
        edges = [1, 10, 20, max(21, age-30), max(22, age-20), age-10, age]
    else:
        edges = np.linspace(1, age, 7).astype(int)
    return np.stack([prefix.loc[(prefix.index >= a) & (prefix.index < b)].median().to_numpy()
                     for a, b in zip(edges[:-1], edges[1:])])


class Transformer(nn.Module):
    def __init__(self, mode):
        super().__init__()
        count, width = (6, len(CHANNELS)) if mode == 'patch' else (len(CHANNELS), 6)
        self.mode = mode
        self.embedding = nn.Linear(width, 12)
        self.position = nn.Parameter(torch.randn(1, count, 12) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=12, nhead=3, dim_feedforward=24, batch_first=True, dropout=0.05)
        self.head = nn.Linear(12 + len(BATCHES) + 1, 1)

    def forward(self, data, context):
        if self.mode == 'channel':
            data = data.transpose(1, 2)
        hidden = self.encoder(self.embedding(data) + self.position).mean(1)
        return self.head(torch.cat([hidden, context], dim=1)).squeeze(1)


def batch_prior(train, truth, cells, query):
    distinct = pd.DataFrame({'batch': train, 'life': truth, 'cell': cells}).drop_duplicates('cell')
    averages = distinct.groupby('batch').life.median()
    return averages.reindex(query).fillna(distinct.life.median()).to_numpy()


def forecast(table, frames, mode, seed):
    x = np.stack([tokens(frames[r.cell_id], r.cycle, mode == 'patch')
                  for r in table.itertuples()])
    truth = (table.truth + table.cycle).to_numpy()
    ages = table.cycle.to_numpy()
    batches = table.batch.to_numpy()
    context = np.column_stack([batches[:, None] == np.asarray(BATCHES), np.log(ages / 50)])
    pred = np.full(len(table), np.nan)
    for fold in table.fold.unique():
        test = (table.fold == fold).to_numpy()
        train = ~test & ~table.cell_id.isin(table.loc[test, 'cell_id']).to_numpy()
        assert not set(table.loc[test, 'cell_id']) & set(table.loc[train, 'cell_id'])
        mu = np.nanmedian(x[train], axis=(0, 1))
        sd = np.nanpercentile(x[train], 75, axis=(0, 1)) - np.nanpercentile(
            x[train], 25, axis=(0, 1))
        z = np.nan_to_num(np.clip((x - mu) / np.maximum(sd, 1e-7), -5, 5))
        cells = table.loc[train, 'cell_id'].to_numpy()
        tr = batch_prior(batches[train], truth[train], cells, batches[train])
        te = batch_prior(batches[train], truth[train], cells, batches[test])
        scale = max(10, np.mean(np.abs(truth[train] - tr)))
        torch.manual_seed(seed)
        model = Transformer(mode)
        opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.05)
        X = torch.tensor(z, dtype=torch.float32)
        C = torch.tensor(context, dtype=torch.float32)
        Y = torch.tensor((truth[train] - tr) / scale, dtype=torch.float32)
        counts = table.loc[train, 'cell_id'].value_counts()
        weights = torch.tensor((1 / table.loc[train, 'cell_id'].map(counts)).to_numpy(),
                               dtype=torch.float32)
        for _ in range(45):
            opt.zero_grad()
            losses = nn.functional.smooth_l1_loss(model(X[train], C[train]), Y,
                                                  reduction='none')
            loss = (losses * weights).sum() / weights.sum()
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            life = te + scale * model(X[test], C[test]).numpy()
        pred[test] = np.maximum(0, life - ages[test])
    assert np.isfinite(pred).all()
    return pred


def run(out, cache=None, only=None):
    torch.set_num_threads(1)
    d = benchmark().sort_values(KEY).reset_index(drop=True)
    if only:
        d = d[d.dataset.isin(only)].copy()
    assert not d.empty
    frames = histories(d, pd.read_pickle(cache) if cache else {})
    for r in d.itertuples():
        frame = frames[r.cell_id]
        for recent in (True, False):
            np.testing.assert_allclose(tokens(frame, r.cycle, recent),
                                       tokens(frame.loc[frame.index < r.cycle], r.cycle, recent))
    results = []
    for section, g in d.groupby('dataset'):
        g = g.copy()
        for mode in ('patch', 'channel'):
            g[mode] = np.mean([forecast(g, frames, mode, k) for k in (1, 2, 3)], axis=0)
            g[mode+'_blend'] = (0.95*g.pred + 0.05*g[mode]).clip(lower=0)
        results.append(g)
    all_points = pd.concat(results)
    rows = []
    for section, g in all_points.groupby('dataset'):
        for model in ('pred', 'patch', 'channel', 'patch_blend', 'channel_blend'):
            err = (g[model] - g.truth).abs()
            lower = (g[model].round() - 5).clip(lower=0)
            rows.append(dict(dataset=section, model=model, cells=g.cell_id.nunique(), updates=len(g),
                             mae=err.groupby(g.cell_id).mean().mean(), maximum=err.max(),
                             coverage10=g.truth.between(lower, lower + 10).groupby(g.cell_id).mean().mean()))
    out.mkdir(parents=True, exist_ok=True)
    all_points.to_csv(out/'predictions.csv', index=False)
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'reports/lifeguard_validation42/xjtu')
    parser.add_argument('--cache', type=Path, help='Optional trusted temporal XJTU cell pickle')
    parser.add_argument('--only', nargs='+', help='Optional benchmark section names')
    args = parser.parse_args()
    run(args.out, args.cache, args.only)
