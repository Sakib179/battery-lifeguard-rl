"""Causal multi-head attention over completed charges, including pre-load relaxation.

No past discharge, discharge-capacity, test label or cycle-count endpoint inputs.
The post-charge rest is a later cutoff than Notebook 24's 0.2 A taper.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

SEEDS = (30, 31, 32)
LAGS = (0, 1, 2, 3, 5, 9, 18, 32)
SIGNALS = "qi v0 v1 v30 v120 v300 qcc qcv tcv i60 i240 i600 rest299".split()
INPUTS = SIGNALS + "rest1 q415 q390 q395 q375 v_end charge_anchor_pp".split()


def features(d):
    """Integrated charge supplies an anchor. The network estimates a residual in pp."""
    q = d.qi
    x = d[SIGNALS].copy()
    x["pol"] = d.rest1 - d.rest299
    x["dv"] = d.v1 - d.v0
    x["phase"] = d.q415 - d.q390
    x["tail"] = d.qi - d.q415
    x["shape"] = d.q395 - d.q375
    x["rate"] = (d.rate == "3C").astype(float)
    x["age"] = np.log1p(d.cycle)
    x["warm"] = np.exp(-d.cycle / 6.)
    x["is_first"] = d.cycle.eq(1).astype(float)
    x["is_second"] = d.cycle.eq(2).astype(float)
    x["drag"] = d.v_end - d.rest299
    x["terminal"] = d.v_end
    x["taper"] = q - d.charge_anchor_pp
    cols = "qi v0 qcc qcv rest299 tcv v120 v300 i240 i600 taper".split()
    shifts = x[cols].groupby(d.cell_id)
    diffs = [shifts.diff(i).add_suffix(f"_lag{i}") for i in (1, 5, 20)]
    x = pd.concat([x, *diffs], axis=1).fillna(0)
    # A first formation charge includes irreversible loss. The network learns
    # deviations from this approximate offset across training cells.
    anchor = q - 5.4 * d.cycle.eq(1)
    spike = (d.cycle > 2) & (x.qi_lag1 > 2)
    anchor = anchor.mask(spike).groupby(d.cell_id).ffill()
    for name, series in (("excess", q), ("cv_rise", d.qcv)):
        floor = series.groupby(d.cell_id).rolling(50, min_periods=1).min().droplevel(0)
        x[name] = (series - floor - .05).clip(lower=0)
    x["append"] = np.minimum(x.excess, x.cv_rise)
    return x, anchor, spike


class ChargeAttention(nn.Module):
    """Three attention heads compare the current charge with a causal lag bank."""
    def __init__(self, channels):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(channels, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.kv = nn.Linear(24, 30)
        self.query = nn.Linear(24, 15)
        self.out = nn.Sequential(nn.Linear(39, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x, idx):
        h = self.hidden(x)
        query = self.query(h[idx[:, 0]]).view(-1, 1, 3, 5)
        keys, values = self.kv(h[idx]).view(len(idx), idx.shape[1], 2, 3, 5).unbind(2)
        weights = (query * keys).mean(-1).softmax(1)
        context = (values * weights.unsqueeze(-1)).sum(1).flatten(1)
        return self.out(torch.cat([context, h[idx[:, 0]]], 1)).flatten()


def guard(d, estimates):
    """Limit implausible gains when CV grows strongly despite declining CC."""
    p = estimates.copy()
    for _, g in d.groupby("cell_id"):
        cc, cv, q = (g[k].to_numpy() for k in ("qcc", "qcv", "qi"))
        j = g.index
        anchor = None
        for i in range(5, len(g)):
            if q[i] - np.median(q[i-3:i]) > 2.:
                p[j[i]] = p[j[i-1]] + np.clip(cc[i] - cc[i-1], -1., 2.)
            if i < 22:
                continue
            if anchor is None:
                start = max(10, i-60)
                a = np.argmin(q[start:i-5]) + start
                if (max(q[max(2, a-50):a]) > q[a] + .5 and q[i] - q[a] > .6
                        and cc[a] - cc[i] > .6 and cv[i] - cv[a] > 1.4):
                    anchor = a
            if anchor is not None:
                prior = slice(anchor-3, anchor+1)
                cap = np.mean(p[j[prior]]) + .7 * (cc[i] - np.mean(cc[prior]))
                p[j[i]] = min(cap, p[j[i]])
                if p[j[i]] < cap - .4:
                    anchor = None
    return p


def fit(z, idx, ids, labels, test, seed, steps):
    torch.manual_seed(seed)
    model = ChargeAttention(z.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0006)
    for _ in range(steps):
        pick = torch.randint(len(ids), (256,))
        unique, subset = torch.unique(idx[ids[pick]], return_inverse=True)
        pred = model(z[unique], subset)
        loss = torch.sqrt((pred - labels[pick])**2 + .02**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    with torch.no_grad():
        return model(z, idx[test]).numpy()


def predict(frame, seeds=SEEDS, steps=450):
    """Return one held-out prediction per input row in the original order."""
    torch.set_num_threads(1)
    d = frame[["cell_id", "cycle", "rate", "fold", *INPUTS]].reset_index(drop=True)
    if (d.duplicated(["cell_id", "cycle"]).any() or d.fold.isna().any()
            or d.groupby("cell_id").fold.nunique().max() != 1):
        raise ValueError("Need unique cycles with entire cells held out together")
    d = d.sort_values(["cell_id", "cycle"])
    order = d.index.to_numpy()
    d = d.reset_index(drop=True)
    x, q, spike = features(d)
    pos = np.arange(len(x))
    start = pos - d.groupby("cell_id").cumcount().to_numpy()
    idx = torch.tensor(np.maximum(pos[:, None] - np.array(LAGS), start[:, None]))
    result = np.empty(len(d))
    with torch.random.fork_rng(devices=[]):
        for fold, group in d.groupby("fold"):
            tr = d.fold.ne(fold) & ~spike
            ids = np.flatnonzero(tr)
            test = group.index.to_numpy()
            train = x.loc[tr]
            z = torch.Tensor(((x - train.mean()) / train.std().clip(1e-8)).clip(-5, 5).to_numpy())
            target = frame.observed_soh_pct.iloc[order[ids]].to_numpy() - q.iloc[ids].to_numpy()
            values = [fit(z, idx, ids, torch.Tensor(target), test, seed, steps) for seed in seeds]
            result[test] = q.iloc[test].to_numpy() + np.mean(values, axis=0)
    result[order] = guard(d, result)
    return result
