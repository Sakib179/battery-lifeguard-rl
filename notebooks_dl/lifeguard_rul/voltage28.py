"""3C cell-level lifetime estimates from completed cycles only.

A small number of aligned physical views are fit at each age. Every scaling
factor, missing-value replacement and view weight is estimated inside training.
"""
from pathlib import Path
import warnings

import numpy as np

from .xjtu_rul_prognostics import load_raw_cell

_AGES = range(50, 151, 10)
_WIDTH = 12


def _signature(row):
    t, i, v, q, d = (np.asarray(row[key], float) for key in (
        'time_in_s', 'current_in_A', 'voltage_in_V', 'charge_capacity_in_Ah',
        'discharge_capacity_in_Ah'))

    def sample(mask, x, y, at):
        valid = mask & np.isfinite(x) & np.isfinite(y)
        if valid.sum() < 10:
            return np.full_like(at, np.nan)
        order = np.argsort(x[valid])
        return np.interp(at, x[valid][order], y[valid][order], left=np.nan, right=np.nan)

    # At constant voltage, seconds per unit log-current decay measure an
    # effective relaxation time. Differences remove absolute clock shifts.
    cv = (v >= 4.18) & (i > .11) & (i < 3.4)
    log_i = np.log(i.clip(.01))
    edges = np.linspace(np.log(.21), np.log(2.8), _WIDTH + 1)
    tau = -np.diff(sample(cv, log_i, t, edges)) / np.diff(edges)
    tau[tau <= 0] = np.nan
    # Compare charge and discharge at equal approximate stored Ah. The
    # weighted midpoint cancels a first-order resistive drop at +6/-2 A.
    discharge = i < -1.8
    capacity = d[discharge].max(initial=0.)
    grid = np.linspace(.20, 1.08, _WIDTH)
    high = sample(i > 5., q, v, grid)
    low = sample(discharge, d, v, capacity - grid)
    return np.stack([tau, high - low, (high + 3 * low) / 4, high])


def prepare(root, cells):
    """Cache independent per-cycle measurements before constructing any folds."""
    curves = {}
    for cid, cell in cells.items():
        if cell['batch'] != '3C':
            continue
        x = np.full((max(_AGES), 4, _WIDTH), np.nan)
        raw = load_raw_cell(cid, Path(root))
        for row in raw['cycle_data']:
            k = int(row['cycle_number'])
            if 1 <= k < len(x):
                x[k] = _signature(row)
        curves[cid] = x
        del raw
    return curves


def _features(x, records, age):
    def period(start, end):
        data = [[records.get(k, {}).get(key, np.nan)
                 for key in ('soh', 'v_chg_start', 'r4_end', 'vc_q07', 'dt_cv_05_02')]
                for k in range(start, end)]
        return np.nanmedian(x[start:end], axis=0), np.nanmedian(data, axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        initial, early = period(5, 17)
        recent, now = period(age - 15, age)
        tau, gap, midpoint, charge = recent
        delta = recent - initial
        tail = np.nanmedian(tau[:4])
        # Give each physical family similar influence despite different
        # sampling densities. All views include low-current CV relaxation.
        anchor = [tail, now[4], now[0], now[0] - early[0]]
        rest = [now[1] - early[1], now[2] - early[2], now[3], now[3] - early[3]]
        return np.stack([
            np.r_[anchor, rest, tau[:4]],
            np.r_[anchor, rest, gap[1::3]],
            np.r_[anchor, rest, midpoint[1::3]],
            np.r_[anchor, rest, charge[1::3]],
            np.r_[anchor, delta[1, 1::3], delta[2, 1::3]],
            np.r_[anchor, tau[:4], delta[0, :4]],
            tau,
        ])


def _lifetimes(features, labels):
    """Training-cell leave-one-out weighting of linear and smooth kernels."""
    x = np.asarray(features).transpose(1, 0, 2)
    n = len(labels)

    def fit(train, test):
        a = x[:, train]
        count = np.isfinite(a).sum(axis=1)
        mean = np.nansum(a, axis=1) / count.clip(1)
        sd = np.nan_to_num(a - mean[:, None]).std(axis=1)
        valid = (count >= .8 * len(train)) & (sd > 1.e-7)
        z = np.nan_to_num((x - mean[:, None]) / sd[:, None].clip(1.e-7))
        z = z.clip(-4., 4.) * valid[:, None] / np.sqrt(valid.sum(1).clip(1))[:, None, None]
        k = z @ z[:, train].transpose(0, 2, 1)
        norms = (z ** 2).sum(axis=2)
        squared = (norms[:, :, None] + norms[:, None, train] - 2 * k).clip(0.)
        kernel = np.concatenate([k, .45 * k + .55 * np.exp(-squared / 3)])
        y = labels[train]
        rhs = np.broadcast_to((y - y.mean())[:, None], (len(kernel), len(y), 1))
        beta = np.linalg.solve(kernel[:, train] + .15 * np.eye(len(y)), rhs)
        return y.mean() + (kernel[:, test] @ beta).squeeze(-1)

    idx = np.arange(n)
    loo = np.hstack([fit(idx[idx != i], [i]) for i in idx])
    error = abs(loo - labels)
    risk = error.mean(1) + .30 * error.max(1)
    weights = np.exp(-4 * (risk - risk.min()) / max(1., risk.min()))
    return np.average(fit(idx, np.arange(n, x.shape[1])), axis=0, weights=weights)


def predict(cells, train_ids, queries, baseline, curves):
    """Blend early lifetime evidence into the baseline, fading as SOH falls."""
    out = np.asarray(baseline, dtype=float).copy()
    train = sorted(train_ids)
    if set(train).intersection(cid for cid, _ in queries):
        raise ValueError('Training and query cells overlap')
    history = {}
    for age in _AGES:
        ids = [c for c in train if c in curves and (cells[c]['eol'] or 0) > age]
        test = sorted({c for c, t in queries if c in curves and t >= age})
        if len(ids) < 7 or not test:
            break
        x = [_features(curves[c], cells[c]['cycles'], age) for c in ids + test]
        y = np.array([cells[c]['eol'] for c in ids], dtype=float)
        for cid, est in zip(test, _lifetimes(x, y)):
            history.setdefault(cid, []).append((age, est))
    for j, (cid, t) in enumerate(queries):
        prefix = [(a, p) for a, p in history.get(cid, ()) if a <= t]
        if not prefix:
            continue
        ages, values = np.asarray(prefix).T
        eol = np.average(values, weights=np.exp2((ages - t) / 25))
        records = cells[cid]['cycles']
        soh = [records[k]['soh'] for k in range(t - 5, t)
               if k in records and np.isfinite(records[k].get('soh', np.nan))]
        if soh:
            gain = .65 / (1 + np.exp((91 - np.median(soh)) / 1.3))
            out[j] += gain * (max(eol - t, 0.) - out[j])
    return out
