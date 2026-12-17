"""Exploratory multi-protocol EOL forecast with train-only cross-cell attention.

The mixed-protocol benchmark uses its own splits, including for 2C and 3C.
All EOL priors in the memory are training-cell labels. Every measured feature
in the additional heads ends before the checkpoint. The GP also sees its charge.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import early29, formation28
from . import xjtu_temporal_gp as gp
from . import xjtu_temporal_transfer as transfer
from .xjtu_rul_prognostics import FeatureCache


def _heads(x, y, target):
    """Local linear cross-attention. Each value transports its observed label
    along the train-fitted ridge slope before similarity weighting.
    """
    center = x[:-1].mean(0)
    z = ((x-center) / x[:-1].std(0).clip(1e-7)).clip(-4,4)
    keys, query = z[:-1], z[-1]
    delta = query - keys
    d = np.square(delta).mean(1)
    logits = -np.array([.1,.5,1.])[:,None] * d
    attention = np.exp(logits-logits.max(1,keepdims=True))
    attention /= attention.sum(1,keepdims=True)
    label = {"inverse":1./y, "log":np.log(y), "direct":y}[target]
    outputs = []
    for penalty in (.2,1.):
        beta = np.linalg.solve(keys.T @ keys + penalty*np.eye(len(query)),
                               keys.T @ (label - label.mean()))
        pred = attention @ (label + delta @ beta)
        if target == "inverse":
            pred = 1./np.maximum(pred, .5/y.max())
        elif target == "log":
            pred = np.exp(pred)
        outputs.extend(pred)
    return np.mean(outputs)


def _profile(cell, t):
    rows = cell["cycles"]

    def mean(key, start, stop):
        return np.nanmean([rows.get(j, {}).get(key, np.nan) for j in range(start,stop)])

    if cell["batch"] == "3C":
        return [mean("i_cv_360",32,50), mean("v_chg_start",32,50), mean("dt_cv_05_02",3,31)]
    if cell["batch"] == "R3":
        # Three full six-cycle blocks average across all discharge rates.
        return [mean("dq_32_34",t-18,t), mean("r4_slow",t-18,t)]
    if cell["batch"] == "RW":
        # First two comparable random-walk blocks after activation.
        return [mean("i_cv_360",22,32), mean("q_cv_ratio",22,50), mean("i_cv_360",33,43)]
    raise ValueError("No retrieval head for protocol")


def _predict(cells, train, queries, prior):
    if set(train).intersection(i for i,t in queries):
        raise ValueError("Overlapping test and training batteries")
    fixed = [j for j,(i,t) in enumerate(queries) if cells[i]["batch"] in ("2C","3C")]
    q = [queries[j] for j in fixed]
    out = np.array(prior, float, copy=True)
    if fixed:
        base = gp.predict(FeatureCache(cells), train, q)["E0"]
        form = formation28.predict(cells, train, q, base)
        out[fixed] = early29.predict(cells, train, q, form)
    banks = {rate:[c for c in train if cells[c]["batch"]==rate]
             for rate in ("3C","R3","RW")}
    v = sorted(formation28.profile(cells[i],50)["voltage"] for i in banks["3C"])
    k = 1+np.argmax(np.diff(v)[1:-1])
    boundary = np.mean(v[k:k+2])
    banks["3C"] = [i for i in banks["3C"] if formation28.profile(cells[i],50)["voltage"] < boundary]

    @lru_cache(None)
    def signature(i,t):
        return _profile(cells[i], t)

    for j,(cid,t) in enumerate(queries):
        rate = cells[cid]["batch"]
        if rate not in banks:
            continue
        if rate=="3C" and formation28.profile(cells[cid],50)["voltage"]>=boundary:
            continue
        ids = banks[rate]
        y = np.array([cells[i]["eol"] for i in ids], float)
        x = np.array([signature(i,t) for i in ids+[cid]])
        if rate=="3C":
            value = _heads(x,y,"inverse")
            weight = .8*formation28.health_weight(cells[cid],t)
        elif rate=="RW":
            value = np.mean([_heads(x[:,cols],y,"log") for cols in [[0],[1],[0,1],[0,1,2]]])
            weight = 1.
        else:
            value = _heads(x,y,"direct")
            weight = 1.
        out[j] += weight*(max(value-t,0.) - out[j])
    return out


def _aligned(cell, t):
    """Phase-matched pulse response at fixed discharge stress."""
    rows = cell["cycles"]
    if cell["batch"] == "RW":
        # Compare the first post-activation random-walk block against the
        # reference cycles bracketing that same block. No future update here.
        ref = [rows[21], rows[32]]
        block = [rows[j] for j in range(22, 32)]
        def current(data):
            return np.array([np.mean([r[k] for r in data])
                             for k in ("i_cv_360", "t_cv_05")])
        a, b = current(block), current(ref)
        return np.stack([a-b, a/b])
    if cell["batch"] == "R3":
        # Tail capacity and two time scales of post-load relaxation, over
        # three complete repetitions of the six-discharge sequence.
        block = [rows[j] for j in range(t-18, t)]
        charge = np.mean([r["charge27"][7] for r in block])
        late = np.mean([r["v_relax_dis"]-r["discharge27"][3] for r in block])
        slow = np.mean([r["r4_slow"] for r in block])
        step = np.mean([r["dq_32_34"] for r in block])
        smooth = np.mean([r["discharge27"][1] for r in block])
        return np.array([[q, v, charge] for q in (step, smooth) for v in (late, slow)])
    if cell["batch"] == "R2.5":
        # The second discharge in each five-cycle block is evaluated at the
        # same rate for all cells. Match loaded voltage and subsequent rebound.
        block = [rows[j] for j in range(t-15, t) if j%5 == 2]
        voltage = np.mean([r["v_mean"] for r in block])
        rest = np.mean([r["v_relax_dis"] for r in block])
        first = np.mean([r["discharge27"][3] for r in block])
        return np.array([[voltage, rest, first]])
    raise ValueError("Unsupported mixed protocol")


def _mechanistic(cells, train, queries, baseline):
    """Replace only the mixed-protocol heads. Keep the initial benchmark intact."""
    out = np.array(baseline, dtype=float, copy=True)
    if set(train).intersection(c for c,t in queries):
        raise ValueError("Training and query cells overlap")

    @lru_cache(None)
    def signature(i,t):
        return _aligned(cells[i], t)

    for j, (cid,t) in enumerate(queries):
        rate = cells[cid]["batch"]
        if rate not in ("R3", "RW", "R2.5"):
            continue
        ids = [c for c in train if cells[c]["batch"] == rate]
        y = np.array([cells[i]["eol"] for i in ids], float)
        bank = np.stack([signature(i,t) for i in ids+[cid]], axis=1)
        target = "log" if rate == "RW" else "direct"
        estimates = [_heads(x, y, target) for x in bank if np.isfinite(x).all()]
        if estimates:
            weight = .5 if rate == "R2.5" else 1.
            out[j] += weight * (max(np.mean(estimates)-t, 0.) - out[j])
    return out


def run(root, cells):
    """Return a 136-row frame with both attention forecasts in RUL cycles."""
    if not any(c["batch"]=="RW" for c in cells.values()):
        cells = cells | transfer.extra(Path(root))
    frame = transfer._manifest(cells)
    for fold in range(1,6):
        train = sorted(frame.loc[frame.fold!=fold,"cell_id"].unique())
        test = frame[frame.fold==fold]
        q = list(test[["cell_id","cycle"]].itertuples(index=False, name=None))
        subset = {i:cells[i] for i in train}
        for i in test.cell_id.unique():
            subset[i] = {k:cells[i][k] for k in ("batch","cycles")}
        frame.loc[test.index,"protocol_attention"] = _predict(subset, train, q, test.StateAwareGP)
        frame.loc[test.index,"aligned_attention"] = _mechanistic(
            subset, train, q, frame.loc[test.index,"protocol_attention"])
    values = frame[["protocol_attention", "aligned_attention"]].to_numpy()
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError("Invalid multi-protocol forecasts")
    return frame
