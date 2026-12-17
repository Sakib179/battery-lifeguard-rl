"""Causal late-life RUL correction via multi-head memory attention.

Each memory item describes one completed history of a training battery. The
heads use physical feature scales, Gaussian attention and local-linear value
readouts. Head weights are learned from leave-one-training-battery-out errors.
No neural weights or query labels are required by this component.
"""
import numpy as np


def _features(cell, ages):
    records = cell["cycles"]
    keys = ("soh", "cc_ah", "dt_cv_05_02", "i_cv_180", "v_mean", "ir_s",
            "v_chg_start", "q_cv_ratio", "cv_ah", "i_cv_360", "i_cv_600",
            "dq_32_34", "t_cv_05")
    raw = np.array([[records.get(k, {}).get(col, np.nan) for col in keys]
                    for k in range(max(ages))], float)

    def window(lag, width):
        idx = ages[:, None] - lag - np.arange(1, width + 1)
        return np.nanmedian(raw[idx], axis=1)

    now, short, mid, long = window(0, 3), window(6, 5), window(15, 7), window(30, 9)
    x = dict(zip(keys, now.T))
    x["gap"] = np.maximum(raw[ages - 1, 0] - 80., .02)
    x["age"] = ages
    for lag, before in ((7, short), (17, mid), (33, long)):
        x[f"fade{lag}"] = np.log(np.maximum((before[:, 0] - now[:, 0]) / lag, .025))
    x["cc_fade"] = np.log(np.maximum((mid[:, 1] - now[:, 1]) / 17., .001))
    x["cv_drift"] = (now[:, 2] - mid[:, 2]) / 17.
    return x


def _heads():
    # Distances use physical scales specific to the 3C group.
    trends = dict(fade17=.4, fade33=.4)
    shared = dict(gap=2., ir_s=.005, cv_ah=.025, **trends)
    taper = dict(dt_cv_05_02=80., cv_drift=5., cc_fade=.5)
    shape = dict(q_cv_ratio=.03, dq_32_34=.02)
    response = dict(v_mean=.02, v_chg_start=.1, i_cv_180=.25)
    return [shared | h for h in (
        shape | {"t_cv_05": 60.},
        shape | dict(i_cv_360=.10, i_cv_600=.10),
        taper | response | dict(dq_32_34=.02, t_cv_05=60.),
        taper | response | dict(q_cv_ratio=.04, fade7=.4),
    )]


def _attention(memory, y, query, excluded=None):
    # The Gaussian attention logits are equivalent to scaled dot products
    # with a key-norm bias, up to a query-only softmax offset.
    outputs = []
    for head in _heads():
        def matrix(feats):
            return np.column_stack([feats[k] / v for k, v in head.items()])
        keys, queries = matrix(memory), matrix(query)
        valid = np.isfinite(keys).all(axis=1)
        keys = keys[valid]
        delta = keys[None, :, :] - queries[:, None, :]
        logits = -.5 * np.sum(delta**2, axis=2)
        if excluded is not None:
            logits[excluded[:, valid]] = -np.inf
        attn = np.exp(logits - logits.max(axis=1, keepdims=True))
        attn /= attn.sum(axis=1, keepdims=True)

        # Local linear value correction reduces edge bias near the 80% crossing.
        design = np.concatenate([np.ones((*attn.shape, 1)), delta], axis=2)
        weighted = (design * attn[:, :, None]).transpose(0, 2, 1)
        gram = weighted @ design
        gram[:, 1:, 1:] += .03 * np.eye(len(head))
        # Duration per percentage point remaining above the SOH threshold.
        duration = np.log((y[valid] + 1.) / (memory["gap"][valid] + .10))
        values = np.column_stack([y[valid], duration])
        readout = np.linalg.solve(gram, weighted @ values)[:, 0]
        outputs.append(readout[:, 0])
        outputs.append(np.exp(readout[:, 1]) * (query["gap"] + .1) - 1.)
    return np.stack(outputs, axis=1).clip(0.)


def _merge(items):
    return {key: np.concatenate([x[key] for x in items]) for key in items[0]}


def _subset(x, idx):
    return {key: v[idx] for key, v in x.items()}


def _reserve(cells, ids, requests, result):
    """Anchor a 2C age prior to replenishment and CV expansion.

    Abrupt terminal jumps can break the relationship between SOH and RUL.
    Fit at the same observed age on all training batteries with measurements
    available through the preceding cycle. Freeze at age 150.
    """
    def history(cid, stop):
        records = cells[cid]["cycles"]
        cv = np.array([records.get(k, {}).get("cv_ah", np.nan) for k in range(50)])
        rise = np.nanmedian(cv[38:50]) - np.nanmedian(cv[5:15])
        balance = np.array([records.get(k, {}).get("qc_tot", np.nan) -
                            records.get(k - 1, {}).get("qd_max", np.nan)
                            for k in range(10, stop)])
        return rise, np.clip(balance * 1000., -4., 4.)

    train = {c: history(c, min(cells[c]["eol"], 150)) for c in ids}
    for cid, group in requests.items():
        rise, balance = history(cid, min(150, max(t for _, t in group)))
        for j, t in group:
            stop = min(150, t)
            fit = [i for i in ids if cells[i]["eol"] > stop]
            raw = np.array([[np.nanmean(train[i][1][:stop - 10]), train[i][0]] for i in fit])
            probe = np.array([np.nanmean(balance[:stop - 10]), rise])
            if len(fit) < 3 or not np.isfinite(raw).all() or not np.isfinite(probe).all():
                continue
            y = np.array([cells[i]["eol"] for i in fit])
            mu, sd = raw.mean(axis=0), raw.std(axis=0).clip(1e-7)
            x = (raw - mu) / sd
            z = ((probe - mu) / sd).clip(-3., 3.)
            beta = np.linalg.solve(x.T @ x + .5 * np.eye(2), x.T @ (y - y.mean()))
            result[j] = max(0., y.mean() + z @ beta - t)


def predict(cells, train_ids, queries, baseline):
    """Return query-aligned RUL. All features end at or before t-1."""
    queries, train_ids = list(queries), list(train_ids)
    if set(train_ids).intersection(c for c, _ in queries) or len(set(train_ids)) != len(train_ids):
        raise ValueError("Training batteries must be unique and disjoint from queries.")
    result = np.array(baseline, float, copy=True)
    if result.shape != (len(queries),) or not np.isfinite(result).all():
        raise ValueError("Expected one finite prior per query.")
    if any(age < 50 for _, age in queries):
        raise ValueError("Forecasts start at cycle 50.")
    for rate in ("2C", "3C"):
        requests = {}
        for j, (cid, age) in enumerate(queries):
            if cells[cid]["batch"] == rate:
                requests.setdefault(cid, []).append((j, age))
        ids = [i for i in train_ids if cells[i]["batch"] == rate and cells[i].get("eol")]
        if len(ids) < 3 or not requests:
            continue
        if rate == "2C":
            _reserve(cells, ids, requests, result)
            continue
        probes, indices = [], []
        for cid, group in requests.items():
            idx, ages = np.array(group).T
            probes.append(_features(cells[cid], ages))
            indices.extend(idx)
        probes = _merge(probes)
        mask = (probes["soh"] < 94.5)
        mask &= np.isfinite(np.stack(list(probes.values()))).all(axis=0)
        if not np.any(mask):
            continue
        idx = np.asarray(indices)[mask]
        probes = _subset(probes, mask)

        history, ends = [], []
        for cid in ids:
            y = int(cells[cid]["eol"])
            ages = np.arange(50, y, 2)
            if not len(ages):
                continue
            x = _features(cells[cid], ages)
            use = (x["gap"] < 16.) & np.isfinite(np.stack(list(x.values()))).all(axis=0)
            if use.any():
                history.append(_subset(x, use))
                ends.append(y - ages[use])
        if len(history) < 3:
            continue
        mem, labels = _merge(history), np.concatenate(ends)
        owner = np.repeat(np.arange(len(ends)), [len(e) for e in ends])
        check = (mem["age"] % 10 == 0) & (mem["soh"] < 92.)
        held = owner[check]
        if len(np.unique(held)) < 3:
            continue
        pred = _attention(mem, labels, _subset(mem, check), held[:, None] == owner[None, :])
        err = abs(pred - labels[check, None])
        risks = np.array([err[held == i].mean(0) for i in np.unique(held)])
        risk = risks.mean(0) + .25 * risks.max(0)
        weights = np.exp(-4. * (risk - risk.min()) / max(risk.min(), .1))
        expert = np.average(_attention(mem, labels, probes), axis=1, weights=weights)
        # Increase reliance on observed degradation once the PRIOR forecast
        # expects less than 100 cycles. Never gate on actual remaining life.
        fade = np.clip((94.5 - probes["soh"]) / 4., 0., 1.)
        near = np.clip((100. - result[idx])/50., 0., 1.)
        gate = .85 * np.minimum(1., fade * (1. + near))
        result[idx] += gate * (expert - result[idx])
    return result
