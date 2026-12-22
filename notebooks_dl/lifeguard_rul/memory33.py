"""Carry an early charge-based prediction through gaps in 3C reference support.

This exploratory extension requires the out-of-fold Notebook 29 forecasts
including the cycle-50 issue for each cell. No later issue influences an earlier
one. The support bank is rebuilt from the other folds for each test fold.
"""
import numpy as np


_DISCHARGE = [f"dc{k}" for k in range(400, 279, -2)]


def _profile(history):
    """Approximate mean discharge voltage and measure sustained CV current."""
    voltage = history.loc[history.cycle.between(38, 49)]
    # Integrate Q(V) over the measured voltage window. The lower cutoff adds
    # a common 2.8 V offset which cancels in the subgroup comparison.
    curves = voltage[_DISCHARGE].to_numpy()
    area = (curves[:, 1:] + curves[:, :-1]).sum(axis=1) * .01
    level = np.nanmedian(area / curves[:, -1])
    current = history.loc[history.cycle.between(5, 49), "i360"].mean()
    return level, current


def _memory(bank, query, anchor):
    """Return a lifetime anchor and trust, with distance in support SDs."""
    voltage, current = query
    ordered = np.sort(bank[:, 0])
    split = 1 + np.argmax(np.diff(ordered)[1:-1])
    boundary = ordered[split:split + 2].mean()
    group = bank[(bank[:, 0] < boundary) == (voltage < boundary)]
    if len(group) < 3:
        return anchor, 0.
    keys, values = group[:, 1], group[:, 2]
    outside = current - np.clip(current, keys.min(), keys.max())
    distance = outside / max(keys.std(), 1.e-6)
    # The complement of the strongest Gaussian match, set to zero inside
    # support. In a gap, preserve existing extrapolations by the backbone.
    trust = -np.expm1(-.5 * distance**2)
    # Assume higher sustained taper current indicates longer life within
    # a regime. Allow at most one lifetime SD of additional extrapolation.
    scale = values.std()
    direction = np.sign(outside)
    edge = values.max() if outside > 0 else values.min()
    extrapolated = max(0., direction * (anchor - edge))
    return anchor + direction * max(0., scale - extrapolated), trust


def predict(features, roll):
    """Predict RUL in input order using the 3C training lifetimes of each fold."""
    rows = roll.reset_index(drop=True)
    pred = rows.attention29.to_numpy(dtype=float, copy=True)
    rows = rows[rows.batch == "3C"]
    initial = rows[rows.cycle == 50].set_index("cell_id", verify_integrity=True)
    if (rows.cycle.lt(50).any() or rows.fold.isna().any() or set(initial.index) != set(rows.cell_id)
            or rows.groupby("cell_id").fold.nunique().ne(1).any()):
        raise ValueError("Need a cycle-50 issue and a single fold per 3C cell")
    columns = ["cell_id", "cycle", "observed_soh_pct", "i360", *_DISCHARGE]
    source = features.loc[features.cell_id.isin(initial.index), columns]
    history = {c: g.sort_values("cycle") for c, g in source.groupby("cell_id")}
    profiles = {c: _profile(g) for c, g in history.items()}
    for fold, held in rows.groupby("fold"):
        train = initial[initial.fold != fold]
        bank = np.array([(*profiles[c], 50. + y) for c, y in train.truth.items()])
        if len(bank) < 5 or not np.isfinite(bank).all():
            continue
        for c, group in held.groupby("cell_id"):
            anchor = 50. + initial.loc[c, "attention29"]
            if not np.isfinite(profiles[c]).all():
                continue
            lifetime, trust = _memory(bank, profiles[c], anchor)
            if trust == 0.:
                continue
            t = group.cycle.to_numpy()
            # Only completed discharges enter the fade gate. The memory
            # fades out linearly as the nominal 20 pp reserve is consumed.
            soh = history[c].set_index("cycle").observed_soh_pct
            previous = soh.reindex((t[:, None] - np.arange(1, 7)).ravel()).to_numpy()
            level = np.nanmedian(previous.reshape(len(t), 6), axis=1)
            weight = trust * np.nan_to_num(np.clip((level - 80.) / 20., 0., 1.))
            idx = group.index.to_numpy()
            pred[idx] += weight * (np.maximum(0., lifetime - t) - pred[idx])
    return pred
