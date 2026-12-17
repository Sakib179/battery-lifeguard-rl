"""Current SOH from a completed charge and *previous* measured discharges.

Forward evaluation uses a rolling origin. After forecasting cycle t, its SOH may
be observed and used at t+1. No discharge of cycle t enters its prediction.
An optional, separately reported recharge-reset heuristic is exploratory.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

SEEDS = (20, 30, 42)
EPOCHS = 18
WINDOW = 6
# Fixed physical scales for charge changes (pp, V, A and seconds).
SCALES = {
    "qi": .12, "qcc": .14, "qcv": .08, "q380": .25, "q400": .2,
    "v1": .006, "v30": .002, "v300": .0008, "i60": .01, "i360": .005,
    "i600": .004, "rest30": .0002, "rest299": .0002, "dur": 10., "tcv": 10.,
}


def encode(frame):
    """One causal token per completed charge, with an explicit left-padding mask."""
    age = frame.cycle.to_numpy(dtype=int)
    cells = frame.groupby("cell_id", sort=False)
    if not np.array_equal(cells.cumcount().to_numpy() + 1, age):
        raise ValueError("Expected consecutive cycles starting at one")
    if not frame.cell_id.eq(frame.cell_id.shift()).eq(frame.cycle.ne(1)).all():
        raise ValueError("Keep each battery contiguous")
    prev = cells.observed_soh_pct.shift()
    fields = [
        frame.rate.eq("3C").astype(float), (prev - 93) / 5, (frame.qcv - 17) / 3,
        (frame.v0 - 3.5) / .1, age / 250, np.log(age) / 3, 1 / age, (frame.qi - prev) / .08,
    ]
    changes = cells[list(SCALES)].diff().div(pd.Series(SCALES))
    fields.extend(changes[c] for c in SCALES)
    for lag in (1, 3, 8, 16):
        for series in (prev, frame.qi, frame.qcc):
            fields.append(series.groupby(frame.cell_id).diff(lag) / (.12 * lag))
    values = np.nan_to_num(np.column_stack(fields)).clip(-4, 4)
    rows = np.arange(len(frame))[:, None]
    offsets = np.arange(WINDOW)
    index = np.maximum(rows - offsets, rows + 1 - age[:, None])
    mask = age[:, None] <= offsets
    return torch.as_tensor(values[index], dtype=torch.float32), torch.as_tensor(mask), prev.to_numpy()


class HistoryAttention(nn.Module):
    """The issue token queries three learned heads over its six latest tokens."""
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(width, 24), nn.SiLU())
        self.q = nn.Linear(24, 12)
        self.k = nn.Linear(24, 12)
        self.v = nn.Linear(24, 12)
        self.bias = nn.Parameter(torch.zeros(3, WINDOW))
        self.out = nn.Sequential(nn.Linear(36, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x, mask):
        z = self.stem(x)
        batch, length = z.shape[:2]
        keys = self.k(z).reshape(batch, length, 3, 4)
        query = self.q(z[:, 0]).reshape(batch, 1, 3, 4)
        logits = (keys * query).sum(-1).transpose(-1, -2) * .5 + self.bias[None, :, :]
        weights = logits.masked_fill(mask[:, None, :], -1.e8).softmax(-1)
        values = self.v(z).reshape(batch, length, 3, 4)
        context = (weights.transpose(-1, -2)[:, :, :, None] * values).sum(1)
        return self.out(torch.cat([z[:, 0], context.flatten(1)], dim=1)).squeeze(-1)


def _fit(x, mask, y, train, test, seed):
    """Estimate the discharge SOH change in tenths of a percentage point."""
    torch.manual_seed(seed)
    net = HistoryAttention(x.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.02)
    for _ in range(EPOCHS):
        shuffle = torch.as_tensor(train)[torch.randperm(len(train))]
        for index in shuffle.split(256):
            delta = net(x[index], mask[index])
            loss = nn.functional.smooth_l1_loss(delta, y[index], beta=.35)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        return net(x[test], mask[test]).numpy() / 10


def _formation(frame, held, prev, predictions):
    """Cold start from initial voltage, then attend to same-age training peers.

    The memory holds formation increments from *other* batteries of the same
    rate. Shared laboratory schedules may limit transfer to new installations.
    """
    age = frame.cycle.to_numpy()
    rate = frame.rate.to_numpy()
    truth = frame.observed_soh_pct.to_numpy()
    # Use exactly row 1. A missing initial sensor must not borrow a later value.
    first = np.arange(len(frame)) + 1 - age
    features = frame[["v0", "qi"]].to_numpy()[first] / [.025, 1.]
    for batch in np.unique(rate[held]):
        same = rate == batch
        train = same & ~held & (age == 1)
        test = same & held & (age == 1)
        # The first discharge has no history, so estimate its offset from the
        # integrated charge using only rate-matched training batteries.
        coeff = np.polyfit(frame.v0[train], truth[train] - frame.qi[train], 1)
        predictions[test] = frame.qi[test] + np.polyval(coeff, frame.v0[test])
        for t in range(2, 26):
            train = same & ~held & (age == t)
            test = same & held & (age == t)
            if not test.any() or not train.any():
                continue
            delta = features[test, None, :] - features[train][None, :, :]
            logits = -.5 * np.sum(delta * delta, axis=2)
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            peer = prev[test] + (weights @ (truth[train] - prev[train])) / weights.sum(axis=1)
            gain = .8 * min(1., (26 - t) / 15)
            predictions[test] += gain * (peer - predictions[test])


def _recharge_guard(frame, prev, predictions):
    """Experimental reset after large, simultaneous voltage and CC changes.

    On an unusually deep recharge, CV can grow without proportional usable
    capacity. Average the persistence and CC-change estimates with a 2 pp cap.
    On a subsequent return to normal starting voltage, anchor to integrated
    charge. The two events in this cohort are too few to validate this prior.
    """
    grouped = frame.groupby("cell_id", sort=False)
    cc = grouped.qcc.diff().to_numpy()
    voltage = grouped.v0.diff().to_numpy()
    charge = frame.qi.to_numpy()
    surge = (voltage < -.1) & (cc > 1) & (charge - prev > 2) & (frame.cycle.to_numpy() > 2)
    rebound = (voltage > .1) & (cc < -1) & (np.roll(surge, 1)) & (frame.cycle.to_numpy() > 1)
    result = predictions.copy()
    result[surge] = prev[surge] + np.minimum(cc[surge] / 2, 2)
    result[rebound] = charge[rebound]
    return result, surge | rebound


def predict(df, fold=None):
    """Return arrays aligned to df. If fold is given, other folds stay unscored."""
    if df.groupby("cell_id").fold.nunique().ne(1).any() or df.fold.isna().any():
        raise ValueError("Expected whole-battery folds")
    indices = df.reset_index(drop=True).sort_values(["cell_id", "cycle"]).index.to_numpy()
    frame = df.iloc[indices].reset_index(drop=True)
    x, mask, prev = encode(frame)
    age = frame.cycle.to_numpy()
    truth = frame.observed_soh_pct.to_numpy()
    changes = torch.tensor((truth - prev) * 10, dtype=torch.float32)
    folds = frame.fold.to_numpy()
    selected = np.ones(len(frame), dtype=bool) if fold is None else folds == fold
    if not selected.any():
        raise ValueError(f"Unknown fold {fold!r}")
    prediction = np.full(len(frame), np.nan)
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        for key in np.unique(folds[selected]):
            held = folds == key
            train = np.flatnonzero(~held & (age > 1))
            test = np.flatnonzero(held & (age > 1))
            updates = [_fit(x, mask, changes, train, test, seed) for seed in SEEDS]
            prediction[test] = prev[test] + np.mean(updates, axis=0)
            _formation(frame, held, prev, prediction)
    guarded, reset = _recharge_guard(frame, prev, prediction)
    guarded[~selected] = np.nan
    if not np.isfinite(guarded[selected]).all():
        raise ValueError("A required prior discharge observation is missing")
    # The logger records 0.001 Ah, equivalent to 0.05 pp at 2 Ah.
    arrays = dict(attention=prediction, guarded=guarded, reset=reset & selected,
                  quantized=np.round(guarded * 20) / 20)
    return {name: values[np.argsort(indices)] for name, values in arrays.items()}
