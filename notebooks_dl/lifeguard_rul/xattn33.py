"""Exploratory 3C refinement of Notebook 29's rolling, current-charge forecasts.

Fit a temporal attention pooler on formation patches from other cells in the
same regime. Extrapolate only outside their pooled feature range. In the
lower-capacity regime smooth past forecasts of the same cell's EOL instead.
Architecture and window choices reflect development on the XJTU cohort.
"""
import numpy as np
import torch
from torch import nn


class TaperAttention(nn.Module):
    """Learn how much each early 15-cycle patch contributes to a CV signature."""

    def __init__(self):
        super().__init__()
        self.key = nn.Linear(3, 4)
        self.query = nn.Parameter(torch.zeros(4))

    def forward(self, x, y, probe):
        # Fit a separate scaler for each support set, temporal patch and sensor.
        all_cells = torch.cat([x, probe[:, None]], dim=1)
        scale = x.std(1, unbiased=False, keepdim=True).clamp_min(1.e-5)
        z = ((all_cells - x.mean(1, keepdim=True)) / scale).clip(-6, 6)
        logits = torch.tanh(self.key(z)) @ self.query
        signature = (z.mean(-1) * torch.softmax(logits, dim=-1)).sum(-1)

        # Differentiable scalar ridge readout can predict beyond support lifetimes.
        keys, q = signature[:, :-1], signature[:, -1]
        center, avg = keys.mean(1), y.mean(1)
        delta = keys - center[:, None]
        slope = (delta * (y - avg[:, None])).sum(1) / (delta.square().sum(1) + .2)
        life = avg + (q - center) * slope
        excess = (q - q.clamp(keys.amin(1), keys.amax(1))).abs()
        return life, excess


def _fit(x, y, probes, seed, uniform):
    """Each inner query is a whole training cell excluded from its own support."""
    idx = np.arange(len(x))
    bank = np.stack([idx[idx != j] for j in idx])
    x, y, probes = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y, probes))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = TaperAttention()
        if not uniform:
            opt = torch.optim.AdamW(net.parameters(), lr=.02)
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                life, _ = net(x[bank], y[bank], x)
                residual = (life - y) / y.std().clamp_min(1.)
                loss = nn.functional.smooth_l1_loss(residual, torch.zeros_like(y))
                (loss + .25 * net.query.square().sum()).backward()
                opt.step()
        with torch.no_grad():
            n = len(probes)
            life, excess = net(x.expand(n, -1, -1, -1), y.expand(n, -1), probes)
            return life.numpy(), excess.numpy()


def predict(features, roll, fold=None, *, seed=33, uniform=False,
            extrapolate=True, smooth=True):
    """Return RUL in input order, preserving attention29 outside a requested fold.

    Supply all prior rolling checkpoints for each query cell. A replay can
    remove later queries, mask query truth, and truncate its sensors at t-1.
    Only training cells require a cycle-50 truth. Uniform pooling and disabling
    either branch are ablations. The 2C forecasts pass through unchanged.
    """
    torch.set_num_threads(1)
    out = roll.attention29.to_numpy(dtype=float, copy=True)
    if (not np.isfinite(out).all() or (out < 0).any() or (roll.cycle < 50).any()
            or roll.duplicated(["cell_id", "cycle"]).any()
            or roll.groupby("cell_id").fold.nunique().ne(1).any()):
        raise ValueError("Expected valid rolling forecasts and whole-cell folds")
    rows = roll.reset_index(drop=True)
    data = rows[rows.batch == "3C"]
    cells = data.drop_duplicates("cell_id").set_index("cell_id").fold.sort_index()
    sensors = features[features.cell_id.isin(cells.index)]
    early = sensors[sensors.cycle.between(5, 49)].sort_values("cycle")
    patches, capacity = {}, {}
    for cid, part in early.groupby("cell_id"):
        if not np.array_equal(part.cycle.to_numpy(), np.arange(5, 50)):
            raise ValueError("Incomplete 3C formation history")
        cv = part[["i120", "i240", "i360"]].to_numpy().reshape(3, 15, 3)
        patches[cid] = np.median(cv, axis=1)
        capacity[cid] = part.dc340.median()
    if set(patches) != set(cells.index) or not np.isfinite(list(patches.values())).all():
        raise ValueError("Missing 3C formation measurements")
    health = sensors.set_index(["cell_id", "cycle"]).observed_soh_pct
    for k in sorted(cells.unique()) if fold is None else [fold]:
        train, test = cells.index[cells != k], cells.index[cells == k]
        # Largest gap in capacity delivered before 3.4 V, two cells per side.
        levels = np.sort([capacity[c] for c in train])
        if len(levels) < 4 or not np.isfinite(levels).all():
            raise ValueError("Missing 3C reference cells or discharge crossings")
        pos = 1 + np.argmax(np.diff(levels)[1:-1])
        cut = levels[pos:pos + 2].mean()
        refs = [c for c in train if capacity[c] >= cut]
        probes = [c for c in test if capacity[c] >= cut]
        estimates = {}
        if extrapolate and probes and len(refs) >= 4:
            labels = data.loc[data.cell_id.isin(refs) & data.cycle.eq(50),
                              ["cell_id", "truth"]].set_index("cell_id")
            lifetime = 50. + labels.loc[refs, "truth"].to_numpy(dtype=float)
            if not np.isfinite(lifetime).all():
                raise ValueError("Missing training lifetime")
            life, excess = _fit(np.stack([patches[c] for c in refs]), lifetime,
                                np.stack([patches[c] for c in probes]), seed, uniform)
            estimates = dict(zip(probes, zip(life, excess)))

        for cid in test:
            part = data[data.cell_id == cid].sort_values("cycle")
            idx, ages = part.index.to_numpy(), part.cycle.to_numpy()
            prior = out[idx]
            window = ages[:, None] - np.arange(1, 7)
            values = health.loc[cid].reindex(window.ravel()).to_numpy()
            soh = np.median(values.reshape(window.shape), axis=1)
            if not np.isfinite(soh).all():
                raise ValueError("Missing previous six completed SOH measurements")
            if cid in estimates:
                lifetime, distance = estimates[cid]
                weight = distance / (1. + distance) / (1. + np.exp((91. - soh) / 1.3))
            elif smooth and capacity[cid] < cut:
                # Equal-weight past and present estimates of the same event age.
                lifetime = np.cumsum(prior + ages) / np.arange(1, len(ages) + 1)
                ramp = np.clip((ages - 100.) / 50., 0., 1.)
                weight = .5 * ramp / (1. + np.exp((89. - soh) / 1.3))
            else:
                continue
            out[idx] = prior + weight * (np.maximum(0., lifetime - ages) - prior)
    return out
