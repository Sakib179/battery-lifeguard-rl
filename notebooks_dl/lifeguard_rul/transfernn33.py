"""Two-stage neural retrieval of remaining life from three complete support cells.

We manually revised the prior formulas, sensor scales, protocol gates and
extrapolation limits after inspecting early measurements, per-cell residuals
and aggregate errors on the five Notebook 32 cohorts. The contrasts extend
Notebook 32's voltage matching and recovery heuristics. Their coefficients
are empirical and shared across cells. None of these splits independently
validates those choices. Only the three support trajectories and measured
crossings enter gradient updates. The untrained ablation keeps all priors
and removes only the support-set optimization.
"""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

FIELDS = ["raw_cycle", "observed_soh_pct", "v0", "v_end", "rest299", "dc390",
          "dc350", "qcv", "tcv", "dc310", "charge_C", "discharge_C"]
SEED = 33
EPOCHS = 20
STATES = 81


def _smooth(rows):
    if len(rows) < 11 or np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError("Need at least eleven ordered observations")
    return np.median(np.lib.stride_tricks.sliding_window_view(rows, 11, axis=0), axis=-1)


def _read(curve, times):
    return np.stack([np.interp(times, curve[:, 0], col) for col in curve.T], axis=-1)


def _ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0., 1.)


def _batch(histories, bank, support, queries):
    age = np.array([t for _, t in queries], dtype=float)[:, None]
    lives = np.array(list(support.values()))[None, :]
    mask = np.array([[c == k for k in support] for c, _ in queries])
    # Smooth only after the cutoff. Six cycles separate the issue and
    # the center of the latest eleven-cycle block on a contiguous grid.
    rows = {c: histories[c][FIELDS].to_numpy(float) for c in {c for c, _ in queries}}
    smoothed = {c: _smooth(r) for c, r in rows.items()}
    patches = []
    for c, t in queries:
        # A window is available exactly when its last raw cycle is below t.
        end = np.searchsorted(rows[c][:, 0], t) - 10
        if end < 1:
            raise ValueError("Insufficient completed cycles")
        patches.append(_read(smoothed[c][:end], [8, 43, t - 25, t - 6]))
    first, early, lag, current = np.stack(patches).transpose(1, 0, 2)[:, :, None, :]
    starts, keys, lag_keys, values = bank
    ref_first, ref_early = starts
    headroom = np.maximum(current[..., 1] - 80., 0.)
    fraction = np.clip(headroom / np.maximum(first[..., 1] - 80., .01), 0., 1.)

    # Protocol gates use observed voltages, C-rates and support-only fade.
    high = early[..., 3]
    stress = high - ref_early[..., 3]
    over = _ramp(stress, .02, .08)
    relax = _ramp(high - early[..., 4], .004, .019)
    depth = _ramp(3.25 - first[..., 2], 0., .12)
    slow = _ramp(.5 - first[..., 10], .05, .20)
    fade = ref_first[..., 1] - ref_early[..., 1]
    typical = np.sum(np.where(mask, 0., fade), axis=1, keepdims=True) / (~mask).sum(1, keepdims=True)
    fast = ((1 - relax) * _ramp(first[..., 11], 1., 1.4)
            + relax * _ramp(typical, 2.5, 3.))
    initial = first - ref_first
    diff = early - ref_early
    change = diff - initial
    voltage = -initial[..., 2] / .06
    protocol = -.5 * ((stress / (.03 - .028 * slow))**2 + (initial[..., 2] / .055)**2)

    # Empirical log-lifetime prior. With little relaxation we emphasize
    # taper duration at shallow discharge and capacity loss under deeper
    # discharge. At higher relaxation, use the initial voltage contrast
    # and reserve, with separate terms for slow charge and rapid fade.
    taper = -diff[..., 8] / 500
    relief = initial[..., 4] / .003
    load = change[..., 5] / .5
    cv = -change[..., 7] / .5
    margin = diff[..., 1] / 2
    recovery = np.clip(.5 * (load + cv), -.5, .5)
    shallow = .25 * cv + .10 * load + .35 * taper - .35 * relief - .65 * np.maximum(0., -taper - .25)
    deep = .4 * recovery + .06 * diff[..., 6] + .30 * margin + .4 * change[..., 6] + .1 * initial[..., 1]
    gentle = .85 * relief - .2 * initial[..., 8] / 500 + .30 * margin - .35 * cv
    rapid = .12 * relief + .06 * initial[..., 9] - .2 * initial[..., 8] / 500 + .15 * initial[..., 1]
    low_rate = .32 * margin + .15 * (initial[..., 1] - initial[..., 9]) + .1 * relief
    shift = ((1 - relax) * ((1 - depth) * shallow + depth * deep)
             + relax * (slow * low_rate + (1 - slow) * ((1 - fast) * gentle + fast * rapid)))
    shift = np.where(over > 0, -np.log(2) * stress / .12, shift.clip(-.45, .45))
    longest = np.where(mask, 0., lives).max(1, keepdims=True)
    ceiling = longest * (1.06 + .05 * fast + .3 * (1 - relax + slow))
    prior = np.maximum(np.minimum(lives * np.exp(shift), ceiling) - age + 6., 0.)

    # Each prefix attends to 81 temporal states per support cell. A second
    # lagged SOH comparison reduces the effect of short-lived rebounds.
    stretch = np.log((age[..., None] - 6.) / keys[..., 0])
    delta = current[..., None, :] - keys
    gap = delta[..., 1] - .5 * fraction[..., None] * initial[..., None, 1]
    lag_gap = lag[..., None, 1] - lag_keys[..., 1]
    gap += .35 * (lag_gap - delta[..., 1]) * np.minimum(1., headroom[..., None] / 3.)
    shape = delta - initial[..., None, :]
    distances = np.stack([gap / (.15 + headroom[..., None] * .025), shape[..., 2] / .04,
                          shape[..., 5] / .7, shape[..., 6] / 1.2, shape[..., 7] / .4,
                          stretch / .3], axis=-1)
    meta = np.stack(np.broadcast_arrays(depth, relax, fast, slow, fraction, over, protocol), axis=-1)
    contrasts = np.stack([taper, relief, load, cv, margin, voltage, diff[..., 6], initial[..., 9]], axis=-1)
    rate = (lag[..., 1] - current[..., 1]) / 19.
    near = _ramp(3 - headroom, 0., 2.)
    local = np.where(rate > .015, headroom / np.maximum(rate, .005), prior)
    arrays = [np.log1p(distances**2), values, stretch, prior, meta, contrasts.clip(-2, 2), near, local]
    return [torch.as_tensor(a, dtype=torch.float64) for a in arrays], torch.as_tensor(mask)


class TemporalAttention(nn.Module):
    """Learn temporal distances, peer weights and a bounded correction to the prior."""
    def __init__(self):
        super().__init__()
        self.metric = nn.Parameter(torch.tensor([1.8, .25, .25, .25, .25, 1.5]))
        self.peer = nn.Parameter(torch.zeros(8))
        self.adjust = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1, bias=False))
        self.gate = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, distances, values, stretch, prior, meta, contrasts, near, local, mask):
        depth, relax, fast, _, fraction, over, protocol = meta.unbind(-1)
        weights = (-(distances @ self.metric.clamp(.1, 3))).softmax(-1)
        state = (weights * values * torch.exp(.35 * stretch.clamp(-.7, .7))).sum(-1)
        gate = (6 * fraction + .25) * (1 - over) + 4 * over - 10 * (1 - relax) * (1 - depth) * fast
        gate -= 2 * relax * fast * torch.relu(-contrasts[..., 4])
        gate += self.gate(meta[..., :6]).squeeze(-1)
        correction = .025 * self.adjust(contrasts).squeeze(-1) * (1 - over)
        score = protocol - .1 * contrasts.square().mean(-1) + contrasts.abs() @ self.peer
        peers = score.masked_fill(mask, -torch.inf).softmax(-1)
        estimate = torch.lerp(state, prior * torch.exp(correction), gate.sigmoid())
        estimate = torch.lerp(estimate, local, near * .8 * (1 - fast * (1 - relax)))
        return ((peers * estimate).sum(-1) - 6).clamp_min(0.)


class Forecaster:
    def __init__(self, histories, support, *, inner=False):
        self.support = dict(support)
        if len(support) != (2 if inner else 3):
            raise ValueError("Expected three support cells or two in inner validation")
        starts, keys, lag_keys, values = [], [], [], []
        for c, life in support.items():
            f = histories[c]
            rows = f.loc[f.raw_cycle <= life, FIELDS].to_numpy(float)
            if (not len(rows) or rows[-1, 0] != life or rows[-1, 1] > 80.000001
                    or np.any(rows[:-1, 1] <= 80.000001)):
                raise ValueError("Expected the first measured 80% crossing")
            curve = _smooth(rows)
            times = np.linspace(8., life, STATES)
            starts.append(_read(curve, [8, 43]))
            key = _read(curve, times)
            keys.append(key)
            lag_keys.append(_read(curve, np.maximum(8., key[:, 0] - 19.)))
            values.append(life - times)
        self.bank = (np.stack(starts, axis=1), np.stack(keys)[None],
                     np.stack(lag_keys)[None], np.stack(values)[None])
        train = [(c, t) for c, life in support.items() for t in range(50, int(life), 10)]
        batch, mask = _batch(histories, self.bank, self.support, train)
        target = torch.tensor([support[c] - t for c, t in train], dtype=torch.float64)
        # Reduce training weight if neither remaining peer shares the voltage window.
        similarity = batch[4][..., -1].masked_fill(mask, -torch.inf).max(1).values.exp()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.net = TemporalAttention().double()
            self.untrained = deepcopy(self.net).eval()
            optimizer = torch.optim.Adam(self.net.parameters(), lr=.005)
            for _ in range(EPOCHS):
                optimizer.zero_grad(set_to_none=True)
                pred = self.net(*batch, mask)
                loss = nn.functional.smooth_l1_loss(torch.log(pred + 20), torch.log(target + 20),
                                                   beta=.1, reduction="none")
                (loss @ similarity / len(train)).backward()
                optimizer.step()
        self.net.eval()

    @torch.no_grad()
    def predict_pair(self, histories, queries):
        """Run fixed and learned attention on identical observable prefixes."""
        queries = list(queries)
        if any(c in self.support or t < 50 for c, t in queries):
            raise ValueError("Need disjoint query cells and issue cycles >= 50")
        if not queries:
            return np.empty(0), np.empty(0)
        batch, mask = _batch(histories, self.bank, self.support, queries)
        result = tuple(model(*batch, mask).numpy() for model in (self.untrained, self.net))
        if not np.isfinite(result).all():
            raise ValueError("Non-finite prediction. Check sensor histories.")
        return result

    def predict(self, histories, queries, *, trained=True):
        """Set trained=False to use the initial attention and fixed priors."""
        return self.predict_pair(histories, queries)[int(trained)]


def fit(histories, support):
    torch.set_num_threads(1)
    return Forecaster(histories, support)


def predict(histories, support, queries, *, trained=True):
    return fit(histories, support).predict(histories, queries, trained=trained)
