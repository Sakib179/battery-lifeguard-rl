"""Small independent sequence regressors for Notebook 27.

X has shape (examples, 40, 32), with 16 scaled values followed by 16
validity indicators. Context holds raw cycle and charge rate followed by
six scaled covariates. All fitted transformations belong to the caller's
training partition. No predictions, target dates or test labels are inputs.
"""

from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (42, 137, 2026)
KINDS = ("tcn", "gru", "attn")


class CausalBlock(nn.Module):
    """A width-three, dilated causal convolution on channel-last tensors."""

    def __init__(self, dilation):
        super().__init__()
        self.dilation = dilation
        self.kernel = nn.Linear(36, 12)
        self.norm = nn.LayerNorm(12)
        self.dropout = nn.Dropout(0.10)

    def forward(self, h):
        # A single matrix multiply on three lagged views avoids dispatching
        # a separate convolution kernel for each small 12-channel tensor.
        d = self.dilation
        padded = F.pad(h, (0, 0, 2 * d, 0))
        taps = torch.cat((padded[:, :-2*d], padded[:, d:-d], h), dim=2)
        update = self.dropout(F.silu(self.norm(self.kernel(taps))))
        return h + update * (5 ** -0.5)


class TemporalRUL(nn.Module):
    """Predict a standardized lifetime offset from the observed prefix."""

    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Use a model in {KINDS}")
        self.recurrent = kind == "gru"
        if self.recurrent:
            self.encoder = nn.GRU(32, 12, batch_first=True)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(32, 12), *(CausalBlock(d) for d in (1, 2, 4, 8, 16))
            )
        self.score = nn.Linear(12, 1, bias=False) if kind != "tcn" else None
        self.head = nn.Sequential(
            nn.Linear(32, 8), nn.SiLU(), nn.Dropout(0.10), nn.Linear(8, 1)
        )

    def forward(self, x, context):
        valid = x[:, :, 16:].gt(0).any(dim=-1)
        h = self.encoder(x)
        if self.recurrent:
            h = h[0]
        if self.score is None:
            weights = valid.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            logits = self.score(h).squeeze(-1).masked_fill(~valid, -1e9)
            weights = logits.softmax(dim=1) * valid
        pooled = (h * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(torch.cat((h[:, -1], pooled, context), dim=1)).squeeze(-1)


def build_model(kind):
    return TemporalRUL(kind)


def _protocol_prior(context, targets, ids):
    """One EOL observation per training cell, regardless of trace length."""
    _, first, inverse, counts = np.unique(
        ids, return_index=True, return_inverse=True, return_counts=True
    )
    lifetime = context[:, 0] + targets
    observed = lifetime[first]
    rates = context[first, 1]
    if not np.allclose(lifetime, observed[inverse], atol=1e-3, rtol=0):
        raise ValueError("Each training battery must have a single observed EOL.")
    if not np.array_equal(context[:, 1], rates[inverse]):
        raise ValueError("Training battery charge rate changed within a cell.")
    stats = {}
    for rate in np.unique(rates):
        group = observed[rates == rate]
        stats[rate] = np.median(group), max(8.0, float(np.std(group)))
    weights = 1.0 / (len(first) * counts[inverse])
    return stats, torch.as_tensor(weights, dtype=torch.float32)


def _prepare(x, context, stats):
    if x.shape != (len(context), 40, 32) or context.shape != (len(x), 8):
        raise ValueError("Expected X[n,40,32] and C[n,8].")
    if not np.isfinite(x).all() or not np.isfinite(context).all():
        raise ValueError("Impute features inside each training fold before fitting.")
    if not set(context[:, 1]).issubset(stats):
        raise ValueError("Charge rate absent from training.")
    center, scale = np.asarray([stats[r] for r in context[:, 1]], dtype=np.float32).T
    c = context.astype(np.float32, copy=True)
    base = center - c[:, 0]
    c[:, 0] = (c[:, 0] - 150) / 100
    c[:, 1] = 2 * c[:, 1] - 5
    return (torch.tensor(x, dtype=torch.float32), torch.from_numpy(c),
            torch.from_numpy(base), torch.from_numpy(scale))


def _predict(net, batch):
    x, c, base, scale = batch
    return base + scale * net(x, c)


def _loss(pred, y, weights, lam):
    # Training labels stay in cycles. The first term gives each cell the
    # same weight. The tail uses that same distribution, including fractional
    # mass at the 20% boundary when batteries have unequal row counts.
    loss = (F.smooth_l1_loss(pred, y, beta=10., reduction="none") * weights).sum()
    if lam:
        errors, order = (pred - y).abs().sort(descending=True)
        w = weights[order]
        mass = (0.20 - (w.cumsum(0) - w)).clamp_min(0).minimum(w)
        loss = loss + lam * (errors * mass).sum() / 0.20
    return loss


def train_predict(kind, X, C, y, ids, Xte, Cte, seed, lam, epochs=100, *, checkpoints=None):
    """Fit on one split, returning RUL in cycles for the supplied queries.

    Pass a single seed or an iterable for an equal-weight seed ensemble.
    With checkpoints, return {epoch: predictions} for inner validation.
    The caller selects epochs without reference to the outer test labels.
    Use observed training cells only. Right-censored queries may be scored
    prospectively, but their predictions have no point-error target.
    """
    seeds = (int(seed),) if isinstance(seed, Integral) else tuple(map(int, seed))
    milestones = {epochs} if checkpoints is None else set(checkpoints)
    if not seeds or not milestones or min(milestones) < 1 or max(milestones) > epochs or lam < 0:
        raise ValueError("Invalid seeds, checkpoint epochs or tail weight.")
    X, C, Xte, Cte = map(np.asarray, (X, C, Xte, Cte))
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    ids = np.asarray(ids).reshape(-1)
    if not (len(y) == len(ids) == len(C) > 0) or not np.isfinite(y).all():
        raise ValueError("Expected one finite observed training RUL per prefix.")
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    stats, w = _protocol_prior(C, y, ids)
    train = _prepare(X, C, stats)
    query = _prepare(Xte, Cte, stats)
    targets = torch.from_numpy(y)
    out = {k: np.zeros(len(Cte), dtype=np.float64) for k in sorted(milestones)}
    with torch.random.fork_rng(devices=[]):
        for s in seeds:
            torch.random.default_generator.manual_seed(s)
            net = build_model(kind)
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            for epoch in range(1, max(milestones) + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(_predict(net, train), targets, w, lam)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if epoch in milestones:
                    net.eval()
                    with torch.inference_mode():
                        # Bound each seed before averaging, matching the outer fold.
                        out[epoch] += _predict(net, query).clamp_min(0).numpy()
                    net.train()
    for values in out.values():
        if not np.isfinite(values).all():
            raise ArithmeticError("Nonfinite temporal RUL prediction.")
        values /= len(seeds)
    return out[epochs] if checkpoints is None else out
