"""Conditional residual diffusion comparator for frozen Notebook 37 predictions.

Fit an empirical Gaussian mixture on similar forecast contexts, one neighbor
per development cell. Solve the one-dimensional variance-exploding diffusion
probability flow ODE for three quantiles using its analytic Gaussian-mixture
score. These are model quantiles without a coverage guarantee. The held-out
split applies to the residual layer only. Earlier predictors are frozen.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reports/lifeguard_validation37/predictions.csv"
OUT = ROOT / "reports/lifeguard_validation38/diffusion.csv"


def context(d):
    """Forecast-time information only, without true lifetime or future cycles."""
    base = d[["XGBoost", "Transformer", "LSTM", "GRU", "Reference mean"]].to_numpy()
    center = d.Proposed.to_numpy()
    return np.column_stack([np.log1p(d.cycle), np.log1p(np.maximum(center, 0)),
                            np.log1p(base.std(axis=1)),
                            np.arcsinh((base.mean(axis=1) - center) / 20)])


def quantiles(residuals, steps=48):
    # In log noise time, dx/dlog(sigma) = -sigma^2 score.
    # Terminal smoothing bandwidth is 2 cycles.
    means = residuals[:, None, :]
    start = 100 * np.maximum(residuals.std(axis=1, keepdims=True), 2)
    x = residuals.mean(axis=1, keepdims=True) + start * np.array([-1.644854, 0., 1.644854])
    delta = np.log(2 / start) / steps

    def drift(state, sigma):
        diff = state[:, :, None] - means
        logits = -.5 * (diff / sigma[:, :, None]) ** 2
        weights = np.exp(logits - logits.max(axis=2, keepdims=True))
        return (weights * diff).sum(axis=2) / weights.sum(axis=2)

    for k in range(steps):
        sigma = start * np.exp(k * delta)
        mid = x + .5 * delta * drift(x, sigma)
        x += delta * drift(mid, sigma * np.exp(.5 * delta))
    return x


def estimate(source, query):
    a, b = context(source), context(query)
    scale = a.std(axis=0).clip(.1)
    errors = (source.truth - source.Proposed).to_numpy()
    distances, neighbors = [], []
    for rows in source.groupby(["dataset", "cell_id"]).indices.values():
        dist = (((b[:, None] - a[rows]) / scale) ** 2).sum(axis=2)
        distances.append(dist.min(axis=1))
        neighbors.append(errors[rows[dist.argmin(axis=1)]])
    nearest = np.argsort(np.stack(distances, axis=1), axis=1)[:, :24]
    samples = np.take_along_axis(np.stack(neighbors, axis=1), nearest, axis=1)
    return np.maximum(0, query.Proposed.to_numpy()[:, None] + quantiles(samples))


def run():
    d = pd.read_csv(SOURCE)
    keys = ["dataset", "cell_id", "cycle"]
    family = d.dataset.str.replace(r"^Tongji.*$", "Tongji", regex=True)
    result = d[keys].copy()
    for name in family.unique():
        mask = family == name
        train = d[~family.isin(["CALCE", "MICH", name])]
        assert set(train.cell_id).isdisjoint(d.loc[mask, "cell_id"])
        result.loc[mask, ["lower", "pred", "upper"]] = estimate(train, d.loc[mask].drop(columns="truth"))
    assert np.isfinite(result[["lower", "pred", "upper"]]).all().all()
    assert (result.lower <= result.pred).all() and (result.pred <= result.upper).all()
    assert not result.duplicated(keys).any()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result[keys + ["lower", "upper", "pred"]].to_csv(OUT, index=False)
    return result.assign(mae=(d.truth - result.pred).abs(),
                         coverage=d.truth.between(result.lower, result.upper),
                         width=result.upper - result.lower).groupby(keys[:2])[
                             ["mae", "coverage", "width"]].mean().groupby(level=0).mean()


if __name__ == "__main__":
    print(run().round(3))
