"""Discrete residual-life likelihood with right-censored capacity histories."""

from . import transformer42_archive as archive
from . import transfer40
from .score42 import compare
from .transformer42_censor import source_cohorts
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def fit(source, censored, mode):
    torch.manual_seed(42)
    all_cells = source | censored
    _, rows = transfer40.matrix(all_cells)
    x = archive.windows(all_cells, mode, rows)
    w = 1 / rows.groupby("cell_id").cycle.transform("size").to_numpy()
    w /= w.mean()
    mean = np.average(x.mean(axis=1), axis=0, weights=w)
    sd = np.sqrt(np.average(((x - mean)**2).mean(axis=1), axis=0, weights=w))
    sd = np.maximum(sd, 1e-7)

    def normalize(values):
        return torch.as_tensor(np.clip((values - mean) / sd, -6, 6), dtype=torch.float32)

    train = normalize(x)
    age = rows.cycle.to_numpy()
    remaining = rows.truth.to_numpy()
    lo = torch.as_tensor(np.log((remaining - .5) / age), dtype=torch.float32)
    hi = torch.as_tensor(np.log((remaining + .5) / age), dtype=torch.float32)
    survived = torch.as_tensor(np.log(remaining / age), dtype=torch.float32)
    event = torch.as_tensor(~rows.cell_id.isin(censored).to_numpy())
    weights = torch.as_tensor(w, dtype=torch.float32)
    model = archive.CapacityTransformer(train.shape[-1])
    model.output[-1] = nn.Linear(24, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    model.train()
    for _ in range(24):
        for i in torch.randperm(len(rows)).split(256):
            optimizer.zero_grad(set_to_none=True)
            location, width = model(train[i]).unbind(dim=-1)
            scale = .06 + F.softplus(width)
            lower = (lo[i] - location) / scale
            upper = (hi[i] - location) / scale
            gap = (hi[i] - lo[i]) / scale
            # Exact log probability mass in the one-cycle event bin.
            observed = F.logsigmoid(upper) + F.logsigmoid(-lower) + torch.log(-torch.expm1(-gap))
            censored_survival = F.logsigmoid((location - survived[i]) / scale)
            loss = -torch.where(event[i], observed, censored_survival)
            (loss * weights[i]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
    model.eval()

    @torch.inference_mode()
    def predict(cells, queries):
        tokens = normalize(archive.windows(cells, mode, queries))
        output = torch.cat([model(batch) for batch in tokens.split(512)]).numpy()
        return queries.cycle.to_numpy() * np.exp(np.clip(output[:, 0], -6, 5))

    return predict


def run():
    torch.set_num_threads(1)
    source, _, censored, eligible, _ = source_cohorts()
    cells = archive.archived_capacity("SNL", eligible["SNL"])
    previous = pd.read_csv(archive.OUT / "censored_hust/predictions.csv")
    columns = ["dataset", "cell_id", "cycle", "truth",
               "ensemble", "attention_blend", "attention_blend_hust"]
    output = previous[columns].copy()
    assert set(output.cell_id).isdisjoint(set(source) | set(censored))
    print(f"Source data: {len(source)} observed, {len(censored)} censored.", flush=True)
    for mode in ("landmarks", "recent_patches"):
        output[f"survival_{mode}"] = fit(source, censored, mode)(cells, output)
    output["survival_blend"] = .75 * output.ensemble + .125 * (
        output.survival_landmarks + output.survival_recent_patches)
    baseline = output.rename(columns={"ensemble": "point"})
    scores = []
    for method in output.columns[4:]:
        candidate = output.rename(columns={method: "point"})
        score = compare(baseline, candidate).loc["candidate"].to_dict()
        scores.append(dict(method=method, **score))
    directory = archive.OUT / "survival_hust"
    directory.mkdir(parents=True, exist_ok=True)
    output.to_csv(directory / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(directory / "metrics.csv", index=False)
    print(pd.DataFrame(scores).round(2).to_string(index=False))


if __name__ == "__main__":
    run()
