"""Evaluate capacity-prefix Transformers on frozen cross-archive RUL splits."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import transfer40
from .score42 import compare

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reports/lifeguard_validation40"
CACHE = ROOT / "reports/lifeguard_validation50/external/cache"
UNSEEN = ROOT / "reports/lifeguard_validation50/unseen"
OUT = ROOT / "reports/lifeguard_validation42/archive"


def archived_capacity(dataset, expected):
    """Recover Notebook 40 capacity traces and verify the original eligible IDs."""
    with (CACHE / f"{dataset}.pkl").open("rb") as file:
        recorded = pickle.load(file)
    trajectories = {}
    for key in sorted(expected):
        cell = recorded[key]
        levels = np.asarray(cell["soh"]) / 100
        crossing = np.flatnonzero(levels <= .8)
        if crossing.size:
            end = crossing[0] + 1
            if end > 100 and np.array_equal(cell["cyc"][:end], np.arange(1, end + 1)):
                trajectories[key] = levels[:end]
    if set(trajectories) != set(expected):
        replayed = transfer40.read(dataset, [])
        assert set(replayed) == set(expected)
        return replayed
    return trajectories


def token_features(capacity, ages, sequence):
    """Construct tokens using landmarks or contiguous recent patches."""
    issue = ages[:, None]
    end = issue - 2
    if sequence == "landmarks":
        boundaries = np.rint(end * np.linspace(.10, 1, 11)).astype(int)
    else:
        offsets = np.arange(10, -1, -1) * 4
        boundaries = end - offsets
    lo, hi = boundaries[:, :-1], boundaries[:, 1:]
    trace = pd.Series(capacity).rolling(7, min_periods=1).median().to_numpy()
    base = trace[18]
    reserve = np.maximum(trace[end] - .8, .0005)
    delta = trace[lo] - trace[hi]
    width = hi - lo
    return np.stack(np.broadcast_arrays(trace[hi] - .8, trace[hi] - base,
                    delta, delta / reserve, width, hi / end,
                    trace[hi] - trace[end], np.log(issue),
                    base, reserve), axis=-1)


def windows(trajectories, sequence, queries=None):
    if queries is None:
        queries = pd.DataFrame(
            [(key, age, len(q) - age) for key, q in trajectories.items()
             for age in range(50, len(q), 10)], columns=["cell_id", "cycle", "truth"])
    pieces = []
    for key, group in queries.groupby("cell_id", sort=False):
        q = trajectories[key]
        ages = group.cycle.to_numpy()
        np.testing.assert_equal(q.size - ages, group.truth)
        tokens = token_features(q, ages, sequence)
        for j in {0, len(ages) // 2, len(ages) - 1}:
            np.testing.assert_allclose(
                tokens[j], token_features(q[:ages[j] - 1], ages[j:j+1], sequence)[0])
        pieces.append((group.index, tokens))
    indices = np.concatenate([idx for idx, _ in pieces])
    return np.concatenate([tokens for _, tokens in pieces])[np.argsort(indices)]


class CapacityTransformer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        width = 24
        self.project = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.zeros(1, 10, width))
        self.encoder = nn.TransformerEncoderLayer(
            width, 3, dim_feedforward=48, activation="gelu", batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, values):
        encoded = self.encoder(self.project(values) + self.position)
        return self.output(encoded[:, -1]).squeeze(-1)


def fit(source, mode, seed, *, censored=None):
    torch.manual_seed(seed)
    censored = {} if censored is None else censored
    if set(source) & set(censored):
        raise ValueError("Observed and right-censored training IDs must be disjoint.")
    combined = dict(source, **censored)
    _, rows = transfer40.matrix(combined)
    x = windows(combined, mode, rows)
    w = 1 / rows.groupby("cell_id").cycle.transform("size").to_numpy()
    w /= w.mean()
    mean = np.average(x.mean(axis=1), axis=0, weights=w)
    sd = np.sqrt(np.average(((x - mean)**2).mean(axis=1), axis=0, weights=w))
    sd = np.maximum(sd, 1e-7)

    def normalize(values):
        return torch.as_tensor(np.clip((values - mean) / sd, -6, 6), dtype=torch.float32)

    train = normalize(x)
    y = torch.as_tensor(np.log(rows.truth / rows.cycle).to_numpy(), dtype=torch.float32)
    weights = torch.as_tensor(w, dtype=torch.float32)
    lower_bound = torch.as_tensor(rows.cell_id.isin(censored).to_numpy())
    model = CapacityTransformer(train.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    model.train()
    for _ in range(24):
        for indices in torch.randperm(len(y)).split(256):
            optimizer.zero_grad(set_to_none=True)
            estimate = model(train[indices])
            constraint = lower_bound[indices]
            target = y[indices]
            estimate = torch.where(constraint, torch.minimum(estimate, target), estimate)
            loss = nn.functional.smooth_l1_loss(estimate, target,
                                                reduction="none", beta=.3)
            (loss * weights[indices]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
    model.eval()

    @torch.inference_mode()
    def predict(cells, queries):
        features = normalize(windows(cells, mode, queries))
        estimates = torch.cat([model(part) for part in features.split(512)]).numpy()
        return queries.cycle.to_numpy() * np.exp(np.clip(estimates, -6, 5))

    return predict


def learn_blend(source, eligible, modes):
    """Select fixed and age-dependent weights from source archives held out in turn."""
    candidates = np.linspace(0, 1, 21)
    diagnostics = []
    by_age = []
    for archive in transfer40.SOURCE:
        held = {key: source[key] for key in eligible[archive]}
        training = {key: values for key, values in source.items() if key not in held}
        features, rows = transfer40.matrix(held)
        baseline = transfer40.fit(training)(features, rows.cycle.to_numpy())
        attention = np.mean([fit(training, mode, 42)(held, rows) for mode in modes], axis=0)
        for weight in candidates:
            estimate = baseline + weight * (attention - baseline)
            scaled = (estimate - rows.truth).abs() / (rows.cycle + rows.truth)
            diagnostics.append(dict(source_archive=archive, weight=weight,
                                    normalized_mae=scaled.groupby(rows.cell_id).mean().mean()))
            bins = age_group(rows.cycle)
            for group in np.unique(bins):
                selected = bins == group
                by_age.append(dict(source_archive=archive, age_group=group, weight=weight,
                                   normalized_mae=scaled[selected].groupby(rows.cell_id[selected]).mean().mean()))
    diagnostics = pd.DataFrame(diagnostics)
    weight = diagnostics.groupby("weight").normalized_mae.mean().idxmin()
    by_age = pd.DataFrame(by_age)
    zero_weight = by_age[by_age.weight == 0].set_index(["source_archive", "age_group"])
    index = pd.MultiIndex.from_frame(by_age[["source_archive", "age_group"]])
    by_age["excess_mae"] = by_age.normalized_mae - zero_weight.normalized_mae.reindex(index).to_numpy()
    objective = by_age.groupby(["age_group", "weight"]).excess_mae.agg(["mean", "max"])
    # Penalize degradation on the least favorable seen archive and shrink sparse
    # age-specific estimates toward the global source-selected weight.
    objective["loss"] = .5 * (objective["mean"] + objective["max"])
    objective["loss"] += .02 * (objective.index.get_level_values("weight") - weight)**2
    schedule = objective.reset_index().sort_values("loss").drop_duplicates("age_group")
    schedule = schedule.set_index("age_group").weight.reindex(range(4), fill_value=weight)
    return float(weight), diagnostics, schedule, by_age


def age_group(ages):
    return np.searchsorted([100, 250, 500], ages, side="right")


def run():
    torch.set_num_threads(1)
    audit = pd.read_csv(SOURCE / "audit.csv")
    eligible = audit[audit.status == "eligible"].groupby("dataset").cell_id.apply(set)
    source = {}
    for name in transfer40.SOURCE:
        source.update(archived_capacity(name, eligible[name]))
    assert len(source) == 111
    print(f"Fitting capacity models on {len(source)} source cells.", flush=True)
    modes = ("landmarks", "recent_patches")
    weight, diagnostics, schedule, age_diagnostics = learn_blend(source, eligible, modes)
    print(f"Archive-held-out source tuning selected weight {weight:.2f}.", flush=True)
    print(f"Source-selected weights by issue age: {schedule.to_list()}", flush=True)
    models = {mode: fit(source, mode, seed=42) for mode in modes}
    baseline = transfer40.fit(source)
    archive = pd.read_csv(SOURCE / "transfer.csv")
    novel = pd.read_csv(UNSEEN / "queries.csv").rename(columns={
        "cell": "cell_id", "archive": "dataset", "issue": "cycle", "true_rul": "truth"})
    predictions = []
    for name, group in pd.concat([archive, novel]).groupby("dataset"):
        group = group.reset_index(drop=True)
        ids = set(group.cell_id)
        assert ids.isdisjoint(source)
        if name in eligible and name in transfer40.TARGET:
            cells = archived_capacity(name, eligible[name])
            comparison = group.zero.to_numpy()
        else:
            manifest = pd.read_csv(UNSEEN / "manifest.csv")
            events = manifest.query("archive == @name and role == 'target'").set_index("cell").eol
            assert ids == set(events.index)
            cells = {}
            for key, event in events.items():
                measured = pd.read_csv(UNSEEN / "cache" / f"{key}.csv")
                history = measured.iloc[:event]
                np.testing.assert_array_equal(history.cycle, np.arange(1, event + 1))
                assert (history.soh.iloc[:-1] > .8).all() and history.soh.iloc[-1] <= .8
                cells[key] = history.soh.to_numpy()
            features, order = transfer40.matrix(cells)
            estimates = baseline(features, order.cycle.to_numpy())
            lookup = order.assign(estimate=estimates).set_index(["cell_id", "cycle"])
            comparison = lookup.loc[list(zip(group.cell_id, group.cycle)), "estimate"].to_numpy()
        group["ensemble"] = comparison
        for mode in modes:
            group[mode] = models[mode](cells, group)
        group["attention_mean"] = group[list(modes)].mean(axis=1)
        group["attention_blend"] = .75 * group.ensemble + .25 * group.attention_mean
        group["source_selected_blend"] = (1 - weight) * group.ensemble + weight * group.attention_mean
        age_weights = schedule.to_numpy()[age_group(group.cycle)]
        group["source_age_blend"] = group.ensemble + age_weights * (group.attention_mean - group.ensemble)
        predictions.append(group[["dataset", "cell_id", "cycle", "truth", "ensemble",
                                  *modes, "attention_mean", "attention_blend",
                                  "source_selected_blend", "source_age_blend"]])
    predictions = pd.concat(predictions, ignore_index=True)
    scores = []
    for name, group in predictions.groupby("dataset"):
        reference = group.rename(columns={"ensemble": "point"})
        for method in predictions.columns[4:]:
            error = (group[method] - group.truth).abs()
            candidate = group.rename(columns={method: "point"})
            scored = compare(reference, candidate).loc["candidate"].to_dict()
            scores.append(dict(dataset=name, method=method, **scored,
                               abs_error_le_5_pct=100 * error.le(5).groupby(group.cell_id).mean().mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostics.assign(selected_weight=weight).to_csv(OUT / "source_blend_validation.csv", index=False)
    age_diagnostics.assign(selected_weight=age_diagnostics.age_group.map(schedule)).to_csv(
        OUT / "source_age_blend_validation.csv", index=False)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "metrics.csv", index=False)
    print(pd.DataFrame(scores).round(2).to_string(index=False))


if __name__ == "__main__":
    run()
