"""Attention-based rolling RUL correction on the five Stanford_2 rotations."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch.nn.utils.rnn import pad_sequence as pad

from . import stack41
from .cohort41 import OUT, extract
from .gru41 import prepare


class CausalCorrection(nn.Module):
    """Predict EOL residuals using position-aware attention over completed updates."""

    def __init__(self, n_features, lookback):
        super().__init__()
        self.lookback = lookback
        self.projection = nn.Linear(n_features, 24)
        self.position = nn.Embedding(256, 24)
        layer = nn.TransformerEncoderLayer(
            24, 4, dim_feedforward=48, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.output = nn.Linear(24, 1)

    def forward(self, features):
        steps = torch.arange(features.size(1), device=features.device)
        lag = steps[:, None] - steps[None, :]
        mask = (lag < 0) | (lag >= self.lookback)
        encoded = self.projection(features) + self.position(steps) * 0.1
        return self.output(self.encoder(encoded, mask=mask)).squeeze(-1)


def fit_attention(bank, fit, test, lookback, seed):
    train = np.concatenate([bank[key][0] for key in fit])
    center = np.mean(train, axis=0)
    scale = np.std(train, axis=0).clip(1e-6)

    def normalized(keys):
        return pad([
            torch.tensor(np.clip((bank[key][0] - center) / scale, -5, 5),
                         dtype=torch.float32)
            for key in keys
        ], batch_first=True)

    features = normalized(fit)
    queries = normalized(test)
    labels = pad([torch.tensor(bank[key][1], dtype=torch.float32) for key in fit],
                 batch_first=True)
    weights = pad([torch.full((len(bank[key][1]),), 1 / len(bank[key][1]))
                   for key in fit], batch_first=True)
    torch.manual_seed(seed)
    model = CausalCorrection(features.shape[-1], lookback)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    for _ in range(45):
        optimizer.zero_grad(set_to_none=True)
        error = model(features) - labels
        loss = (torch.sqrt(error.square() + 0.04) * weights).sum() / len(fit)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        correction = model(queries)
        torch.testing.assert_close(
            correction[:, :3], model(queries[:, :3]), atol=1e-5, rtol=1e-4
        )
        return {key: correction[i, :len(bank[key][0])].numpy()
                for i, key in enumerate(test)}


def run():
    torch.set_num_threads(1)
    source = extract("Stanford")
    target = extract("Stanford_2", source[1].copy())[0]
    roles = pd.read_csv(OUT / "roles.csv")
    data = pd.read_csv(OUT / "adapted.csv")
    bank = {}
    row_ids = {}
    for cell, group in data.groupby("cell_id"):
        group = group.sort_values("cycle")
        np.testing.assert_array_equal(group.cycle, target[cell][0][:, 0])
        predictions = group[["stack", "ensemble"]].to_numpy() + group.cycle.to_numpy()[:, None]
        features = np.column_stack([prepare(target[cell]), predictions])
        residual = (group.truth - group["stack"]).to_numpy() / 100
        bank[cell] = (features, residual)
        row_ids[cell] = group.index

    for fold, role in roles.groupby("rotation"):
        fit = sorted(role.loc[role.role == "fit", "cell_id"])
        test = sorted(role.loc[role.role == "test", "cell_id"])
        assert len(fit) == 19 and set(fit).isdisjoint(test)
        for lookback in (8, 256):
            corrections = fit_attention(bank, fit, test, lookback, 420 + fold)
            for key, correction in corrections.items():
                idx = row_ids[key]
                data.loc[idx, f"attention_{lookback}"] = np.maximum(
                    0, data.loc[idx, "stack"] + 100 * correction
                )
        print(f"Stanford_2 rotation {fold} scored", flush=True)

    names = ["stack", "adapted", "attention_8", "attention_256"]
    for name in names[2:]:
        data[f"blend_{name}"] = 0.75 * data.adapted + 0.25 * data[name]
    names += ["blend_attention_8", "blend_attention_256"]
    assert np.isfinite(data[names]).all().all()
    output = OUT.parent / "lifeguard_transformer42_external"
    output.mkdir(exist_ok=True)
    data[["cell_id", "cycle", "truth", "rotation", *names]].to_csv(
        output / "predictions.csv", index=False
    )
    scores = score(data, names)
    scores.to_csv(output / "scores.csv", index=False)
    print(scores.to_string(index=False))
    return scores


def score(data, names):
    result = []
    for name in names:
        error = abs(data[name] - data.truth)
        lower = np.maximum(0, np.rint(data[name]) - 5)
        covered = (lower <= data.truth) & (data.truth <= lower + 10)
        result.append({
            "method": name,
            "mae": error.groupby(data.cell_id).mean().mean(),
            "early50": error[data.cycle == 50].mean(),
            "maximum": error.max(),
            "hit10": 100 * covered.groupby(data.cell_id).mean().mean(),
        })
    return pd.DataFrame(result)


def run_zero_shot():
    """Select a bounded Transformer weight using only labeled Stanford cells."""
    torch.set_num_threads(1)
    source, seen, _ = extract("Stanford")
    target = extract("Stanford_2", seen.copy())[0]
    assert set(source).isdisjoint(target)
    source_ids = np.array(sorted(source))
    bank = {}
    for key, item in source.items():
        age = item[0][:, 0]
        bank[key] = (prepare(item), np.log((age + item[2]) / 700))
    for key, item in target.items():
        bank[key] = (prepare(item), None)

    parts = []
    for fold, (train, hold) in enumerate(
        KFold(5, shuffle=True, random_state=42).split(source_ids)
    ):
        train_ids, hold_ids = source_ids[train], source_ids[hold]
        source_fit = {key: source[key] for key in train_ids}
        baseline, _ = stack41.fit(source_fit)
        correction = fit_attention(bank, train_ids, hold_ids, 8, 440 + fold)
        x, a, rows = stack41.join(source, hold_ids)
        rows["stack"] = baseline(x, a)[:, 2]
        log_life = np.concatenate([correction[key] for key in hold_ids])
        rows["attention"] = np.maximum(0, 700 * np.exp(np.clip(log_life, -2, 2)) - rows.cycle)
        parts.append(rows)

    validation = pd.concat(parts, ignore_index=True)
    losses = {}
    for weight in (0.0, 0.125, 0.25, 0.375, 0.5):
        point = validation["stack"] + weight * (validation.attention - validation["stack"])
        error = abs(point - validation.truth)
        # Shrink toward the existing predictor in near-ties on 41 source batteries.
        losses[weight] = error.groupby(validation.cell_id).mean().mean() + 2 * weight**2
    weight = min(losses, key=losses.get)
    targets = sorted(target)
    prediction = fit_attention(bank, source_ids, targets, 8, 445)
    _, _, rows = stack41.join(target, targets)
    baseline = pd.read_csv(OUT / "predictions.csv")
    pd.testing.assert_frame_equal(rows, baseline[rows.columns], check_dtype=False)
    rows["stack"] = baseline["stack"]
    log_life = np.concatenate([prediction[key] for key in targets])
    rows["zero_shot_attention"] = np.maximum(
        0, 700 * np.exp(np.clip(log_life, -2, 2)) - rows.cycle
    )
    rows["zero_shot_blend"] = rows["stack"] + weight * (
        rows.zero_shot_attention - rows["stack"]
    )
    output = OUT.parent / "lifeguard_transformer42_external"
    output.mkdir(exist_ok=True)
    rows.to_csv(output / "zero_shot_predictions.csv", index=False)
    result = score(rows, ["stack", "zero_shot_attention", "zero_shot_blend"])
    result["source_selected_weight"] = weight
    result.to_csv(output / "zero_shot_scores.csv", index=False)
    pd.Series(losses, name="validation_loss").rename_axis("weight").to_csv(
        output / "zero_shot_source_weights.csv"
    )
    print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-shot", action="store_true")
    args = parser.parse_args()
    (run_zero_shot if args.zero_shot else run)()
