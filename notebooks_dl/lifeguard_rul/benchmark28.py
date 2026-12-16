"""Notebook 28. Reproduce the exploratory XJTU RUL comparison in the foreground."""
import hashlib
import json
import os
from pathlib import Path
import zipfile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd

from . import calibration28, dynamics28, formation28, voltage28
from . import xjtu_temporal_validation as v

OUT = v.REPORTS / "lifeguard_xjtu_formation_rul_results"
MODELS = ["E0", "consensus", "dynamics", "voltage", "calibration", "formation",
          "fixed_attention", "health_attention", "hybrid"]
KEY = v.KEY


def read_reference(cells):
    data = v.manifest(cells)
    prior = pd.read_csv(v.OUT / "predictions.csv")
    cols = KEY + ["fold", "batch", "primary", "eligible", "truth"]
    pd.testing.assert_frame_equal(data[cols].sort_values(KEY).reset_index(drop=True),
                                  prior[cols].sort_values(KEY).reset_index(drop=True))
    data = data[cols].merge(prior[KEY + ["E0", "consensus", "attn", "tcn"]],
                            on=KEY, validate="1:1")
    seeds = pd.read_csv(v.OUT / "seed_predictions.csv")
    for model in ("attn", "tcn"):
        runs = seeds[seeds.model == model].pivot(index=KEY + ["fold"], columns="seed", values="forecast")
        aligned = data.set_index(KEY + ["fold"])[model].sort_index()
        assert set(runs.columns) == set(v.SEEDS) and runs.notna().all().all()
        assert runs.index.equals(aligned.index)
        np.testing.assert_allclose(runs.mean(axis=1), aligned, atol=5e-5, rtol=0)
    expected = np.where(data.batch == "2C", data.E0, .5*data.E0 + .25*(data.attn + data.tcn))
    np.testing.assert_allclose(data.consensus, expected, atol=1e-7, rtol=0)
    return data


def predict(cells, data, curves, retrain):
    """The saved attention predictions are cross-fitted. Full mode refits all 15 networks."""
    config = json.loads((v.OUT / "run_config.json").read_text())
    inputs = v.prepare(cells, data) if retrain else None
    for fold in range(1, 6):
        train = data[data.eligible & (data.fold != fold)]
        ids = sorted(train.cell_id.unique())
        test = data[data.fold == fold]
        q = v.queries(test)
        assert set(ids).isdisjoint(test.cell_id)
        # Remove all label and lifetime metadata for every queried battery.
        masked = {c: cells[c] for c in ids}
        for c in test.cell_id.unique():
            masked[c] = {k: cells[c][k] for k in ("batch", "cycles")}
        base = v.gp.predict(v.FeatureCache(masked), ids, q)["E0"]
        np.testing.assert_allclose(test.E0, base, atol=1e-7, rtol=0)
        if retrain:
            cfg = next(r for r in config["outer_folds"] if r["fold"] == fold)
            kind, scale, lam, epochs = cfg["attn"]
            assert kind == "attn"
            args = v.transform(inputs, train, test, scale)
            runs = [v.nets.train_predict(kind, *args, seed, lam, epochs=epochs) for seed in v.SEEDS]
            attention = np.stack(runs).mean(0)
            np.testing.assert_allclose(test.attn, attention, atol=1e-3, rtol=0)
            data.loc[test.index, "attn"] = attention
        attention = data.loc[test.index, "attn"].to_numpy()
        for name, module, args in [("dynamics", dynamics28, ()), ("voltage", voltage28, (curves,)),
                                   ("calibration", calibration28, ()), ("formation", formation28, ())]:
            data.loc[test.index, name] = module.predict(masked, ids, q, base, *args)
        f = data.loc[test.index, "formation"].to_numpy()
        diff = np.where(test.batch == "3C", .25 * (attention - f), 0.)
        data.loc[test.index, "fixed_attention"] = f + diff
        weight = np.array([formation28.health_weight(masked[c], t) for c,t in q])
        data.loc[test.index, "health_attention"] = f + weight * diff
        data.loc[test.index, "hybrid"] = formation28.combine(masked, q, f, attention)
        print(f"Fold {fold}/5 completed", flush=True)
    assert np.isfinite(data[MODELS]).all().all() and (data[MODELS] >= 0).all().all()
    return data


def audit(cells, data):
    """Check raw GP and network inputs, then replay every new feature with a truncated history."""
    n = v.verify_prefixes(cells)
    assert n == len(data)
    for c, t in v.queries(data):
        cell = cells[c]
        prefix = {"batch": cell["batch"], "cycles": {k:r for k,r in cell["cycles"].items() if k < t}}
        if t <= 150:
            np.testing.assert_allclose(list(formation28.profile(cell, t).values()),
                                       list(formation28.profile(prefix, t).values()), rtol=0, atol=0)
        assert formation28.health_weight(cell, t) == formation28.health_weight(prefix, t)
    # Run each fold in isolation at cycle 50, 100 and its last available checkpoint.
    checked = 0
    for fold in range(1, 6):
        fit = sorted(data.loc[data.eligible & (data.fold != fold), "cell_id"].unique())
        for cid, part in data[data.fold == fold].groupby("cell_id"):
            for t in sorted({50, 100, int(part.cycle.max())}):
                row = part[part.cycle == t].iloc[0]
                subset = {i:cells[i] for i in fit}
                subset[cid] = {"batch": row.batch, "cycles": {
                    k:r for k,r in cells[cid]["cycles"].items() if k < t}}
                q = [(cid, t)]
                f = formation28.predict(subset, fit, q, [row.E0])
                h = formation28.combine(subset, q, f, np.array([row.attn]))
                np.testing.assert_allclose([f[0], h[0]], [row.formation, row.hybrid], atol=1e-7, rtol=0)
                checked += 1
    return {"prefixes": n, "isolated_replays": checked}


def tables(data):
    d = data[data.primary].copy()
    scores = v.evaluate(d, MODELS)
    parts = {"matched": d, "all_positive": data[data.eligible], "2C": d[d.batch=="2C"],
             "3C": d[d.batch=="3C"], "cycle50": d[d.cycle==50], "cycle100": d[d.cycle==100],
             "final50": d[d.truth<=50], "final20": d[d.truth<=20]}
    parts.update({f"fold{f}": x for f,x in d.groupby("fold")})
    slices = pd.concat([v.evaluate(x, ["consensus", "hybrid"]).assign(subset=name)
                        for name,x in parts.items()], ignore_index=True)
    cells = []
    for cid,x in d.groupby("cell_id"):
        a, b = (x.consensus-x.truth).abs(), (x.hybrid-x.truth).abs()
        cells.append(dict(cell_id=cid, batch=x.batch.iloc[0], fold=x.fold.iloc[0], rows=len(x),
                          previous_mae=a.mean(), mae=b.mean(), change=b.mean()-a.mean(),
                          previous_max=a.max(), maximum=b.max(), worst_cycle=x.loc[b.idxmax(),"cycle"]))
    cells = pd.DataFrame(cells)
    # Descriptive paired bootstrap, sampling entire cells within each protocol.
    rng = np.random.default_rng(28)
    samples = np.hstack([rng.choice(g.change.to_numpy(), (10000, len(g))) for _,g in cells.groupby("batch")])
    ci = np.quantile(samples.mean(axis=1), [.025, .975])
    return dict(predictions=data, metrics=scores, slices=slices, per_cell=cells), ci


def run(retrain=True, out=OUT):
    from . import report28
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        cells = v.ft.build(v.ROOT)
        data = read_reference(cells)
        curves = voltage28.prepare(v.ROOT, cells)
        data = predict(cells, data, curves, retrain)
        checks = audit(cells, data)
        results, ci = tables(data)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = [v.OUT / f for f in ("run_config.json", "predictions.csv", "seed_predictions.csv")]
    inputs += [v.REF / "rolling_loco_predictions.csv",
               v.REPORTS / "lifeguard_digital_twin_validation_results/cell_splits.csv"]
    inputs += sorted(Path(__file__).parent.glob("*.py"))
    config = dict(**checks, attention_refit=retrain, seeds=v.SEEDS,
                  paired_bootstrap_95=ci.tolist(), sha256={str(p.relative_to(v.ROOT)):
                  hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    for name, table in results.items():
        table.to_csv(out / (name + ".csv"), index=False)
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    report28.write(out, results, config)
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for name in [*(k+".csv" for k in results), "run_config.json", "summary.md", "comparison.png"]:
            archive.write(out / name, name)
    return results["metrics"]


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
