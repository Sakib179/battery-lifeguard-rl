"""Shared data/cache/scoring utilities and Step-1 baseline evaluation for exp34 XJTU."""
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "reports/lifeguard_xjtu_attention_rul_results"
OUT = ROOT / "reports/lifeguard_goal_attention_rul/xjtu"
CACHE_DIR = Path("/Users/sakibsmacbookm5/.gemini/antigravity/brain/5642db09-b89b-4041-8aaa-504477242f3f/scratch")

if str(ROOT / "notebooks_dl") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks_dl"))

from lifeguard_rul import memory33, signals30, xattn33, xjtu_temporal_features


def load_rolling():
    cols = ["cell_id", "cycle", "fold", "batch", "truth", "attention29"]
    r = pd.read_csv(REF / "rolling.csv").query("primary")[cols].reset_index(drop=True)
    assert len(r) == 546 and r.cell_id.nunique() == 22 and r.fold.nunique() == 5
    assert r.groupby("cell_id").fold.nunique().eq(1).all()
    life = pd.read_csv(ROOT / "reports/lifeguard_rul_charge_features_results/eol_audit.csv")
    np.testing.assert_array_equal(
        r.cell_id.map(life.set_index("cell_id").observed_eol_cycle),
        r.cycle + r.truth,
    )
    r["dataset"] = "XJTU"
    return r


def load_or_build_features(force=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sig_path = CACHE_DIR / "signals30_features.pkl"
    cell_path = CACHE_DIR / "xjtu_temporal_cells.pkl"
    t0 = time.time()
    if sig_path.exists() and not force:
        features = pd.read_pickle(sig_path)
    else:
        print("Building signals30 features...", flush=True)
        features = signals30.build()
        features.to_pickle(sig_path)
        print(f"Built signals30 in {time.time() - t0:.1f}s -> {sig_path}", flush=True)
    t1 = time.time()
    if cell_path.exists() and not force:
        with cell_path.open("rb") as f:
            cells = pickle.load(f)
    else:
        print("Building xjtu_temporal_features cells...", flush=True)
        cells = xjtu_temporal_features.build(ROOT)
        with cell_path.open("wb") as f:
            pickle.dump(cells, f)
        print(f"Built temporal cells in {time.time() - t1:.1f}s -> {cell_path}", flush=True)
    return features, cells


def score_df(frame, methods, model_types=None):
    rows, individual = [], []
    sections = {"rolling": frame}
    sections.update({b: g for b, g in frame.groupby("batch", sort=True)})
    sections.update({
        "at50": frame[frame.cycle == 50],
        "at100": frame[frame.cycle == 100],
        "last50": frame[frame.truth <= 50],
        "last20": frame[frame.truth <= 20],
    })
    for window, g in sections.items():
        assert (g.truth > 0).all()
        for name in methods:
            if name not in g or g[name].isna().all():
                continue
            p = g[name].to_numpy(dtype=float)
            y = g.truth.to_numpy(dtype=float)
            assert np.isfinite(p).all() and (p >= 0).all(), f"Invalid preds in {name}"
            diff = p - y
            a = np.abs(diff)
            by = pd.Series(a, index=g.index).groupby(g.cell_id)
            means = by.mean()
            bias_by = pd.Series(diff, index=g.index).groupby(g.cell_id).mean()
            idxmax = int(np.argmax(a))
            worst = g.iloc[idxmax]
            mtype = model_types.get(name, "") if model_types else ""
            rows.append(dict(
                dataset="XJTU",
                window=window,
                model=name,
                model_type=mtype,
                cells=len(means),
                rows=len(g),
                mae=float(means.mean()),
                pooled=float(a.mean()),
                maximum=float(a.max()),
                bias=float(bias_by.mean()),
                worst_cell=worst.cell_id,
                worst_cycle=int(worst.cycle),
                worst_truth=float(worst.truth),
                worst_pred=float(worst[name]),
                passes=bool(means.mean() < 4.0 and a.max() < 15.0),
            ))
            if window == "rolling":
                for cell, e in by:
                    individual.append(dict(
                        dataset="XJTU",
                        model=name,
                        model_type=mtype,
                        cell_id=cell,
                        batch=g.loc[g.cell_id == cell, "batch"].iloc[0],
                        mae=float(e.mean()),
                        maximum=float(e.max()),
                        bias=float(bias_by.loc[cell]),
                        points=int(len(e)),
                    ))
    return pd.DataFrame(rows), pd.DataFrame(individual)


def top_errors(frame, col, k=10):
    d = frame[["cell_id", "cycle", "fold", "batch", "truth"]].copy()
    d["pred"] = frame[col].to_numpy(dtype=float)
    d["err"] = d["pred"] - d["truth"]
    d["abs_err"] = d["err"].abs()
    return d.sort_values("abs_err", ascending=False).head(k).reset_index(drop=True)


def cell_summary(frame, col):
    d = frame.copy()
    d["err"] = d[col] - d["truth"]
    d["abs_err"] = d["err"].abs()
    return d.groupby(["batch", "cell_id", "fold"]).agg(
        eol=("truth", lambda s: int((s + d.loc[s.index, "cycle"]).iloc[0])),
        pts=("cycle", "size"),
        mae=("abs_err", "mean"),
        max_err=("abs_err", "max"),
        bias=("err", "mean"),
    ).sort_values("max_err", ascending=False).reset_index()


def main():
    r = load_rolling()
    features, cells = load_or_build_features()
    cols = ["cell_id", "cycle", "fold", "batch", "truth", "attention29"]
    r["memory33"] = memory33.predict(features, r[cols])
    r["xattn33"] = xattn33.predict(features, r[cols])
    r["combined33"] = 0.5 * (r["memory33"] + r["xattn33"])

    methods = ["attention29", "memory33", "xattn33", "combined33"]
    metrics, _ = score_df(r, methods)
    print("\n=== BASELINE METRICS (rolling) ===")
    print(metrics.query("window=='rolling'")[
        ["model", "mae", "pooled", "maximum", "bias", "worst_cell", "worst_cycle", "passes"]
    ].round(4).to_string(index=False))

    print("\n=== BASELINE BY SUBSET (mae / max) ===")
    piv = metrics.pivot(index="model", columns="window", values=["mae", "maximum"])
    for m in methods:
        parts = []
        for w in ["rolling", "2C", "3C", "at50", "at100", "last50", "last20"]:
            sub = metrics[(metrics.model == m) & (metrics.window == w)].iloc[0]
            parts.append(f"{w}={sub.mae:.3f}/{sub.maximum:.3f}")
        print(f"{m:12s}: " + "  ".join(parts))

    for m in methods:
        print(f"\n=== TOP 8 WORST ERRORS: {m} ===")
        print(top_errors(r, m, 8).round(3).to_string(index=False))

    print("\n=== PER-CELL SUMMARY (attention29, sorted by max_err) ===")
    print(cell_summary(r, "attention29").round(3).to_string(index=False))

    print("\n=== SIGNALS30 COLUMNS ===")
    print(list(features.columns))
    print(f"signals30 shape: {features.shape}, cells count: {len(cells)}")
    sample_cid = next(iter(cells))
    sample_cyc = next(iter(cells[sample_cid]["cycles"].values()))
    print("temporal cell cycle keys:", sorted(sample_cyc.keys()))


if __name__ == "__main__":
    main()
