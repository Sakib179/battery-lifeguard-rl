"""5-fold zero-leakage benchmark runner for exp34 XJTU attention models."""
import sys
import time
import numpy as np
import pandas as pd

from . import exp34_xjtu_common as xc
from . import exp34_xjtu_data as xd
from . import exp34_xjtu_models as xm
from . import memory33, xattn33


def main():
    t0 = time.time()
    r = xc.load_rolling()
    features, cells = xc.load_or_build_features()
    cols = ["cell_id", "cycle", "fold", "batch", "truth", "attention29"]
    all_ids = sorted(r.cell_id.unique())
    tables = xd.build_cycle_table(features, cells, all_ids)
    batches = r.drop_duplicates("cell_id").set_index("cell_id")["batch"].to_dict()
    eols = r.drop_duplicates("cell_id").assign(eol=lambda d: (d.cycle + d.truth).astype(int)).set_index("cell_id")["eol"].to_dict()

    # Baselines
    r["memory33"] = memory33.predict(features, r[cols])
    r["xattn33"] = xattn33.predict(features, r[cols])
    r["combined33"] = 0.5 * (r["memory33"] + r["xattn33"])

    for name in ("patchtst", "cross_traj", "conv_gru_attn", "cross_traj_res"):
        r[name] = np.nan

    for fold in sorted(r.fold.unique()):
        tf = time.time()
        m_test = r.fold == fold
        test_df = r.loc[m_test]
        train_ids = sorted(r.loc[~m_test, "cell_id"].unique())
        tr_eols = {c: eols[c] for c in train_ids}
        queries = list(zip(test_df.cell_id.tolist(), test_df.cycle.astype(int).tolist()))
        prior_q = test_df.attention29.to_numpy(dtype=float)

        p_patch = xm.predict_patchtst(
            tables, train_ids, tr_eols, batches, queries, mode="standalone",
            seeds=(11, 29, 47), epochs=100,
        )
        p_xtraj = xm.predict_cross_traj_attn(
            tables, train_ids, tr_eols, batches, queries, mode="standalone",
            seeds=(13, 33, 53), late_steps=35,
        )
        p_gru = xm.predict_conv_gru_attn(
            tables, train_ids, tr_eols, batches, queries, mode="standalone",
            seq_len=64, seeds=(17, 41, 67), epochs=70,
        )
        p_xres = xm.predict_cross_traj_attn(
            tables, train_ids, tr_eols, batches, queries,
            prior_query=prior_q, mode="residual",
            seeds=(13, 33, 53), late_steps=35,
        )
        r.loc[m_test, "patchtst"] = p_patch
        r.loc[m_test, "cross_traj"] = p_xtraj
        r.loc[m_test, "conv_gru_attn"] = p_gru
        r.loc[m_test, "cross_traj_res"] = p_xres
        print(f"Fold {fold}/5 done in {time.time() - tf:.1f}s | finite: "
              f"patch={np.isfinite(p_patch).all()} xtraj={np.isfinite(p_xtraj).all()} "
              f"gru={np.isfinite(p_gru).all()} xres={np.isfinite(p_xres).all()}", flush=True)

    r["ens_standalone"] = (r["patchtst"] + r["cross_traj"] + r["conv_gru_attn"]) / 3.0
    out_tmp = xc.CACHE_DIR / "v1_predictions.csv"
    r.to_csv(out_tmp, index=False)
    print(f"Saved v1 predictions to {out_tmp}", flush=True)

    methods = [
        "attention29", "memory33", "xattn33", "combined33",
        "patchtst", "cross_traj", "conv_gru_attn", "ens_standalone", "cross_traj_res",
    ]
    mtypes = {
        "attention29": "baseline",
        "memory33": "refinement",
        "xattn33": "refinement",
        "combined33": "refinement",
        "patchtst": "standalone",
        "cross_traj": "standalone",
        "conv_gru_attn": "standalone",
        "ens_standalone": "standalone",
        "cross_traj_res": "refinement",
    }
    metrics, _ = xc.score_df(r, methods, mtypes)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")
    print("\n=== ROLLING METRICS (v1) ===")
    print(metrics.query("window=='rolling'")[
        ["model", "model_type", "mae", "pooled", "maximum", "bias", "worst_cell", "worst_cycle", "passes"]
    ].round(4).to_string(index=False))

    print("\n=== BY SUBSET (mae / max) ===")
    for m in methods:
        parts = []
        for w in ["rolling", "2C", "3C", "at50", "at100", "last50", "last20"]:
            sub = metrics[(metrics.model == m) & (metrics.window == w)].iloc[0]
            parts.append(f"{w}={sub.mae:.3f}/{sub.maximum:.3f}")
        print(f"{m:15s}: " + "  ".join(parts))

    for m in ["cross_traj", "cross_traj_res", "patchtst", "conv_gru_attn"]:
        print(f"\n=== TOP 5 WORST ERRORS: {m} ===")
        print(xc.top_errors(r, m, 5).round(3).to_string(index=False))

    # Save temporary v1 predictions in scratch for quick inspection
    out_tmp = xc.CACHE_DIR / "v1_predictions.csv"
    r.to_csv(out_tmp, index=False)
    print(f"\nSaved v1 predictions to {out_tmp}")


if __name__ == "__main__":
    main()
