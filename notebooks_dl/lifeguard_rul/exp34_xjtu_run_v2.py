"""5-fold zero-leakage v2 benchmark of all exp34 XJTU attention architectures."""
import time
import numpy as np
import pandas as pd

from . import exp34_xjtu_common as xc
from . import exp34_xjtu_data as xd
from . import exp34_xjtu_models_v2 as xm2
from . import memory33, xattn33


def causal_eol_smooth(frame: pd.DataFrame, col: str, alpha: float = 0.7, soh_start: float = 95.0, tables=None) -> np.ndarray:
    """Strictly causal exponential smoothing of implied EOL = pred + cycle (<= t only)."""
    out = frame[col].to_numpy(dtype=float, copy=True)
    for cid, grp in frame.groupby("cell_id", sort=False):
        g = grp.sort_values("cycle")
        idx = g.index.to_numpy()
        ages = g.cycle.to_numpy(dtype=float)
        preds = out[idx]
        eol_hat = preds + ages
        # Simple causal EWMA on implied EOL
        s = np.empty_like(eol_hat)
        s[0] = eol_hat[0]
        for k in range(1, len(s)):
            s[k] = alpha * eol_hat[k] + (1.0 - alpha) * s[k - 1]
        out[idx] = np.maximum(0.0, s - ages)
    return out


def causal_monotone_rul(frame: pd.DataFrame, col: str) -> np.ndarray:
    """Strictly causal non-increasing RUL projection: rul(t) <= rul(t_prev)."""
    out = frame[col].to_numpy(dtype=float, copy=True)
    for cid, grp in frame.groupby("cell_id", sort=False):
        g = grp.sort_values("cycle")
        idx = g.index.to_numpy()
        vals = out[idx]
        for k in range(1, len(vals)):
            vals[k] = min(vals[k], vals[k - 1])
        out[idx] = np.maximum(0.0, vals)
    return out


def main():
    t0 = time.time()
    r = xc.load_rolling()
    features, cells = xc.load_or_build_features()
    cols = ["cell_id", "cycle", "fold", "batch", "truth", "attention29"]
    all_ids = sorted(r.cell_id.unique())
    tables = xd.build_cycle_table(features, cells, all_ids)
    batches = r.drop_duplicates("cell_id").set_index("cell_id")["batch"].to_dict()
    eols = (
        r.drop_duplicates("cell_id")
        .assign(eol=lambda d: (d.cycle + d.truth).astype(int))
        .set_index("cell_id")["eol"]
        .to_dict()
    )

    # Baselines
    r["memory33"] = memory33.predict(features, r[cols])
    r["xattn33"] = xattn33.predict(features, r[cols])
    r["combined33"] = 0.5 * (r["memory33"] + r["xattn33"])

    model_cols = [
        "patchtst_pure", "patchtst_phys",
        "cross_traj_sa", "cross_traj_ref",
        "conv_gru_pure", "conv_gru_phys",
    ]
    for c in model_cols:
        r[c] = np.nan

    for fold in sorted(r.fold.unique()):
        tf = time.time()
        m_test = r.fold == fold
        test_df = r.loc[m_test]
        train_ids = sorted(r.loc[~m_test, "cell_id"].unique())
        tr_eols = {c: eols[c] for c in train_ids}
        queries = list(zip(test_df.cell_id.tolist(), test_df.cycle.astype(int).tolist()))
        prior_q = test_df.attention29.to_numpy(dtype=float)

        # Shared fold-local causal anchors strictly from training cells (inner LOO for train)
        cut_3c = xm2.discover_regimes(tables, train_ids, batches)
        tr_q = [(c, t) for c in train_ids for t in range(50, int(tr_eols[c]), 10)]
        anchor_tr = xm2._compute_inner_oof_anchor(tables, train_ids, tr_eols, batches, cut_3c, tr_q)
        anchor_q = xm2._compute_query_anchor(tables, train_ids, tr_eols, batches, cut_3c, queries)

        # Model 2: Cross-Battery Trajectory Attention (standalone & refinement)
        p_xsa = xm2.predict_cross_traj_v2(
            tables, train_ids, tr_eols, batches, queries,
            mode="standalone", seeds=(13, 33, 53), late_steps=35,
        )
        p_xref = xm2.predict_cross_traj_v2(
            tables, train_ids, tr_eols, batches, queries,
            prior_query=prior_q, mode="refinement", seeds=(13, 33, 53), late_steps=35,
        )

        # Model 1: Multi-Scale PatchTST (pure & physics-anchored standalone)
        p_pp = xm2.predict_patchtst_v2(
            tables, train_ids, tr_eols, batches, queries,
            anchored=False, seeds=(11, 29, 47), epochs=70,
        )
        p_pa = xm2.predict_patchtst_v2(
            tables, train_ids, tr_eols, batches, queries,
            anchored=True, seeds=(11, 29, 47), epochs=60,
            anchor_tr=anchor_tr, anchor_q=anchor_q,
        )

        # Model 3: Conv1D + Causal GRU + Self-Attention (pure & physics-anchored standalone)
        p_gp = xm2.predict_conv_gru_attn_v2(
            tables, train_ids, tr_eols, batches, queries,
            anchored=False, seq_len=64, seeds=(17, 41, 67), epochs=65,
        )
        p_ga = xm2.predict_conv_gru_attn_v2(
            tables, train_ids, tr_eols, batches, queries,
            anchored=True, seq_len=64, seeds=(17, 41, 67), epochs=55,
            anchor_tr=anchor_tr, anchor_q=anchor_q,
        )

        r.loc[m_test, "cross_traj_sa"] = p_xsa
        r.loc[m_test, "cross_traj_ref"] = p_xref
        r.loc[m_test, "patchtst_pure"] = p_pp
        r.loc[m_test, "patchtst_phys"] = p_pa
        r.loc[m_test, "conv_gru_pure"] = p_gp
        r.loc[m_test, "conv_gru_phys"] = p_ga
        print(f"Fold {fold}/5 done in {time.time() - tf:.1f}s (cut_3c={cut_3c:.5f})", flush=True)

    # Clean equal-weight ensembles
    r["ens_sa_3"] = (r["patchtst_phys"] + r["cross_traj_sa"] + r["conv_gru_phys"]) / 3.0
    r["ens_sa_smooth"] = causal_eol_smooth(r, "ens_sa_3", alpha=0.65)
    r["ens_sa_mono"] = causal_monotone_rul(r, "ens_sa_3")
    r["ens_ref_all"] = (r["cross_traj_ref"] + r["memory33"] + r["xattn33"]) / 3.0
    r["ens_hybrid"] = (r["cross_traj_ref"] + r["patchtst_phys"] + r["conv_gru_phys"] + r["cross_traj_sa"]) / 4.0
    r["ens_hybrid_smooth"] = causal_eol_smooth(r, "ens_hybrid", alpha=0.65)
    r["ens_ref_smooth"] = causal_eol_smooth(r, "ens_ref_all", alpha=0.65)

    out_tmp = xc.CACHE_DIR / "v2_predictions.csv"
    r.to_csv(out_tmp, index=False)

    methods = [
        "attention29", "memory33", "xattn33", "combined33",
        "patchtst_pure", "conv_gru_pure",
        "patchtst_phys", "cross_traj_sa", "conv_gru_phys",
        "ens_sa_3", "ens_sa_smooth", "ens_sa_mono",
        "cross_traj_ref", "ens_hybrid", "ens_hybrid_smooth",
        "ens_ref_all", "ens_ref_smooth",
    ]
    mtypes = {
        "attention29": "baseline",
        "memory33": "refinement",
        "xattn33": "refinement",
        "combined33": "refinement",
        "patchtst_pure": "standalone_pure",
        "conv_gru_pure": "standalone_pure",
        "patchtst_phys": "standalone_phys",
        "cross_traj_sa": "standalone_phys",
        "conv_gru_phys": "standalone_phys",
        "ens_sa_3": "standalone_ens",
        "ens_sa_smooth": "standalone_ens",
        "ens_sa_mono": "standalone_ens",
        "cross_traj_ref": "refinement",
        "ens_hybrid": "refinement_ens",
        "ens_hybrid_smooth": "refinement_ens",
        "ens_ref_all": "refinement_ens",
        "ens_ref_smooth": "refinement_ens",
    }
    metrics, _ = xc.score_df(r, methods, mtypes)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")
    print("\n=== ROLLING METRICS (v2) ===")
    print(metrics.query("window=='rolling'")[
        ["model", "model_type", "mae", "pooled", "maximum", "bias", "worst_cell", "worst_cycle", "passes"]
    ].round(4).to_string(index=False))

    print("\n=== BY SUBSET (mae / max) ===")
    for m in methods:
        parts = []
        for w in ["rolling", "2C", "3C", "at50", "at100", "last50", "last20"]:
            sub = metrics[(metrics.model == m) & (metrics.window == w)].iloc[0]
            parts.append(f"{w}={sub.mae:.3f}/{sub.maximum:.3f}")
        print(f"{m:18s}: " + "  ".join(parts))

    for m in ["cross_traj_sa", "patchtst_phys", "conv_gru_phys", "ens_sa_3", "cross_traj_ref", "ens_ref_all"]:
        print(f"\n=== TOP 5 WORST ERRORS: {m} ===")
        print(xc.top_errors(r, m, 5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
