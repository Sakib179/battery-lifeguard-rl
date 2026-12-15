"""Publication-grade figure generator for LifeGuard-RL XJTU Deep RUL Prognostics (Notebook 26).

Generates all five synchronized benchmark figures in
``reports/lifeguard_xjtu_rul_deep_prognostics_results/``:
  1. ``01_cohort_degradation_regimes.png``
  2. ``02_electrochemical_precursors.png``
  3. ``03_early_rul_benchmark.png``
  4. ``04_rolling_prognostics_and_trajectories.png``
  5. ``05_multiprotocol_generalization.png``

Primary backend uses ``matplotlib`` (when executed under the user's ``python-work`` kernel).
When ``matplotlib`` is absent, a 2x-supersampled Pillow (PIL) vector/chart renderer produces
the exact same five high-resolution figures so standalone and headless runs remain fully visual.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

BATCH_ORDER = ("2C", "3C", "R2.5", "R3", "RW")
BATCH_COLORS = {
    "2C": "#0e9f8a",
    "3C": "#6d4aff",
    "R2.5": "#e07a22",
    "R3": "#1d70b8",
    "RW": "#c83e7c",
}
MODEL_COLORS = {
    "Protocol Median": "#8c99a6",
    "Notebook 11": "#e07a22",
    "PIDegradationNet (DL)": "#6d4aff",
    "StateAwareGP": "#1d70b8",
    "Hybrid PI-Transformer": "#0e9f8a",
}


def pearson_r(xs: list[float], ys: list[float]) -> float:
    """Compute Pearson correlation coefficient between two equal-length series."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx < 1e-18 or vy < 1e-18:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


_pearson = pearson_r


def _median_sorted(vals: list[int] | list[float]) -> float:
    """Exact median of a non-empty ascending-sorted sequence."""
    m = len(vals)
    return float(vals[m // 2]) if (m % 2 == 1) else 0.5 * (vals[m // 2 - 1] + vals[m // 2])


# Non-overlapping annotation offsets for the 15 3C cells in Figure 2 Panel A
_PANEL_A_OFFSETS_MPL: dict[str, tuple[int, int]] = {
    "1": (-11, 2),
    "2": (-10, -10),
    "3": (6, -2),
    "4": (6, 0),
    "5": (-2, 8),
    "6": (-11, 6),
    "7": (-2, 7),
    "10": (-16, -4),
    "15": (6, 4),
}
_PANEL_A_OFFSETS_PIL: dict[str, tuple[int, int]] = {
    "1": (-16, -2),
    "2": (-14, 11),
    "3": (9, 2),
    "4": (9, 0),
    "5": (-2, -13),
    "6": (-12, -11),
    "7": (-3, -12),
    "10": (-22, 4),
    "15": (9, -5),
}


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _hex_to_rgba(hx: str, alpha: int = 255) -> tuple[int, int, int, int]:
    r, g, b = _hex_to_rgb(hx)
    return (r, g, b, alpha)


# ---------------------------------------------------------------------------
# Backend A: Matplotlib (used automatically in ``python-work`` .venv)
# ---------------------------------------------------------------------------

def _generate_with_matplotlib(results: dict[str, object], out_dir: Path) -> list[Path]:
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    })

    cells: dict = results["cells"]  # type: ignore[assignment]
    early_preds: list[dict] = results["loco_early_predictions"]  # type: ignore[assignment]
    early_metrics: list[dict] = results["loco_early_metrics"]  # type: ignore[assignment]
    roll_preds: list[dict] = results["rolling_predictions"]  # type: ignore[assignment]
    roll_metrics: list[dict] = results["rolling_metrics"]  # type: ignore[assignment]
    cens_rows: list[dict] = results["censored_audit"]  # type: ignore[assignment]
    mp_preds: list[dict] = results["multiprotocol_predictions"]  # type: ignore[assignment]
    mp_metrics: list[dict] = results["multiprotocol_metrics"]  # type: ignore[assignment]

    saved: list[Path] = []

    # --- Figure 1: 47-Battery Cohort Degradation Regimes ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    seen_b = set()
    for cid, c in cells.items():
        b = c["batch"]
        sohs = c["soh_series"]
        xs = sorted(sohs)
        ys = [sohs[x] for x in xs]
        if c["status"] != "observed":
            ax1.plot(xs, ys, color="#d62828", lw=2.2, ls="--", label="2C-4 (right-censored @395)", zorder=5)
        else:
            lbl = f"{b}" if b not in seen_b else None
            seen_b.add(b)
            ax1.plot(xs, ys, color=BATCH_COLORS[b], lw=1.25, alpha=0.80, label=lbl)
    ax1.axhline(80.0, color="#222222", lw=1.3, ls=":", label="80% SOH EOL Threshold")
    ax1.set_title("A. Reference SOH Trajectories Across 47 XJTU Cells")
    ax1.set_xlabel("Cycle Number")
    ax1.set_ylabel("Reference SOH (%)")
    ax1.set_ylim(78.0, 102.5)
    ax1.legend(loc="lower right", ncol=2, fontsize=8.5)

    for idx, b in enumerate(BATCH_ORDER):
        eols = sorted(int(c["eol"]) for c in cells.values() if c["batch"] == b and c["status"] == "observed")
        col = BATCH_COLORS[b]
        ax2.plot([min(eols), max(eols)], [idx, idx], color=col, lw=4.0, alpha=0.35)
        ax2.scatter(eols, [idx] * len(eols), color=col, s=46, zorder=4, edgecolors="white", lw=0.7)
        med = _median_sorted(eols)
        ax2.scatter([med], [idx], color="#111111", marker="D", s=34, zorder=5)
        ax2.text(max(eols) + 14, idx, f"{min(eols)}–{max(eols)} (n={len(eols)})", va="center", fontsize=8.5)
    ax2.set_yticks(range(len(BATCH_ORDER)))
    ax2.set_yticklabels(BATCH_ORDER)
    ax2.set_xlim(90, 990)
    ax2.set_title("B. Observed EOL Dynamic Range (130–793 Cycles)")
    ax2.set_xlabel("Observed End-of-Life (Cycles)")
    fig.suptitle("LifeGuard-RL XJTU Cohort: Multi-Protocol Degradation Regimes (47 Cells)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p1 = out_dir / "01_cohort_degradation_regimes.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # --- Figure 2: Causal Electrochemical Precursors ---
    try:
        from . import xjtu_rul_prognostics as xp
    except ImportError:
        import xjtu_rul_prognostics as xp

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    c3 = [c for c in cells.values() if c["batch"] == "3C" and c["status"] == "observed"]
    x_t05 = [xp.extract_early_features(c, 50, True)["t_cv_05_d"] for c in c3]
    y_3c = [float(c["eol"]) for c in c3]
    r_t05 = _pearson(x_t05, y_3c)
    axes[0, 0].scatter(x_t05, y_3c, color=BATCH_COLORS["3C"], s=58, edgecolors="white", lw=0.8)
    for c, xv, yv in zip(c3, x_t05, y_3c):
        tag = c["cell_id"].rsplit("-", 1)[1]
        ox, oy = _PANEL_A_OFFSETS_MPL.get(tag, (6, 0))
        axes[0, 0].annotate(tag, (xv, yv), xytext=(ox, oy), textcoords="offset points", fontsize=8, va="center")
    axes[0, 0].set_title(f"A. 3C CV Taper Drift at Cycle 50 (r = {r_t05:+.3f})")
    axes[0, 0].set_xlabel("Delta t_CV(->0.50A) vs Early Formation (s)")
    axes[0, 0].set_ylabel("Observed EOL (Cycles)")

    c_rw = [c for c in cells.values() if c["batch"] == "RW" and c["status"] == "observed"]
    x_r360_3c = [xp.extract_early_features(c, 50, True)["i_cv_360_60_r"] for c in c3]
    x_r360_rw = [xp.extract_early_features(c, 50, True)["i_cv_360_60_r"] for c in c_rw]
    y_rw = [float(c["eol"]) for c in c_rw]
    axes[0, 1].scatter(x_r360_3c, y_3c, color=BATCH_COLORS["3C"], s=55, label=f"3C (r={pearson_r(x_r360_3c, y_3c):+.3f})", edgecolors="white")
    axes[0, 1].scatter(x_r360_rw, y_rw, color=BATCH_COLORS["RW"], s=55, marker="s", label=f"RW (r={pearson_r(x_r360_rw, y_rw):+.3f})", edgecolors="white")
    axes[0, 1].set_title("B. Mid-CV Intercalation Ratio I_CV(360s)/I_CV(60s) @ c50")
    axes[0, 1].set_xlabel("Dimensionless CV Retention Ratio")
    axes[0, 1].set_ylabel("Observed EOL (Cycles)")
    axes[0, 1].legend(loc="lower right")

    c_r25 = [c for c in cells.values() if c["batch"] == "R2.5" and c["status"] == "observed"]
    c_r3 = [c for c in cells.values() if c["batch"] == "R3" and c["status"] == "observed"]
    x_dq_r25 = [xp.extract_early_features(c, 100, True)["dq_32_34_r"] for c in c_r25]
    y_r25 = [float(c["eol"]) for c in c_r25]
    x_dq_r3 = [xp.extract_early_features(c, 100, True)["dq_32_34_r"] for c in c_r3]
    y_r3 = [float(c["eol"]) for c in c_r3]
    axes[1, 0].scatter(x_dq_r25, y_r25, color=BATCH_COLORS["R2.5"], s=58, label=f"R2.5 (r={pearson_r(x_dq_r25, y_r25):+.3f})", edgecolors="white")
    axes[1, 0].scatter(x_dq_r3, y_r3, color=BATCH_COLORS["R3"], s=58, marker="^", label=f"R3 (r={pearson_r(x_dq_r3, y_r3):+.3f})", edgecolors="white")
    axes[1, 0].set_title("C. Low-Voltage Discharge Tail [3.20–3.40V] @ c100")
    axes[1, 0].set_xlabel("Reference Discharge Capacity in 3.20–3.40V Tail (Ah)")
    axes[1, 0].set_ylabel("Observed EOL (Cycles)")
    axes[1, 0].legend(loc="upper left")

    feat_labels = [
        ("t_cv_05_d", "CV Decay Shift (3C)", c3, 50),
        ("i_cv_360_60_r", "CV Ratio 360/60 (3C)", c3, 50),
        ("i_cv_360_60_r", "CV Ratio 360/60 (RW)", c_rw, 50),
        ("v_rel_fp_dm", "OCV Rebound (3C)", c3, 50),
        ("dq_32_34_r", "Low-V Tail (R3)", c_r3, 100),
        ("dq_32_34_r", "Low-V Tail (R2.5)", c_r25, 50),
        ("ir_s_e", "Ohmic IR (R2.5)", c_r25, 50),
        ("cv_dt_d_re", "CV Shift (2C)", [c for c in cells.values() if c["batch"] == "2C" and c["status"] == "observed"], 50),
    ]
    bar_names, bar_vals, bar_signed, bar_cols = [], [], [], []
    for fk, lbl, grp, tc in feat_labels:
        xs = [xp.extract_early_features(c, tc, True)[fk] for c in grp]
        ys = [float(c["eol"]) for c in grp]
        rv = pearson_r(xs, ys)
        bar_names.append(lbl)
        bar_vals.append(abs(rv))
        bar_signed.append(rv)
        bar_cols.append("#0e9f8a" if rv >= 0 else "#6d4aff")
    y_pos = list(range(len(bar_names)))
    axes[1, 1].barh(y_pos, bar_vals, color=bar_cols, alpha=0.88)
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(bar_names, fontsize=8.5)
    axes[1, 1].set_xlim(0, 1.15)
    axes[1, 1].set_title("D. Strictly Causal |r| (Teal: r > 0, Violet: r < 0)")
    axes[1, 1].set_xlabel("Absolute Pearson |r| with Observed EOL")
    for idx, (v, rv) in enumerate(zip(bar_vals, bar_signed)):
        axes[1, 1].text(v + 0.015, idx, f"{rv:+.3f}", va="center", fontsize=8.5)
    fig.suptitle("First-Principles Causal Electrochemical Precursors (Future-Corruption Verified)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p2 = out_dir / "02_electrochemical_precursors.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # --- Figure 3: Benchmark 1A & 1B Early RUL ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    models_1b = ("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")
    x_idx = [0, 1]
    w = 0.19
    for mi, m in enumerate(models_1b):
        vals = [
            next(r["MAE"] for r in early_metrics if r["Protocol"] == "current_charge" and r["Cycle"] == cyc and r["Cohort"] == "All" and r["Model"] == m)
            for cyc in (50, 100)
        ]
        maxs = [
            next(r["Max Error"] for r in early_metrics if r["Protocol"] == "current_charge" and r["Cycle"] == cyc and r["Cohort"] == "All" and r["Model"] == m)
            for cyc in (50, 100)
        ]
        offs = [xi + (mi - 1.5) * w for xi in x_idx]
        ax1.bar(offs, vals, width=w * 0.92, color=MODEL_COLORS[m], label=m)
        for ox, vv, mv in zip(offs, vals, maxs):
            ax1.text(ox, vv + 0.8, f"{vv:.1f}\n(M:{mv:.0f})", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(["Cycle 50 (22 Cells)", "Cycle 100 (22 Cells)"])
    ax1.set_ylabel("Held-Out RUL MAE (Cycles)")
    ax1.set_ylim(0, 58)
    ax1.set_title("A. Benchmark 1B (22-Cell 5-Fold, current_charge)")
    ax1.legend(ncol=2, fontsize=8.0, loc="upper center")

    c100_rows = [r for r in early_preds if r["protocol"] == "current_charge" and r["cycle"] == 100]
    seen_c100 = set()
    for r in c100_rows:
        obs_eol = float(r["observed_eol_cycle"])
        pred_eol = 100.0 + float(r["Hybrid PI-Transformer"])
        lo = 100.0 + float(r["lower_90"])
        hi = 100.0 + float(r["upper_90"])
        b = r["batch"]
        col = BATCH_COLORS[b]
        lbl = f"{b} held-out" if b not in seen_c100 else None
        seen_c100.add(b)
        ax2.errorbar([obs_eol], [pred_eol], yerr=[[max(0.0, pred_eol - lo)], [max(0.0, hi - pred_eol)]],
                     fmt="o", color=col, ecolor=col, alpha=0.82, capsize=3, ms=6, label=lbl)
    ax2.plot([110, 440], [110, 440], "k--", lw=1.2, label="1:1 Parity")
    m100_h = next(r for r in early_metrics if r["Protocol"] == "current_charge" and r["Cycle"] == 100 and r["Cohort"] == "All" and r["Model"] == "Hybrid PI-Transformer")
    ax2.set_title(f"B. Cycle-100 Parity (MAE={m100_h['MAE']:.2f}, Max={m100_h['Max Error']:.1f}, Cov={m100_h['90% Cov (%)']:.1f}%)")
    ax2.set_xlabel("Observed EOL (Cycles)")
    ax2.set_ylabel("Hybrid Predicted EOL ± 90% Conformal CI")
    ax2.set_xlim(110, 440)
    ax2.set_ylim(110, 440)
    ax2.legend(loc="upper left")
    fig.suptitle("Benchmark 1: Early-Life RUL Prognostics (Strict Out-of-Fold Evaluation)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p3 = out_dir / "03_early_rul_benchmark.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # --- Figure 4: Benchmark 2 Rolling Prognostics & Censored 2C-4 ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    stages = [r for r in roll_metrics if r["Cohort"] == "All"]
    st_labels = [r["Lifecycle Stage"].split(" (")[0] for r in stages]
    x_st = list(range(len(stages)))
    w = 0.20
    for mi, (mcol, mname) in enumerate((
        ("Notebook 11 MAE", "Notebook 11"),
        ("PIDegradationNet (DL) MAE", "PIDegradationNet (DL)"),
        ("StateAwareGP MAE", "StateAwareGP"),
        ("Hybrid PI-Transformer MAE", "Hybrid PI-Transformer"),
    )):
        vals = [float(r[mcol]) for r in stages]
        offs = [xi + (mi - 1.5) * w for xi in x_st]
        axes[0, 0].bar(offs, vals, width=w * 0.92, color=MODEL_COLORS[mname], label=mname)
        if mi in (0, 3):
            for ox, vv in zip(offs, vals):
                axes[0, 0].text(ox, vv + 0.25, f"{vv:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[0, 0].set_xticks(x_st)
    axes[0, 0].set_xticklabels(st_labels, fontsize=8.5)
    axes[0, 0].set_ylabel("Cell-Balanced MAE (Cycles)")
    axes[0, 0].set_ylim(0, 16.0)
    axes[0, 0].set_title("A. Rolling LOCO Stage MAE vs Notebook 11 (n=546)")
    axes[0, 0].legend(fontsize=8.0, loc="upper right")

    for ax, cid_show, title_prefix in (
        (axes[0, 1], "XJTU_3C_battery-9", "B. Hard Tail Cell: XJTU_3C_battery-9 (EOL 286)"),
        (axes[1, 0], "XJTU_3C_battery-12", "C. Fast-Aging Cell: XJTU_3C_battery-12 (EOL 211)"),
    ):
        tr = sorted((r for r in roll_preds if r["cell_id"] == cid_show), key=lambda r: int(r["cycle"]))
        cs = [int(r["cycle"]) for r in tr]
        obs = [float(r["observed_rul_cycles"]) for r in tr]
        hyb = [float(r["Hybrid PI-Transformer"]) for r in tr]
        dl = [float(r["PIDegradationNet (DL)"]) for r in tr]
        nb = [float(r["Notebook 11"]) for r in tr]
        lo = [float(r["lower_90"]) for r in tr]
        hi = [float(r["upper_90"]) for r in tr]
        ax.fill_between(cs, lo, hi, color=MODEL_COLORS["Hybrid PI-Transformer"], alpha=0.16, label="Hybrid 90% CI")
        ax.plot(cs, obs, color="#111111", lw=2.0, label="Observed RUL")
        ax.plot(cs, hyb, color=MODEL_COLORS["Hybrid PI-Transformer"], lw=2.0, label="Hybrid PI-Transformer")
        ax.plot(cs, dl, color=MODEL_COLORS["PIDegradationNet (DL)"], lw=1.4, ls="--", label="Pure-Neural DL")
        ax.plot(cs, nb, color=MODEL_COLORS["Notebook 11"], lw=1.5, ls=":", label="Notebook 11")
        ax.set_title(title_prefix)
        ax.set_xlabel("Issue Cycle")
        ax.set_ylabel("Remaining Useful Life (Cycles)")
        ax.legend(fontsize=7.8, loc="upper right")

    c_cs = [int(r["cycle"]) for r in cens_rows]
    c_hyb = [float(r["Hybrid_pred_eol"]) for r in cens_rows]
    c_dl = [float(r["DL_pred_eol"]) for r in cens_rows]
    c_lo = [float(r["Hybrid_eol_lo"]) for r in cens_rows]
    c_hi = [float(r["Hybrid_eol_hi"]) for r in cens_rows]
    axes[1, 1].fill_between(c_cs, c_lo, c_hi, color=MODEL_COLORS["Hybrid PI-Transformer"], alpha=0.18, label="Hybrid 90% EOL CI")
    axes[1, 1].plot(c_cs, c_hyb, color=MODEL_COLORS["Hybrid PI-Transformer"], lw=2.1, label="Hybrid Predicted EOL")
    axes[1, 1].plot(c_cs, c_dl, color=MODEL_COLORS["PIDegradationNet (DL)"], lw=1.5, ls="--", label="Pure-Neural DL EOL")
    axes[1, 1].axhline(395.0, color="#d62828", lw=1.8, ls=":", label="Last Observed Cycle (395, SOH=80.05%)")
    axes[1, 1].set_ylim(365, 435)
    axes[1, 1].set_title(f"D. Fold-5 Right-Censored Audit: 2C-4 (c390 EOL={c_hyb[-1]:.1f} > 395)")
    axes[1, 1].set_xlabel("Issue Cycle")
    axes[1, 1].set_ylabel("Predicted EOL Cycle")
    axes[1, 1].legend(fontsize=7.8, loc="lower right")
    fig.suptitle("Benchmark 2: Full-Lifecycle Rolling Prognostics & Right-Censored Survival", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p4 = out_dir / "04_rolling_prognostics_and_trajectories.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # --- Figure 5: Benchmark 3 Multi-Protocol Generalization ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    for b in BATCH_ORDER:
        sub = [r for r in mp_preds if r["batch"] == b]
        xs = [float(r["observed_eol_cycle"]) for r in sub]
        ys = [float(r["cycle"]) + float(r["Hybrid PI-Transformer"]) for r in sub]
        ax1.scatter(xs, ys, color=BATCH_COLORS[b], s=36, alpha=0.84, label=b, edgecolors="white", lw=0.5)
    ax1.plot([100, 820], [100, 820], "k--", lw=1.2, label="1:1 Parity")
    ax1.fill_between([100, 820], [90, 738], [110, 902], color="#888888", alpha=0.10, label="±10% EOL Band")
    mp_all_h = next(r for r in mp_metrics if r["Protocol"] == "All" and r["Model"] == "Hybrid PI-Transformer")
    ax1.set_title(f"A. 46-Cell Parity (MAE={mp_all_h['MAE']:.2f}, Max={mp_all_h['Max Error']:.1f}, Cov={mp_all_h['90% Cov (%)']:.1f}%)")
    ax1.set_xlabel("Observed EOL (Cycles)")
    ax1.set_ylabel("Hybrid Predicted EOL (Cycles)")
    ax1.set_xlim(100, 830)
    ax1.set_ylim(100, 830)
    ax1.legend(ncol=2, fontsize=8.0, loc="upper left")

    protos = (*BATCH_ORDER, "All")
    px = list(range(len(protos)))
    w = 0.21
    for mi, m in enumerate(("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")):
        vals = [next(float(r["MAE"]) for r in mp_metrics if r["Protocol"] == p and r["Model"] == m) for p in protos]
        offs = [xi + (mi - 1.5) * w for xi in px]
        ax2.bar(offs, vals, width=w * 0.92, color=MODEL_COLORS[m], label=m)
        if mi == 3:
            for ox, vv in zip(offs, vals):
                ax2.text(ox, vv + 1.0, f"{vv:.1f}", ha="center", va="bottom", fontsize=7.8, color="#0f766e", fontweight="bold")
    ax2.set_xticks(px)
    ax2.set_xticklabels(protos)
    ax2.set_ylabel("5-Fold Held-Out MAE (Cycles)")
    ax2.set_ylim(0, 82)
    ax2.set_title("B. Per-Protocol MAE Across 136 Checkpoints")
    ax2.legend(ncol=2, fontsize=8.0, loc="upper right")
    fig.suptitle("Benchmark 3: Multi-Protocol Generalization Across 46 Verified XJTU Cells", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p5 = out_dir / "05_multiprotocol_generalization.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)
    return saved


# ---------------------------------------------------------------------------
# Backend B: High-DPI Supersampled PIL Renderer (Zero-Matplotlib Fallback)
# ---------------------------------------------------------------------------

class _PilCanvas:
    """2x-supersampled crisp publication chart canvas backed by Pillow (PIL)."""

    def __init__(self, width: int = 1440, height: int = 760, scale: int = 2):
        from PIL import Image, ImageDraw, ImageFont

        self.W = width * scale
        self.H = height * scale
        self.out_w = width
        self.out_h = height
        self.s = scale
        self.img = Image.new("RGBA", (self.W, self.H), (252, 253, 255, 255))
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self._Image = Image
        self._ImageDraw = ImageDraw
        self._ImageFont = ImageFont
        self._fonts: dict[tuple[bool, int], object] = {}

    def font(self, size: int, bold: bool = False):
        key = (bold, size)
        if key not in self._fonts:
            px = int(round(size * self.s))
            candidates = (
                [
                    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                    "/System/Library/Fonts/HelveticaNeue.ttc",
                    "/System/Library/Fonts/Helvetica.ttc",
                ]
                if bold
                else [
                    "/System/Library/Fonts/Supplemental/Arial.ttf",
                    "/System/Library/Fonts/HelveticaNeue.ttc",
                    "/System/Library/Fonts/Helvetica.ttc",
                ]
            )
            loaded = None
            for fp in candidates:
                if Path(fp).is_file():
                    try:
                        loaded = self._ImageFont.truetype(fp, px)
                        break
                    except Exception:
                        continue
            self._fonts[key] = loaded or self._ImageFont.load_default()
        return self._fonts[key]

    def text(self, x: float, y: float, s: str, size: int = 13, bold: bool = False, color: str = "#1a2433", anchor: str = "la") -> None:
        self.draw.text((x * self.s, y * self.s), s, fill=_hex_to_rgba(color), font=self.font(size, bold), anchor=anchor)

    def line(self, pts: list[tuple[float, float]], color: str, width: float = 2.0, alpha: int = 255, dashed: bool = False) -> None:
        if len(pts) < 2:
            return
        rgba = _hex_to_rgba(color, alpha)
        w = max(1, int(round(width * self.s)))
        if not dashed:
            spts = [(x * self.s, y * self.s) for x, y in pts]
            self.draw.line(spts, fill=rgba, width=w, joint="curve")
            return
        dash_len = 8.0 * self.s
        gap_len = 5.0 * self.s
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            ax, ay, bx, by = x0 * self.s, y0 * self.s, x1 * self.s, y1 * self.s
            dist = math.hypot(bx - ax, by - ay)
            if dist < 1e-6:
                continue
            ux, uy = (bx - ax) / dist, (by - ay) / dist
            pos = 0.0
            while pos < dist:
                end = min(dist, pos + dash_len)
                self.draw.line([(ax + ux * pos, ay + uy * pos), (ax + ux * end, ay + uy * end)], fill=rgba, width=w)
                pos += dash_len + gap_len

    def polygon(self, pts: list[tuple[float, float]], color: str, alpha: int = 45) -> None:
        if len(pts) < 3:
            return
        spts = [(x * self.s, y * self.s) for x, y in pts]
        overlay = self._Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        odraw = self._ImageDraw.Draw(overlay, "RGBA")
        odraw.polygon(spts, fill=_hex_to_rgba(color, alpha))
        self.img.alpha_composite(overlay)
        self.draw = self._ImageDraw.Draw(self.img, "RGBA")

    def rect(self, x0: float, y0: float, x1: float, y1: float, fill: str | None = None, outline: str | None = None, alpha: int = 255, width: float = 1.0) -> None:
        box = [min(x0, x1) * self.s, min(y0, y1) * self.s, max(x0, x1) * self.s, max(y0, y1) * self.s]
        w = max(1, int(round(width * self.s)))
        if fill and alpha < 255:
            overlay = self._Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
            odraw = self._ImageDraw.Draw(overlay, "RGBA")
            odraw.rectangle(box, fill=_hex_to_rgba(fill, alpha), outline=_hex_to_rgba(outline, 255) if outline else None, width=w)
            self.img.alpha_composite(overlay)
            self.draw = self._ImageDraw.Draw(self.img, "RGBA")
            return
        self.draw.rectangle(
            box,
            fill=_hex_to_rgba(fill, alpha) if fill else None,
            outline=_hex_to_rgba(outline, 255) if outline else None,
            width=w,
        )

    def circle(self, x: float, y: float, r: float, fill: str, outline: str = "#ffffff", alpha: int = 235, width: float = 1.0) -> None:
        cx, cy, sr = x * self.s, y * self.s, r * self.s
        self.draw.ellipse(
            [cx - sr, cy - sr, cx + sr, cy + sr],
            fill=_hex_to_rgba(fill, alpha),
            outline=_hex_to_rgba(outline, 255) if outline else None,
            width=max(1, int(round(width * self.s))),
        )

    def save(self, path: Path) -> None:
        rgb = self.img.convert("RGB").resize((self.out_w, self.out_h), self._Image.Resampling.LANCZOS)
        rgb.save(path, format="PNG", optimize=True)


class _PlotBox:
    """Coordinate-mapped subplot panel inside a ``_PilCanvas``."""

    def __init__(
        self,
        cv: _PilCanvas,
        box: tuple[float, float, float, float],
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        title: str,
        xlabel: str = "",
        ylabel: str = "",
        xticks: list[tuple[float, str]] | None = None,
        yticks: list[tuple[float, str]] | None = None,
    ):
        self.cv = cv
        self.x0, self.y0, self.x1, self.y1 = box
        self.xmin, self.xmax = xlim
        self.ymin, self.ymax = ylim
        self.xspan = max(1e-9, self.xmax - self.xmin)
        self.yspan = max(1e-9, self.ymax - self.ymin)

        # Panel background + border
        cv.rect(self.x0, self.y0, self.x1, self.y1, fill="#ffffff", outline="#d4dce6", width=1.2)
        cv.text((self.x0 + self.x1) / 2, self.y0 - 16, title, size=14, bold=True, color="#162130", anchor="mb")

        # Grid & ticks
        if yticks is None:
            yticks = [(self.ymin + i * self.yspan / 4.0, f"{self.ymin + i * self.yspan / 4.0:.0f}") for i in range(5)]
        for yv, lbl in yticks:
            py = self.sy(yv)
            if self.y0 <= py <= self.y1:
                cv.line([(self.x0, py), (self.x1, py)], "#e2e8f0", width=1.0, dashed=True)
                cv.text(self.x0 - 8, py, lbl, size=11, color="#475569", anchor="rm")

        if xticks is None:
            xticks = [(self.xmin + i * self.xspan / 5.0, f"{self.xmin + i * self.xspan / 5.0:.0f}") for i in range(6)]
        for xv, lbl in xticks:
            px = self.sx(xv)
            if self.x0 <= px <= self.x1:
                cv.line([(px, self.y0), (px, self.y1)], "#eef2f6", width=1.0, dashed=True)
                cv.text(px, self.y1 + 10, lbl, size=11, color="#475569", anchor="mt")

        # Axes spines (left + bottom)
        cv.line([(self.x0, self.y0), (self.x0, self.y1), (self.x1, self.y1)], "#64748b", width=1.4)

        if xlabel:
            cv.text((self.x0 + self.x1) / 2, self.y1 + 36, xlabel, size=12, bold=True, color="#334155", anchor="mt")
        if ylabel:
            # Render clean horizontal y-axis header just above left axis to avoid ugly rotated bitmap blur
            cv.text(self.x0, self.y0 - 3, ylabel, size=11, color="#475569", anchor="lb")

    def sx(self, x: float) -> float:
        return self.x0 + (x - self.xmin) / self.xspan * (self.x1 - self.x0)

    def sy(self, y: float) -> float:
        return self.y1 - (y - self.ymin) / self.yspan * (self.y1 - self.y0)

    def clip_pt(self, x: float, y: float) -> tuple[float, float]:
        cx = max(self.xmin, min(self.xmax, x))
        cy = max(self.ymin, min(self.ymax, y))
        return (self.sx(cx), self.sy(cy))

    def legend(self, items: list[tuple[str, str]], loc: str = "tr", cols: int = 1) -> None:
        pad = 9
        row_h = 19
        rows_n = math.ceil(len(items) / cols)
        col_w = 158 if cols > 1 else 210
        box_w = cols * col_w + 2 * pad
        box_h = rows_n * row_h + 2 * pad
        if loc == "tr":
            lx, ly = self.x1 - box_w - 10, self.y0 + 10
        elif loc == "tl":
            lx, ly = self.x0 + 10, self.y0 + 10
        elif loc == "br":
            lx, ly = self.x1 - box_w - 10, self.y1 - box_h - 10
        else:
            lx, ly = self.x0 + 10, self.y1 - box_h - 10
        self.cv.rect(lx, ly, lx + box_w, ly + box_h, fill="#ffffff", outline="#cbd5e1", alpha=238, width=1.0)
        for idx, (lbl, col) in enumerate(items):
            r = idx // cols
            c = idx % cols
            ix = lx + pad + c * col_w
            iy = ly + pad + r * row_h + row_h / 2
            self.cv.rect(ix, iy - 5, ix + 14, iy + 5, fill=col, outline=col, alpha=240)
            self.cv.text(ix + 20, iy, lbl, size=11, color="#1e293b", anchor="lm")


def _generate_with_pil(results: dict[str, object], out_dir: Path) -> list[Path]:
    try:
        from . import xjtu_rul_prognostics as xp
    except ImportError:
        import xjtu_rul_prognostics as xp

    cells: dict = results["cells"]  # type: ignore[assignment]
    early_preds: list[dict] = results["loco_early_predictions"]  # type: ignore[assignment]
    early_metrics: list[dict] = results["loco_early_metrics"]  # type: ignore[assignment]
    roll_preds: list[dict] = results["rolling_predictions"]  # type: ignore[assignment]
    roll_metrics: list[dict] = results["rolling_metrics"]  # type: ignore[assignment]
    cens_rows: list[dict] = results["censored_audit"]  # type: ignore[assignment]
    mp_preds: list[dict] = results["multiprotocol_predictions"]  # type: ignore[assignment]
    mp_metrics: list[dict] = results["multiprotocol_metrics"]  # type: ignore[assignment]

    saved: list[Path] = []

    # --- Figure 1: 47-Battery Cohort Degradation Regimes ---
    cv = _PilCanvas(1480, 660)
    cv.text(740, 26, "LifeGuard-RL XJTU Cohort: Multi-Protocol Degradation Regimes (47 Batteries)", size=18, bold=True, anchor="mt")
    cv.text(740, 50, "Reference SOH trajectories (left) and observed EOL lifetime dynamic range spanning 130–793 cycles (right)", size=12, color="#475569", anchor="mt")

    ax1 = _PlotBox(
        cv, (85, 118, 865, 580), (0, 820), (78.0, 102.5),
        "A. Reference SOH Trajectories Across 47 XJTU Cells",
        xlabel="Cycle Number", ylabel="SOH (%)",
        yticks=[(80, "80%"), (85, "85%"), (90, "90%"), (95, "95%"), (100, "100%")],
    )
    for cid, c in cells.items():
        b = c["batch"]
        sohs = c["soh_series"]
        xs = sorted(sohs)
        if not xs:
            continue
        pts = [ax1.clip_pt(x, sohs[x]) for x in xs]
        if c["status"] != "observed":
            cv.line(pts, "#d62828", width=2.6, dashed=True)
        else:
            cv.line(pts, BATCH_COLORS[b], width=1.6, alpha=190)
    cv.line([ax1.clip_pt(0, 80.0), ax1.clip_pt(820, 80.0)], "#111827", width=1.6, dashed=True)
    ax1.legend([(b, BATCH_COLORS[b]) for b in BATCH_ORDER] + [("2C-4 censored", "#d62828")], loc="br", cols=2)

    ax2 = _PlotBox(
        cv, (955, 118, 1430, 580), (80, 990), (-0.7, 4.7),
        "B. Observed EOL Range by Protocol",
        xlabel="Observed End-of-Life (Cycles)",
        yticks=[(i, b) for i, b in enumerate(BATCH_ORDER)],
        xticks=[(150, "150"), (300, "300"), (450, "450"), (600, "600"), (750, "750")],
    )
    for idx, b in enumerate(BATCH_ORDER):
        eols = sorted(int(c["eol"]) for c in cells.values() if c["batch"] == b and c["status"] == "observed")
        col = BATCH_COLORS[b]
        cv.line([ax2.clip_pt(min(eols), idx), ax2.clip_pt(max(eols), idx)], col, width=8.0, alpha=95)
        for ev in eols:
            px, py = ax2.clip_pt(ev, idx)
            cv.circle(px, py, 5.5, col, "#ffffff", alpha=240, width=1.2)
        med = _median_sorted(eols)
        mx, my = ax2.clip_pt(med, idx)
        cv.circle(mx, my, 4.0, "#111827", "#ffffff", alpha=255, width=1.0)
        tx, ty = ax2.clip_pt(max(eols), idx)
        cv.text(tx + 10, ty, f"{min(eols)}–{max(eols)} (n={len(eols)})", size=11, bold=True, color="#1e293b", anchor="lm")

    p1 = out_dir / "01_cohort_degradation_regimes.png"
    cv.save(p1)
    saved.append(p1)

    # --- Figure 2: First-Principles Causal Electrochemical Precursors ---
    cv = _PilCanvas(1480, 960)
    cv.text(740, 24, "First-Principles Causal Electrochemical Precursors (Future-Corruption Verified)", size=18, bold=True, anchor="mt")
    cv.text(740, 48, "Solid-phase CV taper kinetics, mid-CV intercalation retention, and low-voltage discharge sag across protocols", size=12, color="#475569", anchor="mt")

    c3 = [c for c in cells.values() if c["batch"] == "3C" and c["status"] == "observed"]
    c_rw = [c for c in cells.values() if c["batch"] == "RW" and c["status"] == "observed"]
    c_r25 = [c for c in cells.values() if c["batch"] == "R2.5" and c["status"] == "observed"]
    c_r3 = [c for c in cells.values() if c["batch"] == "R3" and c["status"] == "observed"]
    c2 = [c for c in cells.values() if c["batch"] == "2C" and c["status"] == "observed"]

    x_t05 = [xp.extract_early_features(c, 50, True)["t_cv_05_d"] for c in c3]
    y_3c = [float(c["eol"]) for c in c3]
    r_t05 = _pearson(x_t05, y_3c)
    ax = _PlotBox(
        cv, (90, 118, 695, 465), (-25, 270), (110, 345),
        f"A. 3C Solid-Phase CV Decay Shift @ Cycle 50 (r = {r_t05:+.3f})",
        xlabel="Delta t_CV(->0.50A) vs Early Formation (s)", ylabel="EOL (cycles)",
    )
    # Small vertical/horizontal offsets to keep clustered cell IDs crisp and non-overlapping
    for c, xv, yv in zip(c3, x_t05, y_3c):
        px, py = ax.clip_pt(xv, yv)
        cv.circle(px, py, 6.2, BATCH_COLORS["3C"], "#ffffff", width=1.4)
        tag = c["cell_id"].rsplit("-", 1)[1]
        dx, dy = _PANEL_A_OFFSETS_PIL.get(tag, (9, 0))
        cv.text(px + dx, py + dy, tag, size=10, bold=True, color="#334155", anchor="lm")

    x_r360_3c = [xp.extract_early_features(c, 50, True)["i_cv_360_60_r"] for c in c3]
    x_r360_rw = [xp.extract_early_features(c, 50, True)["i_cv_360_60_r"] for c in c_rw]
    y_rw = [float(c["eol"]) for c in c_rw]
    r1, r2 = pearson_r(x_r360_3c, y_3c), pearson_r(x_r360_rw, y_rw)
    ax = _PlotBox(
        cv, (815, 118, 1425, 465), (0.20, 0.27), (110, 355),
        "B. Mid-CV Intercalation Retention Ratio I_CV(360s)/I_CV(60s) @ c50",
        xlabel="Dimensionless CV Current Ratio", ylabel="EOL (cycles)",
        xticks=[(0.20 + 0.014 * i, f"{0.20 + 0.014 * i:.3f}") for i in range(6)],
    )
    for xv, yv in zip(x_r360_3c, y_3c):
        px, py = ax.clip_pt(xv, yv)
        cv.circle(px, py, 6.0, BATCH_COLORS["3C"], "#ffffff", width=1.3)
    for xv, yv in zip(x_r360_rw, y_rw):
        px, py = ax.clip_pt(xv, yv)
        cv.rect(px - 5.5, py - 5.5, px + 5.5, py + 5.5, fill=BATCH_COLORS["RW"], outline="#ffffff", width=1.3)
    ax.legend([(f"3C (r = {r1:+.3f})", BATCH_COLORS["3C"]), (f"RW (r = {r2:+.3f})", BATCH_COLORS["RW"])], loc="br")

    x_dq_r25 = [xp.extract_early_features(c, 100, True)["dq_32_34_r"] for c in c_r25]
    y_r25 = [float(c["eol"]) for c in c_r25]
    x_dq_r3 = [xp.extract_early_features(c, 100, True)["dq_32_34_r"] for c in c_r3]
    y_r3 = [float(c["eol"]) for c in c_r3]
    xmin_d = min(x_dq_r25 + x_dq_r3) * 0.90
    xmax_d = max(x_dq_r25 + x_dq_r3) * 1.08
    ax = _PlotBox(
        cv, (90, 560, 695, 895), (xmin_d, xmax_d), (500, 825),
        "C. Low-Voltage Discharge Tail [3.20–3.40V] @ Cycle 100",
        xlabel="Reference Discharge Tail Capacity (Ah)", ylabel="EOL (cycles)",
        xticks=[(xmin_d + i * (xmax_d - xmin_d) / 4.0, f"{xmin_d + i * (xmax_d - xmin_d) / 4.0:.3f}") for i in range(5)],
    )
    for xv, yv in zip(x_dq_r25, y_r25):
        px, py = ax.clip_pt(xv, yv)
        cv.circle(px, py, 6.2, BATCH_COLORS["R2.5"], "#ffffff", width=1.3)
    for xv, yv in zip(x_dq_r3, y_r3):
        px, py = ax.clip_pt(xv, yv)
        cv.rect(px - 5.5, py - 5.5, px + 5.5, py + 5.5, fill=BATCH_COLORS["R3"], outline="#ffffff", width=1.3)
    ax.legend([(f"R2.5 (r = {pearson_r(x_dq_r25, y_r25):+.3f})", BATCH_COLORS["R2.5"]), (f"R3 (r = {pearson_r(x_dq_r3, y_r3):+.3f})", BATCH_COLORS["R3"])], loc="tl")

    feat_specs = [
        ("t_cv_05_d", "CV Decay Shift (3C)", c3, 50),
        ("i_cv_360_60_r", "CV Ratio 360/60 (3C)", c3, 50),
        ("i_cv_360_60_r", "CV Ratio 360/60 (RW)", c_rw, 50),
        ("v_rel_fp_dm", "OCV Rebound (3C)", c3, 50),
        ("dq_32_34_r", "Low-V Tail (R3)", c_r3, 100),
        ("dq_32_34_r", "Low-V Tail (R2.5)", c_r25, 50),
        ("ir_s_e", "Ohmic IR (R2.5)", c_r25, 50),
        ("cv_dt_d_re", "CV Shift (2C)", c2, 50),
    ]
    n_bars = len(feat_specs)
    ax = _PlotBox(
        cv, (945, 560, 1425, 895), (0.0, 1.15), (-0.6, n_bars - 0.4),
        "D. Strictly Causal |r| (Teal: r > 0, Violet: r < 0)",
        xlabel="Absolute Pearson |r| with Observed EOL",
        xticks=[(0.0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.00")],
        yticks=[(i, feat_specs[i][1]) for i in range(n_bars)],
    )
    for i, (fk, _, grp, tc) in enumerate(feat_specs):
        rv = pearson_r([xp.extract_early_features(c, tc, True)[fk] for c in grp], [float(c["eol"]) for c in grp])
        av = abs(rv)
        col = "#0e9f8a" if rv >= 0 else "#6d4aff"
        px0, py_hi = ax.clip_pt(0.0, i + 0.32)
        px1, py_lo = ax.clip_pt(av, i - 0.32)
        cv.rect(px0, py_hi, px1, py_lo, fill=col, outline=col, alpha=225)
        cv.text(px1 + 7, (py_hi + py_lo) / 2, f"{rv:+.3f}", size=11, bold=True, color="#1e293b", anchor="lm")

    p2 = out_dir / "02_electrochemical_precursors.png"
    cv.save(p2)
    saved.append(p2)

    # --- Figure 3: Benchmark 1 Early RUL ---
    cv = _PilCanvas(1480, 680)
    cv.text(740, 24, "Benchmark 1: Early-Life RUL Prognostics (22-Cell Official 5-Fold Held-Out)", size=18, bold=True, anchor="mt")
    cv.text(740, 48, "Substantial reductions in both overall MAE and worst-case Max Error at Cycles 50 & 100 (current_charge)", size=12, color="#475569", anchor="mt")

    models_1b = ("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")
    ax1 = _PlotBox(
        cv, (90, 118, 725, 595), (-0.6, 1.6), (0, 54),
        "A. Benchmark 1B MAE & (Max Error) at c50 & c100",
        xlabel="Issue Checkpoint", ylabel="MAE (cycles)",
        xticks=[(0.0, "Cycle 50 (22 Cells)"), (1.0, "Cycle 100 (22 Cells)")],
        yticks=[(0, "0"), (10, "10"), (20, "20"), (30, "30"), (40, "40"), (50, "50")],
    )
    bar_w = 0.21
    for mi, m in enumerate(models_1b):
        for ci, cyc in enumerate((50, 100)):
            row = next(r for r in early_metrics if r["Protocol"] == "current_charge" and r["Cycle"] == cyc and r["Cohort"] == "All" and r["Model"] == m)
            val = float(row["MAE"])
            mv = float(row["Max Error"])
            cx = ci + (mi - 1.5) * bar_w
            x0, ytop = ax1.clip_pt(cx - bar_w * 0.44, val)
            x1, ybot = ax1.clip_pt(cx + bar_w * 0.44, 0.0)
            cv.rect(x0, ytop, x1, ybot, fill=MODEL_COLORS[m], outline="#ffffff", alpha=235, width=1.0)
            cv.text((x0 + x1) / 2, ytop - 16, f"{val:.1f}", size=10, bold=True, color="#1e293b", anchor="mb")
            cv.text((x0 + x1) / 2, ytop - 3, f"({mv:.0f})", size=9, color="#475569", anchor="mb")
    ax1.legend([(m, MODEL_COLORS[m]) for m in models_1b], loc="tr")

    m100_h = next(r for r in early_metrics if r["Protocol"] == "current_charge" and r["Cycle"] == 100 and r["Cohort"] == "All" and r["Model"] == "Hybrid PI-Transformer")
    ax2 = _PlotBox(
        cv, (825, 118, 1430, 595), (105, 445), (105, 445),
        f"B. Cycle-100 Parity (MAE={m100_h['MAE']:.2f}, Max={m100_h['Max Error']:.1f}, 90% Cov={m100_h['90% Cov (%)']:.1f}%)",
        xlabel="Observed EOL (Cycles)", ylabel="Predicted EOL ± 90% CI",
        xticks=[(150, "150"), (200, "200"), (250, "250"), (300, "300"), (350, "350"), (400, "400")],
        yticks=[(150, "150"), (200, "200"), (250, "250"), (300, "300"), (350, "350"), (400, "400")],
    )
    cv.line([ax2.clip_pt(105, 105), ax2.clip_pt(445, 445)], "#334155", width=1.5, dashed=True)
    for r in early_preds:
        if r["protocol"] == "current_charge" and r["cycle"] == 100:
            ox = float(r["observed_eol_cycle"])
            py = 100.0 + float(r["Hybrid PI-Transformer"])
            lo = 100.0 + float(r["lower_90"])
            hi = 100.0 + float(r["upper_90"])
            col = BATCH_COLORS[r["batch"]]
            cv.line([ax2.clip_pt(ox, lo), ax2.clip_pt(ox, hi)], col, width=1.8, alpha=165)
            px, cy = ax2.clip_pt(ox, py)
            cv.circle(px, cy, 5.8, col, "#ffffff", width=1.2)
    ax2.legend([("2C held-out", BATCH_COLORS["2C"]), ("3C held-out", BATCH_COLORS["3C"]), ("1:1 parity", "#334155")], loc="tl")

    p3 = out_dir / "03_early_rul_benchmark.png"
    cv.save(p3)
    saved.append(p3)

    # --- Figure 4: Benchmark 2 Rolling Prognostics & Censored 2C-4 ---
    cv = _PilCanvas(1480, 960)
    cv.text(740, 24, "Benchmark 2: Full-Lifecycle Rolling Prognostics & Right-Censored Survival Audit", size=18, bold=True, anchor="mt")
    cv.text(740, 48, "546 matched rolling checkpoints vs Notebook 11 (zero GP cross-bleed in DL) + held-out Fold-5 survival audit on XJTU_2C_battery-4", size=12, color="#475569", anchor="mt")

    stages = [r for r in roll_metrics if r["Cohort"] == "All"]
    st_names = ["Overall", "Early\n50-90", "Mid-Life\n100-180", "Knee\n<=88%", "Final\n<=50"]
    ax = _PlotBox(
        cv, (90, 118, 705, 460), (-0.6, len(stages) - 0.4), (0, 15.5),
        "A. Cell-Balanced MAE by Lifecycle Stage (n=546)",
        xlabel="Lifecycle Stage", ylabel="MAE (cycles)",
        xticks=[(i, st_names[i].replace("\n", " ")) for i in range(len(stages))],
        yticks=[(0, "0"), (3, "3"), (6, "6"), (9, "9"), (12, "12"), (15, "15")],
    )
    bw = 0.20
    for mi, (mcol, mname) in enumerate((
        ("Notebook 11 MAE", "Notebook 11"),
        ("PIDegradationNet (DL) MAE", "PIDegradationNet (DL)"),
        ("StateAwareGP MAE", "StateAwareGP"),
        ("Hybrid PI-Transformer MAE", "Hybrid PI-Transformer"),
    )):
        for si, r in enumerate(stages):
            val = float(r[mcol])
            cx = si + (mi - 1.5) * bw
            x0, ytop = ax.clip_pt(cx - bw * 0.44, val)
            x1, ybot = ax.clip_pt(cx + bw * 0.44, 0.0)
            cv.rect(x0, ytop, x1, ybot, fill=MODEL_COLORS[mname], outline="#ffffff", alpha=235, width=0.8)
            if mi in (0, 3):
                cv.text((x0 + x1) / 2, ytop - 3, f"{val:.1f}", size=9, bold=True, color="#1e293b", anchor="mb")
    ax.legend([(m, MODEL_COLORS[m]) for m in ("Notebook 11", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")], loc="tr")

    for box_rect, cid_show, title_s in (
        ((815, 118, 1425, 460), "XJTU_3C_battery-9", "B. Hard Tail Cell: XJTU_3C_battery-9 (Observed EOL 286)"),
        ((90, 555, 705, 895), "XJTU_3C_battery-12", "C. Fast-Aging Cell: XJTU_3C_battery-12 (Observed EOL 211)"),
    ):
        tr = sorted((r for r in roll_preds if r["cell_id"] == cid_show), key=lambda r: int(r["cycle"]))
        cs = [int(r["cycle"]) for r in tr]
        obs = [float(r["observed_rul_cycles"]) for r in tr]
        hyb = [float(r["Hybrid PI-Transformer"]) for r in tr]
        dl = [float(r["PIDegradationNet (DL)"]) for r in tr]
        nb = [float(r["Notebook 11"]) for r in tr]
        lo = [float(r["lower_90"]) for r in tr]
        hi = [float(r["upper_90"]) for r in tr]
        ymx = math.ceil(max(hi + obs + nb) / 25.0) * 25.0 + 15.0
        ax = _PlotBox(
            cv, box_rect, (min(cs) - 5, max(cs) + 10), (0, ymx),
            title_s, xlabel="Issue Cycle", ylabel="RUL (cycles)",
        )
        poly_pts = [ax.clip_pt(c, h) for c, h in zip(cs, hi)] + [ax.clip_pt(c, l) for c, l in zip(reversed(cs), reversed(lo))]
        cv.polygon(poly_pts, MODEL_COLORS["Hybrid PI-Transformer"], alpha=45)
        cv.line([ax.clip_pt(c, v) for c, v in zip(cs, obs)], "#111827", width=2.4)
        cv.line([ax.clip_pt(c, v) for c, v in zip(cs, hyb)], MODEL_COLORS["Hybrid PI-Transformer"], width=2.3)
        cv.line([ax.clip_pt(c, v) for c, v in zip(cs, dl)], MODEL_COLORS["PIDegradationNet (DL)"], width=1.7, dashed=True)
        cv.line([ax.clip_pt(c, v) for c, v in zip(cs, nb)], MODEL_COLORS["Notebook 11"], width=1.8, dashed=True)
        ax.legend([
            ("Observed RUL", "#111827"),
            ("Hybrid PI-Transformer", MODEL_COLORS["Hybrid PI-Transformer"]),
            ("Pure-Neural DL", MODEL_COLORS["PIDegradationNet (DL)"]),
            ("Notebook 11", MODEL_COLORS["Notebook 11"]),
        ], loc="tr")

    c_cs = [int(r["cycle"]) for r in cens_rows]
    c_hyb = [float(r["Hybrid_pred_eol"]) for r in cens_rows]
    c_dl = [float(r["DL_pred_eol"]) for r in cens_rows]
    c_lo = [float(r["Hybrid_eol_lo"]) for r in cens_rows]
    c_hi = [float(r["Hybrid_eol_hi"]) for r in cens_rows]
    ax = _PlotBox(
        cv, (815, 555, 1425, 895), (45, 398), (365, 435),
        f"D. Fold-5 Right-Censored Audit: 2C-4 (c390 EOL={c_hyb[-1]:.1f} > 395)",
        xlabel="Issue Cycle", ylabel="Predicted EOL",
        yticks=[(370, "370"), (385, "385"), (395, "395"), (410, "410"), (425, "425")],
    )
    poly_pts = [ax.clip_pt(c, h) for c, h in zip(c_cs, c_hi)] + [ax.clip_pt(c, l) for c, l in zip(reversed(c_cs), reversed(c_lo))]
    cv.polygon(poly_pts, MODEL_COLORS["Hybrid PI-Transformer"], alpha=48)
    cv.line([ax.clip_pt(45, 395.0), ax.clip_pt(398, 395.0)], "#d62828", width=2.0, dashed=True)
    cv.line([ax.clip_pt(c, v) for c, v in zip(c_cs, c_hyb)], MODEL_COLORS["Hybrid PI-Transformer"], width=2.4)
    cv.line([ax.clip_pt(c, v) for c, v in zip(c_cs, c_dl)], MODEL_COLORS["PIDegradationNet (DL)"], width=1.8, dashed=True)
    ax.legend([
        ("Hybrid EOL + 90% CI", MODEL_COLORS["Hybrid PI-Transformer"]),
        ("Pure-Neural DL EOL", MODEL_COLORS["PIDegradationNet (DL)"]),
        ("Censoring Floor (395)", "#d62828"),
    ], loc="br")

    p4 = out_dir / "04_rolling_prognostics_and_trajectories.png"
    cv.save(p4)
    saved.append(p4)

    # --- Figure 5: Benchmark 3 Multi-Protocol Generalization ---
    cv = _PilCanvas(1480, 680)
    cv.text(740, 24, "Benchmark 3: Multi-Protocol Generalization Across 46 Verified XJTU Cells (136 Checkpoints)", size=18, bold=True, anchor="mt")
    cv.text(740, 48, "5-fold stratified whole-battery CV spanning 130–793 cycles (6x lifetime dynamic range across 5 operating protocols)", size=12, color="#475569", anchor="mt")

    mp_all_h = next(r for r in mp_metrics if r["Protocol"] == "All" and r["Model"] == "Hybrid PI-Transformer")
    ax1 = _PlotBox(
        cv, (90, 118, 720, 595), (100, 830), (100, 830),
        f"A. 46-Cell Parity (MAE={mp_all_h['MAE']:.2f}, Max={mp_all_h['Max Error']:.1f}, Cov={mp_all_h['90% Cov (%)']:.1f}%)",
        xlabel="Observed EOL (Cycles)", ylabel="Predicted EOL",
        xticks=[(150, "150"), (300, "300"), (450, "450"), (600, "600"), (750, "750")],
        yticks=[(150, "150"), (300, "300"), (450, "450"), (600, "600"), (750, "750")],
    )
    band_poly = [ax1.clip_pt(100, 110), ax1.clip_pt(830, 913), ax1.clip_pt(830, 747), ax1.clip_pt(100, 90)]
    cv.polygon(band_poly, "#64748b", alpha=28)
    cv.line([ax1.clip_pt(100, 100), ax1.clip_pt(830, 830)], "#334155", width=1.6, dashed=True)
    for b in BATCH_ORDER:
        for r in mp_preds:
            if r["batch"] == b:
                ox = float(r["observed_eol_cycle"])
                py = float(r["cycle"]) + float(r["Hybrid PI-Transformer"])
                px, cy = ax1.clip_pt(ox, py)
                cv.circle(px, cy, 4.8, BATCH_COLORS[b], "#ffffff", alpha=225, width=1.0)
    ax1.legend([(b, BATCH_COLORS[b]) for b in BATCH_ORDER] + [("±10% Band", "#94a3b8")], loc="tl", cols=2)

    protos = (*BATCH_ORDER, "All")
    ax2 = _PlotBox(
        cv, (820, 118, 1430, 595), (-0.6, len(protos) - 0.4), (0, 82),
        "B. Per-Protocol MAE Across 136 Checkpoints (c50/100/150)",
        xlabel="Operating Protocol", ylabel="MAE (cycles)",
        xticks=[(i, p) for i, p in enumerate(protos)],
        yticks=[(0, "0"), (20, "20"), (40, "40"), (60, "60"), (80, "80")],
    )
    bw = 0.21
    for mi, m in enumerate(("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")):
        for pi, p in enumerate(protos):
            val = next(float(r["MAE"]) for r in mp_metrics if r["Protocol"] == p and r["Model"] == m)
            cx = pi + (mi - 1.5) * bw
            x0, ytop = ax2.clip_pt(cx - bw * 0.44, val)
            x1, ybot = ax2.clip_pt(cx + bw * 0.44, 0.0)
            cv.rect(x0, ytop, x1, ybot, fill=MODEL_COLORS[m], outline="#ffffff", alpha=235, width=0.8)
            if mi == 3:
                cv.text((x0 + x1) / 2, ytop - 3, f"{val:.1f}", size=9, bold=True, color="#0f766e", anchor="mb")
    ax2.legend([(m, MODEL_COLORS[m]) for m in ("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer")], loc="tr", cols=2)

    p5 = out_dir / "05_multiprotocol_generalization.png"
    cv.save(p5)
    saved.append(p5)
    return saved


def generate_all_plots(results: dict[str, object], out_dir: Path) -> list[Path]:
    """Generate all 5 synchronized diagnostic & benchmark figures into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib  # noqa: F401
        return _generate_with_matplotlib(results, out_dir)
    except ImportError:
        return _generate_with_pil(results, out_dir)
