"""Strictly causal per-cycle feature table & sequence/patch builders for exp34 XJTU.

All features for a query at cycle t read ONLY completed cycles strictly < t.
This satisfies both 'completed_history' and 'current_charge' causality cutoffs
and allows exact prefix-truncation replay with cycle >= t deleted and truth masked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCHARGE_COLS = [f"dc{k}" for k in range(400, 279, -2)]

# Core cycle-level sensor channels (all strictly from completed cycles < t)
CYCLE_CHANNELS = (
    # Health & capacities
    "soh", "cc_ah", "cv_ah", "qc_tot", "qd_max", "q_cv_ratio", "balance",
    # signals30 charge/CV/rest curves
    "tcc", "tcv", "dur", "v0", "v_end", "v30", "v120", "v300",
    "i30", "i60", "i120", "i240", "i360", "i600",
    "rest1", "rest30", "rest120", "rest299",
    "q375", "q385", "q395", "q405", "q415",
    # signals30 discharge curve Q(V)
    "dc390", "dc370", "dc350", "dc340", "dc330", "dc320", "dc300", "dc280",
    "v_dc_mean",
    # temporal cell kinetic/impedance/relaxation channels
    "v_mean", "ir_s", "ir_e", "v_chg_start", "dt_cv_05_02", "t_cv_05",
    "dq_32_34", "v_relax_dis", "r4_slow", "ee",
    # Charge-side SOH proxy from signals30? No model outputs! Only raw physics.
)


def build_cycle_table(features: pd.DataFrame, cells: dict, cell_ids) -> dict[str, pd.DataFrame]:
    """Merge raw completed-cycle signals from signals30 and temporal cells.

    Returns dict[cid -> DataFrame indexed by cycle 1..N with CYCLE_CHANNELS].
    Strictly excludes any discharge-model predictions or EOL labels.
    """
    sig_cols = [
        "cell_id", "cycle", "observed_soh_pct",
        "tcc", "tcv", "dur", "v0", "v_end", "v30", "v120", "v300",
        "i30", "i60", "i120", "i240", "i360", "i600",
        "rest1", "rest30", "rest120", "rest299",
        "q375", "q385", "q395", "q405", "q415",
        *DISCHARGE_COLS,
    ]
    sub = features.loc[features.cell_id.isin(cell_ids), sig_cols].copy()
    tables = {}
    for cid, grp in sub.groupby("cell_id", sort=False):
        g = grp.sort_values("cycle").reset_index(drop=True)
        # Approximate mean discharge voltage (offset by 2.8 V, cancels in comparisons)
        dc_mat = g[DISCHARGE_COLS].to_numpy(dtype=float)
        area = (dc_mat[:, 1:] + dc_mat[:, :-1]).sum(axis=1) * 0.01
        v_dc_mean = area / np.maximum(dc_mat[:, -1], 1e-6)

        recs = cells[cid]["cycles"]
        cycs = g["cycle"].to_numpy(dtype=int)
        temp_keys = [
            "soh", "cc_ah", "cv_ah", "qc_tot", "qd_max", "q_cv_ratio",
            "v_mean", "ir_s", "ir_e", "v_chg_start", "dt_cv_05_02", "t_cv_05",
            "dq_32_34", "v_relax_dis", "r4_slow", "ee",
        ]
        tdata = {
            k: np.array([recs.get(int(c), {}).get(k, np.nan) for c in cycs], dtype=float)
            for k in temp_keys
        }
        # Strictly causal charge-discharge balance: qc_tot(c) - qd_max(c-1)
        qc = tdata["qc_tot"]
        qd = tdata["qd_max"]
        bal = np.full(len(cycs), np.nan, dtype=float)
        if len(cycs) > 1:
            # Verify consecutive cycle numbers or lookup c-1
            prev_qd = np.array([recs.get(int(c) - 1, {}).get("qd_max", np.nan) for c in cycs], dtype=float)
            bal = np.clip(qc - prev_qd, -0.005, 0.005) * 1000.0

        df = pd.DataFrame(index=cycs)
        df.index.name = "cycle"
        df["soh"] = g["observed_soh_pct"].to_numpy(dtype=float)
        for k in ("cc_ah", "cv_ah", "qc_tot", "qd_max", "q_cv_ratio"):
            df[k] = tdata[k]
        df["balance"] = bal
        for k in (
            "tcc", "tcv", "dur", "v0", "v_end", "v30", "v120", "v300",
            "i30", "i60", "i120", "i240", "i360", "i600",
            "rest1", "rest30", "rest120", "rest299",
            "q375", "q385", "q395", "q405", "q415",
            "dc390", "dc370", "dc350", "dc340", "dc330", "dc320", "dc300", "dc280",
        ):
            df[k] = g[k].to_numpy(dtype=float)
        df["v_dc_mean"] = v_dc_mean
        for k in (
            "v_mean", "ir_s", "ir_e", "v_chg_start", "dt_cv_05_02", "t_cv_05",
            "dq_32_34", "v_relax_dis", "r4_slow", "ee",
        ):
            df[k] = tdata[k]
        # Guarantee exact channel ordering
        tables[cid] = df[list(CYCLE_CHANNELS)]
    return tables


def _arr(df: pd.DataFrame, cols: list[str], start: int, end: int) -> np.ndarray:
    """Slice cycles in [start, end] inclusive (strictly causal when end <= t-1)."""
    idx = np.arange(start, end + 1)
    return df[cols].reindex(idx).to_numpy(dtype=float)


def _nanmed(a: np.ndarray, axis=0) -> np.ndarray:
    out = np.full(a.shape[1:] if axis == 0 else a.shape[0], np.nan, dtype=float)
    valid = np.isfinite(a)
    if axis == 0:
        for j in range(a.shape[1]):
            v = a[valid[:, j], j]
            if v.size:
                out[j] = np.median(v)
    return out


def _nanmean_1d(a: np.ndarray) -> float:
    v = a[np.isfinite(a)]
    return float(v.mean()) if v.size else np.nan


def _nanmed_1d(a: np.ndarray) -> float:
    v = a[np.isfinite(a)]
    return float(np.median(v)) if v.size else np.nan


def _window_med(mat: np.ndarray, cycles: np.ndarray, t: int, lag: int, width: int) -> np.ndarray:
    """Median of cycles [t - lag - width, t - lag - 1] strictly < t."""
    lo = t - lag - width
    hi = t - lag - 1
    mask = (cycles >= lo) & (cycles <= hi)
    if not mask.any():
        return np.full(mat.shape[1], np.nan, dtype=float)
    with np.errstate(all="ignore"):
        return np.nanmedian(mat[mask], axis=0)


def extract_patches(df: pd.DataFrame, t: int) -> np.ndarray:
    """10 multi-scale causal patches ending strictly at t-1.

    Patches 0..4: formation [1..9], [10..19], [20..29], [30..39], [40..49]
    Patches 5..9: recent [t-40..t-31], [t-30..t-21], [t-20..t-11], [t-10..t-5], [t-4..t-1]
    Appends (patch - patch[4]) and normalized patch end cycle.
    """
    if t < 50:
        raise ValueError(f"Need t >= 50, got {t}")
    cols = list(CYCLE_CHANNELS)
    # Only slice cycles < t so suffix is never touched
    hist = df.loc[df.index < t, cols]
    cycs = hist.index.to_numpy(dtype=int)
    vals = hist.to_numpy(dtype=float)

    bounds = [
        (1, 9), (10, 19), (20, 29), (30, 39), (40, 49),
        (t - 40, t - 31), (t - 30, t - 21), (t - 20, t - 11), (t - 10, t - 5), (t - 4, t - 1),
    ]
    rows = []
    ends = []
    for a, b in bounds:
        m = (cycs >= a) & (cycs <= b)
        if m.any():
            with np.errstate(all="ignore"):
                r = np.nanmedian(vals[m], axis=0)
        else:
            r = np.full(vals.shape[1], np.nan, dtype=float)
        rows.append(r)
        ends.append(b)
    x = np.stack(rows, axis=0)  # (10, C)
    delta = x - x[4:5]
    # Include cycle age normalized by 100 and (b - t)/40 relative offset
    end_arr = np.array(ends, dtype=float)
    age_feat = np.column_stack([end_arr / 100.0, (end_arr - t) / 40.0])
    return np.concatenate([x, delta, age_feat], axis=1)  # (10, 2*C + 2)


def extract_sequence(df: pd.DataFrame, t: int, seq_len: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly causal cycle sequence ending at t-1, left-padded to seq_len.

    Returns (seq [seq_len, C+2], mask [seq_len] bool where True=valid).
    Adds relative cycle (c - t)/100 and absolute cycle c/400 as extra channels.
    """
    hist = df.loc[df.index < t, list(CYCLE_CHANNELS)]
    cycs = hist.index.to_numpy(dtype=int)
    vals = hist.to_numpy(dtype=float)
    n_c = vals.shape[1]
    if len(cycs) > seq_len:
        cycs = cycs[-seq_len:]
        vals = vals[-seq_len:]
    L = len(cycs)
    out = np.full((seq_len, n_c + 2), np.nan, dtype=float)
    mask = np.zeros(seq_len, dtype=bool)
    if L > 0:
        out[seq_len - L :, :n_c] = vals
        out[seq_len - L :, n_c] = cycs / 400.0
        out[seq_len - L :, n_c + 1] = (cycs - t) / 100.0
        mask[seq_len - L :] = True
    return out, mask


def extract_formation_sig(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Early formation signature from cycles 1..49 ONLY (strictly < 50)."""
    early = df.loc[df.index <= 49]
    def med(col, a, b):
        s = early.loc[(early.index >= a) & (early.index <= b), col].to_numpy(dtype=float)
        return _nanmed_1d(s)
    def mean(col, a, b):
        s = early.loc[(early.index >= a) & (early.index <= b), col].to_numpy(dtype=float)
        return _nanmean_1d(s)

    # 3x15-cycle CV taper patches (cycles 5..49)
    cv_patches = np.array([
        [med("i120", a, b), med("i240", a, b), med("i360", a, b)]
        for a, b in ((5, 19), (20, 34), (35, 49))
    ], dtype=float)  # (3, 3)

    # Regime separator features (discharge voltage & dc340)
    v_dc_38_49 = med("v_dc_mean", 38, 49)
    v_mean_38_49 = med("v_mean", 38, 49)
    dc340_5_49 = med("dc340", 5, 49)

    # Compact electrochemical vector for cross-battery attention
    vec = np.array([
        mean("r4_slow", 1, 4),
        med("i60", 5, 49),
        med("i120", 5, 49),
        med("i240", 5, 49),
        med("i360", 5, 49),
        mean("i60", 35, 49),
        mean("i120", 35, 49),
        mean("i240", 35, 49),
        mean("i360", 30, 49),
        mean("i360", 5, 49),
        mean("dt_cv_05_02", 3, 30),
        med("cv_ah", 38, 49) - med("cv_ah", 5, 15),
        mean("balance", 10, 49),
        med("ir_s", 5, 49),
        med("tcv", 5, 49),
        med("soh", 38, 49) - med("soh", 5, 15),
        med("v_dc_mean", 38, 49),
        med("dc340", 5, 49),
    ], dtype=float)

    return dict(
        cv_patches=cv_patches,
        v_dc_38_49=v_dc_38_49,
        v_mean_38_49=v_mean_38_49,
        dc340_5_49=dc340_5_49,
        vec=vec,
        # 2C balance & cv_rise at 49
        cv_rise=med("cv_ah", 38, 49) - med("cv_ah", 5, 15),
    )


STATE_KEYS = (
    "soh", "gap", "cc_ah", "cv_ah", "dt_cv_05_02", "t_cv_05", "i60", "i120", "i240", "i360", "i600",
    "v_mean", "v_dc_mean", "ir_s", "v_chg_start", "q_cv_ratio", "dq_32_34",
    "fade7", "fade17", "fade33", "cc_fade", "cv_drift", "ir_drift",
    "age", "bal_cum", "cv_rise",
)


def extract_state_vector(df: pd.DataFrame, t: int) -> dict[str, float]:
    """Causal trajectory state summary at cycle t (strictly reading cycles < t)."""
    hist = df.loc[df.index < t]
    cycs = hist.index.to_numpy(dtype=int)
    keys = [
        "soh", "cc_ah", "cv_ah", "dt_cv_05_02", "t_cv_05", "i60", "i120", "i240", "i360", "i600",
        "v_mean", "v_dc_mean", "ir_s", "v_chg_start", "q_cv_ratio", "dq_32_34", "balance",
    ]
    mat = hist[keys].to_numpy(dtype=float)
    now = _window_med(mat, cycs, t, 0, 3)
    short = _window_med(mat, cycs, t, 6, 5)
    mid = _window_med(mat, cycs, t, 15, 7)
    long_ = _window_med(mat, cycs, t, 30, 9)

    kidx = {k: i for i, k in enumerate(keys)}
    # Last completed cycle SOH
    soh_prev = float(hist.loc[t - 1, "soh"]) if (t - 1) in hist.index else float(now[kidx["soh"]])
    gap = max(soh_prev - 80.0, 0.02)

    out = {}
    for k in ("soh", "cc_ah", "cv_ah", "dt_cv_05_02", "t_cv_05", "i60", "i120", "i240", "i360", "i600",
              "v_mean", "v_dc_mean", "ir_s", "v_chg_start", "q_cv_ratio", "dq_32_34"):
        out[k] = float(now[kidx[k]])
    out["gap"] = gap
    out["fade7"] = float(np.log(np.maximum((short[kidx["soh"]] - now[kidx["soh"]]) / 7.0, 0.025)))
    out["fade17"] = float(np.log(np.maximum((mid[kidx["soh"]] - now[kidx["soh"]]) / 17.0, 0.025)))
    out["fade33"] = float(np.log(np.maximum((long_[kidx["soh"]] - now[kidx["soh"]]) / 33.0, 0.025)))
    out["cc_fade"] = float(np.log(np.maximum((mid[kidx["cc_ah"]] - now[kidx["cc_ah"]]) / 17.0, 0.001)))
    out["cv_drift"] = float((now[kidx["dt_cv_05_02"]] - mid[kidx["dt_cv_05_02"]]) / 17.0)
    out["ir_drift"] = float((now[kidx["ir_s"]] - mid[kidx["ir_s"]]) / 17.0)
    out["age"] = float(t)

    # Cumulative balance up to min(t-1, 149)
    bal_slice = hist.loc[(hist.index >= 10) & (hist.index <= min(t - 1, 149)), "balance"].to_numpy(dtype=float)
    out["bal_cum"] = _nanmean_1d(bal_slice)
    cv_hi = hist.loc[(hist.index >= 38) & (hist.index <= 49), "cv_ah"].to_numpy(dtype=float)
    cv_lo = hist.loc[(hist.index >= 5) & (hist.index <= 14), "cv_ah"].to_numpy(dtype=float)
    out["cv_rise"] = _nanmed_1d(cv_hi) - _nanmed_1d(cv_lo)
    return out


def state_matrix(tables: dict[str, pd.DataFrame], queries: list[tuple[str, int]]) -> np.ndarray:
    rows = []
    for cid, t in queries:
        sv = extract_state_vector(tables[cid], t)
        rows.append([sv[k] for k in STATE_KEYS])
    return np.asarray(rows, dtype=float)
