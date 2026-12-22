"""Strictly causal feature & multi-scale sequence builder for external RUL transfer.

Every function taking (cid, t) filters strictly to `raw_cycle < t` (completed cycles).
No future cycles, no test EOL, no dataset-name branches, no cell-ID hardcoding.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "reports/lifeguard_goal_attention_rul/external/cache_features.pkl"

SEQ_LEN = 32
EARLY_CUT = 50  # strictly completed cycles < 50

# Columns pulled from rich_cells for trajectory sequences
SCALAR_COLS = [
    "raw_cycle", "soh", "qchg", "q_cc", "q_cv",
    "t_cc", "t_cv", "t_chg", "t_dis", "taper_ratio",
    "c_rate", "d_rate", "floor", "ceiling",
    "v_avg_chg", "v_avg_dis", "e_eff", "c_eff",
    "ir_dis0", "ir_dis_end", "ir_chg0", "dv_mid",
    "ica_d_peak", "ica_d_v", "ica_c_peak", "ica_c_v",
]

# Feature names for cell-level early physical signature (computed from cycles < 50)
SIG_NAMES = [
    "c_rate", "d_rate", "floor", "ceiling", "v_span",
    "soh0", "soh1", "d_soh", "early_fade_rate",
    "taper0", "taper1", "d_taper",
    "ltcv0", "ltcv1", "d_ltcv",
    "ltcc0", "d_ltcc",
    "qcv0", "d_qcv",
    "vavg_d0", "vavg_d1", "d_vavg_d",
    "vavg_c0", "vavg_c1", "d_vavg_c",
    "e_eff0", "d_e_eff",
    "c_eff0", "d_c_eff",
    "ir0", "d_ir0",
    "ir_end0", "d_ir_end",
    "ir_chg0", "d_ir_chg",
    "dv_mid0", "d_dv_mid",
    "ica_dp0", "d_ica_dp",
    "ica_dv0", "d_ica_dv",
    "ica_cp0", "d_ica_cp",
    "hyst20_0", "d_hyst20",
    "hyst50_0", "d_hyst50",
    "hyst80_0", "d_hyst80",
    "hyst_mean0", "d_hyst_mean",
    "dq_logvar", "dq_min", "qc_logvar",
    "dv_d_mean", "dv_d_std", "dv_c_mean", "dv_c_std",
]
SIG_DIM = len(SIG_NAMES)

# Per-timestep sequence token features
SEQ_NAMES = [
    "age_norm", "log_age", "gap_to_issue", "is_micro",
    "headroom", "log_headroom", "frac_rem", "cum_fade",
    "rate_10", "rate_25", "rate_50", "cum_rate", "accel",
    "log_tan_25", "log_tan_cum",
    "d_taper", "d_ltcv", "d_hyst50", "d_hyst_mean",
    "d_ir0", "d_ir_end", "d_vavg_d", "d_vavg_c",
    "d_ica_dp", "d_ica_dv", "d_e_eff", "d_dv_mid",
    "taper", "hyst50", "e_eff", "ir0", "ir_end", "dv_mid",
    "c_rate", "d_rate", "floor", "ceiling",
]
SEQ_DIM = len(SEQ_NAMES)


def _safe_median(arr: np.ndarray, default: float = 0.0) -> float:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else default


def _safe_vec_median(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros(arr.shape[1], dtype=float)
    with np.errstate(all="ignore"):
        out = np.nanmedian(arr, axis=0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _rolling_causal_median(mat: np.ndarray, w: int = 7) -> np.ndarray:
    """Strictly causal trailing median along axis 0 (row i sees only <= i)."""
    n, d = mat.shape
    out = np.empty_like(mat, dtype=np.float64)
    with np.errstate(all="ignore"):
        for i in range(n):
            lo = max(0, i - w + 1)
            sl = mat[lo : i + 1]
            # Avoid RuntimeWarning on all-NaN columns
            valid = np.isfinite(sl).any(axis=0)
            row = np.zeros(d, dtype=np.float64)
            if valid.any():
                row[valid] = np.nanmedian(sl[:, valid], axis=0)
            out[i] = row
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class CellStore:
    """Fast in-memory container for benchmark + auxiliary cells with strict prefix access."""

    def __init__(self, cache: dict | None = None):
        if cache is None:
            with open(CACHE_PATH, "rb") as f:
                cache = pickle.load(f)
        self.manifest: pd.DataFrame = cache["manifest"].copy()
        self.aux_manifest: pd.DataFrame = cache["aux_manifest"].copy()
        self.dis_v_grid = cache["dis_v_grid"]
        self.chg_v_grid = cache["chg_v_grid"]
        self.soc_grid = cache["soc_grid"]

        self.data: Dict[str, dict] = {}
        self.eol: Dict[str, float] = {}
        self.group: Dict[str, str] = {}
        self.is_bench: Dict[str, bool] = {}

        for row in self.manifest.itertuples():
            cid = row.cell_id
            self._ingest(cid, cache["rich_cells"][cid], cache["curves_cells"][cid],
                         float(row.eol) if pd.notna(row.eol) else np.nan,
                         str(row.dataset), True)

        for row in self.aux_manifest.itertuples():
            cid = row.cell_id
            self._ingest(cid, cache["aux_rich_cells"][cid], cache["aux_curves_cells"][cid],
                         float(row.eol) if pd.notna(row.eol) else np.nan,
                         str(row.dataset), False)

        # Precompute early signatures and causal smoothed matrices (still gated by raw_cycle < t at read!)
        self._sig_cache: Dict[str, np.ndarray] = {}

    def _ingest(self, cid: str, rich: pd.DataFrame, curves: dict, eol: float, group: str, bench: bool):
        mat = rich[SCALAR_COLS].to_numpy(dtype=np.float64)
        raw_cyc = rich["raw_cycle"].to_numpy(dtype=np.int64)
        assert np.all(np.diff(raw_cyc) > 0), f"Non-monotonic cycles in {cid}"
        qd_v = curves["qd_v"].astype(np.float64)
        qc_v = curves["qc_v"].astype(np.float64)
        vd_soc = curves["vd_soc"].astype(np.float64)
        vc_soc = curves["vc_soc"].astype(np.float64)
        hyst = vc_soc - vd_soc  # (N, 11)
        # Compact extra matrix: [hyst20, hyst50, hyst80, hyst_mean]
        h20 = hyst[:, 2]
        h50 = hyst[:, 5]
        h80 = hyst[:, 8]
        with np.errstate(all="ignore"):
            hm = np.where(
                np.isfinite(hyst[:, 1:10]).any(axis=1),
                np.nanmean(np.where(np.isfinite(hyst[:, 1:10]), hyst[:, 1:10], np.nan), axis=1),
                0.0,
            )
        extra = np.column_stack([h20, h50, h80, hm])
        full = np.concatenate([mat, extra], axis=1)
        # Trailing causal median (width 7) -> row i depends ONLY on raw_cycle[:i+1]!
        smooth = _rolling_causal_median(full, w=7)
        self.data[cid] = dict(
            raw_cycle=raw_cyc,
            raw=full,
            smooth=smooth,
            qd_v=qd_v,
            qc_v=qc_v,
            vd_soc=vd_soc,
            vc_soc=vc_soc,
            hyst=hyst,
        )
        self.eol[cid] = eol
        self.group[cid] = group
        self.is_bench[cid] = bench

    def truncate_view(self, cid: str, t: int) -> dict:
        """Create a genuinely truncated cell copy containing ONLY raw_cycle < t (for replay verification)."""
        d = self.data[cid]
        k = int(np.searchsorted(d["raw_cycle"], t))
        if k == 0:
            raise ValueError(f"No cycles < {t} for {cid}")
        return dict(
            raw_cycle=d["raw_cycle"][:k].copy(),
            raw=d["raw"][:k].copy(),
            smooth=_rolling_causal_median(d["raw"][:k], w=7),
            qd_v=d["qd_v"][:k].copy(),
            qc_v=d["qc_v"][:k].copy(),
            vd_soc=d["vd_soc"][:k].copy(),
            vc_soc=d["vc_soc"][:k].copy(),
            hyst=d["hyst"][:k].copy(),
        )

    def early_sig(self, cid: str, max_cycle: int = EARLY_CUT, cell_dict: dict | None = None) -> np.ndarray:
        """Compute early-life electrochemical signature strictly from raw_cycle < max_cycle."""
        if cell_dict is None and max_cycle == EARLY_CUT and cid in self._sig_cache:
            return self._sig_cache[cid]
        d = self.data[cid] if cell_dict is None else cell_dict
        rc = d["raw_cycle"]
        k = int(np.searchsorted(rc, max_cycle))
        if k < 4:
            raise ValueError(f"Need >=4 completed cycles < {max_cycle} for {cid}, got {k}")
        raw = d["raw"][:k]
        cyc = rc[:k].astype(np.float64)

        # W0: first ~15 cycles; W1: last ~15 cycles before max_cycle (typically cycles 35..49)
        n0 = min(max(3, k // 3), 15)
        w0_idx = np.arange(0, n0)
        w1_idx = np.arange(max(0, k - 15), k)
        w0 = _safe_vec_median(raw[w0_idx])
        w1 = _safe_vec_median(raw[w1_idx])
        c0 = float(np.median(cyc[w0_idx]))
        c1 = float(np.median(cyc[w1_idx]))
        dc = max(c1 - c0, 1.0)

        # Map column indices cleanly
        cols = SCALAR_COLS + ["hyst20", "hyst50", "hyst80", "hyst_mean"]
        idx = {name: i for i, name in enumerate(cols)}

        def g(name):
            return w0[idx[name]], w1[idx[name]], w1[idx[name]] - w0[idx[name]]

        soh0, soh1, d_soh = g("soh")
        early_fade = (soh0 - soh1) / dc
        taper0, taper1, d_taper = g("taper_ratio")
        ltcv0 = float(np.log1p(max(w0[idx["t_cv"]], 0.0)))
        ltcv1 = float(np.log1p(max(w1[idx["t_cv"]], 0.0)))
        ltcc0 = float(np.log1p(max(w0[idx["t_cc"]], 0.0)))
        ltcc1 = float(np.log1p(max(w1[idx["t_cc"]], 0.0)))
        qcv0, _, d_qcv = g("q_cv")
        vavg_d0, vavg_d1, d_vavg_d = g("v_avg_dis")
        vavg_c0, vavg_c1, d_vavg_c = g("v_avg_chg")
        e_eff0, _, d_e_eff = g("e_eff")
        c_eff0, _, d_c_eff = g("c_eff")
        ir0, _, d_ir0 = g("ir_dis0")
        ir_end0, _, d_ir_end = g("ir_dis_end")
        ir_chg0, _, d_ir_chg = g("ir_chg0")
        dv_mid0, _, d_dv_mid = g("dv_mid")
        ica_dp0, _, d_ica_dp = g("ica_d_peak")
        ica_dv0, _, d_ica_dv = g("ica_d_v")
        ica_cp0, _, d_ica_cp = g("ica_c_peak")
        hyst20_0, _, d_hyst20 = g("hyst20")
        hyst50_0, _, d_hyst50 = g("hyst50")
        hyst80_0, _, d_hyst80 = g("hyst80")
        hyst_m0, _, d_hyst_m = g("hyst_mean")

        # Severson-style early curve differences W1 - W0
        qd0 = _safe_vec_median(d["qd_v"][w0_idx])
        qd1 = _safe_vec_median(d["qd_v"][w1_idx])
        dq = qd1 - qd0
        dq_logvar = float(np.log10(max(np.var(dq), 1e-8)))
        dq_min = float(np.min(dq))

        qc0 = _safe_vec_median(d["qc_v"][w0_idx])
        qc1 = _safe_vec_median(d["qc_v"][w1_idx])
        qc_logvar = float(np.log10(max(np.var(qc1 - qc0), 1e-8)))

        dvd = _safe_vec_median(d["vd_soc"][w1_idx]) - _safe_vec_median(d["vd_soc"][w0_idx])
        dvc = _safe_vec_median(d["vc_soc"][w1_idx]) - _safe_vec_median(d["vc_soc"][w0_idx])

        c_rate = w0[idx["c_rate"]]
        d_rate = w0[idx["d_rate"]]
        floor = w0[idx["floor"]]
        ceiling = w0[idx["ceiling"]]
        v_span = ceiling - floor

        vec = np.array([
            c_rate, d_rate, floor, ceiling, v_span,
            soh0, soh1, d_soh, early_fade,
            taper0, taper1, d_taper,
            ltcv0, ltcv1, ltcv1 - ltcv0,
            ltcc0, ltcc1 - ltcc0,
            qcv0, d_qcv,
            vavg_d0, vavg_d1, d_vavg_d,
            vavg_c0, vavg_c1, d_vavg_c,
            e_eff0, d_e_eff,
            c_eff0, d_c_eff,
            ir0, d_ir0,
            ir_end0, d_ir_end,
            ir_chg0, d_ir_chg,
            dv_mid0, d_dv_mid,
            ica_dp0, d_ica_dp,
            ica_dv0, d_ica_dv,
            ica_cp0, d_ica_cp,
            hyst20_0, d_hyst20,
            hyst50_0, d_hyst50,
            hyst80_0, d_hyst80,
            hyst_m0, d_hyst_m,
            dq_logvar, dq_min, qc_logvar,
            float(np.mean(dvd)), float(np.std(dvd)),
            float(np.mean(dvc)), float(np.std(dvc)),
        ], dtype=np.float32)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        if cell_dict is None and max_cycle == EARLY_CUT:
            self._sig_cache[cid] = vec
        return vec

    def state_summary(self, cid: str, t: int, cell_dict: dict | None = None) -> dict:
        """Compute clean strictly-causal summary scalars at issue cycle t (raw_cycle < t)."""
        d = self.data[cid] if cell_dict is None else cell_dict
        rc = d["raw_cycle"]
        k = int(np.searchsorted(rc, t))
        if k < 5:
            raise ValueError(f"Insufficient history < {t} for {cid}")
        sm = d["smooth"][:k]
        cyc = rc[:k].astype(np.float64)
        # indices
        # raw_cycle=0, soh=1, t_cv=6, taper=9, c_rate=10, d_rate=11, floor=12, ceil=13,
        # vavg_c=14, vavg_d=15, e_eff=16, ir0=18, ir_end=19, dv_mid=21, ica_dp=22, ica_dv=23,
        # h20=26, h50=27, h80=28, hm=29
        c0 = float(cyc[min(4, k - 1)])
        soh0 = float(np.median(sm[: min(10, k), 1]))
        clast = float(cyc[-1])
        soh_now = float(sm[-1, 1])
        headroom = max(0.0, soh_now - 80.0)
        denom = max(soh0 - 80.0, 1.0)
        frac_rem = float(np.clip(headroom / denom, 0.0, 1.2))
        gap = float(t - clast)

        def slope_over(span: int) -> float:
            j = int(np.searchsorted(cyc, clast - span))
            if j >= k - 1:
                j = max(0, k - 5)
            dt = max(clast - float(cyc[j]), 1.0)
            return float((float(sm[j, 1]) - soh_now) / dt)  # positive = fading

        r10 = slope_over(10)
        r25 = slope_over(25)
        r50 = slope_over(50)
        rcum = (soh0 - soh_now) / max(clast - c0, 1.0)
        r_rob = float(np.clip(0.5 * max(r25, 0.002) + 0.3 * max(r50, 0.002) + 0.2 * max(rcum, 0.002), 0.005, 5.0))
        return dict(
            age=clast,
            gap=gap,
            soh0=soh0,
            soh=soh_now,
            headroom=headroom,
            frac_rem=frac_rem,
            r10=r10, r25=r25, r50=r50, rcum=rcum, r_rob=r_rob,
            tan_rob=max(0.0, headroom / r_rob - gap),
            tan_cum=max(0.0, headroom / max(rcum, 0.005) - gap),
        )

    def build_sequence(self, cid: str, t: int, seq_len: int = SEQ_LEN, cell_dict: dict | None = None) -> np.ndarray:
        """Build strictly causal bi-scale sequence (seq_len, SEQ_DIM) using ONLY raw_cycle < t.

        First seq_len//2 tokens span [0, last] (macro global view).
        Second seq_len//2 tokens span [max(0, last-60), last] (micro recent view).
        """
        d = self.data[cid] if cell_dict is None else cell_dict
        rc = d["raw_cycle"]
        k = int(np.searchsorted(rc, t))
        if k < 5:
            raise ValueError(f"Insufficient history < {t} for {cid}")
        sm = d["smooth"][:k]
        cyc = rc[:k].astype(np.float64)
        clast = cyc[-1]
        c_first = cyc[0]

        n_macro = seq_len // 2
        n_micro = seq_len - n_macro
        t_macro = np.linspace(c_first, clast, n_macro)
        t_micro = np.linspace(max(c_first, clast - 60.0), clast, n_micro)
        idx_macro = np.clip(np.searchsorted(cyc, t_macro), 0, k - 1)
        idx_micro = np.clip(np.searchsorted(cyc, t_micro), 0, k - 1)
        idxs = np.concatenate([idx_macro, idx_micro])
        is_micro = np.concatenate([np.zeros(n_macro), np.ones(n_micro)])

        # Base reference (early median of first min(10, k) smoothed cycles)
        ref0 = np.median(sm[: min(10, k)], axis=0)
        soh0 = max(ref0[1], 81.0)
        ltcv0 = np.log1p(max(ref0[6], 0.0))

        # Vectorized trailing slopes using cycle positions <= idx
        def _rate_at(sel_idx: np.ndarray, span: float) -> np.ndarray:
            tau = cyc[sel_idx]
            j = np.clip(np.searchsorted(cyc, tau - span), 0, k - 1)
            dt = np.maximum(tau - cyc[j], 1.0)
            return (sm[j, 1] - sm[sel_idx, 1]) / dt  # positive = fading

        r10 = np.clip(_rate_at(idxs, 10.0), -1.0, 5.0)
        r25 = np.clip(_rate_at(idxs, 25.0), -1.0, 5.0)
        r50 = np.clip(_rate_at(idxs, 50.0), -1.0, 5.0)

        s = sm[idxs]
        tau = cyc[idxs]
        age_norm = tau / 100.0
        log_age = np.log1p(np.maximum(tau, 0.0))
        gap_issue = (t - tau) / 100.0
        headroom = np.maximum(s[:, 1] - 80.0, 0.0)
        log_head = np.log1p(headroom)
        frac_rem = np.clip(headroom / max(soh0 - 80.0, 1.0), 0.0, 1.2)
        cum_fade = s[:, 1] - soh0
        cum_rate = np.clip((soh0 - s[:, 1]) / np.maximum(tau - c_first, 1.0), -1.0, 5.0)
        accel = r10 - r50
        log_tan_25 = np.log1p(np.clip(headroom / np.clip(r25, 0.005, 5.0), 0.0, 2000.0))
        log_tan_cum = np.log1p(np.clip(headroom / np.clip(cum_rate, 0.005, 5.0), 0.0, 2000.0))

        ltcv = np.log1p(np.maximum(s[:, 6], 0.0))
        seq = np.column_stack([
            age_norm, log_age, gap_issue, is_micro,
            headroom / 10.0, log_head, frac_rem, cum_fade / 10.0,
            r10 * 10.0, r25 * 10.0, r50 * 10.0, cum_rate * 10.0, accel * 10.0,
            log_tan_25, log_tan_cum,
            (s[:, 9] - ref0[9]) * 10.0,
            ltcv - ltcv0,
            (s[:, 27] - ref0[27]) * 10.0,
            (s[:, 29] - ref0[29]) * 10.0,
            (s[:, 18] - ref0[18]) * 10.0,
            (s[:, 19] - ref0[19]) * 10.0,
            (s[:, 15] - ref0[15]) * 10.0,
            (s[:, 14] - ref0[14]) * 10.0,
            (s[:, 22] - ref0[22]) / 100.0,
            (s[:, 23] - ref0[23]) * 10.0,
            (s[:, 16] - ref0[16]) * 10.0,
            (s[:, 21] - ref0[21]) * 10.0,
            s[:, 9], s[:, 27], s[:, 16], s[:, 18], s[:, 19], s[:, 21],
            s[:, 10], s[:, 11], s[:, 12], s[:, 13],
        ]).astype(np.float32)
        return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)

    def build_temporal_bank(self, cid: str, states: int = 41) -> dict:
        """Build full trajectory bank for a *completed support cell* (up to EOL)."""
        eol = self.eol[cid]
        if not np.isfinite(eol):
            raise ValueError(f"Support cell {cid} has no verified EOL")
        d = self.data[cid]
        rc = d["raw_cycle"]
        k = int(np.searchsorted(rc, eol, side="right"))
        sm = d["smooth"][:k]
        cyc = rc[:k].astype(np.float64)
        times = np.linspace(cyc[0], float(eol), states)
        idxs = np.clip(np.searchsorted(cyc, times), 0, k - 1)
        ref0 = np.median(sm[: min(10, k)], axis=0)
        soh0 = max(ref0[1], 81.0)
        s = sm[idxs]
        tau = cyc[idxs]
        # Normalized state keys: [age/100, frac_rem, headroom/10, d_hyst50, d_taper, d_ir_end, d_vavg_d, d_vavg_c]
        keys = np.column_stack([
            tau / 100.0,
            np.clip((s[:, 1] - 80.0) / max(soh0 - 80.0, 1.0), 0.0, 1.2),
            np.maximum(s[:, 1] - 80.0, 0.0) / 10.0,
            (s[:, 27] - ref0[27]) * 10.0,
            (s[:, 9] - ref0[9]) * 10.0,
            (s[:, 19] - ref0[19]) * 10.0,
            (s[:, 15] - ref0[15]) * 10.0,
            (s[:, 14] - ref0[14]) * 10.0,
        ]).astype(np.float32)
        rem = np.maximum(float(eol) - tau, 0.0).astype(np.float32)
        return dict(
            cid=cid,
            eol=float(eol),
            sig=self.early_sig(cid),
            keys=np.nan_to_num(keys, nan=0.0, posinf=0.0, neginf=0.0),
            rem=rem,
            tau=tau.astype(np.float32),
            soh=s[:, 1].astype(np.float32),
            soh0=float(soh0),
            seq_end=self.build_sequence(cid, int(eol) + 1),
        )

    def query_state_key(self, cid: str, t: int, cell_dict: dict | None = None) -> np.ndarray:
        """Single state key at last completed cycle < t, matching build_temporal_bank columns."""
        d = self.data[cid] if cell_dict is None else cell_dict
        rc = d["raw_cycle"]
        k = int(np.searchsorted(rc, t))
        sm = d["smooth"][:k]
        cyc = rc[:k].astype(np.float64)
        ref0 = np.median(sm[: min(10, k)], axis=0)
        soh0 = max(ref0[1], 81.0)
        s = sm[-1]
        tau = cyc[-1]
        vec = np.array([
            tau / 100.0,
            np.clip((s[1] - 80.0) / max(soh0 - 80.0, 1.0), 0.0, 1.2),
            np.maximum(s[1] - 80.0, 0.0) / 10.0,
            (s[27] - ref0[27]) * 10.0,
            (s[9] - ref0[9]) * 10.0,
            (s[19] - ref0[19]) * 10.0,
            (s[15] - ref0[15]) * 10.0,
            (s[14] - ref0[14]) * 10.0,
        ], dtype=np.float32)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def score_df(frame: pd.DataFrame, model_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact battery-balanced MAE, pooled MAE, Max, bias per cohort & window."""
    rows, indiv = [], []
    for cohort in ["SDU", "Tongji", "Tongji1", "HNEI", "Tongji025"]:
        group = frame[(frame.dataset == cohort) & (frame.truth > 0)]
        if group.empty:
            continue
        sections = {
            "rolling": group,
            "at50": group[group.cycle == 50],
            "at100": group[group.cycle == 100],
            "last50": group[group.truth <= 50],
            "last20": group[group.truth <= 20],
        }
        for window, g in sections.items():
            if g.empty:
                continue
            for col in model_cols:
                if col not in g or g[col].isna().all():
                    continue
                pred = np.clip(g[col].to_numpy(dtype=float), 0.0, None)
                truth = g["truth"].to_numpy(dtype=float)
                diff = pred - truth
                abse = np.abs(diff)
                ser = pd.Series(abse, index=g.index)
                dser = pd.Series(diff, index=g.index)
                by = ser.groupby(g.cell_id)
                means = by.mean()
                widx = ser.idxmax()
                rows.append(dict(
                    dataset=cohort, window=window, model=col,
                    cells=len(means), rows=len(g),
                    mae=float(means.mean()), pooled=float(abse.mean()),
                    maximum=float(abse.max()),
                    bias=float(dser.groupby(g.cell_id).mean().mean()),
                    worst_cell=str(g.loc[widx, "cell_id"]),
                    worst_cycle=int(g.loc[widx, "cycle"]),
                    worst_truth=float(g.loc[widx, "truth"]),
                    worst_pred=float(g.loc[widx, col]),
                    passes=bool(means.mean() < 8.0 and abse.max() < 30.0),
                ))
                if window == "rolling":
                    for cell, e in by:
                        indiv.append(dict(
                            dataset=cohort, model=col, cell_id=str(cell),
                            mae=float(e.mean()), maximum=float(e.max()), points=int(len(e)),
                        ))
    return pd.DataFrame(rows), pd.DataFrame(indiv)


if __name__ == "__main__":
    import time
    t0 = time.time()
    store = CellStore()
    print(f"Loaded CellStore ({len(store.data)} cells) in {time.time()-t0:.2f}s")
    cid = "SDU_Battery_1"
    s50 = store.early_sig(cid)
    seq120 = store.build_sequence(cid, 120)
    # Strict truncation replay check!
    trunc = store.truncate_view(cid, 120)
    s50_t = store.early_sig(cid, cell_dict=trunc)
    seq120_t = store.build_sequence(cid, 120, cell_dict=trunc)
    np.testing.assert_allclose(s50, s50_t, atol=1e-6)
    np.testing.assert_allclose(seq120, seq120_t, atol=1e-6)
    print(f"Truncation check PASSED! sig={s50.shape}, seq={seq120.shape}, finite={np.isfinite(s50).all() and np.isfinite(seq120).all()}")
