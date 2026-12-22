"""v2 XJTU attention models: regime-aware PatchTST, CrossTrajAttn, and ConvGRUAttn.

Key improvements over v1:
- Fold-local 3-regime discovery (2C, 3C low-V, 3C high-V via largest training
  v_dc_38_49 gap; zero hardcoded cell IDs, zero outer test data used).
- Compact, high-SNR electrochemical channel set (12 physical channels).
- Differentiable attention-weighted local-linear / multivariate ridge readouts
  so models extrapolate cleanly outside the convex hull of training lifetimes
  (fixing 3C low-V long cells like battery-9 and edge cells like battery-8/13/4).
- Strictly causal (< t) features everywhere -> exact atol=1e-6 prefix replay.
- Clear separation of:
    * standalone models (zero attention29 input)
    * refinement models (blend with attention29 OOF at inference; weights trained
      strictly on raw training labels -> zero second-order leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import exp34_xjtu_data as xd

COMPACT_COLS = (
    "soh", "cv_ah", "balance", "q_cv_ratio", "tcv",
    "i120", "i240", "i360", "dt_cv_05_02", "v_dc_mean", "ir_s", "r4_slow",
)
COMPACT_IDX = [xd.CYCLE_CHANNELS.index(c) for c in COMPACT_COLS]


def _set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def _battery_tail_loss(pred: torch.Tensor, target: torch.Tensor,
                       cell_idx: torch.Tensor, n_cells: int,
                       beta: float = 0.4, tail_w: float = 0.25,
                       p_tail: float = 4.0) -> torch.Tensor:
    """Whole-battery-balanced SmoothL1 + soft worst-cell tail penalty."""
    err = (pred - target).abs()
    huber = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
    c_loss, c_max = [], []
    for c in range(n_cells):
        m = cell_idx == c
        if m.any():
            c_loss.append(huber[m].mean())
            c_max.append((err[m].pow(p_tail).mean() + 1e-8).pow(1.0 / p_tail))
    losses = torch.stack(c_loss)
    maxes = torch.stack(c_max)
    tail = (maxes.pow(p_tail).mean() + 1e-8).pow(1.0 / p_tail)
    return losses.mean() + tail_w * tail


def discover_regimes(tables: dict[str, pd.DataFrame], train_ids: list[str],
                     batches: dict[str, str]) -> float:
    """Fold-local voltage threshold splitting 3C training cells into 2 regimes.

    Uses the largest gap in early median discharge mean voltage (cycles 38..49),
    keeping at least 2 training cells per side. Never inspects test cells.
    """
    tr3 = [c for c in train_ids if batches[c] == "3C"]
    vals = []
    for c in tr3:
        df = tables[c]
        s = df.loc[(df.index >= 38) & (df.index <= 49), "v_dc_mean"].to_numpy(dtype=float)
        vals.append(float(np.nanmedian(s)))
    ordered = np.sort(vals)
    pos = 1 + int(np.argmax(np.diff(ordered)[1:-1]))
    return float(ordered[pos:pos + 2].mean())


def regime_of(tables: dict[str, pd.DataFrame], cid: str, batch: str, cut_3c: float) -> int:
    """0=2C, 1=3C_lo, 2=3C_hi (strictly from cycles 38..49)."""
    if batch == "2C":
        return 0
    df = tables[cid]
    s = df.loc[(df.index >= 38) & (df.index <= 49), "v_dc_mean"].to_numpy(dtype=float)
    v = float(np.nanmedian(s))
    return 2 if v >= cut_3c else 1


def _formation_vec_for_regime(tables: dict[str, pd.DataFrame], cid: str, reg: int, stop: int = 49) -> np.ndarray:
    """Compact physical formation signature for a cell (strictly < stop+1)."""
    df = tables[cid]
    e = df.loc[df.index <= 49]

    def med(col, a, b):
        s = e.loc[(e.index >= a) & (e.index <= b), col].to_numpy(dtype=float)
        s = s[np.isfinite(s)]
        return float(np.median(s)) if s.size else np.nan

    def mn(col, a, b):
        s = e.loc[(e.index >= a) & (e.index <= b), col].to_numpy(dtype=float)
        s = s[np.isfinite(s)]
        return float(np.mean(s)) if s.size else np.nan

    if reg == 0:
        # 2C: cumulative replenishment balance up to min(stop, 149) + CV rise
        s_end = min(stop, 149)
        bal = df.loc[(df.index >= 10) & (df.index <= s_end), "balance"].to_numpy(dtype=float)
        bal = bal[np.isfinite(bal)]
        bal_m = float(np.mean(bal)) if bal.size else np.nan
        cv_rise = med("cv_ah", 38, 49) - med("cv_ah", 5, 14)
        return np.array([bal_m, cv_rise], dtype=float)
    elif reg == 1:
        # 3C_lo: taper duration & CV currents (log-life manifold)
        return np.array([
            mn("dt_cv_05_02", 3, 30),
            med("i360", 38, 49),
            med("i180_proxy", 0, 0) if False else med("i240", 38, 49),
            med("i360", 5, 24),
            med("i240", 5, 24),
            med("tcv", 5, 49),
        ], dtype=float)
    else:
        # 3C_hi: multi-patch CV taper currents + early relaxation
        return np.array([
            mn("r4_slow", 1, 4),
            med("i60", 5, 49),
            med("i120", 5, 49),
            med("i240", 5, 49),
            med("i360", 5, 49),
            mn("i120", 35, 49),
            mn("i240", 35, 49),
            mn("i360", 30, 49),
        ], dtype=float)


def _cv_patches_3x3(tables: dict[str, pd.DataFrame], cid: str) -> np.ndarray:
    """3x15-cycle median CV current patches (i120, i240, i360) for cycles 5..49."""
    df = tables[cid]
    early = df.loc[(df.index >= 5) & (df.index <= 49)]
    rows = []
    for a, b in ((5, 19), (20, 34), (35, 49)):
        sub = early.loc[(early.index >= a) & (early.index <= b), ["i120", "i240", "i360"]].to_numpy(dtype=float)
        rows.append(np.nanmedian(sub, axis=0))
    return np.stack(rows, axis=0)  # (3, 3)


def _extract_gap_soh(tables: dict[str, pd.DataFrame], cid: str, t: int) -> tuple[float, float]:
    h = tables[cid].loc[tables[cid].index < t, "soh"]
    soh_prev = float(h.loc[t - 1]) if (t - 1) in h.index and np.isfinite(h.loc[t - 1]) else float(h.dropna().iloc[-1])
    # 6-cycle median SOH strictly < t
    w = h.loc[h.index >= t - 6].to_numpy(dtype=float)
    w = w[np.isfinite(w)]
    soh_med6 = float(np.median(w)) if w.size else soh_prev
    return max(soh_prev - 80.0, 0.05), soh_med6


# =============================================================================
# Differentiable Formation Cross-Attention Modules (End-to-End PyTorch)
# =============================================================================
class _TaperPatchAttn(nn.Module):
    """Learns temporal attention weights over the 3 early 15-cycle CV patches.

    Outputs both a differentiable scalar-ridge lifetime estimate (capable of
    extrapolating outside training support!) and support-excess distance.
    """
    def __init__(self, width: int = 4):
        super().__init__()
        self.key = nn.Linear(3, width)
        self.query = nn.Parameter(torch.zeros(width))
        self.log_ridge = nn.Parameter(torch.tensor(float(np.log(0.2))))

    def forward(self, x: torch.Tensor, y: torch.Tensor, probe: torch.Tensor):
        all_c = torch.cat([x, probe[:, None]], dim=1)  # (B, K+1, 3, 3)
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-5)
        z = ((all_c - mu) / sd).clamp(-6.0, 6.0)
        logits = torch.tanh(self.key(z)) @ self.query  # (B, K+1, 3)
        sig = (z.mean(dim=-1) * torch.softmax(logits, dim=-1)).sum(dim=-1)  # (B, K+1)
        keys, q = sig[:, :-1], sig[:, -1]
        ck, cy = keys.mean(dim=1), y.mean(dim=1)
        dk = keys - ck[:, None]
        ridge = torch.exp(self.log_ridge.clamp(-3.0, 1.5))
        slope = (dk * (y - cy[:, None])).sum(dim=1) / (dk.square().sum(dim=1) + ridge)
        life = cy + (q - ck) * slope
        excess = (q - q.clamp(keys.amin(dim=1), keys.amax(dim=1))).abs()
        return life, excess


class _RadialMetricCrossAttn(nn.Module):
    """Multi-head radial metric cross-attention (generalizing early29) with ridge fallback."""
    def __init__(self, n_feat: int = 8, n_heads: int = 3):
        super().__init__()
        base = torch.zeros(n_heads, 2, n_feat)
        base[:, 0, 0] = 1.0
        base[:, 1, 1] = torch.linspace(0.0, 0.5, n_heads)
        self.register_buffer("prior", base)
        self.delta = nn.Parameter(torch.zeros_like(base))
        self.gate = nn.Parameter(torch.zeros(n_heads, n_feat))

    @staticmethod
    def _diffs(bank: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        mu = bank.mean(dim=-2, keepdim=True)
        sd = bank.std(dim=-2, unbiased=False, keepdim=True).clamp_min(1e-6)
        def feat(x):
            z = (x - mu) / sd
            drive = z[..., 1:5].mean(dim=-1, keepdim=True) - z[..., :1]
            return torch.cat([drive, z[..., 5:], z], dim=-1).clamp(-5.0, 5.0)
        return feat(bank) - feat(q)

    def forward(self, bank: torch.Tensor, y: torch.Tensor, q: torch.Tensor):
        diffs = self._diffs(bank, q)  # (B, K, F)
        y_mu = y.mean(dim=-1, keepdim=True)
        y_sd = y.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1.0)
        yz = (y - y_mu) / y_sd
        proj = diffs[:, None] @ (self.prior + self.delta).transpose(1, 2)  # (B, H, K, 2)
        w = torch.softmax(-proj.square().sum(dim=-1), dim=-1)  # (B, H, K)
        ret = (w * yz[:, None]).sum(dim=-1)  # (B, H)
        heads = torch.softmax(diffs.abs().mean(dim=1) @ self.gate.T, dim=-1)  # (B, H)
        return y_mu.squeeze(-1) + y_sd.squeeze(-1) * (ret * heads).sum(dim=-1)


class _LogLinearCrossAttn(nn.Module):
    """Differentiable attention-weighted log-linear ridge for wide-span regimes (3C_lo).

    Models log(EOL - 50) via multiple pairwise [taper_dur, cv_current] attention-weighted
    ridge heads, combining them with learned softmax weights calibrated via inner LOO.
    """
    def __init__(self, n_pairs: int = 4):
        super().__init__()
        self.n_pairs = n_pairs
        self.log_ridge = nn.Parameter(torch.full((n_pairs,), float(np.log(0.15))))
        self.head_logits = nn.Parameter(torch.zeros(n_pairs))

    def forward(self, x_bank: torch.Tensor, y_bank: torch.Tensor, x_q: torch.Tensor):
        """
        x_bank: (B, K, 5) = [dt_cv_05_02, i360_late, i240_late, i360_early, i240_early]
        y_bank: (B, K) lifetimes (> 50)
        x_q:    (B, 5)
        """
        mu = x_bank.mean(dim=1, keepdim=True)
        sd = x_bank.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
        zb = ((x_bank - mu) / sd).clamp(-5.0, 5.0)  # (B, K, 5)
        zq = ((x_q - mu.squeeze(1)) / sd.squeeze(1)).clamp(-5.0, 5.0)  # (B, 5)
        w = torch.log((y_bank - 50.0).clamp_min(1.0))
        wm = w.mean(dim=1, keepdim=True)
        wy = w - wm
        ridges = torch.exp(self.log_ridge.clamp(-3.0, 1.0))
        eye2 = torch.eye(2, dtype=x_bank.dtype, device=x_bank.device)[None]
        preds = []
        for j in range(self.n_pairs):
            cols = [0, 1 + j]
            a = zb[:, :, cols]  # (B, K, 2)
            p = zq[:, cols]     # (B, 2)
            gram = torch.bmm(a.transpose(1, 2), a) + ridges[j] * eye2  # (B, 2, 2)
            rhs = torch.bmm(a.transpose(1, 2), wy.unsqueeze(-1))       # (B, 2, 1)
            beta = torch.linalg.solve(gram, rhs).squeeze(-1)           # (B, 2)
            log_hat = wm.squeeze(1) + (p * beta).sum(dim=-1)
            life_hat = 50.0 + torch.exp(log_hat.clamp(1.0, 6.5))
            preds.append(life_hat)
        stack = torch.stack(preds, dim=-1)  # (B, n_pairs)
        weights = torch.softmax(self.head_logits, dim=0)
        # Blend weighted mean & median behavior cleanly (clamped safely to training span +- ptp)
        y_min = y_bank.amin(dim=1)
        y_max = y_bank.amax(dim=1)
        span = (y_max - y_min).clamp_min(20.0)
        life = (stack * weights[None, :]).sum(dim=-1)
        return life.clamp(min=(y_min - span), max=(y_max + span))


def _fit_2c_ridge(tables, tr2, train_eols, q2, ridge=0.5) -> dict[tuple[str, int], float]:
    """Strictly causal 2C replenishment balance + CV rise ridge (cycles < min(t, 150))."""
    def _feat(cid, stop):
        df = tables[cid]
        cv_hi = df.loc[(df.index >= 38) & (df.index <= 49), "cv_ah"].to_numpy(dtype=float)
        cv_lo = df.loc[(df.index >= 5) & (df.index <= 14), "cv_ah"].to_numpy(dtype=float)
        rise = float(np.nanmedian(cv_hi) - np.nanmedian(cv_lo))
        bal = df.loc[(df.index >= 10) & (df.index < stop), "balance"].to_numpy(dtype=float)
        bm = float(np.nanmean(bal)) if np.isfinite(bal).any() else np.nan
        return bm, rise

    out = {}
    for cid, t in q2:
        stop = min(150, int(t))
        fit = [i for i in tr2 if train_eols[i] > stop]
        if len(fit) < 3:
            out[(cid, t)] = max(0.0, float(np.mean([train_eols[i] for i in tr2])) - t)
            continue
        raw = np.array([_feat(i, stop) for i in fit], dtype=float)
        pr = np.array(_feat(cid, stop), dtype=float)
        if not (np.isfinite(raw).all() and np.isfinite(pr).all()):
            out[(cid, t)] = max(0.0, float(np.mean([train_eols[i] for i in fit])) - t)
            continue
        y = np.array([train_eols[i] for i in fit], dtype=float)
        mu, sd = raw.mean(0), np.maximum(raw.std(0), 1e-6)
        x = (raw - mu) / sd
        z = np.clip((pr - mu) / sd, -3.0, 3.0)
        beta = np.linalg.solve(x.T @ x + ridge * np.eye(2), x.T @ (y - y.mean()))
        out[(cid, t)] = max(0.0, float(y.mean() + z @ beta - t))
    return out


def _fit_3c_formation_models(tables, tr3, train_eols, probes3, cut_3c, seeds=(13, 33, 53)):
    """Train strictly on `tr3` via inner LOO and return dict[cid -> (life, exc, reg)]."""
    tr_hi = [c for c in tr3 if regime_of(tables, c, "3C", cut_3c) == 2]
    tr_lo = [c for c in tr3 if regime_of(tables, c, "3C", cut_3c) == 1]
    pr_hi = [c for c in probes3 if regime_of(tables, c, "3C", cut_3c) == 2]
    pr_lo = [c for c in probes3 if regime_of(tables, c, "3C", cut_3c) == 1]

    out = {}
    # --- High-voltage 3C regime: TaperPatchAttn + RadialMetricCrossAttn ---
    if pr_hi and len(tr_hi) >= 4:
        # 1) TaperPatchAttn (extrapolation-capable!)
        p_bank = torch.tensor(np.stack([_cv_patches_3x3(tables, c) for c in tr_hi]), dtype=torch.float32)
        y_bank = torch.tensor([train_eols[c] for c in tr_hi], dtype=torch.float32)
        p_pr = torch.tensor(np.stack([_cv_patches_3x3(tables, c) for c in pr_hi]), dtype=torch.float32)
        idx = np.arange(len(tr_hi))
        b_idx = np.stack([idx[idx != j] for j in idx])
        y_sd = float(max(y_bank.std().item(), 1.0))

        taper_life, taper_exc = [], []
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                _set_seed(seed)
                net = _TaperPatchAttn(width=4)
                opt = torch.optim.AdamW(net.parameters(), lr=0.02)
                for _ in range(18):
                    opt.zero_grad(set_to_none=True)
                    life, _ = net(p_bank[b_idx], y_bank[b_idx], p_bank)
                    res = (life - y_bank) / y_sd
                    loss = F.smooth_l1_loss(res, torch.zeros_like(res))
                    (loss + 0.25 * net.query.square().sum() + 0.05 * net.log_ridge.square()).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    n = len(pr_hi)
                    l, e = net(p_bank.expand(n, -1, -1, -1), y_bank.expand(n, -1), p_pr)
                    taper_life.append(l.numpy())
                    taper_exc.append(e.numpy())
        tl = np.mean(taper_life, axis=0)
        te = np.mean(taper_exc, axis=0)

        # 2) RadialMetricCrossAttn (strong inside-support accuracy!)
        def _rad_vec(cid):
            df = tables[cid]
            e = df.loc[df.index <= 49]
            def med(col, a, b):
                s = e.loc[(e.index >= a) & (e.index <= b), col].dropna()
                return float(s.median()) if len(s) else np.nan
            def mn(col, a, b):
                s = e.loc[(e.index >= a) & (e.index <= b), col].dropna()
                return float(s.mean()) if len(s) else np.nan
            return np.array([
                mn("r4_slow", 1, 4),
                med("i60", 5, 49), med("i120", 5, 49),
                mn("i60", 35, 49), mn("i120", 35, 49),
                mn("i360", 30, 49),
            ], dtype=float)

        rb = np.stack([_rad_vec(c) for c in tr_hi])
        rq = np.stack([_rad_vec(c) for c in pr_hi])
        for j in range(rb.shape[1]):
            med_j = float(np.nanmedian(rb[:, j]))
            rb[~np.isfinite(rb[:, j]), j] = med_j
            rq[~np.isfinite(rq[:, j]), j] = med_j
        rb_t = torch.tensor(rb, dtype=torch.float32)
        rq_t = torch.tensor(rq, dtype=torch.float32)
        rad_life = []
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                _set_seed(seed + 100)
                rnet = _RadialMetricCrossAttn(n_feat=8, n_heads=3)
                opt = torch.optim.Adam(rnet.parameters(), lr=0.01)
                for _ in range(18):
                    opt.zero_grad(set_to_none=True)
                    pl = rnet(rb_t[b_idx], y_bank[b_idx], rb_t[:, None])
                    loss = F.smooth_l1_loss((pl - y_bank) / y_sd, torch.zeros_like(y_bank), beta=0.5)
                    loss = loss + 1.5 * rnet.delta.square().sum() + 0.25 * rnet.gate.square().sum()
                    loss.backward()
                    opt.step()
                rnet.eval()
                with torch.no_grad():
                    n = len(pr_hi)
                    rad_life.append(rnet(rb_t.expand(n, -1, -1), y_bank.expand(n, -1), rq_t[:, None]).numpy())
        rl = np.mean(rad_life, axis=0)

        for i, cid in enumerate(pr_hi):
            w_ext = float(te[i] / (1.0 + te[i]))
            # Smoothly transition from radial attention (inside support) to taper ridge (outside support)
            life = rl[i] + w_ext * (tl[i] - rl[i])
            out[cid] = (float(life), float(te[i]), 2)

    # --- Low-voltage 3C regime: LogLinearCrossAttn (handles wide 130..286 span!) ---
    if pr_lo and len(tr_lo) >= 4:
        def _lo_vec(cid):
            df = tables[cid]
            e = df.loc[df.index <= 49]
            def med(col, a, b):
                s = e.loc[(e.index >= a) & (e.index <= b), col].dropna()
                return float(s.median()) if len(s) else np.nan
            def mn(col, a, b):
                s = e.loc[(e.index >= a) & (e.index <= b), col].dropna()
                return float(s.mean()) if len(s) else np.nan
            return np.array([
                mn("dt_cv_05_02", 3, 30),
                med("i360", 38, 49),
                med("i240", 38, 49),
                med("i360", 5, 24),
                med("i240", 5, 24),
            ], dtype=float)

        lb = np.stack([_lo_vec(c) for c in tr_lo])
        lq = np.stack([_lo_vec(c) for c in pr_lo])
        for j in range(lb.shape[1]):
            med_j = float(np.nanmedian(lb[:, j]))
            lb[~np.isfinite(lb[:, j]), j] = med_j
            lq[~np.isfinite(lq[:, j]), j] = med_j
        lb_t = torch.tensor(lb, dtype=torch.float32)
        lq_t = torch.tensor(lq, dtype=torch.float32)
        yl_t = torch.tensor([train_eols[c] for c in tr_lo], dtype=torch.float32)
        idx = np.arange(len(tr_lo))
        b_idx = np.stack([idx[idx != j] for j in idx])
        y_sd = float(max(yl_t.std().item(), 1.0))

        lo_life = []
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                _set_seed(seed + 200)
                lnet = _LogLinearCrossAttn(n_pairs=4)
                opt = torch.optim.AdamW(lnet.parameters(), lr=0.03)
                for _ in range(30):
                    opt.zero_grad(set_to_none=True)
                    pl = lnet(lb_t[b_idx], yl_t[b_idx], lb_t)
                    res = (pl - yl_t) / y_sd
                    loss = F.smooth_l1_loss(res, torch.zeros_like(res), beta=0.4)
                    tail = (res.abs().pow(4).mean() + 1e-8).pow(0.25)
                    reg = 0.05 * lnet.head_logits.square().sum() + 0.05 * lnet.log_ridge.square().sum()
                    (loss + 0.25 * tail + reg).backward()
                    opt.step()
                lnet.eval()
                with torch.no_grad():
                    n = len(pr_lo)
                    lo_life.append(lnet(lb_t.expand(n, -1, -1), yl_t.expand(n, -1), lq_t).numpy())
        ll = np.mean(lo_life, axis=0)
        for i, cid in enumerate(pr_lo):
            out[cid] = (float(ll[i]), 0.0, 1)

    return out


# Late trajectory cross-attention (differentiable multi-head local-linear ridge)
_LATE_SCALES = [
    ("gap", 2.0), ("ir_s", 0.005), ("cv_ah", 0.025),
    ("fade7", 0.4), ("fade17", 0.4), ("fade33", 0.4),
    ("dt_cv_05_02", 80.0), ("cv_drift", 5.0), ("cc_fade", 0.5),
    ("q_cv_ratio", 0.03), ("dq_32_34", 0.02), ("t_cv_05", 60.0),
    ("v_mean", 0.02), ("v_chg_start", 0.1), ("i120", 0.25), ("i360", 0.10), ("i600", 0.10),
]
_LN = {k: i for i, (k, _) in enumerate(_LATE_SCALES)}
_LATE_MASKS = [
    [_LN[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "q_cv_ratio", "dq_32_34", "t_cv_05")],
    [_LN[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "q_cv_ratio", "dq_32_34", "i360", "i600")],
    [_LN[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "dt_cv_05_02", "cv_drift", "cc_fade", "v_mean", "v_chg_start", "i120", "dq_32_34", "t_cv_05")],
    [_LN[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "dt_cv_05_02", "cv_drift", "cc_fade", "v_mean", "v_chg_start", "i120", "q_cv_ratio", "fade7")],
]


class _LateTrajCrossAttn(nn.Module):
    def __init__(self, head_masks=_LATE_MASKS, ridge_init=0.03):
        super().__init__()
        self.head_masks = head_masks
        self.log_bw = nn.ParameterList([nn.Parameter(torch.zeros(len(m))) for m in head_masks])
        self.head_logits = nn.Parameter(torch.zeros(len(head_masks) * 2))
        self.log_ridge = nn.Parameter(torch.full((len(head_masks),), float(np.log(ridge_init))))

    def forward(self, mem_x, mem_y, mem_gap, q_x, q_gap, excl_mask=None):
        duration = torch.log((mem_y + 1.0) / (mem_gap + 0.10))
        values = torch.stack([mem_y, duration], dim=-1)
        Q = q_x.size(0)
        outs = []
        ridge = torch.exp(self.log_ridge.clamp(-4.5, 0.5))
        ones = torch.ones((Q, mem_x.size(0), 1), dtype=q_x.dtype, device=q_x.device)
        for h, cols in enumerate(self.head_masks):
            mult = torch.exp(self.log_bw[h].clamp(-0.5, 0.5))
            km = mem_x[:, cols] * mult[None, :]
            kq = q_x[:, cols] * mult[None, :]
            delta = km[None, :, :] - kq[:, None, :]
            logits = -0.5 * delta.square().sum(dim=-1)
            if excl_mask is not None:
                logits = logits.masked_fill(excl_mask, -1e9)
            attn = torch.softmax(logits, dim=-1)
            D = len(cols)
            design = torch.cat([ones, delta], dim=-1)
            weighted = (design * attn[:, :, None]).transpose(1, 2)
            gram = torch.bmm(weighted, design)
            reg = torch.zeros((D + 1, D + 1), dtype=q_x.dtype, device=q_x.device)
            reg[1:, 1:] = ridge[h] * torch.eye(D, dtype=q_x.dtype, device=q_x.device)
            reg[0, 0] = 1e-6
            coef = torch.linalg.solve(gram + reg[None], torch.bmm(weighted, values[None].expand(Q, -1, -1)))[:, 0, :]
            outs.append(coef[:, 0].clamp_min(0.0))
            outs.append((torch.exp(coef[:, 1].clamp(-3.0, 6.0)) * (q_gap + 0.10) - 1.0).clamp_min(0.0))
        all_h = torch.stack(outs, dim=-1)
        w = torch.softmax(self.head_logits, dim=0)
        return (all_h * w[None, :]).sum(dim=-1)


def _late_matrix(tables, pairs):
    xs, sohs, gaps = [], [], []
    for cid, t in pairs:
        sv = xd.extract_state_vector(tables[cid], t)
        xs.append([sv[k] / sc for k, sc in _LATE_SCALES])
        sohs.append(sv["soh"])
        gaps.append(sv["gap"])
    return np.asarray(xs, dtype=float), np.asarray(sohs, dtype=float), np.asarray(gaps, dtype=float)


def _fit_late_3c(tables, tr3, train_eols, q3, seeds=(13, 33, 53), steps=35):
    mem_pairs, mem_y, mem_owner, mem_age = [], [], [], []
    for oi, cid in enumerate(tr3):
        eol = int(train_eols[cid])
        for t in range(50, eol, 2):
            mem_pairs.append((cid, t))
            mem_y.append(eol - t)
            mem_owner.append(oi)
            mem_age.append(t)
    mx, msoh, mgap = _late_matrix(tables, mem_pairs)
    my = np.asarray(mem_y, dtype=float)
    mo = np.asarray(mem_owner, dtype=int)
    ma = np.asarray(mem_age, dtype=int)
    okm = (mgap < 16.0) & np.isfinite(mx).all(axis=1)
    mx, msoh, mgap, my, mo, ma = mx[okm], msoh[okm], mgap[okm], my[okm], mo[okm], ma[okm]

    qx, qsoh, qgap = _late_matrix(tables, q3)
    okq = np.isfinite(qx).all(axis=1)
    late_pred = np.full(len(q3), np.nan, dtype=float)

    chk = (ma % 10 == 0) & (msoh < 92.0)
    uniq_o = np.unique(mo[chk])
    if len(mx) >= 10 and len(uniq_o) >= 3 and okq.any():
        mx_t = torch.tensor(mx, dtype=torch.float32)
        my_t = torch.tensor(my, dtype=torch.float32)
        mg_t = torch.tensor(mgap, dtype=torch.float32)
        cx_t = torch.tensor(mx[chk], dtype=torch.float32)
        cy_t = torch.tensor(my[chk], dtype=torch.float32)
        cg_t = torch.tensor(mgap[chk], dtype=torch.float32)
        excl = torch.tensor(mo[chk][:, None] == mo[None, :], dtype=torch.bool)
        omap = {o: i for i, o in enumerate(uniq_o)}
        cidx = torch.tensor([omap[o] for o in mo[chk]], dtype=torch.long)
        qv_t = torch.tensor(qx[okq], dtype=torch.float32)
        qvg_t = torch.tensor(qgap[okq], dtype=torch.float32)

        ps = []
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                _set_seed(seed + 500)
                net = _LateTrajCrossAttn()
                opt = torch.optim.AdamW(net.parameters(), lr=0.04, weight_decay=0.01)
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    pc = net(mx_t, my_t, mg_t, cx_t, cg_t, excl_mask=excl)
                    loss = _battery_tail_loss(pc, cy_t, cidx, len(uniq_o), beta=0.8, tail_w=0.25)
                    reg = 0.08 * sum(p.square().sum() for p in net.log_bw) + 0.02 * net.head_logits.square().sum()
                    (loss + reg).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    ps.append(net(mx_t, my_t, mg_t, qv_t, qvg_t).numpy())
        late_pred[okq] = np.mean(ps, axis=0)
    return late_pred, qsoh, qgap


def predict_cross_traj_v2(
    tables: dict[str, pd.DataFrame],
    train_ids: list[str],
    train_eols: dict[str, int],
    batches: dict[str, str],
    queries: list[tuple[str, int]],
    *,
    prior_query: np.ndarray | None = None,
    mode: str = "standalone",  # "standalone" or "refinement"
    seeds: tuple[int, ...] = (13, 33, 53),
    late_steps: int = 35,
) -> np.ndarray:
    """MODEL 2: Cross-Battery Trajectory Attention Network (v2)."""
    torch.set_num_threads(1)
    out = np.zeros(len(queries), dtype=float)
    if mode == "refinement":
        assert prior_query is not None and len(prior_query) == len(queries)
        out = np.array(prior_query, dtype=float, copy=True)

    # 2C cohort
    q2_idx = [j for j, (c, _) in enumerate(queries) if batches[c] == "2C"]
    tr2 = [c for c in train_ids if batches[c] == "2C"]
    if q2_idx and len(tr2) >= 3:
        q2 = [queries[j] for j in q2_idx]
        p2 = _fit_2c_ridge(tables, tr2, train_eols, q2, ridge=0.5)
        for j, key in zip(q2_idx, q2):
            if mode == "standalone":
                out[j] = p2[key]
            # In refinement mode, keep attention29 2C (identical causal ridge)

    # 3C cohort
    q3_idx = [j for j, (c, _) in enumerate(queries) if batches[c] == "3C"]
    tr3 = [c for c in train_ids if batches[c] == "3C"]
    if not q3_idx or len(tr3) < 5:
        return np.maximum(0.0, out)

    q3 = [queries[j] for j in q3_idx]
    cut_3c = discover_regimes(tables, train_ids, batches)
    probes3 = sorted({c for c, _ in q3})
    form_est = _fit_3c_formation_models(tables, tr3, train_eols, probes3, cut_3c, seeds=seeds)
    late_pred, qsoh, _ = _fit_late_3c(tables, tr3, train_eols, q3, seeds=seeds, steps=late_steps)

    for li, (gi, (cid, t)) in enumerate(zip(q3_idx, q3)):
        f_life, f_exc, reg = form_est[cid]
        f_rul = max(0.0, f_life - t)
        soh = float(qsoh[li])
        lp = late_pred[li]
        if mode == "standalone":
            base = f_rul
            if np.isfinite(lp) and soh < 94.5:
                fade = float(np.clip((94.5 - soh) / 4.0, 0.0, 1.0))
                near = float(np.clip((100.0 - base) / 50.0, 0.0, 1.0))
                gate = 0.85 * min(1.0, fade * (1.0 + near))
                base = base + gate * (lp - base)
            out[gi] = base
        else:
            # Refinement over attention29:
            # High-V: apply TaperPatchAttn extrapolation outside support
            # Low-V: apply gentle causal running EOL average smoothing as health drops
            base = float(out[gi])
            if reg == 2:
                w_ext = (f_exc / (1.0 + f_exc)) / (1.0 + np.exp((91.0 - soh) / 1.3))
                base = base + w_ext * (f_rul - base)
            # Late trajectory cross-attention gate
            if np.isfinite(lp) and soh < 94.5:
                fade = float(np.clip((94.5 - soh) / 4.0, 0.0, 1.0))
                near = float(np.clip((100.0 - base) / 50.0, 0.0, 1.0))
                gate = 0.85 * min(1.0, fade * (1.0 + near))
                base = base + gate * (lp - base)
            out[gi] = base
    return np.maximum(0.0, out)


# =============================================================================
# MODEL 1: Regime-Aware Multi-Scale PatchTST (Pure & Physics-Anchored)
# =============================================================================
def _build_compact_patches(df: pd.DataFrame, t: int) -> np.ndarray:
    """8 multi-scale causal patches (< t): 3 formation + 5 recent."""
    hist = df.loc[df.index < t, list(COMPACT_COLS)]
    cycs = hist.index.to_numpy(dtype=int)
    vals = hist.to_numpy(dtype=float)
    bounds = [
        (5, 19), (20, 34), (35, 49),
        (t - 40, t - 31), (t - 30, t - 21), (t - 20, t - 11), (t - 10, t - 5), (t - 4, t - 1),
    ]
    rows, ends = [], []
    for a, b in bounds:
        m = (cycs >= a) & (cycs <= b)
        if m.any():
            with np.errstate(all="ignore"):
                rows.append(np.nanmedian(vals[m], axis=0))
        else:
            rows.append(np.full(vals.shape[1], np.nan, dtype=float))
        ends.append(b)
    x = np.stack(rows, axis=0)  # (8, 12)
    delta = x - x[2:3]
    end_arr = np.asarray(ends, dtype=float)
    age = np.column_stack([end_arr / 200.0, (end_arr - t) / 40.0])
    return np.concatenate([x, delta, age], axis=1)  # (8, 26)


class _PatchTSTv2(nn.Module):
    def __init__(self, in_dim: int, width: int = 16, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Linear(in_dim, width)
        self.pos = nn.Parameter(torch.randn(1, 8, width) * 0.03)
        self.reg_emb = nn.Embedding(3, width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=width, nhead=n_heads, dim_feedforward=width * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.queries = nn.Parameter(torch.randn(1, 3, width) * 0.04)
        self.readout = nn.MultiheadAttention(width, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.h_eol = nn.Linear(width, 1)
        self.h_dur = nn.Linear(width, 1)
        self.h_gate = nn.Linear(width, 1)
        for h in (self.h_eol, self.h_dur, self.h_gate):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, x: torch.Tensor, reg: torch.Tensor):
        rt = self.reg_emb(reg).unsqueeze(1)
        h = self.proj(x) + self.pos + 0.25 * rt
        for layer in self.layers:
            h = layer(h)
        q = self.queries.expand(x.size(0), -1, -1) + 0.25 * rt
        z, _ = self.readout(q, h, h, need_weights=False)
        z = self.norm(z)
        return (
            self.h_eol(z[:, 0]).squeeze(-1),
            self.h_dur(z[:, 1]).squeeze(-1),
            torch.sigmoid(self.h_gate(z[:, 2]).squeeze(-1)),
        )


def _compute_inner_oof_anchor(tables, train_ids, train_eols, batches, cut_3c, tr_q) -> np.ndarray:
    """Strictly inner-LOO formation anchor for every training query (zero leakage)."""
    anchor_map = {}
    for val_c in train_ids:
        fit = [c for c in train_ids if c != val_c]
        fit_eols = {c: train_eols[c] for c in fit}
        qs = [(c, t) for c, t in tr_q if c == val_c]
        if not qs:
            continue
        if batches[val_c] == "2C":
            fit2 = [c for c in fit if batches[c] == "2C"]
            p2 = _fit_2c_ridge(tables, fit2, fit_eols, qs, ridge=0.5)
            anchor_map.update(p2)
        else:
            fit3 = [c for c in fit if batches[c] == "3C"]
            fe = _fit_3c_formation_models(tables, fit3, fit_eols, [val_c], cut_3c, seeds=(13,))
            life = fe[val_c][0] if val_c in fe else float(np.mean([fit_eols[c] for c in fit3]))
            for c, t in qs:
                anchor_map[(c, t)] = max(0.0, life - t)
    return np.array([anchor_map[q] for q in tr_q], dtype=np.float32)


def _compute_query_anchor(tables, train_ids, train_eols, batches, cut_3c, queries) -> np.ndarray:
    out = np.zeros(len(queries), dtype=np.float32)
    q2_idx = [j for j, (c, _) in enumerate(queries) if batches[c] == "2C"]
    tr2 = [c for c in train_ids if batches[c] == "2C"]
    if q2_idx:
        q2 = [queries[j] for j in q2_idx]
        p2 = _fit_2c_ridge(tables, tr2, train_eols, q2, ridge=0.5)
        for j, k in zip(q2_idx, q2):
            out[j] = p2[k]
    q3_idx = [j for j, (c, _) in enumerate(queries) if batches[c] == "3C"]
    tr3 = [c for c in train_ids if batches[c] == "3C"]
    if q3_idx:
        probes3 = sorted({queries[j][0] for j in q3_idx})
        fe = _fit_3c_formation_models(tables, tr3, train_eols, probes3, cut_3c, seeds=(13, 33, 53))
        for j in q3_idx:
            cid, t = queries[j]
            out[j] = max(0.0, fe[cid][0] - t)
    return out


def _regime_scale(x: np.ndarray, reg: np.ndarray, eols: np.ndarray, stats=None):
    if stats is None:
        stats = {}
        for k in (0, 1, 2):
            m = reg == k
            if not m.any():
                stats[k] = dict(mu=0.0, sd=1.0, ym=0.0, ys=1.0)
                continue
            with np.errstate(all="ignore"):
                mu = np.nanmean(x[m], axis=0)
                sd = np.nanstd(x[m], axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
            yk = eols[m]
            stats[k] = dict(mu=mu, sd=sd, ym=float(yk.mean()), ys=float(max(yk.std(), 5.0)))
    out = np.zeros_like(x, dtype=np.float32)
    for k in (0, 1, 2):
        m = reg == k
        if m.any():
            z = (x[m] - stats[k]["mu"]) / stats[k]["sd"]
            out[m] = np.clip(np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
    return out, stats


def _inner_folds_strat(train_ids, batches, n_splits=4):
    by_b = {}
    for c in sorted(train_ids):
        by_b.setdefault(batches[c], []).append(c)
    folds = [[] for _ in range(n_splits)]
    for b in sorted(by_b):
        for i, c in enumerate(by_b[b]):
            folds[i % n_splits].append(c)
    return [f for f in folds if f]


def predict_patchtst_v2(
    tables: dict[str, pd.DataFrame],
    train_ids: list[str],
    train_eols: dict[str, int],
    batches: dict[str, str],
    queries: list[tuple[str, int]],
    *,
    anchored: bool = False,
    seeds: tuple[int, ...] = (11, 29, 47, 73, 101),
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 0.08,
    tail_w: float = 0.25,
    max_delta: float = 20.0,
    anchor_tr: np.ndarray | None = None,
    anchor_q: np.ndarray | None = None,
) -> np.ndarray:
    """MODEL 1: Regime-Aware Multi-Scale PatchTST (pure or physics-anchored standalone)."""
    torch.set_num_threads(1)
    cut_3c = discover_regimes(tables, train_ids, batches)
    tr_q = [(c, t) for c in train_ids for t in range(50, int(train_eols[c]), 10)]
    cid_idx = {c: i for i, c in enumerate(train_ids)}

    x_tr = np.stack([_build_compact_patches(tables[c], t) for c, t in tr_q])
    r_tr = np.array([regime_of(tables, c, batches[c], cut_3c) for c, t in tr_q], dtype=np.int64)
    t_tr = np.array([t for c, t in tr_q], dtype=np.float32)
    g_tr = np.array([_extract_gap_soh(tables, c, t)[0] for c, t in tr_q], dtype=np.float32)
    s_tr = np.array([_extract_gap_soh(tables, c, t)[1] for c, t in tr_q], dtype=np.float32)
    e_tr = np.array([train_eols[c] for c, t in tr_q], dtype=np.float32)
    y_tr = e_tr - t_tr
    c_tr = np.array([cid_idx[c] for c, t in tr_q], dtype=np.int64)

    x_q = np.stack([_build_compact_patches(tables[c], t) for c, t in queries])
    r_q = np.array([regime_of(tables, c, batches[c], cut_3c) for c, t in queries], dtype=np.int64)
    t_q = np.array([t for c, t in queries], dtype=np.float32)
    g_q = np.array([_extract_gap_soh(tables, c, t)[0] for c, t in queries], dtype=np.float32)
    s_q = np.array([_extract_gap_soh(tables, c, t)[1] for c, t in queries], dtype=np.float32)

    if anchored:
        if anchor_tr is None:
            anchor_tr = _compute_inner_oof_anchor(tables, train_ids, train_eols, batches, cut_3c, tr_q)
        if anchor_q is None:
            anchor_q = _compute_query_anchor(tables, train_ids, train_eols, batches, cut_3c, queries)
        atr_t = torch.tensor(anchor_tr, dtype=torch.float32)
        aq_t = torch.tensor(anchor_q, dtype=torch.float32)
        # Only modulate 3C when health declines or gently refine overall
        fade_tr = torch.tensor(np.clip((96.0 - s_tr) / 6.0, 0.15, 1.0) * (r_tr > 0), dtype=torch.float32)
        fade_q = torch.tensor(np.clip((96.0 - s_q) / 6.0, 0.15, 1.0) * (r_q > 0), dtype=torch.float32)

    dur_tr = np.log((y_tr + 1.0) / (g_tr + 0.2))

    # Inner CV for early stopping
    inner = _inner_folds_strat(train_ids, batches, 4)
    val_curve = np.zeros(epochs, dtype=float)
    with torch.random.fork_rng(devices=[]):
        for fi, vcells in enumerate(inner):
            vs = set(vcells)
            mv = np.array([c in vs for c, t in tr_q])
            mf = ~mv
            xf_np, st = _regime_scale(x_tr[mf], r_tr[mf], e_tr[mf])
            xv_np, _ = _regime_scale(x_tr[mv], r_tr[mv], e_tr[mv], st)
            xf, xv = torch.tensor(xf_np), torch.tensor(xv_np)
            rf, rv = torch.tensor(r_tr[mf]), torch.tensor(r_tr[mv])
            tf, tv = torch.tensor(t_tr[mf]), torch.tensor(t_tr[mv])
            gf, gv = torch.tensor(g_tr[mf]), torch.tensor(g_tr[mv])
            yf, yv = torch.tensor(y_tr[mf]), torch.tensor(y_tr[mv])
            fids = [c for c in train_ids if c not in vs]
            fm = {c: i for i, c in enumerate(fids)}
            cf = torch.tensor([fm[c] for (c, _), keep in zip(tr_q, mf) if keep], dtype=torch.long)
            ymf = torch.tensor([st[k]["ym"] for k in r_tr[mf]], dtype=torch.float32)
            ysf = torch.tensor([st[k]["ys"] for k in r_tr[mf]], dtype=torch.float32)
            ymv = torch.tensor([st[k]["ym"] for k in r_tr[mv]], dtype=torch.float32)
            ysv = torch.tensor([st[k]["ys"] for k in r_tr[mv]], dtype=torch.float32)
            dmf = torch.tensor([dur_tr[mf][r_tr[mf] == k].mean() if (r_tr[mf] == k).any() else 0.0 for k in r_tr[mf]], dtype=torch.float32)
            dsf = torch.tensor([max(dur_tr[mf][r_tr[mf] == k].std(), 0.15) if (r_tr[mf] == k).any() else 1.0 for k in r_tr[mf]], dtype=torch.float32)
            dmv = torch.tensor([dur_tr[mf][r_tr[mf] == k].mean() if (r_tr[mf] == k).any() else 0.0 for k in r_tr[mv]], dtype=torch.float32)
            dsv = torch.tensor([max(dur_tr[mf][r_tr[mf] == k].std(), 0.15) if (r_tr[mf] == k).any() else 1.0 for k in r_tr[mv]], dtype=torch.float32)

            _set_seed(seeds[fi % len(seeds)] + 3000)
            net = _PatchTSTv2(xf.shape[-1], width=16, n_heads=4, n_layers=2, dropout=0.25)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            for ep in range(epochs):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(xf, rf)
                if anchored:
                    rul_d = torch.exp((dmf + dsf * od).clamp(-3.0, 3.0)) * (gf + 0.2) - 1.0
                    delta = max_delta * torch.tanh(oe * 0.4)
                    pred = (atr_t[mf] + fade_tr[mf] * (ga * delta + (1.0 - ga) * 0.35 * (rul_d - atr_t[mf]))).clamp_min(0.0)
                else:
                    pred = ((1.0 - ga) * (ymf + ysf * oe - tf) + ga * (torch.exp((dmf + dsf * od).clamp(-3.0, 3.0)) * (gf + 0.2) - 1.0)).clamp_min(0.0)
                loss = _battery_tail_loss(pred / 10.0, yf / 10.0, cf, len(fids), beta=0.35, tail_w=tail_w)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    ve, vd, vg = net(xv, rv)
                    if anchored:
                        rul_d = torch.exp((dmv + dsv * vd).clamp(-3.0, 3.0)) * (gv + 0.2) - 1.0
                        delta = max_delta * torch.tanh(ve * 0.4)
                        vp = (atr_t[mv] + fade_tr[mv] * (vg * delta + (1.0 - vg) * 0.35 * (rul_d - atr_t[mv]))).clamp_min(0.0)
                    else:
                        vp = ((1.0 - vg) * (ymv + ysv * ve - tv) + vg * (torch.exp((dmv + dsv * vd).clamp(-3.0, 3.0)) * (gv + 0.2) - 1.0)).clamp_min(0.0)
                    ve_abs = (vp - yv).abs()
                    v_c = [ve_abs[np.array([c == vc for (c, _), keep in zip(tr_q, mv) if keep])].mean().item() for vc in vcells]
                    val_curve[ep] += np.mean(v_c) / len(inner)

    best_ep = max(4, int(np.argmin(val_curve)) + 1)
    # Full fit on training fold
    xtr_np, st = _regime_scale(x_tr, r_tr, e_tr)
    xq_np, _ = _regime_scale(x_q, r_q, np.zeros(len(queries)), st)
    xtr_t, xq_t = torch.tensor(xtr_np), torch.tensor(xq_np)
    rtr_t, rq_t = torch.tensor(r_tr), torch.tensor(r_q)
    ttr_t, tq_t = torch.tensor(t_tr), torch.tensor(t_q)
    gtr_t, gq_t = torch.tensor(g_tr), torch.tensor(g_q)
    ytr_t, ctr_t = torch.tensor(y_tr), torch.tensor(c_tr)
    ym_tr = torch.tensor([st[k]["ym"] for k in r_tr], dtype=torch.float32)
    ys_tr = torch.tensor([st[k]["ys"] for k in r_tr], dtype=torch.float32)
    ym_q = torch.tensor([st[k]["ym"] for k in r_q], dtype=torch.float32)
    ys_q = torch.tensor([st[k]["ys"] for k in r_q], dtype=torch.float32)
    dm_tr = torch.tensor([dur_tr[r_tr == k].mean() for k in r_tr], dtype=torch.float32)
    ds_tr = torch.tensor([max(dur_tr[r_tr == k].std(), 0.15) for k in r_tr], dtype=torch.float32)
    dm_q = torch.tensor([dur_tr[r_tr == k].mean() for k in r_q], dtype=torch.float32)
    ds_q = torch.tensor([max(dur_tr[r_tr == k].std(), 0.15) for k in r_q], dtype=torch.float32)

    preds = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            _set_seed(seed)
            net = _PatchTSTv2(xtr_t.shape[-1], width=16, n_heads=4, n_layers=2, dropout=0.25)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=best_ep)
            for ep in range(best_ep):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(xtr_t, rtr_t)
                if anchored:
                    rul_d = torch.exp((dm_tr + ds_tr * od).clamp(-3.0, 3.0)) * (gtr_t + 0.2) - 1.0
                    delta = max_delta * torch.tanh(oe * 0.4)
                    pred = (atr_t + fade_tr * (ga * delta + (1.0 - ga) * 0.35 * (rul_d - atr_t))).clamp_min(0.0)
                else:
                    pred = ((1.0 - ga) * (ym_tr + ys_tr * oe - ttr_t) + ga * (torch.exp((dm_tr + ds_tr * od).clamp(-3.0, 3.0)) * (gtr_t + 0.2) - 1.0)).clamp_min(0.0)
                loss = _battery_tail_loss(pred / 10.0, ytr_t / 10.0, ctr_t, len(train_ids), beta=0.35, tail_w=tail_w)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                oe, od, ga = net(xq_t, rq_t)
                if anchored:
                    rul_d = torch.exp((dm_q + ds_q * od).clamp(-3.0, 3.0)) * (gq_t + 0.2) - 1.0
                    delta = max_delta * torch.tanh(oe * 0.4)
                    pq = (aq_t + fade_q * (ga * delta + (1.0 - ga) * 0.35 * (rul_d - aq_t))).clamp_min(0.0)
                else:
                    pq = ((1.0 - ga) * (ym_q + ys_q * oe - tq_t) + ga * (torch.exp((dm_q + ds_q * od).clamp(-3.0, 3.0)) * (gq_t + 0.2) - 1.0)).clamp_min(0.0)
                preds.append(pq.numpy())
    return np.mean(preds, axis=0)


# =============================================================================
# MODEL 3: Regime-Aware Conv1D + Causal GRU + Multi-Head Self-Attention (v2)
# =============================================================================
def _build_compact_seq(df: pd.DataFrame, t: int, seq_len: int = 64) -> tuple[np.ndarray, np.ndarray]:
    hist = df.loc[df.index < t, list(COMPACT_COLS)]
    cycs = hist.index.to_numpy(dtype=int)
    vals = hist.to_numpy(dtype=float)
    if len(cycs) > seq_len:
        cycs = cycs[-seq_len:]
        vals = vals[-seq_len:]
    L = len(cycs)
    D = len(COMPACT_COLS)
    out = np.full((seq_len, D + 2), np.nan, dtype=float)
    mask = np.zeros(seq_len, dtype=bool)
    if L > 0:
        out[seq_len - L:, :D] = vals
        out[seq_len - L:, D] = cycs / 400.0
        out[seq_len - L:, D + 1] = (cycs - t) / 100.0
        mask[seq_len - L:] = True
    return out, mask


class _ConvGRUAttnv2(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 16, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.hd = hidden // n_heads
        self.conv = nn.Sequential(nn.Conv1d(in_dim, hidden, kernel_size=5), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.oproj = nn.Linear(hidden, hidden)
        self.adrop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden)
        self.pq = nn.Parameter(torch.randn(1, 1, hidden) * 0.04)
        self.pk = nn.Linear(hidden, hidden)
        self.pv = nn.Linear(hidden, hidden)
        self.reg_emb = nn.Embedding(3, hidden)
        self.h_eol = nn.Linear(hidden * 2, 1)
        self.h_dur = nn.Linear(hidden * 2, 1)
        self.h_gate = nn.Linear(hidden * 2, 1)
        for h in (self.h_eol, self.h_dur, self.h_gate):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor, reg: torch.Tensor):
        B, L, _ = seq.shape
        x = self.conv(F.pad(seq.transpose(1, 2), (4, 0))).transpose(1, 2)
        rt = self.reg_emb(reg).unsqueeze(1)
        x = x + 0.2 * rt
        h, _ = self.gru(x)
        h = self.norm1(h + x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        sc = torch.matmul(q, k.transpose(-2, -1)) / (self.hd ** 0.5)
        causal = torch.triu(torch.ones((L, L), dtype=torch.bool, device=h.device), diagonal=1)
        am = (causal[None, None] | (~mask[:, None, None, :])) & (~torch.eye(L, dtype=torch.bool, device=h.device)[None, None])
        w = self.adrop(torch.softmax(sc.masked_fill(am, -1e9), dim=-1))
        ao = self.oproj(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, self.hidden))
        h = self.norm2(h + ao * mask.unsqueeze(-1).to(h.dtype))
        pq = self.pq.expand(B, -1, -1) + 0.2 * rt
        ps = (torch.bmm(pq, self.pk(h).transpose(1, 2)) / (self.hidden ** 0.5)).masked_fill(~mask.unsqueeze(1), -1e9)
        pooled = torch.bmm(torch.softmax(ps, dim=-1), self.pv(h)).squeeze(1)
        feat = torch.cat([pooled, h[:, -1, :]], dim=-1)
        return (
            self.h_eol(feat).squeeze(-1),
            self.h_dur(feat).squeeze(-1),
            torch.sigmoid(self.h_gate(feat).squeeze(-1)),
        )


def predict_conv_gru_attn_v2(
    tables: dict[str, pd.DataFrame],
    train_ids: list[str],
    train_eols: dict[str, int],
    batches: dict[str, str],
    queries: list[tuple[str, int]],
    *,
    anchored: bool = False,
    seq_len: int = 64,
    seeds: tuple[int, ...] = (17, 41, 67, 89, 113),
    epochs: int = 70,
    lr: float = 3e-3,
    weight_decay: float = 0.08,
    tail_w: float = 0.25,
    max_delta: float = 20.0,
    anchor_tr: np.ndarray | None = None,
    anchor_q: np.ndarray | None = None,
) -> np.ndarray:
    """MODEL 3: Regime-Aware Conv1D + Causal GRU + Self-Attention (pure or anchored)."""
    torch.set_num_threads(1)
    cut_3c = discover_regimes(tables, train_ids, batches)
    tr_q = [(c, t) for c in train_ids for t in range(50, int(train_eols[c]), 10)]
    cid_idx = {c: i for i, c in enumerate(train_ids)}

    s_tr, m_tr = zip(*[_build_compact_seq(tables[c], t, seq_len=seq_len) for c, t in tr_q])
    s_tr, m_tr = np.stack(s_tr), np.stack(m_tr)
    r_tr = np.array([regime_of(tables, c, batches[c], cut_3c) for c, t in tr_q], dtype=np.int64)
    t_tr = np.array([t for c, t in tr_q], dtype=np.float32)
    g_tr = np.array([_extract_gap_soh(tables, c, t)[0] for c, t in tr_q], dtype=np.float32)
    sh_tr = np.array([_extract_gap_soh(tables, c, t)[1] for c, t in tr_q], dtype=np.float32)
    e_tr = np.array([train_eols[c] for c, t in tr_q], dtype=np.float32)
    y_tr = e_tr - t_tr
    c_tr = np.array([cid_idx[c] for c, t in tr_q], dtype=np.int64)

    s_q, m_q = zip(*[_build_compact_seq(tables[c], t, seq_len=seq_len) for c, t in queries])
    s_q, m_q = np.stack(s_q), np.stack(m_q)
    r_q = np.array([regime_of(tables, c, batches[c], cut_3c) for c, t in queries], dtype=np.int64)
    t_q = np.array([t for c, t in queries], dtype=np.float32)
    g_q = np.array([_extract_gap_soh(tables, c, t)[0] for c, t in queries], dtype=np.float32)
    sh_q = np.array([_extract_gap_soh(tables, c, t)[1] for c, t in queries], dtype=np.float32)

    if anchored:
        if anchor_tr is None:
            anchor_tr = _compute_inner_oof_anchor(tables, train_ids, train_eols, batches, cut_3c, tr_q)
        if anchor_q is None:
            anchor_q = _compute_query_anchor(tables, train_ids, train_eols, batches, cut_3c, queries)
        atr_t = torch.tensor(anchor_tr, dtype=torch.float32)
        aq_t = torch.tensor(anchor_q, dtype=torch.float32)
        fade_tr = torch.tensor(np.clip((96.0 - sh_tr) / 6.0, 0.15, 1.0) * (r_tr > 0), dtype=torch.float32)
        fade_q = torch.tensor(np.clip((96.0 - sh_q) / 6.0, 0.15, 1.0) * (r_q > 0), dtype=torch.float32)

    dur_tr = np.log((y_tr + 1.0) / (g_tr + 0.2))

    def _scale_seq(sa, ma, ra, ya, st=None):
        if st is None:
            st = {}
            for k in (0, 1, 2):
                mm = ra == k
                if not mm.any():
                    st[k] = dict(mu=0.0, sd=1.0, ym=0.0, ys=1.0)
                    continue
                sel = sa[mm][ma[mm]]
                with np.errstate(all="ignore"):
                    mu = np.nanmean(sel, axis=0)
                    sd = np.nanstd(sel, axis=0)
                mu = np.where(np.isfinite(mu), mu, 0.0)
                sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
                yk = ya[mm]
                st[k] = dict(mu=mu, sd=sd, ym=float(yk.mean()), ys=float(max(yk.std(), 5.0)))
        out = np.zeros_like(sa, dtype=np.float32)
        for k in (0, 1, 2):
            mm = ra == k
            if mm.any():
                z = (sa[mm] - st[k]["mu"][None, None, :]) / st[k]["sd"][None, None, :]
                z = np.clip(np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
                out[mm] = np.where(ma[mm, :, None], z, 0.0)
        return out, st

    inner = _inner_folds_strat(train_ids, batches, 4)
    val_curve = np.zeros(epochs, dtype=float)
    with torch.random.fork_rng(devices=[]):
        for fi, vcells in enumerate(inner):
            vs = set(vcells)
            mv = np.array([c in vs for c, t in tr_q])
            mf = ~mv
            sf_np, st = _scale_seq(s_tr[mf], m_tr[mf], r_tr[mf], e_tr[mf])
            sv_np, _ = _scale_seq(s_tr[mv], m_tr[mv], r_tr[mv], e_tr[mv], st)
            sf, sv = torch.tensor(sf_np), torch.tensor(sv_np)
            mf_t, mv_t = torch.tensor(m_tr[mf]), torch.tensor(m_tr[mv])
            rf, rv = torch.tensor(r_tr[mf]), torch.tensor(r_tr[mv])
            tf, tv = torch.tensor(t_tr[mf]), torch.tensor(t_tr[mv])
            gf, gv = torch.tensor(g_tr[mf]), torch.tensor(g_tr[mv])
            yf, yv = torch.tensor(y_tr[mf]), torch.tensor(y_tr[mv])
            fids = [c for c in train_ids if c not in vs]
            fm = {c: i for i, c in enumerate(fids)}
            cf = torch.tensor([fm[c] for (c, _), keep in zip(tr_q, mf) if keep], dtype=torch.long)
            ymf = torch.tensor([st[k]["ym"] for k in r_tr[mf]], dtype=torch.float32)
            ysf = torch.tensor([st[k]["ys"] for k in r_tr[mf]], dtype=torch.float32)
            ymv = torch.tensor([st[k]["ym"] for k in r_tr[mv]], dtype=torch.float32)
            ysv = torch.tensor([st[k]["ys"] for k in r_tr[mv]], dtype=torch.float32)
            dmf = torch.tensor([dur_tr[mf][r_tr[mf] == k].mean() if (r_tr[mf] == k).any() else 0.0 for k in r_tr[mf]], dtype=torch.float32)
            dsf = torch.tensor([max(dur_tr[mf][r_tr[mf] == k].std(), 0.15) if (r_tr[mf] == k).any() else 1.0 for k in r_tr[mf]], dtype=torch.float32)
            dmv = torch.tensor([dur_tr[mf][r_tr[mf] == k].mean() if (r_tr[mf] == k).any() else 0.0 for k in r_tr[mv]], dtype=torch.float32)
            dsv = torch.tensor([max(dur_tr[mf][r_tr[mf] == k].std(), 0.15) if (r_tr[mf] == k).any() else 1.0 for k in r_tr[mv]], dtype=torch.float32)

            _set_seed(seeds[fi % len(seeds)] + 4000)
            net = _ConvGRUAttnv2(sf.shape[-1], hidden=16, n_heads=4, dropout=0.25)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            for ep in range(epochs):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(sf, mf_t, rf)
                if anchored:
                    rul_d = torch.exp((dmf + dsf * od).clamp(-3.0, 3.0)) * (gf + 0.2) - 1.0
                    delta = max_delta * torch.tanh(oe * 0.4)
                    pred = (atr_t[mf] + fade_tr[mf] * (ga * delta + (1.0 - ga) * 0.35 * (rul_d - atr_t[mf]))).clamp_min(0.0)
                else:
                    pred = ((1.0 - ga) * (ymf + ysf * oe - tf) + ga * (torch.exp((dmf + dsf * od).clamp(-3.0, 3.0)) * (gf + 0.2) - 1.0)).clamp_min(0.0)
                loss = _battery_tail_loss(pred / 10.0, yf / 10.0, cf, len(fids), beta=0.35, tail_w=tail_w)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    ve, vd, vg = net(sv, mv_t, rv)
                    if anchored:
                        rul_d = torch.exp((dmv + dsv * vd).clamp(-3.0, 3.0)) * (gv + 0.2) - 1.0
                        delta = max_delta * torch.tanh(ve * 0.4)
                        vp = (atr_t[mv] + fade_tr[mv] * (vg * delta + (1.0 - vg) * 0.35 * (rul_d - atr_t[mv]))).clamp_min(0.0)
                    else:
                        vp = ((1.0 - vg) * (ymv + ysv * ve - tv) + vg * (torch.exp((dmv + dsv * vd).clamp(-3.0, 3.0)) * (gv + 0.2) - 1.0)).clamp_min(0.0)
                    ve_abs = (vp - yv).abs()
                    v_c = [ve_abs[np.array([c == vc for (c, _), keep in zip(tr_q, mv) if keep])].mean().item() for vc in vcells]
                    val_curve[ep] += np.mean(v_c) / len(inner)

    best_ep = max(4, int(np.argmin(val_curve)) + 1)
    str_np, st = _scale_seq(s_tr, m_tr, r_tr, e_tr)
    sq_np, _ = _scale_seq(s_q, m_q, r_q, np.zeros(len(queries)), st)
    str_t, sq_t = torch.tensor(str_np), torch.tensor(sq_np)
    mtr_t, mq_t = torch.tensor(m_tr), torch.tensor(m_q)
    rtr_t, rq_t = torch.tensor(r_tr), torch.tensor(r_q)
    ttr_t, tq_t = torch.tensor(t_tr), torch.tensor(t_q)
    gtr_t, gq_t = torch.tensor(g_tr), torch.tensor(g_q)
    ytr_t, ctr_t = torch.tensor(y_tr), torch.tensor(c_tr)
    ym_tr = torch.tensor([st[k]["ym"] for k in r_tr], dtype=torch.float32)
    ys_tr = torch.tensor([st[k]["ys"] for k in r_tr], dtype=torch.float32)
    ym_q = torch.tensor([st[k]["ym"] for k in r_q], dtype=torch.float32)
    ys_q = torch.tensor([st[k]["ys"] for k in r_q], dtype=torch.float32)
    dm_tr = torch.tensor([dur_tr[r_tr == k].mean() for k in r_tr], dtype=torch.float32)
    ds_tr = torch.tensor([max(dur_tr[r_tr == k].std(), 0.15) for k in r_tr], dtype=torch.float32)
    dm_q = torch.tensor([dur_tr[r_tr == k].mean() for k in r_q], dtype=torch.float32)
    ds_q = torch.tensor([max(dur_tr[r_tr == k].std(), 0.15) for k in r_q], dtype=torch.float32)

    preds = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            _set_seed(seed)
            net = _ConvGRUAttnv2(str_t.shape[-1], hidden=16, n_heads=4, dropout=0.25)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=best_ep)
            for ep in range(best_ep):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(str_t, mtr_t, rtr_t)
                if anchored:
                    rul_d = torch.exp((dm_tr + ds_tr * od).clamp(-3.0, 3.0)) * (gtr_t + 0.2) - 1.0
                    delta = max_delta * torch.tanh(oe * 0.4)
                    pred = (atr_t + fade_tr * (ga * delta + (1.0 - ga) * 0.35 * (rul_d - atr_t))).clamp_min(0.0)
                else:
                    pred = ((1.0 - ga) * (ym_tr + ys_tr * oe - ttr_t) + ga * (torch.exp((dm_tr + ds_tr * od).clamp(-3.0, 3.0)) * (gtr_t + 0.2) - 1.0)).clamp_min(0.0)
                loss = _battery_tail_loss(pred / 10.0, ytr_t / 10.0, ctr_t, len(train_ids), beta=0.35, tail_w=tail_w)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                oe, od, ga = net(sq_t, mq_t, rq_t)
                if anchored:
                    rul_d = torch.exp((dm_q + ds_q * od).clamp(-3.0, 3.0)) * (gq_t + 0.2) - 1.0
                    delta = max_delta * torch.tanh(oe * 0.4)
                    pq = (aq_t + fade_q * (ga * delta + (1.0 - ga) * 0.35 * (rul_d - aq_t))).clamp_min(0.0)
                else:
                    pq = ((1.0 - ga) * (ym_q + ys_q * oe - tq_t) + ga * (torch.exp((dm_q + ds_q * od).clamp(-3.0, 3.0)) * (gq_t + 0.2) - 1.0)).clamp_min(0.0)
                preds.append(pq.numpy())
    return np.mean(preds, axis=0)
