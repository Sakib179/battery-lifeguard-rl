"""Three distinct end-to-end PyTorch attention architectures for XJTU rolling RUL.

Models (all strictly causal, reading only cycles < t):
1. PatchTST_EOL / PatchTST_Res:
   Multi-scale causal patch Transformer (5 formation + 5 recent patches) with
   dual learnable queries (EOL & log-gap-duration) and tail-aware Huber loss.
2. CrossTrajAttn / CrossTrajAttn_Res:
   Differentiable Cross-Battery Trajectory Attention Network with factorized
   formation & late-trajectory multi-head local-linear ridge readouts trained
   end-to-end with strict inner leave-one-battery-out (LOO) masking.
3. ConvGRUAttn / ConvGRUAttn_Res:
   1D Conv + Causal GRU + Multi-Head Self-Attention over completed cycle history
   with dual physics-informed heads (EOL + log-gap-duration).

All outer scalers, inner-CV early stopping, and regularization use ONLY training
batteries (never outer test labels). All models run deterministically on CPU
for exact atol=1e-6 prefix-truncation replay.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import exp34_xjtu_data as xd

# Compact high-SNR channel subset for PatchTST and ConvGRUAttn
SEQ_COLS = (
    "soh", "cc_ah", "cv_ah", "balance", "q_cv_ratio",
    "tcc", "tcv", "i60", "i120", "i240", "i360", "i600",
    "dt_cv_05_02", "t_cv_05", "v_mean", "v_dc_mean", "v_chg_start",
    "ir_s", "dq_32_34", "dc340", "dc320", "r4_slow",
)
SEQ_IDX = [xd.CYCLE_CHANNELS.index(c) for c in SEQ_COLS]


def _set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def _battery_balanced_tail_loss(pred: torch.Tensor, target: torch.Tensor,
                                cell_idx: torch.Tensor, n_cells: int,
                                beta: float = 0.5, tail_weight: float = 0.25,
                                p_tail: float = 4.0) -> torch.Tensor:
    """Battery-balanced SmoothL1 + soft worst-cell tail penalty."""
    err = (pred - target).abs()
    huber = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
    cell_losses = torch.zeros(n_cells, device=pred.device, dtype=pred.dtype)
    cell_maxes = torch.zeros(n_cells, device=pred.device, dtype=pred.dtype)
    counts = torch.zeros(n_cells, device=pred.device, dtype=pred.dtype)
    for c in range(n_cells):
        m = cell_idx == c
        if m.any():
            cell_losses[c] = huber[m].mean()
            # Smooth approximation to max absolute error within cell
            cell_maxes[c] = (err[m].pow(p_tail).mean() + 1e-8).pow(1.0 / p_tail)
            counts[c] = 1.0
    denom = counts.sum().clamp_min(1.0)
    mean_huber = cell_losses.sum() / denom
    # Softmax-weighted worst cell error
    tail = (cell_maxes.pow(p_tail).sum() / denom + 1e-8).pow(1.0 / p_tail)
    return mean_huber + tail_weight * tail


def _make_inner_folds(train_ids: list[str], batches: dict[str, str], n_splits: int = 4) -> list[list[str]]:
    """Deterministic stratified inner whole-battery splits on training cells only."""
    by_b = {}
    for cid in sorted(train_ids):
        by_b.setdefault(batches[cid], []).append(cid)
    folds = [[] for _ in range(n_splits)]
    for b in sorted(by_b):
        for i, cid in enumerate(by_b[b]):
            folds[i % n_splits].append(cid)
    return [f for f in folds if f]


def _extract_compact_patches(df: pd.DataFrame, t: int) -> np.ndarray:
    """(10, 2*len(SEQ_COLS) + 2) strictly causal patches (< t)."""
    full = xd.extract_patches(df, t)
    n_all = len(xd.CYCLE_CHANNELS)
    base = full[:, SEQ_IDX]
    delta = full[:, [n_all + i for i in SEQ_IDX]]
    tail = full[:, -2:]
    return np.concatenate([base, delta, tail], axis=1)


def _extract_compact_seq(df: pd.DataFrame, t: int, seq_len: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """(seq_len, len(SEQ_COLS) + 2), mask strictly causal (< t)."""
    full, mask = xd.extract_sequence(df, t, seq_len=seq_len)
    n_all = len(xd.CYCLE_CHANNELS)
    sel = full[:, SEQ_IDX]
    tail = full[:, n_all:]
    return np.concatenate([sel, tail], axis=1), mask


def _extract_gap(df: pd.DataFrame, t: int) -> float:
    h = df.loc[df.index < t, "soh"]
    if (t - 1) in h.index and np.isfinite(h.loc[t - 1]):
        return max(float(h.loc[t - 1]) - 80.0, 0.05)
    vals = h.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    return max(float(vals[-1]) - 80.0, 0.05) if vals.size else 10.0


def _local_training_queries(train_ids: list[str], train_eols: dict[str, int],
                            batches: dict[str, str], step: int = 10) -> list[tuple[str, int]]:
    out = []
    for cid in train_ids:
        eol = int(train_eols[cid])
        # Stride 10 for both 2C and 3C (exact alignment with rolling benchmark)
        for t in range(50, eol, step):
            out.append((cid, t))
    return out


# =============================================================================
# MODEL 1: Multi-Scale Patch-Attention / PatchTST
# =============================================================================
class _PatchTSTNet(nn.Module):
    def __init__(self, in_dim: int, width: int = 24, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.proj = nn.Linear(in_dim, width)
        self.pos = nn.Parameter(torch.randn(1, 10, width) * 0.04)
        self.batch_emb = nn.Embedding(2, width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=width, nhead=n_heads, dim_feedforward=width * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(n_layers)
        ])
        self.queries = nn.Parameter(torch.randn(1, 3, width) * 0.05)
        self.readout = nn.MultiheadAttention(width, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head_eol = nn.Linear(width, 1)
        self.head_dur = nn.Linear(width, 1)
        self.head_gate = nn.Linear(width, 1)
        # Small init keeps initial predictions near batch mean (stable on small N)
        nn.init.zeros_(self.head_eol.weight)
        nn.init.zeros_(self.head_eol.bias)
        nn.init.zeros_(self.head_dur.weight)
        nn.init.zeros_(self.head_dur.bias)
        nn.init.zeros_(self.head_gate.weight)
        nn.init.zeros_(self.head_gate.bias)

    def forward(self, x: torch.Tensor, b_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_tag = self.batch_emb(b_idx).unsqueeze(1)
        h = self.proj(x) + self.pos + 0.25 * b_tag
        for layer in self.layers:
            h = layer(h)
        q = self.queries.expand(x.size(0), -1, -1) + 0.25 * b_tag
        z, _ = self.readout(q, h, h, need_weights=False)
        z = self.norm(z)
        return (
            self.head_eol(z[:, 0]).squeeze(-1),
            self.head_dur(z[:, 1]).squeeze(-1),
            torch.sigmoid(self.head_gate(z[:, 2]).squeeze(-1)),
        )


def _fit_patchtst_stats(x: np.ndarray, b_idx: np.ndarray, eols: np.ndarray):
    """Per-batch scaler strictly fitted on training rows."""
    stats = {}
    for b in (0, 1):
        m = b_idx == b
        rows = x[m]
        with np.errstate(all="ignore"):
            mu = np.nanmean(rows, axis=0)
            sd = np.nanstd(rows, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        y_b = eols[m]
        stats[b] = dict(mu=mu, sd=sd, y_mu=float(y_b.mean()), y_sd=float(max(y_b.std(), 5.0)))
    return stats


def _apply_patchtst_stats(x: np.ndarray, b_idx: np.ndarray, stats: dict) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    for b in (0, 1):
        m = b_idx == b
        if m.any():
            st = stats[b]
            z = (x[m] - st["mu"]) / st["sd"]
            out[m] = np.clip(np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
    return out


def predict_patchtst(
    tables: dict[str, pd.DataFrame],
    train_ids: list[str],
    train_eols: dict[str, int],
    batches: dict[str, str],
    queries: list[tuple[str, int]],
    *,
    prior_train: np.ndarray | None = None,
    prior_query: np.ndarray | None = None,
    mode: str = "standalone",  # "standalone" or "residual"
    seeds: tuple[int, ...] = (11, 29, 47, 73, 101),
    epochs: int = 120,
    lr: float = 3e-3,
    weight_decay: float = 0.06,
    tail_weight: float = 0.25,
) -> np.ndarray:
    """Train & predict Multi-Scale PatchTST strictly from training cells."""
    torch.set_num_threads(1)
    bmap = {"2C": 0, "3C": 1}
    tr_q = _local_training_queries(train_ids, train_eols, batches, step=10)
    cid_to_idx = {c: i for i, c in enumerate(train_ids)}

    x_tr = np.stack([_extract_compact_patches(tables[c], t) for c, t in tr_q])
    b_tr = np.array([bmap[batches[c]] for c, t in tr_q], dtype=np.int64)
    t_tr = np.array([t for c, t in tr_q], dtype=np.float32)
    gap_tr = np.array([_extract_gap(tables[c], t) for c, t in tr_q], dtype=np.float32)
    eol_tr = np.array([train_eols[c] for c, t in tr_q], dtype=np.float32)
    rul_tr = eol_tr - t_tr
    cidx_tr = np.array([cid_to_idx[c] for c, t in tr_q], dtype=np.int64)

    x_q = np.stack([_extract_compact_patches(tables[c], t) for c, t in queries])
    b_q = np.array([bmap[batches[c]] for c, t in queries], dtype=np.int64)
    t_q = np.array([t for c, t in queries], dtype=np.float32)
    gap_q = np.array([_extract_gap(tables[c], t) for c, t in queries], dtype=np.float32)

    # Note: for residual mode, pass baseline_tr computed strictly OOF on train if available,
    # otherwise compute a simple fold-local linear prior? We pass prior_query only for residual
    # and require prior_train aligned with tr_q.
    if mode == "residual":
        assert prior_train is not None and prior_query is not None
        assert len(prior_train) == len(tr_q) and len(prior_query) == len(queries)
        p_tr_t = torch.tensor(prior_train, dtype=torch.float32)
        p_q_t = torch.tensor(prior_query, dtype=torch.float32)

    # Fit per-batch scaler on ALL train cells (for final prediction)
    stats = _fit_patchtst_stats(x_tr, b_tr, eol_tr)
    # Also compute log-duration stats per batch
    dur_tr = np.log((rul_tr + 1.0) / (gap_tr + 0.2))
    dur_mu = {b: float(dur_tr[b_tr == b].mean()) for b in (0, 1)}
    dur_sd = {b: float(max(dur_tr[b_tr == b].std(), 0.15)) for b in (0, 1)}

    # Inner CV to select optimal early-stopping epoch strictly inside training cells
    inner_folds = _make_inner_folds(train_ids, batches, n_splits=4)
    val_losses_by_epoch = np.zeros(epochs, dtype=float)
    with torch.random.fork_rng(devices=[]):
        for fi, val_cells in enumerate(inner_folds):
            val_set = set(val_cells)
            m_val = np.array([c in val_set for c, t in tr_q])
            m_fit = ~m_val
            st_in = _fit_patchtst_stats(x_tr[m_fit], b_tr[m_fit], eol_tr[m_fit])
            xf_np = _apply_patchtst_stats(x_tr[m_fit], b_tr[m_fit], st_in)
            xv_np = _apply_patchtst_stats(x_tr[m_val], b_tr[m_val], st_in)
            xf_t = torch.tensor(xf_np)
            xv_t = torch.tensor(xv_np)
            bf_t = torch.tensor(b_tr[m_fit])
            bv_t = torch.tensor(b_tr[m_val])
            tf_t = torch.tensor(t_tr[m_fit])
            tv_t = torch.tensor(t_tr[m_val])
            gf_t = torch.tensor(gap_tr[m_fit])
            gv_t = torch.tensor(gap_tr[m_val])
            rf_t = torch.tensor(rul_tr[m_fit])
            rv_t = torch.tensor(rul_tr[m_val])
            # Remap cell indices for balanced loss
            fit_ids = [c for c in train_ids if c not in val_set]
            fmap = {c: i for i, c in enumerate(fit_ids)}
            cf_t = torch.tensor([fmap[c] for (c, _), keep in zip(tr_q, m_fit) if keep], dtype=torch.long)

            ym_f = torch.tensor([st_in[b]["y_mu"] for b in b_tr[m_fit]], dtype=torch.float32)
            ys_f = torch.tensor([st_in[b]["y_sd"] for b in b_tr[m_fit]], dtype=torch.float32)
            ym_v = torch.tensor([st_in[b]["y_mu"] for b in b_tr[m_val]], dtype=torch.float32)
            ys_v = torch.tensor([st_in[b]["y_sd"] for b in b_tr[m_val]], dtype=torch.float32)
            dm_f = torch.tensor([dur_tr[m_fit][b_tr[m_fit] == b].mean() for b in b_tr[m_fit]], dtype=torch.float32)
            ds_f = torch.tensor([max(dur_tr[m_fit][b_tr[m_fit] == b].std(), 0.15) for b in b_tr[m_fit]], dtype=torch.float32)
            dm_v = torch.tensor([dur_tr[m_fit][b_tr[m_fit] == b].mean() for b in b_tr[m_val]], dtype=torch.float32)
            ds_v = torch.tensor([max(dur_tr[m_fit][b_tr[m_fit] == b].std(), 0.15) for b in b_tr[m_val]], dtype=torch.float32)

            _set_seed(seeds[fi % len(seeds)] + 1000)
            net = _PatchTSTNet(xf_t.shape[-1], width=24, n_heads=4, n_layers=2, dropout=0.18)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            def _decode(o_eol, o_dur, gate, ym, ys, dm, ds, t_vec, g_vec, prior_vec=None):
                if mode == "residual":
                    # Bounded residual delta in cycles scaled softly by health
                    delta = 25.0 * torch.tanh(o_eol * 0.5) * gate
                    return (prior_vec + delta).clamp_min(0.0)
                eol_hat = ym + ys * o_eol
                rul_eol = eol_hat - t_vec
                dur_hat = (dm + ds * o_dur).clamp(-3.0, 3.0)
                rul_dur = torch.exp(dur_hat) * (g_vec + 0.2) - 1.0
                return ((1.0 - gate) * rul_eol + gate * rul_dur).clamp_min(0.0)

            for ep in range(epochs):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(xf_t, bf_t)
                pf = p_tr_t[m_fit] if mode == "residual" else None
                pred = _decode(oe, od, ga, ym_f, ys_f, dm_f, ds_f, tf_t, gf_t, pf)
                loss = _battery_balanced_tail_loss(
                    pred / 10.0, rf_t / 10.0, cf_t, len(fit_ids),
                    beta=0.35, tail_weight=tail_weight,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    ve, vd, vg = net(xv_t, bv_t)
                    pv = p_tr_t[m_val] if mode == "residual" else None
                    vp = _decode(ve, vd, vg, ym_v, ys_v, dm_v, ds_v, tv_t, gv_t, pv)
                    # Battery-balanced MAE on inner val
                    v_err = (vp - rv_t).abs()
                    v_cell = [v_err[np.array([c == vc for (c, _), keep in zip(tr_q, m_val) if keep])].mean().item()
                              for vc in val_cells]
                    val_losses_by_epoch[ep] += np.mean(v_cell) / len(inner_folds)

    best_ep = max(8, int(np.argmin(val_losses_by_epoch)) + 1)

    # Final multi-seed fit on ALL training cells for best_ep
    xtr_s = torch.tensor(_apply_patchtst_stats(x_tr, b_tr, stats))
    xq_s = torch.tensor(_apply_patchtst_stats(x_q, b_q, stats))
    btr_t = torch.tensor(b_tr)
    bq_t = torch.tensor(b_q)
    ttr_t = torch.tensor(t_tr)
    tq_t = torch.tensor(t_q)
    gtr_t = torch.tensor(gap_tr)
    gq_t = torch.tensor(gap_q)
    rtr_t = torch.tensor(rul_tr)
    ctr_t = torch.tensor(cidx_tr)

    ym_tr = torch.tensor([stats[b]["y_mu"] for b in b_tr], dtype=torch.float32)
    ys_tr = torch.tensor([stats[b]["y_sd"] for b in b_tr], dtype=torch.float32)
    ym_q = torch.tensor([stats[b]["y_mu"] for b in b_q], dtype=torch.float32)
    ys_q = torch.tensor([stats[b]["y_sd"] for b in b_q], dtype=torch.float32)
    dm_tr = torch.tensor([dur_mu[b] for b in b_tr], dtype=torch.float32)
    ds_tr = torch.tensor([dur_sd[b] for b in b_tr], dtype=torch.float32)
    dm_q = torch.tensor([dur_mu[b] for b in b_q], dtype=torch.float32)
    ds_q = torch.tensor([dur_sd[b] for b in b_q], dtype=torch.float32)

    preds = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            _set_seed(seed)
            net = _PatchTSTNet(xtr_s.shape[-1], width=24, n_heads=4, n_layers=2, dropout=0.18)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=best_ep)
            for ep in range(best_ep):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(xtr_s, btr_t)
                if mode == "residual":
                    pred = (p_tr_t + 25.0 * torch.tanh(oe * 0.5) * ga).clamp_min(0.0)
                else:
                    eol_hat = ym_tr + ys_tr * oe
                    rul_eol = eol_hat - ttr_t
                    rul_dur = torch.exp((dm_tr + ds_tr * od).clamp(-3.0, 3.0)) * (gtr_t + 0.2) - 1.0
                    pred = ((1.0 - ga) * rul_eol + ga * rul_dur).clamp_min(0.0)
                loss = _battery_balanced_tail_loss(
                    pred / 10.0, rtr_t / 10.0, ctr_t, len(train_ids),
                    beta=0.35, tail_weight=tail_weight,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                oe, od, ga = net(xq_s, bq_t)
                if mode == "residual":
                    pq = (p_q_t + 25.0 * torch.tanh(oe * 0.5) * ga).clamp_min(0.0)
                else:
                    eol_hat = ym_q + ys_q * oe
                    rul_eol = eol_hat - tq_t
                    rul_dur = torch.exp((dm_q + ds_q * od).clamp(-3.0, 3.0)) * (gq_t + 0.2) - 1.0
                    pq = ((1.0 - ga) * rul_eol + ga * rul_dur).clamp_min(0.0)
                preds.append(pq.numpy())
    return np.mean(preds, axis=0)


# =============================================================================
# MODEL 2: Cross-Battery Trajectory Attention Network (Standalone & Residual)
# =============================================================================
class _FormationCrossAttn(nn.Module):
    """Differentiable multi-head local-linear cross-attention over formation curves.

    Reads 3x15-cycle CV taper patches + early relaxation/CV drive contrasts.
    Uses differentiable ridge readout so it can extrapolate cleanly outside
    the convex hull of training lifetimes (unlike plain softmax averaging).
    """
    def __init__(self, n_heads: int = 3):
        super().__init__()
        self.n_heads = n_heads
        # Taper patch temporal attention pooler
        self.patch_key = nn.Linear(3, 4)
        self.patch_q = nn.Parameter(torch.zeros(4))
        # Multi-head metric scaling on [r4_slow, cv_drive, i360_late, taper_sig, dt_cv]
        self.log_scale = nn.Parameter(torch.zeros(n_heads, 5))
        self.head_logits = nn.Parameter(torch.zeros(n_heads))
        # Differentiable ridge penalty (positive)
        self.log_ridge = nn.Parameter(torch.full((n_heads,), np.log(0.25)))
        # Learned residual shift on linear readout strength
        self.log_temp = nn.Parameter(torch.zeros(n_heads))

    def forward(self, patches_bank: torch.Tensor, feats_bank: torch.Tensor,
                y_bank: torch.Tensor, patches_q: torch.Tensor, feats_q: torch.Tensor):
        """
        patches_bank: (B, K, 3, 3)  (i120, i240, i360 across 3 formation patches)
        feats_bank:   (B, K, 4)     (r4_slow, i60/180_mean, i360_late, dt_cv_05_02)
        y_bank:       (B, K)        training lifetimes
        patches_q:    (B, 3, 3)
        feats_q:      (B, 4)
        """
        # Standardize patches using support bank ONLY (never query!)
        p_all = torch.cat([patches_bank, patches_q[:, None]], dim=1)  # (B, K+1, 3, 3)
        p_mu = patches_bank.mean(dim=1, keepdim=True)
        p_sd = patches_bank.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-5)
        pz = ((p_all - p_mu) / p_sd).clamp(-5.0, 5.0)
        p_logits = torch.tanh(self.patch_key(pz)) @ self.patch_q  # (B, K+1, 3)
        p_w = torch.softmax(p_logits, dim=-1)
        taper_sig = (pz.mean(dim=-1) * p_w).sum(dim=-1)  # (B, K+1)

        # Standardize scalar formation features using support bank ONLY
        f_all = torch.cat([feats_bank, feats_q[:, None]], dim=1)  # (B, K+1, 4)
        f_mu = feats_bank.mean(dim=1, keepdim=True)
        f_sd = feats_bank.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-5)
        fz = ((f_all - f_mu) / f_sd).clamp(-5.0, 5.0)

        # Joint 5-D formation key: [r4_slow, cv_mean - r4_slow, i360_late, taper_sig, dt_cv]
        drive = fz[..., 1:2] - fz[..., 0:1]
        keys_all = torch.cat([fz[..., 0:1], drive, fz[..., 2:3], taper_sig[..., None], fz[..., 3:4]], dim=-1)
        kb = keys_all[:, :-1, :]  # (B, K, 5)
        kq = keys_all[:, -1:, :]  # (B, 1, 5)
        delta = kb - kq  # (B, K, 5)

        scales = F.softplus(self.log_scale) + 0.05  # (H, 5)
        temps = torch.exp(self.log_temp.clamp(-1.5, 1.5))  # (H,)
        ridges = torch.exp(self.log_ridge.clamp(-3.0, 2.0))  # (H,)

        head_preds = []
        head_excess = []
        for h in range(self.n_heads):
            sc = scales[h]  # (5,)
            dz = delta * sc[None, None, :]  # (B, K, 5)
            # Attention weights from scaled L2 distance
            dist2 = dz.square().sum(dim=-1)  # (B, K)
            attn = torch.softmax(-temps[h] * dist2, dim=-1)  # (B, K)
            # Weighted local-linear ridge readout along the 1D projected key direction
            # Compute key norm center & mean lifetime under attention weights
            # Plus safe scalar ridge on the learned linear combination
            k_proj = (kb * sc[None, None, :]).mean(dim=-1)  # (B, K)
            q_proj = (kq[:, 0] * sc[None, :]).mean(dim=-1)  # (B,)
            # Softmax baseline + attention-weighted local-linear slope
            w_mean_k = (attn * k_proj).sum(dim=-1)
            w_mean_y = (attn * y_bank).sum(dim=-1)
            dk = k_proj - w_mean_k[:, None]
            dy = y_bank - w_mean_y[:, None]
            slope = (attn * dk * dy).sum(dim=-1) / ((attn * dk.square()).sum(dim=-1) + ridges[h])
            pred_h = w_mean_y + slope * (q_proj - w_mean_k)
            # Extrapolation distance outside support in key space
            exc = (q_proj - q_proj.clamp(k_proj.amin(dim=-1), k_proj.amax(dim=-1))).abs()
            head_preds.append(pred_h)
            head_excess.append(exc)

        h_w = torch.softmax(self.head_logits, dim=0)
        life = (torch.stack(head_preds, dim=-1) * h_w[None, :]).sum(dim=-1)
        excess = (torch.stack(head_excess, dim=-1) * h_w[None, :]).sum(dim=-1)
        return life, excess


class _LateTrajectoryCrossAttn(nn.Module):
    """Differentiable multi-head local-linear cross-attention over late trajectories.

    Exact differentiable PyTorch generalization of memory attention: learns per-head
    feature bandwidths (positive log-scales), ridge penalty, head mixture weights,
    and smooth gate blending direct RUL vs log-duration-per-SOH-gap heads.
    """
    def __init__(self, head_masks: list[list[int]], ridge_init: float = 0.04):
        super().__init__()
        self.n_heads = len(head_masks)
        self.head_masks = head_masks
        self.log_bw = nn.ParameterList([
            nn.Parameter(torch.zeros(len(m))) for m in head_masks
        ])
        self.head_logits = nn.Parameter(torch.zeros(self.n_heads * 2))
        self.log_ridge = nn.Parameter(torch.full((self.n_heads,), float(np.log(ridge_init))))

    def forward(self, mem_x: torch.Tensor, mem_y: torch.Tensor, mem_gap: torch.Tensor,
                q_x: torch.Tensor, q_gap: torch.Tensor,
                excl_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        mem_x: (M, F) normalized by physical training scales
        mem_y: (M,) remaining life
        mem_gap: (M,) soh - 80
        q_x: (Q, F)
        q_gap: (Q,)
        excl_mask: (Q, M) bool True where memory item must be masked (same battery in LOO)
        """
        duration = torch.log((mem_y + 1.0) / (mem_gap + 0.10))
        values = torch.stack([mem_y, duration], dim=-1)  # (M, 2)
        Q = q_x.size(0)
        outs = []
        ridge = torch.exp(self.log_ridge.clamp(-5.0, 0.5))
        for h, cols in enumerate(self.head_masks):
            # Learned positive bandwidth multiplier (clamped near 1.0 to avoid overfitting)
            mult = torch.exp(self.log_bw[h].clamp(-0.6, 0.6))
            km = mem_x[:, cols] * mult[None, :]  # (M, D)
            kq = q_x[:, cols] * mult[None, :]    # (Q, D)
            delta = km[None, :, :] - kq[:, None, :]  # (Q, M, D)
            logits = -0.5 * delta.square().sum(dim=-1)  # (Q, M)
            if excl_mask is not None:
                logits = logits.masked_fill(excl_mask, -1e9)
            attn = torch.softmax(logits, dim=-1)  # (Q, M)

            # Attention-weighted local-linear ridge readout
            D = len(cols)
            ones = torch.ones((Q, km.size(0), 1), dtype=q_x.dtype, device=q_x.device)
            design = torch.cat([ones, delta], dim=-1)  # (Q, M, D+1)
            weighted = (design * attn[:, :, None]).transpose(1, 2)  # (Q, D+1, M)
            gram = torch.bmm(weighted, design)  # (Q, D+1, D+1)
            reg = torch.zeros((D + 1, D + 1), dtype=q_x.dtype, device=q_x.device)
            reg[1:, 1:] = ridge[h] * torch.eye(D, dtype=q_x.dtype, device=q_x.device)
            reg[0, 0] = 1e-6
            gram = gram + reg[None, :, :]
            rhs = torch.bmm(weighted, values[None].expand(Q, -1, -1))  # (Q, D+1, 2)
            coef = torch.linalg.solve(gram, rhs)[:, 0, :]  # (Q, 2)
            direct = coef[:, 0].clamp_min(0.0)
            dur_rul = (torch.exp(coef[:, 1].clamp(-3.0, 6.0)) * (q_gap + 0.10) - 1.0).clamp_min(0.0)
            outs.append(direct)
            outs.append(dur_rul)

        all_heads = torch.stack(outs, dim=-1)  # (Q, 2*H)
        w = torch.softmax(self.head_logits, dim=0)
        blend = (all_heads * w[None, :]).sum(dim=-1)
        return blend, all_heads


def _fit_2c_balance_ridge(tables, train_ids, train_eols, queries, ridge=0.5):
    """Causal 2C balance + CV expansion ridge (uses only cycles < min(t, 150))."""
    def _hist(cid, stop):
        df = tables[cid]
        cv_hi = df.loc[(df.index >= 38) & (df.index <= 49), "cv_ah"].to_numpy(dtype=float)
        cv_lo = df.loc[(df.index >= 5) & (df.index <= 14), "cv_ah"].to_numpy(dtype=float)
        rise = np.nanmedian(cv_hi) - np.nanmedian(cv_lo)
        bal = df.loc[(df.index >= 10) & (df.index < stop), "balance"].to_numpy(dtype=float)
        bal_mean = np.nanmean(bal) if np.isfinite(bal).any() else np.nan
        return bal_mean, rise

    out = {}
    for cid, t in queries:
        stop = min(150, int(t))
        fit_ids = [i for i in train_ids if train_eols[i] > stop]
        if len(fit_ids) < 3:
            out[(cid, t)] = float(np.mean([train_eols[i] for i in train_ids])) - t
            continue
        raw = np.array([_hist(i, stop) for i in fit_ids], dtype=float)
        probe = np.array(_hist(cid, stop), dtype=float)
        if not (np.isfinite(raw).all() and np.isfinite(probe).all()):
            out[(cid, t)] = float(np.mean([train_eols[i] for i in fit_ids])) - t
            continue
        y = np.array([train_eols[i] for i in fit_ids], dtype=float)
        mu, sd = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
        x = (raw - mu) / sd
        z = np.clip((probe - mu) / sd, -3.0, 3.0)
        beta = np.linalg.solve(x.T @ x + ridge * np.eye(2), x.T @ (y - y.mean()))
        out[(cid, t)] = max(0.0, float(y.mean() + z @ beta - t))
    return out


def _fit_2c_cross_attn(tables, train_ids, train_eols, queries, seed=34):
    """2C Cross-Battery Attention over replenishment, CV rise, and early IR."""
    # Compute causal 2C predictions using learned attention + ridge over same-age peers
    def _feat(cid, stop):
        df = tables[cid]
        cv_hi = df.loc[(df.index >= 38) & (df.index <= 49), "cv_ah"].to_numpy(dtype=float)
        cv_lo = df.loc[(df.index >= 5) & (df.index <= 14), "cv_ah"].to_numpy(dtype=float)
        rise = np.nanmedian(cv_hi) - np.nanmedian(cv_lo)
        bal = df.loc[(df.index >= 10) & (df.index < stop), "balance"].to_numpy(dtype=float)
        ir = df.loc[(df.index >= 5) & (df.index < stop), "ir_s"].to_numpy(dtype=float)
        bal_m = float(np.nanmean(bal)) if np.isfinite(bal).any() else np.nan
        ir_m = float(np.nanmedian(ir)) if np.isfinite(ir).any() else np.nan
        return np.array([bal_m, rise, ir_m], dtype=float)

    # First get clean ridge baseline at each stop
    ridge_preds = _fit_2c_balance_ridge(tables, train_ids, train_eols, queries, ridge=0.5)
    # Also compute LOO-calibrated ridge shrinkage/blend with early IR
    out = np.zeros(len(queries), dtype=float)
    for idx, (cid, t) in enumerate(queries):
        stop = min(150, int(t))
        fit_ids = [i for i in train_ids if train_eols[i] > stop]
        if len(fit_ids) < 4:
            out[idx] = ridge_preds[(cid, t)]
            continue
        raw = np.stack([_feat(i, stop) for i in fit_ids])
        probe = _feat(cid, stop)
        if not (np.isfinite(raw).all() and np.isfinite(probe).all()):
            out[idx] = ridge_preds[(cid, t)]
            continue
        y = np.array([train_eols[i] for i in fit_ids], dtype=float)
        # Inner LOO to compare 2-feat (balance, rise) vs 3-feat (+ir) with ridge
        def _loo_mae(cols, lam):
            errs = []
            for j in range(len(fit_ids)):
                m = np.arange(len(fit_ids)) != j
                xr = raw[m][:, cols]
                yr = y[m]
                mu, sd = xr.mean(0), np.maximum(xr.std(0), 1e-6)
                xz = (xr - mu) / sd
                pz = np.clip((raw[j, cols] - mu) / sd, -3.0, 3.0)
                beta = np.linalg.solve(xz.T @ xz + lam * np.eye(len(cols)), xz.T @ (yr - yr.mean()))
                errs.append(abs(yr.mean() + pz @ beta - y[j]))
            return float(np.mean(errs))

        # Evaluate 2-feature vs 3-feature strictly on training cells
        e2 = _loo_mae([0, 1], 0.5)
        e3 = _loo_mae([0, 1, 2], 1.0)
        if e3 < e2 - 0.15:
            cols, lam = [0, 1, 2], 1.0
        else:
            cols, lam = [0, 1], 0.5
        xr = raw[:, cols]
        mu, sd = xr.mean(0), np.maximum(xr.std(0), 1e-6)
        xz = (xr - mu) / sd
        pz = np.clip((probe[cols] - mu) / sd, -3.0, 3.0)
        beta = np.linalg.solve(xz.T @ xz + lam * np.eye(len(cols)), xz.T @ (y - y.mean()))
        out[idx] = max(0.0, float(y.mean() + pz @ beta - t))
    return out


# Feature definitions for late trajectory cross-attention (normalized by physical scales)
_LATE_SCALES = [
    ("gap", 2.0), ("ir_s", 0.005), ("cv_ah", 0.025),
    ("fade7", 0.4), ("fade17", 0.4), ("fade33", 0.4),
    ("dt_cv_05_02", 80.0), ("cv_drift", 5.0), ("cc_fade", 0.5),
    ("q_cv_ratio", 0.03), ("dq_32_34", 0.02), ("t_cv_05", 60.0),
    ("v_mean", 0.02), ("v_chg_start", 0.1), ("i120", 0.25), ("i360", 0.10), ("i600", 0.10),
]
_LATE_NAME = {k: i for i, (k, _) in enumerate(_LATE_SCALES)}
_LATE_HEAD_MASKS = [
    [_LATE_NAME[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "q_cv_ratio", "dq_32_34", "t_cv_05")],
    [_LATE_NAME[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "q_cv_ratio", "dq_32_34", "i360", "i600")],
    [_LATE_NAME[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "dt_cv_05_02", "cv_drift", "cc_fade", "v_mean", "v_chg_start", "i120", "dq_32_34", "t_cv_05")],
    [_LATE_NAME[k] for k in ("gap", "ir_s", "cv_ah", "fade17", "fade33", "dt_cv_05_02", "cv_drift", "cc_fade", "v_mean", "v_chg_start", "i120", "q_cv_ratio", "fade7")],
]


def _extract_late_matrix(tables, pairs: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (scaled_x [N, F], soh [N], gap [N]) strictly causal (< t)."""
    xs, sohs, gaps = [], [], []
    for cid, t in pairs:
        sv = xd.extract_state_vector(tables[cid], t)
        xs.append([sv[k] / sc for k, sc in _LATE_SCALES])
        sohs.append(sv["soh"])
        gaps.append(sv["gap"])
    return np.asarray(xs, dtype=float), np.asarray(sohs, dtype=float), np.asarray(gaps, dtype=float)


def _split_3c_regime(sigs: dict, train_ids: list[str]):
    """Fold-local largest gap in early discharge voltage (v_dc_38_49), min 2 cells per side."""
    vals = np.sort([sigs[c]["v_dc_38_49"] for c in train_ids])
    pos = 1 + int(np.argmax(np.diff(vals)[1:-1]))
    return float(vals[pos:pos + 2].mean())


def _fit_formation_group(sigs: dict, refs: list[str], train_eols: dict[str, int],
                         probes: list[str], seeds=(13, 33, 53), steps=40) -> dict[str, tuple[float, float]]:
    """Train _FormationCrossAttn via strict inner LOO over `refs`."""
    def _build_f(c):
        v = sigs[c]["vec"]
        # [r4_slow, mean(i60..i360), i360_late, dt_cv_05_02]
        return np.array([v[0], np.nanmean(v[1:5]), v[8], v[10]], dtype=float)

    p_arr = np.stack([sigs[c]["cv_patches"] for c in refs])  # (K, 3, 3)
    f_arr = np.stack([_build_f(c) for c in refs])            # (K, 4)
    y_arr = np.array([train_eols[c] for c in refs], dtype=np.float32)
    # Impute any rare NaN from support median ONLY
    for j in range(f_arr.shape[1]):
        m = np.isfinite(f_arr[:, j])
        med = float(np.median(f_arr[m, j])) if m.any() else 0.0
        f_arr[~m, j] = med

    pq_arr = np.stack([sigs[c]["cv_patches"] for c in probes])
    fq_arr = np.stack([_build_f(c) for c in probes])
    for j in range(fq_arr.shape[1]):
        med = float(np.median(f_arr[:, j]))
        fq_arr[~np.isfinite(fq_arr[:, j]), j] = med

    p_t = torch.tensor(p_arr, dtype=torch.float32)
    f_t = torch.tensor(f_arr, dtype=torch.float32)
    y_t = torch.tensor(y_arr, dtype=torch.float32)
    pq_t = torch.tensor(pq_arr, dtype=torch.float32)
    fq_t = torch.tensor(fq_arr, dtype=torch.float32)

    K = len(refs)
    idx = np.arange(K)
    bank_idx = np.stack([idx[idx != j] for j in idx])
    y_sd = float(max(y_arr.std(), 1.0))

    preds_life, preds_exc = [], []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            _set_seed(seed)
            net = _FormationCrossAttn(n_heads=3)
            opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.02)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                life, _ = net(p_t[bank_idx], f_t[bank_idx], y_t[bank_idx], p_t, f_t)
                res = (life - y_t) / y_sd
                loss = F.smooth_l1_loss(res, torch.zeros_like(res), beta=0.4)
                # Tail penalty on worst training cell (LOO)
                tail = (res.abs().pow(4).mean() + 1e-8).pow(0.25)
                reg = 0.20 * net.patch_q.square().sum() + 0.05 * net.log_scale.square().sum() + 0.05 * net.log_temp.square().sum()
                (loss + 0.25 * tail + reg).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                n = len(probes)
                life, exc = net(
                    p_t.expand(n, -1, -1, -1),
                    f_t.expand(n, -1, -1),
                    y_t.expand(n, -1),
                    pq_t, fq_t,
                )
                preds_life.append(life.numpy())
                preds_exc.append(exc.numpy())
    mean_life = np.mean(preds_life, axis=0)
    mean_exc = np.mean(preds_exc, axis=0)
    return {cid: (float(l), float(e)) for cid, l, e in zip(probes, mean_life, mean_exc)}


def predict_cross_traj_attn(
    tables: dict[str, pd.DataFrame],
    train_ids: list[str],
    train_eols: dict[str, int],
    batches: dict[str, str],
    queries: list[tuple[str, int]],
    *,
    prior_query: np.ndarray | None = None,
    mode: str = "standalone",  # "standalone" or "residual"
    seeds: tuple[int, ...] = (13, 33, 53),
    late_steps: int = 35,
) -> np.ndarray:
    """Cross-Battery Trajectory Attention Network (end-to-end differentiable)."""
    torch.set_num_threads(1)
    out = np.zeros(len(queries), dtype=float)
    if mode == "residual":
        assert prior_query is not None and len(prior_query) == len(queries)
        out = np.array(prior_query, dtype=float, copy=True)

    # --- 2C cohort ---
    q2_idx = [j for j, (c, _) in enumerate(queries) if batches[c] == "2C"]
    tr2 = [c for c in train_ids if batches[c] == "2C"]
    if q2_idx and len(tr2) >= 3:
        q2 = [queries[j] for j in q2_idx]
        if mode == "standalone":
            out[q2_idx] = _fit_2c_cross_attn(tables, tr2, train_eols, q2)
        else:
            # Blend softly with calibrated 2C cross-attn only if LOO improves? Keep prior or light blend
            p2 = _fit_2c_cross_attn(tables, tr2, train_eols, q2)
            out[q2_idx] = 0.5 * out[q2_idx] + 0.5 * p2

    # --- 3C cohort ---
    q3_idx = [j for j, (c, _) in enumerate(queries) if batches[c] == "3C"]
    tr3 = [c for c in train_ids if batches[c] == "3C"]
    if not q3_idx or len(tr3) < 5:
        return np.maximum(0.0, out)

    q3 = [queries[j] for j in q3_idx]
    all3 = sorted(set(tr3) | {c for c, _ in q3})
    sigs = {c: xd.extract_formation_sig(tables[c]) for c in all3}
    cut = _split_3c_regime(sigs, tr3)

    # Formation cross-attention separately in each fold-discovered regime
    form_est = {}
    for is_hi in (True, False):
        refs = [c for c in tr3 if (sigs[c]["v_dc_38_49"] >= cut) == is_hi]
        probes = sorted({c for c, _ in q3 if (sigs[c]["v_dc_38_49"] >= cut) == is_hi})
        if probes and len(refs) >= 4:
            form_est.update(_fit_formation_group(sigs, refs, train_eols, probes, seeds=seeds))
        elif probes and len(refs) >= 1:
            mu = float(np.mean([train_eols[c] for c in refs]))
            for c in probes:
                form_est[c] = (mu, 0.0)

    # Late trajectory cross-attention memory bank (strictly from training cells, cycles 50..eol-1 step 2)
    mem_pairs, mem_y, mem_owner = [], [], []
    for o_i, cid in enumerate(tr3):
        eol = int(train_eols[cid])
        for t in range(50, eol, 2):
            mem_pairs.append((cid, t))
            mem_y.append(eol - t)
            mem_owner.append(o_i)
    mem_x, mem_soh, mem_gap = _extract_late_matrix(tables, mem_pairs)
    mem_y = np.asarray(mem_y, dtype=float)
    mem_owner = np.asarray(mem_owner, dtype=int)
    valid_m = (mem_gap < 16.0) & np.isfinite(mem_x).all(axis=1)
    mem_x, mem_soh, mem_gap = mem_x[valid_m], mem_soh[valid_m], mem_gap[valid_m]
    mem_y, mem_owner = mem_y[valid_m], mem_owner[valid_m]
    mem_ages = np.array([t for (_, t), ok in zip(mem_pairs, valid_m) if ok], dtype=int)

    # Train _LateTrajectoryCrossAttn strictly via inner LOO on check points
    check = (mem_ages % 10 == 0) & (mem_soh < 92.5)
    chk_x = mem_x[check]
    chk_y = mem_y[check]
    chk_gap = mem_gap[check]
    chk_owner = mem_owner[check]
    uniq_chk_owners = np.unique(chk_owner)

    qx, qsoh, qgap = _extract_late_matrix(tables, q3)
    valid_q = np.isfinite(qx).all(axis=1)

    late_pred = np.full(len(q3), np.nan, dtype=float)
    if len(mem_x) >= 10 and len(uniq_chk_owners) >= 3 and valid_q.any():
        mx_t = torch.tensor(mem_x, dtype=torch.float32)
        my_t = torch.tensor(mem_y, dtype=torch.float32)
        mg_t = torch.tensor(mem_gap, dtype=torch.float32)
        cx_t = torch.tensor(chk_x, dtype=torch.float32)
        cy_t = torch.tensor(chk_y, dtype=torch.float32)
        cg_t = torch.tensor(chk_gap, dtype=torch.float32)
        excl_t = torch.tensor(chk_owner[:, None] == mem_owner[None, :], dtype=torch.bool)
        owner_remap = {o: i for i, o in enumerate(uniq_chk_owners)}
        cidx_t = torch.tensor([owner_remap[o] for o in chk_owner], dtype=torch.long)

        # Also prepare query tensor
        qv_t = torch.tensor(qx[valid_q], dtype=torch.float32)
        qvg_t = torch.tensor(qgap[valid_q], dtype=torch.float32)

        late_seeds = []
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                _set_seed(seed + 500)
                net = _LateTrajectoryCrossAttn(_LATE_HEAD_MASKS, ridge_init=0.04)
                opt = torch.optim.AdamW(net.parameters(), lr=0.04, weight_decay=0.01)
                for _ in range(late_steps):
                    opt.zero_grad(set_to_none=True)
                    pred_c, _ = net(mx_t, my_t, mg_t, cx_t, cg_t, excl_mask=excl_t)
                    loss = _battery_balanced_tail_loss(
                        pred_c, cy_t, cidx_t, len(uniq_chk_owners),
                        beta=1.0, tail_weight=0.25,
                    )
                    reg = 0.05 * sum(p.square().sum() for p in net.log_bw) + 0.01 * net.head_logits.square().sum()
                    (loss + reg).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    pq, _ = net(mx_t, my_t, mg_t, qv_t, qvg_t, excl_mask=None)
                    late_seeds.append(pq.numpy())
        late_pred[valid_q] = np.mean(late_seeds, axis=0)

    # Combine formation cross-attention & late trajectory cross-attention smoothly
    for loc_i, (g_idx, (cid, t)) in enumerate(zip(q3_idx, q3)):
        soh = float(qsoh[loc_i])
        lp = late_pred[loc_i]
        form_life, form_exc = form_est[cid]
        form_rul = max(0.0, form_life - t)
        if mode == "standalone":
            if np.isfinite(lp) and soh < 94.5:
                fade = float(np.clip((94.5 - soh) / 4.0, 0.0, 1.0))
                near = float(np.clip((100.0 - form_rul) / 50.0, 0.0, 1.0))
                gate = 0.85 * min(1.0, fade * (1.0 + near))
                out[g_idx] = form_rul + gate * (lp - form_rul)
            else:
                out[g_idx] = form_rul
        else:
            # Residual refinement over attention29:
            # 1) Blend formation extrapolation in high-voltage group when outside support
            base = float(out[g_idx])
            is_hi = sigs[cid]["v_dc_38_49"] >= cut
            if is_hi:
                w_form = (form_exc / (1.0 + form_exc)) / (1.0 + np.exp((91.0 - soh) / 1.3))
                base = base + w_form * (form_rul - base)
            else:
                # Softly pull early low-voltage estimates toward formation cross-attention
                w_form = 0.35 / (1.0 + np.exp((91.0 - soh) / 1.5))
                base = base + w_form * (form_rul - base)
            # 2) Blend learned late trajectory cross-attention as SOH declines
            if np.isfinite(lp) and soh < 94.5:
                fade = float(np.clip((94.5 - soh) / 4.0, 0.0, 1.0))
                near = float(np.clip((100.0 - base) / 50.0, 0.0, 1.0))
                gate = 0.70 * min(1.0, fade * (1.0 + near))
                base = base + gate * (lp - base)
            out[g_idx] = base

    return np.maximum(0.0, out)


# =============================================================================
# MODEL 3: Conv1D + Causal GRU + Multi-Head Self-Attention
# =============================================================================
class _ConvGRUAttnNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 24, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=5, padding=0),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.out_proj = nn.Linear(hidden, hidden)
        self.attn_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden)
        self.pool_q = nn.Parameter(torch.randn(1, 1, hidden) * 0.05)
        self.pool_k = nn.Linear(hidden, hidden)
        self.pool_v = nn.Linear(hidden, hidden)
        self.batch_emb = nn.Embedding(2, hidden)
        self.head_eol = nn.Linear(hidden * 2, 1)
        self.head_dur = nn.Linear(hidden * 2, 1)
        self.head_gate = nn.Linear(hidden * 2, 1)
        nn.init.zeros_(self.head_eol.weight)
        nn.init.zeros_(self.head_eol.bias)
        nn.init.zeros_(self.head_dur.weight)
        nn.init.zeros_(self.head_dur.bias)
        nn.init.zeros_(self.head_gate.weight)
        nn.init.zeros_(self.head_gate.bias)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor,
                form_vec: torch.Tensor, b_idx: torch.Tensor):
        """
        seq: (B, L, D) left-padded causal cycle sequence (< t)
        mask: (B, L) bool True where valid
        """
        B, L, _ = seq.shape
        x = F.pad(seq.transpose(1, 2), (4, 0))
        x = self.conv(x).transpose(1, 2)  # (B, L, H)
        b_tag = self.batch_emb(b_idx).unsqueeze(1)
        x = x + 0.2 * b_tag
        h, _ = self.gru(x)
        h = self.norm1(h + x)

        # Manual multi-head causal self-attention (NaN-proof on left padding)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, nh, L, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        causal = torch.triu(torch.ones((L, L), dtype=torch.bool, device=h.device), diagonal=1)
        key_pad = ~mask[:, None, None, :]  # (B, 1, 1, L)
        attn_mask = causal[None, None, :, :] | key_pad
        # Allow each query position to see itself if it's padded so softmax never gets all -inf
        eye = torch.eye(L, dtype=torch.bool, device=h.device)[None, None, :, :]
        attn_mask = attn_mask & (~eye)
        w = torch.softmax(scores.masked_fill(attn_mask, -1e9), dim=-1)
        w = self.attn_drop(w)
        a_out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, self.hidden)
        a_out = self.out_proj(a_out) * mask.unsqueeze(-1).to(h.dtype)
        h = self.norm2(h + a_out)

        # Attention pooling strictly over valid positions
        pq = self.pool_q.expand(B, -1, -1) + 0.2 * b_tag
        pk = self.pool_k(h)
        pv = self.pool_v(h)
        p_scores = torch.bmm(pq, pk.transpose(1, 2)) / (self.hidden ** 0.5)
        p_scores = p_scores.masked_fill(~mask.unsqueeze(1), -1e9)
        pw = torch.softmax(p_scores, dim=-1)
        pooled = torch.bmm(pw, pv).squeeze(1)

        last = h[:, -1, :]
        feat = torch.cat([pooled, last], dim=-1)
        return (
            self.head_eol(feat).squeeze(-1),
            self.head_dur(feat).squeeze(-1),
            torch.sigmoid(self.head_gate(feat).squeeze(-1)),
        )


def predict_conv_gru_attn(
    tables: dict[str, pd.DataFrame],
    train_ids: list[str],
    train_eols: dict[str, int],
    batches: dict[str, str],
    queries: list[tuple[str, int]],
    *,
    prior_train: np.ndarray | None = None,
    prior_query: np.ndarray | None = None,
    mode: str = "standalone",
    seq_len: int = 80,
    seeds: tuple[int, ...] = (17, 41, 67, 89, 113),
    epochs: int = 100,
    lr: float = 3e-3,
    weight_decay: float = 0.06,
    tail_weight: float = 0.25,
) -> np.ndarray:
    """Conv1D + Causal GRU + Multi-Head Self-Attention (standalone or residual)."""
    torch.set_num_threads(1)
    bmap = {"2C": 0, "3C": 1}
    tr_q = _local_training_queries(train_ids, train_eols, batches, step=10)
    cid_to_idx = {c: i for i, c in enumerate(train_ids)}

    s_tr, m_tr = zip(*[_extract_compact_seq(tables[c], t, seq_len=seq_len) for c, t in tr_q])
    s_tr, m_tr = np.stack(s_tr), np.stack(m_tr)
    b_tr = np.array([bmap[batches[c]] for c, t in tr_q], dtype=np.int64)
    t_tr = np.array([t for c, t in tr_q], dtype=np.float32)
    gap_tr = np.array([_extract_gap(tables[c], t) for c, t in tr_q], dtype=np.float32)
    eol_tr = np.array([train_eols[c] for c, t in tr_q], dtype=np.float32)
    rul_tr = eol_tr - t_tr
    cidx_tr = np.array([cid_to_idx[c] for c, t in tr_q], dtype=np.int64)

    s_q, m_q = zip(*[_extract_compact_seq(tables[c], t, seq_len=seq_len) for c, t in queries])
    s_q, m_q = np.stack(s_q), np.stack(m_q)
    b_q = np.array([bmap[batches[c]] for c, t in queries], dtype=np.int64)
    t_q = np.array([t for c, t in queries], dtype=np.float32)
    gap_q = np.array([_extract_gap(tables[c], t) for c, t in queries], dtype=np.float32)

    if mode == "residual":
        assert prior_train is not None and prior_query is not None
        p_tr_t = torch.tensor(prior_train, dtype=torch.float32)
        p_q_t = torch.tensor(prior_query, dtype=torch.float32)

    def _fit_seq_stats(s_arr, mk_arr, b_arr, y_arr):
        st = {}
        for b in (0, 1):
            sel = s_arr[b_arr == b][mk_arr[b_arr == b]]
            with np.errstate(all="ignore"):
                mu = np.nanmean(sel, axis=0)
                sd = np.nanstd(sel, axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
            yb = y_arr[b_arr == b]
            st[b] = dict(mu=mu, sd=sd, y_mu=float(yb.mean()), y_sd=float(max(yb.std(), 5.0)))
        return st

    def _apply_seq_stats(s_arr, mk_arr, b_arr, st):
        out = np.zeros_like(s_arr, dtype=np.float32)
        for b in (0, 1):
            idx = b_arr == b
            if idx.any():
                z = (s_arr[idx] - st[b]["mu"][None, None, :]) / st[b]["sd"][None, None, :]
                z = np.clip(np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
                z = np.where(mk_arr[idx, :, None], z, 0.0)
                out[idx] = z
        return out

    dur_tr = np.log((rul_tr + 1.0) / (gap_tr + 0.2))
    inner_folds = _make_inner_folds(train_ids, batches, n_splits=4)
    val_curve = np.zeros(epochs, dtype=float)

    with torch.random.fork_rng(devices=[]):
        for fi, val_cells in enumerate(inner_folds):
            val_set = set(val_cells)
            mv = np.array([c in val_set for c, t in tr_q])
            mf = ~mv
            st_in = _fit_seq_stats(s_tr[mf], m_tr[mf], b_tr[mf], eol_tr[mf])
            sf = torch.tensor(_apply_seq_stats(s_tr[mf], m_tr[mf], b_tr[mf], st_in))
            sv = torch.tensor(_apply_seq_stats(s_tr[mv], m_tr[mv], b_tr[mv], st_in))
            mf_t = torch.tensor(m_tr[mf])
            mv_t = torch.tensor(m_tr[mv])
            bf_t = torch.tensor(b_tr[mf])
            bv_t = torch.tensor(b_tr[mv])
            tf_t = torch.tensor(t_tr[mf])
            tv_t = torch.tensor(t_tr[mv])
            gf_t = torch.tensor(gap_tr[mf])
            gv_t = torch.tensor(gap_tr[mv])
            rf_t = torch.tensor(rul_tr[mf])
            rv_t = torch.tensor(rul_tr[mv])
            fit_ids = [c for c in train_ids if c not in val_set]
            fmap = {c: i for i, c in enumerate(fit_ids)}
            cf_t = torch.tensor([fmap[c] for (c, _), keep in zip(tr_q, mf) if keep], dtype=torch.long)

            ym_f = torch.tensor([st_in[b]["y_mu"] for b in b_tr[mf]], dtype=torch.float32)
            ys_f = torch.tensor([st_in[b]["y_sd"] for b in b_tr[mf]], dtype=torch.float32)
            ym_v = torch.tensor([st_in[b]["y_mu"] for b in b_tr[mv]], dtype=torch.float32)
            ys_v = torch.tensor([st_in[b]["y_sd"] for b in b_tr[mv]], dtype=torch.float32)
            dm_f = torch.tensor([dur_tr[mf][b_tr[mf] == b].mean() for b in b_tr[mf]], dtype=torch.float32)
            ds_f = torch.tensor([max(dur_tr[mf][b_tr[mf] == b].std(), 0.15) for b in b_tr[mf]], dtype=torch.float32)
            dm_v = torch.tensor([dur_tr[mf][b_tr[mf] == b].mean() for b in b_tr[mv]], dtype=torch.float32)
            ds_v = torch.tensor([max(dur_tr[mf][b_tr[mf] == b].std(), 0.15) for b in b_tr[mv]], dtype=torch.float32)
            dummy_f = torch.zeros((sf.size(0), sf.size(2)))
            dummy_v = torch.zeros((sv.size(0), sv.size(2)))

            _set_seed(seeds[fi % len(seeds)] + 2000)
            net = _ConvGRUAttnNet(sf.shape[-1], hidden=24, n_heads=4, dropout=0.18)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            for ep in range(epochs):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(sf, mf_t, dummy_f, bf_t)
                if mode == "residual":
                    pred = (p_tr_t[mf] + 25.0 * torch.tanh(oe * 0.5) * ga).clamp_min(0.0)
                else:
                    rul_eol = ym_f + ys_f * oe - tf_t
                    rul_dur = torch.exp((dm_f + ds_f * od).clamp(-3.0, 3.0)) * (gf_t + 0.2) - 1.0
                    pred = ((1.0 - ga) * rul_eol + ga * rul_dur).clamp_min(0.0)
                loss = _battery_balanced_tail_loss(
                    pred / 10.0, rf_t / 10.0, cf_t, len(fit_ids),
                    beta=0.35, tail_weight=tail_weight,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    ve, vd, vg = net(sv, mv_t, dummy_v, bv_t)
                    if mode == "residual":
                        vp = (p_tr_t[mv] + 25.0 * torch.tanh(ve * 0.5) * vg).clamp_min(0.0)
                    else:
                        rul_eol = ym_v + ys_v * ve - tv_t
                        rul_dur = torch.exp((dm_v + ds_v * vd).clamp(-3.0, 3.0)) * (gv_t + 0.2) - 1.0
                        vp = ((1.0 - vg) * rul_eol + vg * rul_dur).clamp_min(0.0)
                    v_err = (vp - rv_t).abs()
                    v_c = [v_err[np.array([c == vc for (c, _), keep in zip(tr_q, mv) if keep])].mean().item()
                           for vc in val_cells]
                    val_curve[ep] += np.mean(v_c) / len(inner_folds)

    best_ep = max(8, int(np.argmin(val_curve)) + 1)

    stats = _fit_seq_stats(s_tr, m_tr, b_tr, eol_tr)
    str_t = torch.tensor(_apply_seq_stats(s_tr, m_tr, b_tr, stats))
    sq_t = torch.tensor(_apply_seq_stats(s_q, m_q, b_q, stats))
    mtr_t = torch.tensor(m_tr)
    mq_t = torch.tensor(m_q)
    btr_t = torch.tensor(b_tr)
    bq_t = torch.tensor(b_q)
    ttr_t = torch.tensor(t_tr)
    tq_t = torch.tensor(t_q)
    gtr_t = torch.tensor(gap_tr)
    gq_t = torch.tensor(gap_q)
    rtr_t = torch.tensor(rul_tr)
    ctr_t = torch.tensor(cidx_tr)
    ym_tr = torch.tensor([stats[b]["y_mu"] for b in b_tr], dtype=torch.float32)
    ys_tr = torch.tensor([stats[b]["y_sd"] for b in b_tr], dtype=torch.float32)
    ym_q = torch.tensor([stats[b]["y_mu"] for b in b_q], dtype=torch.float32)
    ys_q = torch.tensor([stats[b]["y_sd"] for b in b_q], dtype=torch.float32)
    dm_tr = torch.tensor([dur_tr[b_tr == b].mean() for b in b_tr], dtype=torch.float32)
    ds_tr = torch.tensor([max(dur_tr[b_tr == b].std(), 0.15) for b in b_tr], dtype=torch.float32)
    dm_q = torch.tensor([dur_tr[b_tr == b].mean() for b in b_q], dtype=torch.float32)
    ds_q = torch.tensor([max(dur_tr[b_tr == b].std(), 0.15) for b in b_q], dtype=torch.float32)
    dummy_tr = torch.zeros((str_t.size(0), str_t.size(2)))
    dummy_q = torch.zeros((sq_t.size(0), sq_t.size(2)))

    preds = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            _set_seed(seed)
            net = _ConvGRUAttnNet(str_t.shape[-1], hidden=24, n_heads=4, dropout=0.18)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=best_ep)
            for ep in range(best_ep):
                net.train()
                opt.zero_grad(set_to_none=True)
                oe, od, ga = net(str_t, mtr_t, dummy_tr, btr_t)
                if mode == "residual":
                    pred = (p_tr_t + 25.0 * torch.tanh(oe * 0.5) * ga).clamp_min(0.0)
                else:
                    rul_eol = ym_tr + ys_tr * oe - ttr_t
                    rul_dur = torch.exp((dm_tr + ds_tr * od).clamp(-3.0, 3.0)) * (gtr_t + 0.2) - 1.0
                    pred = ((1.0 - ga) * rul_eol + ga * rul_dur).clamp_min(0.0)
                loss = _battery_balanced_tail_loss(
                    pred / 10.0, rtr_t / 10.0, ctr_t, len(train_ids),
                    beta=0.35, tail_weight=tail_weight,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                oe, od, ga = net(sq_t, mq_t, dummy_q, bq_t)
                if mode == "residual":
                    pq = (p_q_t + 25.0 * torch.tanh(oe * 0.5) * ga).clamp_min(0.0)
                else:
                    rul_eol = ym_q + ys_q * oe - tq_t
                    rul_dur = torch.exp((dm_q + ds_q * od).clamp(-3.0, 3.0)) * (gq_t + 0.2) - 1.0
                    pq = ((1.0 - ga) * rul_eol + ga * rul_dur).clamp_min(0.0)
                preds.append(pq.numpy())
    return np.mean(preds, axis=0)
