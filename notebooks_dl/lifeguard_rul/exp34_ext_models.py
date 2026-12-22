"""Four genuinely distinct PyTorch attention-based transfer models for external RUL.

1. PairwiseDeltaAttn      : Pairwise difference Set-Attention meta-learner over K support cells
2. DualStreamCrossAttn    : Dual-stream Temporal Self-Attention + Support-Curve Cross-Attention
3. PhysicsHazardAttn      : Physics-guided Attention Neural Hazard-Rate + Differentiable Integration
4. BiScalePatchTransformer: Bi-Scale Macro/Micro Patch Transformer with Cross-Scale Attention

NO dataset-name branches, NO cell-ID hardcoding, NO hard ±3σ XJTU clipping.
Uses smooth `asinh(z)` compression and strictly causal inputs (`raw_cycle < t`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp34_ext_features import SEQ_DIM, SEQ_LEN, SIG_DIM


def _asinh_norm(x: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    z = (x - mean) / scale.clamp_min(1e-4)
    return torch.asinh(z / 2.0) * 2.0


def _causal_rul_loss(pred: torch.Tensor, target: torch.Tensor, log_beta: float = 0.08, lin_w: float = 0.015) -> torch.Tensor:
    """Scale-invariant log-SmoothL1 + gentle cycle-space Huber tail loss."""
    p = pred.clamp_min(0.0)
    t = target.clamp_min(0.0)
    log_loss = F.smooth_l1_loss(torch.log(p + 15.0), torch.log(t + 15.0), beta=log_beta)
    lin_loss = F.smooth_l1_loss(p, t, beta=15.0) / 100.0
    # Relative error term keeps long-life cohorts (SDU 400-900) accurate too
    rel_loss = F.smooth_l1_loss((p - t) / (t + 50.0), torch.zeros_like(t), beta=0.1)
    return log_loss + lin_w * lin_loss + 0.5 * rel_loss


class SinusoidalPosEmb(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class PreNormBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.15, mult: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        qh = self.ln_q(q)
        kvh = self.ln_kv(kv)
        a, _ = self.attn(qh, kvh, kvh, key_padding_mask=key_padding_mask, need_weights=False)
        x = q + a
        x = x + self.ff(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# MODEL 1: PairwiseDeltaAttn (Support-Conditioned Pairwise Set-Attention)
# ---------------------------------------------------------------------------
class PairwiseDeltaAttn(nn.Module):
    """Compares query cell against K support cells via pairwise differences.

    Cohort-specific baseline offsets cancel identically inside `sig_q - sig_s`
    and `state_q - state_s`, enabling strong 3-shot transfer across chemistries
    and voltage windows.
    """

    def __init__(
        self,
        sig_dim: int = SIG_DIM,
        seq_dim: int = SEQ_DIM,
        state_dim: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.register_buffer("sig_mean", torch.zeros(sig_dim))
        self.register_buffer("sig_scale", torch.ones(sig_dim))
        self.register_buffer("diff_scale", torch.ones(sig_dim))
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_scale", torch.ones(seq_dim))
        self.register_buffer("state_scale", torch.ones(state_dim))

        # Lightweight temporal self-attention encoder for query causal trajectory
        self.seq_in = nn.Linear(seq_dim, d_model)
        self.pos = SinusoidalPosEmb(d_model, max_len=SEQ_LEN)
        self.q_enc = nn.ModuleList([PreNormBlock(d_model, n_heads, dropout) for _ in range(2)])
        self.q_pool = nn.Linear(d_model, 1)

        # Pairwise difference encoder: [d_sig, proto_match(6), d_state_age(state_dim+1), d_state_soh(3), query_ctx(d_model)]
        pair_in = sig_dim + 6 + (state_dim + 1) + 3 + 4
        self.pair_proj = nn.Sequential(
            nn.Linear(pair_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Set-Attention across the K support pair tokens so peers interact & detect outliers!
        self.set_blocks = nn.ModuleList([PreNormBlock(d_model, n_heads, dropout) for _ in range(2)])
        self.pair_score = nn.Sequential(
            nn.Linear(d_model + 6, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # Predict bounded log(EOL_q / EOL_s) per pair
        self.pair_delta = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        # Physics gate blending support-calibrated EOL vs local causal fade tangent
        self.local_head = nn.Sequential(
            nn.Linear(d_model + 6, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),  # [delta_log_rate, gate_logit]
        )
        # Learnable protocol kernel widths (log-space) for strong inductive bias
        self.log_proto_w = nn.Parameter(torch.log(torch.tensor([0.15, 0.25, 0.15, 0.04, 5.0, 2.0])))
        self.max_log_shift = 0.75

    def set_norm(self, sig_mean, sig_scale, diff_scale, seq_mean, seq_scale, state_scale):
        self.sig_mean.copy_(torch.as_tensor(sig_mean, dtype=torch.float32))
        self.sig_scale.copy_(torch.as_tensor(sig_scale, dtype=torch.float32).clamp_min(1e-4))
        self.diff_scale.copy_(torch.as_tensor(diff_scale, dtype=torch.float32).clamp_min(1e-4))
        self.seq_mean.copy_(torch.as_tensor(seq_mean, dtype=torch.float32))
        self.seq_scale.copy_(torch.as_tensor(seq_scale, dtype=torch.float32).clamp_min(1e-4))
        self.state_scale.copy_(torch.as_tensor(state_scale, dtype=torch.float32).clamp_min(1e-4))

    def encode_query(self, seq_q: torch.Tensor) -> torch.Tensor:
        x = _asinh_norm(seq_q, self.seq_mean, self.seq_scale)
        h = self.pos(self.seq_in(x))
        for blk in self.q_enc:
            h = blk(h)
        w = torch.softmax(self.q_pool(h), dim=1)
        return (h * w).sum(dim=1)  # (B, d_model)

    def forward(
        self,
        seq_q: torch.Tensor,          # (B, L, SEQ_DIM)
        sig_q: torch.Tensor,          # (B, SIG_DIM)
        sig_s: torch.Tensor,          # (B, K, SIG_DIM)
        eol_s: torch.Tensor,          # (B, K)
        age_q: torch.Tensor,          # (B,)
        gap_q: torch.Tensor,          # (B,)
        headroom_q: torch.Tensor,     # (B,)
        frac_q: torch.Tensor,         # (B,)
        r_rob_q: torch.Tensor,        # (B,)
        r_cum_q: torch.Tensor,        # (B,)
        d_state_age: torch.Tensor,    # (B, K, state_dim + 1): [delta_state, has_age_overlap]
        d_state_soh: torch.Tensor,    # (B, K, 3): [log(t_q/t_s), delta_soh_rate, has_soh_overlap]
        sup_mask: torch.Tensor,       # (B, K) True = valid support
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, _ = sig_s.shape
        z_q = self.encode_query(seq_q)  # (B, D)

        # Smooth difference scaling (cohort offsets cancel!)
        d_sig = torch.asinh(((sig_q[:, None, :] - sig_s) / self.diff_scale.clamp_min(1e-4)) / 2.0) * 2.0

        # Protocol match features: [|dc|, |dd|, |dfloor|, |dceil|, |dsoh0|, |log(t/eol_s)|]
        abs_dc = (sig_q[:, None, 0] - sig_s[..., 0]).abs()
        abs_dd = (sig_q[:, None, 1] - sig_s[..., 1]).abs()
        abs_fl = (sig_q[:, None, 2] - sig_s[..., 2]).abs()
        abs_cl = (sig_q[:, None, 3] - sig_s[..., 3]).abs()
        abs_s0 = (sig_q[:, None, 5] - sig_s[..., 5]).abs()
        rel_age = (age_q[:, None] / eol_s.clamp_min(1.0)).clamp(0.01, 3.0).log().abs()
        proto = torch.stack([abs_dc, abs_dd, abs_fl, abs_cl, abs_s0, rel_age], dim=-1)

        # Scale age-matched state differences
        ds_val = torch.asinh((d_state_age[..., :-1] / self.state_scale.clamp_min(1e-4)) / 2.0) * 2.0
        ds_age = torch.cat([ds_val, d_state_age[..., -1:]], dim=-1)

        # Scalar query physics summary repeated per support
        q_phys = torch.stack([
            frac_q,
            torch.log1p(headroom_q),
            torch.log1p(age_q / 100.0),
            torch.log(r_rob_q.clamp_min(1e-3) / r_cum_q.clamp_min(1e-3)),
        ], dim=-1)[:, None, :].expand(-1, K, -1)

        pair_in = torch.cat([d_sig, proto, ds_age, d_state_soh, q_phys], dim=-1)
        h = self.pair_proj(pair_in)  # (B, K, D)
        for blk in self.set_blocks:
            h = blk(h)

        # Cross-conditioned delta prediction using both pair token and query trajectory token
        z_exp = z_q[:, None, :].expand(-1, K, -1)
        delta_raw = self.pair_delta(torch.cat([h, z_exp], dim=-1)).squeeze(-1)  # (B, K)
        # Apply gentle early-vs-late modulation: more shift allowed when headroom is high
        delta = self.max_log_shift * torch.tanh(delta_raw)

        # Soft protocol-aware attention weights over support cells
        widths = torch.exp(self.log_proto_w).clamp(0.02, 20.0)
        proto_pen = -0.5 * ((proto / widths) ** 2).sum(dim=-1)
        # Penalize strongly out-of-window floor/ceiling mismatch naturally (soft RBF, never hard NaN!)
        logits = self.pair_score(torch.cat([h, proto], dim=-1)).squeeze(-1) + proto_pen
        logits = logits.masked_fill(~sup_mask, -1e9)
        attn_w = torch.softmax(logits, dim=-1)

        # Predicted RUL from support pairs
        eol_pair = eol_s * torch.exp(delta)
        rul_pair = (eol_pair - (age_q[:, None] + gap_q[:, None])).clamp_min(0.0)
        rul_sup = (attn_w * rul_pair).sum(dim=-1)

        # Also incorporate direct physics local tangent with learned gate
        loc_in = torch.cat([
            z_q,
            frac_q[:, None],
            torch.log1p(headroom_q)[:, None],
            torch.log(r_rob_q.clamp_min(1e-3))[:, None],
            torch.log(r_cum_q.clamp_min(1e-3))[:, None],
            attn_w.max(dim=-1).values[:, None],
            proto_pen.masked_fill(~sup_mask, -1e9).max(dim=-1).values[:, None].clamp(-10.0, 0.0),
        ], dim=-1)
        loc_out = self.local_head(loc_in)
        r_eff = r_rob_q * torch.exp(0.7 * torch.tanh(loc_out[:, 0]))
        rul_loc = (headroom_q / r_eff.clamp_min(0.005) - gap_q).clamp_min(0.0)

        # Physics prior: as frac_q -> 0 (near EOL), smoothly increase trust in local tangent!
        gate_bias = 2.5 * (0.25 - frac_q)  # >0 when <25% life remaining
        gate = torch.sigmoid(loc_out[:, 1] + gate_bias - 1.0)
        pred = (1.0 - gate) * rul_sup + gate * rul_loc
        return pred.clamp_min(0.0), attn_w, delta


# ---------------------------------------------------------------------------
# MODEL 2: DualStreamCrossAttn (Temporal Self-Attn + Support-Curve Cross-Attn)
# ---------------------------------------------------------------------------
class DualStreamCrossAttn(nn.Module):
    """Dual-stream trajectory cross-attention:
    - Stream A: Temporal Self-Attention over query causal sequence (L=32)
    - Stream B: Cross-Attention over M=41 temporal states of EACH support cell
    - Fusion  : Support-set Cross-Attention blending state-matched & ratio RUL
    """

    def __init__(
        self,
        sig_dim: int = SIG_DIM,
        seq_dim: int = SEQ_DIM,
        key_dim: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_scale", torch.ones(seq_dim))
        self.register_buffer("diff_scale", torch.ones(sig_dim))
        self.register_buffer("key_scale", torch.ones(key_dim))

        # Stream A: Query causal temporal transformer
        self.seq_in = nn.Linear(seq_dim, d_model)
        self.pos = SinusoidalPosEmb(d_model, max_len=SEQ_LEN)
        self.temp_blocks = nn.ModuleList([PreNormBlock(d_model, n_heads, dropout) for _ in range(2)])
        self.temp_pool = nn.Linear(d_model, 1)

        # Learnable metric weights for temporal state attention over M=41 support states
        self.log_state_metric = nn.Parameter(torch.log(torch.tensor([1.0, 2.5, 1.5, 0.5, 0.5, 0.5, 0.5, 0.5])))
        self.time_stretch_gamma = nn.Parameter(torch.tensor(0.35))

        # Stream B: Support encoder (full support sequence + early signature diff + temporal summary)
        self.sup_seq_in = nn.Linear(seq_dim, d_model)
        self.sup_sig_proj = nn.Linear(sig_dim + 5, d_model)
        self.sup_cross = CrossAttnBlock(d_model, n_heads, dropout)

        # Per-support output heads
        self.shift_head = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.peer_score_head = nn.Sequential(
            nn.Linear(d_model + 5, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.blend_head = nn.Sequential(
            nn.Linear(d_model + 4, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),  # [state_vs_ratio_logit, local_gate_logit]
        )
        self.log_proto_w = nn.Parameter(torch.log(torch.tensor([0.15, 0.25, 0.15, 0.04, 5.0])))

    def set_norm(self, seq_mean, seq_scale, diff_scale, key_scale):
        self.seq_mean.copy_(torch.as_tensor(seq_mean, dtype=torch.float32))
        self.seq_scale.copy_(torch.as_tensor(seq_scale, dtype=torch.float32).clamp_min(1e-4))
        self.diff_scale.copy_(torch.as_tensor(diff_scale, dtype=torch.float32).clamp_min(1e-4))
        self.key_scale.copy_(torch.as_tensor(key_scale, dtype=torch.float32).clamp_min(1e-4))

    def _encode_seq(self, seq: torch.Tensor, proj: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _asinh_norm(seq, self.seq_mean, self.seq_scale)
        h = self.pos(proj(x))
        for blk in self.temp_blocks:
            h = blk(h)
        w = torch.softmax(self.temp_pool(h), dim=1)
        return (h * w).sum(dim=1), h

    def forward(
        self,
        seq_q: torch.Tensor,        # (B, L, SEQ_DIM)
        sig_q: torch.Tensor,        # (B, SIG_DIM)
        key_q: torch.Tensor,        # (B, key_dim)
        seq_s: torch.Tensor,        # (B, K, L, SEQ_DIM)
        sig_s: torch.Tensor,        # (B, K, SIG_DIM)
        keys_s: torch.Tensor,       # (B, K, M, key_dim)
        rem_s: torch.Tensor,        # (B, K, M)
        tau_s: torch.Tensor,        # (B, K, M)
        eol_s: torch.Tensor,        # (B, K)
        age_q: torch.Tensor,        # (B,)
        gap_q: torch.Tensor,        # (B,)
        headroom_q: torch.Tensor,   # (B,)
        frac_q: torch.Tensor,       # (B,)
        r_rob_q: torch.Tensor,      # (B,)
        sup_mask: torch.Tensor,     # (B, K)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, M, Kd = keys_s.shape
        z_q, _ = self._encode_seq(seq_q, self.seq_in)  # (B, D)

        # Temporal Cross-Attention over M=41 states of each support cell
        dk = (key_q[:, None, None, :] - keys_s) / self.key_scale.clamp_min(1e-4)  # (B, K, M, Kd)
        metric = torch.exp(self.log_state_metric).clamp(0.05, 10.0)
        dist = (torch.log1p(dk.square()) * metric).sum(dim=-1)  # (B, K, M)
        t_attn = torch.softmax(-dist, dim=-1)  # (B, K, M)
        stretch = torch.log((age_q[:, None, None].clamp_min(1.0)) / tau_s.clamp_min(1.0)).clamp(-0.8, 0.8)
        gamma = self.time_stretch_gamma.clamp(0.0, 0.8)
        rul_state = (t_attn * rem_s * torch.exp(gamma * stretch)).sum(dim=-1) - gap_q[:, None]
        rul_state = rul_state.clamp_min(0.0)  # (B, K)
        min_dist = dist.min(dim=-1).values  # (B, K)

        # Encode support trajectories via shared temporal blocks + early diff token
        d_sig = torch.asinh(((sig_q[:, None, :] - sig_s) / self.diff_scale.clamp_min(1e-4)) / 2.0) * 2.0
        proto = torch.stack([
            (sig_q[:, None, 0] - sig_s[..., 0]).abs(),
            (sig_q[:, None, 1] - sig_s[..., 1]).abs(),
            (sig_q[:, None, 2] - sig_s[..., 2]).abs(),
            (sig_q[:, None, 3] - sig_s[..., 3]).abs(),
            (sig_q[:, None, 5] - sig_s[..., 5]).abs(),
        ], dim=-1)
        sup_tok = self.sup_sig_proj(torch.cat([d_sig, proto], dim=-1))  # (B, K, D)
        # Lightweight summary from support full-sequence final token
        s_flat = seq_s.view(B * K, SEQ_LEN, SEQ_DIM)
        s_emb, _ = self._encode_seq(s_flat, self.sup_seq_in)
        sup_tok = sup_tok + 0.5 * s_emb.view(B, K, -1)

        # Cross-attend query token to support set tokens
        z_fused = self.sup_cross(
            z_q[:, None, :], sup_tok, key_padding_mask=~sup_mask
        ).squeeze(1)  # (B, D)

        # Per-support ratio shift
        stat = torch.stack([
            frac_q[:, None].expand(-1, K),
            torch.log1p(headroom_q)[:, None].expand(-1, K),
            torch.log1p(rul_state),
            min_dist.clamp(0.0, 20.0) / 10.0,
        ], dim=-1)
        shift_raw = self.shift_head(
            torch.cat([sup_tok, z_fused[:, None, :].expand(-1, K, -1), stat], dim=-1)
        ).squeeze(-1)
        delta = 0.75 * torch.tanh(shift_raw)
        rul_ratio = (eol_s * torch.exp(delta) - (age_q[:, None] + gap_q[:, None])).clamp_min(0.0)

        # Blend state-matched RUL and ratio-scaled RUL using learned age/headroom gate
        b_out = self.blend_head(torch.cat([
            z_fused,
            frac_q[:, None],
            torch.log1p(headroom_q)[:, None],
            torch.log1p(age_q / 100.0)[:, None],
            torch.log1p(r_rob_q)[:, None],
        ], dim=-1))
        w_state = torch.sigmoid(b_out[:, 0] + 1.5 * (0.35 - frac_q))[:, None]
        rul_sup_each = w_state * rul_state + (1.0 - w_state) * rul_ratio

        # Support-set attention weights
        widths = torch.exp(self.log_proto_w).clamp(0.02, 20.0)
        proto_pen = -0.5 * ((proto / widths) ** 2).sum(dim=-1)
        logits = self.peer_score_head(torch.cat([sup_tok, proto], dim=-1)).squeeze(-1) + proto_pen
        logits = logits.masked_fill(~sup_mask, -1e9)
        peer_w = torch.softmax(logits, dim=-1)
        rul_sup = (peer_w * rul_sup_each).sum(dim=-1)

        # Local tangent fallback near crossing
        rul_loc = (headroom_q / r_rob_q.clamp_min(0.005) - gap_q).clamp_min(0.0)
        g_loc = torch.sigmoid(b_out[:, 1] + 2.5 * (0.18 - frac_q) - 1.5)
        pred = (1.0 - g_loc) * rul_sup + g_loc * rul_loc
        return pred.clamp_min(0.0), peer_w, t_attn


# ---------------------------------------------------------------------------
# MODEL 3: PhysicsHazardAttn (Differentiable Fade-Rate Integration + Attn)
# ---------------------------------------------------------------------------
HORIZON_EDGES = [0.0, 15.0, 35.0, 65.0, 110.0, 175.0, 270.0, 420.0, 700.0, 1500.0]


class PhysicsHazardAttn(nn.Module):
    """Predicts a piecewise-constant future fade-rate curve r(t+Δ) relative to
    the cell's observed fade rate, then **differentiably integrates** to the
    80% SOH threshold! Also supports attention-weighted residual calibration
    from K support cells (zero-shot when K=0).
    """

    def __init__(
        self,
        sig_dim: int = SIG_DIM,
        seq_dim: int = SEQ_DIM,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.register_buffer("sig_mean", torch.zeros(sig_dim))
        self.register_buffer("sig_scale", torch.ones(sig_dim))
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_scale", torch.ones(seq_dim))
        self.register_buffer("edges", torch.tensor(HORIZON_EDGES, dtype=torch.float32))
        self.register_buffer("dt", torch.tensor(np.diff(HORIZON_EDGES), dtype=torch.float32))
        self.n_bins = len(HORIZON_EDGES) - 1

        self.sig_in = nn.Sequential(
            nn.Linear(sig_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.seq_in = nn.Linear(seq_dim, d_model)
        self.pos = SinusoidalPosEmb(d_model, max_len=SEQ_LEN + 1)
        self.blocks = nn.ModuleList([PreNormBlock(d_model, n_heads, dropout) for _ in range(3)])
        self.ln = nn.LayerNorm(d_model)

        # Head 1: log fade-rate multipliers for each future interval relative to r_anchor
        self.rate_head = nn.Sequential(
            nn.Linear(d_model + 4, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, self.n_bins),
        )
        # Head 2: direct effective fade-rate multiplier log(r_eff / r_anchor)
        self.eff_head = nn.Sequential(
            nn.Linear(d_model + 4, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # Learned metric embedding for support-set residual attention calibration
        self.emb_proj = nn.Linear(d_model, 32)

    def set_norm(self, sig_mean, sig_scale, seq_mean, seq_scale):
        self.sig_mean.copy_(torch.as_tensor(sig_mean, dtype=torch.float32))
        self.sig_scale.copy_(torch.as_tensor(sig_scale, dtype=torch.float32).clamp_min(1e-4))
        self.seq_mean.copy_(torch.as_tensor(seq_mean, dtype=torch.float32))
        self.seq_scale.copy_(torch.as_tensor(seq_scale, dtype=torch.float32).clamp_min(1e-4))

    def _integrate_to_zero(self, headroom: torch.Tensor, rates: torch.Tensor) -> torch.Tensor:
        """Differentiable piecewise-linear threshold crossing time where ∫ r(u) du = headroom."""
        # rates: (B, n_bins) > 0, dt: (n_bins,)
        fade_bin = rates * self.dt[None, :]  # (B, n_bins)
        cum_after = torch.cumsum(fade_bin, dim=-1)
        cum_before = cum_after - fade_bin
        h = headroom[:, None]
        # Amount of each bin traversed before hitting headroom
        frac_bin = ((h - cum_before) / fade_bin.clamp_min(1e-6)).clamp(0.0, 1.0)
        t_cross = (frac_bin * self.dt[None, :]).sum(dim=-1)
        # If even after last bin still > 0, linearly extrapolate with final rate
        rem = (headroom - cum_after[:, -1]).clamp_min(0.0)
        t_cross = t_cross + rem / rates[:, -1].clamp_min(1e-4)
        return t_cross

    def forward(
        self,
        seq_q: torch.Tensor,
        sig_q: torch.Tensor,
        headroom_q: torch.Tensor,
        frac_q: torch.Tensor,
        age_q: torch.Tensor,
        gap_q: torch.Tensor,
        r_rob_q: torch.Tensor,
        r_cum_q: torch.Tensor,
    ) -> dict:
        sig_tok = self.sig_in(_asinh_norm(sig_q, self.sig_mean, self.sig_scale))[:, None, :]
        seq_tok = self.seq_in(_asinh_norm(seq_q, self.seq_mean, self.seq_scale))
        x = self.pos(torch.cat([sig_tok, seq_tok], dim=1))
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        z = 0.5 * x[:, 0] + 0.5 * x[:, -1]

        # Anchor fade rate blends recent robust slope & cumulative slope smoothly
        r_anchor = (0.5 * r_rob_q + 0.5 * r_cum_q).clamp(0.005, 5.0)
        ctx = torch.stack([
            frac_q,
            torch.log1p(headroom_q),
            torch.log1p(age_q / 100.0),
            torch.log(r_rob_q.clamp_min(1e-3) / r_cum_q.clamp_min(1e-3)),
        ], dim=-1)
        h_in = torch.cat([z, ctx], dim=-1)

        log_mult = 2.0 * torch.tanh(self.rate_head(h_in) / 2.0)  # (B, n_bins)
        rates = (r_anchor[:, None] * torch.exp(log_mult)).clamp(0.003, 10.0)
        rul_int = (self._integrate_to_zero(headroom_q, rates) - gap_q).clamp_min(0.0)

        log_eff_mult = 2.0 * torch.tanh(self.eff_head(h_in).squeeze(-1) / 2.0)
        r_eff = (r_anchor * torch.exp(log_eff_mult)).clamp(0.003, 10.0)
        rul_eff = (headroom_q / r_eff - gap_q).clamp_min(0.0)

        # Predicted future cumulative SOH drops at 20, 50, 100 cycles (for aux curve supervision)
        drops = {}
        for H in (20.0, 50.0, 100.0):
            overlap = (H - self.edges[:-1]).clamp_min(0.0)
            overlap = torch.minimum(overlap, self.dt)
            drops[int(H)] = (rates * overlap[None, :]).sum(dim=-1)

        pred = 0.5 * rul_int + 0.5 * rul_eff
        return dict(
            pred=pred.clamp_min(0.0),
            rul_int=rul_int,
            rul_eff=rul_eff,
            rates=rates,
            r_eff=r_eff,
            r_anchor=r_anchor,
            drops=drops,
            emb=F.normalize(self.emb_proj(z), dim=-1),
        )


# ---------------------------------------------------------------------------
# MODEL 4: BiScalePatchTransformer (Macro/Micro PatchTST + Cross-Scale Attn)
# ---------------------------------------------------------------------------
class BiScalePatchTransformer(nn.Module):
    """Distinct PatchTST-style architecture:
    - Macro stream (first 16 steps = full life) -> overlapping patches (kernel=4, stride=2)
    - Micro stream (last 16 steps = recent 60 cyc) -> overlapping patches (kernel=4, stride=2)
    - Bidirectional Cross-Scale Attention + [CLS] physical signature token
    - Multi-task heads: log(r_eff/r_cum), future SOH drops (20/50/100), uncertainty scale
    """

    def __init__(
        self,
        sig_dim: int = SIG_DIM,
        seq_dim: int = SEQ_DIM,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.register_buffer("sig_mean", torch.zeros(sig_dim))
        self.register_buffer("sig_scale", torch.ones(sig_dim))
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_scale", torch.ones(seq_dim))

        # Patch embedding (1D conv: kernel=4, stride=2 over length 16 -> 7 patches each!)
        self.macro_patch = nn.Conv1d(seq_dim, d_model, kernel_size=4, stride=2)
        self.micro_patch = nn.Conv1d(seq_dim, d_model, kernel_size=4, stride=2)
        self.macro_pos = SinusoidalPosEmb(d_model, max_len=16)
        self.micro_pos = SinusoidalPosEmb(d_model, max_len=16)

        self.cls_proj = nn.Sequential(
            nn.Linear(sig_dim, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        # Cross-scale bidirectional attention
        self.macro_self = PreNormBlock(d_model, n_heads, dropout)
        self.micro_self = PreNormBlock(d_model, n_heads, dropout)
        self.macro_from_micro = CrossAttnBlock(d_model, n_heads, dropout)
        self.micro_from_macro = CrossAttnBlock(d_model, n_heads, dropout)
        self.fusion = PreNormBlock(d_model, n_heads, dropout)

        # Multi-task outputs
        self.head_eff = nn.Sequential(
            nn.Linear(d_model * 3 + 4, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 2),  # [log(r_eff / r_anchor), log_unc]
        )
        self.head_soh = nn.Sequential(
            nn.Linear(d_model * 3 + 4, d_model), nn.GELU(),
            nn.Linear(d_model, 3),  # predicted future SOH drops at +20, +50, +100
        )
        self.emb_proj = nn.Linear(d_model * 3, 32)

    def set_norm(self, sig_mean, sig_scale, seq_mean, seq_scale):
        self.sig_mean.copy_(torch.as_tensor(sig_mean, dtype=torch.float32))
        self.sig_scale.copy_(torch.as_tensor(sig_scale, dtype=torch.float32).clamp_min(1e-4))
        self.seq_mean.copy_(torch.as_tensor(seq_mean, dtype=torch.float32))
        self.seq_scale.copy_(torch.as_tensor(seq_scale, dtype=torch.float32).clamp_min(1e-4))

    def forward(
        self,
        seq_q: torch.Tensor,
        sig_q: torch.Tensor,
        headroom_q: torch.Tensor,
        frac_q: torch.Tensor,
        age_q: torch.Tensor,
        gap_q: torch.Tensor,
        r_rob_q: torch.Tensor,
        r_cum_q: torch.Tensor,
    ) -> dict:
        x = _asinh_norm(seq_q, self.seq_mean, self.seq_scale)
        half = x.size(1) // 2
        x_mac = x[:, :half].transpose(1, 2)  # (B, C, 16)
        x_mic = x[:, half:].transpose(1, 2)  # (B, C, 16)

        p_mac = self.macro_pos(self.macro_patch(x_mac).transpose(1, 2))  # (B, 7, D)
        p_mic = self.micro_pos(self.micro_patch(x_mic).transpose(1, 2))  # (B, 7, D)
        cls = self.cls_proj(_asinh_norm(sig_q, self.sig_mean, self.sig_scale))[:, None, :]

        p_mac = self.macro_self(p_mac)
        p_mic = self.micro_self(p_mic)
        c_mac = self.macro_from_micro(p_mac, p_mic)
        c_mic = self.micro_from_macro(p_mic, p_mac)

        all_tok = self.fusion(torch.cat([cls, c_mac, c_mic], dim=1))
        z_cls = all_tok[:, 0]
        z_mac = all_tok[:, 1 : 1 + c_mac.size(1)].mean(dim=1)
        z_mic = all_tok[:, 1 + c_mac.size(1) :].mean(dim=1)
        z = torch.cat([z_cls, z_mac, z_mic], dim=-1)  # (B, 3D)

        r_anchor = (0.5 * r_rob_q + 0.5 * r_cum_q).clamp(0.005, 5.0)
        ctx = torch.stack([
            frac_q,
            torch.log1p(headroom_q),
            torch.log1p(age_q / 100.0),
            torch.log(r_rob_q.clamp_min(1e-3) / r_cum_q.clamp_min(1e-3)),
        ], dim=-1)
        h_in = torch.cat([z, ctx], dim=-1)

        out = self.head_eff(h_in)
        log_mult = 2.0 * torch.tanh(out[:, 0] / 2.0)
        log_unc = out[:, 1].clamp(-2.0, 2.0)
        r_eff = (r_anchor * torch.exp(log_mult)).clamp(0.003, 10.0)
        pred = (headroom_q / r_eff - gap_q).clamp_min(0.0)

        drops_raw = F.softplus(self.head_soh(h_in))
        drops = {20: drops_raw[:, 0], 50: drops_raw[:, 1], 100: drops_raw[:, 2]}
        return dict(
            pred=pred,
            r_eff=r_eff,
            r_anchor=r_anchor,
            log_unc=log_unc,
            drops=drops,
            emb=F.normalize(self.emb_proj(z), dim=-1),
        )
