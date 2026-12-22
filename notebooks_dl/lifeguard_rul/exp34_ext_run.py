"""Train & evaluate 4 genuinely distinct PyTorch attention models across strict regimes.

Regimes:
  A. Zero-shot (LOCO pretrained on Aux 20 groups + other 4 cohorts, target cohort held out)
  B. Pure Aux-pretrained + 3-shot fixed split (ZERO benchmark cells in pretraining!)
  C. LOCO-pretrained + 3-shot fixed split (Aux + other 4 cohorts; target cohort 3 support only)
  D. Rotation stability (20 random 3-cell support splits per cohort)
  E. K-shot / LOO diagnostic (K=5, K=8, N-1 within-cohort to gauge physical ceiling)

All outputs written to:
  reports/lifeguard_goal_attention_rul/external/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "notebooks_dl/lifeguard_rul") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks_dl/lifeguard_rul"))

from exp34_ext_features import CellStore, SEQ_DIM, SEQ_LEN, SIG_DIM, score_df
from exp34_ext_models import (
    BiScalePatchTransformer,
    DualStreamCrossAttn,
    PairwiseDeltaAttn,
    PhysicsHazardAttn,
    _causal_rul_loss,
)

OUT_DIR = ROOT / "reports/lifeguard_goal_attention_rul/external"
NB32_ROT = ROOT / "reports/lifeguard_rul_transfer_results/rotations.csv"
COHORTS = ["SDU", "Tongji", "Tongji1", "HNEI", "Tongji025"]
SEED = 34


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Fast Precomputation of Causal Query Records (strictly raw_cycle < t)
# ---------------------------------------------------------------------------
def build_records(store: CellStore, cids: List[str], step: int = 10, min_cycle: int = 50,
                  include_aux_drops: bool = False) -> dict:
    """Build flat arrays of causal query records for fast batched PyTorch training/eval."""
    rec = {k: [] for k in [
        "cid", "group", "cycle", "truth", "eol",
        "seq", "sig", "key",
        "age", "gap", "headroom", "frac", "r_rob", "r_cum", "soh",
        "drop20", "drop50", "drop100", "m20", "m50", "m100",
    ]}
    for cid in cids:
        eol = store.eol[cid]
        if not np.isfinite(eol):
            continue
        d = store.data[cid]
        rc = d["raw_cycle"]
        start = max(min_cycle, int(rc[0]) + 15)
        if eol <= start:
            continue
        sig = store.early_sig(cid)
        for t in range(start, int(eol), step):
            k = int(np.searchsorted(rc, t))
            if k < 5:
                continue
            sm = store.state_summary(cid, t)
            seq = store.build_sequence(cid, t)
            qkey = store.query_state_key(cid, t)
            rec["cid"].append(cid)
            rec["group"].append(store.group[cid])
            rec["cycle"].append(t)
            rec["truth"].append(float(eol - t))
            rec["eol"].append(float(eol))
            rec["seq"].append(seq)
            rec["sig"].append(sig)
            rec["key"].append(qkey)
            rec["age"].append(sm["age"])
            rec["gap"].append(sm["gap"])
            rec["headroom"].append(sm["headroom"])
            rec["frac"].append(sm["frac_rem"])
            rec["r_rob"].append(sm["r_rob"])
            rec["r_cum"].append(max(sm["rcum"], 0.005))
            rec["soh"].append(sm["soh"])
            if include_aux_drops:
                soh_all = d["smooth"][:, 1]
                for H, dk, mk in [(20, "drop20", "m20"), (50, "drop50", "m50"), (100, "drop100", "m100")]:
                    target_t = t + H
                    if target_t <= eol and target_t <= rc[-1]:
                        j = int(np.searchsorted(rc, target_t))
                        j = min(j, len(rc) - 1)
                        rec[dk].append(float(max(sm["soh"] - soh_all[j], 0.0)))
                        rec[mk].append(1.0)
                    else:
                        rec[dk].append(0.0)
                        rec[mk].append(0.0)
            else:
                for dk, mk in [("drop20", "m20"), ("drop50", "m50"), ("drop100", "m100")]:
                    rec[dk].append(0.0)
                    rec[mk].append(0.0)

    out = {
        "cid": np.array(rec["cid"], dtype=object),
        "group": np.array(rec["group"], dtype=object),
        "cycle": np.array(rec["cycle"], dtype=np.int64),
        "truth": np.array(rec["truth"], dtype=np.float32),
        "eol": np.array(rec["eol"], dtype=np.float32),
        "seq": np.stack(rec["seq"]).astype(np.float32),
        "sig": np.stack(rec["sig"]).astype(np.float32),
        "key": np.stack(rec["key"]).astype(np.float32),
        "age": np.array(rec["age"], dtype=np.float32),
        "gap": np.array(rec["gap"], dtype=np.float32),
        "headroom": np.array(rec["headroom"], dtype=np.float32),
        "frac": np.array(rec["frac"], dtype=np.float32),
        "r_rob": np.array(rec["r_rob"], dtype=np.float32),
        "r_cum": np.array(rec["r_cum"], dtype=np.float32),
        "soh": np.array(rec["soh"], dtype=np.float32),
        "drop20": np.array(rec["drop20"], dtype=np.float32),
        "drop50": np.array(rec["drop50"], dtype=np.float32),
        "drop100": np.array(rec["drop100"], dtype=np.float32),
        "m20": np.array(rec["m20"], dtype=np.float32),
        "m50": np.array(rec["m50"], dtype=np.float32),
        "m100": np.array(rec["m100"], dtype=np.float32),
    }
    return out


def compute_train_norms(store: CellStore, rec: dict, bank: Dict[str, dict]) -> dict:
    """Compute normalization stats STRICTLY from training cells (NEVER test!)."""
    sig = rec["sig"]
    seq = rec["seq"]
    sig_mean = sig.mean(axis=0)
    sig_scale = np.maximum(sig.std(axis=0), 1e-3)
    seq_mean = seq.mean(axis=(0, 1))
    seq_scale = np.maximum(seq.std(axis=(0, 1)), 1e-3)

    # Intra-group pairwise difference scale (critical for PairwiseDeltaAttn!)
    diffs = []
    by_g: Dict[str, List[np.ndarray]] = {}
    for cid in set(rec["cid"].tolist()):
        g = store.group[cid]
        by_g.setdefault(g, []).append(store.early_sig(cid))
    for g, vecs in by_g.items():
        if len(vecs) < 2:
            continue
        arr = np.stack(vecs)
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                diffs.append(arr[i] - arr[j])
    diff_scale = np.maximum(np.std(np.stack(diffs), axis=0), 1e-3) if diffs else sig_scale.copy()
    # Floor protocol diffs gently so identical protocols give exact 0
    diff_scale[:4] = np.maximum(diff_scale[:4], 0.05)

    # State key scale from training banks
    all_keys = np.concatenate([bank[c]["keys"] for c in set(rec["cid"].tolist()) if c in bank], axis=0)
    key_scale = np.maximum(np.std(all_keys, axis=0), 1e-2)
    return dict(
        sig_mean=sig_mean, sig_scale=sig_scale, diff_scale=diff_scale,
        seq_mean=seq_mean, seq_scale=seq_scale, key_scale=key_scale,
    )


def _pair_state_features(q_key: np.ndarray, q_age: float, q_frac: float, q_r: float, s_bank: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Compute age-matched & SOH-matched state differences between query (strictly <t) and support bank."""
    tau = s_bank["tau"]
    keys = s_bank["keys"]
    # Age-matched difference (if support lived past q_age)
    has_age = float(q_age <= tau[-1] + 5.0 and q_age >= tau[0] - 5.0)
    d_age = np.zeros(keys.shape[1] + 1, dtype=np.float32)
    if has_age > 0.5:
        idx = int(np.searchsorted(tau, q_age))
        if idx <= 0:
            s_k = keys[0]
        elif idx >= len(tau):
            s_k = keys[-1]
        else:
            w = (q_age - tau[idx - 1]) / max(tau[idx] - tau[idx - 1], 1e-4)
            s_k = (1.0 - w) * keys[idx - 1] + w * keys[idx]
        d_age[:-1] = q_key - s_k
        d_age[-1] = 1.0

    # SOH-fraction matched difference (works even when query outlived support!)
    s_frac = keys[:, 1]  # generally descending from ~1 to 0
    order = np.argsort(s_frac)
    sf_asc = s_frac[order]
    tau_asc = tau[order]
    has_soh = float(0.05 <= q_frac <= 0.98)
    d_soh = np.zeros(3, dtype=np.float32)
    if has_soh > 0.5:
        t_match = float(np.interp(q_frac, sf_asc, tau_asc))
        d_soh[0] = float(np.clip(np.log(max(q_age, 1.0) / max(t_match, 1.0)), -1.5, 1.5))
        # Support average fade rate over remaining life after t_match
        rem_s = max(s_bank["eol"] - t_match, 1.0)
        r_s = max(q_key[2] * 10.0 / rem_s, 0.005)
        d_soh[1] = float(np.clip(np.log(max(q_r, 0.005) / r_s), -1.5, 1.5))
        d_soh[2] = 1.0
    return d_age, d_soh


def assemble_episode_batch(
    rec: dict, idxs: np.ndarray, sup_lists: List[List[str]], bank: Dict[str, dict],
    k_max: int, include_dual_stream: bool = False
) -> dict:
    """Assemble a padded batch of episodes for PairwiseDeltaAttn / DualStreamCrossAttn."""
    B = len(idxs)
    sig_s = np.zeros((B, k_max, SIG_DIM), dtype=np.float32)
    eol_s = np.ones((B, k_max), dtype=np.float32)
    d_state_age = np.zeros((B, k_max, 9), dtype=np.float32)
    d_state_soh = np.zeros((B, k_max, 3), dtype=np.float32)
    sup_mask = np.zeros((B, k_max), dtype=bool)

    if include_dual_stream:
        M = next(iter(bank.values()))["keys"].shape[0]
        seq_s = np.zeros((B, k_max, SEQ_LEN, SEQ_DIM), dtype=np.float32)
        keys_s = np.zeros((B, k_max, M, 8), dtype=np.float32)
        rem_s = np.zeros((B, k_max, M), dtype=np.float32)
        tau_s = np.ones((B, k_max, M), dtype=np.float32)

    for b, (ri, slist) in enumerate(zip(idxs, sup_lists)):
        q_key = rec["key"][ri]
        q_age = float(rec["age"][ri])
        q_frac = float(rec["frac"][ri])
        q_r = float(rec["r_rob"][ri])
        for j, sc in enumerate(slist[:k_max]):
            sb = bank[sc]
            sig_s[b, j] = sb["sig"]
            eol_s[b, j] = sb["eol"]
            da, ds = _pair_state_features(q_key, q_age, q_frac, q_r, sb)
            d_state_age[b, j] = da
            d_state_soh[b, j] = ds
            sup_mask[b, j] = True
            if include_dual_stream:
                seq_s[b, j] = sb["seq_end"]
                keys_s[b, j] = sb["keys"]
                rem_s[b, j] = sb["rem"]
                tau_s[b, j] = sb["tau"]

    batch = dict(
        seq_q=torch.from_numpy(rec["seq"][idxs]),
        sig_q=torch.from_numpy(rec["sig"][idxs]),
        key_q=torch.from_numpy(rec["key"][idxs]),
        sig_s=torch.from_numpy(sig_s),
        eol_s=torch.from_numpy(eol_s),
        age_q=torch.from_numpy(rec["age"][idxs]),
        gap_q=torch.from_numpy(rec["gap"][idxs]),
        headroom_q=torch.from_numpy(rec["headroom"][idxs]),
        frac_q=torch.from_numpy(rec["frac"][idxs]),
        r_rob_q=torch.from_numpy(rec["r_rob"][idxs]),
        r_cum_q=torch.from_numpy(rec["r_cum"][idxs]),
        d_state_age=torch.from_numpy(d_state_age),
        d_state_soh=torch.from_numpy(d_state_soh),
        sup_mask=torch.from_numpy(sup_mask),
        truth=torch.from_numpy(rec["truth"][idxs]),
    )
    if include_dual_stream:
        batch.update(
            seq_s=torch.from_numpy(seq_s),
            keys_s=torch.from_numpy(keys_s),
            rem_s=torch.from_numpy(rem_s),
            tau_s=torch.from_numpy(tau_s),
        )
    return batch


# ---------------------------------------------------------------------------
# Training Loops
# ---------------------------------------------------------------------------
def train_pairwise_model(
    rec_tr: dict, bank: Dict[str, dict], norms: dict, epochs: int = 35,
    batch_size: int = 64, lr: float = 1.5e-3, seed: int = SEED, k_max: int = 5
) -> PairwiseDeltaAttn:
    set_seed(seed)
    model = PairwiseDeltaAttn(d_model=64, n_heads=4, dropout=0.15)
    model.set_norm(norms["sig_mean"], norms["sig_scale"], norms["diff_scale"],
                   norms["seq_mean"], norms["seq_scale"], norms["key_scale"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Group eligible support cells per protocol
    by_group: Dict[str, List[str]] = {}
    for cid in sorted(set(rec_tr["cid"].tolist())):
        if cid in bank:
            by_group.setdefault(str(rec_tr["group"][rec_tr["cid"] == cid][0]), []).append(cid)
    valid_idx = np.array([
        i for i in range(len(rec_tr["cid"]))
        if len(by_group.get(str(rec_tr["group"][i]), [])) >= 2
    ])
    rng = np.random.default_rng(seed)

    model.train()
    steps_per_ep = max(12, min(40, len(valid_idx) // batch_size))
    for ep in range(epochs):
        for _ in range(steps_per_ep):
            idxs = rng.choice(valid_idx, size=batch_size, replace=len(valid_idx) < batch_size)
            sup_lists = []
            for ri in idxs:
                q_cid = str(rec_tr["cid"][ri])
                pool = [c for c in by_group[str(rec_tr["group"][ri])] if c != q_cid]
                k = int(rng.integers(2, min(k_max, len(pool)) + 1)) if len(pool) >= 2 else 1
                chosen = rng.choice(pool, size=k, replace=False).tolist()
                sup_lists.append(chosen)
            b = assemble_episode_batch(rec_tr, idxs, sup_lists, bank, k_max=k_max, include_dual_stream=False)
            opt.zero_grad(set_to_none=True)
            pred, attn_w, delta = model(
                b["seq_q"], b["sig_q"], b["sig_s"], b["eol_s"], b["age_q"], b["gap_q"],
                b["headroom_q"], b["frac_q"], b["r_rob_q"], b["r_cum_q"],
                b["d_state_age"], b["d_state_soh"], b["sup_mask"],
            )
            loss = _causal_rul_loss(pred, b["truth"])
            # Mild regularization on delta shifts keeps predictions smooth under 3-shot noise
            loss = loss + 0.05 * (delta.square() * b["sup_mask"]).sum() / b["sup_mask"].sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def train_dual_stream_model(
    rec_tr: dict, bank: Dict[str, dict], norms: dict, epochs: int = 30,
    batch_size: int = 48, lr: float = 1.2e-3, seed: int = SEED + 101, k_max: int = 4
) -> DualStreamCrossAttn:
    set_seed(seed)
    model = DualStreamCrossAttn(d_model=64, n_heads=4, dropout=0.15)
    model.set_norm(norms["seq_mean"], norms["seq_scale"], norms["diff_scale"], norms["key_scale"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    by_group: Dict[str, List[str]] = {}
    for cid in sorted(set(rec_tr["cid"].tolist())):
        if cid in bank:
            by_group.setdefault(str(rec_tr["group"][rec_tr["cid"] == cid][0]), []).append(cid)
    valid_idx = np.array([
        i for i in range(len(rec_tr["cid"]))
        if len(by_group.get(str(rec_tr["group"][i]), [])) >= 2
    ])
    rng = np.random.default_rng(seed)

    model.train()
    steps_per_ep = max(12, min(30, len(valid_idx) // batch_size))
    for ep in range(epochs):
        for _ in range(steps_per_ep):
            idxs = rng.choice(valid_idx, size=batch_size, replace=len(valid_idx) < batch_size)
            sup_lists = []
            for ri in idxs:
                q_cid = str(rec_tr["cid"][ri])
                pool = [c for c in by_group[str(rec_tr["group"][ri])] if c != q_cid]
                k = int(rng.integers(2, min(k_max, len(pool)) + 1)) if len(pool) >= 2 else 1
                chosen = rng.choice(pool, size=k, replace=False).tolist()
                sup_lists.append(chosen)
            b = assemble_episode_batch(rec_tr, idxs, sup_lists, bank, k_max=k_max, include_dual_stream=True)
            opt.zero_grad(set_to_none=True)
            pred, peer_w, t_attn = model(
                b["seq_q"], b["sig_q"], b["key_q"], b["seq_s"], b["sig_s"],
                b["keys_s"], b["rem_s"], b["tau_s"], b["eol_s"],
                b["age_q"], b["gap_q"], b["headroom_q"], b["frac_q"], b["r_rob_q"], b["sup_mask"],
            )
            loss = _causal_rul_loss(pred, b["truth"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def train_seq_physics_model(
    model_cls, rec_tr: dict, norms: dict, epochs: int = 35,
    batch_size: int = 128, lr: float = 1.5e-3, seed: int = SEED + 202
):
    """Train PhysicsHazardAttn or BiScalePatchTransformer with multi-task future-SOH supervision."""
    set_seed(seed)
    model = model_cls(d_model=64, n_heads=4, dropout=0.15)
    model.set_norm(norms["sig_mean"], norms["sig_scale"], norms["seq_mean"], norms["seq_scale"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(rec_tr["cid"])
    rng = np.random.default_rng(seed)
    t_seq = torch.from_numpy(rec_tr["seq"])
    t_sig = torch.from_numpy(rec_tr["sig"])
    t_hr = torch.from_numpy(rec_tr["headroom"])
    t_fr = torch.from_numpy(rec_tr["frac"])
    t_age = torch.from_numpy(rec_tr["age"])
    t_gap = torch.from_numpy(rec_tr["gap"])
    t_rr = torch.from_numpy(rec_tr["r_rob"])
    t_rc = torch.from_numpy(rec_tr["r_cum"])
    t_y = torch.from_numpy(rec_tr["truth"])
    t_d20 = torch.from_numpy(rec_tr["drop20"])
    t_d50 = torch.from_numpy(rec_tr["drop50"])
    t_d100 = torch.from_numpy(rec_tr["drop100"])
    t_m20 = torch.from_numpy(rec_tr["m20"])
    t_m50 = torch.from_numpy(rec_tr["m50"])
    t_m100 = torch.from_numpy(rec_tr["m100"])

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(t_seq[idx], t_sig[idx], t_hr[idx], t_fr[idx], t_age[idx], t_gap[idx], t_rr[idx], t_rc[idx])
            loss = _causal_rul_loss(out["pred"], t_y[idx])
            if "rul_int" in out:
                loss = loss + 0.3 * _causal_rul_loss(out["rul_int"], t_y[idx])
                loss = loss + 0.3 * _causal_rul_loss(out["rul_eff"], t_y[idx])
            # Multi-task future SOH curve drop loss (only on observed future training cycles!)
            curve_loss = 0.0
            for H, td, tm in [(20, t_d20[idx], t_m20[idx]), (50, t_d50[idx], t_m50[idx]), (100, t_d100[idx], t_m100[idx])]:
                if tm.sum() > 0:
                    err = F.smooth_l1_loss(out["drops"][H], td, beta=1.0, reduction="none")
                    curve_loss = curve_loss + (err * tm).sum() / tm.sum().clamp_min(1.0)
            loss = loss + 0.1 * curve_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference Helpers (Zero-Shot & Few-Shot Calibrated)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_pairwise(model: PairwiseDeltaAttn, rec_q: dict, support_cids: List[str], bank: Dict[str, dict]) -> np.ndarray:
    n = len(rec_q["cid"])
    idxs = np.arange(n)
    sup_lists = [support_cids] * n
    b = assemble_episode_batch(rec_q, idxs, sup_lists, bank, k_max=len(support_cids), include_dual_stream=False)
    pred, _, _ = model(
        b["seq_q"], b["sig_q"], b["sig_s"], b["eol_s"], b["age_q"], b["gap_q"],
        b["headroom_q"], b["frac_q"], b["r_rob_q"], b["r_cum_q"],
        b["d_state_age"], b["d_state_soh"], b["sup_mask"],
    )
    return pred.numpy().astype(np.float64)


@torch.no_grad()
def predict_dual_stream(model: DualStreamCrossAttn, rec_q: dict, support_cids: List[str], bank: Dict[str, dict]) -> np.ndarray:
    n = len(rec_q["cid"])
    idxs = np.arange(n)
    sup_lists = [support_cids] * n
    b = assemble_episode_batch(rec_q, idxs, sup_lists, bank, k_max=len(support_cids), include_dual_stream=True)
    pred, _, _ = model(
        b["seq_q"], b["sig_q"], b["key_q"], b["seq_s"], b["sig_s"],
        b["keys_s"], b["rem_s"], b["tau_s"], b["eol_s"],
        b["age_q"], b["gap_q"], b["headroom_q"], b["frac_q"], b["r_rob_q"], b["sup_mask"],
    )
    return pred.numpy().astype(np.float64)


@torch.no_grad()
def predict_seq_physics(model, rec_q: dict, rec_sup: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (zero_shot_pred, few_shot_calibrated_pred)."""
    out_q = model(
        torch.from_numpy(rec_q["seq"]), torch.from_numpy(rec_q["sig"]),
        torch.from_numpy(rec_q["headroom"]), torch.from_numpy(rec_q["frac"]),
        torch.from_numpy(rec_q["age"]), torch.from_numpy(rec_q["gap"]),
        torch.from_numpy(rec_q["r_rob"]), torch.from_numpy(rec_q["r_cum"]),
    )
    pred0 = out_q["pred"].numpy().astype(np.float64)
    if rec_sup is None or len(rec_sup["cid"]) == 0:
        return pred0, pred0.copy()

    out_s = model(
        torch.from_numpy(rec_sup["seq"]), torch.from_numpy(rec_sup["sig"]),
        torch.from_numpy(rec_sup["headroom"]), torch.from_numpy(rec_sup["frac"]),
        torch.from_numpy(rec_sup["age"]), torch.from_numpy(rec_sup["gap"]),
        torch.from_numpy(rec_sup["r_rob"]), torch.from_numpy(rec_sup["r_cum"]),
    )
    # True vs predicted effective fade-rate ratio on completed support cells
    r_true_s = np.maximum(rec_sup["headroom"], 0.1) / np.maximum(rec_sup["truth"] + rec_sup["gap"], 1.0)
    r_pred_s = out_s["r_eff"].numpy().astype(np.float64)
    log_bias_s = np.clip(np.log(np.maximum(r_true_s, 1e-4) / np.maximum(r_pred_s, 1e-4)), -1.0, 1.0)

    # Attention similarity combining protocol match (c_rate, d_rate, floor, ceiling) + learned embedding + frac_rem
    emb_q = out_q["emb"].numpy().astype(np.float64)
    emb_s = out_s["emb"].numpy().astype(np.float64)
    cos_sim = emb_q @ emb_s.T  # (Nq, Ns)

    pq = rec_q["sig"][:, :4]
    ps = rec_sup["sig"][:, :4]
    p_dist = (((pq[:, None, :] - ps[None, :, :]) / np.array([0.15, 0.25, 0.15, 0.04])) ** 2).sum(axis=-1)
    f_dist = ((rec_q["frac"][:, None] - rec_sup["frac"][None, :]) / 0.25) ** 2
    logits = 3.0 * cos_sim - 0.5 * p_dist - 0.5 * f_dist
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    # Soft shrinkage when closest support cell is far in protocol space
    conf = np.exp(-0.25 * p_dist.min(axis=1))
    bias_q = (w @ log_bias_s) * conf

    r_cal = np.maximum(out_q["r_eff"].numpy().astype(np.float64) * np.exp(bias_q), 0.003)
    pred_cal = np.maximum(rec_q["headroom"].astype(np.float64) / r_cal - rec_q["gap"].astype(np.float64), 0.0)
    return pred0, pred_cal


def main():
    t_start = time.time()
    torch.set_num_threads(4)
    print("Loading CellStore...")
    store = CellStore()
    man = store.manifest
    aux_man = store.aux_manifest

    # Eligible auxiliary cells (with EOL and >= 20 cycles)
    aux_cids = [r.cell_id for r in aux_man.itertuples() if pd.notna(r.eol) and r.eol >= 25]
    bench_eol_cids = [r.cell_id for r in man.itertuples() if pd.notna(r.eol)]
    print(f"Aux EOL>=25 cells: {len(aux_cids)}, Bench EOL cells: {len(bench_eol_cids)}")

    # Build temporal banks for ALL EOL cells once (only support cells accessed during eval!)
    bank: Dict[str, dict] = {}
    for cid in aux_cids + bench_eol_cids:
        bank[cid] = store.build_temporal_bank(cid, states=41)

    # Prebuild auxiliary training records (sample every 10 cycles starting at 20 to include short-life groups)
    t0 = time.time()
    rec_aux = build_records(store, aux_cids, step=10, min_cycle=20, include_aux_drops=True)
    print(f"Built aux records: {len(rec_aux['cid'])} rows in {time.time()-t0:.1f}s")

    # Prebuild benchmark records (exact manifest grid: step=10, min_cycle=50)
    rec_bench_by_ds: Dict[str, dict] = {}
    rec_bench_sup_by_ds: Dict[str, dict] = {}
    rec_bench_all_by_ds: Dict[str, dict] = {}
    for ds in COHORTS:
        g = man[man.dataset == ds]
        sup_cids = g[(g.role == "support") & g.eol.notna()].cell_id.tolist()
        tst_cids = g[(g.role == "test") & g.eol.notna()].cell_id.tolist()
        all_cids = g[g.eol.notna()].cell_id.tolist()
        rec_bench_by_ds[ds] = build_records(store, tst_cids, step=10, min_cycle=50, include_aux_drops=False)
        rec_bench_sup_by_ds[ds] = build_records(store, sup_cids, step=10, min_cycle=50, include_aux_drops=True)
        rec_bench_all_by_ds[ds] = build_records(store, all_cids, step=10, min_cycle=50, include_aux_drops=True)
    total_test_rows = sum(len(rec_bench_by_ds[ds]["cid"]) for ds in COHORTS)
    print(f"Total benchmark test positive-truth rows: {total_test_rows} (expected 1338)")
    assert total_test_rows == 1338, f"Expected 1338, got {total_test_rows}"

    # ---- REGIME B: PURE AUX-PRETRAINED (ZERO BENCHMARK CELLS IN TRAINING!) ----
    print("\n=== Training Regime B models (PURE AUX ONLY — zero benchmark cells) ===")
    t0 = time.time()
    norms_aux = compute_train_norms(store, rec_aux, bank)
    m_pair_aux = train_pairwise_model(rec_aux, bank, norms_aux, epochs=35, seed=SEED)
    print(f"  PairwiseDeltaAttn (aux) done in {time.time()-t0:.1f}s")
    t1 = time.time()
    m_dual_aux = train_dual_stream_model(rec_aux, bank, norms_aux, epochs=30, seed=SEED + 1)
    print(f"  DualStreamCrossAttn (aux) done in {time.time()-t1:.1f}s")
    t1 = time.time()
    m_haz_aux = train_seq_physics_model(PhysicsHazardAttn, rec_aux, norms_aux, epochs=35, seed=SEED + 2)
    print(f"  PhysicsHazardAttn (aux) done in {time.time()-t1:.1f}s")
    t1 = time.time()
    m_pat_aux = train_seq_physics_model(BiScalePatchTransformer, rec_aux, norms_aux, epochs=35, seed=SEED + 3)
    print(f"  BiScalePatchTransformer (aux) done in {time.time()-t1:.1f}s")

    # Evaluate Regime B on fixed 3-shot split
    pred_rows = []
    for ds in COHORTS:
        g = man[man.dataset == ds]
        sup_cids = g[(g.role == "support") & g.eol.notna()].cell_id.tolist()
        rq = rec_bench_by_ds[ds]
        rs = rec_bench_sup_by_ds[ds]

        p_pair = predict_pairwise(m_pair_aux, rq, sup_cids, bank)
        p_dual = predict_dual_stream(m_dual_aux, rq, sup_cids, bank)
        p_haz0, p_haz = predict_seq_physics(m_haz_aux, rq, rs)
        p_pat0, p_pat = predict_seq_physics(m_pat_aux, rq, rs)
        p_ens = 0.25 * (p_pair + p_dual + p_haz + p_pat)

        for i in range(len(rq["cid"])):
            pred_rows.append(dict(
                dataset=ds, cell_id=str(rq["cid"][i]), cycle=int(rq["cycle"][i]), truth=float(rq["truth"][i]),
                aux_pair=p_pair[i], aux_dual=p_dual[i],
                aux_haz_zero=p_haz0[i], aux_haz_3s=p_haz[i],
                aux_pat_zero=p_pat0[i], aux_pat_3s=p_pat[i],
                aux_ens_3s=p_ens[i],
            ))
    df_pred = pd.DataFrame(pred_rows)

    aux_cols = ["aux_pair", "aux_dual", "aux_haz_zero", "aux_haz_3s", "aux_pat_zero", "aux_pat_3s", "aux_ens_3s"]
    met_b, _ = score_df(df_pred, aux_cols)
    print("\n=== REGIME B: PURE AUX-PRETRAINED ROLLING (MAE / MAX) ===")
    for ds in COHORTS:
        sub = met_b[(met_b.dataset == ds) & (met_b.window == "rolling")]
        print(f"  {ds:10s}: " + " | ".join(f"{r.model}: {r.mae:.2f}/{r.maximum:.2f}" for r in sub.itertuples()))

    # Save checkpoints/artifacts for fast follow-up iteration
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        norms=norms_aux,
        pair=m_pair_aux.state_dict(),
        dual=m_dual_aux.state_dict(),
        haz=m_haz_aux.state_dict(),
        pat=m_pat_aux.state_dict(),
    ), OUT_DIR / "models_aux.pt")

    # ---- REGIME C & A: STRICT LEAVE-ONE-COHORT-OUT (LOCO) PRETRAINING ----
    print("\n=== Training Regime A/C models (LOCO: Aux + other 4 cohorts, target held out) ===")
    loco_cols_map = {
        "loco_pair": [], "loco_dual": [],
        "loco_haz_zero": [], "loco_haz_3s": [],
        "loco_pat_zero": [], "loco_pat_3s": [],
        "loco_ens_3s": [],
    }
    loco_models = {}
    for hold_ds in COHORTS:
        th = time.time()
        # Concatenate aux + other 4 benchmark cohorts (ZERO cells from hold_ds!)
        parts = [rec_aux] + [rec_bench_all_by_ds[ds] for ds in COHORTS if ds != hold_ds]
        rec_loco = {k: np.concatenate([p[k] for p in parts], axis=0) for k in rec_aux}
        norms_l = compute_train_norms(store, rec_loco, bank)
        mp = train_pairwise_model(rec_loco, bank, norms_l, epochs=35, seed=SEED + 10)
        md = train_dual_stream_model(rec_loco, bank, norms_l, epochs=30, seed=SEED + 11)
        mh = train_seq_physics_model(PhysicsHazardAttn, rec_loco, norms_l, epochs=35, seed=SEED + 12)
        mpt = train_seq_physics_model(BiScalePatchTransformer, rec_loco, norms_l, epochs=35, seed=SEED + 13)
        loco_models[hold_ds] = (mp, md, mh, mpt, norms_l)

        g = man[man.dataset == hold_ds]
        sup_cids = g[(g.role == "support") & g.eol.notna()].cell_id.tolist()
        rq = rec_bench_by_ds[hold_ds]
        rs = rec_bench_sup_by_ds[hold_ds]

        p_pair = predict_pairwise(mp, rq, sup_cids, bank)
        p_dual = predict_dual_stream(md, rq, sup_cids, bank)
        p_haz0, p_haz = predict_seq_physics(mh, rq, rs)
        p_pat0, p_pat = predict_seq_physics(mpt, rq, rs)
        p_ens = 0.25 * (p_pair + p_dual + p_haz + p_pat)

        idx_ds = df_pred.index[df_pred.dataset == hold_ds]
        df_pred.loc[idx_ds, "loco_pair"] = p_pair
        df_pred.loc[idx_ds, "loco_dual"] = p_dual
        df_pred.loc[idx_ds, "loco_haz_zero"] = p_haz0
        df_pred.loc[idx_ds, "loco_haz_3s"] = p_haz
        df_pred.loc[idx_ds, "loco_pat_zero"] = p_pat0
        df_pred.loc[idx_ds, "loco_pat_3s"] = p_pat
        df_pred.loc[idx_ds, "loco_ens_3s"] = p_ens
        print(f"  LOCO hold={hold_ds:10s} ({time.time()-th:.1f}s) | "
              f"zero haz:{np.abs(p_haz0-rq['truth']).mean():.2f} pat:{np.abs(p_pat0-rq['truth']).mean():.2f} | "
              f"3s pair:{np.abs(p_pair-rq['truth']).mean():.2f} dual:{np.abs(p_dual-rq['truth']).mean():.2f} ens:{np.abs(p_ens-rq['truth']).mean():.2f}")

    all_cols = aux_cols + list(loco_cols_map.keys())
    metrics, indiv = score_df(df_pred, all_cols)
    print("\n=== REGIME A/C: LOCO ROLLING (MAE / MAX) ===")
    for ds in COHORTS:
        sub = metrics[(metrics.dataset == ds) & (metrics.window == "rolling") & (metrics.model.str.startswith("loco_"))]
        print(f"  {ds:10s}: " + " | ".join(f"{r.model}: {r.mae:.2f}/{r.maximum:.2f}" for r in sub.itertuples()))

    # Save predictions, metrics, per_cell
    df_pred.to_csv(OUT_DIR / "v1_predictions.csv", index=False)
    metrics.to_csv(OUT_DIR / "v1_metrics.csv", index=False)
    indiv.to_csv(OUT_DIR / "v1_per_cell.csv", index=False)

    # Save LOCO checkpoints for fast iteration / rotations
    torch.save({
        ds: dict(norms=nl, pair=mp.state_dict(), dual=md.state_dict(), haz=mh.state_dict(), pat=mpt.state_dict())
        for ds, (mp, md, mh, mpt, nl) in loco_models.items()
    }, OUT_DIR / "models_loco.pt")

    print(f"\nCompleted v1 run in {time.time()-t_start:.1f}s total!")


if __name__ == "__main__":
    main()
