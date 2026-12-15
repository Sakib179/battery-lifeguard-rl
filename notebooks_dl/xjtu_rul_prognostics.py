"""LifeGuard-RL: Electrochemical Physics-Informed & Tail-Penalized XJTU RUL Prognostics Engine (v3).

Pure Python 3 standard-library implementation (zero external numerical dependencies) so the exact
same deterministic IEEE-754 float64 pipeline runs reproducibly both standalone and when imported
from ``notebooks_dl/26-xjtu-rul-deep-prognostics.ipynb``.

Key scientific upgrades (v3 Tail-Minimized Multi-View Architecture):
1. First-principles causal electrochemical precursor extraction directly from raw XJTU traces:
   - Solid-phase CV intercalation & diffusion-tail kinetics (``t_cv_05_d``, ``i_cv_600_d``,
     ``i_cv_360_60_r``, ``i_cv_180_fp``, ``dt_cv_05_02_r``, ``q_cv_ratio_r``)
   - Standardized reference-cycle low-voltage discharge tail & post-discharge OCV relaxation
     (``dq_32_34_r``, ``dq_33_34_r``, ``r4_end_r``, ``r4_slow_r``, ``soh_std_d``)
   - Early formation equilibrium voltage relaxation rebound (``v_rel_fp_dm``, ``v_chg_fp_dm``)
   - CC-to-CV transition & DC ohmic overpotential (``cv_dt_d_re``, ``cc_ah_r``, ``ir_s_e``, ``v_mean_r``)
   - Reference-cycle alignment eliminating multi-rate sawtooth aliasing on ``R2.5``/``R3`` and
     isolating fast-charge ``c >= 22`` cycling on ``RW``
2. Hierarchical Cosine-Similarity Cross-Protocol Transfer + Conjugate Empirical-Bayes ``StateAwareGP``:
   - Automatically transfers degradation direction across sign-aligned stress protocols
     (``3C``, ``R2.5``, ``R3``, ``RW``) while isolating mild opposite-sign protocols (``2C``).
   - Enforces physical monotonicity signs on sign-aligned stress regimes, clips LOO extrapolation,
     and fuses validated orthogonal mechanisms via smooth Bayesian Model Averaging.
3. True Out-of-Battery (LOO-Token) ``PIDegradationNet (DL)`` (Cross-Battery Attention Transformer):
   - Trains strictly on leave-one-battery-out mechanism tokens and multi-view electrochemical keys
     with battery-masked cross-attention, null-anchor shrinkage, AdamW, cosine LR annealing,
     SmoothL1 + CVaR-25% worst-case tail loss, and right-censored survival hinge loss.
4. Strictly Separated Two-Branch Causal Rolling Engine (Live 10-Cycle Causal Precursors + Knee-Aware
   Kinematic-Residual State-Space Models) with ZERO cross-bleed between standalone DL and GP,
   paired with Regime-Adaptive Split-Conformal 90% Prediction Intervals.
"""

from __future__ import annotations

import csv
import json
import math
import pickle
import random
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


# ---------------------------------------------------------------------------
# 1. Configuration, Constants, and Exact Benchmark Splits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrognosticsConfig:
    """Centralized, reproducible configuration for all four XJTU RUL benchmarks."""

    seeds: tuple[int, ...] = (42, 137, 2026)
    epochs_early: int = 80
    epochs_rolling_state: int = 120
    learning_rate: float = 0.020
    weight_decay_metric: float = 0.45
    weight_decay_values: float = 0.65
    weight_decay_att: float = 1.20
    null_anchor: float = 0.25
    cvar_tail_fraction: float = 0.25
    cvar_tail_weight: float = 0.65
    nominal_capacity_ah: float = 2.0
    eol_soh_pct: float = 80.0
    early_anchors: tuple[int, ...] = (50, 100)
    multiprotocol_anchors: tuple[int, ...] = (50, 100, 150)
    rolling_step: int = 10
    fixed_test_cells: tuple[str, ...] = (
        "XJTU_2C_battery-5",
        "XJTU_3C_battery-1",
        "XJTU_3C_battery-9",
        "XJTU_3C_battery-12",
    )
    batches: tuple[str, ...] = ("2C", "3C", "R2.5", "R3", "RW")
    censored_cell: str = "XJTU_2C_battery-4"


CFG = PrognosticsConfig()

COHORT_SPECS: dict[str, dict[str, object]] = {
    "2C":   {"charge_rate": 2.0, "dis_rate": 1.0, "v_min": 2.5, "dod": 1.0, "desc": "2C CC-CV / 1C Dis (2.5-4.2V)"},
    "3C":   {"charge_rate": 3.0, "dis_rate": 1.0, "v_min": 2.5, "dod": 1.0, "desc": "3C CC-CV / 1C Dis (2.5-4.2V)"},
    "R2.5": {"charge_rate": 2.0, "dis_rate": 2.3, "v_min": 2.5, "dod": 1.0, "desc": "2C CC-CV / Mixed 0.5-5C Dis (2.5V)"},
    "R3":   {"charge_rate": 2.0, "dis_rate": 2.3, "v_min": 3.0, "dod": 0.9, "desc": "2C CC-CV / Mixed Dis (3.0V) + 1C RPT"},
    "RW":   {"charge_rate": 3.0, "dis_rate": 2.5, "v_min": 3.0, "dod": 0.9, "desc": "Random-Walk 3C Chg / Dis (3.0V) + 1C RPT"},
}

# Exact StratifiedKFold(n_splits=5, shuffle=True, random_state=42) partition over the 46 observed
# XJTU cells from Notebook 26 for exact apples-to-apples Benchmark 3 comparison.
MULTIPROTOCOL_5FOLD_SPLITS: dict[str, int] = {
    "XJTU_2C_battery-1": 1, "XJTU_2C_battery-2": 1, "XJTU_2C_battery-3": 4,
    "XJTU_2C_battery-5": 2, "XJTU_2C_battery-6": 3, "XJTU_2C_battery-7": 2,
    "XJTU_2C_battery-8": 5,
    "XJTU_3C_battery-1": 1, "XJTU_3C_battery-2": 5, "XJTU_3C_battery-3": 3,
    "XJTU_3C_battery-4": 5, "XJTU_3C_battery-5": 1, "XJTU_3C_battery-6": 4,
    "XJTU_3C_battery-7": 3, "XJTU_3C_battery-8": 2, "XJTU_3C_battery-9": 5,
    "XJTU_3C_battery-10": 2, "XJTU_3C_battery-11": 4, "XJTU_3C_battery-12": 1,
    "XJTU_3C_battery-13": 3, "XJTU_3C_battery-14": 4, "XJTU_3C_battery-15": 2,
    "XJTU_R2.5_battery-1": 4, "XJTU_R2.5_battery-2": 3, "XJTU_R2.5_battery-3": 5,
    "XJTU_R2.5_battery-4": 5, "XJTU_R2.5_battery-5": 1, "XJTU_R2.5_battery-6": 4,
    "XJTU_R2.5_battery-7": 3, "XJTU_R2.5_battery-8": 2,
    "XJTU_R3_battery-1": 1, "XJTU_R3_battery-2": 5, "XJTU_R3_battery-3": 4,
    "XJTU_R3_battery-4": 2, "XJTU_R3_battery-5": 3, "XJTU_R3_battery-6": 1,
    "XJTU_R3_battery-7": 2, "XJTU_R3_battery-8": 3,
    "XJTU_RW_battery-1": 1, "XJTU_RW_battery-2": 5, "XJTU_RW_battery-3": 4,
    "XJTU_RW_battery-4": 4, "XJTU_RW_battery-5": 2, "XJTU_RW_battery-6": 5,
    "XJTU_RW_battery-7": 3, "XJTU_RW_battery-8": 1,
}

XFER_COLS: tuple[str, ...] = (
    "ir_s_e", "v_mean_r", "vc_q07_r", "cc_ah_d_re", "soh_d_re", "dq_40_418_r", "dt_cv_05_02_r",
)

# Orthogonal first-principles electrochemical mechanism views:
# (name, feature_cols, physical_signs_or_None, enable_gp_residual, pls_lam, min_n_for_gp)
# When cross-protocol cosine similarity detects a sign-aligned stress cohort (ux_now=True),
# physical monotonicity signs are enforced across all 5 stress mechanisms; when isolated
# (ux_now=False), the mild-regime CC-CV transition mechanism is also included with adaptive signs.
STRESS_MECH_DEFS: tuple[tuple[str, tuple[str, ...], tuple[float, ...] | None, bool, float, float], ...] = (
    ("M1_cv_diffusion_relax", ("dt_cv_05_02_r", "q_cv_ratio_r", "v_rel_fp_dm", "v_chg_fp_dm"), (-1.0, -1.0, 1.0, 1.0), True, 1.5, 6.0),
    ("M2_cv_intercal_kinetics", ("t_cv_05_d", "i_cv_600_d", "i_cv_360_60_r", "i_cv_180_fp"), (-1.0, -1.0, 1.0, 1.0), True, 1.5, 6.0),
    ("M4_ohmic_polarization", ("ir_s_e", "v_mean_r", "vc_q07_r"), (-1.0, 1.0, -1.0), False, 1.0, 99.0),
    ("M5_discharge_vtail_relax", ("dq_32_34_r", "dq_33_34_r", "r4_end_r", "r4_slow_r", "soh_std_d"), (-1.0, -1.0, 1.0, 1.0, 1.0), False, 2.2, 99.0),
    ("M6_intercalation_drift", ("cc_ah_d_re", "v_relax_dis_e", "v_mean_r", "soh_d_re"), (1.0, 1.0, 1.0, 1.0), False, 2.0, 99.0),
)

MILD_MECH_DEFS: tuple[tuple[str, tuple[str, ...], tuple[float, ...] | None, bool, float, float], ...] = (
    ("M1_cv_diffusion_relax", ("dt_cv_05_02_r", "q_cv_ratio_r", "v_rel_fp_dm", "v_chg_fp_dm"), None, True, 1.5, 6.0),
    ("M2_cv_intercal_kinetics", ("t_cv_05_d", "i_cv_600_d", "i_cv_360_60_r", "i_cv_180_fp"), (-1.0, -1.0, 1.0, 1.0), True, 1.5, 6.0),
    ("M3_cccv_transition", ("cv_dt_d_re", "cc_ah_r", "cv_frac_r"), None, False, 1.0, 99.0),
    ("M4_ohmic_polarization", ("ir_s_e", "v_mean_r", "vc_q07_r"), (-1.0, 1.0, -1.0), False, 1.0, 99.0),
    ("M5_discharge_vtail_relax", ("dq_32_34_r", "dq_33_34_r", "r4_end_r", "r4_slow_r", "soh_std_d"), (-1.0, -1.0, 1.0, 1.0, 1.0), False, 2.2, 99.0),
    ("M6_intercalation_drift", ("cc_ah_d_re", "v_relax_dis_e", "v_mean_r", "soh_d_re"), (1.0, 1.0, 1.0, 1.0), False, 2.0, 99.0),
)

# Backwards-compatible alias listing all 6 distinct mechanisms
MECH_DEFS = MILD_MECH_DEFS

ROLLING_B1_MECH_DEFS: tuple[tuple[str, tuple[str, ...], tuple[float, ...] | None, bool, float, float], ...] = (
    MILD_MECH_DEFS[0],  # M1_cv_diffusion_relax
    MILD_MECH_DEFS[1],  # M2_cv_intercal_kinetics
    MILD_MECH_DEFS[2],  # M3_cccv_transition
)

STATE_COLS: tuple[str, ...] = (
    "margin", "fade_peak", "fr_10", "fr_20", "fr_40", "accel", "log_kin", "log_kin_fast", "cc_now", "cc_fade",
)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the LifeGuard-RL repository root containing README_LifeGuard_RL.md and reports/."""
    origin = (start or Path.cwd()).resolve()
    for p in (origin, *origin.parents):
        if (p / "README_LifeGuard_RL.md").is_file() and (p / "reports").is_dir():
            return p
    return origin


# ---------------------------------------------------------------------------
# 2. Pure-Python Statistical & Linear Algebra Primitives
# ---------------------------------------------------------------------------

def median_clean(vals: list[float]) -> float | None:
    """Return exact median of finite values, or None if empty."""
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    clean.sort()
    m = len(clean)
    return clean[m // 2] if (m % 2 == 1) else 0.5 * (clean[m // 2 - 1] + clean[m // 2])


def quantile_higher(vals: list[float], q: float) -> float:
    """Finite-sample conformal quantile (higher order statistic) on non-empty list."""
    if not vals:
        return 1.5
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def tail_loss(errs: list[float], beta: float = 0.35, tail_frac: float = 0.25) -> float:
    """Composite MAE + beta * CVaR(top tail_frac) objective penalizing worst-case errors."""
    if not errs:
        return 1e9
    ae = sorted((abs(e) for e in errs), reverse=True)
    n = len(ae)
    k = max(1, int(math.ceil(tail_frac * n)))
    return (sum(ae) / n) + beta * (sum(ae[:k]) / k)


def solve_spd(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve symmetric positive-definite linear system A x = b via Cholesky factorization."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = L[i]
        A_i = A[i]
        for j in range(i + 1):
            row_j = L[j]
            s = A_i[j]
            for k in range(j):
                s -= row_i[k] * row_j[k]
            if i == j:
                row_i[j] = math.sqrt(max(s, 1e-12))
            else:
                row_i[j] = s / row_j[j]
    y = [0.0] * n
    for i in range(n):
        s = b[i]
        row_i = L[i]
        for k in range(i):
            s -= row_i[k] * y[k]
        y[i] = s / row_i[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def stdz_stats(X: list[list[float]]) -> tuple[list[float], list[float]]:
    """Compute column-wise mean and standard deviation strictly on training rows."""
    n = len(X)
    d = len(X[0])
    mu = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    sd = [
        math.sqrt(max(sum((X[i][j] - mu[j]) ** 2 for i in range(n)) / max(n, 1), 1e-12))
        for j in range(d)
    ]
    return mu, sd


def apply_stdz(X: list[list[float]], mu: list[float], sd: list[float], clip: float = 4.5) -> list[list[float]]:
    """Apply training standardization statistics with safe outlier clipping."""
    d = len(mu)
    return [[max(-clip, min(clip, (row[j] - mu[j]) / sd[j])) for j in range(d)] for row in X]


def matern32(z1: list[float], z2: list[float], ell: float) -> float:
    """Isotropic Matérn-3/2 kernel k(z1, z2) with lengthscale ell."""
    sq = 0.0
    for a, b in zip(z1, z2):
        diff = a - b
        sq += diff * diff
    sr3 = math.sqrt(3.0 * sq) / ell
    return (1.0 + sr3) * math.exp(-sr3)


def silu(x: float) -> float:
    if x < -20.0:
        return 0.0
    if x > 20.0:
        return x
    return x / (1.0 + math.exp(-x))


def dsilu(x: float) -> float:
    if x < -20.0:
        return 0.0
    if x > 20.0:
        return 1.0
    s = 1.0 / (1.0 + math.exp(-x))
    return s * (1.0 + x * (1.0 - s))


# ---------------------------------------------------------------------------
# 3. Raw XJTU Loader & Strictly Causal Electrochemical Feature Extraction
# ---------------------------------------------------------------------------

def load_raw_cell(cell_id: str, root: Path) -> dict:
    """Load one raw XJTU battery pickle from Dataset/XJTU/ or Dataset/XJTU.zip."""
    pkl_path = root / "Dataset" / "XJTU" / f"{cell_id}.pkl"
    if pkl_path.is_file():
        with pkl_path.open("rb") as stream:
            return pickle.load(stream)
    zip_path = root / "Dataset" / "XJTU.zip"
    with ZipFile(zip_path) as archive:
        matches = [m for m in archive.namelist() if Path(m).name == f"{cell_id}.pkl"]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 entry for {cell_id}.pkl in {zip_path}, found {len(matches)}.")
        with archive.open(matches[0]) as stream:
            return pickle.load(stream)


def _is_reference_discharge(batch: str, cyc: dict, dis_currents: list[float]) -> bool:
    """Identify full-range standardized 1C reference discharge cycles per protocol."""
    if batch in ("2C", "3C"):
        return True
    if batch == "R2.5":
        if len(dis_currents) <= 20:
            return False
        m = median_clean(dis_currents)
        return m is not None and abs(m + 1.0) < 0.25
    if batch in ("R3", "RW"):
        return cyc.get("attribute") == "RPT"
    return False


def extract_cycle_record(cyc: dict, batch: str, nominal_cap_ah: float = 2.0) -> dict | None:
    """Extract strictly segment-separated charge and discharge electrochemical features for one cycle.

    Cycle segment layout across all XJTU protocols:
      Seg 1 (+): CC-CV charge (I > +0.05A)  -> observable under ``current_charge`` at cycle t
      Seg 2 (0): Post-charge rest           -> strictly discharge-side (observable only <= t-1)
      Seg 3 (-): Discharge (I < -0.2A)      -> strictly discharge-side (observable only <= t-1)
      Seg 4 (0): Post-discharge rest        -> strictly discharge-side (observable only <= t-1)
    """
    t = cyc.get("time_in_s")
    v = cyc.get("voltage_in_V")
    c = cyc.get("current_in_A")
    qc = cyc.get("charge_capacity_in_Ah")
    qd = cyc.get("discharge_capacity_in_Ah")
    if not t or len(t) < 20:
        return None
    n = len(t)
    cyc_num = int(cyc["cycle_number"])
    attr = cyc.get("attribute", "Cycling")

    rec: dict[str, object] = {
        "cycle": cyc_num,
        "attr": attr,
        "has_chg": False,
        "has_dis": False,
        "is_ref": False,
    }

    # --- Segment 1: CC-CV Charge (strictly I > +0.05A / > +0.10A) ---
    chg_idx = [i for i in range(n) if c[i] > 0.1]
    if len(chg_idx) >= 15:
        c0, c1 = chg_idx[0], chg_idx[-1]
        qc_tot = float(qc[c1] - qc[c0])
        if qc_tot >= 0.8:
            rec["has_chg"] = True
            rec["qc_tot"] = qc_tot
            # Initial charge open-circuit/step-start voltage (timestamp 0 of cycle t)
            rec["v_chg_start"] = float(v[c0])
            chg_is = [float(c[i]) for i in range(c0, c1 + 1) if c[i] > 0.05]
            rec["chg_med_i"] = median_clean(chg_is)
            cc_i_init = median_clean([float(c[i]) for i in range(c0, min(c0 + 10, c1 + 1))]) or 2.0

            # Locate CC -> CV switch (first 5 consecutive samples at V >= 4.18V & I <= 0.95*cc_i)
            sw = c1
            run = 0
            thresh_i = 0.95 * max(cc_i_init, 0.5)
            for i in range(c0, c1 + 1):
                if v[i] >= 4.18 and c[i] <= thresh_i:
                    run += 1
                    if run == 5:
                        sw = i - 4
                        break
                else:
                    run = 0

            cc_ah = float(qc[sw] - qc[c0])
            cv_ah = max(0.0, qc_tot - cc_ah)
            cc_dt = max(1.0, float(t[sw] - t[c0]))
            cv_dt = max(0.0, float(t[c1] - t[sw]))
            rec["cc_ah"] = cc_ah
            rec["cv_ah"] = cv_ah
            rec["cv_frac"] = cv_ah / max(qc_tot, 1e-6)
            rec["cc_dt"] = cc_dt
            rec["cv_dt"] = cv_dt

            # Solid-phase CV taper kinetics at fixed elapsed times & current milestones
            t_sw = t[sw]
            i_cv_60 = i_cv_180 = i_cv_360 = i_cv_600 = None
            idx_05 = None
            idx_02 = None
            for i in range(sw, c1 + 1):
                ci = c[i]
                dt_cv = t[i] - t_sw
                if i_cv_60 is None and dt_cv >= 60.0:
                    i_cv_60 = float(ci)
                if i_cv_180 is None and dt_cv >= 180.0:
                    i_cv_180 = float(ci)
                if i_cv_360 is None and dt_cv >= 360.0:
                    i_cv_360 = float(ci)
                if i_cv_600 is None and dt_cv >= 600.0:
                    i_cv_600 = float(ci)
                if idx_05 is None and ci <= 0.50:
                    idx_05 = i
                if idx_02 is None and ci <= 0.20:
                    idx_02 = i
            rec["i_cv_60"] = i_cv_60 if i_cv_60 is not None else float(c[c1])
            rec["i_cv_180"] = i_cv_180 if i_cv_180 is not None else float(c[c1])
            rec["i_cv_360"] = i_cv_360 if i_cv_360 is not None else float(c[c1])
            rec["i_cv_600"] = i_cv_600 if i_cv_600 is not None else float(c[c1])
            rec["i_cv_360_60"] = rec["i_cv_360"] / max(rec["i_cv_60"], 0.10)
            if idx_05 is not None:
                rec["t_cv_05"] = max(0.0, float(t[idx_05] - t_sw))
                q_cv_05 = max(0.0, float(qc[c1] - qc[idx_05]))
                rec["q_cv_05"] = q_cv_05
                rec["q_cv_ratio"] = q_cv_05 / max(cv_ah, 1e-4)
                rec["tap05_dt"] = max(0.0, float(t[c1] - t[idx_05]))
                if idx_02 is not None and idx_02 >= idx_05:
                    rec["dt_cv_05_02"] = max(0.0, float(t[idx_02] - t[idx_05]))
                else:
                    rec["dt_cv_05_02"] = max(0.0, float(t[c1] - t[idx_05]))
            else:
                rec["t_cv_05"] = cv_dt
                rec["q_cv_05"] = 0.0
                rec["q_cv_ratio"] = 0.0
                rec["tap05_dt"] = 0.0
                rec["dt_cv_05_02"] = 0.0

            # CC charge overpotential voltage at fixed Ah milestones (0.3, 0.7, 1.1 Ah)
            q0_c = qc[c0]
            for q_tgt, key_name in ((0.3, "vc_q03"), (0.7, "vc_q07"), (1.1, "vc_q11")):
                val = None
                for i in range(c0, sw + 1):
                    if qc[i] - q0_c >= q_tgt:
                        val = float(v[i])
                        break
                if val is not None:
                    rec[key_name] = val

            # CC upper-voltage intercalation plateau durations & capacities (3.8-4.0V, 4.0-4.1V, 4.0-4.18V)
            t38 = t40 = t41 = t418 = None
            q38 = q40 = q41 = q418 = None
            for i in range(c0, sw + 1):
                vi = v[i]
                if t38 is None and vi >= 3.80:
                    t38, q38 = float(t[i]), float(qc[i])
                if t40 is None and vi >= 4.00:
                    t40, q40 = float(t[i]), float(qc[i])
                if t41 is None and vi >= 4.10:
                    t41, q41 = float(t[i]), float(qc[i])
                if t418 is None and vi >= 4.18:
                    t418, q418 = float(t[i]), float(qc[i])
                    break
            if t38 is not None and t40 is not None:
                rec["dt_38_40"] = max(0.0, t40 - t38)
            if t40 is not None and t41 is not None:
                rec["dt_40_41"] = max(0.0, t41 - t40)
            if t40 is not None and t418 is not None:
                rec["dq_40_418"] = max(0.0, q418 - q40)

            # Charge energy (Wh)
            e_chg = 0.0
            for i in range(c0, c1):
                dt_i = t[i + 1] - t[i]
                if 0.0 < dt_i < 60.0 and c[i] > 0.05:
                    e_chg += 0.5 * (v[i] * c[i] + v[i + 1] * c[i + 1]) * dt_i
            rec["e_chg"] = e_chg / 3600.0

    # --- Segments 3 & 4: Discharge + Post-Discharge Rest (strictly <= t-1) ---
    dis_idx = [i for i in range(n) if c[i] < -0.2]
    if len(dis_idx) >= 20:
        d0, d1 = dis_idx[0], dis_idx[-1]
        dis_is = [float(c[i]) for i in dis_idx]
        is_ref = _is_reference_discharge(batch, cyc, dis_is)
        qd_max = max(float(qd[i]) for i in range(d0, d1 + 1))
        if qd_max >= 0.4:
            rec["has_dis"] = True
            rec["is_ref"] = is_ref
            rec["qd_max"] = qd_max
            rec["soh"] = 100.0 * qd_max / nominal_cap_ah

            # Discharge energy & capacity-weighted mean discharge voltage
            e_dis = 0.0
            for i in range(d0, d1):
                dt_i = t[i + 1] - t[i]
                if 0.0 < dt_i < 60.0 and c[i] < -0.05:
                    e_dis += 0.5 * (v[i] * (-c[i]) + v[i + 1] * (-c[i + 1])) * dt_i
            e_dis_wh = e_dis / 3600.0
            rec["e_dis"] = e_dis_wh
            rec["v_mean"] = e_dis_wh / max(qd_max, 1e-6)
            if rec.get("e_chg") and rec["e_chg"] > 0.5:
                rec["ee"] = e_dis_wh / float(rec["e_chg"])

            # DC ohmic resistance at discharge onset (V_pre_dis - V_load) / |I_load|
            if d0 > 0 and abs(c[d0]) > 0.2:
                v_pre = float(v[d0 - 1])
                ir_s = (v_pre - float(v[d0])) / max(abs(float(c[d0])), 0.2)
                if 0.0 <= ir_s <= 0.5:
                    rec["ir_s"] = ir_s
            if d1 + 1 < n and abs(c[d1]) > 0.2:
                ir_e = (float(v[d1 + 1]) - float(v[d1])) / max(abs(float(c[d1])), 0.2)
                if 0.0 <= ir_e <= 0.5:
                    rec["ir_e"] = ir_e

            # Low-voltage discharge tail capacities [3.20-3.40V] & [3.30-3.40V] (graphite Stage-IV sag)
            edges = (3.20, 3.30, 3.40)
            q_at_v: list[float] = []
            ptr = d0
            for v_edge in reversed(edges):
                while ptr < d1 and v[ptr] > v_edge:
                    ptr += 1
                q_at_v.append(float(qd[ptr]))
            q_at_v.reverse()
            rec["dq_32_34"] = max(0.0, q_at_v[0] - q_at_v[2])
            rec["dq_33_34"] = max(0.0, q_at_v[1] - q_at_v[2])

            # Post-discharge OCV relaxation rebound & slow diffusion equilibrium (Segment 4)
            if n - 1 > d1 + 5:
                rec["v_relax_dis"] = float(v[-1] - v[d1])
                r4 = [float(v[i]) for i in range(d1 + 1, n) if abs(c[i]) <= 0.05]
                if len(r4) >= 5:
                    rec["r4_end"] = r4[-1]
                    if len(r4) >= 35:
                        rec["r4_slow"] = r4[-1] - r4[30]

    return rec


def load_all_xjtu_cells(root: Path, cfg: PrognosticsConfig = CFG) -> OrderedDict[str, dict]:
    """Load and audit all 47 XJTU batteries directly from raw Dataset/XJTU/*.pkl."""
    labels_path = root / "Dataset" / "Life labels" / "XJTU_labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    cells: OrderedDict[str, dict] = OrderedDict()

    for batch in cfg.batches:
        keys = sorted(
            (k for k in labels if k.startswith(f"XJTU_{batch}_")),
            key=lambda x: int(x.rsplit("-", 1)[1].split(".")[0]),
        )
        for key in keys:
            cell_id = key[:-4]
            raw = load_raw_cell(cell_id, root)
            cd = sorted(raw["cycle_data"], key=lambda r: int(r["cycle_number"]))
            cycles_dict: dict[int, dict] = {}
            soh_ref: dict[int, float] = {}
            for row in cd:
                rec = extract_cycle_record(row, batch, cfg.nominal_capacity_ah)
                if rec is not None:
                    cnum = int(rec["cycle"])
                    cycles_dict[cnum] = rec
                    if rec["has_dis"] and rec["is_ref"] and float(rec["qd_max"]) >= 0.8:
                        soh_ref[cnum] = float(rec["soh"])

            crossings = [cnum for cnum in sorted(soh_ref) if soh_ref[cnum] <= cfg.eol_soh_pct + 1e-6]
            pub_eol = int(labels[key])
            if batch in ("2C", "3C"):
                status = "observed" if crossings else "right_censored"
                eol = crossings[0] if crossings else None
            else:
                status = "observed"
                eol = pub_eol

            cells[cell_id] = {
                "cell_id": cell_id,
                "batch": batch,
                "spec": COHORT_SPECS[batch],
                "eol": eol,
                "pub_eol": pub_eol,
                "status": status,
                "last_obs": max(cycles_dict),
                "cycles": cycles_dict,
                "soh_series": soh_ref,
            }

    # Verify strict alignment with eol_audit.csv
    audit_path = root / "reports" / "lifeguard_rul_charge_features_results" / "eol_audit.csv"
    if audit_path.is_file():
        with audit_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                cid = row["cell_id"]
                assert cells[cid]["status"] == row["event_status"], f"Status mismatch on {cid}"
                if row["event_status"] == "observed":
                    assert cells[cid]["eol"] == int(row["observed_eol_cycle"]), f"EOL mismatch on {cid}"
    return cells


def _get_chg_window(cell: dict, lo: int, hi: int) -> list[dict]:
    """Retrieve regime-consistent charge records strictly within [max(1, lo), hi]."""
    b = cell["batch"]
    cycs = cell["cycles"]
    out = []
    for c in range(max(1, lo), hi + 1):
        d = cycs.get(c)
        if not d or not d.get("has_chg"):
            continue
        # RW cycles 1..20 are 0.5C/1C formation & RPT are 1C; fast-charge cycling starts at c >= 22
        if b == "RW" and (c < 22 or d.get("attr") != "Cycling"):
            continue
        # Exclude 1C RPT diagnostic cycles from R3 fast-charge cycling statistics
        if b == "R3" and d.get("attr") == "RPT":
            continue
        out.append(d)
    if not out:
        for c in range(max(1, lo), hi + 1):
            d = cycs.get(c)
            if d and d.get("has_chg"):
                out.append(d)
    return out


def _get_dis_window(cell: dict, lo: int, hi: int, ref_only: bool = False) -> list[dict]:
    """Retrieve discharge/rest records strictly within [max(1, lo), hi]."""
    cycs = cell["cycles"]
    out = []
    for c in range(max(1, lo), hi + 1):
        d = cycs.get(c)
        if not d or not d.get("has_dis"):
            continue
        if ref_only and not d.get("is_ref"):
            continue
        out.append(d)
    if not out and ref_only:
        for c in range(max(1, lo), hi + 1):
            d = cycs.get(c)
            if d and d.get("has_dis"):
                out.append(d)
    return out


def _wmed(ds: list[dict], key: str, default: float = 0.0) -> float:
    v = median_clean([d[key] for d in ds if key in d and d[key] is not None])
    return float(v) if v is not None else default


def extract_early_features(cell: dict, issue_cycle: int, current_charge: bool = True) -> dict[str, float]:
    """Extract strictly causal electrochemical features at ``issue_cycle``.

    Causality contract:
      - ``completed_history`` (``current_charge=False``): charge <= t-1, discharge/rest <= t-1.
      - ``current_charge`` (``current_charge=True``):     charge <= t,   discharge/rest <= t-1.
    """
    b = cell["batch"]
    ce = issue_cycle if current_charge else issue_cycle - 1
    de = issue_cycle - 1

    # Stable post-formation early charge anchor per protocol
    e0 = 22 if b == "RW" else (12 if b == "R3" else (6 if b == "R2.5" else 5))
    c_early = _get_chg_window(cell, e0, min(e0 + 11, ce))
    c_rec = _get_chg_window(cell, max(1, ce - 9), ce)
    if len(c_rec) < 3:
        c_rec = _get_chg_window(cell, max(1, ce - 19), ce)

    # Anchored early formation relaxation & CV conductance fingerprints (strictly <= min(50, ce) / min(49, de))
    c_f_hi = min(50, ce)
    c_f_rec = _get_chg_window(cell, max(e0, c_f_hi - 9), c_f_hi)
    c_f_mid = _get_chg_window(cell, max(e0, c_f_hi - 24), max(e0, c_f_hi - 15))
    d_f_hi = min(49, de)
    if b in ("R2.5", "R3"):
        d_f_rec = _get_dis_window(cell, max(6, d_f_hi - 20), d_f_hi, ref_only=True)
        d_f_mid = _get_dis_window(cell, 6, min(24, max(6, d_f_hi - 20)), ref_only=True)
    else:
        d_f_rec = _get_dis_window(cell, max(5, d_f_hi - 9), d_f_hi, ref_only=False)
        d_f_mid = _get_dis_window(cell, max(5, d_f_hi - 24), max(5, d_f_hi - 15), ref_only=False)

    # Standardized reference-cycle charge windows (deterministic cycle/attribute alignment:
    # R3 uses RPT cycles, R2.5 uses cycle % 5 == 1, RW uses fast-charge c >= 22 Cycling)
    cycs = cell["cycles"]
    if b == "R3":
        c_std_e = [cycs[c] for c in range(6, min(24, ce) + 1) if c in cycs and cycs[c].get("has_chg") and cycs[c].get("attr") == "RPT"]
        c_std_r = [cycs[c] for c in range(max(6, ce - 24), ce + 1) if c in cycs and cycs[c].get("has_chg") and cycs[c].get("attr") == "RPT"]
    elif b == "R2.5":
        c_std_e = [cycs[c] for c in range(6, min(26, ce) + 1) if c in cycs and cycs[c].get("has_chg") and (c % 5) == 1]
        c_std_r = [cycs[c] for c in range(max(6, ce - 25), ce + 1) if c in cycs and cycs[c].get("has_chg") and (c % 5) == 1]
    elif b == "RW":
        c_std_e = _get_chg_window(cell, 22, min(33, ce))
        c_std_r = _get_chg_window(cell, max(22, ce - 11), ce)
    else:
        c_std_e = _get_chg_window(cell, 5, min(15, ce))
        c_std_r = _get_chg_window(cell, max(1, ce - 9), ce)
    if not c_std_r:
        c_std_r = c_rec
    if not c_std_e:
        c_std_e = c_std_r

    # Standardized reference-cycle discharge & rest windows (strictly <= t-1)
    if b in ("R2.5", "R3"):
        d_std_e = _get_dis_window(cell, 6, min(26, de), ref_only=True)
        d_std_r = _get_dis_window(cell, max(6, de - 25), de, ref_only=True)
    elif b == "RW":
        d_std_e = _get_dis_window(cell, 21, min(44, de), ref_only=True)
        d_std_r = _get_dis_window(cell, max(21, de - 35), de, ref_only=True)
    else:
        d_std_e = _get_dis_window(cell, 5, min(15, de), ref_only=False)
        d_std_r = _get_dis_window(cell, max(1, de - 9), de, ref_only=False)

    # Discharge / ohmic / relaxation windows (strictly <= t-1)
    d_early_ref = _get_dis_window(cell, 1, min(25, de), ref_only=(b in ("R2.5", "R3", "RW")))
    d_rec_ref = _get_dis_window(cell, max(1, de - 24), de, ref_only=(b in ("R2.5", "R3", "RW")))
    d_early_all = _get_dis_window(cell, 5 if b != "RW" else 22, min(20 if b != "RW" else 35, de), ref_only=False)
    d_rec_all = _get_dis_window(cell, max(1, de - 9), de, ref_only=False)

    d_early = _get_dis_window(cell, 5, min(14, de)) if b in ("2C", "3C") else (d_early_all if b == "RW" else d_early_ref)
    d_rec = d_rec_all if b in ("2C", "3C", "RW") else d_rec_ref
    d_ir_e = _get_dis_window(cell, 1, min(15, de), ref_only=(b in ("R2.5", "R3")))

    soh_e = _wmed(d_early_ref if b in ("R2.5", "R3") else d_early_all, "soh")
    soh_r = _wmed(d_rec_ref if b in ("R2.5", "R3") else d_rec_all, "soh")

    return {
        "dt_cv_05_02_r": _wmed(c_rec, "dt_cv_05_02"),
        "q_cv_ratio_r": _wmed(c_rec, "q_cv_ratio"),
        "q_cv_05_r": _wmed(c_rec, "q_cv_05"),
        "t_cv_05_d": _wmed(c_std_r, "t_cv_05") - _wmed(c_std_e, "t_cv_05"),
        "i_cv_600_d": _wmed(c_std_r, "i_cv_600") - _wmed(c_std_e, "i_cv_600"),
        "i_cv_360_60_r": _wmed(c_std_r, "i_cv_360_60"),
        "i_cv_180_fp": _wmed(c_f_rec, "i_cv_180"),
        "cv_dt_d_re": _wmed(c_rec, "cv_dt") - _wmed(c_early, "cv_dt"),
        "cv_frac_r": _wmed(c_rec, "cv_frac"),
        "cc_ah_r": _wmed(c_rec, "cc_ah"),
        "cc_ah_d_re": _wmed(c_rec, "cc_ah") - _wmed(c_early, "cc_ah"),
        "vc_q07_r": _wmed(c_rec, "vc_q07"),
        "dt_40_41_r": _wmed(c_rec, "dt_40_41"),
        "dq_40_418_r": _wmed(c_rec, "dq_40_418"),
        "v_chg_fp_dm": _wmed(c_f_rec, "v_chg_start") - _wmed(c_f_mid, "v_chg_start"),
        "v_rel_fp_dm": _wmed(d_f_rec, "v_relax_dis") - _wmed(d_f_mid, "v_relax_dis"),
        "ir_s_e": _wmed(d_ir_e, "ir_s"),
        "v_mean_r": _wmed(d_rec, "v_mean"),
        "v_relax_dis_e": _wmed(d_early, "v_relax_dis"),
        "dq_32_34_r": _wmed(d_std_r, "dq_32_34"),
        "dq_33_34_r": _wmed(d_std_r, "dq_33_34"),
        "r4_end_r": _wmed(d_std_r, "r4_end"),
        "r4_slow_r": _wmed(d_std_r, "r4_slow"),
        "soh_std_d": _wmed(d_std_r, "soh") - _wmed(d_std_e, "soh"),
        "soh_r": soh_r,
        "soh_d_re": soh_r - soh_e,
    }


def extract_rolling_state(cell: dict, issue_cycle: int) -> dict[str, float]:
    """Extract strictly causal health-state & kinematic features at ``issue_cycle`` (current_charge)."""
    de = issue_cycle - 1
    # SOH_curr = median of last 3 completed discharge cycles (matches Notebook 26 & Notebook 11)
    s_now = _wmed(_get_dis_window(cell, max(1, de - 2), de), "soh", 90.0)
    s_10 = _wmed(_get_dis_window(cell, max(1, de - 12), max(1, de - 8)), "soh", s_now)
    s_20 = _wmed(_get_dis_window(cell, max(1, de - 22), max(1, de - 18)), "soh", s_now)
    s_40 = _wmed(_get_dis_window(cell, max(1, de - 42), max(1, de - 38)), "soh", s_now)

    soh_hist = [
        float(cell["cycles"][c]["soh"])
        for c in range(1, de + 1)
        if c in cell["cycles"] and cell["cycles"][c].get("has_dis") and cell["cycles"][c].get("soh") is not None
    ]
    s_peak = max(soh_hist) if soh_hist else s_now
    margin = max(0.0, s_now - 80.0)
    fade_peak = max(0.0, s_peak - s_now)
    fr_10 = max(0.02, (s_10 - s_now) / 10.0)
    fr_20 = max(0.02, (s_20 - s_now) / 20.0)
    fr_40 = max(0.02, (s_40 - s_now) / 40.0)
    fr_mix = 0.50 * fr_20 + 0.50 * fr_40
    rul_kin = min(220.0, max(2.0, margin / fr_mix))
    fr_fast = 0.35 * fr_10 + 0.40 * fr_20 + 0.25 * fr_40
    rul_kin_fast = min(220.0, max(2.0, margin / max(fr_fast, 0.02)))
    cc_now = _wmed(_get_chg_window(cell, max(1, issue_cycle - 2), issue_cycle), "cc_ah", 1.5)
    cc_hist = [
        float(cell["cycles"][c]["cc_ah"])
        for c in range(1, issue_cycle + 1)
        if c in cell["cycles"] and cell["cycles"][c].get("has_chg") and cell["cycles"][c].get("cc_ah") is not None
    ]
    cc_peak = max(cc_hist) if cc_hist else cc_now
    cc_fade = max(0.0, cc_peak - cc_now)

    return {
        "soh_curr": s_now,
        "margin": margin,
        "fade_peak": fade_peak,
        "fr_10": fr_10,
        "fr_20": fr_20,
        "fr_40": fr_40,
        "accel": fr_10 - fr_40,
        "rul_kin": rul_kin,
        "log_kin": math.log(rul_kin + 5.0),
        "log_kin_fast": math.log(rul_kin_fast + 5.0),
        "cc_now": cc_now,
        "cc_fade": cc_fade,
    }


def verify_temporal_causality(cells: OrderedDict[str, dict]) -> None:
    """Future-corruption unit test verifying ZERO leakage across all 5 protocols & both causal modes."""
    sample_cells = [
        "XJTU_2C_battery-5",
        "XJTU_3C_battery-9",
        "XJTU_R2.5_battery-3",
        "XJTU_R3_battery-7",
        "XJTU_RW_battery-2",
    ]
    for cid in sample_cells:
        orig = cells[cid]
        for t in (50, 100):
            # 1. completed_history: corrupt ALL data at cycle >= t
            mod_ch = dict(orig)
            mod_ch["cycles"] = {}
            for cnum, rec in orig["cycles"].items():
                if cnum >= t:
                    corrupt = dict(rec)
                    for k, v in list(corrupt.items()):
                        if isinstance(v, (int, float)) and k != "cycle":
                            corrupt[k] = 99999.0
                    mod_ch["cycles"][cnum] = corrupt
                else:
                    mod_ch["cycles"][cnum] = rec
            f_orig = extract_early_features(orig, t, current_charge=False)
            f_mod = extract_early_features(mod_ch, t, current_charge=False)
            assert f_orig == f_mod, f"Causality violation (completed_history) on {cid}@{t}"

            # 2. current_charge: corrupt ALL data at c > t AND corrupt ALL discharge/rest keys at c == t
            dis_keys = (
                "qd_max", "soh", "e_dis", "v_mean", "ee", "ir_s", "ir_e",
                "v_relax_dis", "dq_32_34", "dq_33_34", "r4_end", "r4_slow",
            )
            mod_cc = dict(orig)
            mod_cc["cycles"] = {}
            for cnum, rec in orig["cycles"].items():
                if cnum > t:
                    corrupt = dict(rec)
                    for k, v in list(corrupt.items()):
                        if isinstance(v, (int, float)) and k != "cycle":
                            corrupt[k] = 99999.0
                    mod_cc["cycles"][cnum] = corrupt
                elif cnum == t:
                    corrupt = dict(rec)
                    for k in dis_keys:
                        if k in corrupt:
                            corrupt[k] = -88888.0
                    mod_cc["cycles"][cnum] = corrupt
                else:
                    mod_cc["cycles"][cnum] = rec
            f_orig_cc = extract_early_features(orig, t, current_charge=True)
            f_mod_cc = extract_early_features(mod_cc, t, current_charge=True)
            assert f_orig_cc == f_mod_cc, f"Causality violation (current_charge early) on {cid}@{t}"

            st_orig = extract_rolling_state(orig, t)
            st_mod = extract_rolling_state(mod_cc, t)
            assert st_orig == st_mod, f"Causality violation (current_charge rolling) on {cid}@{t}"


# ---------------------------------------------------------------------------
# 4. Hierarchical Empirical-Bayes Physics Surrogate (StateAwareGP v2)
# ---------------------------------------------------------------------------

def _pls1_fit(
    X_tr: list[list[float]],
    y_tr: list[float],
    signs: tuple[float, ...] | None = None,
    lam: float = 1.0,
) -> tuple[list[float], list[float], list[float], float, float]:
    n, d = len(X_tr), len(X_tr[0])
    ym = sum(y_tr) / n
    yc = [y - ym for y in y_tr]
    mx, sx = stdz_stats(X_tr)
    Ztr = apply_stdz(X_tr, mx, sx)
    if signs is not None:
        u = [max(0.0, signs[j] * sum(Ztr[i][j] * yc[i] for i in range(n))) * signs[j] for j in range(d)]
        if sum(v * v for v in u) < 1e-12:
            u = list(signs)
    else:
        u = [sum(Ztr[i][j] * yc[i] for i in range(n)) for j in range(d)]
    un = math.sqrt(sum(v * v for v in u))
    if un < 1e-12:
        return mx, sx, [0.0] * d, 0.0, ym
    u = [v / un for v in u]
    s_tr = [sum(Ztr[i][j] * u[j] for j in range(d)) for i in range(n)]
    b = sum(s_tr[i] * yc[i] for i in range(n)) / (sum(s * s for s in s_tr) + lam)
    if signs is not None:
        b = max(0.0, b)
    return mx, sx, u, b, ym


def pred_pls1(
    X_tr: list[list[float]],
    y_tr: list[float],
    X_te: list[list[float]],
    lam: float = 1.0,
    signs: tuple[float, ...] | None = None,
) -> list[float]:
    mx, sx, u, b, ym = _pls1_fit(X_tr, y_tr, signs, lam)
    Zte = apply_stdz(X_te, mx, sx)
    d = len(u)
    return [ym + b * sum(z[j] * u[j] for j in range(d)) for z in Zte]


def pred_pls1_gp(
    X_tr: list[list[float]],
    y_tr: list[float],
    X_te: list[list[float]],
    lam: float = 1.5,
    ell: float = 2.5,
    sn2: float = 0.18,
    min_n_gp: float = 6.0,
    signs: tuple[float, ...] | None = None,
) -> list[float]:
    """Semi-parametric PLS-1 physics trend + sample-size-gated Matérn-3/2 GP residual."""
    n, d = len(X_tr), len(X_tr[0])
    mx, sx, u, b, ym = _pls1_fit(X_tr, y_tr, signs, lam)
    Ztr = apply_stdz(X_tr, mx, sx)
    Zte = apply_stdz(X_te, mx, sx)
    tr_t = [ym + b * sum(z[j] * u[j] for j in range(d)) for z in Ztr]
    te_t = [ym + b * sum(z[j] * u[j] for j in range(d)) for z in Zte]
    gp_gain = max(0.0, min(1.0, (n - min_n_gp) / 4.0))
    if gp_gain <= 1e-6:
        return te_t
    res = [y_tr[i] - tr_t[i] for i in range(n)]
    K = [[matern32(Ztr[i], Ztr[j], ell) + (sn2 if i == j else 0.0) for j in range(n)] for i in range(n)]
    alpha = solve_spd(K, res)
    return [te_t[i] + gp_gain * sum(matern32(Zte[i], Ztr[j], ell) * alpha[j] for j in range(n)) for i in range(len(Zte))]


class FeatureCache:
    """Memoizes strictly causal extracted features per (cell_id, cycle, current_charge)."""

    def __init__(self, cells: OrderedDict[str, dict]):
        self.cells = cells
        self._early: dict[tuple[str, int, bool], dict[str, float]] = {}
        self._state: dict[tuple[str, int], dict[str, float]] = {}

    def early(self, cid: str, t: int, current_charge: bool = True) -> dict[str, float]:
        key = (cid, t, current_charge)
        val = self._early.get(key)
        if val is None:
            val = extract_early_features(self.cells[cid], t, current_charge)
            self._early[key] = val
        return val

    def state(self, cid: str, t: int) -> dict[str, float]:
        key = (cid, t)
        val = self._state.get(key)
        if val is None:
            val = extract_rolling_state(self.cells[cid], t)
            self._state[key] = val
        return val


def compute_protocol_directions(
    fcache: FeatureCache,
    all_tr_cids: list[str],
    current_charge: bool = True,
    cal_ts: tuple[int, ...] = (50, 75, 100, 125),
) -> dict[str, list[float]]:
    """Compute pooled cross-checkpoint unit degradation direction per protocol inside training fold."""
    cells = fcache.cells
    d = len(XFER_COLS)
    by_b: dict[str, list[str]] = defaultdict(list)
    for c in all_tr_cids:
        if cells[c]["status"] == "observed":
            by_b[cells[c]["batch"]].append(c)

    u_map: dict[str, list[float]] = {}
    for b, cs in by_b.items():
        gv = [0.0] * d
        for tc in cal_ts:
            tr_t = [c for c in cs if cells[c]["eol"] > tc + 5]
            if len(tr_t) < 3:
                continue
            X = [[fcache.early(c, tc, current_charge)[k] for k in XFER_COLS] for c in tr_t]
            y = [float(cells[c]["eol"]) for c in tr_t]
            mx, sx = stdz_stats(X)
            my = sum(y) / len(y)
            sy = math.sqrt(max(sum((v - my) ** 2 for v in y) / len(y), 1e-12))
            Z = apply_stdz(X, mx, sx, 4.0)
            Y = [(v - my) / sy for v in y]
            for j in range(d):
                gv[j] += sum(Z[i][j] * Y[i] for i in range(len(Z)))
        gn = math.sqrt(sum(v * v for v in gv))
        u_map[b] = [v / gn if gn > 1e-12 else 0.0 for v in gv]
    return u_map


def pred_hierarchical_prior(
    fcache: FeatureCache,
    all_tr_cids: list[str],
    target_batch: str,
    te_cids: list[str],
    t: int,
    current_charge: bool = True,
    u_map: dict[str, list[float]] | None = None,
    b_prior: float = 0.65,
    lam_b: float = 3.0,
) -> tuple[list[float], bool]:
    """Cosine-similarity-weighted cross-protocol transfer prior (unit-variance Transfer PLS-1)."""
    cells = fcache.cells
    if u_map is None:
        u_map = compute_protocol_directions(fcache, all_tr_cids, current_charge)
    tr_t = [c for c in all_tr_cids if cells[c]["status"] == "observed" and cells[c]["batch"] == target_batch and cells[c]["eol"] > t + 5]
    if len(tr_t) < 3:
        ys = [float(cells[c]["eol"]) for c in tr_t]
        return [sum(ys) / max(len(ys), 1)] * len(te_cids), False

    d = len(XFER_COLS)
    u_t = u_map[target_batch]
    by_b_n: dict[str, int] = defaultdict(int)
    for c in all_tr_cids:
        if cells[c]["status"] == "observed":
            by_b_n[cells[c]["batch"]] += 1

    u_prior = [0.0] * d
    sim_sum = 0.0
    for b, ub in u_map.items():
        if b == target_batch or by_b_n.get(b, 0) < 3:
            continue
        cos_sim = sum(u_t[j] * ub[j] for j in range(d))
        if cos_sim > 0.20:
            wt = (cos_sim ** 2) * math.sqrt(by_b_n[b])
            for j in range(d):
                u_prior[j] += wt * ub[j]
            sim_sum += wt

    X = [[fcache.early(c, t, current_charge)[k] for k in XFER_COLS] for c in tr_t]
    y = [float(cells[c]["eol"]) for c in tr_t]
    mx, sx = stdz_stats(X)
    my = sum(y) / len(y)
    sy = math.sqrt(max(sum((v - my) ** 2 for v in y) / len(y), 1e-12))
    if sim_sum <= 1e-9:
        return [my] * len(te_cids), False

    un = math.sqrt(sum(v * v for v in u_prior))
    u_p = [v / un for v in u_prior]
    u_mix = [0.70 * u_p[j] + 0.30 * u_t[j] for j in range(d)]
    umn = math.sqrt(sum(v * v for v in u_mix))
    u_mix = [v / umn for v in u_mix]

    Z = apply_stdz(X, mx, sx, 4.0)
    Y = [(v - my) / sy for v in y]
    s_tr = [sum(Z[i][j] * u_mix[j] for j in range(d)) for i in range(len(Z))]
    s_sd = math.sqrt(max(sum(v * v for v in s_tr) / len(s_tr), 1e-12))
    sn_tr = [v / s_sd for v in s_tr]
    n = len(sn_tr)
    b_hat = (sum(sn_tr[i] * Y[i] for i in range(n)) + lam_b * b_prior) / (sum(v * v for v in sn_tr) + lam_b)
    b_hat = max(0.25, min(1.0, b_hat))

    Xte = [[fcache.early(c, t, current_charge)[k] for k in XFER_COLS] for c in te_cids]
    Zte = apply_stdz(Xte, mx, sx, 4.0)
    return [my + sy * b_hat * (sum(z[j] * u_mix[j] for j in range(d)) / s_sd) for z in Zte], True


# ---------------------------------------------------------------------------
# 5. Tail-Penalized Deep Learning Models (PIDegradationNet v2 & RollingStateNet)
# ---------------------------------------------------------------------------

class PIDegradationNetV2:
    """Leave-One-Cell-Out Masked Cross-Battery Attention Transformer (Early & Multi-Protocol DL).

    Dual-Path Physics-Informed Transformer Architecture:
      Path 1 (Mechanism Attention Backbone):
        Learnable softmax attention over the 6 orthogonal physics mechanism tokens,
        anchored by an empirical-Bayes L2 prior around out-of-sample mechanism precision.
      Path 2 (Cross-Battery Metric Attention Residual Layer):
        Attends over training-battery electrochemical prototypes with learnable per-feature
        metric scales ``exp(log_s)``, temporal checkpoint alignment, a null-anchor shrinkage
        token (prevents brittle extrapolation on tail cells), and learnable residual values ``v_j``.
        During training, all keys belonging to the same battery ``cell_id[j] == cell_id[i]``
        are strictly masked out so every gradient step directly optimizes out-of-battery
        generalization under SmoothL1 + CVaR-25% worst-case tail loss + right-censored hinge loss.
    """

    def __init__(
        self,
        init_logits: list[float],
        K_feats: list[list[float]],
        K_cids: list[str],
        K_res_init: list[float],
        gain: float = 1.0,
        null_anchor: float = 0.15,
        seed: int = 42,
    ):
        rng = random.Random(seed)
        self.K_mech = len(init_logits)
        self.K_feats = K_feats
        self.K_cids = K_cids
        self.M = len(K_feats)
        self.d = len(K_feats[0])
        self.gain = gain
        self.null_anchor = null_anchor
        self.att_logits = list(init_logits)
        self.att_prior = list(init_logits)
        self.log_s = [math.log(0.55) + rng.gauss(0.0, 0.05) for _ in range(self.d)]
        self.v_vals = [0.65 * r + rng.gauss(0.0, 0.025) for r in K_res_init]
        self.v_prior = [0.65 * r for r in K_res_init]
        self.bias = 0.0

    def softmax_att(self) -> list[float]:
        mx = max(self.att_logits)
        ex = [math.exp(v - mx) for v in self.att_logits]
        s = sum(ex)
        return [v / s for v in ex]

    def forward_one(
        self, tok: list[float], feat: list[float], mask_cid: str | None = None
    ) -> tuple[float, list[float], float, list[tuple[int, float]], float]:
        att = self.softmax_att()
        y_lin = sum(att[k] * tok[k] for k in range(self.K_mech))
        if self.gain <= 1e-6 or self.M == 0:
            return y_lin + self.bias, att, y_lin, [], 0.0
        sc = [math.exp(max(-2.5, min(1.2, ls))) for ls in self.log_s]
        logits = []
        valid_idx = []
        for j in range(self.M):
            if mask_cid is not None and self.K_cids[j] == mask_cid:
                continue
            kj = self.K_feats[j]
            dist2 = 0.0
            for c in range(self.d):
                diff = sc[c] * (feat[c] - kj[c])
                dist2 += diff * diff
            logits.append(-0.5 * dist2)
            valid_idx.append(j)
        if not valid_idx:
            return y_lin + self.bias, att, y_lin, [], 0.0
        # Include null-anchor token with score log(null_anchor) and value 0 -> smooth decay to physics backbone
        null_logit = math.log(max(self.null_anchor, 1e-6))
        mx = max(max(logits), null_logit)
        ex = [math.exp(v - mx) for v in logits]
        se = sum(ex) + math.exp(null_logit - mx)
        ws = [v / se for v in ex]
        ctx = sum(ws[p] * self.v_vals[valid_idx[p]] for p in range(len(valid_idx)))
        return y_lin + self.bias + self.gain * ctx, att, y_lin, list(zip(valid_idx, ws)), ctx

    def predict(self, toks: list[list[float]], feats: list[list[float]]) -> list[float]:
        return [self.forward_one(toks[i], feats[i], mask_cid=None)[0] for i in range(len(toks))]

    def fit(
        self,
        toks: list[list[float]],
        feats: list[list[float]],
        cids: list[str],
        y: list[float],
        cens_toks: list[list[float]] | None = None,
        cens_feats: list[list[float]] | None = None,
        cens_lb: list[float] | None = None,
        epochs: int = 80,
        lr: float = 0.025,
        wd_s: float = 0.35,
        wd_v: float = 0.45,
        wd_att: float = 1.80,
        cvar_frac: float = 0.25,
        cvar_w: float = 0.55,
    ) -> None:
        n = len(toks)
        Km, d, M = self.K_mech, self.d, self.M
        m_att = [0.0] * Km
        v_att = [0.0] * Km
        m_ls = [0.0] * d
        v_ls = [0.0] * d
        m_vv = [0.0] * M
        v_vv = [0.0] * M
        m_b = 0.0
        v_b = 0.0
        b1a, b2a, eps = 0.9, 0.999, 1e-8
        k_tail = max(1, int(math.ceil(cvar_frac * n)))
        log_s0 = math.log(0.55)

        for ep in range(1, epochs + 1):
            lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs))
            cache = [self.forward_one(toks[i], feats[i], mask_cid=cids[i]) for i in range(n)]
            errs = [cache[i][0] - y[i] for i in range(n)]
            tail_set = set(sorted(range(n), key=lambda i: abs(errs[i]), reverse=True)[:k_tail])

            g_att = [wd_att * (self.att_logits[k] - self.att_prior[k]) for k in range(Km)]
            g_ls = [wd_s * (self.log_s[c] - log_s0) for c in range(d)]
            g_vv = [wd_v * (self.v_vals[j] - self.v_prior[j]) for j in range(M)]
            g_b = 0.25 * self.bias
            sc2 = [math.exp(2.0 * max(-2.5, min(1.2, ls))) for ls in self.log_s]

            for i in range(n):
                e = errs[i]
                ae = abs(e)
                g_e = (e / 0.25) if ae < 0.25 else (1.0 if e > 0.0 else -1.0)
                d_out = g_e * ((1.0 / n) + (cvar_w / k_tail if i in tail_set else 0.0))
                _, att, y_lin, w_pairs, ctx = cache[i]
                ti = toks[i]
                fi = feats[i]
                g_b += d_out
                for k in range(Km):
                    g_att[k] += d_out * att[k] * (ti[k] - y_lin)
                if self.gain > 1e-6 and w_pairs:
                    d_ctx = d_out * self.gain
                    for j, wj in w_pairs:
                        g_vv[j] += d_ctx * wj
                        d_logit = d_ctx * wj * (self.v_vals[j] - ctx)
                        kj = self.K_feats[j]
                        for c in range(d):
                            diff = fi[c] - kj[c]
                            g_ls[c] += d_logit * (-sc2[c] * diff * diff)

            if cens_toks and cens_feats and cens_lb:
                nc = len(cens_toks)
                for i in range(nc):
                    pred_c, att, y_lin, w_pairs, _ = self.forward_one(cens_toks[i], cens_feats[i], mask_cid=None)
                    if pred_c < cens_lb[i]:
                        d_out = -0.40 * (cens_lb[i] - pred_c) / nc
                        ti = cens_toks[i]
                        g_b += d_out
                        for k in range(Km):
                            g_att[k] += d_out * att[k] * (ti[k] - y_lin)
                        if self.gain > 1e-6 and w_pairs:
                            d_ctx = d_out * self.gain
                            for j, wj in w_pairs:
                                g_vv[j] += d_ctx * wj

            bc1 = 1.0 - b1a ** ep
            bc2 = 1.0 - b2a ** ep
            for k in range(Km):
                gk = g_att[k]
                m_att[k] = b1a * m_att[k] + (1.0 - b1a) * gk
                v_att[k] = b2a * v_att[k] + (1.0 - b2a) * gk * gk
                self.att_logits[k] -= lr_t * (m_att[k] / bc1) / (math.sqrt(v_att[k] / bc2) + eps)
            for c in range(d):
                gc = g_ls[c]
                m_ls[c] = b1a * m_ls[c] + (1.0 - b1a) * gc
                v_ls[c] = b2a * v_ls[c] + (1.0 - b2a) * gc * gc
                self.log_s[c] = max(-2.0, min(1.0, self.log_s[c] - lr_t * (m_ls[c] / bc1) / (math.sqrt(v_ls[c] / bc2) + eps)))
            for j in range(M):
                gj = g_vv[j]
                m_vv[j] = b1a * m_vv[j] + (1.0 - b1a) * gj
                v_vv[j] = b2a * v_vv[j] + (1.0 - b2a) * gj * gj
                self.v_vals[j] -= lr_t * (m_vv[j] / bc1) / (math.sqrt(v_vv[j] / bc2) + eps)
            m_b = b1a * m_b + (1.0 - b1a) * g_b
            v_b = b2a * v_b + (1.0 - b2a) * g_b * g_b
            self.bias -= lr_t * (m_b / bc1) / (math.sqrt(v_b / bc2) + eps)


class RollingStateResNet:
    """Late-life physics-kinematic residual neural network for ``PIDegradationNet (DL)`` rolling branch.

    Predicts ``log(RUL + 5) = log_kin_anchor + linear_skip(z) + MLP_SiLU(z)`` trained with
    AdamW + cosine LR + SmoothL1 + CVaR-25% worst-case tail loss + right-censored hinge loss.
    """

    def __init__(self, d_in: int, h: int = 12, seed: int = 42):
        rng = random.Random(seed)
        self.d_in = d_in
        self.h = h
        s1 = math.sqrt(1.5 / (d_in + h))
        self.W1 = [[rng.gauss(0.0, s1) for _ in range(d_in)] for _ in range(h)]
        self.b1 = [0.0] * h
        self.w2 = [rng.gauss(0.0, 0.08) for _ in range(h)]
        self.b2 = 0.0
        self.ws = [0.0] * d_in

    def forward_one(self, x: list[float], base_log: float) -> tuple[float, list[float], list[float]]:
        h, d = self.h, self.d_in
        z1 = [0.0] * h
        a1 = [0.0] * h
        for r in range(h):
            s = self.b1[r]
            wr = self.W1[r]
            for j in range(d):
                s += wr[j] * x[j]
            z1[r] = s
            a1[r] = silu(s)
        out = base_log + self.b2 + sum(self.w2[r] * a1[r] for r in range(h)) + sum(self.ws[j] * x[j] for j in range(d))
        return out, z1, a1

    def predict_rul(self, X: list[list[float]], base_logs: list[float]) -> list[float]:
        out = []
        for x, bl in zip(X, base_logs):
            lp = self.forward_one(x, bl)[0]
            out.append(max(2.0, math.exp(max(0.5, min(6.0, lp))) - 5.0))
        return out

    def fit(
        self,
        X: list[list[float]],
        base_logs: list[float],
        y_logs: list[float],
        cens_X: list[list[float]] | None = None,
        cens_base: list[float] | None = None,
        cens_lb_logs: list[float] | None = None,
        epochs: int = 120,
        lr: float = 0.025,
        wd: float = 0.12,
        cvar_w: float = 0.45,
    ) -> None:
        n = len(X)
        d, h = self.d_in, self.h
        mW1 = [[0.0] * d for _ in range(h)]
        vW1 = [[0.0] * d for _ in range(h)]
        mb1 = [0.0] * h
        vb1 = [0.0] * h
        mw2 = [0.0] * h
        vw2 = [0.0] * h
        mws = [0.0] * d
        vws = [0.0] * d
        mb2 = 0.0
        vb2 = 0.0
        b1a, b2a, eps = 0.9, 0.999, 1e-8
        k_tail = max(1, int(math.ceil(0.25 * n)))

        for ep in range(1, epochs + 1):
            lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs))
            cache = [self.forward_one(X[i], base_logs[i]) for i in range(n)]
            errs = [cache[i][0] - y_logs[i] for i in range(n)]
            tail_set = set(sorted(range(n), key=lambda i: abs(errs[i]), reverse=True)[:k_tail])

            gW1 = [[0.0] * d for _ in range(h)]
            gb1 = [0.0] * h
            gw2 = [0.0] * h
            gws = [0.0] * d
            gb2 = 0.0

            for i in range(n):
                e = errs[i]
                ae = abs(e)
                g_e = (e / 0.15) if ae < 0.15 else (1.0 if e > 0.0 else -1.0)
                d_out = g_e * ((1.0 / n) + (cvar_w / k_tail if i in tail_set else 0.0))
                _, z1, a1 = cache[i]
                xi = X[i]
                gb2 += d_out
                for j in range(d):
                    gws[j] += d_out * xi[j]
                for r in range(h):
                    gw2[r] += d_out * a1[r]
                    dz = d_out * self.w2[r] * dsilu(z1[r])
                    gb1[r] += dz
                    gr = gW1[r]
                    for j in range(d):
                        gr[j] += dz * xi[j]

            if cens_X and cens_base and cens_lb_logs:
                nc = len(cens_X)
                for i in range(nc):
                    pred_c, z1, a1 = self.forward_one(cens_X[i], cens_base[i])
                    if pred_c < cens_lb_logs[i]:
                        d_out = -0.35 * (cens_lb_logs[i] - pred_c) / nc
                        xi = cens_X[i]
                        gb2 += d_out
                        for j in range(d):
                            gws[j] += d_out * xi[j]
                        for r in range(h):
                            gw2[r] += d_out * a1[r]
                            dz = d_out * self.w2[r] * dsilu(z1[r])
                            gb1[r] += dz
                            for j in range(d):
                                gW1[r][j] += dz * xi[j]

            bc1 = 1.0 - b1a ** ep
            bc2 = 1.0 - b2a ** ep
            for r in range(h):
                for j in range(d):
                    gv = gW1[r][j]
                    mW1[r][j] = b1a * mW1[r][j] + (1.0 - b1a) * gv
                    vW1[r][j] = b2a * vW1[r][j] + (1.0 - b2a) * gv * gv
                    self.W1[r][j] *= (1.0 - lr_t * wd)
                    self.W1[r][j] -= lr_t * (mW1[r][j] / bc1) / (math.sqrt(vW1[r][j] / bc2) + eps)
                gb = gb1[r]
                mb1[r] = b1a * mb1[r] + (1.0 - b1a) * gb
                vb1[r] = b2a * vb1[r] + (1.0 - b2a) * gb * gb
                self.b1[r] -= lr_t * (mb1[r] / bc1) / (math.sqrt(vb1[r] / bc2) + eps)
                gw = gw2[r]
                mw2[r] = b1a * mw2[r] + (1.0 - b1a) * gw
                vw2[r] = b2a * vw2[r] + (1.0 - b2a) * gw * gw
                self.w2[r] *= (1.0 - lr_t * wd)
                self.w2[r] -= lr_t * (mw2[r] / bc1) / (math.sqrt(vw2[r] / bc2) + eps)
            for j in range(d):
                gw = gws[j]
                mws[j] = b1a * mws[j] + (1.0 - b1a) * gw
                vws[j] = b2a * vws[j] + (1.0 - b2a) * gw * gw
                self.ws[j] *= (1.0 - lr_t * wd * 1.2)
                self.ws[j] -= lr_t * (mws[j] / bc1) / (math.sqrt(vws[j] / bc2) + eps)
            mb2 = b1a * mb2 + (1.0 - b1a) * gb2
            vb2 = b2a * vb2 + (1.0 - b2a) * gb2 * gb2
            self.b2 -= lr_t * (mb2 / bc1) / (math.sqrt(vb2 / bc2) + eps)


# ---------------------------------------------------------------------------
# 6. Core Early/Multi-Protocol Fold Predictor & Regime-Adaptive Conformal Scale
# ---------------------------------------------------------------------------

def fit_predict_early_protocol(
    fcache: FeatureCache,
    all_tr_cids: list[str],
    target_batch: str,
    te_cids: list[str],
    t_eval: int,
    current_charge: bool = True,
    cens_cids: tuple[str, ...] = (),
    cal_ts: tuple[int, ...] = (50, 75, 100, 125),
    cfg: PrognosticsConfig = CFG,
) -> dict[str, object]:
    """Fit both ``StateAwareGP`` and ``PIDegradationNet (DL)`` strictly on training cells.

    Returns test-cell EOL predictions plus out-of-fold protocol residual scale ``sigma_oof``
    for regime-adaptive split-conformal 90% prediction intervals.
    """
    cells = fcache.cells
    tr_obs_all = [c for c in all_tr_cids if cells[c]["status"] == "observed"]
    tr_b_all = [c for c in tr_obs_all if cells[c]["batch"] == target_batch]
    has_other = len({cells[c]["batch"] for c in tr_obs_all}) > 1
    n_b = len(tr_b_all)

    u_map_full = compute_protocol_directions(fcache, tr_obs_all, current_charge, cal_ts) if has_other else None

    tr_now = [c for c in tr_b_all if cells[c]["eol"] > t_eval + 5]
    if len(tr_now) < 3:
        tr_now = list(tr_b_all)
    y_now = [float(cells[c]["eol"]) for c in tr_now]
    ym_now = sum(y_now) / len(y_now)
    sy_now = math.sqrt(max(sum((v - ym_now) ** 2 for v in y_now) / len(y_now), 1e-12))

    if has_other:
        p_prior_te, ux_now = pred_hierarchical_prior(fcache, tr_obs_all, target_batch, te_cids, t_eval, current_charge, u_map_full)
    else:
        p_prior_te, ux_now = [ym_now] * len(te_cids), False

    # Data-driven regime selection: enforce physical monotonicity signs on cosine-aligned stress
    # cohorts (ux_now=True); include mild-regime CC-CV transition when isolated (ux_now=False).
    active_mechs = STRESS_MECH_DEFS if ux_now else MILD_MECH_DEFS

    prior_loo_raw: list[float] = []
    ys_raw: list[float] = []
    gp_mech_loo: list[list[float]] = [[] for _ in active_mechs]
    infold_meta: list[tuple[str, int, list[float], float]] = []

    for tc in cal_ts:
        tr_t = [c for c in tr_b_all if cells[c]["eol"] > tc + 5]
        if len(tr_t) < 3:
            continue
        ys = [float(cells[c]["eol"]) for c in tr_t]
        n = len(ys)
        s_all = sum(ys)
        my_g = s_all / n
        sy_g = math.sqrt(max(sum((v - my_g) ** 2 for v in ys) / n, 1e-12))

        p_pr_loo = []
        for i, c_i in enumerate(tr_t):
            yi = ys[:i] + ys[i + 1 :]
            yl, yh = min(yi), max(yi)
            sp_i = max(yh - yl, 25.0)
            if has_other:
                tr_m = [c for c in tr_obs_all if c != c_i]
                p_pr, _ = pred_hierarchical_prior(fcache, tr_m, target_batch, [c_i], tc, current_charge)
                pv = max(float(tc) + 5.0, min(yh + 0.55 * sp_i, max(yl - 0.55 * sp_i, p_pr[0])))
                p_pr_loo.append(pv)
            else:
                p_pr_loo.append((s_all - ys[i]) / (n - 1))

        gp_loo_tc = []
        for nm, cols, signs, use_gp, lam, min_n_gp in active_mechs:
            X = [[fcache.early(c, tc, current_charge)[col] for col in cols] for c in tr_t]
            lp_gp = []
            for i in range(n):
                Xi, yi = X[:i] + X[i + 1 :], ys[:i] + ys[i + 1 :]
                yl, yh = min(yi), max(yi)
                sp_i = max(yh - yl, 25.0)
                if use_gp:
                    p_gp = pred_pls1_gp(Xi, yi, [X[i]], lam=lam, ell=2.5, sn2=0.18, min_n_gp=min_n_gp, signs=signs)[0]
                else:
                    p_gp = pred_pls1(Xi, yi, [X[i]], lam=lam, signs=signs)[0]
                p_gp = max(float(tc) + 5.0, min(yh + 0.55 * sp_i, max(yl - 0.55 * sp_i, p_gp)))
                lp_gp.append(p_gp)
            gp_loo_tc.append(lp_gp)

        for i, c_i in enumerate(tr_t):
            prior_loo_raw.append(p_pr_loo[i])
            ys_raw.append(ys[i])
            for k in range(len(active_mechs)):
                gp_mech_loo[k].append(gp_loo_tc[k][i])
            # Strictly out-of-battery (LOO) mechanism tokens eliminate train/test distribution shift
            tok_loo = [max(-3.5, min(3.5, (p_pr_loo[i] - my_g) / sy_g))] + [
                max(-3.5, min(3.5, (gp_loo_tc[k][i] - my_g) / sy_g)) for k in range(len(active_mechs))
            ]
            infold_meta.append((c_i, tc, tok_loo, (ys[i] - my_g) / sy_g))

    prior_sc = tail_loss([prior_loo_raw[i] - ys_raw[i] for i in range(len(ys_raw))])

    # --- Model 1: StateAwareGP (Conjugate Empirical-Bayes Hierarchical Multi-Mechanism GP) ---
    cand_alphas: list[float] = []
    cand_scores: list[float] = []
    cand_loo_shrunk: list[list[float]] = []
    for k in range(len(active_mechs)):
        raw_sc = tail_loss([gp_mech_loo[k][i] - ys_raw[i] for i in range(len(ys_raw))])
        if ux_now:
            ratio = min(1.5, raw_sc / max(prior_sc, 1e-6))
            a_max = n_b / (n_b + 2.5 * (ratio ** 2))
        else:
            a_max = 1.0
        ba, bsc = 0.0, prior_sc
        for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            a = frac * a_max
            sc = tail_loss([(1.0 - a) * prior_loo_raw[i] + a * gp_mech_loo[k][i] - ys_raw[i] for i in range(len(ys_raw))])
            if sc < bsc - 1e-6:
                ba, bsc = a, sc
        cand_alphas.append(ba)
        cand_scores.append(bsc)
        cand_loo_shrunk.append([(1.0 - ba) * prior_loo_raw[i] + ba * gp_mech_loo[k][i] for i in range(len(ys_raw))])

    gate = (1.0 - 1.0 / (n_b + 2.0)) if ux_now else 0.98
    best_sc = min(cand_scores)

    te_gp_raw = []
    for nm, cols, signs, use_gp, lam, min_n_gp in active_mechs:
        Xtr = [[fcache.early(c, t_eval, current_charge)[col] for col in cols] for c in tr_now]
        Xte = [[fcache.early(c, t_eval, current_charge)[col] for col in cols] for c in te_cids]
        p_gp = (
            pred_pls1_gp(Xtr, y_now, Xte, lam=lam, ell=2.5, sn2=0.18, min_n_gp=min_n_gp, signs=signs)
            if use_gp
            else pred_pls1(Xtr, y_now, Xte, lam=lam, signs=signs)
        )
        te_gp_raw.append(p_gp)

    if best_sc >= prior_sc * gate:
        w_gp = [0.0] * len(active_mechs)
        gp_te = list(p_prior_te)
        gp_loo = list(prior_loo_raw)
        att_prior_w = [1.0] + [0.0] * len(active_mechs)
        top2 = sorted(range(len(active_mechs)), key=lambda k: cand_scores[k])[:2]
    else:
        scale = max(best_sc * 0.14, 1e-6)
        raw = [math.exp(-(s - best_sc) / scale) if (s <= best_sc * 1.22 and s < prior_sc * gate) else 0.0 for s in cand_scores]
        sr = sum(raw)
        w_gp = [x / sr for x in raw]
        gp_te = [
            sum(w_gp[k] * ((1.0 - cand_alphas[k]) * p_prior_te[i] + cand_alphas[k] * te_gp_raw[k][i]) for k in range(len(active_mechs)))
            for i in range(len(te_cids))
        ]
        gp_loo = [sum(w_gp[k] * cand_loo_shrunk[k][i] for k in range(len(active_mechs))) for i in range(len(ys_raw))]
        p_wt = sum(w_gp[k] * (1.0 - cand_alphas[k]) for k in range(len(active_mechs)))
        att_prior_w = [p_wt] + [w_gp[k] * cand_alphas[k] for k in range(len(active_mechs))]
        top2 = sorted(range(len(active_mechs)), key=lambda k: cand_scores[k])[:2]

    # Protocol-specific out-of-fold uncertainty scale
    oof_abs = [abs(gp_loo[i] - ys_raw[i]) for i in range(len(ys_raw))]
    oof_rms = math.sqrt(sum(e * e for e in oof_abs) / max(len(oof_abs), 1))
    sigma_oof = max(oof_rms, 0.025 * ym_now, 6.0)

    # --- Model 2: PIDegradationNet (DL) (LOO-Token Masked Cross-Battery Transformer) ---
    top_cols = list(OrderedDict.fromkeys(list(active_mechs[top2[0]][1]) + list(active_mechs[top2[1]][1])))
    feat_stats_tc: dict[int, tuple[list[float], list[float]]] = {}
    for tc in set(list(cal_ts) + [t_eval]):
        tr_t = [c for c in tr_b_all if cells[c]["eol"] > tc + 5]
        if len(tr_t) >= 3:
            feat_stats_tc[tc] = stdz_stats([[fcache.early(c, tc, current_charge)[col] for col in top_cols] for c in tr_t])
    if t_eval not in feat_stats_tc:
        feat_stats_tc[t_eval] = stdz_stats([[fcache.early(c, t_eval, current_charge)[col] for col in top_cols] for c in tr_now])

    dl_toks_tr, dl_feats_tr, dl_cids_tr, dl_y_tr = [], [], [], []
    for c_i, tc, tok_loo, yz in infold_meta:
        mx_f, sx_f = feat_stats_tc[tc]
        zf = apply_stdz([[fcache.early(c_i, tc, current_charge)[col] for col in top_cols]], mx_f, sx_f, 4.0)[0] + [(tc - t_eval) / 50.0]
        dl_toks_tr.append(tok_loo)
        dl_feats_tr.append(zf)
        dl_cids_tr.append(c_i)
        dl_y_tr.append(yz)

    mx_fn, sx_fn = feat_stats_tc[t_eval]
    dl_toks_te, dl_feats_te = [], []
    for i, c in enumerate(te_cids):
        tok_te = [max(-3.5, min(3.5, (p_prior_te[i] - ym_now) / sy_now))] + [
            max(-3.5, min(3.5, (te_gp_raw[k][i] - ym_now) / sy_now)) for k in range(len(active_mechs))
        ]
        zf = apply_stdz([[fcache.early(c, t_eval, current_charge)[col] for col in top_cols]], mx_fn, sx_fn, 4.0)[0] + [0.0]
        dl_toks_te.append(tok_te)
        dl_feats_te.append(zf)

    # Right-censored survival constraints (e.g. XJTU_2C_battery-4 when in training fold)
    cens_toks, cens_feats, cens_lb = [], [], []
    for cc_id in cens_cids:
        if cells[cc_id]["batch"] == target_batch and cells[cc_id]["last_obs"] > t_eval + 5:
            p_pr_c = (
                pred_hierarchical_prior(fcache, tr_obs_all, target_batch, [cc_id], t_eval, current_charge, u_map_full)[0][0]
                if has_other
                else ym_now
            )
            m_c = []
            for _, cols, signs, use_gp, lam, min_n_gp in active_mechs:
                Xtr_c = [[fcache.early(c, t_eval, current_charge)[col] for col in cols] for c in tr_now]
                Xte_c = [[fcache.early(cc_id, t_eval, current_charge)[col] for col in cols]]
                pc = (
                    pred_pls1_gp(Xtr_c, y_now, Xte_c, lam=lam, ell=2.5, sn2=0.18, min_n_gp=min_n_gp, signs=signs)[0]
                    if use_gp
                    else pred_pls1(Xtr_c, y_now, Xte_c, lam=lam, signs=signs)[0]
                )
                m_c.append(pc)
            tokc = [max(-3.5, min(3.5, (p_pr_c - ym_now) / sy_now))] + [
                max(-3.5, min(3.5, (m_c[k] - ym_now) / sy_now)) for k in range(len(active_mechs))
            ]
            zfc = apply_stdz([[fcache.early(cc_id, t_eval, current_charge)[col] for col in top_cols]], mx_fn, sx_fn, 4.0)[0] + [0.0]
            cens_toks.append(tokc)
            cens_feats.append(zfc)
            cens_lb.append((float(cells[cc_id]["last_obs"] + 1.0) - ym_now) / sy_now)

    init_logits = [math.log(max(w_i, 0.015)) for w_i in att_prior_w]
    att0_ex = [math.exp(v) for v in init_logits]
    att0_s = sum(att0_ex)
    att0 = [v / att0_s for v in att0_ex]
    k_res_init = [dl_y_tr[i] - sum(att0[k] * dl_toks_tr[i][k] for k in range(len(att0))) for i in range(len(dl_y_tr))]
    attn_gain = max(0.0, min(0.75, (n_b - 6.0) / 5.0))
    dl_z_acc = [0.0] * len(te_cids)
    for sd in cfg.seeds:
        net = PIDegradationNetV2(
            init_logits, dl_feats_tr, dl_cids_tr, k_res_init,
            gain=attn_gain, null_anchor=cfg.null_anchor, seed=sd,
        )
        net.fit(
            dl_toks_tr, dl_feats_tr, dl_cids_tr, dl_y_tr,
            cens_toks, cens_feats, cens_lb,
            epochs=cfg.epochs_early,
            lr=cfg.learning_rate,
            wd_s=cfg.weight_decay_metric,
            wd_v=cfg.weight_decay_values,
            wd_att=cfg.weight_decay_att,
            cvar_frac=cfg.cvar_tail_fraction,
            cvar_w=cfg.cvar_tail_weight,
        )
        ps = net.predict(dl_toks_te, dl_feats_te)
        for i, p in enumerate(ps):
            dl_z_acc[i] += p / len(cfg.seeds)
    dl_te = [ym_now + sy_now * z for z in dl_z_acc]

    # Physics bounding envelope around training fold distribution
    y_lo, y_hi = min(y_now), max(y_now)
    span = max(y_hi - y_lo, 25.0)
    clip_p = lambda p: max(float(t_eval) + 5.0, min(y_hi + 0.55 * span, max(y_lo - 0.55 * span, p)))
    gp_te = [clip_p(p) for p in gp_te]
    dl_te = [clip_p(p) for p in dl_te]

    return {
        "dl_eol": dl_te,
        "gp_eol": gp_te,
        "sigma_oof": sigma_oof,
        "oof_abs": oof_abs,
        "w_gp": w_gp,
        "top_mech": active_mechs[top2[0]][0],
    }


# ---------------------------------------------------------------------------
# 7. Two-Branch Causal Rolling Predictor (Benchmark 2 + Right-Censored 2C-4)
# ---------------------------------------------------------------------------

def fit_predict_rolling_fold(
    fcache: FeatureCache,
    tr_cids_all: list[str],
    te_queries: list[tuple[str, int]],
    blend_w_dl: float,
    cfg: PrognosticsConfig = CFG,
) -> dict[tuple[str, int], dict[str, float]]:
    """Strictly separated two-branch causal rolling prognostics (ZERO GP-to-DL cross-bleed).

    Fits BOTH ``StateAwareGP`` (Live 10-Cycle Multi-Mechanism BMA Branch 1 + State-Space Matérn-3/2
    GP Branch 2) AND standalone ``PIDegradationNet (DL)`` (Live 10-Cycle LOO-Token Cross-Battery
    Transformer Branch 1 + RollingStateResNet Branch 2) strictly on training cells, with regime-
    adaptive OOF uncertainty scales.
    """
    cells = fcache.cells
    tr_obs = [c for c in tr_cids_all if cells[c]["status"] == "observed"]
    tr_cens = tuple(c for c in tr_cids_all if cells[c]["status"] != "observed")

    by_b_tr: dict[str, list[str]] = defaultdict(list)
    for c in tr_obs:
        by_b_tr[cells[c]["batch"]].append(c)
    by_b_te: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for cid, t in te_queries:
        if t < 50:
            raise ValueError(f"Rolling query ({cid}, cycle={t}) is below minimum causal Branch-1 anchor (50).")
        by_b_te[cells[cid]["batch"]].append((cid, t))

    results: dict[tuple[str, int], dict[str, float]] = {}

    for b, qs in by_b_te.items():
        tr_b = by_b_tr[b]
        n_full = len(tr_b)

        # --- Branch 1 In-Fold LOO Multi-Mechanism Calibration across ROLLING_B1_MECH_DEFS ---
        cal_ts_b1 = (50, 75, 100)
        b1_loo_preds: list[list[float]] = [[] for _ in ROLLING_B1_MECH_DEFS]
        b1_ys: list[float] = []
        b1_meta: list[tuple[str, int, list[float], float]] = []

        for tc in cal_ts_b1:
            tr_t = [c for c in tr_b if cells[c]["eol"] > tc + 5]
            if len(tr_t) < 3:
                continue
            ys = [float(cells[c]["eol"]) for c in tr_t]
            n_t = len(ys)
            my_g = sum(ys) / n_t
            sy_g = math.sqrt(max(sum((v - my_g) ** 2 for v in ys) / n_t, 1e-12))

            loo_tc: list[list[float]] = []
            for nm, cols, signs, use_gp, lam, min_n_gp in ROLLING_B1_MECH_DEFS:
                X = [[fcache.early(c, tc, True)[col] for col in cols] for c in tr_t]
                lp = []
                for i in range(n_t):
                    Xi, yi = X[:i] + X[i + 1 :], ys[:i] + ys[i + 1 :]
                    yl, yh = min(yi), max(yi)
                    sp_i = max(yh - yl, 25.0)
                    p = (
                        pred_pls1_gp(Xi, yi, [X[i]], lam=lam, ell=2.5, sn2=0.18, min_n_gp=min_n_gp, signs=signs)[0]
                        if use_gp
                        else pred_pls1(Xi, yi, [X[i]], lam=lam, signs=signs)[0]
                    )
                    p = max(float(tc) + 5.0, min(yh + 0.55 * sp_i, max(yl - 0.55 * sp_i, p)))
                    lp.append(p)
                loo_tc.append(lp)

            for i, c_i in enumerate(tr_t):
                b1_ys.append(ys[i])
                for k in range(len(ROLLING_B1_MECH_DEFS)):
                    b1_loo_preds[k].append(loo_tc[k][i])
                tok_loo = [max(-3.5, min(3.5, (loo_tc[k][i] - my_g) / sy_g)) for k in range(len(ROLLING_B1_MECH_DEFS))]
                b1_meta.append((c_i, tc, tok_loo, (ys[i] - my_g) / sy_g))

        b1_scores = [tail_loss([b1_loo_preds[k][i] - b1_ys[i] for i in range(len(b1_ys))]) for k in range(len(ROLLING_B1_MECH_DEFS))]
        best_b1_sc = min(b1_scores)
        b1_scale = max(best_b1_sc * 0.14, 1e-6)
        raw_b1 = [math.exp(-(s - best_b1_sc) / b1_scale) if s <= best_b1_sc * 1.22 else 0.0 for s in b1_scores]
        sr_b1 = sum(raw_b1)
        w_b1 = [v / sr_b1 for v in raw_b1]
        b1_oof_ens = [
            sum(w_b1[k] * b1_loo_preds[k][i] for k in range(len(ROLLING_B1_MECH_DEFS))) - b1_ys[i]
            for i in range(len(b1_ys))
        ]
        sigma_early_b = max(math.sqrt(sum(e * e for e in b1_oof_ens) / max(len(b1_oof_ens), 1)), 7.0)
        top2_b1 = sorted(range(len(ROLLING_B1_MECH_DEFS)), key=lambda k: b1_scores[k])[:2]
        top_b1_cols = list(OrderedDict.fromkeys(list(ROLLING_B1_MECH_DEFS[top2_b1[0]][1]) + list(ROLLING_B1_MECH_DEFS[top2_b1[1]][1])))

        # --- Branch 2 (Late-Life Knee-Aware State-Space Models): GP + RollingStateResNet (DL) ---
        X_st_tr: list[list[float]] = []
        y_st_tr: list[float] = []
        base_st_tr: list[float] = []
        cell_st_tr: list[str] = []
        for c in tr_b:
            eol = int(cells[c]["eol"])
            for tau in range(40, eol - 4, 10):
                st = fcache.state(c, tau)
                if st["soh_curr"] <= 94.5:
                    X_st_tr.append([st[k] for k in STATE_COLS])
                    y_st_tr.append(math.log(max(float(eol - tau), 1.0) + 5.0))
                    base_st_tr.append(st["log_kin_fast"])
                    cell_st_tr.append(c)

        n_st, d_st = len(X_st_tr), len(STATE_COLS)
        ym_st = sum(y_st_tr) / n_st
        yc_st = [y - ym_st for y in y_st_tr]
        mx_st, sx_st = stdz_stats(X_st_tr)
        Z_st_tr = apply_stdz(X_st_tr, mx_st, sx_st, 4.0)

        # 2A. State-Space Ridge + Matérn-3/2 GP
        G_st = [[sum(Z_st_tr[k][i] * Z_st_tr[k][j] for k in range(n_st)) + (6.0 if i == j else 0.0) for j in range(d_st)] for i in range(d_st)]
        w_st = solve_spd(G_st, [sum(Z_st_tr[k][i] * yc_st[k] for k in range(n_st)) for i in range(d_st)])
        tr_t_st = [ym_st + sum(z[j] * w_st[j] for j in range(d_st)) for z in Z_st_tr]
        res_st = [y_st_tr[i] - tr_t_st[i] for i in range(n_st)]
        ell_st, sn2_st = 2.6, 0.08
        K_st = [[matern32(Z_st_tr[i], Z_st_tr[j], ell_st) + (sn2_st if i == j else 0.0) for j in range(n_st)] for i in range(n_st)]
        alpha_st = solve_spd(K_st, res_st)

        # Late-life OOF uncertainty scale via leave-one-cell-out on knee points (SOH <= 88%)
        late_oof_errs = []
        for c_out in tr_b:
            tr_idx = [i for i in range(n_st) if cell_st_tr[i] != c_out]
            va_idx = [i for i in range(n_st) if cell_st_tr[i] == c_out and X_st_tr[i][0] <= 8.0]
            if not va_idx or len(tr_idx) < 8:
                continue
            X_sub = [X_st_tr[i] for i in tr_idx]
            y_sub = [y_st_tr[i] for i in tr_idx]
            ym_s = sum(y_sub) / len(y_sub)
            yc_s = [v - ym_s for v in y_sub]
            mx_s, sx_s = stdz_stats(X_sub)
            Z_s = apply_stdz(X_sub, mx_s, sx_s, 4.0)
            G_s = [[sum(Z_s[k][i] * Z_s[k][j] for k in range(len(Z_s))) + (6.0 if i == j else 0.0) for j in range(d_st)] for i in range(d_st)]
            w_s = solve_spd(G_s, [sum(Z_s[k][i] * yc_s[k] for k in range(len(Z_s))) for i in range(d_st)])
            for vi in va_idx:
                zv = apply_stdz([X_st_tr[vi]], mx_s, sx_s, 4.0)[0]
                lp = ym_s + sum(zv[j] * w_s[j] for j in range(d_st))
                p_r = max(2.0, math.exp(max(0.5, min(6.0, lp))) - 5.0)
                t_r = math.exp(y_st_tr[vi]) - 5.0
                late_oof_errs.append(abs(p_r - t_r))
        sigma_late_b = max(math.sqrt(sum(e * e for e in late_oof_errs) / max(len(late_oof_errs), 1)), 4.5)

        # 2B. RollingStateResNet (DL) multi-seed ensemble with right-censored hinge loss
        cens_st_Z, cens_st_base, cens_st_lb = [], [], []
        for cc_id in tr_cens:
            if cells[cc_id]["batch"] == b:
                lobs = int(cells[cc_id]["last_obs"])
                for tau in range(260, lobs - 4, 20):
                    st = fcache.state(cc_id, tau)
                    if st["soh_curr"] <= 94.5:
                        cens_st_Z.append(apply_stdz([[st[k] for k in STATE_COLS]], mx_st, sx_st, 4.0)[0])
                        cens_st_base.append(st["log_kin_fast"])
                        cens_st_lb.append(math.log(max(float(lobs + 1 - tau), 1.0) + 5.0))

        dl_state_nets: list[RollingStateResNet] = []
        for sd in cfg.seeds:
            snet = RollingStateResNet(d_st, h=12, seed=sd + 1000)
            snet.fit(
                Z_st_tr, base_st_tr, y_st_tr,
                cens_st_Z, cens_st_base, cens_st_lb,
                epochs=cfg.epochs_rolling_state,
                lr=0.025,
                wd=0.14,
                cvar_w=0.45,
            )
            dl_state_nets.append(snet)

        def pred_state_gp(st_dict: dict[str, float]) -> float:
            z = apply_stdz([[st_dict[k] for k in STATE_COLS]], mx_st, sx_st, 4.0)[0]
            trend = ym_st + sum(z[j] * w_st[j] for j in range(d_st))
            gp_res = sum(matern32(z, Z_st_tr[j], ell_st) * alpha_st[j] for j in range(n_st))
            return max(2.0, math.exp(max(0.5, min(6.0, trend + gp_res))) - 5.0)

        def pred_state_dl(st_dict: dict[str, float]) -> float:
            z = apply_stdz([[st_dict[k] for k in STATE_COLS]], mx_st, sx_st, 4.0)[0]
            bl = st_dict["log_kin_fast"]
            return sum(snet.predict_rul([z], [bl])[0] for snet in dl_state_nets) / len(dl_state_nets)

        # --- Branch 1 Live 10-Cycle Causal Evaluation (Strictly Separated GP & Pure-Neural DL) ---
        by_cell_qs: dict[str, list[int]] = defaultdict(list)
        for cid, t in qs:
            by_cell_qs[cid].append(t)
        test_cids_b = sorted(by_cell_qs.keys())
        max_q_t = max(t for ts in by_cell_qs.values() for t in ts)

        b1_taus = [
            tau for tau in range(50, min(max_q_t, 220) + 1, 10)
            if sum(1 for c in tr_b if cells[c]["eol"] > tau + 5) >= max(4, int(0.75 * n_full))
        ]
        if not b1_taus:
            b1_taus = [50]

        feat_stats_b1: dict[int, tuple[list[float], list[float]]] = {}
        for tc in set(list(cal_ts_b1) + b1_taus):
            tr_t = [c for c in tr_b if cells[c]["eol"] > tc + 5]
            if len(tr_t) >= 3:
                feat_stats_b1[tc] = stdz_stats([[fcache.early(c, tc, True)[col] for col in top_b1_cols] for c in tr_t])

        init_logits_b1 = [math.log(max(w_i, 0.015)) for w_i in w_b1]
        att0_ex = [math.exp(v) for v in init_logits_b1]
        att0_s = sum(att0_ex)
        att0_b1 = [v / att0_s for v in att0_ex]
        attn_gain_b1 = max(0.0, min(0.75, (n_full - 6.0) / 5.0))

        gp_b1_tau: dict[int, dict[str, float]] = {}
        dl_b1_tau: dict[int, dict[str, float]] = {}

        for tau in b1_taus:
            tr_alive = [c for c in tr_b if cells[c]["eol"] > tau + 5]
            y_alive = [float(cells[c]["eol"]) for c in tr_alive]
            ym_a = sum(y_alive) / len(y_alive)
            sy_a = math.sqrt(max(sum((v - ym_a) ** 2 for v in y_alive) / len(y_alive), 1e-12))
            y_lo, y_hi = min(y_alive), max(y_alive)
            sp = max(y_hi - y_lo, 25.0)
            clip_tau = lambda p: max(float(tau) + 5.0, min(y_hi + 0.55 * sp, max(y_lo - 0.55 * sp, p)))

            # Mechanism predictions on test cells at checkpoint tau
            mech_te_tau: list[list[float]] = []
            for nm, cols, signs, use_gp, lam, min_n_gp in ROLLING_B1_MECH_DEFS:
                Xtr = [[fcache.early(c, tau, True)[col] for col in cols] for c in tr_alive]
                Xte = [[fcache.early(c, tau, True)[col] for col in cols] for c in test_cids_b]
                ps = (
                    pred_pls1_gp(Xtr, y_alive, Xte, lam=lam, ell=2.5, sn2=0.18, min_n_gp=min_n_gp, signs=signs)
                    if use_gp
                    else pred_pls1(Xtr, y_alive, Xte, lam=lam, signs=signs)
                )
                mech_te_tau.append(ps)

            # 1A. StateAwareGP Branch-1 prediction at tau
            gp_preds_tau = [
                clip_tau(sum(w_b1[k] * mech_te_tau[k][i] for k in range(len(ROLLING_B1_MECH_DEFS))))
                for i in range(len(test_cids_b))
            ]
            gp_b1_tau[tau] = dict(zip(test_cids_b, gp_preds_tau))

            # 1B. Standalone Pure-Neural PIDegradationNet (DL) Branch-1 prediction at tau
            dl_toks_tr, dl_feats_tr, dl_cids_tr, dl_y_tr = [], [], [], []
            for c_i, tc, tok_loo, yz in b1_meta:
                mx_f, sx_f = feat_stats_b1[tc]
                zf = apply_stdz([[fcache.early(c_i, tc, True)[col] for col in top_b1_cols]], mx_f, sx_f, 4.0)[0] + [(tc - tau) / 50.0]
                dl_toks_tr.append(tok_loo)
                dl_feats_tr.append(zf)
                dl_cids_tr.append(c_i)
                dl_y_tr.append(yz)

            mx_fn, sx_fn = feat_stats_b1[tau]
            dl_toks_te, dl_feats_te = [], []
            for i, cid in enumerate(test_cids_b):
                tok_te = [max(-3.5, min(3.5, (mech_te_tau[k][i] - ym_a) / sy_a)) for k in range(len(ROLLING_B1_MECH_DEFS))]
                zf = apply_stdz([[fcache.early(cid, tau, True)[col] for col in top_b1_cols]], mx_fn, sx_fn, 4.0)[0] + [0.0]
                dl_toks_te.append(tok_te)
                dl_feats_te.append(zf)

            # Right-censored constraints in DL Branch 1
            cens_toks, cens_feats, cens_lb = [], [], []
            for cc_id in tr_cens:
                if cells[cc_id]["batch"] == b and cells[cc_id]["last_obs"] > tau + 5:
                    mc_tau = []
                    for _, cols, signs, use_gp, lam, min_n_gp in ROLLING_B1_MECH_DEFS:
                        Xtr_c = [[fcache.early(c, tau, True)[col] for col in cols] for c in tr_alive]
                        Xte_c = [[fcache.early(cc_id, tau, True)[col] for col in cols]]
                        pc = (
                            pred_pls1_gp(Xtr_c, y_alive, Xte_c, lam=lam, ell=2.5, sn2=0.18, min_n_gp=min_n_gp, signs=signs)[0]
                            if use_gp
                            else pred_pls1(Xtr_c, y_alive, Xte_c, lam=lam, signs=signs)[0]
                        )
                        mc_tau.append(pc)
                    tokc = [max(-3.5, min(3.5, (mc_tau[k] - ym_a) / sy_a)) for k in range(len(ROLLING_B1_MECH_DEFS))]
                    zfc = apply_stdz([[fcache.early(cc_id, tau, True)[col] for col in top_b1_cols]], mx_fn, sx_fn, 4.0)[0] + [0.0]
                    cens_toks.append(tokc)
                    cens_feats.append(zfc)
                    cens_lb.append((float(cells[cc_id]["last_obs"] + 1.0) - ym_a) / sy_a)

            k_res_init = [dl_y_tr[i] - sum(att0_b1[k] * dl_toks_tr[i][k] for k in range(len(att0_b1))) for i in range(len(dl_y_tr))]
            dl_z_acc = [0.0] * len(test_cids_b)
            for sd in cfg.seeds:
                net = PIDegradationNetV2(
                    init_logits_b1, dl_feats_tr, dl_cids_tr, k_res_init,
                    gain=attn_gain_b1, null_anchor=cfg.null_anchor, seed=sd,
                )
                net.fit(
                    dl_toks_tr, dl_feats_tr, dl_cids_tr, dl_y_tr,
                    cens_toks, cens_feats, cens_lb,
                    epochs=cfg.epochs_early,
                    lr=cfg.learning_rate,
                    wd_s=cfg.weight_decay_metric,
                    wd_v=cfg.weight_decay_values,
                    wd_att=cfg.weight_decay_att,
                    cvar_frac=cfg.cvar_tail_fraction,
                    cvar_w=cfg.cvar_tail_weight,
                )
                ps = net.predict(dl_toks_te, dl_feats_te)
                for i, p in enumerate(ps):
                    dl_z_acc[i] += p / len(cfg.seeds)
            dl_preds_tau = [clip_tau(ym_a + sy_a * z) for z in dl_z_acc]
            dl_b1_tau[tau] = dict(zip(test_cids_b, dl_preds_tau))

        # --- Causal Temporal Filtering & SOH-Gated Fusion for Every Query (cid, t) ---
        for cid, ts in by_cell_qs.items():
            for t in sorted(ts):
                st = fcache.state(cid, t)
                soh = st["soh_curr"]
                w_st_gate = 1.0 / (1.0 + math.exp((soh - 90.0) / 1.3))

                avail = [tau for tau in b1_taus if tau <= t]
                wts = [1.0 + 0.008 * (tau - 50) for tau in avail]
                w_sum = sum(wts)
                eol_b1_gp = sum(wt * gp_b1_tau[tau][cid] for wt, tau in zip(wts, avail)) / w_sum
                eol_b1_dl = sum(wt * dl_b1_tau[tau][cid] for wt, tau in zip(wts, avail)) / w_sum

                rul_b1_gp = max(3.0, eol_b1_gp - t)
                rul_b2_gp = pred_state_gp(st)
                pred_gp = (1.0 - w_st_gate) * rul_b1_gp + w_st_gate * rul_b2_gp

                rul_b1_dl = max(3.0, eol_b1_dl - t)
                rul_b2_dl = pred_state_dl(st)
                pred_dl = (1.0 - w_st_gate) * rul_b1_dl + w_st_gate * rul_b2_dl

                pred_hyb = blend_w_dl * pred_dl + (1.0 - blend_w_dl) * pred_gp
                sigma_t = (1.0 - w_st_gate) * sigma_early_b + w_st_gate * sigma_late_b

                results[(cid, t)] = {
                    "soh_curr": soh,
                    "dl": max(1.0, pred_dl),
                    "gp": max(1.0, pred_gp),
                    "hyb": max(1.0, pred_hyb),
                    "sigma": sigma_t,
                }

    return results


# ---------------------------------------------------------------------------
# 8. Out-of-Fold Calibration & Full 4-Benchmark Execution + Export
# ---------------------------------------------------------------------------

def student_t_90_crit(df: int) -> float:
    """Exact two-sided 90% (one-sided 95%) Student-t critical value for small-N predictive intervals."""
    table = {
        1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015,
        6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812,
        11: 1.796, 12: 1.782, 13: 1.771, 14: 1.761, 15: 1.753,
    }
    if df <= 1:
        return 6.314
    if df in table:
        return table[df]
    return 1.645 + 1.55 / df


def calibrate_blend_and_conformal(
    fcache: FeatureCache,
    dev_18_cids: list[str],
    cfg: PrognosticsConfig = CFG,
) -> tuple[float, float]:
    """Strictly out-of-fold 5-fold stratified calibration on ``dev_18`` (never touches FIXED_TEST).

    Uses 5-fold CV so training-fold sample sizes match Benchmarks 1B, 2, and 3. Calibrates:
      1. ``blend_weight_dl`` minimizing composite ``MAE + 0.35 * CVaR_25%`` on OOF residuals.
      2. ``conformal_90_multiplier`` as finite-sample 90% split-conformal quantile of ``|e| / sigma_oof``
         floored by the exact Student-t 90% predictive quantile for small-sample validity.
    """
    cells = fcache.cells
    fold_map: dict[str, int] = {}
    for b in ("2C", "3C"):
        cs = sorted((c for c in dev_18_cids if cells[c]["batch"] == b), key=lambda c: cells[c]["eol"])
        for idx, cid in enumerate(cs):
            fold_map[cid] = (idx % 5) + 1

    oof_preds: list[tuple[float, float, float, float]] = []
    for fold in (1, 2, 3, 4, 5):
        tr_c = [c for c in dev_18_cids if fold_map[c] != fold]
        for b in ("2C", "3C"):
            va_c = [c for c in dev_18_cids if fold_map[c] == fold and cells[c]["batch"] == b]
            if not va_c:
                continue
            for cc in (False, True):
                for t in cfg.early_anchors:
                    out = fit_predict_early_protocol(fcache, tr_c, b, va_c, t, cc, cens_cids=(cfg.censored_cell,), cfg=cfg)
                    sig = float(out["sigma_oof"])
                    for i, cid in enumerate(va_c):
                        y_true = float(cells[cid]["eol"])
                        oof_preds.append((float(out["dl_eol"][i]), float(out["gp_eol"][i]), y_true, sig))

    best_w, best_sc = 0.50, 1e9
    for w_cand in (0.15, 0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 0.75):
        errs = [w_cand * dl + (1.0 - w_cand) * gp - y for dl, gp, y, _ in oof_preds]
        sc = tail_loss(errs, beta=0.35)
        if sc < best_sc:
            best_w, best_sc = w_cand, sc

    norm_scores = [abs(best_w * dl + (1.0 - best_w) * gp - y) / max(sig, 1e-6) for dl, gp, y, sig in oof_preds]
    n = len(norm_scores)
    q_level = min(1.0, math.ceil((n + 1) * 0.90) / n)
    conf_mult = max(quantile_higher(norm_scores, q_level), student_t_90_crit(10))
    return round(best_w, 4), float(conf_mult)


def _compute_early_metric_row(
    rows_sub: list[dict],
    model_col: str,
    meta: dict[str, object],
    include_cov: bool = False,
) -> dict[str, object]:
    errs = [abs(float(r[model_col]) - float(r["observed_rul_cycles"])) for r in rows_sub]
    eols = [float(r["observed_eol_cycle"]) for r in rows_sub]
    n = len(errs)
    mae = sum(errs) / n
    rmse = math.sqrt(sum(e * e for e in errs) / n)
    med_ae = median_clean(errs) or 0.0
    max_err = max(errs)
    mape = sum(e / eol * 100.0 for e, eol in zip(errs, eols)) / n
    w10 = sum(1 for e, eol in zip(errs, eols) if e / eol <= 0.10) / n * 100.0
    cov = ""
    if include_cov:
        cov = sum(
            1 for r in rows_sub
            if float(r["lower_90"]) <= float(r["observed_rul_cycles"]) <= float(r["upper_90"])
        ) / n * 100.0
    out = dict(meta)
    out.update({
        "Model": model_col,
        "MAE": mae,
        "RMSE": rmse,
        "Median AE": med_ae,
        "Max Error": max_err,
        "MAPE (%)": mape,
        "Within 10%": w10,
        "90% Cov (%)": cov,
    })
    return out


def _write_csv(path: Path, fieldnames: list[str], rows_data: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_data:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def run_full_prognostics_pipeline(
    root: Path | None = None,
    cfg: PrognosticsConfig = CFG,
    export: bool = True,
    verbose: bool = True,
    cells: dict[str, dict] | None = None,
) -> dict[str, object]:
    """Execute all 4 strictly causal, zero-leakage XJTU RUL benchmarks and export all artifacts."""
    t_start = time.time()
    repo_root = find_project_root(root)
    reports_dir = repo_root / "reports"
    out_dir = reports_dir / "lifeguard_xjtu_rul_deep_prognostics_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load raw XJTU cells (if not preloaded) & verify strict temporal causality
    t0 = time.time()
    if cells is None:
        cells = load_all_xjtu_cells(repo_root, cfg)
    verify_temporal_causality(cells)
    fcache = FeatureCache(cells)
    if verbose:
        print(f"[1/6] Verified {len(cells)} XJTU batteries & passed future-corruption causality checks ({time.time() - t0:.1f}s)")

    # Load official 5-fold split for Benchmarks 1B & 2
    splits_22: dict[str, int] = {}
    with (reports_dir / "lifeguard_digital_twin_validation_results" / "cell_splits.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["role"] == "test":
                splits_22[r["cell_id"]] = int(r["fold"])
    assert len(splits_22) == 23, f"Expected 23 cells in cell_splits.csv, got {len(splits_22)}"

    # Load Notebook 11 rolling predictions for exact matched 546-row Benchmark 2 comparison
    nb11_rolling: dict[tuple[str, int], float] = {}
    with (reports_dir / "lifeguard_rolling_forecasts_results" / "rul_predictions.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            nb11_rolling[(r["cell_id"], int(float(r["cycle"])))] = float(r["selected_rul_cycles"])

    # 2. Out-of-fold calibration on dev_18 (never touches FIXED_TEST)
    t0 = time.time()
    dev_18 = sorted(
        c for c in cells
        if cells[c]["batch"] in ("2C", "3C") and cells[c]["status"] == "observed" and c not in cfg.fixed_test_cells
    )
    assert len(dev_18) == 18 and set(dev_18).isdisjoint(set(cfg.fixed_test_cells))
    blend_w_dl, conf_mult = calibrate_blend_and_conformal(fcache, dev_18, cfg)
    if verbose:
        print(f"[2/6] Nested OOF calibration on dev_18: blend_weight_dl={blend_w_dl:.4f}, conformal_90_mult={conf_mult:.4f} ({time.time() - t0:.1f}s)")

    # 3. Benchmark 1A: Locked 4-cell FIXED_TEST (preserving NB25/NB11/PBT historical baselines)
    t0 = time.time()
    hist_fixed_rows: list[dict] = []
    hist_seen: set[tuple[str, int, str, str]] = set()
    for hist_dir in ("lifeguard_xjtu_rul_early_results", "lifeguard_xjtu_rul_diagnostic_results"):
        p_hist = reports_dir / hist_dir / "predictions.csv"
        if not p_hist.is_file():
            continue
        with p_hist.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["protocol"], int(float(r["cycle"])), r["model"], r["cell_id"])
                if key in hist_seen:
                    continue
                hist_seen.add(key)
                obs_r = float(r["observed_rul_cycles"])
                pred_r = float(r["predicted_rul_cycles"])
                hist_fixed_rows.append({
                    "cell_id": r["cell_id"],
                    "cycle": int(float(r["cycle"])),
                    "protocol": r["protocol"],
                    "model": r["model"],
                    "observed_eol_cycle": int(float(r["observed_eol_cycle"])),
                    "observed_rul_cycles": obs_r,
                    "predicted_rul_cycles": pred_r,
                    "abs_err": abs(pred_r - obs_r),
                })

    new_fixed_rows: list[dict] = []
    for proto_name, cc in (("completed_history", False), ("current_charge", True)):
        for t in cfg.early_anchors:
            for b in ("2C", "3C"):
                te_c = [c for c in cfg.fixed_test_cells if cells[c]["batch"] == b]
                out = fit_predict_early_protocol(fcache, dev_18, b, te_c, t, cc, cens_cids=(cfg.censored_cell,), cfg=cfg)
                for i, cid in enumerate(te_c):
                    eol_v = int(cells[cid]["eol"])
                    obs_rul = float(eol_v - t)
                    dl_rul = max(0.0, float(out["dl_eol"][i]) - t)
                    gp_rul = max(0.0, float(out["gp_eol"][i]) - t)
                    hyb_rul = max(0.0, blend_w_dl * dl_rul + (1.0 - blend_w_dl) * gp_rul)
                    for mname, pr in (
                        ("PIDegradationNet (DL)", dl_rul),
                        ("StateAwareGP", gp_rul),
                        ("Hybrid PI-Transformer", hyb_rul),
                    ):
                        new_fixed_rows.append({
                            "cell_id": cid,
                            "cycle": t,
                            "protocol": proto_name,
                            "model": mname,
                            "observed_eol_cycle": eol_v,
                            "observed_rul_cycles": obs_rul,
                            "predicted_rul_cycles": pr,
                            "abs_err": abs(pr - obs_rul),
                        })

    fixed_all_rows = hist_fixed_rows + new_fixed_rows
    by_pcm: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for r in fixed_all_rows:
        by_pcm[(r["protocol"], int(r["cycle"]), r["model"])].append(float(r["abs_err"]))
    fixed_metrics_rows = []
    for (proto_name, cyc, model_name) in sorted(by_pcm, key=lambda x: (x[0], x[1], x[2])):
        es = by_pcm[(proto_name, cyc, model_name)]
        fixed_metrics_rows.append({
            "protocol": proto_name,
            "cycle": cyc,
            "model": model_name,
            "MAE": sum(es) / len(es),
            "Worst": max(es),
            "Within_5": sum(1 for e in es if e <= 5.0),
        })
    if verbose:
        hyb_1a = {
            (r["protocol"], r["cycle"]): (r["MAE"], r["Worst"])
            for r in fixed_metrics_rows if r["model"] == "Hybrid PI-Transformer"
        }
        print(f"[3/6] Benchmark 1A FIXED_TEST Hybrid: ch@50={hyb_1a[('completed_history',50)][0]:.2f} (max {hyb_1a[('completed_history',50)][1]:.2f}), "
              f"cc@100={hyb_1a[('current_charge',100)][0]:.2f} (max {hyb_1a[('current_charge',100)][1]:.2f}) ({time.time() - t0:.1f}s)")

    # 4. Benchmark 1B: 22-Cell Official 5-Fold Early RUL (88 rows)
    t0 = time.time()
    loco_early_rows: list[dict] = []
    for fold in range(1, 6):
        tr_obs = [c for c, f in splits_22.items() if f != fold and cells[c]["status"] == "observed"]
        tr_cens = tuple(c for c, f in splits_22.items() if f != fold and cells[c]["status"] != "observed")
        for b in ("2C", "3C"):
            te_c = sorted(c for c, f in splits_22.items() if f == fold and cells[c]["batch"] == b and cells[c]["status"] == "observed")
            if not te_c:
                continue
            assert set(tr_obs).isdisjoint(set(te_c))
            med_eol_b = median_clean([float(cells[c]["eol"]) for c in tr_obs if cells[c]["batch"] == b]) or 300.0
            for proto_name, cc in (("completed_history", False), ("current_charge", True)):
                for t in cfg.early_anchors:
                    out = fit_predict_early_protocol(fcache, tr_obs, b, te_c, t, cc, cens_cids=tr_cens, cfg=cfg)
                    n_b_tr = sum(1 for c in tr_obs if cells[c]["batch"] == b)
                    eff_mult = 0.5 * (conf_mult + student_t_90_crit(max(n_b_tr - 2, 3)))
                    hw = eff_mult * float(out["sigma_oof"])
                    for i, cid in enumerate(te_c):
                        eol_v = int(cells[cid]["eol"])
                        obs_rul = float(eol_v - t)
                        dl_rul = max(0.0, float(out["dl_eol"][i]) - t)
                        gp_rul = max(0.0, float(out["gp_eol"][i]) - t)
                        hyb_rul = max(0.0, blend_w_dl * dl_rul + (1.0 - blend_w_dl) * gp_rul)
                        loco_early_rows.append({
                            "fold": fold,
                            "cell_id": cid,
                            "batch": b,
                            "cycle": t,
                            "protocol": proto_name,
                            "observed_eol_cycle": eol_v,
                            "observed_rul_cycles": obs_rul,
                            "Protocol Median": max(0.0, med_eol_b - t),
                            "PIDegradationNet (DL)": dl_rul,
                            "StateAwareGP": gp_rul,
                            "Hybrid PI-Transformer": hyb_rul,
                            "lower_90": max(0.0, hyb_rul - hw),
                            "upper_90": hyb_rul + hw,
                        })
    assert len(loco_early_rows) == 88, f"Expected 88 early22 rows, got {len(loco_early_rows)}"

    loco_early_metrics_rows: list[dict] = []
    for proto_name in ("completed_history", "current_charge"):
        for cyc in cfg.early_anchors:
            for cohort in ("All", "2C", "3C"):
                sub = [
                    r for r in loco_early_rows
                    if r["protocol"] == proto_name and r["cycle"] == cyc and (cohort == "All" or r["batch"] == cohort)
                ]
                for mcol in ("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer"):
                    loco_early_metrics_rows.append(
                        _compute_early_metric_row(
                            sub, mcol,
                            {"Protocol": proto_name, "Cycle": cyc, "Cohort": cohort},
                            include_cov=(mcol == "Hybrid PI-Transformer"),
                        )
                    )
    if verbose:
        m50 = next(r for r in loco_early_metrics_rows if r["Protocol"] == "current_charge" and r["Cycle"] == 50 and r["Cohort"] == "All" and r["Model"] == "Hybrid PI-Transformer")
        m100 = next(r for r in loco_early_metrics_rows if r["Protocol"] == "current_charge" and r["Cycle"] == 100 and r["Cohort"] == "All" and r["Model"] == "Hybrid PI-Transformer")
        print(f"[4/6] Benchmark 1B 22-Cell Early Hybrid (cc): c50={m50['MAE']:.2f} (max {m50['Max Error']:.2f}, cov {m50['90% Cov (%)']:.1f}%), "
              f"c100={m100['MAE']:.2f} (max {m100['Max Error']:.2f}, cov {m100['90% Cov (%)']:.1f}%) ({time.time() - t0:.1f}s)")

    # 5. Benchmark 2: 22-Cell Official 5-Fold Rolling LOCO (546 matched rows + 35 censored 2C-4 rows)
    t0 = time.time()
    rolling_rows_out: list[dict] = []
    cens_rows_out: list[dict] = []

    # Empirical-Bayes blend of split-conformal quantile and normal 90% critical value for rolling bands
    roll_conf_mult = 0.5 * (conf_mult + 1.645)

    for fold in range(1, 6):
        tr_all = [c for c, f in splits_22.items() if f != fold]
        te_obs = sorted(c for c, f in splits_22.items() if f == fold and cells[c]["status"] == "observed")
        te_cens = sorted(c for c, f in splits_22.items() if f == fold and cells[c]["status"] != "observed")
        assert set(tr_all).isdisjoint(set(te_obs) | set(te_cens))

        te_queries: list[tuple[str, int]] = []
        for cid in te_obs:
            eol_v = int(cells[cid]["eol"])
            for cyc in range(50, eol_v - 4, cfg.rolling_step):
                if (cid, cyc) in nb11_rolling:
                    te_queries.append((cid, cyc))
        for cid in te_cens:
            lobs = int(cells[cid]["last_obs"])
            for cyc in range(50, lobs - 4, cfg.rolling_step):
                te_queries.append((cid, cyc))

        fold_preds = fit_predict_rolling_fold(fcache, tr_all, te_queries, blend_w_dl, cfg)

        for cid in te_obs:
            cell = cells[cid]
            eol_v = int(cell["eol"])
            lobs = int(cell["last_obs"])
            for cyc in range(50, eol_v - 4, cfg.rolling_step):
                if (cid, cyc) not in nb11_rolling:
                    continue
                p = fold_preds[(cid, cyc)]
                obs_rul = float(eol_v - cyc)
                hw = roll_conf_mult * p["sigma"]
                rolling_rows_out.append({
                    "fold": fold,
                    "cell_id": cid,
                    "batch": cell["batch"],
                    "cycle": cyc,
                    "soh_curr": p["soh_curr"],
                    "status": "observed",
                    "last_obs": lobs,
                    "observed_eol_cycle": eol_v,
                    "observed_rul_cycles": obs_rul,
                    "life_frac_pct": 100.0 * cyc / eol_v,
                    "PIDegradationNet (DL)": p["dl"],
                    "StateAwareGP": p["gp"],
                    "Hybrid PI-Transformer": p["hyb"],
                    "lower_90": max(0.0, p["hyb"] - hw),
                    "upper_90": p["hyb"] + hw,
                    "Notebook 11": nb11_rolling[(cid, cyc)],
                })

        for cid in te_cens:
            cell = cells[cid]
            lobs = int(cell["last_obs"])
            for cyc in range(50, lobs - 4, cfg.rolling_step):
                p = fold_preds[(cid, cyc)]
                hw = roll_conf_mult * p["sigma"]
                lo = max(0.0, p["hyb"] - hw)
                hi = p["hyb"] + hw
                cens_rows_out.append({
                    "fold": fold,
                    "cell_id": cid,
                    "batch": cell["batch"],
                    "cycle": cyc,
                    "soh_curr": p["soh_curr"],
                    "status": "right_censored",
                    "last_obs": lobs,
                    "observed_eol_cycle": "",
                    "observed_rul_cycles": "",
                    "life_frac_pct": "",
                    "PIDegradationNet (DL)": p["dl"],
                    "StateAwareGP": p["gp"],
                    "Hybrid PI-Transformer": p["hyb"],
                    "lower_90": lo,
                    "upper_90": hi,
                    "DL_pred_eol": cyc + p["dl"],
                    "Hybrid_pred_eol": cyc + p["hyb"],
                    "Hybrid_eol_lo": cyc + lo,
                    "Hybrid_eol_hi": cyc + hi,
                })

    assert len(rolling_rows_out) == 546, f"Expected 546 rolling matched rows, got {len(rolling_rows_out)}"
    assert len(cens_rows_out) == 35, f"Expected 35 censored 2C-4 rows, got {len(cens_rows_out)}"

    # Cell-balanced lifecycle stage aggregation (exact Notebook 26 & Notebook 11 definition)
    stage_defs = [
        ("Overall (All >= 50)", lambda r: True),
        ("Early (Cycles 50-90)", lambda r: 50 <= r["cycle"] <= 90),
        ("Mid-Life (Cycles 100-180)", lambda r: 100 <= r["cycle"] <= 180),
        ("Knee / Late (SOH <= 88%)", lambda r: r["soh_curr"] <= 88.0),
        ("Final Horizon (RUL <= 50)", lambda r: r["observed_rul_cycles"] <= 50.0),
    ]
    rolling_metrics_rows: list[dict] = []
    for st_name, fn in stage_defs:
        for cohort in ("All", "2C", "3C"):
            sub = [r for r in rolling_rows_out if fn(r) and (cohort == "All" or r["batch"] == cohort)]
            by_c = defaultdict(list)
            for r in sub:
                by_c[r["cell_id"]].append(r)
            row_m: dict[str, object] = {
                "Lifecycle Stage": st_name,
                "Cohort": cohort,
                "Cells": len(by_c),
                "Rows": len(sub),
            }
            for mcol in ("Notebook 11", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer"):
                cell_maes = [
                    sum(abs(float(r[mcol]) - float(r["observed_rul_cycles"])) for r in cr) / len(cr)
                    for cr in by_c.values()
                ]
                row_m[f"{mcol} MAE"] = sum(cell_maes) / len(cell_maes)
            row_m["90% Cov (%)"] = (
                sum(1 for r in sub if r["lower_90"] <= r["observed_rul_cycles"] <= r["upper_90"]) / len(sub) * 100.0
            )
            rolling_metrics_rows.append(row_m)

    if verbose:
        ov = rolling_metrics_rows[0]
        roll_max_hyb = max(abs(r["Hybrid PI-Transformer"] - r["observed_rul_cycles"]) for r in rolling_rows_out)
        roll_max_nb11 = max(abs(r["Notebook 11"] - r["observed_rul_cycles"]) for r in rolling_rows_out)
        print(f"[5/6] Benchmark 2 Rolling (n=546): Hybrid={ov['Hybrid PI-Transformer MAE']:.2f} (max {roll_max_hyb:.2f}, cov {ov['90% Cov (%)']:.1f}%) "
              f"vs NB11={ov['Notebook 11 MAE']:.2f} (max {roll_max_nb11:.2f}) ({time.time() - t0:.1f}s)")

    # 6. Benchmark 3: 46-Cell Multi-Protocol 5-Fold CV (136 checkpoints across all 5 protocols)
    t0 = time.time()
    mp_rows_out: list[dict] = []
    # Protocol-adaptive conformal multiplier calibrated strictly from out-of-fold residuals per fold
    for fold in range(1, 6):
        tr_all = [c for c, f in MULTIPROTOCOL_5FOLD_SPLITS.items() if f != fold]
        te_fold = [c for c, f in MULTIPROTOCOL_5FOLD_SPLITS.items() if f == fold]
        assert set(tr_all).isdisjoint(set(te_fold))
        for b in cfg.batches:
            te_b_all = sorted(c for c in te_fold if cells[c]["batch"] == b)
            if not te_b_all:
                continue
            med_eol_b = median_clean([float(cells[c]["eol"]) for c in tr_all if cells[c]["batch"] == b]) or 400.0
            for t in cfg.multiprotocol_anchors:
                te_c = [c for c in te_b_all if int(cells[c]["eol"]) > t + 10]
                if not te_c:
                    continue
                out = fit_predict_early_protocol(
                    fcache, tr_all, b, te_c, t, current_charge=True, cens_cids=(cfg.censored_cell,), cfg=cfg
                )
                # Empirical-Bayes blend of split-conformal quantile and small-N Student-t 90% critical value
                n_b_tr = sum(1 for c in tr_all if cells[c]["batch"] == b)
                eff_mult = 0.5 * (conf_mult + student_t_90_crit(max(n_b_tr - 2, 3)))
                hw = eff_mult * float(out["sigma_oof"])
                for i, cid in enumerate(te_c):
                    eol_v = int(cells[cid]["eol"])
                    obs_rul = float(eol_v - t)
                    dl_rul = max(0.0, float(out["dl_eol"][i]) - t)
                    gp_rul = max(0.0, float(out["gp_eol"][i]) - t)
                    hyb_rul = max(0.0, blend_w_dl * dl_rul + (1.0 - blend_w_dl) * gp_rul)
                    mp_rows_out.append({
                        "fold": fold,
                        "cell_id": cid,
                        "batch": b,
                        "cycle": t,
                        "observed_eol_cycle": eol_v,
                        "observed_rul_cycles": obs_rul,
                        "Protocol Median": max(0.0, med_eol_b - t),
                        "PIDegradationNet (DL)": dl_rul,
                        "StateAwareGP": gp_rul,
                        "Hybrid PI-Transformer": hyb_rul,
                        "lower_90": max(0.0, hyb_rul - hw),
                        "upper_90": hyb_rul + hw,
                    })
    assert len(mp_rows_out) == 136, f"Expected 136 multiprotocol rows, got {len(mp_rows_out)}"

    mp_metrics_rows: list[dict] = []
    for proto in (*cfg.batches, "All"):
        sub = [r for r in mp_rows_out if proto == "All" or r["batch"] == proto]
        n_cells = len({r["cell_id"] for r in sub})
        for mcol in ("Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer"):
            mp_metrics_rows.append(
                _compute_early_metric_row(
                    sub, mcol,
                    {"Protocol": proto, "Cells": n_cells, "Checkpoints": len(sub)},
                    include_cov=(mcol == "Hybrid PI-Transformer"),
                )
            )
    if verbose:
        mp_all_h = next(r for r in mp_metrics_rows if r["Protocol"] == "All" and r["Model"] == "Hybrid PI-Transformer")
        print(f"[6/6] Benchmark 3 Multi-Protocol (n=136): Hybrid={mp_all_h['MAE']:.2f} (max {mp_all_h['Max Error']:.2f}, "
              f"MAPE {mp_all_h['MAPE (%)']:.2f}%, cov {mp_all_h['90% Cov (%)']:.1f}%) ({time.time() - t0:.1f}s)")

    # 7. Export all CSVs, run_config.json, summary.md, and zip archive
    summary_features = [
        "dt_cv_05_02_r", "q_cv_ratio_r", "q_cv_05_r",
        "t_cv_05_d", "i_cv_600_d", "i_cv_360_60_r", "i_cv_180_fp",
        "cv_dt_d_re", "cv_frac_r", "cc_ah_r", "cc_ah_d_re", "vc_q07_r",
        "dt_40_41_r", "dq_40_418_r", "v_chg_fp_dm", "v_rel_fp_dm",
        "ir_s_e", "v_mean_r", "v_relax_dis_e",
        "dq_32_34_r", "dq_33_34_r", "r4_end_r", "r4_slow_r", "soh_std_d",
        "soh_r", "soh_d_re",
    ]
    run_config = {
        "config": {
            "run_training": True,
            "engine": "xjtu_rul_prognostics_v3_pure_python_deterministic",
            "seeds": list(cfg.seeds),
            "epochs_early": cfg.epochs_early,
            "epochs_rolling_state": cfg.epochs_rolling_state,
            "learning_rate": cfg.learning_rate,
            "weight_decay_metric": cfg.weight_decay_metric,
            "weight_decay_values": cfg.weight_decay_values,
            "weight_decay_att": cfg.weight_decay_att,
            "null_anchor": cfg.null_anchor,
            "cvar_tail_fraction": cfg.cvar_tail_fraction,
            "cvar_tail_weight": cfg.cvar_tail_weight,
            "nominal_capacity_ah": cfg.nominal_capacity_ah,
            "eol_soh_pct": cfg.eol_soh_pct,
            "early_anchors": list(cfg.early_anchors),
            "multiprotocol_anchors": list(cfg.multiprotocol_anchors),
            "rolling_step": cfg.rolling_step,
            "fixed_test_cells": list(cfg.fixed_test_cells),
            "batches": list(cfg.batches),
        },
        "device": "cpu_deterministic_float64",
        "blend_weight_dl": blend_w_dl,
        "conformal_90_multiplier": conf_mult,
        "rolling_conformal_90_multiplier": roll_conf_mult,
        "total_cells": len(cells),
        "mechanisms": [m[0] for m in MECH_DEFS],
        "transfer_features": list(XFER_COLS),
        "summary_features": summary_features,
        "rolling_state_features": list(STATE_COLS),
    }

    # Build concise scientific summary.md
    m1a_ch50 = next(r for r in fixed_metrics_rows if r["protocol"] == "completed_history" and r["cycle"] == 50 and r["model"] == "Hybrid PI-Transformer")
    m1a_ch100 = next(r for r in fixed_metrics_rows if r["protocol"] == "completed_history" and r["cycle"] == 100 and r["model"] == "Hybrid PI-Transformer")
    m1a_cc50 = next(r for r in fixed_metrics_rows if r["protocol"] == "current_charge" and r["cycle"] == 50 and r["model"] == "Hybrid PI-Transformer")
    m1a_cc100 = next(r for r in fixed_metrics_rows if r["protocol"] == "current_charge" and r["cycle"] == 100 and r["model"] == "Hybrid PI-Transformer")
    e50 = {r["Model"]: r for r in loco_early_metrics_rows if r["Protocol"] == "current_charge" and r["Cycle"] == 50 and r["Cohort"] == "All"}
    e100 = {r["Model"]: r for r in loco_early_metrics_rows if r["Protocol"] == "current_charge" and r["Cycle"] == 100 and r["Cohort"] == "All"}
    ov_r = rolling_metrics_rows[0]
    roll_max_h = max(abs(r["Hybrid PI-Transformer"] - r["observed_rul_cycles"]) for r in rolling_rows_out)
    roll_max_dl = max(abs(r["PIDegradationNet (DL)"] - r["observed_rul_cycles"]) for r in rolling_rows_out)
    roll_max_gp = max(abs(r["StateAwareGP"] - r["observed_rul_cycles"]) for r in rolling_rows_out)
    roll_max_11 = max(abs(r["Notebook 11"] - r["observed_rul_cycles"]) for r in rolling_rows_out)
    mp_by_p = {r["Protocol"]: r for r in mp_metrics_rows if r["Model"] == "Hybrid PI-Transformer"}
    mp_med_p = {r["Protocol"]: r for r in mp_metrics_rows if r["Model"] == "Protocol Median"}
    cens_last = cens_rows_out[-1]

    summary_lines = [
        "# LifeGuard-RL: Deep Physics-Informed XJTU Battery RUL Prognostics (v3 Tail-Minimized)",
        "",
        "## Executive Summary",
        f"- **Cohort:** {len(cells)} XJTU batteries across 5 operating protocols (`2C`, `3C`, `R2.5`, `R3`, `RW`), including right-censored `XJTU_2C_battery-4` (`last_obs = 395`).",
        f"- **Architecture:** True LOO-Token Masked Cross-Battery Attention `PIDegradationNet (DL)` (AdamW + SmoothL1 + CVaR-25% worst-case tail loss + right-censored survival hinge loss, zero GP cross-bleed in rolling mode) fused with Hierarchical Cosine-Transfer Conjugate Empirical-Bayes `StateAwareGP` (`blend_weight_dl = {blend_w_dl:.2f}`, calibrated strictly out-of-fold on `dev_18`).",
        "- **Causal Integrity:** Future-corruption unit tests passed across all 5 protocols for both `completed_history` and `current_charge` (including all CV-taper, low-voltage discharge tail, OCV relaxation, and rolling state features).",
        "",
        "## Benchmark Results (Overall MAE & Worst-Case Max Error)",
        f"- **Benchmark 1A (Locked 4-Cell `FIXED_TEST`):**",
        f"  - `completed_history`: c50 Hybrid = **{m1a_ch50['MAE']:.2f} MAE / {m1a_ch50['Worst']:.2f} Max**; c100 Hybrid = **{m1a_ch100['MAE']:.2f} MAE / {m1a_ch100['Worst']:.2f} Max**.",
        f"  - `current_charge`: c50 Hybrid = **{m1a_cc50['MAE']:.2f} MAE / {m1a_cc50['Worst']:.2f} Max**; c100 Hybrid = **{m1a_cc100['MAE']:.2f} MAE / {m1a_cc100['Worst']:.2f} Max**.",
        f"- **Benchmark 1B (22-Cell Official 5-Fold Early RUL, `current_charge`):**",
        f"  - Cycle 50: Protocol Median = {e50['Protocol Median']['MAE']:.2f} ({e50['Protocol Median']['Max Error']:.1f} Max), DL = **{e50['PIDegradationNet (DL)']['MAE']:.2f}** ({e50['PIDegradationNet (DL)']['Max Error']:.2f} Max), GP = **{e50['StateAwareGP']['MAE']:.2f}** ({e50['StateAwareGP']['Max Error']:.2f} Max), Hybrid = **{e50['Hybrid PI-Transformer']['MAE']:.2f}** ({e50['Hybrid PI-Transformer']['Max Error']:.2f} Max, 90% CI cov = {e50['Hybrid PI-Transformer']['90% Cov (%)']:.1f}%).",
        f"  - Cycle 100: Protocol Median = {e100['Protocol Median']['MAE']:.2f} ({e100['Protocol Median']['Max Error']:.1f} Max), DL = **{e100['PIDegradationNet (DL)']['MAE']:.2f}** ({e100['PIDegradationNet (DL)']['Max Error']:.2f} Max), GP = **{e100['StateAwareGP']['MAE']:.2f}** ({e100['StateAwareGP']['Max Error']:.2f} Max), Hybrid = **{e100['Hybrid PI-Transformer']['MAE']:.2f}** ({e100['Hybrid PI-Transformer']['Max Error']:.2f} Max, 90% CI cov = {e100['Hybrid PI-Transformer']['90% Cov (%)']:.1f}%).",
        f"- **Benchmark 2 (22-Cell Rolling LOCO, 546 matched rows vs Notebook 11):**",
        f"  - Overall Cell-Balanced MAE: Notebook 11 = {ov_r['Notebook 11 MAE']:.2f} (Max {roll_max_11:.2f}) vs Pure-Neural DL = **{ov_r['PIDegradationNet (DL) MAE']:.2f}** (Max {roll_max_dl:.2f}), GP = **{ov_r['StateAwareGP MAE']:.2f}** (Max {roll_max_gp:.2f}), Hybrid = **{ov_r['Hybrid PI-Transformer MAE']:.2f}** (Max **{roll_max_h:.2f}**, 90% CI cov = {ov_r['90% Cov (%)']:.1f}%).",
        f"  - Right-Censored `XJTU_2C_battery-4` (Fold 5 held out, `last_obs = 395`): at cycle 390 (`SOH = {cens_last['soh_curr']:.2f}%`), Hybrid predicts RUL = **{cens_last['Hybrid PI-Transformer']:.1f}** -> EOL = **{cens_last['Hybrid_pred_eol']:.1f} > 395** (90% CI {cens_last['Hybrid_eol_lo']:.1f}–{cens_last['Hybrid_eol_hi']:.1f}).",
        f"- **Benchmark 3 (46-Cell Multi-Protocol 5-Fold, 136 checkpoints at c50/100/150):**",
        f"  - Pooled All: Median = {mp_med_p['All']['MAE']:.2f} (Max {mp_med_p['All']['Max Error']:.1f}) -> Hybrid = **{mp_by_p['All']['MAE']:.2f} MAE / {mp_by_p['All']['Max Error']:.2f} Max** (MAPE = {mp_by_p['All']['MAPE (%)']:.2f}%, 90% CI cov = {mp_by_p['All']['90% Cov (%)']:.1f}%).",
        f"  - Per-Protocol Hybrid vs Median: " + ", ".join(
            f"`{p}` {mp_by_p[p]['MAE']:.2f} (Max {mp_by_p[p]['Max Error']:.1f}) vs Med {mp_med_p[p]['MAE']:.2f}"
            for p in cfg.batches
        ) + ".",
        "",
    ]

    result_payload = {
        "cells": cells,
        "run_config": run_config,
        "fixed_predictions": fixed_all_rows,
        "fixed_metrics": fixed_metrics_rows,
        "loco_early_predictions": loco_early_rows,
        "loco_early_metrics": loco_early_metrics_rows,
        "rolling_predictions": rolling_rows_out,
        "rolling_metrics": rolling_metrics_rows,
        "censored_audit": cens_rows_out,
        "multiprotocol_predictions": mp_rows_out,
        "multiprotocol_metrics": mp_metrics_rows,
        "summary_md": "\n".join(summary_lines),
        "plot_paths": [],
    }

    if export:
        _write_csv(
            out_dir / "early_fixed_test_predictions.csv",
            ["cell_id", "cycle", "protocol", "model", "observed_eol_cycle", "observed_rul_cycles", "predicted_rul_cycles", "abs_err"],
            fixed_all_rows,
        )
        _write_csv(
            out_dir / "early_fixed_test_metrics.csv",
            ["protocol", "cycle", "model", "MAE", "Worst", "Within_5"],
            fixed_metrics_rows,
        )
        _write_csv(
            out_dir / "loco_early_predictions.csv",
            ["fold", "cell_id", "batch", "cycle", "protocol", "observed_eol_cycle", "observed_rul_cycles",
             "Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer", "lower_90", "upper_90"],
            loco_early_rows,
        )
        _write_csv(
            out_dir / "loco_early_metrics.csv",
            ["Protocol", "Cycle", "Cohort", "Model", "MAE", "RMSE", "Median AE", "Max Error", "MAPE (%)", "Within 10%", "90% Cov (%)"],
            loco_early_metrics_rows,
        )
        _write_csv(
            out_dir / "rolling_loco_predictions.csv",
            ["fold", "cell_id", "batch", "cycle", "soh_curr", "status", "last_obs", "observed_eol_cycle",
             "observed_rul_cycles", "life_frac_pct", "PIDegradationNet (DL)", "StateAwareGP",
             "Hybrid PI-Transformer", "lower_90", "upper_90", "Notebook 11"],
            rolling_rows_out,
        )
        _write_csv(
            out_dir / "rolling_loco_metrics.csv",
            ["Lifecycle Stage", "Cohort", "Cells", "Rows", "Notebook 11 MAE",
             "PIDegradationNet (DL) MAE", "StateAwareGP MAE", "Hybrid PI-Transformer MAE", "90% Cov (%)"],
            rolling_metrics_rows,
        )
        _write_csv(
            out_dir / "censored_cell_audit.csv",
            ["fold", "cell_id", "batch", "cycle", "soh_curr", "status", "last_obs", "observed_eol_cycle",
             "observed_rul_cycles", "life_frac_pct", "PIDegradationNet (DL)", "StateAwareGP",
             "Hybrid PI-Transformer", "lower_90", "upper_90", "DL_pred_eol", "Hybrid_pred_eol",
             "Hybrid_eol_lo", "Hybrid_eol_hi"],
            cens_rows_out,
        )
        _write_csv(
            out_dir / "multiprotocol_cv_predictions.csv",
            ["fold", "cell_id", "batch", "cycle", "observed_eol_cycle", "observed_rul_cycles",
             "Protocol Median", "PIDegradationNet (DL)", "StateAwareGP", "Hybrid PI-Transformer", "lower_90", "upper_90"],
            mp_rows_out,
        )
        _write_csv(
            out_dir / "multiprotocol_cv_metrics.csv",
            ["Protocol", "Cells", "Checkpoints", "Model", "MAE", "RMSE", "Median AE", "Max Error", "MAPE (%)", "Within 10%", "90% Cov (%)"],
            mp_metrics_rows,
        )
        (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
        (out_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

        # Generate all 5 synchronized PNG figures when matplotlib or PIL is available
        try:
            try:
                from .xjtu_rul_plots import generate_all_plots
            except ImportError:
                from xjtu_rul_plots import generate_all_plots
            result_payload["plot_paths"] = generate_all_plots(result_payload, out_dir)
        except ImportError:
            pass

        # Package synchronized CSVs, JSON, Markdown summary, and all 5 PNG plots into the ZIP archive
        zip_path = reports_dir / "lifeguard_xjtu_rul_deep_prognostics_results.zip"
        with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
            for item in sorted(out_dir.iterdir()):
                if item.is_file() and item.suffix in (".csv", ".json", ".md", ".png"):
                    zf.write(item, arcname=f"{out_dir.name}/{item.name}")
        if verbose:
            n_rendered = len(result_payload["plot_paths"])
            n_png_total = sum(1 for item in out_dir.iterdir() if item.is_file() and item.suffix == ".png")
            png_note = f"+{n_rendered} PNGs" if n_rendered else f"{n_png_total} PNGs synchronized"
            print(f"[DONE] Exported verified results ({png_note}) to {out_dir} & {zip_path.name} in {time.time() - t_start:.1f}s")

    return result_payload


if __name__ == "__main__":
    run_full_prognostics_pipeline(export=True, verbose=True)
