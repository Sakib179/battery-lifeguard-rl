# LifeGuard-RL: Deep Physics-Informed XJTU Battery RUL Prognostics (v3 Tail-Minimized)

## Executive Summary
- **Cohort:** 47 XJTU batteries across 5 operating protocols (`2C`, `3C`, `R2.5`, `R3`, `RW`), including right-censored `XJTU_2C_battery-4` (`last_obs = 395`).
- **Architecture:** True LOO-Token Masked Cross-Battery Attention `PIDegradationNet (DL)` (AdamW + SmoothL1 + CVaR-25% worst-case tail loss + right-censored survival hinge loss, zero GP cross-bleed in rolling mode) fused with Hierarchical Cosine-Transfer Conjugate Empirical-Bayes `StateAwareGP` (`blend_weight_dl = 0.75`, calibrated strictly out-of-fold on `dev_18`).
- **Causal Integrity:** Future-corruption unit tests passed across all 5 protocols for both `completed_history` and `current_charge` (including all CV-taper, low-voltage discharge tail, OCV relaxation, and rolling state features).

## Benchmark Results (Overall MAE & Worst-Case Max Error)
- **Benchmark 1A (Locked 4-Cell `FIXED_TEST`):**
  - `completed_history`: c50 Hybrid = **12.97 MAE / 24.13 Max**; c100 Hybrid = **12.14 MAE / 25.44 Max**.
  - `current_charge`: c50 Hybrid = **13.50 MAE / 24.39 Max**; c100 Hybrid = **12.22 MAE / 25.72 Max**.
- **Benchmark 1B (22-Cell Official 5-Fold Early RUL, `current_charge`):**
  - Cycle 50: Protocol Median = 41.25 (155.5 Max), DL = **11.88** (35.84 Max), GP = **11.61** (35.49 Max), Hybrid = **11.81** (35.75 Max, 90% CI cov = 95.5%).
  - Cycle 100: Protocol Median = 41.25 (155.5 Max), DL = **12.61** (28.11 Max), GP = **12.46** (27.41 Max), Hybrid = **12.58** (27.94 Max, 90% CI cov = 95.5%).
- **Benchmark 2 (22-Cell Rolling LOCO, 546 matched rows vs Notebook 11):**
  - Overall Cell-Balanced MAE: Notebook 11 = 11.19 (Max 37.62) vs Pure-Neural DL = **9.65** (Max 35.77), GP = **9.37** (Max 36.50), Hybrid = **9.56** (Max **35.95**, 90% CI cov = 94.7%).
  - Right-Censored `XJTU_2C_battery-4` (Fold 5 held out, `last_obs = 395`): at cycle 390 (`SOH = 81.10%`), Hybrid predicts RUL = **8.6** -> EOL = **398.6 > 395** (90% CI 390.0–413.9).
- **Benchmark 3 (46-Cell Multi-Protocol 5-Fold, 136 checkpoints at c50/100/150):**
  - Pooled All: Median = 47.98 (Max 155.5) -> Hybrid = **22.65 MAE / 86.81 Max** (MAPE = 5.61%, 90% CI cov = 90.4%).
  - Per-Protocol Hybrid vs Median: `2C` 4.25 (Max 8.7) vs Med 8.14, `3C` 17.82 (Max 42.8) vs Med 60.15, `R2.5` 22.03 (Max 62.9) vs Med 37.50, `R3` 54.70 (Max 86.8) vs Med 56.25, `RW` 16.01 (Max 67.6) vs Med 63.25.
