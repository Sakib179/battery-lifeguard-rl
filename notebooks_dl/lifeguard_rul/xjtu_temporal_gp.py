"""GP baselines and cumulative feature ablations for Notebook 27.

Labels are read exclusively from training cells. Query keys are (battery, issue
cycle). E0 reuses Notebook 26's small PLS fits, with vectorized state inference.
All methods operate separately within each charge rate.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

if __package__:
    from . import xjtu_rul_prognostics as nb
else:
    import xjtu_rul_prognostics as nb


# Each tuple specifies input columns, optional coefficient signs, kernel
# correction, ridge penalty and minimum support for the kernel correction.
_DYNAMICS = (
    ("signed_trend", ("signed_10", "signed_20", "signed_40", "turn"), None, True, 2., 6.),
    ("early_rise", ("early_rise", "soh_d_re", "soh_r"), None, True, 2., 6.),
)
_ELECTRICAL = (
    ("taper", ("dt_cv_05_02_r", "q_cv_ratio_r", "i_cv_180_fp"), None, True, 1., 6.),
    ("taper_change", ("dt_cv_05_02_d", "q_cv_ratio_d", "i_cv_180_d"), None, True, 1.5, 6.),
    ("relaxation", ("v_rel_fp_dm", "v_chg_fp_dm", "r4_end_d"), None, True, 1., 6.),
    ("discharge", ("v_mean_d", "ir_s_d", "dq_32_34_d", "r4_slow_d"), None, True, 2., 6.),
    ("cc_shift", ("cc_ah_d_re", "dq_40_418_d", "dt_40_41_d"), None, True, 2., 6.),
)
_VIEWS = nb.ROLLING_B1_MECH_DEFS + _DYNAMICS + _ELECTRICAL
_PREFIX = (len(nb.ROLLING_B1_MECH_DEFS), len(nb.ROLLING_B1_MECH_DEFS) + len(_DYNAMICS), len(_VIEWS))


def _history(cache, current_charge):
    """Create local memoizers. The cache lives only for this call to predict."""
    @lru_cache(None)
    def state(cid, t):
        cell = cache.cells[cid]
        prev = t - 1
        if current_charge:
            st = cache.state(cid, t).copy()
        else:
            # Prevent even transient access to issue-cycle charge by NB26.
            history = {i: cell["cycles"][i] for i in range(1, t) if i in cell["cycles"]}
            st = nb.extract_rolling_state({"cycles": history, "batch": cell["batch"]}, t)
            st["cc_now"] = nb._wmed(nb._get_chg_window(cell, prev - 2, prev), "cc_ah", 1.5)
            old = nb._get_chg_window(cell, 1, prev)
            peak = max((r["cc_ah"] for r in old if "cc_ah" in r), default=st["cc_now"])
            st["cc_fade"] = max(0., peak - st["cc_now"])
        for lag in (10, 20, 40):
            center = prev - lag
            past = nb._get_dis_window(cell, center - 2, center + 2)
            st[f"signed_{lag}"] = (st["soh_curr"] - nb._wmed(past, "soh", st["soh_curr"])) / lag
        st["turn"] = st["signed_10"] - st["signed_40"]
        return st

    @lru_cache(None)
    def features(cid, t):
        cell = cache.cells[cid]
        f = cache.early(cid, t, current_charge).copy()
        f.update(state(cid, t))
        start = nb._get_dis_window(cell, 1, 5)
        end = nb._get_dis_window(cell, 45, 49)
        f["early_rise"] = nb._wmed(end, "soh") - nb._wmed(start, "soh")
        for get_window, cutoff, keys in (
            (nb._get_chg_window, t if current_charge else t - 1,
             ("dt_cv_05_02", "q_cv_ratio", "i_cv_180", "dq_40_418", "dt_40_41")),
            (nb._get_dis_window, t - 1, ("r4_end", "r4_slow", "ir_s", "v_mean", "dq_32_34")),
        ):
            base = get_window(cell, 5, 15)
            latest = get_window(cell, cutoff - 9, cutoff)
            for key in keys:
                f[key + "_d"] = nb._wmed(latest, key, np.nan) - nb._wmed(base, key, np.nan)
        return f
    return state, features


def _mechanisms(train_x, train_y, test_x):
    out = []
    for _, columns, signs, kernel, lam, min_n in _VIEWS:
        x = [[r[c] for c in columns] for r in train_x]
        z = [[r[c] for c in columns] for r in test_x]
        # Preserve historical E0 treatment. New change channels may be absent
        # when a voltage crossing/rest is unobserved. Impute within each fit.
        for j, name in enumerate(columns):
            if name.endswith("_d"):
                fill = nb.median_clean([r[j] for r in x])
                for row in x + z:
                    if not np.isfinite(row[j]):
                        row[j] = fill if fill is not None else 0.
        if kernel:
            pred = nb.pred_pls1_gp(x, train_y, z, lam=lam, min_n_gp=min_n, signs=signs)
        else:
            pred = nb.pred_pls1(x, train_y, z, lam=lam, signs=signs)
        out.append(pred)
    return np.asarray(out).T


def _bound(pred, t, y):
    margin = .55 * max(max(y) - min(y), 25.)
    return np.maximum(t + 5., np.clip(pred, min(y) - margin, max(y) + margin))


def _calibrate(features, eol):
    """Determine feature-group weights solely by leave-one-training-cell-out error."""
    errors = []
    for t in (50, 75, 100):
        ids = [cid for cid in eol if eol[cid] > t + 5]
        if len(ids) < 3:
            continue
        x = [features(cid, t) for cid in ids]
        y = [eol[cid] for cid in ids]
        for i, obs in enumerate(x):
            yi = y[:i] + y[i+1:]
            pred = _mechanisms(x[:i] + x[i+1:], yi, [obs])[0]
            errors.append(_bound(pred, t, yi) - y[i])
    if not errors:
        raise ValueError("Rolling calibration needs three observed training cells per protocol")
    scores = np.array([nb.tail_loss(col.tolist()) for col in np.asarray(errors).T])
    weights = np.zeros((len(_PREFIX), len(_VIEWS)))
    for k, stop in enumerate(_PREFIX):
        sub = scores[:stop]
        best = sub.min()
        raw = np.exp(-(sub - best) / max(.14 * best, 1e-6))
        raw[sub > 1.22 * best] = 0.
        weights[k, :stop] = raw / raw.sum()
    return weights


def _kernel(x, z):
    d2 = ((x[:, None, :] - z[None, :, :]) ** 2).sum(axis=-1)
    d = np.sqrt(3. * d2) / 2.6
    return (1. + d) * np.exp(-d)


def _state_gp(state, eol, queries, signed):
    # E1 retains NB26's bounded kinetic estimates, but gives the learner
    # signed slope information even on plateaus and during capacity recovery.
    cols = list(nb.STATE_COLS)
    if signed:
        cols[2:6] = ["signed_10", "signed_20", "signed_40", "turn"]
    fit = [(cid, t) for cid, y in eol.items() for t in range(40, y - 4, 10)
           if state(cid, t)["soh_curr"] <= 94.5]
    def matrix(pairs):
        return np.array([[state(cid, t)[k] for k in cols] for cid, t in pairs], dtype=float)
    x = matrix(fit)
    z = matrix(queries)
    y = np.log([eol[cid] - t + 5. for cid, t in fit])
    mu, sd = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    x = np.clip((x - mu) / sd, -4., 4.)
    z = np.clip((z - mu) / sd, -4., 4.)
    yc = y - y.mean()
    coef = np.linalg.solve(x.T @ x + 6. * np.eye(len(cols)), x.T @ yc)
    alpha = np.linalg.solve(_kernel(x, x) + .08 * np.eye(len(y)), yc - x @ coef)
    log_rul = y.mean() + z @ coef + _kernel(z, x) @ alpha
    return np.maximum(2., np.exp(np.clip(log_rul, .5, 6.)) - 5.)


def _rolling(state, features, eol, queries):
    weights = _calibrate(features, eol)
    last = {}
    for cid, t in queries:
        last[cid] = max(t, last.get(cid, 0))
    snapshots = defaultdict(list)
    for tau in range(50, min(220, max(last.values())) + 1, 10):
        train = [cid for cid in eol if eol[cid] > tau + 5]
        if tau != 50 and len(train) < max(4, int(.75 * len(eol))):
            break
        test = [cid for cid in last if last[cid] >= tau]
        y = [eol[cid] for cid in train]
        views = _mechanisms([features(cid, tau) for cid in train], y,
                            [features(cid, tau) for cid in test])
        for cid, pred in zip(test, _bound(views @ weights.T, tau, y)):
            snapshots[cid].append((tau, pred))

    early, gates = [], []
    for cid, t in queries:
        taus, est = zip(*[(s, val) for s, val in snapshots[cid] if s <= t])
        age = np.asarray(taus) - 50
        long = np.average(est, axis=0, weights=1. + .008 * age)
        # E3 suppresses persistent early bias with a 20-cycle half-life.
        recent = np.average(np.asarray(est)[:, 2], weights=np.exp2((age - age.max()) / 20.))
        early.append(np.maximum(3., np.r_[long, recent] - t))
        gates.append(1. / (1. + np.exp((state(cid, t)["soh_curr"] - 90.) / 1.3)))
    orig = _state_gp(state, eol, queries, signed=False)
    signed = _state_gp(state, eol, queries, signed=True)
    late = np.column_stack((orig, signed, signed, signed))
    gate = np.asarray(gates)[:, None]
    return np.maximum(1., (1. - gate) * np.asarray(early) + gate * late)


def predict(cache, train_ids, queries, current_charge=True):
    """Return E0, E1, E2, E3 RUL arrays aligned with the original query order.

    E0 is the historical reference under current_charge=True. E1 adds signed
    dynamics, E2 adds electrical change views and E3 changes memory weighting.
    Right-censored batteries can be forecast but have no training target here.
    """
    train_ids, queries = list(train_ids), list(queries)
    if set(train_ids).intersection(c for c, _ in queries):
        raise ValueError("Training and queried battery IDs must be disjoint")
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("Repeated training battery")
    cells = cache.cells
    state, features = _history(cache, current_charge)
    results = np.empty((len(queries), 4))
    groups = defaultdict(list)
    for i, (cid, t) in enumerate(queries):
        if t < 50:
            raise ValueError("RUL evaluation starts at cycle 50")
        groups[cells[cid]["batch"]].append(i)
    for rate, ix in groups.items():
        if rate not in ("2C", "3C"):
            raise ValueError("Rolling GP is restricted to 2C/3C")
        eol = {cid: int(cells[cid]["eol"]) for cid in train_ids
               if cells[cid]["batch"] == rate and cells[cid]["status"] == "observed"}
        results[ix] = _rolling(state, features, eol, [queries[i] for i in ix])
    if not np.isfinite(results).all():
        raise ArithmeticError("Nonfinite RUL prediction")
    return {f"E{i}": col for i, col in enumerate(results.T)}


# Independent comparator. Age-matched charge signatures estimate an initial
# lifetime. Time-shifted trajectories then estimate remaining cycles directly.
# Neither input nor calibration depends on any other model's predictions.
_PRIOR_GROUPS = (
    ("dt_cv_05_02_r", "q_cv_ratio_r"),
    ("i_cv_180_fp", "i_cv_360_60_r", "i_cv_600_d"),
    ("v_rel_fp_dm", "v_chg_fp_dm"),
    ("dt_cv_05_02_r", "q_cv_ratio_r", "v_rel_fp_dm", "v_chg_fp_dm"),
    ("i_cv_180_fp", "t_cv_05_d", "dt_cv_05_02_r", "v_rel_fp_dm"),
    ("cc_ah_r", "cv_frac_r", "cv_dt_d_re", "soh_d_re"),
    ("dq_32_34_r", "dq_33_34_r", "r4_end_r", "v_mean_r"),
)


def _signature_prior(cache, train, test, age, current_charge):
    """Estimate EOL from complementary signals at the same operating age.

    Cross-fit both the affine feature transform and the ridge fit, one battery
    at a time. A poor feature family has low influence on all query cells.
    """
    y = np.array(list(train.values()), dtype=float)
    feats = [cache.early(cid, age, current_charge) for cid in [*train, *test]]
    n = len(y)
    preds, residuals = [], []
    for group in _PRIOR_GROUPS:
        x = np.array([[row[k] for k in group] for row in feats])
        def ridge(mask, z):
            tx = x[:n][mask]
            ty = y[mask]
            m = tx.mean(0)
            s = np.maximum(tx.std(0), 1e-6)
            a = np.clip((tx - m) / s, -4., 4.)
            coef = np.linalg.solve(a.T @ a + np.eye(len(group)), a.T @ (ty - ty.mean()))
            return ty.mean() + np.clip((z - m) / s, -4., 4.) @ coef
        preds.append(ridge(slice(None), x[n:]))
        residuals.append([ridge(np.arange(n) != i, x[i]) - y[i] for i in range(n)])
    losses = np.array([nb.tail_loss(r) for r in residuals])
    weights = np.exp(-(losses - losses.min()) / max(.2 * losses.min(), 1.))
    weights /= weights.sum()
    return weights @ np.array(preds), max(5., np.sqrt(np.mean((weights @ residuals)**2)))


def _curve_signature(cell, issue, current_charge):
    """Summarize a 40-cycle trajectory from a strictly available prefix.

    Compare current levels and signed change over three time scales. Values
    use physical units and fixed noise tolerances, so test batches never
    influence each other's distances. The common discharging rate permits
    comparisons only between peers of the same protocol.
    """
    cy = cell["cycles"]
    values = []
    for lag in (0, 10, 20, 35):
        end = issue - lag
        dis = [cy.get(i, {}) for i in range(end-5, end)]
        ce = end if current_charge else end - 1
        ch = [cy.get(i, {}) for i in range(ce-4, ce+1)]
        values.append((nb._wmed(dis, "soh", np.nan), nb._wmed(ch, "cc_ah", np.nan),
                       nb._wmed(ch, "dt_cv_05_02", np.nan)))
    values = np.asarray(values)
    # Offset differences help align cells whose starting capacities differ.
    shape = values[1:] - values[0]
    return np.r_[values[0] / [.6, .025, 40.],
                 (shape / [.5, .020, 35.]).ravel()]


def _align(profiles, test):
    """Best shift within each reference battery, then robust peer pooling."""
    estimates, costs = [], []
    for ref, rul in profiles:
        sq = (test[:, None, :] - ref[None, :, :]) ** 2
        # A missing channel contributes a neutral one-scale penalty.
        d = np.where(np.isfinite(sq), np.minimum(sq, 25.), 1.).mean(axis=-1)
        ix = d.argmin(axis=1)
        estimates.append(rul[ix])
        costs.append(d[np.arange(len(ix)), ix])
    shifts, costs = np.array(estimates), np.array(costs)
    med = np.median(shifts, axis=0)
    mad = np.maximum(1.4826 * np.median(abs(shifts - med), axis=0), 4.)
    peer = 1. / ((.2 + costs) * (1. + ((shifts - med) / (2. * mad)) ** 2))
    return np.average(shifts, axis=0, weights=peer), mad


def predict_trajectory(cache, train_ids, queries, current_charge=True):
    """Direct age- and shape-aligned predictions without GP or neural tokens.

    Prototype shifts are matched independently at each issue. Early signatures
    are recomputed at most every 20 cycles while all training cells remain at
    risk. The weight of the aligned remaining life grows with observed decline
    from the highest trailing SOH median, and decreases with peer disagreement.
    """
    train_ids, queries = list(train_ids), list(queries)
    if set(train_ids).intersection(c for c, _ in queries) or len(set(train_ids)) != len(train_ids):
        raise ValueError("Expected unique training cells disjoint from queries")
    cells = cache.cells
    groups = defaultdict(list)
    for i, (c, t) in enumerate(queries):
        if t < 50 or cells[c]["batch"] not in ("2C", "3C"):
            raise ValueError("Expected 2C/3C query with issue cycle >= 50")
        groups[cells[c]["batch"]].append(i)
    result = np.empty(len(queries))
    for rate, ix in groups.items():
        train = {c: int(cells[c]["eol"]) for c in train_ids
                 if cells[c]["batch"] == rate and cells[c]["status"] == "observed"}
        if len(train) < 3 or min(train.values()) <= 50:
            raise ValueError("Need at least three same-rate training cells observed past cycle 50")
        pairs = [queries[i] for i in ix]
        latest = {}
        for c, t in pairs:
            latest[c] = max(t, latest.get(c, 0))
        priors = defaultdict(list)
        for age in range(50, min(min(train.values()), max(latest.values()) + 1, 151), 20):
            eligible = [c for c in latest if latest[c] >= age]
            estimates, scale = _signature_prior(cache, train, eligible, age, current_charge)
            for c, est in zip(eligible, estimates):
                priors[c].append((age, est, scale))

        profiles = []
        for cid, end in train.items():
            ages = np.arange(end - 1, 49, -3)
            ref = np.stack([_curve_signature(cells[cid], t, current_charge) for t in ages])
            profiles.append((ref, end - ages))
        test = np.stack([_curve_signature(cells[c], t, current_charge) for c, t in pairs])
        aligned, spread = _align(profiles, test)
        for j, (cid, t) in enumerate(pairs):
            ages, estimates, scales = map(np.array, zip(*(p for p in priors[cid] if p[0] <= t)))
            wt = np.exp2((ages - ages.max()) / 40.) / scales**2
            init = max(0., np.average(estimates, weights=wt) - t)
            prior_sd = np.average(scales, weights=wt)
            cy = cells[cid]["cycles"]
            peak = max(nb._wmed([cy.get(k, {}) for k in range(i - 5, i)], "soh")
                       for i in range(6, t+1, 5))
            now = test[j, 0] * .6
            drop = max(0., peak - now)
            # During formation or a plateau, similar SOH can correspond to
            # many remaining lives. Favor shape evidence as a decline emerges.
            confidence = drop**2 / (drop**2 + 4.)
            weight = confidence * prior_sd**2 / (prior_sd**2 + spread[j]**2)
            result[ix[j]] = (1. - weight) * init + weight * aligned[j]
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite trajectory prediction")
    return result
