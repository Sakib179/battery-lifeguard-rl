"""Early EOL estimates from charge timing and differential discharge signatures."""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import rankdata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

from .xjtu_charge_preprocessing import by_cycle, cutoff_features, read_battery


CAPACITY_GRID = np.linspace(0.07, 1.53, 161)
VOLTAGE_GRID = np.linspace(3.35, 4.04, 105)
ANCHORS = (50, 100)
RECIPES = {
    50: ("level", 21, 5, "gp"),
    100: ("both", 26, None, "ridge"),
}


def charge_signature(row):
    processed = cutoff_features(row)
    if processed is None:
        return np.full(19, np.nan)
    _, summary, quality = processed
    current = np.asarray(row["current_in_A"])
    voltage = np.asarray(row["voltage_in_V"])
    capacity = np.asarray(row["charge_capacity_in_Ah"])
    cc = np.flatnonzero(current > 1.0)
    increments = np.full(5, np.nan)
    for j, level in enumerate((3.7, 3.9, 4.0, 4.1, 4.18)):
        reached = cc[voltage[cc] >= level]
        if len(reached):
            increments[j] = capacity[reached[0]] - capacity[cc[0]]
    return np.r_[summary, increments, quality]


def discharge_signature(row):
    current = np.asarray(row["current_in_A"])
    voltage = np.asarray(row["voltage_in_V"])
    capacity = np.asarray(row["discharge_capacity_in_Ah"])
    discharge = np.flatnonzero(current < -1.5)
    if len(discharge) < 50:
        return np.full(26, np.nan)
    first, last = discharge[[0, -1]]
    loaded = voltage[discharge]
    if first == 0 or last + 1 == len(voltage) or loaded.min() > 2.55 or loaded.max() > 4.25:
        return np.full(26, np.nan)
    q, q_indices = np.unique(capacity[discharge], return_index=True)
    neg_v, v_indices = np.unique(np.maximum.accumulate(-loaded), return_index=True)
    if q[0] > CAPACITY_GRID[0] or q[-1] < CAPACITY_GRID[-1] or -neg_v[0] < VOLTAGE_GRID[-1]:
        return np.full(26, np.nan)
    if -neg_v[-1] > VOLTAGE_GRID[0]:
        return np.full(26, np.nan)

    voltage_by_q = np.interp(CAPACITY_GRID, q, loaded[q_indices])
    capacity_by_v = np.interp(-VOLTAGE_GRID, neg_v, capacity[discharge][v_indices])
    electrical_response = []
    for grid, curve, window, bands in (
        (CAPACITY_GRID, voltage_by_q, 19, ((0.22, 0.49), (0.52, 0.85), (0.91, 1.26), (1.24, 1.48))),
        (VOLTAGE_GRID, capacity_by_v, 15, ((3.43, 3.61), (3.64, 3.78), (3.81, 3.98))),
    ):
        gradient = savgol_filter(curve, window, 3, deriv=1, delta=grid[1] - grid[0])
        for low, high in bands:
            within = (grid >= low) & (grid <= high)
            values = gradient[within]
            peak = np.argmax(np.abs(values))
            electrical_response.extend([grid[within][peak], values.mean(), values[peak]])
    r_high = (voltage[first - 1] - voltage[first]) / abs(current[first])
    r_low = (voltage[last + 1] - voltage[last]) / abs(current[last])
    return np.r_[electrical_response, r_high, r_low, q[-1], np.interp((0.36, 1.44), CAPACITY_GRID, voltage_by_q)]


def feature_views(source, cells):
    """Use only the first 99 completed cycles to construct the two input prefixes."""
    charge, discharge = [], []
    for cell in cells:
        cycles = by_cycle(read_battery(source, cell))
        if any(k not in cycles for k in range(1, 100)):
            raise ValueError(f"{cell} must have all 99 completed cycles for this benchmark.")
        prefix = [cycles[k] for k in range(1, 100)]
        charge.append(np.stack([charge_signature(row) for row in prefix]))
        discharge.append(np.stack([discharge_signature(row) for row in prefix]))
    charge, discharge = np.stack(charge), np.stack(discharge)

    def summarize(values, at, mode):
        prefix = values[:, :at - 1]
        with np.errstate(invalid="ignore"):
            # Each protocol window has a common physical meaning in both cohorts.
            early = np.nanmedian(prefix[:, 2:10], axis=1)
            recent = np.nanmedian(prefix[:, -10:], axis=1)
            if mode == "level":
                return np.c_[early, recent]
            middle = np.nanmedian(prefix[:, 15:25], axis=1)
            preceding = np.nanmedian(prefix[:, -20:-10], axis=1)
            return np.c_[early, recent, middle - early, recent - early, recent - preceding]

    views = {}
    for at, (mode, channels, _, _) in RECIPES.items():
        # CV amount, CV duration, CV share and taper time at the earlier anchor.
        phase = charge[:, :, [2, 4, 9, 10, 18]] if at == 50 else charge
        views[at] = (summarize(phase, at, "level"), summarize(discharge[:, :, :channels], at, mode))
    return views


def _predict_by_rate(values, eol, rate, train, score, method, keep=None):
    estimate = np.empty(len(score))
    for group in np.unique(rate[score]):
        fitting = train[rate[train] == group]
        select = rate[score] == group
        if not len(fitting):
            raise ValueError(f"No development batteries of rate {group} were available.")
        prior = np.median(eol[fitting])
        raw_x, raw_z = values[fitting], values[score[select]]
        center = np.nanmedian(raw_x, axis=0)
        if keep is None and method == "charge":
            raw_x = np.where(np.isfinite(raw_x), raw_x, center)
        scale = np.nanstd(raw_x, axis=0)
        valid = np.isfinite(center) & (scale > 1e-7)
        if not valid.any():
            estimate[select] = prior
            continue
        x = np.nan_to_num(np.clip((raw_x[:, valid] - center[valid]) / scale[valid], -4, 4))
        z = np.nan_to_num(np.clip((raw_z[:, valid] - center[valid]) / scale[valid], -4, 4))
        y = eol[fitting] - prior
        if keep is not None:
            ranks = rankdata(x, axis=0)
            y_ranks = rankdata(y)
            ranks -= ranks.mean(axis=0)
            y_ranks -= y_ranks.mean()
            importance = abs(y_ranks @ ranks) / np.maximum(np.linalg.norm(ranks, axis=0), 1e-7)
            selected = np.argsort(-importance, kind="stable")[:keep]
            x, z = x[:, selected], z[:, selected]
        scale_by_width = np.sqrt(x.shape[1])
        regressor = (
            Ridge(alpha=0.5) if method == "ridge"
            else GaussianProcessRegressor(kernel=Matern(length_scale=1.4, nu=1.5), alpha=0.08, optimizer=None)
        )
        regressor.fit(x / scale_by_width, y)
        estimate[select] = prior + regressor.predict(z / scale_by_width)
    return estimate


def _branches(views, eol, rates, train, score):
    if np.intersect1d(train, score).size:
        raise ValueError("Training and scored batteries overlap.")
    return {
        at: np.column_stack([
            _predict_by_rate(views[at][0], eol, rates, train, score, "charge"),
            _predict_by_rate(views[at][1], eol, rates, train, score, method, keep),
        ])
        for at, (_, _, keep, method) in RECIPES.items()
    }


def _select_weights(views, eol, rates, development, seeds):
    features = {at: [] for at in ANCHORS}
    actual = []
    splits = min(4, np.unique(rates[development], return_counts=True)[1].min())
    if splits < 2:
        raise ValueError("Each charge-rate group needs at least two development batteries.")
    for seed in seeds:
        folds = StratifiedKFold(n_splits=int(splits), shuffle=True, random_state=seed)
        for inner, validation in folds.split(development, rates[development]):
            scored = development[validation]
            predicted = _branches(views, eol, rates, development[inner], scored)
            for at in ANCHORS:
                features[at].append(predicted[at])
            actual.extend(eol[scored])
    truth = np.asarray(actual)
    x50 = np.vstack(features[50])
    x100 = np.vstack(features[100])

    def objective(x, weight):
        error = np.abs(x @ weight - truth)
        return error.mean() + 0.08 * np.sort(error)[-5:].mean()

    w50 = min([(a / 4, (4 - a) / 4) for a in range(5)], key=lambda w: objective(x50, w))
    x100 = np.c_[x100, x50 @ w50]
    candidates = [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]
    w100 = min(candidates, key=lambda w: objective(x100, w))
    return {50: w50, 100: w100}


def run_diagnostic_ensemble(source, observed, test_cells, seed=42):
    observed = observed.loc[observed.event_status.eq("observed")].sort_index()
    cells = observed.index.to_numpy()
    eol = observed.observed_eol_cycle.to_numpy()
    rates = observed.charge_rate_c.to_numpy()
    development = np.flatnonzero(~np.isin(cells, test_cells))
    test = np.array([observed.index.get_loc(cell) for cell in test_cells])
    if len(development) != 18 or len(test) != 4:
        raise ValueError("Expected 18 development batteries and four held-out batteries.")
    views = feature_views(source, cells)

    def compose(train, score, weights, split):
        branches = _branches(views, eol, rates, train, score)
        early = branches[50] @ weights[50]
        updated = np.c_[branches[100], early] @ weights[100]
        return pd.concat([
            pd.DataFrame({
                "protocol": "completed_history", "model": "Charge + differential ensemble",
                "cell_id": cells[score], "charge_rate": rates[score], "cycle": at, "fold": split,
                "observed_eol_cycle": eol[score], "observed_rul_cycles": eol[score] - at,
                "predicted_rul_cycles": np.maximum(estimate - at, 0),
                "charge_estimated_eol": branches[at][:, 0],
                "differential_estimated_eol": branches[at][:, 1],
            }) for at, estimate in zip(ANCHORS, (early, updated), strict=True)
        ], ignore_index=True)

    seeds = (seed, seed + 35, seed + 1984)
    validation = []
    fold_splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    for fold, (inner, score) in enumerate(fold_splitter.split(development, rates[development]), 1):
        tr = development[inner]
        validation.append(compose(tr, development[score], _select_weights(views, eol, rates, tr, seeds), fold))
    weights = _select_weights(views, eol, rates, development, seeds)
    heldout = compose(development, test, weights, "fixed_test")
    if len(heldout) != 8 or not np.isfinite(heldout.predicted_rul_cycles).all():
        raise ValueError("All eight fixed-test predictions are required.")
    return pd.concat(validation, ignore_index=True), heldout, weights
