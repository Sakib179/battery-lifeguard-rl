"""Cycle summaries and causal XJTU windows for Notebook 27.

Only build() reads full battery traces. The compact dictionaries retain Notebook 26
fields verbatim for the baseline. New sequence channels use separate trace
segments, without replacing an absent crossing by the last measured value.
"""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import median

import numpy as np

if __package__:
    from . import xjtu_rul_prognostics as nb26
else:
    import xjtu_rul_prognostics as nb26


CHANNELS = (
    "soh", "soh_med3", "d_soh", "d2_soh_med3",
    "cc_ah", "cc_dt", "vc_q07", "dt_40_41", "dq_40_41", "cv_frac",
    "dt_cv_05_02", "i_cv_60", "dt_dis_38_37", "dq_dis_34_32_delta",
    "ir_s", "relax_60",
)
CONTEXT = (
    "cycle", "rate", "slope10", "slope20", "slope40", "rise",
    "taper_delta", "discharge_time_delta",
)
NAN = float("nan")
_TRACE = ("time_in_s", "current_in_A", "voltage_in_V",
          "charge_capacity_in_Ah", "discharge_capacity_in_Ah")


def _cross(x, y, threshold, rising=True):
    """Interpolate y at the first physical crossing of threshold by x."""
    idx = np.flatnonzero(x >= threshold if rising else x <= threshold)
    if not idx.size:
        return NAN
    j = int(idx[0])
    if not j:
        return float(y[0]) if x[0] == threshold else NAN
    a = (threshold - x[j-1]) / (x[j] - x[j-1])
    return float(y[j-1] + a * (y[j] - y[j-1]))


def _charge(time, current, voltage, capacity):
    """Read a single initial charging segment. Ignore everything after it."""
    invalid = (NAN,) * 8
    starts = np.flatnonzero(current > 1.0)
    if not starts.size:
        return invalid
    start = int(starts[0])
    ends = np.flatnonzero(current[start:] <= 0.1)
    stop = start + int(ends[0]) if ends.size else len(current)
    if stop - start < 15:
        return invalid
    t, i, v, q = (a[start:stop] for a in (time, current, voltage, capacity))
    q = q - q[0]
    if (q[-1] < 0.8 or np.any(np.diff(t) <= 0) or
            not np.isfinite([t, i, v, q]).all() or v.max() > 4.3):
        return invalid
    cv = (v >= 4.18) & (i <= 0.95 * np.median(i[:10]))
    switch = np.flatnonzero(np.convolve(cv, np.ones(5, dtype=int), "valid") == 5)
    if not switch.size or switch[0] < 2:
        return invalid
    j = int(switch[0])
    cc = slice(0, j + 1)
    t05 = _cross(i[j:], t[j:], 0.5, False)
    t02 = _cross(i[j:], t[j:], 0.2, False)
    return (
        float(q[j]), float(t[j] - t[0]), _cross(q[cc], v[cc], 0.7),
        _cross(v[cc], t[cc], 4.1) - _cross(v[cc], t[cc], 4.0),
        _cross(v[cc], q[cc], 4.1) - _cross(v[cc], q[cc], 4.0),
        float(1 - q[j] / q[-1]), t02 - t05, _cross(t[j:], i[j:], t[j] + 60),
    )


def _discharge(t, i, v, qd):
    idx = np.flatnonzero(i < -0.2)
    if idx.size < 20:
        return (NAN,) * 4
    first, last = int(idx[0]), int(idx[-1])
    s = slice(first, last + 1)
    if (np.any(np.diff(t[s]) <= 0) or not np.isfinite([t[s], v[s], qd[s]]).all()
            or v[s].max() > 4.3):
        return (NAN,) * 4
    dt = _cross(v[s], t[s], 3.7, False) - _cross(v[s], t[s], 3.8, False)
    dq = _cross(v[s], qd[s], 3.2, False) - _cross(v[s], qd[s], 3.4, False)
    resistance = (v[first-1] - v[first]) / abs(i[first]) if first else NAN
    if not 0 <= resistance <= 0.5:
        resistance = NAN
    rest = slice(last + 1, None)
    relax = NAN
    if np.all(np.abs(i[rest]) <= 0.05) and np.all(np.diff(t[rest]) > 0):
        relax = _cross(t[rest], v[rest], t[last] + 60) - v[last]
    return dt, dq, float(resistance), float(relax)


def _summarize(raw, batch):
    if not np.isclose(raw["nominal_capacity_in_Ah"], 2.0):
        raise ValueError("Expected the 2.0 Ah fixed-protocol XJTU cohort.")
    cycles, soh = {}, {}
    for cycle in sorted(raw["cycle_data"], key=lambda r: int(r["cycle_number"])):
        rec = nb26.extract_cycle_record(cycle, batch)
        if rec is None:
            continue
        c = rec["cycle"]
        if c < 1 or c in cycles:
            raise ValueError(f"Missing or duplicate cycle number {c}")
        t, i, v, qc, qd = (np.asarray(cycle[k], dtype=float) for k in _TRACE)
        if not (t.shape == i.shape == v.shape == qc.shape == qd.shape):
            raise ValueError(f"Misaligned trace at cycle {c}")
        rec["charge27"] = _charge(t, i, v, qc)
        rec["discharge27"] = _discharge(t, i, v, qd)
        if rec["has_dis"] and rec["is_ref"] and rec["qd_max"] >= 0.8:
            soh[c] = rec["soh"]
        cycles[c] = rec
    return cycles, soh


def build(root: Path):
    """Stream the 23 fixed-rate cells one by one and validate every EOL label."""
    root = Path(root)
    path = root / "reports/lifeguard_rul_charge_features_results/eol_audit.csv"
    with path.open(encoding="utf-8", newline="") as f:
        audit = list(csv.DictReader(f))
    cells = {}
    for row in audit:
        cid = row["cell_id"]
        batch = cid.split("_")[1]
        if batch not in {"2C", "3C"} or cid in cells:
            raise ValueError(f"Unexpected cell {cid}")
        cycles, soh = _summarize(nb26.load_raw_cell(cid, root), batch)
        event = next((n for n, s in soh.items() if s <= 80.0 + 1e-6), None)
        status = "observed" if event is not None else "right_censored"
        if (event != (int(row["observed_eol_cycle"]) if row["observed_eol_cycle"] else None)
                or status != row["event_status"]
                or max(cycles) != int(row["last_observed_cycle"])):
            raise ValueError(f"Raw data disagree with the frozen EOL audit for {cid}")
        cells[cid] = dict(cell_id=cid, batch=batch, spec=nb26.COHORT_SPECS[batch],
                          eol=event, pub_eol=int(row["published_eol_cycle"]),
                          status=status, last_obs=max(cycles), cycles=cycles, soh_series=soh)
    if len(cells) != 23 or sum(c["eol"] is not None for c in cells.values()) != 22:
        raise ValueError("Expected 23 batteries including one censored observation.")
    return cells


def _center(values):
    valid = [v for v in values if np.isfinite(v)]
    return median(valid) if valid else NAN


def _slope(values):
    """Signed least-squares slope in pp/cycle after local median filtering."""
    valid = np.isfinite(values)
    if valid.sum() < len(values) / 2:
        return NAN
    x = np.flatnonzero(valid).astype(float)
    x -= x.mean()
    return (x @ values[valid]) / (x @ x)


def _anomalies(ch):
    """Detect concurrent outliers in CC amount, CC time and current taper time."""
    valid = np.isfinite(ch).all(axis=1)
    history = np.where(valid[:, None], ch, np.nan)
    # 20 earlier charges, excluding the observation being assessed.
    prior = np.lib.stride_tricks.sliding_window_view(
        np.pad(history[:-1], ((20, 0), (0, 0)), constant_values=np.nan),
        20, axis=0,
    )
    ready = valid & (np.isfinite(prior[:, 0, :]).sum(axis=1) >= 5)
    flagged = np.zeros(len(ch), dtype=bool)
    if ready.any():
        subset = prior[ready]
        center = np.nanmedian(subset, axis=2)
        mad = np.nanmedian(np.abs(subset - center[:, :, None]), axis=2)
        limit = np.maximum([0.08, 120, 120], 6 * 1.4826 * mad)
        flagged[ready] = (np.abs(ch[ready] - center) > limit).sum(axis=1) >= 2
    return flagged


def window(cell, t, current_charge=True):
    """Return raw 40x32 sequence and eight context features, with no label access.

    Sequence rows pair discharge j with charge j+1 for current-charge prediction,
    and charge j for completed history. The final discharge is always t-1.
    Missing channels have NaN and a zero validity bit. All imputation and
    population scaling belong to the training fold.
    """
    if int(t) != t or t < 50:
        raise ValueError("Notebook 27 starts at operating cycle 50.")
    t = int(t)
    data = cell["cycles"]
    horizon = range(t - 40, t)
    offset = int(bool(current_charge))

    def charge(j):
        return data.get(j, {}).get("charge27", (NAN,) * 8)

    def discharge(j):
        return data.get(j, {}).get("discharge27", (NAN,) * 4)

    def health(j):
        return data.get(j, {}).get("soh", NAN)

    # Four extra past cycles allow each token its own two differences of
    # completed three-cycle medians without centered or future data.
    h = np.array([health(j) for j in range(t - 44, t)], dtype=float)
    sm = np.median(np.lib.stride_tricks.sliding_window_view(h, 3), axis=1)
    ch = np.array([charge(j + offset) for j in horizon], dtype=float)
    dis = np.array([discharge(j) for j in horizon], dtype=float)
    dq_ref = _center(discharge(k)[1] for k in range(5, 16))
    dis[:, 1] -= dq_ref
    seq = np.column_stack((h[4:], sm[2:], np.diff(h)[-40:], np.diff(sm, 2), ch, dis))

    # Suppress isolated malformed charge traces via a past-only median/MAD
    # check. Keep SOH labels, discharge features and every checkpoint.
    seq[_anomalies(ch[:, [0, 1, 6]]), 4:12] = NAN

    context = np.array([
        t, nb26.COHORT_SPECS[cell["batch"]]["charge_rate"],
        *(_slope(sm[-k:]) for k in (10, 20, 40)),
        _center(health(j) for j in range(45, 50)) - _center(health(j) for j in range(1, 6)),
        _center(seq[-10:, 10]) - _center(charge(j)[6] for j in range(5, 16)),
        _center(dis[-10:, 0]) - _center(discharge(j)[0] for j in range(5, 16)),
    ], dtype=float)
    return np.column_stack((seq, np.isfinite(seq))), context


def verify(cells):
    """Check temporal isolation against truncated dictionaries with no metadata."""
    count = 0
    for cell in cells.values():
        cycles = cell["cycles"]
        for t in range(50, max(cycles) + 1, 10):
            for cc in (False, True):
                original = window(cell, t, cc)
                prefix = {j: row for j, row in cycles.items() if j < t}
                if cc and t in cycles:
                    prefix[t] = {"charge27": cycles[t]["charge27"]}
                clipped = window({"batch": cell["batch"], "cycles": prefix}, t, cc)
                if any(not np.array_equal(a, b, equal_nan=True) for a, b in zip(original, clipped)):
                    raise AssertionError(f"Temporal leakage at {cell['cell_id']} {t=} {cc=}")
                x, z = original
                if (x.shape != (40, 32) or z.shape != (8,)
                        or not np.array_equal(x[:, 16:], np.isfinite(x[:, :16]))):
                    raise AssertionError("Incorrect sequence shape or validity mask.")
                count += 1
    if not count:
        raise ValueError("Empty causality check.")
    return count
