"""Raw XJTU readers and causal charge-trace preprocessing."""

import pickle
from pathlib import Path
from zipfile import ZipFile

import numpy as np


NOMINAL_AH = 2.0
PHASE_POINTS = 64
TRACE_FLOORS = np.array([0.08, 120.0, 120.0])
TRACE_KEYS = ("time_in_s", "voltage_in_V", "current_in_A",
              "charge_capacity_in_Ah", "discharge_capacity_in_Ah")


def read_battery(source, cell_id):
    name = f"{cell_id}.pkl"
    if source.is_dir():
        with (source / name).open("rb") as stream:
            return pickle.load(stream)
    with ZipFile(source) as archive, archive.open(zip_member(archive, name)) as stream:
        return pickle.load(stream)


def by_cycle(record):
    if not np.isclose(record["nominal_capacity_in_Ah"], NOMINAL_AH):
        raise ValueError("Unexpected XJTU nominal capacity.")
    cycles = {int(row["cycle_number"]): row for row in record["cycle_data"]}
    if len(cycles) != len(record["cycle_data"]):
        raise ValueError("Duplicate raw cycle number.")
    return cycles


def discharge_soh(cycle):
    capacity = np.asarray(cycle["discharge_capacity_in_Ah"], dtype=float)
    return 100 * np.max(capacity) / NOMINAL_AH if capacity.size else np.nan


def cutoff_features(cycle):
    time, voltage, current = (np.asarray(cycle[key], dtype=float) for key in TRACE_KEYS[:3])
    if time.size < 3 or not (time.shape == voltage.shape == current.shape):
        return None
    starts = np.flatnonzero(current > 1.0)
    if not starts.size:
        return None
    start = starts[0]
    taper = np.flatnonzero(
        (voltage[start:] >= 4.15) & (current[start:] > 0) & (current[start:] <= 0.2)
    )
    if not taper.size:
        return None
    end = start + taper[0]
    elapsed = time[start:end + 1] - time[start]
    voltage, current = voltage[start:end + 1], current[start:end + 1]
    if (len(elapsed) < 10 or np.any(current < -0.1) or np.any(np.diff(elapsed) <= 0)
            or not np.isfinite(np.stack([elapsed, voltage, current])).all()):
        return None

    cc_current = np.median(current[:10])
    near_cv = (voltage >= 4.18) & (current > 0) & (current <= 0.95 * cc_current)
    sustained = np.convolve(near_cv.astype(int), np.ones(5, dtype=int), mode="valid") == 5
    candidates = np.flatnonzero(sustained)
    if not candidates.size or candidates[0] < 2:
        return None
    switch = candidates[0]
    positive = current.clip(min=0)
    ah = np.r_[0.0, np.cumsum(np.diff(elapsed) * (positive[1:] + positive[:-1]) / 7200)]
    cc_ah, cv_ah = ah[switch], ah[-1] - ah[switch]
    cc_duration, cv_duration = elapsed[switch], elapsed[-1] - elapsed[switch]

    def resample(start, finish, *channels):
        part = slice(start, finish + 1)
        grid = np.linspace(elapsed[start], elapsed[finish], PHASE_POINTS)
        return np.stack([np.interp(grid, elapsed[part], channel[part]) for channel in channels])

    cc = resample(0, switch, voltage, ah / NOMINAL_AH, elapsed / 3600)
    cv = resample(switch, len(elapsed) - 1, current / NOMINAL_AH,
                  (ah - cc_ah) / NOMINAL_AH, (elapsed - cc_duration) / 3600)
    crossing_ah = []
    for level in (3.8, 4.0, 4.1):
        indices = np.flatnonzero(voltage[:switch + 1] >= level)
        crossing_ah.append(ah[indices[0]] if indices.size else cc_ah)
    taper_start = np.flatnonzero((voltage >= 4.15) & (current > 0) & (current <= 0.5))
    taper_duration = elapsed[-1] - elapsed[taper_start[0]] if taper_start.size else 0
    features = np.array([
        voltage[0], cc_ah / NOMINAL_AH, cv_ah / NOMINAL_AH,
        np.log1p(cc_duration), np.log1p(cv_duration), cc_current / NOMINAL_AH,
        crossing_ah[0] / NOMINAL_AH,
        (crossing_ah[1] - crossing_ah[0]) / NOMINAL_AH,
        (crossing_ah[2] - crossing_ah[1]) / NOMINAL_AH,
        cv_ah / max(ah[-1], 1e-6),
        np.log1p(taper_duration),
    ], dtype=np.float32)
    quality = np.array([ah[-1], elapsed[-1], taper_duration])
    return np.stack([cc, cv]).astype(np.float32), features, quality


def zip_member(archive, filename):
    names = [name for name in archive.namelist() if Path(name).name == filename]
    if len(names) != 1:
        raise ValueError(f"Expected one {filename} in {archive.filename}, found {len(names)}.")
    return names[0]


def unusual_charge(quality, previous_quality):
    if len(previous_quality) < 5:
        return False
    history = np.stack(previous_quality)
    center = np.median(history, axis=0)
    mad = np.median(np.abs(history - center), axis=0)
    return bool(np.any(np.abs(quality - center) > np.maximum(TRACE_FLOORS, 6 * 1.4826 * mad)))
