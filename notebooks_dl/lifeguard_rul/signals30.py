"""Sensor prefixes for Notebook 30. No discharge-capacity channel in model inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from .xjtu_charge_preprocessing import by_cycle, read_battery, discharge_soh

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "reports/lifeguard_xjtu_soh_v4_results"
LEVELS = np.arange(400, 279, -2)
FS = 100 / (2.0 * 3600)


def integrated(t, i):
    return np.r_[0., np.cumsum(np.diff(t) * (i[:-1]+i[1:]) * (.5*FS))]


def charging(t, v, i, q):
    """Input ends in the rest period immediately after the charge."""
    idx = np.flatnonzero(i > .05)
    a, b = idx[0], idx[-1]+1
    x = t[a:b]-t[a]
    u, j = v[a:b], i[a:b]
    cc = np.flatnonzero((u > 4.18) & (j <= .95*np.median(j[:10])))[0]
    cap = integrated(x,j)
    f = dict(qc=50*q[a:b].max(), qi=cap[-1], v0=u[0], v_end=u[-1], tcc=x[cc], tcv=x[-1]-x[cc],
             dur=x[-1], qcc=cap[cc], qcv=cap[-1]-cap[cc])
    for prefix, grid, xx, yy in (
        ("v", (1,5,30,60,120,300), x, u),
        ("i", (30,60,120,240,360,600), x[cc:]-x[cc], j[cc:]),
        ("rest", (1,30,120,299), t[b:]-t[b-1], v[b:]),
        ("q", range(370,420,5), np.maximum.accumulate(u)*100, cap)):
        f.update(zip([f"{prefix}{k}" for k in grid],np.interp(grid,xx,yy)))
    return f


def stream(t, v, i):
    """First downcrossings and first independent sensor alarm under a steady discharge."""
    t = t - t[0]
    dt = np.diff(t)
    active = (i[:-1] < -1.) & (i[1:] < -1.)
    jump = active & (np.abs(np.diff(i)) < .05) & (dt > 0) & (dt < 2.) & (np.diff(v) > .1)
    alarms = np.flatnonzero(jump) + 1
    cutoff = int(alarms[0]) if alarms.size else len(t)
    out = dict(alarm_s=np.nan, alarm_pp=np.nan, jump_v=np.nan)
    if alarms.size:
        out.update(alarm_s=t[cutoff], alarm_pp=integrated(t[:cutoff+1], -i[:cutoff+1])[-1],
                   jump_v=v[cutoff]-v[cutoff-1])
    # Interpolate strictly between the first sample under each threshold and its predecessor.
    capacity = integrated(t[:cutoff], -i[:cutoff])
    idx = np.searchsorted(-np.minimum.accumulate(v[:cutoff]), -LEVELS/100)
    ok = (idx > 0) & (idx < cutoff)
    a = idx[ok]
    w = (v[a-1] - LEVELS[ok]/100) / (v[a-1]-v[a])
    out.update(zip(["dc%d" % level for level in LEVELS[ok]],
                   capacity[a-1] + w*(capacity[a]-capacity[a-1])))
    out.update(zip(["ds%d" % level for level in LEVELS[ok]], t[a]))
    return out


def build():
    d = pd.read_csv(V4/"soh_predictions.csv")
    if (len(d) != 6937 or d.cell_id.nunique() != 23 or d.fold.nunique() != 5 or
            d.groupby("cell_id").fold.nunique().ne(1).any() or d.duplicated(["cell_id", "cycle"]).any()):
        raise ValueError("Expected the original five whole-cell folds and all 6,937 labels")
    source = ROOT/"Dataset/XJTU"
    if not source.exists():
        source = source.with_suffix(".zip")
    out = []
    for cell, part in d.groupby("cell_id", sort=False):
        raw = by_cycle(read_battery(source,cell))
        for idx, r in part.iterrows():
            z = raw[r.cycle]
            t, v, i, q = (np.asarray(z[k],float) for k in
                           ("time_in_s","voltage_in_V","current_in_A","charge_capacity_in_Ah"))
            start = np.flatnonzero(i < -1.)[0]
            f = charging(t[:start],v[:start],i[:start],q[:start])
            # Check that the cached taper feature is also reproducible before load.
            taper = np.flatnonzero((i[:start] > 0) & (i[:start] <= .2) & (v[:start] >= 4.15))[0]+1
            if not np.isclose(integrated(t[:taper],i[:taper])[-1], r.charge_anchor_pp, atol=.0001, rtol=0):
                raise ValueError(f"Charge anchor mismatch at {cell} cycle {r.cycle}")
            dt, dv, di = t[start:], v[start:], i[start:]
            full = stream(dt, dv, di)
            # Recompute every partial estimate with its entire suffix removed.
            # The recorded capacity channel is used solely in the label audit.
            seconds = full.get("ds280", full["alarm_s"])
            if not np.isfinite(seconds):
                raise ValueError(f"No crossing or alarm at {cell} cycle {r.cycle}")
            stop = np.searchsorted(dt-dt[0], seconds) + 1
            clipped = stream(dt[:stop], dv[:stop], di[:stop])
            if (not np.isclose(discharge_soh(z), r.observed_soh_pct, rtol=0, atol=1.e-7)
                    or stop >= len(dt) or not np.any(di[stop:] < -1)
                    or any(not np.isclose(value, full[k], equal_nan=True)
                           for k, value in clipped.items() if k in ("alarm_s", "alarm_pp", "dc280"))):
                raise ValueError(f"Invalid prefix or label at {cell} cycle {r.cycle}")
            f.update(clipped)
            f["idx"] = idx
            out.append(f)
        del raw
    return d.join(pd.DataFrame(out).set_index("idx"))
