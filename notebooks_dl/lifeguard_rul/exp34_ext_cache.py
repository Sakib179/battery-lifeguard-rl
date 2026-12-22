"""One-time feature extraction and caching for external transfer cohorts.

Extracts:
1. Exact data31 features (benchmark 85 cells) for NB33 reproduction.
2. Exact sensors33 features (benchmark 85 cells + 145 auxiliary non-benchmark cells).
3. Rich cycle-level physics vectors (discharge/charge capacity-voltage curves,
   energy, timing, resistance proxies, CV taper, ICA peaks, temperature) so
   attention models can compute ΔQ(V), dQ/dV, and hysteresis strictly causally.

Outputs:
  reports/lifeguard_goal_attention_rul/external/cache_features.pkl
  reports/lifeguard_goal_attention_rul/external/nb33_baseline_predictions.csv
  reports/lifeguard_goal_attention_rul/external/nb33_baseline_metrics.csv
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "notebooks_dl") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks_dl"))

from lifeguard_rul import benchmark33, data31, sensors33

OUT_DIR = ROOT / "reports/lifeguard_goal_attention_rul/external"
CACHE_PATH = OUT_DIR / "cache_features.pkl"
MANIFEST_PATH = ROOT / "reports/lifeguard_rul_transfer_results/manifest.csv"

DIS_V_GRID = np.linspace(2.6, 4.1, 31)   # 0.05 V steps
CHG_V_GRID = np.linspace(3.1, 4.2, 23)   # 0.05 V steps
SOC_GRID = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])


def _rich_cycle(c: dict, nominal: float) -> dict:
    t, v, i, q, d = (
        np.asarray(c[k], dtype=float)
        for k in (
            "time_in_s",
            "voltage_in_V",
            "current_in_A",
            "charge_capacity_in_Ah",
            "discharge_capacity_in_Ah",
        )
    )
    a = np.flatnonzero(i > 0.02 * nominal)
    b = np.flatnonzero(i < -0.1 * nominal)
    if not (len(a) and len(b)):
        raise ValueError("Incomplete cycle")

    chg_t, chg_v, chg_i, chg_q = t[a], v[a], i[a] / nominal, q[a] / nominal * 100.0
    dis_t, dis_v, dis_i, dis_q = t[b], v[b], -i[b] / nominal, d[b] / nominal * 100.0
    soh = float(dis_q.max())
    qchg = float(chg_q.max())

    # CC/CV transition
    cutoff = float(chg_v.max())
    med_i0 = float(np.median(chg_i[: max(1, min(10, len(chg_i)))]))
    tr = np.flatnonzero((chg_v >= cutoff - 0.02) & (chg_i <= 0.95 * med_i0))
    cv_idx = int(tr[0]) if len(tr) else len(a) - 1

    t_cc = float(chg_t[cv_idx] - chg_t[0])
    t_cv = float(chg_t[-1] - chg_t[cv_idx])
    t_chg = float(chg_t[-1] - chg_t[0])
    t_dis = float(dis_t[-1] - dis_t[0])
    q_cc = float(chg_q[cv_idx])
    q_cv = float(qchg - q_cc)

    # Energy & efficiency (normalized per nominal Ah -> Wh/Ah = effective avg V)
    e_chg = float(np.trapezoid(chg_v, x=chg_q) / 100.0) if len(chg_q) > 1 else np.nan
    e_dis = float(np.trapezoid(dis_v, x=dis_q) / 100.0) if len(dis_q) > 1 else np.nan
    v_avg_chg = e_chg / (qchg / 100.0) if qchg > 1e-6 else np.nan
    v_avg_dis = e_dis / (soh / 100.0) if soh > 1e-6 else np.nan
    e_eff = e_dis / e_chg if e_chg > 1e-6 else np.nan
    c_eff = soh / qchg if qchg > 1e-6 else np.nan

    # Resistance / IR proxies (normalized by C-rate so scale-invariant across capacities)
    v_pre_dis = float(v[b[0] - 1]) if b[0] > 0 else float(chg_v[-1])
    i_dis0 = max(float(dis_i[0]), 0.05)
    ir_dis0 = (v_pre_dis - float(dis_v[0])) / i_dis0
    v_end_dis = float(dis_v[-1])
    v_after_dis = float(v[min(len(v) - 1, b[-1] + 5)]) if b[-1] + 1 < len(v) else v_end_dis
    ir_dis_end = (v_after_dis - v_end_dis) / max(float(dis_i[-1]), 0.05)
    v_pre_chg = float(v[a[0] - 1]) if a[0] > 0 else float(chg_v[0])
    ir_chg0 = (float(chg_v[0]) - v_pre_chg) / max(float(chg_i[0]), 0.05)

    # Monotonic curve interpolations
    dis_v_mono = np.minimum.accumulate(dis_v)
    chg_v_mono = np.maximum.accumulate(chg_v)
    dis_q_mono = np.maximum.accumulate(dis_q)
    chg_q_mono = np.maximum.accumulate(chg_q)

    # Capacity as function of voltage (for Severson ΔQ(V) & dQ/dV)
    qd_v = np.interp(-DIS_V_GRID, -dis_v_mono, dis_q_mono, left=0.0, right=soh)
    # Wait: DIS_V_GRID ascending; -DIS_V_GRID descending; np.interp needs xp ascending!
    qd_v = np.interp(DIS_V_GRID, dis_v_mono[::-1], dis_q_mono[::-1], left=soh, right=0.0)
    qc_v = np.interp(CHG_V_GRID, chg_v_mono, chg_q_mono, left=0.0, right=qchg)

    # Voltage as function of normalized SOC
    vd_soc = np.interp(soh * SOC_GRID, dis_q_mono, dis_v_mono)
    vc_soc = np.interp(qchg * SOC_GRID, chg_q_mono, chg_v_mono)

    # Incremental capacity dQ/dV (smoothed finite difference)
    dq_dis = np.gradient(qd_v, DIS_V_GRID)  # negative or zero
    dq_chg = np.gradient(qc_v, CHG_V_GRID)  # positive or zero
    # Peak in discharge (magnitude) and charge
    idx_pk_d = int(np.argmin(dq_dis))
    idx_pk_c = int(np.argmax(dq_chg))
    ica_d_peak = float(-dq_dis[idx_pk_d])
    ica_d_v = float(DIS_V_GRID[idx_pk_d])
    ica_c_peak = float(dq_chg[idx_pk_c])
    ica_c_v = float(CHG_V_GRID[idx_pk_c])

    # Mid-window discharge slope dV/dQ (ohmic/kinetics proxy)
    dv_mid = float((vd_soc[2] - vd_soc[8]) / 0.6)  # V from 20% to 80%

    # CC-stage charge duration normalized by charge current
    cc_rate_med = float(np.median(chg_i[: max(1, cv_idx)]))
    cv_i_end = float(chg_i[-1])
    taper_ratio = float(t_cv / max(t_chg, 1.0))

    # Temperature features
    temp_vals = c.get("temperature_in_C")
    if temp_vals is not None and len(temp_vals) == len(t) and np.isfinite(temp_vals[0]):
        temp = np.asarray(temp_vals, dtype=float)
        t_amb = float(temp[a[0]])
        t_chg_max = float(np.nanmax(temp[a]) - t_amb)
        t_dis_max = float(np.nanmax(temp[b]) - float(temp[b[0]]))
        t_chg_mean = float(np.nanmean(temp[a]) - t_amb)
        t_dis_mean = float(np.nanmean(temp[b]) - t_amb)
    else:
        t_amb = t_chg_max = t_dis_max = t_chg_mean = t_dis_mean = np.nan

    rec = {
        "raw_cycle": int(c["cycle_number"]),
        "soh": soh,
        "qchg": qchg,
        "q_cc": q_cc,
        "q_cv": q_cv,
        "t_cc": t_cc,
        "t_cv": t_cv,
        "t_chg": t_chg,
        "t_dis": t_dis,
        "taper_ratio": taper_ratio,
        "c_rate": float(chg_i.max()),
        "cc_rate": cc_rate_med,
        "cv_i_end": cv_i_end,
        "d_rate": float(dis_i.max()),
        "floor": float(dis_v.min()),
        "ceiling": cutoff,
        "e_chg": e_chg,
        "e_dis": e_dis,
        "v_avg_chg": v_avg_chg,
        "v_avg_dis": v_avg_dis,
        "e_eff": e_eff,
        "c_eff": c_eff,
        "ir_dis0": ir_dis0,
        "ir_dis_end": ir_dis_end,
        "ir_chg0": ir_chg0,
        "dv_mid": dv_mid,
        "ica_d_peak": ica_d_peak,
        "ica_d_v": ica_d_v,
        "ica_c_peak": ica_c_peak,
        "ica_c_v": ica_c_v,
        "t_amb": t_amb,
        "t_chg_max": t_chg_max,
        "t_dis_max": t_dis_max,
        "t_chg_mean": t_chg_mean,
        "t_dis_mean": t_dis_mean,
        "qd_v": qd_v.astype(np.float32),
        "qc_v": qc_v.astype(np.float32),
        "vd_soc": vd_soc.astype(np.float32),
        "vc_soc": vc_soc.astype(np.float32),
    }
    return rec


def extract_rich_cell(raw: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray], float | None]:
    nominal = float(raw["nominal_capacity_in_Ah"])
    rows = []
    qd_list, qc_list, vd_list, vc_list = [], [], [], []
    eol = None
    for c in raw["cycle_data"]:
        rec = _rich_cycle(c, nominal)
        qd_list.append(rec.pop("qd_v"))
        qc_list.append(rec.pop("qc_v"))
        vd_list.append(rec.pop("vd_soc"))
        vc_list.append(rec.pop("vc_soc"))
        rows.append(rec)
        if rec["soh"] <= 80.000001:
            eol = int(rec["raw_cycle"])
            break
    df = pd.DataFrame(rows)
    curves = {
        "qd_v": np.stack(qd_list),
        "qc_v": np.stack(qc_list),
        "vd_soc": np.stack(vd_list),
        "vc_soc": np.stack(vc_list),
        "raw_cycle": df["raw_cycle"].to_numpy(dtype=np.int32),
    }
    return df, curves, eol


def build_cache() -> dict:
    t0 = time.time()
    manifest = pd.read_csv(MANIFEST_PATH)
    man_idx = manifest.set_index("cell_id")

    features_list = []
    sensors_list = []
    rich_cells = {}
    curves_cells = {}

    aux_sensors_list = []
    aux_rich_cells = {}
    aux_curves_cells = {}
    aux_meta = []

    for group in ("SDU", "Tongji", "HNEI"):
        zip_path = data31.DATA / f"{group}.zip"
        tg = time.time()
        n_bench = 0
        n_aux = 0
        with ZipFile(zip_path) as z:
            for path in sorted(z.namelist()):
                if not path.endswith(".pkl"):
                    continue
                cid = Path(path).stem
                in_bench = cid in man_idx.index
                if not in_bench and group == "HNEI":
                    continue
                raw = pickle.loads(z.read(path))
                try:
                    sens = sensors33.extract(raw)
                    rich, curves, eol = extract_rich_cell(raw)
                    if in_bench:
                        ds = str(man_idx.at[cid, "dataset"])
                        feat = data31.extract(raw, ds, cid)
                        assert len(feat) == int(man_idx.at[cid, "rows"]), (cid, len(feat))
                        assert len(sens) == int(man_idx.at[cid, "rows"]), (cid, len(sens))
                        assert len(rich) == int(man_idx.at[cid, "rows"]), (cid, len(rich))
                        np.testing.assert_array_equal(feat.raw_cycle, sens.raw_cycle)
                        np.testing.assert_array_equal(feat.raw_cycle, rich.raw_cycle)
                        features_list.append(feat)
                        sensors_list.append(sens.assign(cell_id=cid, dataset=ds))
                        rich_cells[cid] = rich.assign(cell_id=cid, dataset=ds)
                        curves_cells[cid] = curves
                        n_bench += 1
                    else:
                        if len(sens) < 15:
                            continue
                        if group == "SDU":
                            early = sens.head(5).median(numeric_only=True)
                            ds = f"SDU_{early.c_rate:.1f}_{early.d_rate:.1f}_{early.floor:.1f}_{early.ceiling:.1f}"
                        else:
                            ds = cid.split("--")[0]
                        aux_sensors_list.append(sens.assign(cell_id=cid, dataset=ds))
                        aux_rich_cells[cid] = rich.assign(cell_id=cid, dataset=ds)
                        aux_curves_cells[cid] = curves
                        aux_meta.append(
                            dict(
                                source=group,
                                dataset=ds,
                                cell_id=cid,
                                rows=len(sens),
                                start=int(sens.raw_cycle.iloc[0]),
                                last=int(sens.raw_cycle.iloc[-1]),
                                eol=eol if eol is not None else np.nan,
                                nominal=float(raw["nominal_capacity_in_Ah"]),
                                c_rate=float(sens.c_rate.median()),
                                d_rate=float(sens.d_rate.median()),
                                floor=float(sens.floor.median()),
                                ceiling=float(sens.ceiling.median()),
                                ambient=float(sens.ambient.median()) if "ambient" in sens else np.nan,
                            )
                        )
                        n_aux += 1
                except Exception as exc:
                    print(f"[WARN] skipped {group}/{cid}: {exc}")
                finally:
                    del raw
        print(f"Processed {group}.zip: bench={n_bench}, aux={n_aux} in {time.time()-tg:.1f}s")

    features = pd.concat(features_list, ignore_index=True)
    sensors = pd.concat(sensors_list, ignore_index=True)
    aux_sensors = pd.concat(aux_sensors_list, ignore_index=True) if aux_sensors_list else pd.DataFrame()
    aux_manifest = pd.DataFrame(aux_meta)

    cache = dict(
        manifest=manifest,
        features=features,
        sensors=sensors,
        rich_cells=rich_cells,
        curves_cells=curves_cells,
        aux_manifest=aux_manifest,
        aux_sensors=aux_sensors,
        aux_rich_cells=aux_rich_cells,
        aux_curves_cells=aux_curves_cells,
        dis_v_grid=DIS_V_GRID,
        chg_v_grid=CHG_V_GRID,
        soc_grid=SOC_GRID,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = CACHE_PATH.stat().st_size / 1e6
    print(f"Saved cache to {CACHE_PATH} ({size_mb:.1f} MB) in {time.time()-t0:.1f}s total")
    print(f"Aux manifest: {len(aux_manifest)} cells, {aux_manifest.eol.notna().sum()} with EOL, {aux_manifest.dataset.nunique()} groups")
    return cache


def eval_nb33(cache: dict) -> None:
    manifest = cache["manifest"]
    h, aux = benchmark33.inputs(manifest, cache["features"], cache["sensors"])
    print("\nRunning NB33 baseline evaluation...")
    t0 = time.time()
    ext = benchmark33.external(manifest, h, aux)
    metrics, indiv = benchmark33.score(ext[ext.truth > 0].reset_index(drop=True), benchmark33.E_METHODS)
    ext.to_csv(OUT_DIR / "nb33_baseline_predictions.csv", index=False)
    metrics.to_csv(OUT_DIR / "nb33_baseline_metrics.csv", index=False)
    indiv.to_csv(OUT_DIR / "nb33_baseline_per_cell.csv", index=False)
    print(f"NB33 evaluated in {time.time()-t0:.1f}s")
    print("\n=== NB33 Rolling Metrics (MAE / Max) ===")
    roll = metrics[metrics.window == "rolling"]
    for ds in ["SDU", "Tongji", "Tongji1", "HNEI", "Tongji025"]:
        sub = roll[roll.dataset == ds]
        line = " | ".join(
            f"{r.model}: {r.mae:.2f}/{r.maximum:.2f}" for r in sub.itertuples()
        )
        print(f"{ds:10s}: {line}")


if __name__ == "__main__":
    cache = build_cache()
    eval_nb33(cache)
