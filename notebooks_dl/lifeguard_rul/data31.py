"""External, matched 0.5C charge and 1C discharge groups, selected by protocol."""
from zipfile import ZipFile
import json
import pickle
import numpy as np
import pandas as pd
from . import signals30
from .xjtu_charge_preprocessing import read_battery
from .xjtu_rul_prognostics import extract_cycle_record

ROOT = signals30.ROOT
DATA = ROOT/"Dataset"
SEED = 31
SHOTS = 3
COHORTS = {"SDU": [f"SDU_Battery_{i}" for i in range(1,23)],
           "Tongji": [f"Tongji2_CY25-05_1--{i}" for i in range(1,24)]}


def reserve_inputs(v, i, qc, qd):
    # Same charge markers as Notebook 26's extract_cycle_record / Notebook 29.
    chg = np.flatnonzero(i > .1)
    if len(chg) < 15:
        return np.nan, np.nan, qd.max()
    a,b = chg[0],chg[-1]
    init = np.median(i[a:a+10])
    cv = (v[a:b+1] >= 4.18) & (i[a:b+1] <= .95 * max(init,.5))
    loc = np.flatnonzero(np.convolve(cv,np.ones(5),mode="valid")==5)
    sw = a + loc[0] if loc.size else b
    return qc[b]-qc[a], max(0.,qc[b]-qc[sw]), qd.max()


def source_life():
    table = pd.read_csv(ROOT/"reports/lifeguard_rul_charge_features_results/eol_audit.csv")
    cells = {}
    path = DATA/"XJTU"
    for row in table.itertuples():
        if not row.cell_id.startswith("XJTU_2C_") or pd.isna(row.observed_eol_cycle):
            continue
        raw = read_battery(path if path.is_dir() else path.with_suffix(".zip"), row.cell_id)
        records = {}
        for c in raw["cycle_data"]:
            if int(c["cycle_number"]) >= 150:
                continue
            rec = extract_cycle_record(c, "2C")
            if rec is not None:
                records[rec["cycle"]] = rec
        cells[row.cell_id] = dict(batch="2C",cycles=records,eol=int(row.observed_eol_cycle))
        del raw
    assert len(cells)==7
    return cells


def extract(raw, dataset, cid):
    nominal = raw["nominal_capacity_in_Ah"]
    scale = 2.0 / nominal
    records = []
    for n,c in enumerate(raw["cycle_data"],1):
        t,v,i,q,d = (np.asarray(c[k],dtype=float) for k in (
            "time_in_s","voltage_in_V","current_in_A","charge_capacity_in_Ah","discharge_capacity_in_Ah"))
        i, q, d = i*scale, q*scale, d*scale
        idx = np.flatnonzero(i < -1.)
        if not len(idx) or not np.isfinite(d).all():
            raise ValueError((cid,n,"no valid discharge"))
        start = idx[0]
        try:
            f = signals30.charging(t[:start],v[:start],i[:start],q[:start])
            taper = np.flatnonzero((i[:start]>0)&(i[:start]<=.2)&(v[:start]>=4.15))[0]+1
        except IndexError:
            raise ValueError((cid,n,"missing charge phase",np.max(v[:start])))
        f["charge_anchor_pp"] = signals30.integrated(t[:taper],i[:taper])[-1]
        f.update(signals30.stream(t[start:],v[start:],i[start:]))
        if "ds280" in f and f["ds280"] >= t[idx[-1]] - t[start]:
            # The final discharge sample is too late for a partial estimate.
            f["dc280"] = np.nan
        qc, cv, qd = reserve_inputs(v,i,q,d)
        f.update(dataset=dataset, cell_id=cid, cycle=n, raw_cycle=int(c["cycle_number"]), nominal=nominal,
                 rate="2C", observed_soh_pct=qd*50, qc_tot=qc,cv_ah=cv,qd_max=qd,
                 charge_C=float(i[:start].max()/2),discharge_C=float(-i.min()/2))
        records.append(f)
        # Stop prospectively at the first observed 80% event, as on XJTU.
        if qd*50 <= 80+1.e-6:
            break
    return pd.DataFrame(records)


def external():
    batches, audit = [], []
    for dataset, names in COHORTS.items():
        labels = json.loads((DATA/"Life labels"/f"{dataset}_labels.json").read_text())
        with ZipFile(DATA/f"{dataset}.zip") as z:
            for cid in names:
                with z.open(f"{dataset}/{cid}.pkl") as fh:
                    raw = pickle.load(fh)
                f = extract(raw,dataset,cid)
                if not f.raw_cycle.is_monotonic_increasing or f.raw_cycle.duplicated().any():
                    raise ValueError(f"Ambiguous cycle index for {cid}")
                last = int(f.raw_cycle.iloc[-1])
                event = last if f.observed_soh_pct.iloc[-1] <= 80+1.e-6 else np.nan
                audit.append(dict(dataset=dataset, cell_id=cid, nominal=f.nominal.iloc[0],
                    partial_rows=f.get("dc280",pd.Series(dtype=float)).count(),
                    rows=len(f), start=int(f.raw_cycle.iloc[0]), last=last, eol=event,
                    published=labels.get(cid.replace("--","-#")+".pkl"),
                    charge_C=f.charge_C.median(), discharge_C=f.discharge_C.median(),
                    gaps=int(f.raw_cycle.diff().gt(1).sum())))
                batches.append(f)
                del raw
    manifest = pd.DataFrame(audit)
    manifest["role"] = "test"
    assert manifest.cell_id.is_unique and manifest.eol.dropna().gt(150).all()
    for dataset,g in manifest.groupby("dataset"):
        eligible = sorted(g.loc[g.eol.gt(100),"cell_id"])
        support = np.random.default_rng(SEED).choice(eligible,SHOTS,replace=False)
        manifest.loc[manifest.cell_id.isin(support),"role"] = "support"
    return pd.concat(batches,ignore_index=True), manifest
