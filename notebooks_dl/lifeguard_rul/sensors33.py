"""Cycle-level measurements for lifetime transfer. Only use a completed cycle."""
from zipfile import ZipFile
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from . import data31

ROOT = data31.ROOT
REF = ROOT / "reports/lifeguard_rul_transfer_results"


def cycle_features(c, nominal):
    t,v,i,q,d = (np.asarray(c[k], float) for k in (
        "time_in_s","voltage_in_V","current_in_A","charge_capacity_in_Ah","discharge_capacity_in_Ah"))
    a = np.flatnonzero(i > .02*nominal)
    b = np.flatnonzero(i < -.1*nominal)
    if not (len(a) and len(b)):
        raise ValueError("Incomplete cycle")
    begin, stop = b[0], b[-1]
    discharge = d[b]/nominal*100
    curve = v[b]
    charge = q[a]/nominal*100
    applied = i[a]/nominal
    cutoff = v[a].max()
    transition = np.flatnonzero((v[a]>=cutoff-.02)&(applied<=.95*np.median(applied[:10])))
    cv = transition[0] if len(transition) else -1
    soh = discharge.max()
    result = dict(raw_cycle=int(c["cycle_number"]),soh=soh,
                  c_rate=applied.max(), d_rate=-i[b].min()/nominal,
                  floor=curve.min(), ceiling=cutoff, start=v[a[0]],
                  tcv=t[a[-1]]-t[a[cv]], cv=charge.max()-charge[cv],
                  charge=charge.max(), rest=v[begin-1], drop=v[begin-1]-v[begin],
                  end=v[-1], cc=charge[cv], coulomb=charge.max()-soh)
    def add(prefix, numbers, values):
        result.update(zip([f"{prefix}{k}" for k in numbers],values))
    times = [10,60,300,600]
    add("relax",times,np.interp(times,t[stop:]-t[stop],v[stop:])-curve[-1])
    add("load",times,np.interp(times,t[b]-t[begin],curve))
    add("taper",times,np.interp(times,t[a]-t[a[cv]],applied))
    lv = np.arange(30,41)
    add("dc",lv,np.interp(-lv/10,-np.minimum.accumulate(curve),discharge))
    add("qc",lv,np.interp(lv/10,np.maximum.accumulate(v[a]),charge))
    frac = [5,20,40,60,80,95]
    add("voltage",frac,np.interp(soh*np.array(frac)/100,discharge,curve))
    add("hyst",frac,np.interp(charge.max()*np.array(frac)/100,charge,v[a]) -
        np.interp(soh*(1-np.array(frac)/100),discharge,curve))
    for k in [0,1,2]:
        result[f"power{k}"] = np.trapezoid(curve**(k+1),x=discharge)/soh
    if c['temperature_in_C'] is not None and np.isfinite(c['temperature_in_C'][0]):
        temp = np.asarray(c['temperature_in_C'])
        result.update(ambient=temp[a[0]], heat=temp[a].max()-temp[a[0]],
                      hot=temp[b].max()-temp[begin], average=temp[a].mean())
    return result


def extract(raw):
    nominal=raw["nominal_capacity_in_Ah"]
    rows=[]
    for c in raw["cycle_data"]:
        record=cycle_features(c,nominal)
        rows.append(record)
        if record["soh"]<=80.000001:
            break
    return pd.DataFrame(rows)


def build(aux=False):
    """Other protocols never supply examples from the five benchmark cohorts."""
    manifest=pd.read_csv(REF/"manifest.csv").set_index("cell_id")
    tables=[]
    for group in ("SDU","Tongji") if aux else ("SDU","Tongji","HNEI"):
        with ZipFile(data31.DATA/f"{group}.zip") as z:
            for path in sorted(z.namelist()):
                cell=Path(path).stem
                if not path.endswith(".pkl") or (cell in manifest.index)==aux:
                    continue
                raw=pickle.loads(z.read(path))
                table=extract(raw)
                del raw
                if not aux:
                    ds=manifest.at[cell,"dataset"]
                    assert len(table)==manifest.at[cell,"rows"]
                elif group=='SDU':
                    early=table.head(5).median()
                    ds=f"SDU_{early.c_rate:.1f}_{early.d_rate:.1f}_{early.floor:.1f}_{early.ceiling:.1f}"
                else:
                    ds=cell.split("--")[0]
                tables.append(table.assign(cell_id=cell,dataset=ds))
    return pd.concat(tables,ignore_index=True)
