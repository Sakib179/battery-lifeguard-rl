"""Replay Notebook 32 on Notebook 29's fixed-rate XJTU test folds."""
from itertools import combinations

import numpy as np
import pandas as pd

from . import alignment32, signals30
from .xjtu_charge_preprocessing import read_battery

ROOT = signals30.ROOT
REF = ROOT / "reports/lifeguard_xjtu_attention_rul_results"
OUT = ROOT / "reports/lifeguard_xjtu_ensemble_comparison"
METHODS = ["attention29", "three32", "all32"]


def history(cell, eol):
    source = ROOT / "Dataset/XJTU"
    raw = read_battery(source if source.is_dir() else source.with_suffix(".zip"), cell)
    assert raw["nominal_capacity_in_Ah"] == 2
    rows = []
    for record in raw["cycle_data"]:
        cycle = int(record["cycle_number"])
        t, v, i, q, d = (np.asarray(record[k], float) for k in (
            "time_in_s", "voltage_in_V", "current_in_A", "charge_capacity_in_Ah",
            "discharge_capacity_in_Ah"))
        start = np.flatnonzero(i < -1.)[0]
        # Only the sensor channels required by the RUL ensemble. It does not
        # need the 0.2 A SOH taper marker missing on one terminal discharge.
        charge = signals30.charging(t[:start], v[:start], i[:start], q[:start])
        load = signals30.stream(t[start:], v[start:], i[start:])
        rows.append(dict(raw_cycle=cycle, observed_soh_pct=d.max()*50,
                         charge_C=i[:start].max()/2, **{k: charge[k] for k in
                         ("v0", "v_end", "qcv", "tcv", "rest299")},
                         **{k: load.get(k, np.nan) for k in ("dc390", "dc350", "dc280")}))
        if rows[-1]["observed_soh_pct"] <= 80.000001:
            break
    frame = pd.DataFrame(rows)
    assert cycle == eol and frame.observed_soh_pct.iloc[-1] <= 80.000001
    assert frame.raw_cycle.is_monotonic_increasing and frame.raw_cycle.is_unique
    return frame


def evaluate(frame, histories, labels, rotations=False):
    frame = frame.copy()
    variation = []
    for fold, test in frame.groupby("fold"):
        training = labels.drop(index=test.cell_id.unique())
        prior = training[training.charge_rate_c == 2].observed_eol_cycle
        assert not set(prior.index).intersection(test.cell_id)
        for batch, block in test.groupby("batch"):
            bank = training[training.charge_rate_c == int(batch[0])].observed_eol_cycle.to_dict()
            available = sorted(bank)
            chosen = np.random.default_rng(31).choice(available, 3, replace=False)
            three = {k: bank[k] for k in chosen}
            q = list(zip(block.cell_id, block.cycle))
            ids = set(available).union(block.cell_id)
            model = alignment32.Ensemble({c: histories[c] for c in ids}, anchor=prior.median())
            frame.loc[block.index, "anchor"] = model.anchor
            frame.loc[block.index, "references"] = "|".join(chosen)
            frame.loc[block.index, "available"] = "|".join(available)
            for name, refs in (("three32", three), ("all32", bank)):
                frame.loc[block.index, name] = model.forecast(refs, q)
            for t, part in block.groupby("cycle"):
                clipped = {c: histories[c] for c in available}
                for c in part.cell_id:
                    clipped[c] = histories[c].loc[histories[c].raw_cycle < t]
                check = alignment32.Ensemble(clipped, anchor=prior.median())
                for name, refs in (("three32", three), ("all32", bank)):
                    np.testing.assert_allclose(check.forecast(refs, list(zip(part.cell_id,part.cycle))),
                                               frame.loc[part.index, name], atol=1e-7, rtol=0)
            if rotations:
                cell, index = np.unique(block.cell_id, return_inverse=True)
                for subset in combinations(available, 3):
                    p = model.forecast({c: bank[c] for c in subset}, q)
                    errors = abs(p-block.truth.to_numpy())
                    for j, c in enumerate(cell):
                        variation.append(dict(cell_id=c, fold=fold, batch=batch, trio="|".join(subset),
                                              mae=errors[index==j].mean(), maximum=errors[index==j].max()))
    assert np.isfinite(frame[METHODS]).all().all()
    return frame, pd.DataFrame(variation)


def score(r, fixed, early):
    results = []
    def add(tag, g):
        for batch in ("All","2C","3C"):
            part = g if batch=="All" else g[g.batch==batch]
            for name in METHODS:
                err = (part[name]-part.truth).abs()
                worst = part.loc[err.idxmax()]
                results.append(dict(window=tag,batch=batch,model=name,cells=part.cell_id.nunique(),
                                    points=len(part),mae=err.groupby(part.cell_id).mean().mean(),
                                    maximum=err.max(),worst_cell=worst.cell_id,worst_cycle=worst.cycle))
    add("rolling", r)
    for t in (50,100):
        a = r[r.cycle==t]
        add(f"current_{t}", a)
        b = a.drop(columns="attention29").merge(early[["cell_id","cycle","fold","truth","attention29"]],
                  on=["cell_id","cycle","fold","truth"], validate="1:1")
        assert len(b)==22
        add(f"completed_{t}", b)
        add(f"fixed_completed_{t}", fixed[fixed.cycle==t])
    for n in (50,20):
        add(f"last{n}",r[r.truth<=n])
    return pd.DataFrame(results)


def run():
    r = pd.read_csv(REF/"rolling.csv").query("primary").copy()
    early = pd.read_csv(REF/"early.csv").query("protocol=='completed_history'")
    fixed = pd.read_csv(REF/"fixed.csv").query("protocol=='completed_history'")
    labels = pd.read_csv(ROOT/"reports/lifeguard_rul_charge_features_results/eol_audit.csv")
    labels = labels.dropna(subset=["observed_eol_cycle"]).set_index("cell_id")
    assert len(r)==546 and len(labels)==22 and r.fold.nunique()==5 and len(fixed)==8
    assert set(r.cell_id)==set(labels.index) and r.groupby('cell_id').fold.nunique().max()==1
    for g in (r,early,fixed):
        np.testing.assert_array_equal(g.cell_id.map(labels.observed_eol_cycle),g.truth+g.cycle)
    h = {c: history(c, life) for c,life in labels.observed_eol_cycle.items()}
    print("Verified 22 first crossings from XJTU measurements",flush=True)
    r, rotations = evaluate(r,h,labels,True)
    fixed,_ = evaluate(fixed,h,labels)
    scores = score(r,fixed,early)
    saved = pd.read_csv(REF/"metrics.csv").query("section=='rolling' and subset=='overall' and model=='attention29'")
    for old in saved.itertuples():
        v = scores.query("window=='rolling' and batch==@old.batch and model=='attention29'").iloc[0]
        np.testing.assert_allclose([v.mae,v.maximum],[old.mae,old.maximum])
    OUT.mkdir(parents=True,exist_ok=True)
    for file,table in [('metrics',scores),('predictions',r),('fixed',fixed),('rotations',rotations)]:
        table.to_csv(OUT/(file+'.csv'),index=False,float_format='%.10g')
    print(scores.query("batch=='All' or window=='rolling'").pivot(
        index=['window','batch'],columns='model',values=['mae','maximum']).round(3).to_string())
    print("Mean MAE over all calibration trios per battery:",rotations.groupby('cell_id').mae.mean().mean())


if __name__ == "__main__":
    run()
