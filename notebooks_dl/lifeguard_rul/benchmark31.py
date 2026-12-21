"""External testing of Notebooks 29 and 30 on the SDU and Tongji cohorts."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch
from . import data31, signals30, transfer31 as tr

OUT = data31.ROOT / "reports/lifeguard_external_transfer_results"


def evaluate(soh, rul):
    """Paired samples in each comparison. Average within cells before averaging cells."""
    scores, per_cell = [], []

    def score(d, task, model, window, truth, methods):
        subset = d.dropna(subset=[truth, *methods.values()])
        for dataset, g in subset.groupby("dataset"):
            for method, col in methods.items():
                keys = dict(dataset=dataset, task=task, model=model, window=window, method=method)
                diff = g[col]-g[truth]
                assert np.isfinite(diff).all()
                absolute = diff.abs()
                by_cell = absolute.groupby(g.cell_id)
                worst = g.loc[absolute.idxmax()]
                scores.append(dict(**keys, cells=g.cell_id.nunique(), rows=len(g),
                    mae=by_cell.mean().mean(), pooled_mae=absolute.mean(),
                    bias=diff.groupby(g.cell_id).mean().mean(), maximum=absolute.max(),
                    worst_cell=worst.cell_id, worst_cycle=int(worst.get("raw_cycle",worst.cycle))))
                for cell, values in by_cell:
                    per_cell.append(dict(**keys, cell_id=cell, rows=len(values),
                                         mae=values.mean(), maximum=values.max()))

    for model in ("online","charge","partial"):
        methods = {m: model+"_"+m for m in ("zero","few")}
        for cut, g in [("all",soh), ("first",soh[soh.cycle==1]),
                       ("after_first",soh[soh.cycle>1]), ("last20",soh.groupby("cell_id").tail(20))]:
            if cut == "after_first" and model == "online":
                methods = {**methods, "previous":"persistence"}
            score(g,"SOH_pp",model,cut,"observed_soh_pct",methods)
            methods.pop("previous",None)
    r = rul[(rul.role=="test") & (rul.actual>0)]
    for cut, g in [("rolling",r), ("50",r[r.cycle==50]), ("100",r[r.cycle==100])]:
        score(g,"RUL_cycles","reserve",cut,"actual",
              {m:m for m in ("zero","few","support_mean","support_median")})
    return pd.DataFrame(scores),pd.DataFrame(per_cell)


def check_prefix(src, train, target, manifest, soh, rul):
    """Remove test suffixes and hide the last test target. Refit and compare at cutoff."""
    observed = target[(target.role=="support") | (target.raw_cycle<=100)].copy()
    last = observed[observed.role=="test"].groupby("cell_id").tail(1)
    observed.loc[last.index,"observed_soh_pct"] = np.nan
    replay = tr.soh(src,observed)
    cols = ["online_zero","online_few","charge_zero","charge_few","partial_zero","partial_few"]
    keys = ["cell_id","raw_cycle"]
    a = replay.groupby("cell_id").tail(1).set_index(keys)
    b = soh.set_index(keys).loc[a.index]
    np.testing.assert_allclose(a[cols],b[cols],rtol=0,atol=1e-4,equal_nan=True)
    hidden = manifest.copy()
    hidden.loc[hidden.role=="test","eol"] = np.nan
    observed.loc[(observed.role=="test") & (observed.raw_cycle>=100),
                 ["qc_tot","cv_ah","qd_max"]] = np.nan
    replay = tr.rul(train,observed,hidden)
    cols = ["zero","few"]
    keys = ["cell_id","cycle"]
    a = replay[replay.role=="test"].set_index(keys)
    b = rul.set_index(keys).loc[a.index]
    np.testing.assert_allclose(a[cols],b[cols],rtol=0,atol=1e-8)
    return dict(masked_soh_cells=len(last), masked_rul_queries=len(a), cutoff=100)


def run(out=OUT):
    from . import report31
    torch.set_num_threads(1)
    out = Path(out)
    print("Reading XJTU source measurements",flush=True)
    src = signals30.build()
    train = data31.source_life()
    print("Reading SDU and Tongji archives",flush=True)
    d, manifest = data31.external()
    target = d.merge(manifest[["cell_id","role"]],on="cell_id",validate="m:1")
    assert not set(target.cell_id) & set(train)
    print("Fitting source models and adapting separately to each cohort",flush=True)
    r = tr.rul(train,target,manifest)
    s = tr.soh(src,target)
    assert len(s)==manifest.query("role=='test'").rows.sum()
    assert not s.alarm_pp.notna().any(), "Audit alarm timing before scoring another cohort"
    scores, per_cell = evaluate(s,r)
    sensitivity = tr.sensitivity(r)
    shift = tr.feature_shift(train,target,r)
    print("Checking predictions with test outcomes and later observations hidden",flush=True)
    checks = check_prefix(src,train,target,manifest,s,r)
    config = dict(source_soh=sorted(src.cell_id.unique()), source_rul=sorted(train),
        split_seed=data31.SEED, shots=data31.SHOTS, history_seeds=tr.hist.SEEDS,
        charge_seeds=tr.charge30.SEEDS, adaptation_epochs=tr.ADAPT_EPOCHS,
        ridge_cycles=tr.RIDGE_CYCLES, torch=torch.__version__, numpy=np.__version__,
        pandas=pd.__version__, checks=checks)
    out.mkdir(parents=True,exist_ok=True)
    tables = dict(manifest=manifest,soh_predictions=s,rul_predictions=r,metrics=scores,
                  per_cell=per_cell,rul_sensitivity=sensitivity, feature_shift=shift)
    for key, table in tables.items():
        table.to_csv(out/(key+".csv"),index=False,float_format="%.10g")
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    report31.write(out,manifest,scores,sensitivity,r,shift)
    with ZipFile(out.with_suffix(".zip"),"w",ZIP_DEFLATED) as z:
        for f in [*(k+".csv" for k in tables),"summary.md","config.json","overview.png"]:
            z.write(out/f, f)
    print(f"Saved {out}",flush=True)
    return scores


if __name__=="__main__":
    print(run().query("window in ['all','rolling']").round(4).to_string(index=False))
