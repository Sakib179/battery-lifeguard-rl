"""Notebook 29. Whole-battery validation of attention-based RUL forecasts."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import attention29, early29, late29, multi29, formation28, benchmark28
from . import xjtu_temporal_validation as v, xjtu_temporal_transfer as transfer

OUT = v.REPORTS / "lifeguard_xjtu_attention_rul_results"
KEY = v.KEY
HIST = "Hybrid PI-Transformer"
STAGES = {
    "overall": lambda d: d.cycle >= 50,
    "early": lambda d: d.cycle.between(50,90),
    "mid": lambda d: d.cycle.between(100,180),
    "knee": lambda d: d.soh_curr <= 88,
    "final50": lambda d: d.truth <= 50,
    "final20": lambda d: d.truth <= 20,
}


def align(data, source, keys, fields):
    if len(data) != len(source):
        raise ValueError("Different benchmark size")
    out = data.merge(source[keys + fields], on=keys, how="left", validate="1:1")
    if out[fields].isna().any().any():
        raise ValueError(f"Missing or misaligned forecasts for {fields}")
    return out


def mask(cells, ids, q, prefix=False):
    """Strip all query label metadata. Prefix mode replays one issue age at a time."""
    if set(ids) & {i for i,t in q}:
        raise ValueError("Battery overlap")
    held = {i:cells[i] for i in ids}
    for cid,t in q:
        cell = cells[cid]
        rows = cell["cycles"]
        if prefix:
            rows = {k:r for k,r in rows.items() if k<t}
        held[cid] = dict(batch=cell["batch"], cycles=rows)
    return held


def estimate(cells, ids, q, prior, ablate=False):
    """Model selection, support and calibration use training cells or observed prefixes."""
    neural = early29.predict(cells, ids, q, prior, learned=True)
    expanded = early29.extrapolation_sensitivity(cells, ids, q, neural)
    output = dict(attention29=late29.predict(cells, ids, q, expanded))
    if ablate:
        radial = early29.predict(cells, ids, q, prior)
        output.update(radial=radial, learned=neural,
                      without_extension=late29.predict(cells, ids, q, neural),
                      without_memory=expanded)
    return output


def fixed_rates(cells):
    """Use the 22-cell split for rolling and early, plus an independent fixed-four fit."""
    reference = benchmark28.read_reference(cells)
    keys = KEY + ["fold","batch","primary","eligible"]
    prior = pd.read_csv(benchmark28.OUT/"predictions.csv")
    roll = align(reference, prior, keys, ["hybrid"])
    roll = roll.rename(columns={"hybrid":"notebook28"})
    assert roll.groupby("cell_id").fold.nunique().max() == 1
    history = pd.read_csv(v.OUT/"completed.csv")
    fixed = pd.read_csv(v.OUT/"fixed_test.csv")
    assert set(fixed.cell_id)==set(v.CFG.fixed_test_cells)
    fixed["fold"] = 0
    history["protocol"] = "completed_history"
    roll["protocol"] = "current_charge"
    features = attention29.Prefixes(cells)
    all_ids = set(roll.loc[roll.eligible,"cell_id"])
    checks = 0
    for block in (roll,history,fixed):
        for (fold, protocol),test in block.groupby(["fold","protocol"]):
            ids = sorted(all_ids-set(test.cell_id))
            if fold:
                assert set(ids) == set(roll.loc[roll.eligible & (roll.fold != fold),"cell_id"])
            q = v.queries(test)
            held = mask(cells,ids,q)
            gp = v.gp.predict(v.FeatureCache(held), ids, q, protocol=="current_charge")["E0"]
            np.testing.assert_allclose(gp,test.E0,atol=1e-6,rtol=0)
            baseline = formation28.predict(held,ids,q,gp)
            if block is roll:
                baseline = formation28.combine(held,q,baseline,test.attn.to_numpy())
                np.testing.assert_allclose(baseline,test.notebook28,atol=1e-6,rtol=0)
                # The direct Transformer is an independent challenger, never an input to the hybrid.
                block.loc[test.index,["patch","loghead"]] = attention29.predict(features,ids,q)
                print(f"Rolling fold {fold}/5",flush=True)
            block.loc[test.index,"prior"] = baseline
            outputs = estimate(held,ids,q,baseline,True)
            for k,values in outputs.items():
                block.loc[test.index,k] = values
            # No later measurements, test labels or current discharge for the additional layers.
            # Reuse the cutoff-matched upstream forecast checked separately above.
            for age in np.unique(test.cycle):
                if block is roll and age not in (50,100,150,200,250,300,350,400):
                    continue
                keep = (test.cycle == age).to_numpy()
                subset = v.queries(test[keep])
                clipped = mask(cells,ids,subset,True)
                replay = estimate(clipped,ids,subset,baseline[keep])["attention29"]
                np.testing.assert_allclose(replay,outputs["attention29"][keep],atol=1e-6,rtol=0)
                checks += len(subset)
    anchors = roll[roll.primary & roll.cycle.isin((50,100))]
    cols = KEY+["protocol","fold","batch","truth","E0","prior",*outputs]
    early = pd.concat([anchors[cols],history[cols]],ignore_index=True)
    old = pd.read_csv(v.REF/"loco_early_predictions.csv").rename(columns={"observed_rul_cycles":"truth"})
    early = align(early, old, KEY+["protocol","fold","batch","truth"], [HIST,"StateAwareGP"])
    old = pd.read_csv(v.REF/"early_fixed_test_predictions.csv")
    old = old[old.model==HIST].rename(columns={"predicted_rul_cycles":HIST,"observed_rul_cycles":"truth"})
    fixed = align(fixed[cols],old,KEY+["protocol","truth"],[HIST])
    measured = pd.read_csv(v.REF/"rolling_loco_predictions.csv").rename(columns={"observed_rul_cycles":"truth"})
    matched = align(roll[roll.primary],measured,KEY+["fold","batch","truth"],["soh_curr",HIST])
    roll = roll.merge(matched[KEY+["soh_curr",HIST]],on=KEY,how="left",validate="1:1")
    assert len(early)==88 and len(fixed)==16 and len(matched)==546
    return dict(early=early,fixed=fixed,rolling=roll), checks


def scores(frames):
    records = []
    def score(section, cut, part, x, methods):
        for cohort in ["All", *sorted(x.batch.unique())]:
            d = x if cohort=="All" else x[x.batch==cohort]
            for model in methods:
                err = abs(d[model]-d.truth)
                assert np.isfinite(err).all() and (d[model]>=0).all() and (d.truth>0).all()
                macro = err.groupby(d.cell_id).mean().mean()
                worst = d.loc[err.idxmax()]
                records.append(dict(section=section, protocol=cut, subset=part, batch=cohort, model=model,
                    cells=d.cell_id.nunique(),rows=len(d),mae=macro,row_mae=err.mean(),maximum=err.max(),
                    rmse=np.sqrt((err**2).mean()),mape=100*(err/(d.truth+d.cycle)).mean(),
                    worst_cell=worst.cell_id,worst_cycle=int(worst.cycle)))
    ablations = ["prior","radial","learned","without_memory","without_extension","attention29"]
    for section in ("early","fixed"):
        for (cut,t),d in frames[section].groupby(["protocol","cycle"]):
            score(section,cut,str(t),d,[HIST]+(["StateAwareGP"] if section=="early" else [])+ablations)
    roll = frames["rolling"]
    keep = roll[roll.primary]
    for name, include in STAGES.items():
        score("rolling","current_charge",name,keep[include(keep)],
              [HIST,"E0","consensus","notebook28","patch","loghead",*ablations[1:]])
    score("rolling","current_charge","all_positive",roll[roll.eligible],["notebook28","attention29"])
    mp = frames["multi"]
    for t in ("overall",50,100,150):
        score("multi","current_charge",str(t),mp if t=="overall" else mp[mp.cycle==t],
              [HIST,"StateAwareGP","protocol_attention","aligned_attention","attention29"])
    return pd.DataFrame(records)


def mixed(cells):
    """Keep all 46 original multi-protocol batteries and their own assignments."""
    from . import r25_29, r3_29
    cells = cells | transfer.extra(v.ROOT)
    mp = multi29.run(v.ROOT, cells)
    checked = 0
    for fold, test in mp.groupby("fold"):
        train = sorted(set(mp.loc[mp.fold != fold, "cell_id"]))
        q = v.queries(test)
        held = mask(cells, train, q)
        outputs = r25_29.predict(held,train,q,test.aligned_attention)
        outputs = r3_29.predict(held,train,q,outputs)
        mp.loc[test.index,"attention29"] = outputs
        # Repeat each age in isolation and remove every later measurement.
        # The fixed-rate GP can use the issue charge. Verify it by stripping
        # the discharge side of that record, preserving the charge.
        for age, group in test.groupby("cycle"):
            queries = v.queries(group)
            clipped = mask(cells,train,queries,True)
            for cid,t in queries:
                row = cells[cid]["cycles"][t]
                clipped[cid]["cycles"][t] = {k:v for k,v in row.items()
                    if k not in ("soh","qd_max","discharge27","ir_s","ir_e","dq_32_34","dq_33_34",
                                 "v_mean","v_relax_dis","r4_end","r4_slow","e_dis","ee")}
            base = multi29._predict(clipped,train,queries,group.StateAwareGP)
            corrected = multi29._mechanistic(clipped,train,queries,base)
            corrected = r25_29.predict(clipped,train,queries,corrected)
            corrected = r3_29.predict(clipped,train,queries,corrected)
            np.testing.assert_allclose(mp.loc[group.index,"attention29"],corrected,atol=1.e-6,rtol=0)
            checked += len(group)
    assert checked == 136 and mp.cell_id.nunique() == 46
    return mp


def paired(frames):
    """Descriptive paired bootstrap. Resample batteries within protocols."""
    rng = np.random.default_rng(29)
    summary = []
    for name in ("early","rolling","multi"):
        d = frames[name]
        old = HIST
        if name == "rolling":
            d = d[d.primary]
            old = "notebook28"
        parts = d.groupby(["protocol","cycle"]) if name == "early" else [(("current_charge","overall"),d)]
        for (cut,label),g in parts:
            diff = abs(g.attention29-g.truth) - abs(g[old]-g.truth)
            if name == "multi":
                diff = 100*diff/(g.truth+g.cycle)
            scores = g.assign(diff_error=diff).groupby(["batch","cell_id"]).diff_error.agg(["mean","size"])
            total, weight = 0., 0.
            for _,group in scores.groupby(level=0):
                draws = rng.integers(len(group),size=(10000,len(group)))
                weights = group["size"].to_numpy()[draws] if name == "multi" else np.ones(draws.shape)
                total += (group["mean"].to_numpy()[draws]*weights).sum(1)
                weight += weights.sum(1)
            lo,hi = np.quantile(total/weight,[.025,.975])
            summary.append(dict(section=name,protocol=cut,subset=label,reference=old,
                                unit="pp" if name=="multi" else "cycles",
                                change=diff.mean() if name=="multi" else scores["mean"].mean(),
                                low=lo,high=hi,improved=int((scores["mean"]<0).sum()),cells=len(scores)))
    return pd.DataFrame(summary)


def evaluate(cells):
    frames, count = fixed_rates(cells)
    print("Checking multi-protocol folds", flush=True)
    frames["multi"] = mixed(cells)
    frames["paired"] = paired(frames)
    frames["metrics"] = scores(frames)
    return frames, count


def run(out=OUT):
    from . import report29
    with threadpool_limits(limits=1):
        cells = v.ft.build(v.ROOT)
        raw_checks = v.verify_prefixes(cells)
        frames, count = evaluate(cells)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    sources = [*sorted(Path(__file__).parent.glob("*.py")), v.OUT/"completed.csv", v.OUT/"fixed_test.csv",
               v.OUT/"predictions.csv", v.OUT/"seed_predictions.csv",benchmark28.OUT/"predictions.csv",
               v.REPORTS/"lifeguard_digital_twin_validation_results/cell_splits.csv",
               v.REPORTS/"lifeguard_rul_charge_features_results/eol_audit.csv",
               v.ROOT/"Dataset/Life labels/XJTU_labels.json",*sorted(v.REF.glob("*predictions.csv"))]
    config = dict(raw_prefixes=raw_checks, isolated_prefixes=count, multi_prefixes=136, seeds=attention29.SEEDS,
                  sha256={str(p.relative_to(v.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    for name,df in frames.items():
        df.to_csv(out/(name+".csv"),index=False)
    (out/"run_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    report29.write(out, frames, config)
    with zipfile.ZipFile(out.with_suffix(".zip"),"w",zipfile.ZIP_DEFLATED) as z:
        for name in [*(k+".csv" for k in frames),"run_config.json","summary.md","overview.png"]:
            z.write(out/name,name)
    return frames["metrics"]


if __name__ == "__main__":
    metrics = run()
    print(metrics.query("model=='attention29' and batch=='All'")[[
        "section","protocol","subset","mae","maximum","mape"]].round(4).to_string(index=False))
