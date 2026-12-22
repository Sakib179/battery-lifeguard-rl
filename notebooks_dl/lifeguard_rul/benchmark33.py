"""Whole-cell evaluation of XJTU temporal refinements and external transfer."""
from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch

from . import alignment32, data31, memory33, signals30, xattn33
from . import hnei33, phase33, sensors33, tongji33, transfernn33

ROOT = signals30.ROOT
REF = ROOT / "reports/lifeguard_xjtu_attention_rul_results"
EXTERNAL = ROOT / "reports/lifeguard_rul_transfer_results"
OUT = ROOT / "reports/lifeguard_attention_transfer_results"
X_METHODS = ["attention29", "ensemble32", "memory", "taper_nn", "combined",
             "uniform", "no_extension", "no_smoothing"]
LIMITS = {"XJTU": (4.,15.), "external": (7.,25.)}


def score(frame,methods):
    rows, individual = [], []
    for cohort, group in frame.groupby("dataset",sort=False):
        limits = LIMITS["XJTU" if cohort=="XJTU" else "external"]
        sections = {"rolling":group}
        if cohort=="XJTU":
            sections.update({b:g for b,g in group.groupby("batch")})
        sections.update({"at50":group[group.cycle==50],"at100":group[group.cycle==100],
                         "last50":group[group.truth<=50],"last20":group[group.truth<=20]})
        for window,g in sections.items():
            assert (g.truth>0).all()
            for name in methods:
                if name not in g or g[name].isna().all():
                    continue
                assert np.isfinite(g[name]).all() and g[name].ge(0).all()
                diff = g[name]-g.truth
                a = diff.abs()
                by = a.groupby(g.cell_id)
                means = by.mean()
                worst = g.loc[a.idxmax()]
                rows.append(dict(dataset=cohort, window=window, model=name, cells=len(means),
                                 rows=len(g),mae=means.mean(),pooled=a.mean(),
                                 maximum=a.max(),bias=diff.groupby(g.cell_id).mean().mean(),
                                 worst_cell=worst.cell_id,worst_cycle=worst.cycle,
                                 passes=means.mean()<limits[0] and a.max()<limits[1]))
                if window=="rolling":
                    for cell,e in by:
                        individual.append(dict(dataset=cohort,model=name,cell_id=cell,
                                               mae=e.mean(),maximum=e.max(),points=len(e)))
    return pd.DataFrame(rows),pd.DataFrame(individual)


def xjtu(features):
    cols = ["cell_id","cycle","fold","batch","truth","attention29"]
    r = pd.read_csv(REF/"rolling.csv").query("primary")[cols].reset_index(drop=True)
    assert len(r)==546 and r.cell_id.nunique()==22 and r.fold.nunique()==5
    assert r.groupby('cell_id').fold.nunique().eq(1).all()
    life = pd.read_csv(ROOT/"reports/lifeguard_rul_charge_features_results/eol_audit.csv")
    np.testing.assert_array_equal(r.cell_id.map(life.set_index("cell_id").observed_eol_cycle),r.cycle+r.truth)
    old = pd.read_csv(ROOT/"reports/lifeguard_xjtu_ensemble_comparison/predictions.csv")
    keys = ["cell_id","cycle","fold","truth"]
    r = r.merge(old[keys+["three32"]],how="left",on=keys,validate="1:1").rename(
        columns={"three32":"ensemble32"})
    assert r.ensemble32.notna().all()
    r["dataset"] = "XJTU"
    # Limit the input to actual, issued Notebook 29 forecasts and raw sensor summaries.
    r["memory"] = memory33.predict(features,r[cols])
    r["taper_nn"] = xattn33.predict(features,r[cols])
    r["combined"] = (r.memory+r.taper_nn)/2.
    r["uniform"] = xattn33.predict(features,r[cols],uniform=True)
    r["no_extension"] = xattn33.predict(features,r[cols],extrapolate=False)
    r["no_smoothing"] = xattn33.predict(features,r[cols],smooth=False)
    # Recreate each correction with held labels hidden and every held suffix removed.
    count=0
    for fold,g in r.groupby("fold"):
        held = features.cell_id.isin(g.cell_id)
        train = r[(r.fold!=fold)&(r.cycle==50)][cols]
        for t,part in g.groupby("cycle"):
            q = g[g.cycle<=t][cols].assign(truth=np.nan)
            data = pd.concat([train,q],ignore_index=True)
            f = features[~held | (features.cycle<t)]
            mask = (data.fold==fold)&(data.cycle==t)
            for name,pred in (("memory",memory33.predict(f,data)),
                              ("taper_nn",xattn33.predict(f,data,fold=fold))):
                np.testing.assert_allclose(pred[mask],part[name],atol=1e-6,rtol=0)
            count+=len(part)
    assert count==len(r)
    return r


def load_external(manifest):
    """Re-extract the original cells from the project's trusted local archives."""
    import pickle
    rows = []
    for ds, group in manifest.groupby("dataset"):
        src = "Tongji" if ds.startswith("Tongji") else ds
        with ZipFile(data31.DATA / f"{src}.zip") as archive:
            for cid in group.cell_id:
                with archive.open(f"{src}/{cid}.pkl") as f:
                    raw = pickle.load(f)
                rows.append(data31.extract(raw, ds, cid))
                del raw
    return pd.concat(rows, ignore_index=True)


E_METHODS = ["zero32", "ensemble32", "fixed", "trained", "shrink", "phase",
             "relative", "statistical"]


def inputs(manifest, features, sensors):
    histories = {c:g for c,g in features.groupby("cell_id")}
    extra = {c:g for c,g in sensors.groupby("cell_id")}
    assert set(histories) == set(extra) == set(manifest.cell_id)
    for row in manifest.itertuples():
        f = histories[row.cell_id]
        z = extra[row.cell_id]
        assert f.raw_cycle.is_monotonic_increasing and f.raw_cycle.is_unique
        assert len(f) == row.rows and f.raw_cycle.iloc[-1] == row.last
        np.testing.assert_array_equal(f.raw_cycle, z.raw_cycle)
        np.testing.assert_allclose(f.observed_soh_pct, z.soh, atol=1e-7, rtol=0)
        crossed = f.raw_cycle[f.observed_soh_pct <= 80.000001]
        np.testing.assert_array_equal(crossed, [] if pd.isna(row.eol) else [row.eol])
    return histories, extra


def forecast(ds, net, h, aux, queries):
    fixed, learned = net.predict_pair(h, queries)
    # Strong shrinkage because each gradient update observes only three cells.
    shrink = .75 * fixed + .25 * learned
    def source_only(q):
        return alignment32.Ensemble({k:h[k] for k,_ in q}).predict({}, q)
    phase = (phase33.forecast(aux, net.support, queries, shrink, unsupported=source_only)
             if ds == "SDU" else shrink)
    return np.stack([fixed, learned, shrink, phase], axis=1)


def external(manifest, h, aux):
    saved = pd.read_csv(EXTERNAL/"predictions.csv")
    assert len(saved) == 1784 and not saved.duplicated(["cell_id","cycle"]).any()
    out = []
    for ds, group in manifest.groupby("dataset", sort=False):
        support = group[group.role == "support"].set_index("cell_id").eol.to_dict()
        test = group[group.role == "test"].set_index("cell_id")
        frame = saved[saved.dataset == ds].reset_index(drop=True)
        assert len(support) == 3 and not set(support).intersection(test.index)
        assert set(zip(frame.cell_id, frame.cycle)) == {
            (c,t) for c,last in test["last"].items() for t in range(50, last+1, 10)}
        np.testing.assert_array_equal(frame.cell_id.map(test.eol) - frame.cycle, frame.actual)
        assert (frame.cycle <= frame.cell_id.map(test["last"])).all()
        cols = ["dataset","cell_id","cycle","actual","zero","ensemble"]
        r = frame[cols].rename(columns={"actual":"truth","zero":"zero32","ensemble":"ensemble32"})
        queries = list(zip(r.cell_id, r.cycle))
        net = transfernn33.fit({k:h[k] for k in support}, support)
        values = forecast(ds, net, h, aux, queries)
        r[["fixed","trained","shrink","phase"]] = values
        # Replay each issue separately with raw suffixes inaccessible.
        for t, part in r.groupby("cycle"):
            short = {c:h[c][h[c].raw_cycle < t] for c in part.cell_id}
            short_aux = {c:aux[c][aux[c].raw_cycle < t] for c in part.cell_id}
            short_aux.update({k:aux[k] for k in support})
            pred = forecast(ds, net, short, short_aux, list(zip(part.cell_id,part.cycle)))
            np.testing.assert_allclose(pred, values[part.index], atol=1e-7, rtol=0)
        if ds == "HNEI":
            r["relative"] = hnei33.predict(h, support, queries)
        elif ds.startswith("Tongji"):
            r["statistical"] = tongji33.predict(aux, support, queries)
        out.append(r)
    frame = pd.concat(out, ignore_index=True)
    assert frame.truth.gt(0).sum() == 1338
    return frame


def rotations(manifest, h, aux, draws=20):
    """Re-fit three whole support cells, reporting matched comparisons to N32."""
    baseline = pd.read_csv(EXTERNAL/"rotations.csv").query("window == 'rolling'")
    results = []
    for ds, group in manifest.groupby("dataset", sort=False):
        eligible = group[group.eol > 100].set_index("cell_id").eol.to_dict()
        original = set(group.loc[group.role == "support","cell_id"])
        choices = baseline[baseline.dataset == ds]
        choices = choices[choices.support != "|".join(sorted(original))]
        for row in choices.sample(n=min(draws,len(choices)),random_state=33).itertuples():
            refs = {k:eligible[k] for k in row.support.split("|")}
            net = transfernn33.fit({k:h[k] for k in refs}, refs)
            q = [(c,t) for c in eligible if c not in refs for t in range(50,int(eligible[c]),10)]
            y = np.array([eligible[c]-t for c,t in q])
            pred = forecast(ds, net, h, aux, q)
            err = pd.DataFrame(abs(pred - y[:, None]),columns=["fixed","trained","shrink","phase"])
            mae = err.groupby([c for c,_ in q]).mean().mean()
            results.append(dict(dataset=ds,support=row.support,ensemble32=row.ensemble,
                                **mae.to_dict(),maximum=err.phase.max(),
                                passes=mae.phase<7 and err.phase.max()<25))
    return pd.DataFrame(results)


def run(features=None, external_features=None, sensors=None):
    """Rebuild from trusted project data or pass extracted cycle tables."""
    torch.set_num_threads(1)
    manifest = pd.read_csv(EXTERNAL/"manifest.csv")
    x = xjtu(signals30.build() if features is None else features)
    h, aux = inputs(manifest,
                    load_external(manifest) if external_features is None else external_features,
                    sensors33.build() if sensors is None else sensors)
    e = external(manifest, h, aux)
    valid = e[e.truth > 0].copy()
    assert valid.cell_id.nunique() == 47
    rot = rotations(manifest, h, aux)
    xm, xc = score(x, X_METHODS)
    em, ec = score(valid, E_METHODS)
    overall, _ = score(valid.assign(dataset="All external"), E_METHODS[:6])
    metrics = pd.concat([xm, em, overall], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tables = dict(metrics=metrics, per_cell=pd.concat([xc, ec]), rotations=rot,
                  xjtu_forecasts=x, external_forecasts=e, manifest=manifest)
    for name, table in tables.items():
        table.to_csv(OUT/f"{name}.csv", index=False)
    checks = dict(xjtu_replayed=len(x), external_replayed=len(e), scored_external=len(valid),
                  censored_rows=int(e.truth.isna().sum()), crossing_rows=int(e.truth.eq(0).sum()),
                  rotation_seed=33, limits=LIMITS, torch=torch.__version__, numpy=np.__version__)
    (OUT/"checks.json").write_text(json.dumps(checks, indent=2))
    summary = metrics.query("window=='rolling' and model in ['memory','phase']")
    lines = ["# Rolling remaining life | Notebook 33", "",
             "Development results in cycles. MAE weights each battery equally. Maximum covers every scored forecast. Lower is better.",
             "", "| Cohort | Batteries | Forecasts | Previous MAE / max | New MAE / max | Both targets met |",
             "|---|---:|---:|---:|---:|---|"]
    for row in summary.itertuples():
        old = "attention29" if row.dataset == "XJTU" else "ensemble32"
        prev = metrics[(metrics.dataset == row.dataset) & (metrics.window == 'rolling') &
                       (metrics.model == old)].iloc[0]
        lines.append(f"| {row.dataset} | {row.cells} | {row.rows} | {prev.mae:.3f} / {prev.maximum:.3f} | "
                     f"{row.mae:.3f} / {row.maximum:.3f} | {'Yes' if row.passes else 'No'} |")
    lines += ["", "XJTU requires MAE < 4 and maximum < 15. External cohorts require < 7 and < 25 respectively.",
              "", "## What changed", "",
              "XJTU uses Notebook 29 current-charge predictions from five whole-cell folds. The memory correction uses early discharge voltage and charging taper outside the 3C reference range. 2C is unchanged. The learned taper attention variant is reported separately in metrics.csv.",
              "", "External forecasting uses three complete reference batteries per cohort. Each forecast reads completed cycles before the issue. Temporal attention matches 81 states per reference. The shrink estimate weights fixed attention 75% and learned attention 25%. The phase variant adds an SDU correction using voltage hysteresis, temperature and late capacity decline. This requires measured discharge history.",
              "", "## Calibration sensitivity", "",
              "Mean MAE over alternative reference trios sampled with seed 33. Each trial retains all other eligible batteries. Pass counts require both thresholds.",
              "", "| Cohort | Previous MAE | New MAE | Passing trials |", "|---|---:|---:|---:|"]
    for ds, g in rot.groupby("dataset"):
        lines.append(f"| {ds} | {g.ensemble32.mean():.2f} | {g.phase.mean():.2f} | {g.passes.sum()}/{len(g)} |")
    lines += ["", "## Interpretation", "",
              "These are exploratory results. Fixed-split errors informed feature selection, coefficients and model choices. Alternate trios reuse the same cells. Neither evaluation establishes performance on unseen data. Freeze the algorithms and evaluate on fresh cells before publication.",
              "", "Cutoff replay checks the two XJTU corrections conditional on saved Notebook 29 forecasts and the four external attention variants. All issued external forecasts are retained. Scoring excludes unknown endpoints and the crossing itself. Last-window scores use known outcomes only for analysis.",
              "", "See metrics.csv for cycle 50, cycle 100, last 50, last 20, ablations and worst cases. The combined external row counts every scored battery once."]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n")
    with ZipFile(OUT.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
        for name in [*(f"{k}.csv" for k in tables), "checks.json", "summary.md"]:
            archive.write(OUT/name, name)
    return summary


if __name__ == "__main__":
    print(run().to_string(index=False))
