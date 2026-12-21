"""Reproduce cross-cohort RUL predictions and all support rotations."""
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import pickle

import numpy as np
import pandas as pd

from . import alignment32, data31, peers32, trend32

REF = data31.ROOT / 'reports/lifeguard_external_transfer_results'
OUT = data31.ROOT / 'reports/lifeguard_rul_transfer_results'
PRIMARY = ('SDU', 'Tongji')
ORDER = (*PRIMARY, 'Tongji1', 'HNEI', 'Tongji025')
FIELDS = ['cell_id','raw_cycle','observed_soh_pct','charge_C','v0','v_end','tcv',
          'qcv','rest299','dc390','dc350','dc280']


def inputs():
    """Keep all Notebook 31 battery roles. Add two prespecified protocol groups."""
    old = pd.read_csv(REF/'manifest.csv')
    batches = []
    records = []
    for ds in ORDER:
        source = 'Tongji' if ds.startswith('Tongji') else ds
        with ZipFile(data31.DATA/f'{source}.zip') as z:
            if ds in PRIMARY:
                names = data31.COHORTS[ds]
            else:
                prefix = 'Tongji1_CY25-025_1--' if ds == 'Tongji025' else 'Tongji1_CY25-05_1--'
                names = sorted(Path(f).stem for f in z.namelist() if f.endswith('.pkl')
                               and (ds == 'HNEI' or Path(f).stem.startswith(prefix)))
            for cell in names:
                with z.open(f'{source}/{cell}.pkl') as file:
                    raw = pickle.load(file)
                g = data31.extract(raw, ds, cell)
                del raw
                end = int(g.raw_cycle.iloc[-1])
                crossing = end if g.observed_soh_pct.iloc[-1] <= 80.000001 else np.nan
                if g.raw_cycle.duplicated().any() or not g.raw_cycle.is_monotonic_increasing:
                    raise ValueError(cell)
                batches.append(g.reindex(columns=FIELDS))
                records.append(dict(dataset=ds,cell_id=cell,last=end,eol=crossing,rows=len(g),
                                    charge_C=g.charge_C.median(),discharge_C=g.discharge_C.median()))
    manifest = pd.DataFrame(records)
    manifest['role'] = 'test'
    for ds,g in manifest.groupby('dataset'):
        choices = sorted(g.loc[g.eol.gt(100),'cell_id'])
        support = np.random.default_rng(data31.SEED).choice(choices,3,replace=False)
        manifest.loc[manifest.cell_id.isin(support),'role'] = 'support'
    idx = manifest[manifest.dataset.isin(PRIMARY)].set_index('cell_id').sort_index()
    pd.testing.assert_frame_equal(idx[['dataset','role','eol']],old.set_index('cell_id').sort_index()[
        ['dataset','role','eol']],check_dtype=False)
    if not manifest.cell_id.is_unique or len(manifest)!=85:
        raise ValueError('Unexpected battery manifest')
    return pd.concat(batches,ignore_index=True), manifest


def data_for_split(histories, group):
    support = group[group.role.eq('support')].set_index('cell_id').eol.to_dict()
    assert len(support)==3 and min(support.values())>100
    tests = group[group.role.eq('test')]
    rows = [(v.cell_id,t,v.eol) for v in tests.itertuples() for t in range(50,v.last+1,10)]
    pred = pd.DataFrame(rows,columns=['cell_id','cycle','eol'])
    pred['actual'] = pred.eol - pred.cycle
    q = list(zip(pred.cell_id,pred.cycle))
    engine = alignment32.Ensemble(histories)
    pred['mean_life'] = (np.mean(list(support.values())) - pred.cycle).clip(lower=0)
    pred['median_life'] = (np.median(list(support.values())) - pred.cycle).clip(lower=0)
    pred['trend'] = trend32.predict(histories,support,q)
    pred['peer_grid'] = peers32.predict(histories,support,q)
    pred['zero_frozen'] = engine.predict({},q,guard=False)
    pred['zero'] = engine.predict({},q)
    pred['few_unbounded'] = engine.predict(support,q,limit=False)
    pred['few'] = engine.predict(support,q)
    pred['ensemble'] = engine.forecast(support,q)
    values = pred.iloc[:,4:].to_numpy()
    assert np.isfinite(values).all() and (values>=0).all()
    return pred, support


def replay(histories,pred,support):
    """For every issue remove all query records from that cycle onward and re-predict."""
    count = 0
    for t,g in pred.groupby('cycle'):
        known = {k:histories[k] for k in support}
        for k in g.cell_id:
            f = histories[k]
            known[k] = f[f.raw_cycle<t]
        model = alignment32.Ensemble(known)
        q = [(c,t) for c in g.cell_id]
        for col,s in [('few',support),('zero',{})]:
            np.testing.assert_allclose(model.predict(s,q),g[col],rtol=0,atol=1.e-7)
        np.testing.assert_allclose(model.forecast(support,q),g.ensemble,rtol=0,atol=1.e-7)
        count += len(q)
    return count


def rotations(histories,group):
    """Same model for every choice of three whole support batteries."""
    eligible = group[group.eol.gt(100)].set_index('cell_id').eol.to_dict()
    engine = alignment32.Ensemble(histories)
    result = []
    for support_ids in combinations(sorted(eligible),3):
        support = {c:eligible[c] for c in support_ids}
        q = [(c,t) for c in eligible if c not in support for t in range(50,int(eligible[c]),10)]
        keys,age = map(np.array,zip(*q))
        y = np.array([eligible[k] for k in keys])-age
        zero, few = engine.predict({},q), engine.predict(support,q)
        combo = engine.forecast(support,q,aligned=few,zero=zero)
        err = np.abs(np.column_stack((zero,few,combo,
                    np.maximum(0.,np.mean(list(support.values()))-age))) - y[:,None])
        _, first, counts = np.unique(keys,return_index=True,return_counts=True)
        # Each cell's query block is contiguous. Preserve row order for reduceat.
        order = np.argsort(first)
        macro = (np.add.reduceat(err,first[order],axis=0)/counts[order,None]).mean(axis=0)
        for name,vals in [('rolling',macro),('at50',err[age==50].mean(0)),('at100',err[age==100].mean(0))]:
            result.append(dict(support='|'.join(support_ids),window=name,zero=vals[0],
                               few=vals[1],ensemble=vals[2],mean_life=vals[3]))
    return pd.DataFrame(result)


def metrics(pred):
    rows, detail = [], []
    paired = pred[pred.actual>0]
    for ds,g in paired.groupby('dataset',sort=False):
        for cut,part in [('rolling',g),('at50',g[g.cycle==50]),('at100',g[g.cycle==100]),
                         ('last50',g[g.actual<=50]),('last20',g[g.actual<=20])]:
            for method in ('zero31','few31','mean_life','median_life','trend','peer_grid',
                           'zero_frozen','zero','few_unbounded','few','ensemble'):
                if part[method].isna().all():
                    continue
                assert part[method].notna().all()
                d = part[method]-part.actual
                a = d.abs()
                by = a.groupby(part.cell_id)
                per = by.mean()
                worst = part.loc[a.idxmax()]
                rows.append(dict(dataset=ds,window=cut,model=method,cells=len(per),rows=len(a),
                    mae=per.mean(),pooled=a.mean(),maximum=a.max(),bias=d.groupby(part.cell_id).mean().mean(),
                    p90=a.quantile(.9),worst_cell=worst.cell_id,worst_cycle=worst.cycle,
                    life_normalized_pct=100*(a/part.eol).groupby(part.cell_id).mean().mean()))
                for c,mae in per.items():
                    detail.append(dict(dataset=ds,window=cut,model=method,cell_id=c,
                                       mae=mae,maximum=by.max()[c]))
    return pd.DataFrame(rows),pd.DataFrame(detail)


def compare(pred):
    old = pd.read_csv(REF/'rul_predictions.csv').query("role=='test'")
    cols = ['dataset','cell_id','cycle']
    ref = old[cols+['zero','few']].rename(columns={'zero':'zero31','few':'few31'})
    pred = pred.merge(ref,on=cols,how='left',validate='1:1')
    sub = pred[pred.dataset.isin(PRIMARY)].sort_values(cols)
    assert len(sub)==len(old) and sub.few31.notna().all()
    np.testing.assert_allclose(sub.actual,old.sort_values(cols).actual,equal_nan=True)
    return pred


def run(out=OUT):
    print('Reading raw cycling data',flush=True)
    histories,manifest = inputs()
    return evaluate(histories,manifest,Path(out))


def evaluate(data,manifest,out=OUT):
    from . import report32
    predictions, splits = [], []
    checked = {}
    for ds in ORDER:
        group = manifest[manifest.dataset.eq(ds)]
        h = dict(list(data.loc[data.cell_id.isin(group.cell_id),FIELDS].groupby('cell_id')))
        print(f'{ds} | paired forecasts and prefix checks',flush=True)
        p, support = data_for_split(h,group)
        checked[ds] = replay(h,p,support)
        predictions.append(p.assign(dataset=ds))
        print(f'{ds} | rotating three-cell calibration sets',flush=True)
        splits.append(rotations(h,group).assign(dataset=ds))
    pred = compare(pd.concat(predictions,ignore_index=True))
    scores,per_cell = metrics(pred)
    rotation = pd.concat(splits,ignore_index=True)
    assert checked and sum(checked.values())==len(pred)
    assert len(rotation)==3*(680+56+680+364+20)
    for ds,g in rotation[rotation.window.eq("rolling")].groupby("dataset"):
        selected = manifest[(manifest.dataset==ds)&manifest.role.eq("support")]
        trio = "|".join(sorted(selected.cell_id))
        for key in ("zero","few","ensemble","mean_life"):
            expected = scores[(scores.dataset==ds)&(scores.window=="rolling")&(scores.model==key)]
            np.testing.assert_allclose(g.loc[g.support.eq(trio),key].item(),expected.mae.item())
    # Reproduce each primary comparison from the independent score calculation.
    old = pd.read_csv(REF/'metrics.csv').query("window=='rolling'")
    for row in old[old.method.isin(['few','zero'])].itertuples():
        rec = scores[(scores.dataset==row.dataset)&(scores.window=='rolling')&(scores.model==row.method+'31')].iloc[0]
        np.testing.assert_allclose([rec.mae,rec.maximum,rec.rows],[row.mae,row.maximum,row.rows],rtol=1.e-6)
    config = dict(seed=data31.SEED, shots=3,anchor=alignment32.source_anchor(),
                  prefix_checks=checked,numpy=np.__version__,pandas=pd.__version__)
    tables = dict(manifest=manifest, predictions=pred,metrics=scores,per_cell=per_cell,rotations=rotation)
    out.mkdir(parents=True,exist_ok=True)
    for name,table in tables.items():
        table.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    report32.write(out,scores,rotation,per_cell)
    with ZipFile(out.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for name in [*(k+'.csv' for k in tables),'overview.png','summary.md','config.json']:
            z.write(out/name,name)
    print('Saved',out,flush=True)
    return scores


if __name__ == '__main__':
    run()
