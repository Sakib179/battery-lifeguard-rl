"""Locked predictions, new archive transfer and matched baseline comparisons."""
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
import torch
import xgboost
from . import benchmark33 as b, baselines37 as base, transfernn33 as nn, alignment32
from .jackknife34 import OUT as SOURCE

OUT=b.ROOT/'reports/lifeguard_validation37'
NEW=('CALCE','MICH')
METHODS=['Proposed','Reference mean',*base.MODELS]


def extract():
    records=[]
    rejects=[]
    for ds in NEW:
        with b.ZipFile(b.data31.DATA/f'{ds}.zip') as archive:
            for path in sorted(archive.namelist()):
                if not path.endswith('.pkl'):
                    continue
                cid=path.split('/')[-1][:-4]
                with archive.open(path) as f:
                    raw=pickle.load(f)
                try:
                    g=b.data31.extract(raw,ds,cid)
                except ValueError as exc:
                    rejects.append((ds,cid,str(exc)))
                    continue
                finally:
                    del raw
                if g.observed_soh_pct.iloc[-1]>80.000001 or g.raw_cycle.iloc[-1]<=100:
                    rejects.append((ds,cid,'No eligible measured endpoint'))
                    continue
                records.append(g)
    pd.DataFrame(rejects,columns=['dataset','cell_id','reason']).to_csv(OUT/'exclusions.csv',index=False)
    return pd.concat(records,ignore_index=True)


def histories(data):
    h={}
    for c,g in data.groupby('cell_id'):
        g=g.sort_values('raw_cycle').copy()
        assert g.raw_cycle.is_unique
        g[base.SIGNALS]=g[base.SIGNALS].ffill()
        h[c]=g
    return h


def proposed(h,refs,pairs,replay=False):
    assert len(refs)==3 and set(refs).isdisjoint(c for c,t in pairs)
    model=nn.fit({k:h[k] for k in refs},refs)
    fixed,trained=model.predict_pair(h,pairs)
    if replay:
        for age in sorted({t for c,t in pairs}):
            take=[i for i,(_,t) in enumerate(pairs) if t==age]
            q=[pairs[i] for i in take]
            short={c:h[c][h[c].raw_cycle<age] for c,t in q}
            np.testing.assert_allclose(model.predict_pair(short,q),(fixed[take],trained[take]),atol=1e-7,rtol=0)
    return .75*fixed+.25*trained,fixed,trained


def compare(h,refs,q):
    assert not set(q.cell_id).intersection(refs)
    train=[(c,t) for c,l in refs.items() for t in range(50,int(l),10)]
    test=list(zip(q.cell_id,q.cycle))
    def design(keys):
        return np.stack([base.sequence(h[c],t) for c,t in keys])
    y=np.array([refs[c]-t for c,t in train])
    count=pd.Series([c for c,t in train]).value_counts()
    w=np.array([1/count[c] for c,t in train])
    result=base.predict(design(train),y,design(test),w/w.mean())
    result['Reference mean']=np.maximum(np.mean(list(refs.values()))-q.cycle,0)
    return q.assign(**result)


def score(d,methods):
    rows=[]
    rng=np.random.default_rng(37)
    for ds,g in d.groupby('dataset',sort=False):
        cells,inv=np.unique(g.cell_id,return_inverse=True)
        boot=rng.integers(len(cells),size=(2000,len(cells)))
        y=g.truth.to_numpy()
        assert (y>0).all()
        def macro(v):
            return np.bincount(inv,weights=v)/np.bincount(inv)
        reference=macro(abs(g.Proposed.to_numpy()-y))
        for name in methods:
            e=abs(g[name].to_numpy()-y)
            assert np.isfinite(e).all()
            a=macro(e)
            ci=np.percentile(a[boot].mean(1),[2.5,97.5])
            diff=np.percentile((a-reference)[boot].mean(1),[2.5,97.5])
            rows.append(dict(dataset=ds,model=name,cells=len(cells),rows=len(y),mae=a.mean(),
                lower=ci[0],upper=ci[1],pooled=e.mean(),maximum=e.max(),rmse=np.sqrt(np.mean(e**2)),
                rul_mape=100*np.mean(e/y),eol_mape=100*np.mean(e/(y+g.cycle.to_numpy())),
                r2=1-np.sum(e**2)/np.sum((y-y.mean())**2),gap=a.mean()-reference.mean(),
                gap_lower=diff[0],gap_upper=diff[1]))
    return pd.DataFrame(rows)


def run(x=None,external=None,new=None):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    file=SOURCE/'final36_forecasts.csv'
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    frozen=pd.read_csv(file).rename(columns={'forecast':'Proposed'})
    m=pd.read_csv(b.EXTERNAL/'manifest.csv')
    if x is None:
        x=b.signals30.build()
    if external is None:
        external=b.load_external(m)
    if new is None:
        new=extract()
    hx=histories(x.assign(raw_cycle=x.cycle))
    he=histories(external)
    hn=histories(new)
    assert set(hn).isdisjoint(set(he)|set(hx))
    output=[]
    splits=[]
    xq=frozen.query("dataset=='XJTU'")
    for fold,g in xq.groupby('fold'):
        tr=xq[xq.fold!=fold].drop_duplicates('cell_id')
        refs=dict(zip(tr.cell_id,tr.truth+tr.cycle))
        output.append(compare(hx,refs,g))
        splits.extend(('XJTU',int(fold),c) for c in refs)
    for ds,g in frozen.query("dataset!='XJTU'").groupby('dataset'):
        refs=m[(m.dataset==ds)&(m.role=='support')].set_index('cell_id').eol.to_dict()
        assert len(refs)==3
        output.append(compare(he,refs,g))
        splits.extend((ds,0,c) for c in refs)
    sensitivity=[]
    for ds in NEW:
        keys=sorted(new.loc[new.dataset==ds,'cell_id'].unique())
        life={k:int(hn[k].raw_cycle.iloc[-1]) for k in keys}
        chosen=np.random.default_rng(37).choice(keys,3,replace=False)
        refs={k:life[k] for k in chosen}
        pairs=[(c,t) for c in keys if c not in refs for t in range(50,life[c],10)]
        pred,fixed,trained=proposed(hn,refs,pairs,True)
        q=pd.DataFrame(pairs,columns=['cell_id','cycle'])
        q['truth']=q.cell_id.map(life)-q.cycle
        q=q.assign(dataset=ds,Proposed=pred,fixed=fixed,trained=trained)
        output.append(compare(hn,refs,q))
        splits.extend((ds,0,c) for c in refs)
        sensitivity.extend(shots(hn,life,ds))
    d=pd.concat(output,ignore_index=True)
    assert not d.duplicated(['cell_id','cycle']).any()
    assert digest==hashlib.sha256(file.read_bytes()).hexdigest()
    scores=score(d,METHODS)
    ablations=score(d[d.dataset.isin(NEW)],['Proposed','fixed','trained'])
    pd.DataFrame(splits,columns=['dataset','fold','reference']).to_csv(OUT/'splits.csv',index=False)
    for name,table in [('predictions',d),('metrics',scores),('attention_ablation',ablations),
                       ('sensitivity',pd.DataFrame(sensitivity))]:
        table.to_csv(OUT/f'{name}.csv',index=False)
    (OUT/'config.json').write_text(json.dumps(dict(seed=37,sha256=digest,torch=torch.__version__,
        xgboost=xgboost.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
    print(scores.pivot(index='dataset',columns='model',values='mae').round(2).to_string())


@torch.no_grad()
def fixed_attention(h,refs,pairs):
    """Vary bank size without changing N33 code or learning new weights."""
    assert set(refs).isdisjoint(k for k,_ in pairs)
    starts,keys,lags,values=[],[],[],[]
    for c,life in refs.items():
        curve=nn._smooth(h[c].loc[h[c].raw_cycle<=life,nn.FIELDS].to_numpy(float))
        times=np.linspace(8.,life,nn.STATES)
        starts.append(nn._read(curve,[8,43]))
        key=nn._read(curve,times)
        keys.append(key)
        lags.append(nn._read(curve,np.maximum(8.,key[:,0]-19.)))
        values.append(life-times)
    bank=(np.stack(starts,axis=1),np.stack(keys)[None],np.stack(lags)[None],np.stack(values)[None])
    args,mask=nn._batch(h,bank,refs,pairs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(nn.SEED)
        return nn.TemporalAttention().double().eval()(*args,mask).numpy()


def shots(h,life,ds):
    counts=[0,1,3,5]+([10] if len(life)>10 else [])
    for trial in range(10):
        ids=np.random.default_rng(3700+trial).permutation(sorted(life))
        targets=ids[max(counts):]
        pairs=[(k,t) for k in targets for t in range(50,life[k],10)]
        y=np.array([life[k]-t for k,t in pairs])
        for n in counts:
            refs={k:life[k] for k in ids[:n]}
            if n:
                pred=fixed_attention(h,refs,pairs)
                if n==3:
                    np.testing.assert_allclose(pred,nn.fit(h,refs).predict(h,pairs,trained=False),atol=1e-7)
            else:
                pred=alignment32.Ensemble(h).predict({},pairs)
            err=pd.Series(abs(y-pred))
            yield dict(dataset=ds,trial=trial,shots=n,model='fixed attention' if n else 'N32 source',
                       references='|'.join(refs),targets='|'.join(targets),
                       mae=err.groupby([k for k,t in pairs]).mean().mean(),maximum=err.max())


if __name__=='__main__':
    run()
