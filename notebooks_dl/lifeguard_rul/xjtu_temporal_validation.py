"""Notebook 27. Retrospective, grouped nested validation on the fixed XJTU cohort."""
from pathlib import Path
import os
if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "lifeguard_rul"
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .xjtu_rul_prognostics import FeatureCache, CFG
from . import xjtu_temporal_features as ft
from . import xjtu_temporal_models as nets
from . import xjtu_temporal_gp as gp

ROOT=Path(__file__).resolve().parents[2]
REPORTS=ROOT/'reports'
REF=REPORTS/'lifeguard_xjtu_rul_deep_prognostics_results'
OUT=REPORTS/'lifeguard_xjtu_temporal_rul_results'
KEY=['cell_id','cycle']
KINDS=('tcn','gru','attn')
SEEDS=(42,137,2026)
LAMS=(.1,.25,.5)
EPOCHS=(20,40,60,80,100)
BASES=['E0','E1','E2','E3','trajectory']
CANDIDATES=BASES+list(KINDS)+['E7']
LABELS={'E0':'StateAwareGP','E1':'GP signed trends','E2':'GP electrical features','E3':'GP short memory',
        'tcn':'TCN','gru':'Attention GRU','attn':'TCN + attention','E7':'Tail loss','E8':'Nested selection'}


def manifest(cells):
    hist=pd.read_csv(REF/'rolling_loco_predictions.csv')
    split=pd.read_csv(REPORTS/'lifeguard_digital_twin_validation_results/cell_splits.csv')
    test=split[split.role=='test'].set_index('cell_id',verify_integrity=True)
    assert set(test.index)==set(cells) and len(cells)==23
    assert len(hist)==546 and not hist.duplicated(KEY).any()
    for i in range(1,6):
        assert set(split.query("fold==@i and role=='train'").cell_id)==set(test.index[test.fold!=i])
    # Issue forecasts on the observed grid. EOL is only used to label and score after data extraction.
    rows=[]
    for cid,cell in cells.items():
        for t in range(50,cell['last_obs']+1,10):
            rows.append([cid,t,test.loc[cid,'fold'],cell['batch'],cell['eol']])
    df=pd.DataFrame(rows,columns=KEY+['fold','batch','eol'])
    df['truth']=df.eol-df.cycle
    df=df.merge(hist[KEY+['StateAwareGP','observed_rul_cycles','fold','Notebook 11',
                          'PIDegradationNet (DL)','Hybrid PI-Transformer']],on=KEY,how='outer',
                suffixes=('','_ref'),validate='1:1')
    df['primary']=df.fold_ref.notna()
    df['eligible']=df.truth>0
    m=df.primary
    assert m.sum()==546 and df.eligible.sum()==555 and df[m].cell_id.nunique()==22
    assert (df.loc[m,'fold']==df.loc[m,'fold_ref']).all()
    assert (df.loc[m,'truth']==df.loc[m,'observed_rul_cycles']).all()
    assert (df.loc[m,'eligible']).all() and df.fold.notna().all()
    return df


def prepare(cells,df,cc=True):
    samples=[ft.window(cells[c],int(t),current_charge=cc) for c,t in df[KEY].itertuples(index=False,name=None)]
    X,C=map(np.stack,zip(*samples))
    assert X.shape==(len(df),40,32) and C.shape==(len(df),8)
    return X,C


def transform(data,fit,score,scale='robust'):
    """Fit the empirical distribution on training cells with equal mass per cell."""
    x,c=data
    _,idx,n=np.unique(fit.cell_id.values,return_inverse=True,return_counts=True)
    wt=1./n[idx]
    def norm(a,b,w):
        z=a.reshape(-1,a.shape[-1])
        out=np.zeros_like(b,dtype=float)
        for k,v in enumerate(z.T):
            good=np.isfinite(v)
            if not good.any(): continue
            u=v[good]
            weights=w[good]/w[good].sum()
            mu=np.average(u,weights=weights)
            std=np.sqrt(np.average((u-mu)**2,weights=weights))
            if std<1e-9: continue
            if scale=='robust':
                order=u.argsort()
                lo,center,hi=np.interp([.25,.5,.75],weights[order].cumsum(),u[order])
                width=max((hi-lo)/1.349,std*.1)
            else:
                center,width=mu,std
            vals=(b[...,k]-center)/width
            out[...,k]=np.where(np.isfinite(vals),vals.clip(-6,6),0.)
        return out
    both=np.r_[fit.index,score.index]
    xx=x[both].copy()
    cc=c[both].copy()
    xx[:,:,:16]=norm(x[fit.index,:,:16],xx[:,:,:16],np.repeat(wt,40))
    cc[:,2:]=norm(c[fit.index,2:],cc[:,2:],wt)
    assert np.isfinite(xx).all() and np.isfinite(cc).all()
    return xx[:len(fit)],cc[:len(fit)],fit.truth.to_numpy(),fit.cell_id.to_numpy(),xx[len(fit):],cc[len(fit):]


def metrics(y,p,ids):
    err=np.abs(np.asarray(p)-np.asarray(y))
    assert err.size and np.isfinite(err).all()
    _,ix,n=np.unique(ids,return_inverse=True,return_counts=True)
    macro=(np.bincount(ix,weights=err)/n).mean()
    worst=err.max()
    k=int(np.ceil(.1*len(err)))
    return dict(cells=len(n),rows=len(err),mae=macro,row_mae=err.mean(),maximum=worst,
                over26=int(sum(err>26)),rmse=np.sqrt(np.mean(err**2)),worst10=np.sort(err)[-k:].mean(),
                meets=bool(macro<7 and worst<=26))


def evaluate(d,methods=CANDIDATES+['E8','blend']):
    return pd.DataFrame([{'model':m,**metrics(d.truth,d[m],d.cell_id)} for m in methods])


def criterion(stats):
    return (not stats['meets'],max(stats['mae']/7,stats['maximum']/26),stats['mae'])


def queries(df):
    return list(df[KEY].itertuples(index=False,name=None))


def inner_splits(d):
    ids=d.drop_duplicates('cell_id').sort_values('cell_id')
    for a,b in StratifiedKFold(3,shuffle=True,random_state=42).split(ids,ids.batch):
        fit=d[d.cell_id.isin(ids.iloc[a].cell_id)]
        score=d[d.cell_id.isin(ids.iloc[b].cell_id)]
        assert set(fit.cell_id).isdisjoint(score.cell_id)
        yield fit,score


def choose(train,cache,data,fold,log):
    """No outer outcomes here. Choose a checkpoint from pooled inner out-of-cell predictions."""
    blocks=[]
    for fit,val in inner_splits(train):
        methods=gp.predict(cache,sorted(set(fit.cell_id)),queries(val))
        methods['trajectory']=gp.predict_trajectory(cache,sorted(set(fit.cell_id)),queries(val))
        assert set(BASES)<=set(methods)
        blocks.append((fit,val,methods,{}))
    def run(kind,scale,lam):
        for fit,val,p,args in blocks:
            if scale not in args:
                args[scale]=transform(data,fit,val,scale)
            epochs=nets.train_predict(kind,*args[scale],SEEDS[0],lam,epochs=max(EPOCHS),checkpoints=EPOCHS)
            for e,pred in epochs.items():
                p[(kind,scale,lam,e)]=pred
    actual=pd.concat([b[1] for b in blocks])
    def result(key):
        pred=np.concatenate([b[2][key] for b in blocks])
        s=metrics(actual.truth,pred,actual.cell_id)
        log.append(dict(fold=fold,config=str(key),**s))
        return criterion(s)
    ranked={m:result(m) for m in BASES}
    configs={}
    for kind in KINDS:
        for sc in (('robust','standard') if kind=='tcn' else (configs['tcn'][1],)):
            run(kind,sc,0.)
        keys=[k for k in blocks[0][2] if isinstance(k,tuple) and k[0]==kind]
        scores={k:result(k) for k in keys}
        configs[kind]=min(scores,key=scores.get)
        ranked[kind]=scores[configs[kind]]
    best=min(KINDS,key=ranked.get)
    for lam in LAMS:
        run(best,configs[best][1],lam)
    scores={k:result(k) for k in blocks[0][2] if isinstance(k,tuple) and k[2]>0}
    configs['E7']=min(scores,key=scores.get)
    ranked['E7']=scores[configs['E7']]
    pick=min(ranked,key=ranked.get)
    chosen=configs.get(pick,pick)
    # Estimate blend weights with independent inner predictions, grouping
    # correlated variants so duplicate variants do not gain aggregate weight.
    weights={}
    ids=actual.cell_id.to_numpy()
    inner={m:np.concatenate([b[2][configs.get(m,m)] for b in blocks]) for m in ranked}
    for g in ('2C','3C'):
        mask=actual.batch.to_numpy()==g
        # Loss averages per cell and downweights inputs with large errors.
        cost={}
        for m,forecast in inner.items():
            z=metrics(actual.truth.to_numpy()[mask],forecast[mask],ids[mask])
            cost[m]=z['mae']+.25*z['maximum']
        w={m:np.exp(-3*(v/min(cost.values())-1))/(4 if m.startswith('E') and m!='E7' else 1)
           for m,v in cost.items()}
        weights[g]={m:float(v/sum(w.values())) for m,v in w.items()}
    # Descriptive OOF interval only. Repeated windows are not independent samples.
    resid=abs(actual.truth.to_numpy()-np.concatenate([b[2][chosen] for b in blocks]))
    width=float(np.quantile(resid,.9,method='higher'))
    return configs,pick,width,weights


def outer(train,test,cache,data,fold,log,seeds):
    assert set(train.cell_id).isdisjoint(test.cell_id)
    configs,pick,width,weights=choose(train,cache,data,fold,log)
    predictions=gp.predict(cache,sorted(set(train.cell_id)),queries(test))
    predictions['trajectory']=gp.predict_trajectory(cache,sorted(set(train.cell_id)),queries(test))
    for name,(kind,scale,lam,e) in configs.items():
        args=transform(data,train,test,scale)
        each=np.stack([nets.train_predict(kind,*args,seed,lam,epochs=e) for seed in SEEDS])
        predictions[name]=each.mean(0)
        for seed,values in zip(SEEDS,each):
            seeds.append(test[KEY+['truth','primary']].assign(model=name,seed=seed,forecast=values,fold=fold))
    result=test.assign(**predictions,chosen=pick,E8=predictions[pick])
    result['blend']=sum(result.batch.map({g:weights[g][m] for g in weights})*result[m] for m in CANDIDATES)
    result['lower90']=(result.E8-width).clip(lower=0)
    result['upper90']=result.E8+width
    return result,dict(fold=fold,selected=pick,blend_weights=weights,half_width=width,**configs)


def run_fold(cells,fold):
    df=manifest(cells)
    train=df[df.eligible & (df.fold!=fold)]
    test=df[df.fold==fold]
    log,seeds=[],[]
    output,meta=outer(train,test,FeatureCache(cells),prepare(cells,df),fold,log,seeds)
    if not np.allclose(output.loc[output.primary,'StateAwareGP'], output.loc[output.primary,'E0'],atol=1e-7,rtol=0):
        raise AssertionError('Baseline reproduction failed')
    return output,meta,pd.DataFrame(log),pd.concat(seeds,ignore_index=True)


def fixed_test(cells):
    """Additional development-set comparison. Same historical four cells, two anchors and information cutoffs."""
    frame=manifest(cells)
    fit=frame[frame.eligible & ~frame.cell_id.isin(CFG.fixed_test_cells)]
    score=frame[frame.cell_id.isin(CFG.fixed_test_cells)&frame.cycle.isin((50,100))]
    assert fit.cell_id.nunique()==18 and len(score)==8
    all_rows=[]
    cache=FeatureCache(cells)
    for cc in (False,True):
        tr=sorted(fit.cell_id.unique())
        p=gp.predict(cache,tr,queries(score),cc)
        p['trajectory']=gp.predict_trajectory(cache,tr,queries(score),cc)
        args=transform(prepare(cells,frame,cc),fit,score,'robust')
        for kind in KINDS:
            p[kind]=nets.train_predict(kind,*args,SEEDS,0.,epochs=80)
        out=score[KEY+['truth','batch']].assign(**p,protocol='current_charge' if cc else 'completed_history')
        all_rows.append(out)
    result=pd.concat(all_rows,ignore_index=True)
    ref=pd.read_csv(REF/'early_fixed_test_predictions.csv')
    ref=ref[ref.model=='Hybrid PI-Transformer'][KEY+['protocol','predicted_rul_cycles']].rename(columns={'predicted_rul_cycles':'NB26_hybrid'})
    result=result.merge(ref,on=KEY+['protocol'],how='left',validate='1:1')
    assert result.NB26_hybrid.notna().all()
    return result


def exploratory(cells,table):
    from . import xjtu_temporal_landmarks as lm
    from . import xjtu_temporal_regimes as rg
    fc=FeatureCache(cells)
    table=table.copy()
    for i in range(1,6):
        ids=sorted(set(table.loc[(table.fold!=i)&table.eligible,'cell_id']))
        test=table[table.fold==i]
        for key,method in [('milestones',lm.predict),('regimes',rg.predict)]:
            table.loc[test.index,key]=method(fc,ids,queries(test))
    return table


def completed_anchors(cells):
    """Five-fold sensitivity study without access to any current-cycle samples."""
    frame=manifest(cells)
    data=prepare(cells,frame,False)
    cache=FeatureCache(cells)
    blocks=[]
    for fold in range(1,6):
        train=frame[frame.eligible & (frame.fold!=fold)]
        test=frame[frame.eligible & (frame.fold==fold) & frame.cycle.isin((50,100))]
        args=transform(data,train,test)
        ids=sorted(train.cell_id.unique())
        pred=gp.predict(cache,ids,queries(test),False)
        for kind in KINDS:
            pred[kind]=nets.train_predict(kind,*args,SEEDS,0.,epochs=80)
        blocks.append(test[KEY+['truth','fold','batch']].assign(**pred))
    result=pd.concat(blocks,ignore_index=True)
    assert len(result)==44 and not result.duplicated(KEY).any()
    return result


def crossfit_correction(cache,ids,test):
    """Exploratory GP bias correction using only cross-fitted training errors."""
    from sklearn.linear_model import Ridge
    def inputs(train,q):
        pred=gp.predict(cache,train,q)['E0']
        x=[]
        for (cid,t),rul in zip(q,pred):
            st=cache.state(cid,t)
            f=cache.early(cid,t,True)
            a=cache.early(cid,50,True)
            x.append([t,rul+t,st['soh_curr'],st['fr_20'],st['fr_40'],st['fade_peak'],
                      f['dt_cv_05_02_r']-a['dt_cv_05_02_r'],f['q_cv_ratio_r']-a['q_cv_ratio_r'],
                      f['cc_ah_d_re'],f['v_mean_r'],a['ir_s_e'],a['v_chg_fp_dm'],a['v_rel_fp_dm'],
                      f['i_cv_180_fp'],f['dq_32_34_r']])
        return np.asarray(x),pred
    out=np.zeros(len(test))
    for batch in ('2C','3C'):
        fit=[c for c in ids if cache.cells[c]['batch']==batch]
        blocks=[]
        for c in fit:
            end=cache.cells[c]['eol']
            q=[(c,t) for t in range(50,end,10)]
            x,prior=inputs([k for k in fit if k!=c],q)
            blocks.append((x,[end-t-r for (_,t),r in zip(q,prior)],np.full(len(q),1/len(q))))
        x,y,w=map(np.concatenate,zip(*blocks))
        m=np.average(x,axis=0,weights=w)
        s=np.maximum(np.average((x-m)**2,axis=0,weights=w)**.5,1e-6)
        model=Ridge(alpha=x.shape[1]).fit(np.clip((x-m)/s,-3,3),y,sample_weight=w)
        idx=np.flatnonzero(test.batch.values==batch)
        z,prior=inputs(fit,queries(test.iloc[idx]))
        out[idx]=np.maximum(0.,prior+model.predict(np.clip((z-m)/s,-3,3)))
    return out


def extend(cells,table,curves):
    from . import xjtu_temporal_curves as cv
    frame=exploratory(cells,table)
    fc=FeatureCache(cells)
    for fold in range(1,6):
        test=frame[frame.fold==fold]
        ids=sorted(set(frame.loc[(frame.fold!=fold)&frame.eligible,'cell_id']))
        frame.loc[test.index,'curves']=cv.predict(curves,cells,ids,queries(test),test.E0)
        frame.loc[test.index,'correction']=crossfit_correction(fc,ids,test)
    # Exploratory, defined after observing the primary outcomes. Never use a
    # battery identifier or a test residual to weight an individual prediction.
    frame['consensus']=np.where(frame.batch=='2C',frame.E0,.5*frame.E0+.25*frame.tcn+.25*frame.attn)
    return frame


def verify_prefixes(cells):
    """Replay raw charging prefixes without the current discharge or future cycles."""
    rows=[]
    for cid,cell in cells.items():
        raw=ft.nb26.load_raw_cell(cid,ROOT)
        history={}
        for row in sorted(raw['cycle_data'],key=lambda r:int(r['cycle_number'])):
            t=int(row['cycle_number'])
            if t>=50 and t%10==0:
                current=np.asarray(row['current_in_A'])
                stop=np.flatnonzero(current<-.2)
                end=int(stop[0]) if stop.size else len(current)
                prefix=dict(row)
                for k in ft._TRACE:
                    prefix[k]=row[k][:end]
                rec=ft.nb26.extract_cycle_record(prefix,cell['batch'])
                rec['charge27']=ft._charge(*(np.asarray(prefix[k],float) for k in ft._TRACE[:4]))
                clipped={'batch':cell['batch'],'cycles':{**history,t:rec}}
                for cc in [True,False]:
                    first=ft.window(cell,t,cc)
                    second=ft.window(clipped,t,cc)
                    assert all(np.array_equal(a,b,equal_nan=True) for a,b in zip(first,second))
                    assert ft.nb26.extract_early_features(clipped,t,cc)==ft.nb26.extract_early_features(cell,t,cc)
                assert ft.nb26.extract_rolling_state(clipped,t)==ft.nb26.extract_rolling_state(cell,t)
                rows.append((cid,t))
            history[t]=cell['cycles'][t]
        del raw
    assert ft.verify(cells)==2*len(rows)
    return len(rows)


def audit_rolling(cells,frame,folds):
    """Check invariance with query labels removed and query suffixes physically deleted."""
    assert len(frame)==591 and frame.primary.sum()==546 and frame.eligible.sum()==555
    assert not frame.duplicated(KEY).any() and len(folds)==5
    assert frame.truth.isna().sum()==35
    primary=frame[frame.primary]
    np.testing.assert_allclose(primary.E0,primary['StateAwareGP'],atol=1e-7,rtol=0)
    assert np.isfinite(frame[ALL]).all().all() and frame[ALL].min().min()>=0
    # Validate the entire test feature pipeline at each native query. No
    # learner receives any test label or a test-derived scaler.
    for fold in range(1,6):
        fit=sorted(frame.loc[(frame.fold!=fold)&frame.eligible,'cell_id'].unique())
        test=frame[frame.fold==fold]
        assert not set(fit).intersection(test.cell_id)
        # One additional end-to-end GP forecast per fold in isolation.
        row=test.iloc[0]
        cid,t=row.cell_id,int(row.cycle)
        clip={'batch':row.batch,'cycles':{j:r for j,r in cells[cid]['cycles'].items() if j<t}}
        clip['cycles'][t]={k:v for k,v in cells[cid]['cycles'][t].items() if k not in
                            ('soh','discharge27','qd_max','ir_s','v_mean','v_relax_dis','r4_end','r4_slow')}
        cache=FeatureCache({**{c:cells[c] for c in fit},cid:clip})
        pred=gp.predict(cache,fit,[(cid,t)])
        np.testing.assert_allclose([row[k] for k in pred],[pred[k][0] for k in pred],rtol=0,atol=1e-6)
    return verify_prefixes(cells)


ALL=CANDIDATES+['E8','blend','milestones','regimes','curves','correction','consensus']
LABELS.update(trajectory='Trajectory matching',blend='Inner weighted blend',milestones='SOH milestones',
              regimes='Polarization groups',curves='Voltage curves',correction='Cross-fitted correction',
              consensus='Exploratory GP + TCNs')


def paired(frame):
    """Paired descriptive bootstrap across whole cells, stratified by rate."""
    e=frame[ALL].sub(frame.truth,axis=0).abs().groupby([frame.batch,frame.cell_id]).mean()
    x=e.sub(e.E0,axis=0)
    rng=np.random.default_rng(42)
    reps=np.zeros((10000,len(ALL)))
    for _,g in x.groupby(level=0):
        idx=rng.integers(0,len(g),size=(len(reps),len(g)))
        reps+=g.to_numpy()[idx].sum(1)/len(x)
    lo,hi=np.quantile(reps,[.025,.975],axis=0)
    return pd.DataFrame(dict(model=ALL,delta=x.mean().values,low=lo,high=hi,
                             improved=(x< -1e-6).sum().values,worse=(x>1e-6).sum().values))


def tables(frame,seedrows,fixed,completed,multi):
    d=frame[frame.primary]
    by_model=evaluate(d,ALL)
    boot=paired(d)
    rate=[]
    for stage,subset in [('matched',d),('all_positive',frame[frame.eligible]),
                         ('cycle50',d[d.cycle==50]),('cycle100',d[d.cycle==100]),
                         ('cycles50_90',d[d.cycle<100]),('cycles100_180',d[d.cycle.between(100,180)]),
                         ('cycles190plus',d[d.cycle>180]),('final50',d[d.truth<=50])]:
        for group,part in [('All',subset),*subset.groupby('batch')]:
            rate.append(evaluate(part,ALL).assign(stage=stage,batch=group))
    cell=[]
    for cid,g in d.groupby('cell_id'):
        scores=evaluate(g,ALL).assign(cell_id=cid,batch=g.batch.iloc[0])
        scores['max_at_cycle']=[g.loc[(g[k]-g.truth).abs().idxmax(),'cycle'] for k in ALL]
        scores['bias']=[(g[k]-g.truth).mean() for k in ALL]
        scores['E8_coverage90']=g.truth.between(g.lower90,g.upper90).mean()
        cell.append(scores)
    per_seed=[dict(seed=s,model=m,**metrics(g.truth,g.forecast,g.cell_id))
              for (s,m),g in seedrows[seedrows.primary].groupby(['seed','model'])]
    other=[]
    for (proto,t),g in fixed.groupby(['protocol','cycle']):
        other.append(evaluate(g,['NB26_hybrid']+BASES+list(KINDS)).assign(study='fixed_four',protocol=proto,cycle=t))
    for t,g in completed.groupby('cycle'):
        other.append(evaluate(g,BASES[:4]+list(KINDS)).assign(study='completed_22',protocol='completed_history',cycle=t))
    for b,g in [('All',multi),*multi.groupby('batch')]:
        other.append(evaluate(g,['StateAwareGP','Hybrid PI-Transformer']+list(KINDS)).assign(
            study='multi_46',protocol=b,cycle='pooled'))
    return dict(metrics=by_model,bootstrap=boot,slices=pd.concat(rate),per_cell=pd.concat(cell),
                seed_scores=pd.DataFrame(per_seed),secondary_metrics=pd.concat(other))


def _report(scores,paired_scores,slices,secondary):
    m=scores.set_index('model')
    base,choice=m.loc['E0'],m.loc['E8']
    targets=scores.loc[scores.meets,'model'].tolist()
    b=paired_scores.set_index('model').loc['consensus']
    lines=[
        '# Notebook 27 • XJTU remaining life',
        '',
        f'**{"Targets met by " + ", ".join(targets) if targets else "No rolling model met both targets."}** '
        'The two conditions are battery-balanced MAE below 7 cycles and largest absolute error at most 26 cycles.',
        '',
        '## Primary comparison',
        '',
        'The five historical outer folds contain 22 scored cells and one right-censored cell. '
        'The main test uses 546 matched predictions at ten-cycle intervals starting at cycle 50. '
        'Each cell receives the same weight for MAE. The maximum covers all individual errors.',
        '',
        '| Method | MAE | Maximum | Above 26 | Worst 10% mean |',
        '|---|---:|---:|---:|---:|']
    for key,r in m.iterrows():
        lines.append(f'| {LABELS[key]} | {r.mae:.3f} | {r.maximum:.3f} | {r.over26:.0f} | {r.worst10:.3f} |')
    lines.extend([
        '', '## Interpretation','',
        f'The nested selector scored {choice.mae:.2f} MAE and {choice.maximum:.2f} maximum. '
        f'The original GP scored {base.mae:.2f} and {base.maximum:.2f}.',
        '',
        'After reviewing initial results, we tested SOH milestones, polarization groups, raw voltage curves, '
        'cross-fitted GP bias correction and a fixed combination. These five analyses are exploratory. '
        'The combination keeps the GP prediction at 2C and averages the GP (50%), TCN (25%) and '
        'attention TCN (25%) at 3C. It uses no per-battery exceptions. '
        f'The paired difference from the GP was {b.delta:+.2f} cycles '
        f'with a descriptive 95% battery bootstrap range of {b.low:+.2f} to {b.high:+.2f}. '
        'This range ignores model selection and training variability.',
        '',
        '| Exploratory combination | Cells | Rows | MAE | Maximum |',
        '|---|---:|---:|---:|---:|'])
    for _,r in slices[slices.model=='consensus'].iterrows():
        if r.batch=='All' or r.stage=='matched':
            lines.append(f'| {r.stage} • {r.batch} | {r.cells} | {r.rows} | {r.mae:.3f} | {r.maximum:.3f} |')
    lines.extend(['','## Separate comparisons','',
        'These secondary experiments use robust scaling, three seeds and 80 fixed epochs. '
        'The four historical test cells had already informed earlier development. '
        'The mixed-protocol comparison uses 46 cells across five known protocols and published labels for R2.5, R3 and RW. '
        'The row-weighted MAE column matches the earlier pooled aggregation.','',
        '| Study | Input or group | Cycle | Model | MAE | Row MAE | Maximum |',
        '|---|---|---|---|---:|---:|---:|'])
    for _,r in secondary.iterrows():
        if r.study=='multi_46' and r.protocol!='All': continue
        lines.append(f'| {r.study} | {r.protocol} | {r.cycle} | {LABELS.get(r.model,r.model)} | {r.mae:.3f} | {r.row_mae:.3f} | {r.maximum:.3f} |')
    lines.extend(['','## Reproduction and scope','',
        'Open notebooks_dl/27-xjtu-temporal-rul.ipynb for the saved results. Set RUN_MODE to full and run all cells to retrain. '
        'The script notebooks_dl/lifeguard_rul/xjtu_temporal_validation.py also runs the entire study with Python.',
        '',
        'One operating cycle starts at index 1. The event is the first valid reference discharge at or below '
        '1.60 Ah. A prediction at t uses completed discharges through t−1 and, when enabled, the charge at t. '
        'We retain all measured capacity fluctuations. Cell 2C-4 contributes forecasts without point errors. '
        'The all-positive audit adds eight near-EOL checkpoints and one charge flagged in the historical benchmark. '
        'Intervals apply only to the nested selector and use inner residuals. Coverage is descriptive. '
        'All comparisons are retrospective. Independent validation requires new compatible batteries.',
        '', '![Measured trajectories and error distribution](05_cohort.png)', '', '![Model comparison](01_models.png)', '', '![Battery comparison](02_batteries.png)',
        '', '![Four trajectories](03_traces.png)', '', '![Training checkpoints](04_learning.png)',''])
    return '\n'.join(lines)


def export(cells,folds,fixed,completed,multi,curves,out=OUT):
    from . import xjtu_temporal_plots as plots
    from importlib.metadata import version
    import zipfile
    out=Path(out)
    frame=extend(cells,pd.concat([a[0] for a in folds],ignore_index=True),curves)
    count=audit_rolling(cells,frame,folds)
    seedrows=pd.concat([a[3] for a in folds],ignore_index=True)
    for k,g in seedrows.groupby('model'):
        forecasts=g.groupby(KEY).forecast.mean()
        np.testing.assert_allclose(forecasts.sort_index(),frame.set_index(KEY)[k].sort_index(),atol=1.e-7,rtol=0)
    scores=tables(frame,seedrows,fixed,completed,multi)
    out.mkdir(exist_ok=True,parents=True)
    files=[]
    for name,table in dict(predictions=frame,inner_scores=pd.concat([a[2] for a in folds]),
                           seed_predictions=seedrows,completed=completed,fixed_test=fixed,
                           multiprotocol=multi,**scores).items():
        path=out/(name+'.csv')
        table.to_csv(path,index=False)
        files.append(path)
    config=dict(outer_folds=[a[1] for a in folds],seeds=SEEDS,inner_seed=SEEDS[0],
                inner_folds=3,epochs=EPOCHS,tail_weights=LAMS,raw_prefixes=count,
                input_modes_checked=2,channels=ft.CHANNELS,context=ft.CONTEXT,
                secondary_epochs=80,scoring='macro MAE < 7 and global maximum <= 26',
                primary_count=int(frame.primary.sum()),extra_analysis=ALL[-5:],
                reference_sha256=hashlib.sha256((REF/'rolling_loco_predictions.csv').read_bytes()).hexdigest(),
                packages={k:version(k) for k in ('numpy','pandas','torch','scikit-learn','matplotlib')},
                code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             [*sorted(Path(__file__).parent.glob('xjtu_temporal_*.py')),Path(ft.nb26.__file__)]})
    (out/'run_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (out/'summary.md').write_text(_report(scores['metrics'],scores['bootstrap'],scores['slices'],
                                         scores['secondary_metrics']),encoding='utf-8')
    files.append(plots.plot_cohort(cells,frame[frame.primary],out))
    files.extend([out/'summary.md',out/'run_config.json',*plots.draw(out)])
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file,file.name)
    return scores['metrics']


def run(out=OUT):
    """Foreground training. No parallel workers, external services or GPU required."""
    from . import xjtu_temporal_curves as cv
    from . import xjtu_temporal_transfer as transfer
    start=time.monotonic()
    cells=ft.build(ROOT)
    folds=[]
    for fold in range(1,6):
        folds.append(run_fold(cells,fold))
        print(f'Outer fold {fold}/5 complete after {time.monotonic()-start:.0f}s',flush=True)
    fixed=fixed_test(cells)
    completed=completed_anchors(cells)
    multi=transfer.run(cells|transfer.extra(ROOT))
    return export(cells,folds,fixed,completed,multi,cv.build(ROOT,cells),out)


if __name__=='__main__':
    print(run().to_string(index=False))
