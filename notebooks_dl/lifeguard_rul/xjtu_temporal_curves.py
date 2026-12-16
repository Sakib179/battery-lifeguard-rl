"""Exploratory curve-shape regression for fixed-rate XJTU cells.

Each curve view is fit independently. Reliability comes exclusively from
leave-one-cell-out regressions inside the outer training cohort.
"""
import numpy as np
from .xjtu_rul_prognostics import load_raw_cell


def sample(row):
    """Use fixed physical axes. No scale depends on a future capacity."""
    t,i,v,q,d=(np.asarray(row[key],float) for key in (
        'time_in_s','current_in_A','voltage_in_V','charge_capacity_in_Ah','discharge_capacity_in_Ah'))
    def part(mask,x,y,grid):
        if mask.sum()<10:
            return np.full(len(grid),np.nan)
        ix=np.argsort(x[mask])
        return np.interp(grid,x[mask][ix],y[mask][ix],left=np.nan,right=np.nan)
    # Completed cycles only. Use CC, CV and constant-current discharge regions.
    cc=i>3.5
    cv=(v>=4.18)&(i>.11)&(i<3.4)
    dis=i<-1.8
    return np.stack([
        part(cc,q,v,np.linspace(.10,1.40,24)),
        part(cv,np.log(i.clip(.01)),q,np.log(np.geomspace(.22,3.,24))),
        part(cv,np.log(i.clip(.01)),t,np.log(np.geomspace(.22,3.,24))),
        part(dis,d,v,np.linspace(.10,1.50,24)),
        part(dis,v,d,np.linspace(3.2,3.95,24)),
    ])


def build(root,cells):
    curves={}
    for cid,cell in cells.items():
        if cell['batch']!='3C': continue
        raw=load_raw_cell(cid,root)
        x=np.full((151,5,24),np.nan)
        for r in raw['cycle_data']:
            k=int(r['cycle_number'])
            if 1<=k<=150:
                x[k]=sample(r)
        del raw
        curves[cid]=x
    return curves


def _summary(x,t):
    # Reliable shape, absolute level and within-cell drift are separate views.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        start=np.nanmedian(x[5:16],axis=0)
        early=np.nanmedian(x[35:50],axis=0)
        current=np.nanmedian(x[t-15:t],axis=0)
        bands=[]
        for block in (early,early-start,current,current-start):
            for curve in block:
                bands.append(curve)
                # Adjacent differences across wider intervals resist digitization noise.
                bands.append(curve[4:]-curve[:-4])
    return bands


def _views(values,y,n):
    """Vectorized leave-one-cell-out scoring of the training set only."""
    # shape [groups, samples, width]
    x=np.asarray(values,float).transpose(1,0,2)
    def model(fit,score):
        a=x[:,fit]
        z=x[:,score]
        good=np.isfinite(a)
        mean=np.nansum(a,axis=1)/np.maximum(1,good.sum(1))
        a=np.nan_to_num(a-mean[:,None])
        z=np.nan_to_num(z-mean[:,None])
        sd=a.std(1)
        valid=(good.mean(1)>.8)&(sd>1.e-7)
        scale=np.maximum(sd,1.e-7)[:,None]
        a=np.clip(a/scale,-4,4)*valid[:,None]
        z=np.clip(z/scale,-4,4)*valid[:,None]
        w=np.maximum(valid.sum(1),1)[:,None,None]
        K=a@a.transpose(0,2,1)/w
        L=z@a.transpose(0,2,1)/w
        yy=y[fit]
        center=yy.mean()
        alpha=np.linalg.solve(K+.30*np.eye(len(yy)),np.broadcast_to(
            (yy-center)[None,:,None],(len(a),len(yy),1)))
        return center+(L@alpha).squeeze(-1)
    idx=np.arange(n)
    preds=model(idx,np.arange(n,x.shape[1]))
    loo=np.hstack([model(idx[idx!=i],[i]) for i in idx])
    return preds,loo


def predict(curves,cells,train,queries,baseline):
    """Keep the existing low-rate baseline and add electrical evidence at 3C."""
    if set(train).intersection(c for c,_ in queries):
        raise ValueError('Training/query overlap')
    ids=[c for c in train if c in curves]
    y=np.array([cells[c]['eol'] for c in ids])
    hist={}
    for t in range(50,min(151,int(y.min())),10):
        test=sorted(set(cid for cid,age in queries if cid in curves and age>=t))
        if not test: break
        features=[_summary(curves[c],t) for c in ids+test]
        p,l=zip(*[_views([r[j::2] for r in features],y,len(ids)) for j in (0,1)])
        p,l=np.vstack(p),np.vstack(l)
        # Penalize views with high out-of-cell bias, shrink to a
        # distributed weighting rather than taking a single winner.
        error=abs(l-y)
        risk=error.mean(1)+.3*error.max(1)
        weights=np.exp(-5*(risk/risk.min()-1))
        age_prediction=np.average(p,weights=weights,axis=0)
        for c,value in zip(test,age_prediction):
            hist.setdefault(c,[]).append((t,value))
    estimate=np.array(baseline,copy=True,dtype=float)
    for i,(cid,t) in enumerate(queries):
        if cid not in curves: continue
        ages,values=np.array([(a,p) for a,p in hist[cid] if a<=t]).T
        rul=max(0.,np.average(values,weights=np.exp2((ages-ages.max())/30.))-t)
        soh=np.median([cells[cid]['cycles'][j]['soh'] for j in range(t-3,t)])
        gain=.5/(1+np.exp((92-soh)/1.5))
        estimate[i]+=gain*(rul-estimate[i])
    return estimate
