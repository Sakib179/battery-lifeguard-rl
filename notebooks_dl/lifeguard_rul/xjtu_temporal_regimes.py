"""Exploratory protocol model. Fixed before fitting this extension.
Clusters of early polarization can share operating conditions. Fit a global
regression with an additional within-cluster component, shrunk on small groups.
The narrow 2C regime retains the original GP. No cluster uses held-out cells.
"""
from functools import lru_cache
import numpy as np
from .xjtu_temporal_gp import predict as gp_predict

def _profile(cell,t,cc):
    rows=cell['cycles']
    def med(key,a,b):
        x=[rows[k][key] for k in range(a,b+1) if key in rows.get(k,{})]
        return np.median(x) if x else np.nan
    # Voltage at fixed throughput and average discharge voltage capture
    # polarization changes between runs. Charging and discharge are offset.
    keys=['dt_cv_05_02','q_cv_ratio','i_cv_180','t_cv_05','i_cv_600','cv_frac',
          'vc_q07','dt_40_41','dq_40_418','v_chg_start',
          'v_mean','ir_s','soh','r4_end','r4_slow','dq_32_34']
    def window(end):
        return np.array([med(k,end-10+int(cc and i<10),end-1+int(cc and i<10)) for i,k in enumerate(keys)])
    start,formed,now=window(16),window(50),window(t)
    return np.r_[formed,formed-start,now-formed,now]


def _estimate(x,y,z):
    # Protocol-aligned kernels. Select feature group reliability by refitting
    # on each training-only leave-one-cell-out sample with its own transforms.
    def fit(raw,label,query):
        mu=np.nanmean(raw,axis=0)
        sd=np.nanstd(raw,axis=0)
        def scale(a):
            return np.clip(np.nan_to_num((a-mu)/np.maximum(sd,1e-6)),-4.,4.)
        x,z=scale(raw),scale(query)
        # One-dimensional polarization split at largest gap between supported groups.
        v=x[:,6]-x[:,10]
        vs=np.sort(v)
        cut=np.argmax(np.diff(vs)[1:-1])+1
        thresh=(vs[cut]+vs[cut+1])/2
        cx=(v>thresh).astype(float)
        cz=(z[:,6]-z[:,10]>thresh).astype(float)
        pred=[]
        for ix in ([0,1,16+9,16+13],[0,1,2,3,4,5],[0,1,6,10,11,12],
                   [16,17,18,19,20,25,29],[32,33,34,35,36,44,45,46],
                   [48,49,50,51,52,53],[0,1,2,3,25,29,32,33,35,44]):
            a=x[:,ix]
            b=z[:,ix]
            def gram(features,cl):
                cov=features@a.T/len(ix)
                same=(cl[:,None]==cx[None,:])
                return cov+.8*same*(1+cov)
            beta=np.linalg.solve(gram(a,cx)+.12*np.eye(len(x)),label-label.mean())
            pred.append(label.mean()+gram(b,cz)@beta)
        return np.array(pred).T
    loo=np.vstack([fit(np.delete(x,i,0),np.delete(y,i),x[i:i+1]) for i in range(len(y))])
    err=abs(loo-y[:,None])
    score=err.mean(0)+.25*err.max(0)
    weights=np.exp(-4*(score/score.min()-1))
    return np.average(fit(x,y,z),axis=1,weights=weights)


def predict(cache,train,queries,cc=True):
    if set(train).intersection(c for c,_ in queries):
        raise ValueError('Overlapping train and test')
    cells=cache.cells
    result=gp_predict(cache,train,queries,cc)['E0'].copy()
    ids=[c for c in train if cells[c]['batch']=='3C' and cells[c]['status']=='observed']
    test=sorted(set(c for c,_ in queries if cells[c]['batch']=='3C'))
    if not test:
        return result
    labels=np.asarray([cells[c]['eol'] for c in ids],float)
    hist={c:[] for c in test}
    for age in range(50, min(int(labels.min()),131),10):
        targets=[c for c in test if any(k==c and t>=age for k,t in queries)]
        if not targets:
            break
        x=np.stack([_profile(cells[c],age,cc) for c in ids+targets])
        # The first anchor has no change since formation, so the change-only
        # regressions shrink to the training mean at that age.
        est=_estimate(x[:len(ids)],labels,x[len(ids):])
        for c,p in zip(targets,est):
            hist[c].append((age,p))
    for i,(cid,t) in enumerate(queries):
        if cid not in hist: continue
        ages,pred=np.asarray([(a,p) for a,p in hist[cid] if a<=t]).T
        prior=max(0.,np.average(pred,weights=np.exp2((ages-ages.max())/35.))-t)
        s=cache.state(cid,t)['soh_curr']
        weight=.75/(1+np.exp((91.-s)/1.5))
        result[i]=(1-weight)*result[i]+weight*prior
    return result
