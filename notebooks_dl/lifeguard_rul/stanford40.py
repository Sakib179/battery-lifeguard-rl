"""Stanford 22-cell supervised transfer using charge taper and voltage drift."""
from pathlib import Path
import pickle
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from .transfer40 import series, OUT, ROOT


def signature(c):
    i,v,q,d,t=[np.asarray(c[k]) for k in ('current_in_A','voltage_in_V','charge_capacity_in_Ah',
                                         'discharge_capacity_in_Ah','time_in_s')]
    a,b=i>.005,i<-.05
    cc=np.flatnonzero(a & (v<4.39))
    stop=np.flatnonzero(a)[-1]
    end=cc[-1] if len(cc) else stop
    start=np.flatnonzero(b)[0]
    grid=np.linspace(.015,.19,10)
    vc=np.interp(grid,q[a],v[a])
    vd=np.interp(grid,d[b],v[b])
    taper=np.interp(np.linspace(t[end],t[stop],6),t,i)
    return np.r_[max(q),max(d),max(q)-max(d),q[end],max(q)-q[end],t[stop]-t[end],
                 t[stop]-t[0],v[stop]-v[start],v[start]-v[min(start+8,len(v)-1)],
                 np.mean(i[a]),np.mean(i[b]),np.std(i[b]),t[-1]-t[start],vc,vd,taper]


def design(raw):
    q,_=series(raw)
    rows=raw['cycle_data']
    ages=np.arange(50,len(q),10)
    def block(t):
        return np.median([signature(c) for c in rows[t-6:t-1]],axis=0)
    base=block(15)
    x=np.stack([block(t) for t in ages])
    delta=x-base
    lag=x-x[np.maximum(np.arange(len(x))-6,0)]
    level=pd.Series(q).rolling(9).median().to_numpy()[ages-2]
    tab=np.column_stack([ages,level,(level-.8)*ages,np.tile(base,(len(x),1)),
                         x,delta,delta/ages[:,None],lag])
    return ages,tab,len(q)-ages


def run():
    d=pd.read_csv(OUT/'adapted.csv').query("dataset=='Stanford'").copy()
    selected=set(d.cell_id)|set(d.refs.iloc[0].split('|'))
    data={}
    with ZipFile(ROOT/'Dataset/Stanford.zip') as z:
        for p in z.namelist():
            c=Path(p).stem
            if c in selected:
                data[c]=design(pickle.loads(z.read(p)))
    for fold,g in d.groupby('rotation'):
        assert g.refs.nunique()==g.additional_refs.nunique()==1
        refs=g.refs.iloc[0].split('|')+g.additional_refs.iloc[0].split('|')
        assert len(set(refs))==22 and not set(refs)&set(g.cell_id)
        x=np.vstack([data[c][1] for c in refs])
        y=np.concatenate([data[c][2] for c in refs])
        w=np.concatenate([np.full(len(data[c][0]),1/len(data[c][0])) for c in refs])
        w/=w.mean()
        bank={(c,t):v for c in g.cell_id.unique() for t,v in zip(*data[c][:2])}
        test=np.stack([bank[k] for k in zip(g.cell_id,g.cycle)])
        center=np.average(x,axis=0,weights=w)
        scale=np.sqrt(np.average((x-center)**2,axis=0,weights=w))
        scale[scale<1e-12]=1.
        X,Z=[np.clip((a-center)/scale,-4,4) for a in [x,test]]
        predictions=[]
        for j in (0,1):
            target=y+j*x[:,0]
            tree=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=4,max_features=.45,
                                     n_jobs=1,random_state=40+j)
            tree.fit(X,target,sample_weight=w)
            predictions.append(tree.predict(Z)-j*test[:,0])
        regression=Ridge(alpha=500).fit(X,y,sample_weight=w)
        predictions.append(regression.predict(Z))
        d.loc[g.index,'pred']=np.maximum(0,np.median(predictions,axis=0))
    d.to_csv(OUT/'stanford.csv',index=False)
    for g in [d,d[d.cycle==50]]:
        for name in ['pred22','pred']:
            print(name,(g[name]-g.truth).abs().groupby(g.cell_id).mean().mean())


if __name__=='__main__':
    run()
