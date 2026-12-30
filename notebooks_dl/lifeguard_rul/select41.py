"""Whole-battery nested selection of physical lifetime estimators on XJTU."""
import numpy as np
import pandas as pd
from . import formation28, influence40, signature38
from .evidence40 import benchmark
from .cohort41 import OUT


def rawviews(frame,batch,t):
    if batch in ('R3','R2.5'):
        block=influence40.profiles(frame,batch,t)
        return np.vstack([block,block.mean(axis=0)])
    rows=frame.loc[frame.index<t]
    prof=formation28.profile({'cycles':rows.to_dict('index')},t)
    if batch=='2C':
        keys=[['balance','taper','change'],['balance','balance','taper'],
              ['balance','balance','change']]
    else:
        keys=[['i60','i180','resistance'],['i60','i180','i360'],
              ['early','i180','i360'],['early','early','taper']]
    return np.array([[prof[k] for k in view] for view in keys])


def learners(x,y,q):
    # Views are indexed by physical representation then training cell and feature.
    mu=x.mean(1)
    sd=x.std(1).clip(1.e-7)
    z=np.clip((x-mu[:,None])/sd[:,None],-4,4)
    test=np.clip((q-mu)/sd,-4,4)
    targets=np.column_stack([y,np.log(y),1/y])
    bias=targets.mean(0)
    rhs=z.transpose(0,2,1)@(targets-bias)
    gram=z.transpose(0,2,1)@z
    result=[]
    for penalty in [.1,1.,5.]:
        beta=np.linalg.solve(gram+penalty*np.eye(3),rhs)
        proj=(test[:,None,:]@beta)[:,0,:]+bias
        proj[:,1]=np.exp(proj[:,1])
        proj[:,2]=1/np.maximum(proj[:,2],.5/max(y))
        result.extend(proj.T.ravel())
    return np.clip(np.asarray(result),min(y)*.6,max(y)*1.4)


def select(bank,labels,probes):
    # Inner losses exclusively use the outer training cells.
    validation=[]
    for i in range(len(labels)):
        keep=np.arange(len(labels))!=i
        validation.append(learners(bank[:,keep],labels[keep],bank[:,i]))
    err=np.abs(np.stack(validation)-labels[:,None])
    # Bound the effect of one lucky reference by regularizing the softmax.
    temp=max(1.,np.std(labels)*.12)
    scores=err.mean(0)+.2*err.std(0)
    weight=np.exp(-(scores-scores.min())/temp)
    weight/=weight.sum()
    return [(learners(bank,labels,query)@weight,float(scores.min())) for query in probes]


def fitfold(references,features,voltages,tag,queries):
    result={}
    assert set(references).isdisjoint(queries)
    partitions=[(list(references),queries)]
    if tag=='3C':
        v=np.sort([voltages[c] for c in references])
        split=1+np.argmax(np.diff(v)[1:-1])
        cut=v[split:split+2].mean()
        partitions=[([c for c in references if (voltages[c]<cut)==lower],
                     [c for c in queries if (voltages[c]<cut)==lower]) for lower in [True,False]]
    for ids,q in partitions:
        if not q or len(ids)<4:
            continue
        bank=np.stack([features[c] for c in ids],axis=1)
        labels=np.array([references[c] for c in ids])
        finite=np.isfinite(bank).all(axis=(1,2))
        if not finite.any():
            continue
        q=[c for c in q if np.isfinite(features[c][finite]).all()]
        pred=select(bank[finite],labels,[features[c][finite] for c in q])
        for c,(val,score) in zip(q,pred):
            result[c]=(val,score,'|'.join(ids))
    return result


def apply(table,frames):
    df=table.sort_values(['dataset','cell_id','cycle']).reset_index(drop=True)
    if frames is None:
        frames=signature38.build(set(df.cell_id))
    voltage={k:g.loc[38:49].v_mean.median() for k,g in frames.items()}
    training=df[df.cycle==50]
    features={}
    for t in (50,100,150):
        for tag in ('2C','3C','R3','R2.5'):
            ids=training.loc[training.batch==tag,'cell_id'].unique()
            features[tag,t]={c:rawviews(frames[c],tag,t) for c in ids if t<=frames[c].index.max()+1}
    df['estimate']=np.nan
    df['support']=''
    df['inner_score']=np.nan
    for (ds,batch,t,fold),g in df[df.cycle.isin([50,100,150])].groupby(['dataset','batch','cycle','fold']):
        if (batch,t) not in features:
            continue
        pool=features[batch,t]
        fit=training[(training.batch==batch)&(training.dataset==ds)&(training.fold!=fold)]
        refs={r.cell_id:r.truth+50 for r in fit.itertuples() if r.truth+50>=t and r.cell_id in pool}
        queries=[c for c in g.cell_id if c in pool]
        values=fitfold(refs,pool,voltage,batch,queries)
        for r in g.itertuples():
            if r.cell_id in values:
                df.loc[r.Index,['estimate','inner_score','support']]=values[r.cell_id]
    df['origin']=df.cycle.where(df.estimate.notna())
    df['origin']=df.groupby(['dataset','cell_id']).origin.ffill()
    df['estimate']=df.groupby(['dataset','cell_id']).estimate.ffill()
    df['inner_score']=df.groupby(['dataset','cell_id']).inner_score.ffill()
    df['support']=df.groupby(['dataset','cell_id']).support.transform(lambda s:s.replace('',None).ffill().fillna(''))
    # Limit the update with a lifetime-relative scale and the inner validation error.
    eol=df.pred+df.cycle
    scale=.015*eol
    gate=(scale/(scale+df.inner_score)).fillna(0)*np.minimum(1,df.pred/80)
    correction=gate*scale*np.tanh((df.estimate.fillna(eol)-eol)/scale)
    df['nested']=np.maximum(0,df.pred+correction)
    df['direct']=np.maximum(0,df.estimate.fillna(eol)-df.cycle)
    assert len(df)==len(table) and np.isfinite(df.nested).all()
    return df


def run(frames=None):
    table=benchmark()
    assert len(table)==770
    if frames is None:
        frames=signature38.build(set(table.cell_id))
    df=apply(table,frames)
    # Falsify each outer fold's labels, holding the precomputed base forecasts
    # fixed. The selector must produce exactly the same values for that fold.
    for fold in table.fold.unique():
        altered=table.copy()
        altered.loc[altered.fold==fold,'truth']+=99
        again=apply(altered,frames)
        cols=['nested','direct','inner_score','estimate','origin']
        pd.testing.assert_frame_equal(df.loc[df.fold==fold,cols],again.loc[again.fold==fold,cols])
    # The earliest forecast must also be unchanged after stripping all
    # measurements at and after the issue cycle.
    first=apply(table[table.cycle==50],{k:v.loc[v.index<50] for k,v in frames.items()})
    np.testing.assert_allclose(first.nested,df.loc[df.cycle==50,'nested'])
    rows=[]
    for name,g in df.groupby('dataset'):
        for r in g.itertuples():
            assert set(r.support.split('|')).isdisjoint(g[g.fold==r.fold].cell_id)
        for col in ('pred','nested','direct'):
            e=abs(g[col]-g.truth)
            rows.append(dict(task=name,model=col,used=int(g.estimate.notna().sum()),updates=len(g),
                             mae=e.groupby(g.cell_id).mean().mean(),maximum=e.max(),at50=e[g.cycle==50].mean()))
    scores=pd.DataFrame(rows)
    print(scores.round(3).to_string(index=False))
    df.to_csv(OUT/'selection.csv',index=False)
    scores.to_csv(OUT/'selection_metrics.csv',index=False)


if __name__=='__main__':
    run()
