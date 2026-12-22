"""Train forecast attention on genuine out-of-reference predictions."""
import numpy as np
import pandas as pd
import torch
from . import benchmark33 as b, gate35 as gate, trend32
from .jackknife34 import OUT


def candidates(raw,engine,refs,pairs,inner):
    net=b.transfernn33.Forecaster({k:raw[k] for k in refs},refs,inner=inner)
    fixed,trained=net.predict_pair(raw,pairs)
    base=.75*fixed+.25*trained
    first=pd.Series(base).groupby([k for k,t in pairs]).transform('first').to_numpy()
    persistent=np.maximum(first+50-np.array([t for k,t in pairs]),0)
    return np.column_stack([base,persistent,fixed,trained,
                            b.hnei33.predict(raw,refs,pairs),
                            trend32.predict(raw,refs,pairs),
                            engine.predict({},pairs),engine.predict(refs,pairs)])


def fit(records):
    x,p,y,w=[gate.tensor(np.concatenate(z)) for z in zip(*records)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(35)
        net=gate.Gate()
        opt=torch.optim.AdamW(net.parameters(),lr=.005)
        for _ in range(100):
            opt.zero_grad()
            residual=net(x,p)-y
            loss=(w*torch.nn.functional.smooth_l1_loss(residual,torch.zeros_like(y),
                                                       beta=3.,reduction='none')).sum()/w.sum()
            loss.backward()
            opt.step()
    return net.eval()


def run(features=None):
    torch.set_num_threads(1)
    m=pd.read_csv(b.OUT/'manifest.csv').query("dataset!='SDU'")
    if features is None:
        features=b.load_external(m)
    raw=dict(list(features[features.cell_id.isin(m.cell_id)].groupby('cell_id')))
    hist={k:g.rename(columns={'observed_soh_pct':'soh'}) for k,g in raw.items()}
    engine=b.alignment32.Ensemble(raw)
    refs={ds:g.set_index('cell_id').eol.to_dict()
          for ds,g in m[m.role=='support'].groupby('dataset')}
    records=[]
    local={}
    for ds,bank in refs.items():
        for c,l in bank.items():
            t=np.arange(50,int(l),10)
            peers={k:v for k,v in bank.items() if k!=c}
            pred=candidates(raw,engine,peers,[(c,a) for a in t],True)
            records.append((gate.describe(gate.states(hist[c],t),t,pred),pred,l-t,
                            np.full(len(t),1/len(t))))
        local[ds]=fit(records[-len(bank):])
    choices={}
    for i,ds in enumerate(refs):
        held=records[3*i:3*i+3]
        other=fit(records[:3*i]+records[3*i+3:])
        errors=[]
        for j,(x,p,y,w) in enumerate(held):
            with torch.no_grad():
                cross=other(gate.tensor(x),gate.tensor(p)).numpy()
            weight=np.clip((100-p[:,0])/50,0,1)
            late=p[:,0]+weight*(cross-p[:,0])
            errors.append(np.abs(np.stack([p[:,0],late])-y).mean(1))
        choices[ds]=bool(np.mean(errors,axis=0)[1]<np.mean(errors,axis=0)[0])
    print(choices)
    model=fit(records)
    all_rows=pd.read_csv(b.OUT/'external_forecasts.csv')
    q=all_rows.query("dataset!='SDU'").reset_index(drop=True)
    assert not set(q.cell_id).intersection(m[m.role=='support'].cell_id)
    for ds,g in q.groupby('dataset'):
        pred=candidates(raw,engine,refs[ds],list(zip(g.cell_id,g.cycle)),False)
        np.testing.assert_allclose(pred[:,0],g.phase,atol=1e-6)
        frame=g[['cell_id','cycle']].reset_index(drop=True)
        frame[gate.METHODS]=pred
        q.loc[g.index,'cross']=gate.predict(model,hist,frame)
        q.loc[g.index,'specialist']=gate.predict(local[ds],hist,frame)
        if choices[ds]:
            for t,part in g.groupby('cycle'):
                short={k:raw[k] for k in refs[ds]}
                short.update({k:raw[k][raw[k].raw_cycle<t] for k in part.cell_id})
                valid={k:v.rename(columns={'observed_soh_pct':'soh'}) for k,v in short.items()}
                pairs=[(k,age) for k in part.cell_id for age in sorted({50,t})]
                clips=pd.DataFrame(pairs,columns=['cell_id','cycle'])
                clips[gate.METHODS]=candidates(short,b.alignment32.Ensemble(short),refs[ds],pairs,False)
                replay=gate.predict(model,valid,clips)
                np.testing.assert_allclose(replay[clips.cycle==t],q.loc[part.index,'cross'],atol=.0002,rtol=0)
    weight=((100-q.phase)/50).clip(0,1)
    q['late']=q.phase+weight*(q.cross-q.phase)
    q['bounded']=q.phase+weight*(q.cross-q.phase).clip(-5,5)
    q['local_late']=q.phase+weight*(q.specialist-q.phase)
    q['support_choice']=q.late.where(q.dataset.map(choices),q.phase)
    scores,_=b.score(q[q.truth>0],['phase','cross','late','bounded','specialist','local_late','support_choice'])
    print(scores.query("window=='rolling'")[['dataset','model','mae','maximum']].round(3))
    sdu=pd.read_csv(OUT/'gate_predictions.csv').query('truth>0').rename(columns={'late_gate':'support_choice'})
    full=pd.concat([sdu,q[q.truth>0]],ignore_index=True)[['dataset','cell_id','cycle','truth','support_choice']]
    assert len(full)==1338 and full.cell_id.nunique()==47
    full.to_csv(OUT/'latest_external.csv',index=False)
    total,_=b.score(full.assign(dataset='All external'),['support_choice'])
    print(total.iloc[0][['mae','maximum']])
    scores=pd.concat([scores,total],ignore_index=True)
    q.to_csv(OUT/'crossgate_predictions.csv',index=False)
    scores.to_csv(OUT/'crossgate_metrics.csv',index=False)


if __name__=='__main__':
    run()
