"""Attention over candidate lifetimes learned from simulated forecast errors."""
import torch
from torch import nn
import pandas as pd
import numpy as np
from . import benchmark33 as b
from .jackknife34 import OUT

METHODS=['blend','persistent','phase','shrink','matched','jack3','zero32','ensemble32']


def states(g,t):
    end=np.searchsorted(g.raw_cycle.to_numpy(),t)
    ids=np.maximum(7,end[:,None]-np.array([120,60,30,15,0]))
    y=g.soh.to_numpy()
    levels=np.median(y[ids[:,:,None]-np.arange(1,8)],axis=-1)
    return levels-80,ids


def describe(state,t,p):
    head,ids=state
    recent=head[:,-1:]
    rate=(head[:,:-1]-recent)/(ids[:,-1:]-ids[:,:-1])
    lifetime=t[:,None]+p
    age=t[:,None]/lifetime
    expected=recent/(p+4)
    diff=(p-p[:,:1])/20
    shared=np.stack(np.broadcast_arrays(age,expected*10,head[:,0:1]/20,recent/20,
                                        diff,np.abs(diff),np.log1p(p)/6),axis=-1)
    pace=rate[:,None,:]/np.maximum(expected[:,:,None],.002)
    return np.concatenate([shared,pace],axis=-1).clip(-5,5)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Sequential(nn.Linear(11,16),nn.Tanh(),nn.Linear(16,8))
        self.query=nn.Linear(11,8)
        self.bias=nn.Parameter(torch.zeros(len(METHODS)))

    def forward(self,x,p):
        weights=(self.key(x)*self.query(x[:,:1])).sum(-1)+self.bias
        return (weights.softmax(1)*p).sum(1)


def tensor(x):
    return torch.tensor(x,dtype=torch.float32)


def fit(train):
    rng=np.random.default_rng(35)
    records=[]
    for _,g in train.groupby('cell_id'):
        life=g.raw_cycle.iloc[-1]
        if life<=100 or g.soh.iloc[-1]>80.000001:
            continue
        t=np.tile(np.arange(50,life,10),8)
        y=life-t
        noise=rng.standard_t(4,(len(t),len(METHODS)))
        common=rng.normal(size=(len(t),1))
        err=noise*[6,9,12,20,12,10,65,50]+common*[10,10,10,10,10,10,0,0]
        p=np.maximum(0,y[:,None]+err*np.minimum(1,(y[:,None]+10)/65))
        records.append((describe(states(g,t),t,p),p,y))
    x,p,y=[tensor(np.concatenate(z)) for z in zip(*records)]
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(35)
        model=Gate()
        opt=torch.optim.AdamW(model.parameters(),lr=.005)
        for _ in range(500):
            i=torch.randint(len(y),(128,))
            pred=model(x[i],p[i])
            loss=nn.functional.smooth_l1_loss(pred,y[i],beta=4.)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(net,h,frame):
    out=np.zeros(len(frame))
    for k,g in frame.groupby('cell_id'):
        t=g.cycle.to_numpy()
        p=g[METHODS].to_numpy()
        x=describe(states(h[k],t),t,p)
        out[g.index]=net(tensor(x),tensor(p)).numpy()
    return out


def run(sensors=None,aux=None):
    if sensors is None:
        sensors=b.sensors33.build()
    if aux is None:
        aux=b.sensors33.build(True)
    m=pd.read_csv(b.OUT/'manifest.csv')
    refs=m.query("dataset=='SDU' and role=='support'").cell_id
    q=pd.read_csv(OUT/'anchor_predictions.csv')
    h=dict(list(sensors[sensors.cell_id.isin(q.cell_id)].groupby('cell_id')))
    train=pd.concat([aux[aux.dataset.str.startswith('SDU_')],sensors[sensors.cell_id.isin(refs)]])
    assert not set(train.cell_id).intersection(h)
    net=fit(train)
    data=q[['cell_id','cycle',*METHODS]]
    q['gate']=predict(net,h,data)
    for age,part in data.groupby('cycle'):
        short={k:h[k][h[k].raw_cycle<age] for k in part.cell_id}
        np.testing.assert_allclose(predict(net,short,part.reset_index(drop=True)),q.gate.loc[part.index],atol=.0002,rtol=0)
    q['bounded']=q.blend+(q.gate-q.blend).clip(-5,5)
    q['late_gate']=q.blend+((100-q.blend)/50).clip(0,1)*(q.gate-q.blend)
    assert len(q)==995 and q.truth.gt(0).sum()==796
    q.to_csv(OUT/'gate_predictions.csv',index=False)
    scores,_=b.score(q[q.truth>0],['blend','gate','bounded','late_gate'])
    scores.to_csv(OUT/'gate_metrics.csv',index=False)
    print(scores[['window','model','mae','maximum']].round(3))


if __name__=='__main__':
    run()
