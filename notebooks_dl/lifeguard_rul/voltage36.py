"""Discharge curve attention with protocol-relative lifetime labels."""
import pickle
from zipfile import ZipFile
import numpy as np
import pandas as pd
import torch
from torch import nn
from . import benchmark33 as b
from .jackknife34 import OUT


def curve(raw):
    rows=[]
    for record in raw['cycle_data']:
        t=int(record['cycle_number'])
        if t>=50:
            break
        if t<2:
            continue
        keep=np.array(record['current_in_A'])<-.1*raw['nominal_capacity_in_Ah']
        v=np.array(record['voltage_in_V'])[keep]
        q=np.array(record['discharge_capacity_in_Ah'])[keep]/raw['nominal_capacity_in_Ah']
        rows.append(np.stack([
            np.interp(-np.linspace(4.,3.1,96),-np.minimum.accumulate(v),q),
            np.interp(np.linspace(.02,.98,96)*q.max(),q,v)]))
    assert len(rows)==48
    x=np.median(np.array(rows).reshape(6,8,2,96),axis=1)
    return (x[1:]-x[:1]).reshape(10,96)


def extract(deep=False):
    m=pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU'")
    features={}
    compatible={}
    train={}
    with ZipFile(b.data31.DATA/'SDU.zip') as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.pkl'):
                continue
            c=name.split('/')[-1][:-4]
            with z.open(name) as f:
                raw=pickle.load(f)
            if c not in set(m.cell_id):
                row=b.sensors33.cycle_features(raw['cycle_data'][4],raw['nominal_capacity_in_Ah'])
                proto=tuple(round(row[k],1) for k in ('c_rate','d_rate','floor','ceiling'))
                if (proto[2]!=2. if deep else proto[0]>.5):
                    continue
                life=next((r['cycle_number'] for r in raw['cycle_data']
                           if max(r['discharge_capacity_in_Ah'])<=.80000001*raw['nominal_capacity_in_Ah']),None)
                if life is None or life<=50:
                    continue
                train.setdefault(proto,{})[c]=life
            early=b.sensors33.cycle_features(raw['cycle_data'][4],raw['nominal_capacity_in_Ah'])
            compatible[c]=abs(early["floor"]-(2 if deep else 3))<.05 and abs(early['ceiling']-4.2)<.05
            features[c]=curve(raw)
            del raw
    return features,train,compatible


class VoltageAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(10,12,5,padding=2),nn.SiLU(),
                                nn.AvgPool1d(4),nn.Conv1d(12,8,3,padding=1),nn.Tanh())
        self.key=nn.Conv1d(8,1,1)
        self.value=nn.Conv1d(8,1,1)

    def forward(self,x):
        h=self.conv(x)
        return (self.key(h).softmax(-1)*self.value(h)).sum((1,2))


def fit(features,train,seed=36):
    networks=[]
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for omit in train:
            samples=[]
            for proto,group in train.items():
                if proto==omit:
                    continue
                for c,l in group.items():
                    for k,r in group.items():
                        if k!=c:
                            samples.append((features[c]-features[k],np.log(l/r)))
            x,y=[torch.tensor(np.array(z),dtype=torch.float32) for z in zip(*samples)]
            scale=x.square().mean((0,2),keepdim=True).sqrt().clamp_min(1e-6)
            model=VoltageAttention()
            opt=torch.optim.AdamW(model.parameters(),lr=.006)
            for _ in range(80):
                opt.zero_grad()
                loss=nn.functional.smooth_l1_loss(model((x/scale).clip(-4,4)),y,beta=.05)
                loss.backward()
                opt.step()
            networks.append((model.eval(),scale))
    return networks


def evaluate(data,seed=36):
    features,train,compatible=data
    m=pd.read_csv(b.OUT/'manifest.csv').query("dataset=='SDU'")
    assert not set(m.cell_id).intersection(k for g in train.values() for k in g)

    nets=fit(features,train,seed)
    refs=m[m.role=='support'].set_index('cell_id').eol.to_dict()
    q=pd.read_csv(OUT/'gate_predictions.csv')
    q['voltage']=q.late_gate
    q['spread']=np.nan
    with torch.no_grad():
        for c,g in q.groupby('cell_id'):
            # The auxiliary protocols use a common voltage window.
            # Identify compatible cells from raw cycle features, never IDs.
            if not np.isfinite(features[c]).all():
                raise ValueError(c)
            estimates=[]
            for k,l in refs.items():
                x=torch.tensor(features[c]-features[k],dtype=torch.float32)[None]
                if compatible[c] and compatible[k]:
                    shifts=[.5*(net((x/s).clip(-4,4))-net((-x/s).clip(-4,4))).item()
                            for net,s in nets]
                    estimates.extend(l*np.exp(shifts))
            if estimates:
                q.loc[g.index,'voltage']=np.maximum(0,np.median(estimates)-g.cycle)
                q.loc[g.index,'spread']=np.std(estimates)
    gap=q.voltage-q.late_gate
    trust=20**2/(20**2+q.spread.fillna(0)**2+gap**2)
    q['weighted']=q.late_gate+trust*gap*np.minimum(1,q.late_gate/100)
    return q


def run(data=None):
    features,train,compatible=extract() if data is None else data
    print('Training cells',sum(map(len,train.values())))
    q=evaluate((features,train,compatible))
    methods=['late_gate','voltage','weighted']
    for i,key in enumerate(['capacity','potential']):
        subset={k:v.copy() for k,v in features.items()}
        for x in subset.values():
            x[1-i::2]=0
        result=evaluate((subset,train,compatible))
        q[key]=result.weighted
        methods.append(key)
    assert len(q)==995 and q.truth.gt(0).sum()==796
    scores,_=b.score(q[q.truth>0],methods)
    scores.to_csv(OUT/'voltage_metrics.csv',index=False)
    q[['cell_id','cycle','truth','spread',*methods]].to_csv(OUT/'voltage_predictions.csv',index=False)
    print(scores.query("window=='rolling'")[['model','mae','maximum']])


if __name__=="__main__":
    run()
