"""Causal recurrent transfer with a residual lifetime head and a direct RUL head."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .cohort41 import OUT,extract


class RecurrentLife(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(n,24),nn.LayerNorm(24),nn.SiLU(),nn.Dropout(.1))
        self.core=nn.GRU(24,24,batch_first=True)
        self.head=nn.Linear(24,2)

    def forward(self,x):
        h,_=self.core(self.input(x))
        return self.head(h)


def prepare(item):
    x,a,y=item
    n=(x.shape[1]-3)//5
    first=x[:,3:3+n]
    current=x[:,3+n:3+2*n]
    parts=[x[:,:3],a,current[:,:13],first[:,:13],current[:,:13]-first[:,:13]]
    for z in (current-first,current-current[np.maximum(np.arange(len(x))-6,0)]):
        for lo,hi in [(13,23),(23,33),(33,39)]:
            curve=z[:,lo:hi]
            parts.append(np.column_stack([curve.mean(1),curve.std(1),curve.min(1),curve.max(1)]))
    return np.column_stack(parts)


def fit(bank,refs,queries,seed):
    torch.manual_seed(seed)
    features={k:prepare(bank[k]) for k in refs+queries}
    pooled=np.concatenate([features[k] for k in refs])
    center=pooled.mean(0)
    scale=pooled.std(0).clip(1e-7)
    def tensor(k):
        return torch.as_tensor(np.clip((features[k]-center)/scale,-4,4),dtype=torch.float32)
    pad=lambda seq:nn.utils.rnn.pad_sequence(seq,batch_first=True)
    x=pad([tensor(k) for k in refs])
    targets=pad([torch.tensor(np.column_stack([np.log1p(bank[k][2]/100),
          np.log((bank[k][2]+bank[k][0][:,0])/700)]),dtype=torch.float32) for k in refs])
    mass=pad([torch.full((len(bank[k][2]),),1./len(bank[k][2])) for k in refs])
    model=RecurrentLife(x.shape[-1])
    optim=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.015)
    for epoch in range(60):
        optim.zero_grad(set_to_none=True)
        diff=model(x)-targets
        loss=((torch.sqrt(diff.square()+.0025)).sum(-1)*mass).sum()/len(refs)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
    model.eval()
    with torch.no_grad():
        z=pad([tensor(k) for k in queries])
        estimate=model(z)
        torch.testing.assert_close(estimate[:,:3],model(z[:,:3]),rtol=1e-4,atol=1e-5)
        out={}
        for i,k in enumerate(queries):
            t=bank[k][0][:,0]
            a,b=estimate[i,:len(t)].numpy().T
            out[k]=np.maximum(0,.5*(100*np.expm1(a)+700*np.exp(b)-t))
    return out


def run(src=None,tgt=None):
    torch.set_num_threads(1)
    if src is None:
        source=extract('Stanford')
        src=source[0]
        tgt=extract('Stanford_2',source[1].copy())[0]
    assert set(src).isdisjoint(tgt)
    roles=pd.read_csv(OUT/'roles.csv')
    d=pd.read_csv(OUT/'adapted.csv')
    for fold,g in roles.groupby('rotation'):
        refs=sorted(src)+sorted(g[g.role=='fit'].cell_id)
        queries=sorted(g[g.role=='test'].cell_id)
        assert len(refs)==60 and set(refs).isdisjoint(queries)
        estimates=fit({**src,**tgt},refs,queries,410+fold)
        for key,values in estimates.items():
            q=d[d.cell_id==key].sort_values('cycle')
            np.testing.assert_array_equal(q.cycle,tgt[key][0][:,0])
            d.loc[q.index,'gru']=values
    assert np.isfinite(d.gru).all()
    d['joint']=.75*d.adapted+.25*d.gru
    d[['cell_id','cycle','truth','gru','joint']].to_csv(OUT/'gru.csv',index=False)
    for m in ['gru','joint','adapted']:
        e=abs(d[m]-d.truth)
        print(m,e.groupby(d.cell_id).mean().mean(),e[d.cycle==50].mean(),e.max())


if __name__=='__main__':
    run()
