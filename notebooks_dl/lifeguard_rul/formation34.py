"""Cross-protocol pairwise learning using only the first 49 cycles."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from . import benchmark33 as b

FIELDS = ['soh','cv','tcv','dc35','dc39','hyst20','hyst40','hyst80','power0',
          'hot','ambient','load60','taper300','voltage95']


def patches(g):
    a = g[g.raw_cycle.between(2,49)]
    assert np.array_equal(a.raw_cycle, np.arange(2,50))
    p = np.median(a[FIELDS].to_numpy().reshape(6,8,-1),axis=1)
    return np.column_stack((p,p-p[:1]))


class Contrast(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Linear(n,12,bias=False)
        self.key = nn.Linear(12,1)
        self.value = nn.Linear(12,1,bias=False)

    def forward(self,x):
        h = torch.tanh(self.embed(x))
        # Symmetric attention and odd values make reversing a pair negate its shift.
        w = self.key(h.abs()).softmax(1)
        return (w*self.value(h)).sum((1,2))


def fit(aux, deep=False):
    source = aux[aux.dataset.str.match(r'SDU_.*_2[.]0_4[.]2$') if deep else aux.dataset.str.startswith('SDU_0.5_')]
    pairs = []
    for protocol,g in source.groupby('dataset'):
        cells = [(patches(f),f.raw_cycle.iloc[-1]) for _,f in g.groupby('cell_id')
                 if f.soh.iloc[-1]<=80.000001 and len(f)>=50]
        for i,(x,l) in enumerate(cells):
            for y,k in cells[:i]:
                pairs.append((protocol,x-y,np.log(l/k)))
    tags, data, target = zip(*pairs)
    x = torch.tensor(np.stack(data),dtype=torch.float32)
    y = torch.tensor(target,dtype=torch.float32)
    models = []
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(34)
        for tag in sorted(set(tags)):
            use = np.array(tags)!=tag
            scale = x[use].square().mean((0,1)).sqrt().clamp_min(1e-6)
            net = Contrast(x.shape[-1])
            opt = torch.optim.AdamW(net.parameters(),lr=.008)
            for _ in range(80):
                opt.zero_grad()
                loss = nn.functional.smooth_l1_loss(net((x[use]/scale).clip(-3,3)),y[use],beta=.05)
                loss.backward()
                opt.step()
            models.append((net.eval(),scale))
    return models


@torch.no_grad()
def predict(models, histories, refs, q):
    ids = set(q.cell_id)
    assert not ids.intersection(refs) and q.cycle.min()>=50
    x = {c:patches(histories[c]) for c in ids.union(refs)}
    def protocol(c):
        early = histories[c].query('raw_cycle<50')
        return early[['floor','ceiling']].median().to_numpy()
    output = q.posterior.to_numpy(copy=True)
    for c,g in q.groupby('cell_id'):
        keys = [k for k in refs if np.max(abs(protocol(c)-protocol(k)))<.05]
        if not keys:
            continue
        diffs = torch.tensor(np.stack([x[c]-x[k] for k in keys]),dtype=torch.float32)
        shift = np.stack([net((diffs/scale).clip(-3,3)).numpy() for net,scale in (models[protocol(c)[0]<2.5] if isinstance(models,dict) else models)])
        life = np.exp(shift)*np.array([refs[k] for k in keys])
        age = g.cycle.to_numpy()
        delta = life.mean()-age-output[g.index]
        variance = life.var() + (.08*life.mean())**2
        weight = 20**2/(variance+20**2)
        output[g.index] += weight*np.clip(delta,-60,60)*np.clip(output[g.index]/100,0,1)
    return output.clip(0)


def run(aux=None,sensors=None):
    aux = b.sensors33.build(True) if aux is None else aux
    sensors = b.sensors33.build() if sensors is None else sensors
    m = pd.read_csv(b.OUT/'manifest.csv')
    assert not set(aux.cell_id).intersection(m.cell_id)
    refs = m.query("dataset=='SDU' and role=='support'").set_index('cell_id').eol.to_dict()
    source = b.OUT.parent/'lifeguard_sdu_posterior_results'
    q = pd.read_csv(source/'predictions.csv')
    assert len(q)==995 and q.truth.gt(0).sum()==796
    models = fit(aux)
    def forecast(f):
        return predict(models,dict(list(f.groupby('cell_id'))),refs,q[['cell_id','cycle','posterior']])
    q['formation'] = forecast(sensors)
    np.testing.assert_allclose(q.formation,forecast(sensors[sensors.raw_cycle<50]),atol=1e-8,rtol=0)
    models = {False:models, True:fit(aux,deep=True)}
    q['matched'] = forecast(sensors)
    np.testing.assert_allclose(q.matched,forecast(sensors[sensors.raw_cycle<50]),atol=1e-8,rtol=0)
    # Discount the early signal as new cycles arrive.
    q['decay'] = q.posterior + (q.matched-q.posterior)*50/q.cycle
    metrics, cells = b.score(q[q.truth>0],['posterior','formation','matched','decay'])
    for name,frame in [('metrics',metrics),('cells',cells),('predictions',q)]:
        frame.to_csv(source/f'formation_{name}.csv',index=False)
    return metrics[['window','model','mae','maximum']]


if __name__=='__main__':
    print(run())
