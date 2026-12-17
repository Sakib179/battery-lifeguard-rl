"""Multi-scale attention over formation and recent cycles, with training-only reference statistics."""
from functools import lru_cache
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (29, 137, 2026)
CHANNELS = ('soh', 'cc_ah', 'cv_ah', 'v_mean', 'ir_s', 'ir_e', 'v_chg_start',
            'i_cv_60', 'i_cv_180', 'i_cv_360', 'dt_cv_05_02', 'q_cv_ratio',
            'v_relax_dis', 'vc_q07', 'dq_32_34')
RATES = ('2C', '3C', 'R2.5', 'R3', 'RW')


class Prefixes:
    """Summarize only completed cycles. Predictions are valid under both issue cutoffs."""
    def __init__(self, cells):
        self.cells = cells
        self.patch = lru_cache(None)(self._patch)

    def _patch(self, cid, start, stop):
        r = self.cells[cid]['cycles']
        values = [[r.get(j, {}).get(k, np.nan) for k in CHANNELS] for j in range(start, stop)]
        balance = [r.get(j, {}).get('qc_tot', np.nan) - r.get(j-1, {}).get('qd_max', np.nan)
                   for j in range(max(2,start), stop)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.r_[np.nanmedian(values, axis=0), np.nanmean(np.clip(balance,-.005,.005))]

    def tokens(self, cid, t):
        if t < 50:
            raise ValueError('Need 49 completed cycles')
        # Five initial blocks, three recent blocks and two high-resolution blocks.
        end = [10,20,30,40,50,t-30,t-20,t-10,t-4,t]
        start = [1,10,20,30,40,t-40,t-30,t-20,t-10,t-4]
        x = np.stack([self.patch(cid,a,b) for a,b in zip(start,end)])
        return np.column_stack([x, x - x[4], np.array(end) / 100])

    def training(self, ids):
        return [(cid,t) for cid in ids for t in range(50, self.cells[cid]['eol'], 10)
                if t <= 150 or self.cells[cid]['batch'] in ('2C','3C')]


class PatchAttention(nn.Module):
    """Two self-attention blocks and separate learned lifetime and remaining-life queries."""
    def __init__(self, dims, width=16):
        super().__init__()
        self.project = nn.Linear(dims, width)
        self.position = nn.Parameter(torch.randn(1,10,width)*.05)
        self.rate = nn.Embedding(len(RATES), width)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            width, 4, 32, dropout=.08, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(2))
        self.queries = nn.Parameter(torch.randn(1,2,width)*.1)
        self.readout = nn.MultiheadAttention(width, 4, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,1))

    def forward(self,x,rate):
        tag = self.rate(rate).unsqueeze(1)
        h = self.project(x) + self.position + .25*tag
        for layer in self.layers:
            h = layer(h)
        y, _ = self.readout(self.queries + tag, h, h, need_weights=False)
        return self.out(y).squeeze(-1)


def predict(features, train_ids, queries, seeds=SEEDS, epochs=65):
    """One fit per seed and outer fold. Each battery has equal total training mass."""
    cells = features.cells
    if set(train_ids).intersection(c for c,t in queries):
        raise ValueError('Battery overlap')
    torch.set_num_threads(1)
    fit = features.training(train_ids)
    pairs = fit + list(queries)
    n = len(fit)
    _, ix, counts = np.unique([i for i,t in fit], return_inverse=True, return_counts=True)
    weights = torch.tensor(1./(len(counts)*counts[ix]),dtype=torch.float32)
    rates = np.array([RATES.index(cells[c]['batch']) for c,t in pairs])
    ages = np.array([t for c,t in pairs])
    x = np.stack([features.tokens(c,t) for c,t in pairs])
    centers, spreads = np.zeros(len(pairs)), np.zeros(len(pairs))
    for k in np.unique(rates):
        mask = rates == k
        rows = x[:n][mask[:n]]
        y = np.array([cells[c]['eol'] for c in train_ids if cells[c]['batch']==RATES[k]])
        if not len(y):
            raise ValueError('Missing reference protocol')
        centers[mask], spreads[mask] = y.mean(), max(8.,y.std())
        # Normalize each temporal position separately to preserve small differences
        # across similar batteries. Never incorporate the query in the scaler.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mu, sd = np.nanmean(rows,axis=0), np.nanstd(rows,axis=0)
        x[mask] = (x[mask]-mu)/np.maximum(sd,1.e-6)
    x[:,:,-1] = (ages[:,None]-150.)/100.
    x = torch.tensor(np.nan_to_num(x).clip(-4,4),dtype=torch.float32)
    rates = torch.tensor(rates)
    life = np.array([cells[c]['eol'] for c,t in fit])
    targets = torch.tensor(np.c_[(life-centers[:n])/spreads[:n],
                                  np.log((life-ages[:n]+5)/100.)],dtype=torch.float32)
    outputs=[]
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            net = PatchAttention(x.shape[-1])
            opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
            for epoch in range(epochs):
                net.train()
                opt.zero_grad(set_to_none=True)
                # Rotate battery-balanced subsamples, retaining all batteries every epoch.
                subset = torch.arange(epoch%3,n,3)
                z = net(x[subset],rates[subset])
                loss = F.smooth_l1_loss(z, targets[subset], beta=.4, reduction='none')
                cost = loss[:,0] + .45*loss[:,1]
                (cost @ weights[subset] * 3).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
            net.eval()
            with torch.no_grad():
                out = net(x[n:],rates[n:]).numpy()
                direct = centers[n:] + spreads[n:]*out[:,0] - ages[n:]
                loghead = 100*np.exp(out[:,1].clip(-4,3))-5
                outputs.append(np.maximum(0.,np.c_[direct,loghead]))
    return np.mean(outputs,axis=0)


class ReferenceAttention(nn.Module):
    """Learn a residual metric and a context-dependent mixture of three reference heads.

    Keys contain the early post-discharge relaxation and five CV measurements.
    Each head retrieves lifetimes of training cells. The small parameter budget
    and penalty anchor the projection to the original electrochemical contrast.
    """
    def __init__(self):
        super().__init__()
        base = torch.zeros(3, 2, 8)
        base[:, 0, 0] = 1.
        base[:, 1, 1] = torch.tensor([0., .25, .5])
        self.register_buffer("prior", base)
        self.delta = nn.Parameter(torch.zeros_like(base))
        self.gate = nn.Parameter(torch.zeros(3, 8))

    @staticmethod
    def distance(bank, queries):
        """Standardize each query using only the references it can attend to."""
        center = bank.mean(axis=-2, keepdims=True)
        scale = bank.std(axis=-2, keepdims=True).clip(1.e-7)
        def features(x):
            z = (x - center) / scale
            drive = z[..., 1:5].mean(axis=-1, keepdims=True) - z[..., :1]
            return np.concatenate([drive, z[..., 5:], z], axis=-1).clip(-5.,5.)
        return torch.tensor(features(bank) - features(queries), dtype=torch.float32)

    def forward(self, differences, values):
        projected = differences[:, None] @ (self.prior + self.delta).transpose(1, 2)
        weights = torch.softmax(-projected.square().sum(-1), dim=-1)
        retrieved = (weights * values[:, None]).sum(-1)
        heads = torch.softmax(differences.abs().mean(1) @ self.gate.T, dim=-1)
        return (retrieved * heads).sum(-1)


def fit_reference(bank, lifetimes):
    """Leave each training battery out of its own support set during optimization."""
    torch.set_num_threads(1)
    model = ReferenceAttention()
    ids = np.arange(len(bank))
    train = np.stack([ids[ids != j] for j in ids])
    x = model.distance(bank[train], bank[:,None])
    y = torch.tensor((lifetimes-lifetimes.mean())/max(lifetimes.std(),1.), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(),lr=.01)
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(x,y[train]), y, beta=.5)
        loss = loss + 1.5*model.delta.square().sum() + .25*model.gate.square().sum()
        loss.backward()
        opt.step()
    model.eval()
    values = torch.tensor(lifetimes[None],dtype=torch.float32)

    @torch.no_grad()
    def retrieve(query):
        return model(model.distance(bank[None], query[None,None]), values).item()
    return retrieve
