"""XJTU -> SDU/Tongji. Explicit fit sets, no test-cell fitting or model selection."""
from copy import deepcopy
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from torch import nn
from . import history30 as hist, charge30, partial30, late29
from .data31 import SHOTS

ADAPT_EPOCHS = 6
RIDGE_CYCLES = 20.0


def train_history(net, x, mask, target, ids, epochs, lr):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.02)
    net.train()
    for _ in range(epochs):
        batch = torch.as_tensor(ids)[torch.randperm(len(ids))]
        for j in batch.split(256):
            loss = nn.functional.smooth_l1_loss(net(x[j], mask[j]), target[j], beta=.35)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()


def history(source, target):
    # Training uses the same network, initialization, batches and loss as history30._fit.
    cols = list(dict.fromkeys(["cell_id","cycle","rate","observed_soh_pct","v0",*hist.SCALES]))
    d = pd.concat([source[cols],target[cols]],ignore_index=True)
    x, mask, prev = hist.encode(d)
    delta = torch.tensor((d.observed_soh_pct.to_numpy()-prev)*10,dtype=torch.float32)
    external = np.arange(len(d)) >= len(source)
    age = d.cycle.to_numpy()
    fit = np.flatnonzero(~external & (age>1))
    domains = {}
    for domain, g in target.groupby("dataset"):
        support = (target.dataset.eq(domain) & target.role.eq("support")).to_numpy()
        test = (target.dataset.eq(domain) & target.role.eq("test")).to_numpy()
        domains[domain] = (np.r_[np.zeros(len(source),bool),support], np.r_[np.zeros(len(source),bool),test])
    zero, few = [], []
    for seed in hist.SEEDS:
        torch.manual_seed(seed)
        net = hist.HistoryAttention(x.shape[-1])
        train_history(net,x,mask,delta,fit,hist.EPOCHS,.005)
        with torch.no_grad():
            z = net(x,mask).numpy()/10
        f = np.full(len(d),np.nan)
        for support, test in domains.values():
            adapted = deepcopy(net)
            torch.manual_seed(seed+100)
            train_history(adapted,x,mask,delta,np.flatnonzero(support & (age>1)),ADAPT_EPOCHS,.001)
            with torch.no_grad():
                f[test] = adapted(x[test],mask[test]).numpy()/10
        zero.append(z)
        few.append(f)
    p = prev + np.mean(zero,axis=0)
    hist._formation(d,external,prev,p)
    q = prev + np.mean(few,axis=0)
    for support,test in domains.values():
        # Adapt formation memory to three local cells. At the first observation
        # estimate an intercept only, avoiding a voltage slope from just three cells.
        local = d.loc[support | test].reset_index(drop=True)
        tmp = q[support | test].copy()
        hist._formation(local,test[support | test],prev[support | test],tmp)
        q[test] = tmp[test[support | test]]
        first = support & (age==1)
        q[test & (age==1)] = d.qi[test & (age==1)] + (d.observed_soh_pct[first]-d.qi[first]).mean()
    p = hist._recharge_guard(d,prev,p)[0][external]
    q = hist._recharge_guard(d,prev,q)[0][external]
    alarm = target.alarm_pp.to_numpy()
    return np.where(np.isfinite(alarm),alarm,p),np.where(np.isfinite(alarm),alarm,q)


def charge(source, target):
    """Notebook 30 charging-only estimator, fit exactly once per seed on source."""
    d = pd.concat([source, target], ignore_index=True)[["cell_id","cycle","rate",*charge30.INPUTS]]
    feats, anchor, surge = charge30.features(d)
    row = np.arange(len(d))
    idx = torch.tensor(np.maximum(row[:,None]-np.array(charge30.LAGS),
                                  (row-d.groupby("cell_id").cumcount().to_numpy())[:,None]))
    ids = np.flatnonzero((row < len(source)) & ~surge.to_numpy())
    test = row[len(source):]
    train = feats.iloc[ids]
    x = torch.Tensor(((feats-train.mean())/train.std().clip(1.e-8)).clip(-5,5).to_numpy())
    y = torch.Tensor(source.observed_soh_pct.iloc[ids].to_numpy()-anchor.iloc[ids].to_numpy())
    runs = [charge30.fit(x,idx,ids,y,test,seed,450) for seed in charge30.SEEDS]
    return charge30.guard(target,anchor.iloc[test].to_numpy()+np.mean(runs,axis=0))


def partial(source,target):
    """Same three heads as partial30. Do not infer a 2.80 V estimate from shorter records."""
    def vectors(df):
        c = df.dc280.to_numpy()
        spans = [c-df[f"dc{280+k}"].to_numpy() for k in (4,8,12,16,20,30,40,50,60,70,80,90,100)]
        return np.column_stack([*spans,c])
    x = vectors(source)
    queries = vectors(target)
    ok = np.isfinite(x).all(1)
    y = source.observed_soh_pct.to_numpy()-x[:,-1]
    out = target.alarm_pp.to_numpy().copy()
    good = np.flatnonzero(np.isfinite(queries).all(1))
    for j in range(0,len(good),256):
        ix = good[j:j+256]
        offsets = [partial30._context(x[ok],y[ok],queries[ix],head) for head in
                   ([1,3,5,6], [0,2,4,6,8,10,13], [2,4,5,6,7,8,9,10,11,12,13])]
        out[ix] = queries[ix,-1]+np.maximum(np.mean(offsets,axis=0),0)
    return out


def calibrate_soh(d, p):
    """Supplementary models use support-only median residuals by formation stage."""
    f = d[["dataset","role","cycle","observed_soh_pct","cell_id"]].copy()
    f["stage"] = np.select([f.cycle==1, f.cycle<=25],[0,1],default=2)
    f["residual"] = f.observed_soh_pct - p
    offsets = f[f.role=="support"].groupby(["dataset","stage","cell_id"]).residual.median()
    shift = offsets.groupby(level=[0,1]).median()
    return p+shift.reindex(pd.MultiIndex.from_frame(f[["dataset","stage"]])).to_numpy()


def soh(source,target):
    source = source.sort_values(["cell_id","cycle"]).reset_index(drop=True)
    target = target.sort_values(["cell_id","cycle"]).reset_index(drop=True)
    if set(source.cell_id) & set(target.cell_id):
        raise ValueError("Cell overlap")
    torch.set_num_threads(1)
    out = target[["dataset","role","cell_id","cycle","raw_cycle","observed_soh_pct","alarm_pp"]].copy()
    with torch.random.fork_rng(devices=[]):
        out["online_zero"],out["online_few"] = history(source,target)
        out["charge_zero"] = charge(source,target)
    out["partial_zero"] = partial(source,target)
    for model in ("charge","partial"):
        out[model+"_few"] = calibrate_soh(target,out[model+"_zero"])
    out["persistence"] = out.groupby("cell_id").observed_soh_pct.shift()
    out = out[out.role=="test"].copy()
    assert np.isfinite(out[["online_zero","online_few","charge_zero","charge_few"]]).all().all()
    assert out.partial_zero.isna().equals(out.partial_few.isna())
    return out


def adapt_lifetime(z, y, query):
    """Ridge affine calibration on predicted EOL. Prior slope 1 and free intercept."""
    x = z-z.mean()
    scale = np.dot(x,y-y.mean())+RIDGE_CYCLES**2
    slope = scale / (np.dot(x,x)+RIDGE_CYCLES**2)
    return y.mean()+slope*(query-z.mean())


def rul(train, target, manifest):
    # At the nearest source rate, Notebook 29's reserve branch overwrites
    # the entire prior. A missing replacement is a failure, never a zero.
    cells = dict(train)
    queries = []
    for cell, g in target.groupby("cell_id"):
        records = g.set_index("raw_cycle")[["qc_tot","cv_ah","qd_max"]].to_dict("index")
        cells[cell] = dict(batch="2C",cycles=records)
        queries.extend((cell,t) for t in range(50,max(records)+1,10))
    z = late29.predict(cells, sorted(train), queries, np.zeros(len(queries)))
    check = late29.predict(cells,sorted(train),queries,np.ones(len(queries)))
    np.testing.assert_array_equal(z,check)
    assert np.isfinite(z).all()
    # The reserve branch stops updating at cycle 150. For calibration carry
    # the unexpired lifetime estimate, avoiding loss of information after RUL hits zero.
    r = pd.DataFrame(queries,columns=["cell_id","cycle"])
    r["zero"] = z
    r["lifetime"] = (r.cycle+r.zero).where(r.cycle<=150).groupby(r.cell_id).ffill()
    assert (r.query("cycle<=150").zero>0).all()
    np.testing.assert_allclose(r.zero,(r.lifetime-r.cycle).clip(lower=0))
    r = r.merge(manifest[["cell_id","dataset","role","eol"]],on="cell_id",validate="m:1")
    r["anchor"] = r.cycle.clip(upper=150)
    r["actual"] = r.eol-r.cycle
    for (dataset,age),g in r.groupby(["dataset","anchor"]):
        s = g[(g.role=="support") & (g.cycle==age)]
        assert len(s)==SHOTS and s.eol.gt(age).all()
        eol = adapt_lifetime(s.lifetime.to_numpy(),s.eol.to_numpy(),g.lifetime.to_numpy())
        r.loc[g.index,"few"] = (eol-g.cycle).clip(lower=0)
        r.loc[g.index,"support_mean"] = (s.eol.mean()-g.cycle).clip(lower=0)
        r.loc[g.index,"support_median"] = (s.eol.median()-g.cycle).clip(lower=0)
    return r


def sensitivity(r):
    """Secondary leave-three-in analysis across every support trio, never used to tune."""
    result = []
    for (dataset,t),g in r[r.cycle.isin([50,100]) & r.eol.gt(150)].groupby(["dataset","cycle"]):
        x,y = g.lifetime.to_numpy(), g.eol.to_numpy()
        vals = []
        for s in combinations(range(len(g)),SHOTS):
            s=np.asarray(s)
            v=np.setdiff1d(np.arange(len(g)),s)
            guess = np.maximum(t,adapt_lifetime(x[s],y[s],x[v]))
            vals.append([np.mean(abs(pred-y[v])) for pred in (x[v],guess,np.median(y[s]),np.mean(y[s]))])
        z,f,b,a=np.array(vals).T
        result.append(dict(dataset=dataset,cycle=t,splits=len(z),zero_mean=z.mean(),few_mean=f.mean(),
                           few_p10=np.quantile(f,.1),few_p90=np.quantile(f,.9),median_mean=b.mean(),
                           mean_baseline=a.mean(),beat_mean=np.mean(f<a-1e-8),beat_zero=np.mean(f<z),beat_median=np.mean(f<b)))
    return pd.DataFrame(result)


def feature_shift(train, target, rul_rows):
    """Audit both inputs to late29._reserve at 50, including the effect of clipping."""
    def inputs(records):
        q = records.reindex(range(50))
        balance = (q.qc_tot - q.qd_max.shift())*1000
        return [balance.iloc[10:].clip(-4,4).mean(),
                q.cv_ah.iloc[38:].median()-q.cv_ah.iloc[5:15].median()]

    rows = [inputs(pd.DataFrame.from_dict(c["cycles"], orient="index")) for c in train.values()]
    x = np.array(rows)
    mean, sd = x.mean(axis=0), x.std(axis=0).clip(1e-7)
    x = (x-mean)/sd
    life = np.array([c["eol"] for c in train.values()])
    weights = np.linalg.solve(x.T@x + .5*np.eye(2), x.T@(life-life.mean()))
    check = rul_rows[rul_rows.cycle==50].set_index("cell_id")
    output = []
    for cell,g in target.groupby("cell_id"):
        if cell not in check.index:
            continue
        raw = inputs(g.set_index("raw_cycle"))
        z = (raw-mean)/sd
        applied = z.clip(-3,3)
        row = check.loc[cell]
        np.testing.assert_allclose(life.mean()+applied@weights,row.lifetime,atol=1e-7)
        output.append(dict(dataset=row.dataset, cell_id=cell, role=row.role,
            verified=pd.notna(row.eol), balance_mAh=raw[0], rise_Ah=raw[1],
            balance_z=z[0], rise_z=z[1], used_balance=applied[0], used_rise=applied[1],
            lifetime=row.lifetime))
    return pd.DataFrame(output)
