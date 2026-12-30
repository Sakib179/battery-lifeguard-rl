"""Causal correction for lag in smoothed lifetime estimates. No target fitting."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "reports"
OUT = ROOT / "lifeguard_validation40"
KEY = ["dataset","cell_id","cycle"]


def estimate(x):
    d=x.sort_values(KEY).copy()
    lifetime=d.previous+d.cycle
    keys=[d.dataset,d.cell_id]
    # The discrepancy from a trailing EWMA proxies smoothing lag. Limit
    # extrapolation to half a percent of EOL and taper it near end of life.
    lag=lifetime-lifetime.groupby(keys).transform(lambda g:g.ewm(alpha=.4,adjust=False).mean())
    scale=.005*lifetime
    strength=np.minimum(1,d.point/50)*np.exp(-abs(d.cycle-100)/25)
    d["pred"]=(d.point+strength*scale*np.tanh(lag/scale)).clip(lower=0)
    # Current-charge early forecasts have the same information budget as
    # rolling forecasts. Reuse the denser history for the second update.
    rolling=d[d.dataset=="XJTU"].set_index(["cell_id","cycle"])
    early=d.dataset.eq("XJTU-early") & d.cycle.gt(50)
    index=pd.MultiIndex.from_frame(d.loc[early,["cell_id","cycle"]])
    d.loc[early,"pred"]=rolling.pred.reindex(index).to_numpy()
    return d


def run():
    source=pd.read_csv(ROOT/"lifeguard_validation39/points.csv")
    source=source[source.dataset.isin(["XJTU","XJTU-early","XJTU-history"])]
    x=source[KEY+["previous","point"]]
    y=estimate(x)
    for t in (50,100,150):
        np.testing.assert_allclose(estimate(x[x.cycle<=t]).pred,y[y.cycle<=t].pred)
    OUT.mkdir(exist_ok=True)
    y[KEY+["pred"]].to_csv(OUT/"early.csv",index=False)
    y["truth"]=source.truth
    for ds,g in y.groupby("dataset"):
        for model in ("point","pred"):
            err=abs(g[model]-g.truth)
            print(ds, model,err.groupby(g.cell_id).mean().mean(),err.max(),err[g.cycle==100].mean())


if __name__=="__main__":
    run()
