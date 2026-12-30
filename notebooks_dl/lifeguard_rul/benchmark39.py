"""Compare point estimates and uncertainty without overwriting Notebook 38."""
from zipfile import ZipFile,ZIP_DEFLATED
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from . import momentum39,interval39
from .interval39 import KEY,OLD,OUT


def points():
    local=pd.read_csv(OUT/'momentum.csv')
    local['point']=local.bounded+(local.trend-local.bounded)*np.exp(-abs(local.cycle-100)/50)
    local['previous']=local.bounded
    h=pd.read_csv(OUT/'bias.csv').merge(pd.read_csv(OLD/'curve.csv'),on=KEY+['truth'],validate='1:1')
    h['previous']=h.pred_y
    w=np.exp(-(h.cycle-50)/300)
    h['point']=w*h.curve+(1-w)*h.pred_x
    m=pd.read_csv(OUT/'mich.csv').rename(columns={'dilation':'previous','pred':'point'})
    assert len(m)==1082 and len(h)==8993 and len(local)==770
    cols=KEY+['truth','previous','point']
    d=pd.concat([g[cols] for g in (local,h,m)],ignore_index=True)
    assert np.isfinite(d[['truth','point','previous']]).all().all()
    assert not d.duplicated(KEY).any()
    # Fixed-width display range. Shifting at zero preserves width.
    d['lower']=(d.point-5).clip(lower=0)
    d['upper']=d.lower+10
    np.testing.assert_allclose(d.upper-d.lower,10)
    d.to_csv(OUT/'points.csv',index=False)
    rows=[]
    for ds,g in d.groupby('dataset'):
        stats={'dataset':ds,'cells':g.cell_id.nunique(),'updates':len(g)}
        for method in ['previous','point']:
            e=(g[method]-g.truth).abs()
            stats[method]=e.groupby(g.cell_id).mean().mean()
            stats[method+'_max']=e.max()
            stats[method+'_50']=e[g.cycle==50].mean()
            stats[method+'_100']=e[g.cycle==100].mean()
        stats['coverage10']=100*g.truth.between(g.lower,g.upper).groupby(g.cell_id).mean().mean()
        # Even with knowledge of truth, no ten-cycle band that contains the
        # point can cover outcomes more than ten cycles from that point.
        stats['ceiling10']=100*(e<=10).groupby(g.cell_id).mean().mean()
        stats['eol_mape']=100*(e/(g.cycle+g.truth)).mean()
        rows.append(stats)
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'scores.csv',index=False)
    return d,scores


def calibrate(d):
    # HUST calibration requires additional labels beyond the 22 used for training.
    # XJTU and MICH are retrospective, with shared training information across folds.
    rows=[]
    for name,g in d.groupby('dataset'):
        x=interval39.scaled(g)
        if name=='HUST':
            ids=np.random.default_rng(39).permutation(sorted(x.cell_id.unique()))
            bank=x[x.cell_id.isin(ids[:19])]
            pieces=[(bank,x[~x.cell_id.isin(ids[:19])])]
        else:
            pieces=[(x[x.cell_id!=k],q) for k,q in x.groupby('cell_id')]
        for bank,q in pieces:
            assert set(bank.cell_id).isdisjoint(q.cell_id)
            estimate=q.copy()
            for level in [90,95]:
                delta=interval39.radius(bank,level/100)*q.unit
                estimate['lo'+str(level)]=(q.point-delta).clip(lower=0)
                estimate['hi'+str(level)]=q.point+delta
            rows.append(estimate)
    forecasts=pd.concat(rows,ignore_index=True)
    assert np.isfinite(forecasts.select_dtypes('number')).all().all()
    forecasts.to_csv(OUT/'adaptive.csv',index=False)
    result=[]
    for name,g in forecasts.groupby('dataset'):
        for level in [90,95]:
            lo,hi=g['lo'+str(level)],g['hi'+str(level)]
            assert ((lo<=g.point)&(hi>=g.point)).all()
            hit=g.truth.between(lo,hi)
            result.append(dict(dataset=name,level=level,cells=g.cell_id.nunique(),
                coverage=100*hit.groupby(g.cell_id).mean().mean(),
                width=(hi-lo).groupby(g.cell_id).mean().mean()))
    result=pd.DataFrame(result)
    result.to_csv(OUT/'adaptive_scores.csv',index=False)
    return result


def report():
    d,scores=points()
    cov=calibrate(d)
    print(scores.round(2).to_string(index=False))
    print(cov[cov.level==90].round(2).to_string(index=False))
    fig=Figure(figsize=(10,4),layout='constrained')
    axes=fig.subplots(1,2)
    for ax,names,title in zip(axes,[['XJTU-early','XJTU','XJTU-multi'],['HUST','MICH']],
                               ['XJTU tasks','Transfer · prior MICH used only 3 cells']):
        z=scores.set_index('dataset').loc[names]
        for i,(column,label,color) in enumerate([('previous','Prior','#919dae'),('point','New','#087f72')]):
            bars=ax.bar(np.arange(len(names))+(i-.5)*.36,z[column],.36,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f',fontsize=9)
        ax.set_xticks(np.arange(len(names)),names if len(names)==2 else ['Early','Rolling','Multi-protocol'])
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylabel('Battery MAE (cycles)')
        ax.set_title(title,loc='left')
        ax.margins(y=.22)
    axes[1].legend(frameon=False)
    fig.savefig(OUT/'comparison.png',dpi=140)
    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.is_file():
                z.write(f,f.name)


def run():
    from . import bias39,mich39
    interval39.run()
    momentum39.run()
    bias39.run()
    mich39.run()
    report()


if __name__=='__main__':
    run()
