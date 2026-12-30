"""Report all candidates using identical observations and verify disjoint roles."""
from hashlib import sha256
import pandas as pd
import numpy as np
from matplotlib.figure import Figure
from .cohort41 import OUT,ROOT
from .validation41 import bundle


def run():
    for line in (OUT/'frozen.sha256').read_text().splitlines():
        digest,path=line.split()
        assert sha256((ROOT/path).read_bytes()).hexdigest()==digest
    audit=pd.read_csv(OUT/'audit.csv')
    source=audit[audit.archive=='Stanford']
    test=audit[(audit.archive=='Stanford_2')&(audit.status=='eligible')]
    for name in ['cell_id','capacity','signal']:
        assert set(source[name]).isdisjoint(test[name]) and test[name].is_unique
    roles=pd.read_csv(OUT/'roles.csv')
    d=pd.read_csv(OUT/'adapted.csv')
    keys=['cell_id','cycle','truth','reference','ensemble','stack']
    base=pd.read_csv(OUT/'predictions.csv')
    pd.testing.assert_frame_equal(d[keys],base[keys])
    y=pd.read_csv(OUT/'duration.csv')
    pd.testing.assert_frame_equal(y[keys],base[keys])
    d[['stretch','blend']]=y[['stretch','blend']]
    assert set(d.cell_id)==set(test.cell_id) and len(d)==10086
    assert d.groupby('cell_id').rotation.nunique().eq(1).all()
    for i,g in roles.groupby('rotation'):
        assert g.cell_id.is_unique and len(g[g.role=='fit'])==len(g[g.role=='calibrate'])==19
        assert set(g[g.role=='test'].cell_id)==set(d[d.rotation==i].cell_id)
    avg=lambda v:v.groupby(d.cell_id).mean().mean()
    scores=[]
    rng=np.random.default_rng(41)
    for m in ['reference','ensemble','stack','stretch','blend','adapted']:
        e=abs(d[m]-d.truth)
        gain=(abs(d.ensemble-d.truth)-e).groupby(d.cell_id).mean()
        boot=rng.choice(gain.to_numpy(),size=(5000,len(gain))).mean(1)
        low=(d[m].round()-5).clip(lower=0)
        scores.append(dict(model=m,mae=avg(e),worst=e.max(),early=e[d.cycle==50].mean(),
            hit10=100*avg(d.truth.between(low,low+10)),ceiling10=100*avg(e<=10),
            gain_low=np.quantile(boot,.025),gain_high=np.quantile(boot,.975)))
    metrics=pd.DataFrame(scores)
    metrics.to_csv(OUT/'comparison.csv',index=False)
    assert np.isfinite(d[['lo90','hi90','adapted']]).all().all()
    print(metrics.round(2).to_string(index=False))
    print('Adaptive coverage and width',avg(d.truth.between(d.lo90,d.hi90)),avg(d.hi90-d.lo90))
    fig=Figure(figsize=(10,4),layout='constrained')
    axes=fig.subplots(1,2)
    for ax,m in zip(axes,['stack','adapted']):
        err=d[m]-d.truth
        ax.scatter((d.cycle+d.truth).groupby(d.cell_id).first(),err.groupby(d.cell_id).mean(),
                   s=18,alpha=.65,color='#146e75')
        ax.axhline(0,ls=':',color='gray')
        ax.set_title('Source only' if m=='stack' else '19 additional labeled cells')
        ax.set_xlabel('Measured end of life (cycles)')
        ax.set_ylabel('Mean signed error (cycles)')
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(-370,260)
    fig.savefig(OUT/'errors.png',dpi=135)
    bundle()


if __name__=='__main__':
    run()
