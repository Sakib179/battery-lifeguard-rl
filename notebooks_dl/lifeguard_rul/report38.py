"""Audit matched point predictions, short ranges and empirical coverage."""
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from .interval38 import OUT,REPORTS,KEY


def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


def measure(g,col):
    err=abs(g[col]-g.truth)
    assert np.isfinite(err).all()
    return dict(cells=g.cell_id.nunique(),rows=len(g),mae=err.groupby(g.cell_id).mean().mean(),
                pooled=err.mean(),worst=err.max(),eol_mape=100*(err/(g.truth+g.cycle)).mean(),
                at50=err[g.cycle==50].mean(),at100=err[g.cycle==100].mean())


def compare():
    old=read('intervals')
    new=read('new_intervals')
    both=new.merge(old[KEY+['truth','point']],on=KEY+['truth'],validate='1:1',suffixes=('','_old'))
    assert len(new)==len(old)==len(both)==11133
    rows=[]
    rng=np.random.default_rng(38)
    for ds,g in both.groupby('dataset'):
        a,b=[measure(g,k) for k in ('point_old','point')]
        diff=(abs(g.truth-g.point_old)-abs(g.truth-g.point)).groupby(g.cell_id).mean()
        boot=rng.choice(diff.to_numpy(),size=(4000,len(diff))).mean(1)
        lo,hi=np.percentile(boot,[2.5,97.5])
        rows.append(dict(dataset=ds,before=a['mae'],after=b['mae'],gain_lo=lo,gain_hi=hi,
                         old_max=a['worst'],new_max=b['worst'],old50=a['at50'],new50=b['at50'],
                         old100=a['at100'],new100=b['at100'],old_pooled=a['pooled'],new_pooled=b['pooled']))
    pd.DataFrame(rows).to_csv(OUT/'paired.csv',index=False)
    band=both[both.point<=20]
    rows=[]
    for ds,g in band.groupby('dataset'):
        rows.append(dict(dataset=ds,rows=len(g),total=int((both.dataset==ds).sum()),
                         mae=abs(g.truth-g.point).mean(),coverage=100*g.truth.between(g.lo10,g.hi10).mean()))
    pd.DataFrame(rows).to_csv(OUT/'short_range.csv',index=False)
    rows=[]
    def record(table,columns):
        for ds,g in table.groupby('dataset'):
            for label,col in columns.items():
                rows.append(dict(dataset=ds,method=label,**measure(g,col)))
    record(read('refined'),{'Frozen':'baseline','Fusion':'fusion','Memory':'smoothed','Fusion and memory':'pred',
                            'Schedule':'point','Bounded':'bounded'})
    for name in ('phase','signature','slope'):
        record(read(name),{name:name})
    record(read('schedule'),{'Shared load phases':'shared'})
    record(read('multi_candidate').assign(dataset='XJTU-multi'),{'Phase blend':'pred','Nested stack':'stacked'})
    orig=pd.read_csv(REPORTS/'lifeguard_validation37/predictions.csv')
    diff=read('diffusion').merge(orig[KEY+['truth']],on=KEY,validate='1:1')
    assert len(diff)==len(orig)==3254
    record(diff,{'Diffusion':'pred'})
    diff['hit']=100*diff.truth.between(diff.lower,diff.upper)
    diff['width']=diff.upper-diff.lower
    diff.groupby(['dataset','cell_id'])[['hit','width']].mean().groupby(level=0).mean().to_csv(OUT/'diffusion_metrics.csv')
    record(orig[orig.dataset.isin(['CALCE','MICH'])],{'Frozen':'Proposed','Reference mean':'Reference mean','Linear':'Linear regression'})
    record(read('transfer').merge(orig[KEY+['truth']],on=KEY,validate='1:1'),{'Alignment':'pred'})
    hust=read('hust').query("role=='test'")
    record(read('gated').query("role=='test'"),{'Delayed warp':'point'})
    record(hust,{'Reference mean':'mean','Alignment':'pred'})
    test=both[KEY+['truth']]
    for file,labels in [('blend',{'Lifetime fraction':'dilation','Synthetic warp':'warp','Age blend':'point'}),
                        ('expanded',{'22 references':'pred'})]:
        g=read(file).merge(test,on=KEY+['truth'],validate='1:1')
        assert len(g)==(8993 if file=='expanded' else 10363)
        record(g,labels)
    if (OUT/'curve.csv').is_file():
        g=read('curve').merge(test,on=KEY+['truth'],validate='1:1')
        assert len(g)==8993
        record(g,{'22 references with curves':'pred'})
    pd.DataFrame(rows).to_csv(OUT/'models.csv',index=False)


def chart():
    fig=Figure(figsize=(11,6),layout='constrained')
    axes=fig.subplots(2,2)
    scores=read('paired').set_index('dataset')
    groups=[['XJTU-early','XJTU','XJTU-multi'],['CALCE','MICH','HUST']]
    for j,group in enumerate(groups):
        a,b=axes[:,j]
        x=np.arange(3)
        for offset,col,color,label in [(-.18,'before','#8293a5','Baseline'),(.18,'after','#13776c','Candidate')]:
            bars=a.bar(x+offset,scores.loc[group,col],.35,color=color,label=label)
            a.bar_label(bars,fmt='%.2f',fontsize=9)
        a.set_title(['XJTU','External cohorts'][j],loc='left')
        a.set_ylabel('Battery MAE (cycles)')
        a.margins(y=.25)
        a.legend(frameon=False,fontsize=8)
        cov=read('new_coverage')
        for offset,method,color,label in [(-.18,'10','#b75b28','10 cycles'),(.18,'random90','#28568b','Adaptive')]:
            z=cov[cov.method==method].set_index('dataset').loc[group]
            bars=b.bar(x+offset,z.coverage,.35,color=color,label=label)
            b.bar_label(bars,fmt='%.1f',fontsize=9)
        b.axhline(90,ls=':',color='#405263')
        b.set_ylim(0,112)
        b.set_ylabel('Coverage (%)')
        b.legend(frameon=False,ncols=2,loc='lower center',bbox_to_anchor=(.5,-.34))
        for ax in (a,b):
            ax.set_xticks(x,['Early','Rolling','Multi-protocol'] if not j else group)
            ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'comparison.png',dpi=145)


def run():
    compare()
    chart()
    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                z.write(path,path.name)


if __name__=='__main__':
    run()
