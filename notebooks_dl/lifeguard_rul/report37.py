"""Build Notebook 37 tables and chart without refitting the candidates."""
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

ROOT=Path(__file__).resolve().parents[2]/'reports'
OUT=ROOT/'lifeguard_validation37'
SOURCE=ROOT/'lifeguard_sdu_posterior_results'


def stages():
    x=pd.read_csv(ROOT/'lifeguard_xjtu_attention_rul_results/rolling.csv').query('primary')
    final=pd.read_csv(SOURCE/'final36_forecasts.csv')
    rows=[]
    for ds,tests in [('XJTU',[('Earlier hybrid',x,'prior'),('Before memory',x,'attention29')]),
                     ('SDU',[('Before late gate','gate','blend'),('With late gate','gate','late_gate'),
                             ('With voltage CNN','deep','potential'),('With thermal slopes','robust','median')])]:
        g=final[final.dataset==ds]
        for name,src,col in tests+[('Full',g,'forecast')]:
            if isinstance(src,str):
                src=pd.read_csv(SOURCE/f'{src}_predictions.csv').query('truth>0')
            keys=['cell_id','cycle','truth']
            paired=g[keys].merge(src[keys+[col]],on=keys,validate='1:1')
            assert len(paired)==len(g)
            err=abs(paired[col]-paired.truth)
            rows.append(dict(dataset=ds,stage=name,mae=err.groupby(paired.cell_id).mean().mean(),
                             maximum=err.max()))
    return pd.DataFrame(rows)


def build():
    metrics=pd.read_csv(OUT/'metrics.csv')
    d=pd.read_csv(OUT/'predictions.csv')
    assert len(d)==3254 and d.cell_id.nunique()==112
    assert not d.duplicated(['cell_id','cycle']).any()
    refs=pd.read_csv(OUT/'splits.csv')
    for row in metrics.itertuples():
        g=d[d.dataset==row.dataset]
        err=(g[row.model]-g.truth).abs()
        np.testing.assert_allclose([err.groupby(g.cell_id).mean().mean(),err.max()],[row.mae,row.maximum])
        for fold,part in g.fillna({'fold':0}).groupby('fold'):
            used=refs[(refs.dataset==row.dataset)&(refs.fold==fold)]
            assert len(used) and set(part.cell_id).isdisjoint(used.reference)
    ablation=stages()
    ablation.to_csv(OUT/'stages.csv',index=False)
    shots=pd.read_csv(OUT/'sensitivity.csv')
    assert shots.groupby(['dataset','trial']).targets.nunique().eq(1).all()
    summary=shots.groupby(['dataset','shots']).agg(trials=('trial','size'),mean=('mae','mean'),
             median=('mae','median'),minimum=('mae','min'),maximum=('mae','max'),peak=('maximum','max'))
    summary.to_csv(OUT/'shot_summary.csv')
    fig=Figure(figsize=(11,6.8),layout='constrained')
    axes=fig.subplots(2,2)
    for j,ds in enumerate(['CALCE','MICH']):
        tab=metrics[metrics.dataset==ds].sort_values('mae')
        ax=axes[0,j]
        color=['#087e74' if k=='Proposed' else '#6685a4' for k in tab.model]
        ax.barh(tab.model,tab.mae,color=color,height=.65)
        ax.invert_yaxis()
        ax.set_xlim(0,tab.mae.max()*1.24)
        for i,val in enumerate(tab.mae):
            ax.text(val+tab.mae.max()*.02,i,f'{val:.1f}',va='center')
        ax.set_title(f'{ds}   /   {int(tab.cells.iloc[0])} evaluation batteries',loc='left')
        ax.set_xlabel('Battery MAE in cycles · lower is better')
        ax=axes[1,j]
        for n,g in shots[shots.dataset==ds].groupby('shots'):
            ax.scatter(np.full(len(g),n),g.mae,color='#6685a4',alpha=.55,s=18)
            ax.plot(n,g.mae.mean(),'D',color='#087e74')
        ax.set_xticks(summary.loc[ds].index)
        ax.set_xlabel('Reference batteries')
        ax.set_ylabel('Battery MAE in cycles')
        ax.set_title('Calibration trials · diamonds show means',loc='left')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'comparison.png',dpi=145)
    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                z.write(path,path.name)
    return metrics


if __name__=='__main__':
    build()
