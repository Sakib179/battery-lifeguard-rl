"""Tables and figures for the independent RUL study."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def chart(out,scores,rotation):
    fig = Figure(figsize=(10,6.2),layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2,2)
    for i, ds in enumerate(['SDU','Tongji']):
        ax = axes[0,i]
        panel = scores[scores.dataset.eq(ds)]
        labels = ['at50','at100','rolling','last50','last20']
        for j,(method,name,color) in enumerate([
                ('few31','Previous three-shot','#8b99aa'),
                ('zero','New zero-shot','#32567e'),('ensemble','Ensemble','#00806d')]):
            g = panel[panel.model.eq(method)].set_index('window').loc[labels]
            bars=ax.bar(np.arange(5)+(j-1)*.26,g.mae,.25,label=name,color=color)
            ax.bar_label(bars,fmt='%.0f',fontsize=8,padding=2)
        ax.set_xticks(range(5),['Cycle 50','Cycle 100','Rolling','Last 50','Last 20'])
        ax.set_title(ds+'   |   Same test batteries',loc='left',fontsize=12)
        ax.set_ylabel('MAE (cycles)')
        ax.set_ylim(0,ax.get_ylim()[1]*1.28)
        ax.legend(loc='upper center',ncols=3,frameon=False,fontsize=8)
    for ax, groups in zip(axes[1],[['SDU','Tongji'],['Tongji1','HNEI']]):
        for i,ds in enumerate(groups):
            v=rotation[(rotation.dataset==ds)&(rotation.window=='rolling')]
            for j,(key,col) in enumerate([('mean_life','#8b99aa'),('ensemble','#00806d')]):
                b=ax.boxplot(v[key].values,positions=[i*3+j],widths=.62,patch_artist=True,
                             medianprops={'color':'#15263f'},showfliers=False,whis=(10,90))
                b['boxes'][0].set_facecolor(col)
        ax.set_xticks([0,1,3,4],['Mean life','Ensemble']*2)
        ax.set_title('Rolling MAE across support sets',loc='left',fontsize=11)
        ax.set_ylabel('MAE (cycles)')
        ax.set_xlabel('          '+groups[0]+'                          '+groups[1]+'          ')
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4e9ef')
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(out/'overview.png',dpi=160)


def write(out,scores,rotation,per_cell):
    chart(out,scores,rotation)
    lines = ['''# Notebook 32 | External remaining-life forecasts

Three calibration batteries reduce rolling RUL error substantially on the original SDU and Tongji split. The separate HNEI test gives the strongest evidence of transfer. Early predictions still carry large errors. Do not assume that the accuracy on XJTU transfers to a different chemistry.

![Fixed split and calibration sensitivity](overview.png)

The figure covers the first four cohorts and the three-shot ensemble. The top panels show the fixed test batteries. The bottom panels compare the simple support mean and the ensemble forecast over all support choices. The center line is the median, boxes cover the middle half and whiskers extend to the observations within the 10th and 90th percentiles.

## Results at matched checkpoints

The original fixed split improved from 153.39 to 33.61 cycles on SDU and 51.56 to 18.74 on Tongji with the ensemble. The corresponding worst errors fell from 288.33 to 138.30 and from 80.32 to 52.82. The same method has MAE below four cycles in the last 20 cycles on both cohorts. Early predictions remain much less reliable. The first four cohorts informed ensemble development, including the choice of the rule for combining models.

Entries give **battery-balanced mean absolute error / worst absolute error** in cycles. Lower is better. Each battery counts equally in MAE. The worst error is the single largest miss. The first two cohorts reproduce Notebook 31. Tongji1 uses another chemistry and HNEI comes from another laboratory. Tongji025 uses 0.25C charging and the Tongji1 chemistry.

| Cohort | Window | Cells | Points | Old zero | New zero | Old three-shot | Three-shot | Ensemble | Mean life |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|''']
    windows = dict(rolling='Rolling',at50='Cycle 50',at100='Cycle 100',last50='Last 50',last20='Last 20')
    for (ds,cut),g in scores.groupby(['dataset','window'],sort=False):
        v=g.set_index('model')
        def entry(k):
            return f"{v.at[k,'mae']:.2f} / {v.at[k,'maximum']:.2f}" if k in v.index else '—'
        row = [ds,windows[cut],str(g.cells.iloc[0]),str(g.rows.iloc[0])]
        lines.append('| '+' | '.join(row+[entry(k) for k in ['zero31','zero','few31','few','ensemble','mean_life']])+' |')
    lines.append('''
## Which three-shot model should I use?

The original three-shot model is the main comparison. Its weights and rules were fixed before HNEI forecasting. The secondary **ensemble** uses the same three calibration cells. It was developed after checking all four initial cohorts. Its lower fixed-split errors there are exploratory. With tightly grouped lifetimes it blends speed matching with the group mean for similar voltage windows. A large spread shifts some weight to the zero-shot prior. Intermediate spreads preserve the original estimate.

The last group, Tongji025, was checked after defining the ensemble. Only three test cells have verified lifetimes. At a 0.25C charge rate the ensemble reduces rolling MAE from 34.20 to 24.22 cycles, versus 26.88 for mean life. It loses to the mean at cycle 50 and has a larger worst miss. This small transfer check provides limited evidence.

## How reliable is the improvement?

The fixed split uses seed 31 and three complete reference batteries per cohort. The table below rotates every possible trio with a verified endpoint after 100 cycles. Each time the remaining eligible cells are evaluated. These overlapping splits measure sensitivity to calibration choice. They are not independent trials.

| Cohort | Trios | Zero MAE | Three-shot MAE | Ensemble MAE | Ensemble 10th–90th percentile | Mean-life MAE | Three-shot beats mean life | Ensemble beats mean life |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
    for ds,v in rotation[rotation.window=='rolling'].groupby('dataset',sort=False):
        lines.append(f'| {ds} | {len(v)} | {v.zero.mean():.2f} | {v.few.mean():.2f} | {v.ensemble.mean():.2f} | {v.ensemble.quantile(.1):.2f}–{v.ensemble.quantile(.9):.2f} | {v.mean_life.mean():.2f} | {(v.few<v.mean_life).mean():.1%} | {(v.ensemble<v.mean_life).mean():.1%} |')
    lines.append('''
## Battery-level comparison

The paired bootstrap resamples whole test batteries 10,000 times. A positive gain means that the ensemble estimate had lower average error. These ranges condition on the fixed support cells and do not account for model development.

| Cohort | Comparator | Batteries improved | MAE gain | 95% bootstrap interval |
|---|---|---:|---:|---:|''')
    rng=np.random.default_rng(32)
    for ds,g in per_cell[per_cell.window=='rolling'].groupby('dataset',sort=False):
        a=g.pivot(index='cell_id',columns='model',values='mae')
        for col in ['few31','mean_life']:
            if col not in a:
                continue
            d=(a[col]-a.ensemble).values
            low,high=np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975])
            lines.append(f'| {ds} | {col} | {(d>0).sum()} / {len(d)} | {d.mean():.2f} | {low:.2f} to {high:.2f} |')
    lines.append('''
## What changed

1. Notebook 31 used the nearest XJTU rate branch and stopped updating the estimated lifetime at 150 cycles. A source clipping rule made every verified SDU test cell look identical at cycle 50.
2. The new zero-shot forecast uses the median of the seven verified 2C XJTU lifetimes as a prior. It adjusts for charge rate, voltage window and initial capacity above 80%. Recent decline comes from robust 20, 40 and 80 cycle slopes. A zero-shot forecast still requires the battery’s earlier measured discharge capacities.
3. Three-shot forecasting aligns each query with the full curves of three other cells. Voltage range, charge taper, post-charge relaxation and discharge through 3.90 V affect similarity. The model adjusts the time scale using the observed decline and remaining capacity. When the references have similar lifetimes the model limits large corrections. These are empirical heuristics.
4. The benchmark also tests direct trend alignment and a separate grid search over trajectory speeds. See metrics.csv for all models, including the unbounded and frozen variants. No future test measurements, current discharge, test identifier as a feature or test endpoint is used for prediction. The replay strips every query history at each issue and checks zero-shot, three-shot and ensemble outputs.

## Interpretation and limitations

- **SDU and Tongji** were used for exploration. Their assignments and timestamps are unchanged. Model choices were informed by inspecting their errors. These are development comparisons. Tongji has only five verified test lifetimes. Early predictions are still the weakest part of the model.
- **Tongji1** initially gave 22.51 cycles MAE against a mean-life baseline of 15.20. This motivated the bound on corrections for similar lifetimes. The revised fixed split improves but the baseline wins across rotations. Treat this cohort as development data too.
- **HNEI** was evaluated after freezing the three-shot method. Its mean improves more than its worst case. The initial zero-shot result was 16.74 cycles MAE with a 411.28-cycle maximum. A rebound in apparent capacity distorted the slope. The revised zero-shot estimate caps the projection at twice the horizon from average observed decline. This post-audit result is exploratory. The three-shot rule and scores were unchanged. Both zero-shot variants are saved.
- Model design also used exploratory checks on other SDU rates and higher-temperature Tongji protocols. The formulas are empirical. No universal degradation law or uniform single-digit accuracy is established. Notebook 29 remains unchanged for XJTU.
- Every issue uses completed cycles strictly earlier than the forecast cycle. Forecasts start at 50 and recur every 10 raw cycles. Actual RUL is the observed first crossing of 80% of nominal discharge capacity minus issue cycle. Only positive verified RUL enters scores. Incomplete histories remain in the manifest and prediction file. Last 50 and last 20 are retrospective slices of the same grid.
- The archive includes configuration, cell assignments, individual predictions and errors, calibration rotations, and the chart. Dataset descriptions and source publications are in READMEs/SDU_README.md, READMEs/Tongji_README.md and READMEs/HNEI_README.md.
''')
    (out/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
