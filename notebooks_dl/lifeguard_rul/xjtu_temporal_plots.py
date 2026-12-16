"""Notebook 27 paper figures from the saved prediction and validation tables."""
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = '#18283b', '#485c72', '#dee5ec'
GP, SELECTED, LIMIT = '#5366a2', '#00786d', '#ba4619'
MODELS = {
    'E0': 'StateAwareGP', 'E1': 'GP signed trends', 'E2': 'GP electrical features',
    'E3': 'GP short memory', 'trajectory': 'Trajectory matching',
    'tcn': 'TCN', 'gru': 'Attention GRU', 'attn': 'TCN + attention',
    'E7': 'Tail loss', 'E8': 'Nested selection', 'blend': 'Inner weighted blend',
    'milestones': 'SOH milestones', 'regimes': 'Polarization groups',
    'curves': 'Voltage curves', 'correction': 'Cross-fitted correction',
    'consensus': 'GP + TCNs (exploratory)',
}
STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': MUTED,
    'text.color': INK, 'xtick.color': MUTED, 'ytick.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.edgecolor': GRID, 'axes.axisbelow': True, 'grid.color': GRID,
    'axes.titleweight': 'bold', 'axes.titlepad': 12, 'axes.titlesize': 11,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'figure.facecolor': 'white',
    'legend.frameon': False, 'savefig.dpi': 175,
}


def _figure(height, title, note):
    fig = Figure(figsize=(11.5, height))
    fig.text(.04, 1 - .23/height, title, va='top', size=16, weight='bold')
    fig.text(.04, 1 - .58/height, note, va='top', color=MUTED)
    return fig


def _models(d):
    keys = [k for k in MODELS if k in d]
    errors = d[keys].sub(d.truth, axis=0).abs()
    mae = errors.groupby(d.cell_id).mean().mean()
    maximum = errors.max()
    fig = _figure(8.3, 'Remaining life forecasting errors',
                  f'{d.cell_id.nunique()} held-out batteries  ·  {len(d)} matched checkpoints  ·  '
                  'Lower is better on both axes. Dashed lines mark the research targets.')
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.225, right=.97, top=.82, bottom=.11, wspace=.1)
    colors = [GP if m == 'E0' else SELECTED if m == 'consensus' else '#94a7ba' for m in keys]
    y = np.arange(len(keys))
    for ax, scores, title, target in zip(
        axes, (mae, maximum),
        ('Battery-balanced MAE  < 7', 'Largest absolute error  ≤ 26'), (7, 26)
    ):
        ax.set_title(title, loc='left')
        bars = ax.barh(y, scores, color=colors, height=.57)
        ax.axvline(target, color=LIMIT, lw=1.4, ls='--', zorder=0)
        ax.set_xlim(0, max(target, scores.max()) * 1.22)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9.5)
        ax.grid(axis='x', lw=.65)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_xlabel('Cycles', labelpad=6)
    axes[0].set_yticks(y, [MODELS[k] for k in keys])
    axes[0].invert_yaxis()
    return fig


def _batteries(d):
    errors = d[['E0', 'consensus']].sub(d.truth, axis=0).abs()
    ids = sorted(d.cell_id.unique(), key=lambda c: (c.split('_')[1], int(c.split('-')[-1])))
    labels = [f"{cid.split('_')[1]}  ·  {int(cid.split('-')[-1]):02d}" for cid in ids]
    fig = _figure(9.6, 'Forecast quality by battery',
                  'Each line joins two estimates of error for the same battery. Points farther left indicate smaller errors.')
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.13, right=.97, top=.814, bottom=.08, wspace=.10)
    y = np.arange(len(ids))
    for ax, stat, title in zip(axes, ('mean', 'max'), ('Mean absolute error', 'Largest absolute error')):
        e = errors.groupby(d.cell_id).agg(stat).loc[ids]
        ax.set_title(title, loc='left')
        ax.grid(axis='x', lw=.7)
        ax.axhline(sum(cid.startswith('XJTU_2C_') for cid in ids)-.5, color='#aab7c4', lw=1)
        ax.hlines(y, e.E0, e.consensus, lw=1.7, color='#aab7c4')
        ax.scatter(e.E0, y, s=65, edgecolor=GP, facecolor='white', lw=1.5, label='StateAwareGP', zorder=3)
        ax.scatter(e.consensus, y, marker='D', s=19, color=SELECTED, label='GP + TCNs (exploratory)', zorder=4)
        ax.set_xlim(-.03*e.values.max(), 1.05*e.values.max())
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.set_xlabel('Cycles', labelpad=7)
    axes[0].set_yticks(y, labels)
    axes[0].set_ylim(len(ids)-.4, -.65)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(.028,.912), ncol=2)
    return fig


def _traces(d):
    fig = _figure(7.6, 'Rolling forecasts for four challenging batteries',
                  'Forecasts issued every 10 cycles. The GP and TCN combination was added after the initial evaluation.')
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.087, right=.965, top=.78, bottom=.097, wspace=.22, hspace=.49)
    for ax, code in zip(axes.flat, ['3C-9', '3C-6', '3C-3', '2C-1']):
        rate, number = code.split('-')
        cell = d[d.cell_id == f'XJTU_{rate}_battery-{number}'].sort_values('cycle')
        t = cell.cycle.to_numpy()
        ax.set_title(f'{rate}   ·   Battery {number}', loc='left', pad=6)

        ax.plot(t, cell.truth, lw=1.8, color=INK, label='Observed RUL')
        ax.plot(t, cell.E0, color=GP, ls='--', lw=2, label='StateAwareGP')
        ax.plot(t, cell.consensus, color=SELECTED, lw=1.4, marker='o', ms=3, label='GP + TCNs (exploratory)')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', lw=.7)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.set_xlabel('Issue cycle')
        ax.set_ylabel('Remaining cycles')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(.03,.89), ncol=3)
    return fig


def _learning(log):
    records = []
    for row in log.itertuples():
        if not row.config.startswith('('):
            continue
        kind, scale, lam, epoch = literal_eval(row.config)
        if kind == 'tcn' and lam == 0 and scale in ('standard', 'robust'):
            records.append((scale, row.fold, epoch, row.mae))
    if not records:
        return None
    scores = pd.DataFrame(records, columns=['scale', 'fold', 'epoch', 'mae'])
    fig = _figure(5.1, 'Temporal convolution with two scaling methods',
                  'Inner validation only  ·  Huber loss  ·  Thin lines show individual outer splits. Thick lines show their mean.')
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.085, right=.965, top=.71, bottom=.15, wspace=.12)
    for ax, (name, group), color in zip(axes, scores.groupby('scale'), (SELECTED, GP)):
        ax.set_title(name.capitalize() + ' scaling', loc='left')
        tab = group.pivot(index='epoch', columns='fold', values='mae').sort_index()
        ax.plot(tab.index, tab.values, color=color, lw=1.0, alpha=.4)
        ax.plot(tab.index, tab.mean(axis=1), color=color, lw=2.5, marker='o', ms=5)
        ax.set_xticks(tab.index)
        ax.set_xlabel('Training epoch', labelpad=7)
        ax.grid(axis='y', lw=.7)
    axes[0].set_ylabel('Battery-balanced MAE (cycles)', labelpad=8)
    return fig


def draw(out):
    """Render static PNGs with no interactive backend and no model imports."""
    out = Path(out)
    rows = pd.read_csv(out/'predictions.csv')
    d = rows[rows.primary == True].copy()
    keys = [k for k in MODELS if k in d]
    if (len(d) != 546 or d.cell_id.nunique() != 22 or d.duplicated(['cell_id','cycle']).any()
            or not np.isfinite(d[keys + ['truth','lower90','upper90']]).all().all()):
        raise ValueError('Expected 546 complete and distinct matched checkpoints across 22 cells.')
    with rc_context(STYLE):
        figures = {'01_models': _models(d), '02_batteries': _batteries(d), '03_traces': _traces(d)}
        if (out/'inner_scores.csv').exists():
            figures['04_learning'] = _learning(pd.read_csv(out/'inner_scores.csv'))
        for name, fig in figures.items():
            if fig is not None:
                fig.savefig(out/(name+'.png'))
                fig.clear()
    return [out/(name+'.png') for name, fig in figures.items() if fig is not None]


def plot_cohort(cells, matched, out):
    """Plot measured trajectories and empirical tail frequencies."""
    with rc_context(STYLE):
        fig = _figure(5.3, 'Capacity change and forecast errors',
                      'Measured SOH uses nominal capacity. Each point on the right represents a threshold on the absolute error.')
        ax, risk = fig.subplots(1, 2)
        fig.subplots_adjust(left=.08, right=.965, top=.73, bottom=.16, wspace=.27)
        for group, color in (('2C', GP), ('3C', SELECTED)):
            label = group
            for cell in cells.values():
                if cell['batch'] != group:
                    continue
                x, y = zip(*cell['soh_series'].items())
                ax.plot(x, y, lw=.9, color=color, alpha=.7, label=label)
                label = None
        ax.axhline(80, ls='--', color=MUTED, lw=1)
        ax.set(xlabel='Operating cycle', ylabel='SOH (%)')
        ax.set_title('All 23 fixed-rate batteries', loc='left')
        for model, color, label in [('E0', GP, 'StateAwareGP'), ('consensus', SELECTED, 'GP + TCNs')]:
            x = np.sort(np.abs(matched[model]-matched.truth))
            risk.step(np.r_[0, x], 100*(1-np.arange(len(x)+1)/len(x)), where='post',
                      color=color, label=label, lw=2)
        risk.axvline(26, color=LIMIT, ls='--', lw=1.4)
        risk.set(xlabel='Absolute error threshold (cycles)', ylabel='Forecasts exceeding threshold (%)')
        risk.set_title('All 546 matched predictions', loc='left')
        for panel in (ax, risk):
            panel.grid(axis='y', lw=.65)
            panel.legend(loc='upper right')
        dest = Path(out)/'05_cohort.png'
        fig.savefig(dest)
        fig.clear()
        return dest
