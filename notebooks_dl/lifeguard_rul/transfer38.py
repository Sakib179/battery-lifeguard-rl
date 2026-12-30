"""Three-shot lifetime inference by alignment to measured degradation curves."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'reports/lifeguard_validation37'
OUT = ROOT/'reports/lifeguard_validation38'
COHORTS = ('CALCE', 'MICH')


def load(cells):
    import pickle
    from zipfile import ZipFile
    from .data31 import extract
    for ds in COHORTS:
        with ZipFile(ROOT/'Dataset'/f'{ds}.zip') as archive:
            for name in sorted(archive.namelist()):
                if name.endswith('.pkl') and Path(name).stem in cells:
                    with archive.open(name) as stream:
                        yield extract(pickle.load(stream), ds, Path(name).stem)


def infer(history, refs, age):
    """Align health levels at the same rolling median lag, retaining a lifetime prior."""
    life = np.array([s.index[-1] for s in refs])
    prior = life.mean()
    spread = max(life.std(ddof=1), 10.)
    # Candidate EOL cycles conditional on surviving to this update.
    grid = np.arange(age+1, max(age+2, int(prior+5*spread)))
    logp = -.5*((grid-prior)/spread)**2
    for lag, weight in [(0, 1.), (20, .5), (50, .25)]:
        t = age-1-lag
        if t < 10:
            continue
        obs = history.loc[:t].tail(9).median()
        # Align by remaining cycles for late degradation and by relative
        # lifetime earlier. Reference trajectories alone include endpoints.
        aligned = []
        for ref in refs:
            end = ref.index[-1]
            pos = .5*(t*end/grid + end-(grid-t))
            aligned.append(np.interp(pos, ref.index, ref.values))
        curves = np.array(aligned)
        scale = np.sqrt(.5**2+curves.var(axis=0))
        residual = (obs-curves.mean(axis=0))/scale
        logp -= weight*(2.5*np.log1p(residual**2/4)+np.log(scale))
    mass = np.exp(logp-logp.max()).cumsum()
    return grid[np.searchsorted(mass, .5*mass[-1])]-age


def run(data=None):
    queries = pd.read_csv(SOURCE/'predictions.csv', usecols=['dataset','cell_id','cycle'])
    queries = queries[queries.dataset.isin(COHORTS)].copy()
    splits = pd.read_csv(SOURCE/'splits.csv')
    splits = splits[splits.dataset.isin(COHORTS)]
    assert set(queries.cell_id).isdisjoint(splits.reference)
    if data is None:
        data = pd.concat(load(set(queries.cell_id)|set(splits.reference)))
    series = {c:g.set_index('raw_cycle').observed_soh_pct.sort_index()
              for c,g in data.groupby('cell_id')}
    for ds, group in queries.groupby('dataset'):
        refs = [series[c].rolling(9,min_periods=1).median()
                for c in splits.loc[splits.dataset==ds,'reference']]
        assert len(refs)==3 and all(s.index.is_unique for s in refs)
        queries.loc[group.index,'pred'] = [
            infer(series[c].loc[:t-1], refs, t) for c,t in zip(group.cell_id,group.cycle)]
    assert queries.pred.notna().all()
    OUT.mkdir(exist_ok=True)
    queries.to_csv(OUT/'transfer.csv',index=False)
    return queries


if __name__ == '__main__':
    run()
