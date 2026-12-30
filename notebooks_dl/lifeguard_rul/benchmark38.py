"""Rebuild all exploratory point and uncertainty comparisons from local sources."""
import pandas as pd
from . import (schedule38, local38, multi38, phase38, slope38, signature38, transfer38, hust38,
               dilation38, warp38, expanded38, curve38, refine38, interval38, diffusion38, report38)


def run():
    for module in (local38, multi38, phase38, slope38, diffusion38):
        module.run()
    frames=signature38.build(set(pd.read_csv(local38.OUT/'local.csv').cell_id))
    signature38.run(frames)
    source=transfer38.SOURCE
    old=pd.read_csv(source/'predictions.csv')
    splits=pd.read_csv(source/'splits.csv')
    names=set(old[old.dataset.isin(transfer38.COHORTS)].cell_id)
    names.update(splits[splits.dataset.isin(transfer38.COHORTS)].reference)
    data=pd.concat(transfer38.load(names))
    transfer38.run(data)
    cells,audit=hust38.extract()
    hust38.run((cells,audit))
    dilation38.run(data,cells)
    warp38.run(data,cells)
    expanded38.run(cells)
    curve38.run()
    refine38.run()
    schedule38.run(frames)
    interval38.run()
    report38.run()


if __name__=='__main__':
    run()
