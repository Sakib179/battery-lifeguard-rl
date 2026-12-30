"""Test whether adding labeled MATR source cells improves external archive transfer."""

from . import transformer42_archive as archive
from . import transfer40
from .score42 import compare
import numpy as np
import pandas as pd
import torch


def run():
    torch.set_num_threads(1)
    audit = pd.read_csv(archive.SOURCE / "audit.csv")
    eligible = audit[audit.status == "eligible"].groupby("dataset").cell_id.apply(set)
    source = {}
    for name in transfer40.SOURCE:
        source.update(archive.archived_capacity(name, eligible[name]))
    assert len(source) == 111
    manifest = pd.read_csv(archive.UNSEEN / "manifest.csv").query("archive == 'MATR'")
    assert len(manifest) == 88 and set(manifest.cell).isdisjoint(source)
    for cell in manifest.itertuples():
        capacity = pd.read_csv(archive.UNSEEN / "cache" / f"{cell.cell}.csv").iloc[:cell.eol]
        np.testing.assert_array_equal(capacity.cycle, np.arange(1, cell.eol + 1))
        assert (capacity.soh.iloc[:-1] > .8).all() and capacity.soh.iloc[-1] <= .8
        source[cell.cell] = capacity.soh.to_numpy()

    print(f"Training on {len(source)} cells including {len(manifest)} MATR labels.", flush=True)
    baseline = transfer40.fit(source)
    modes = ("landmarks", "recent_patches")
    models = {mode: archive.fit(source, mode, seed=42) for mode in modes}
    saved = pd.read_csv(archive.SOURCE / "transfer.csv")
    rows = []
    predictions = []
    for dataset in ("SNL", "Stanford"):
        group = saved[saved.dataset == dataset].reset_index(drop=True)
        cells = archive.archived_capacity(dataset, eligible[dataset])
        query_cells = {key: cells[key] for key in sorted(group.cell_id.unique())}
        assert set(query_cells).isdisjoint(source)
        features, order = transfer40.matrix(query_cells)
        lookup = order.assign(point=baseline(features, order.cycle.to_numpy()))
        group = group.merge(lookup, on=["cell_id", "cycle", "truth"], validate="one_to_one")
        assert len(group) == len(saved[saved.dataset == dataset])
        group = group.rename(columns={"point": "expanded_ensemble", "zero": "original"})
        for mode, model in models.items():
            group[mode] = model(query_cells, group)
        group["attention_blend"] = .75 * group.expanded_ensemble + .25 * group[list(modes)].mean(axis=1)
        methods = ["original", "expanded_ensemble", *modes, "attention_blend"]
        reference = group.rename(columns={"original": "point"})
        for method in methods:
            metrics = compare(reference, group.rename(columns={method: "point"}))
            rows.append(dict(dataset=dataset, method=method, **metrics.loc["candidate"].to_dict()))
        predictions.append(group[["dataset", "cell_id", "cycle", "truth", *methods]])
    directory = archive.OUT / "expanded_lfp"
    directory.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_csv(directory / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(directory / "metrics.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    run()
