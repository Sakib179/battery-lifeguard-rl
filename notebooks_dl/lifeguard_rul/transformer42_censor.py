"""Use HUST measurements as right-censored source trajectories for SNL transfer."""

import pickle

from . import transformer42_archive as archive
from . import transfer40
from .score42 import compare
import numpy as np
import pandas as pd
import torch


def source_cohorts():
    audit = pd.read_csv(archive.SOURCE / "audit.csv")
    eligible = audit[audit.status == "eligible"].groupby("dataset").cell_id.apply(set)
    source = {}
    for name in transfer40.SOURCE:
        source.update(archive.archived_capacity(name, eligible[name]))
    assert len(source) == 111
    manifest = pd.read_csv(archive.UNSEEN / "manifest.csv").query("archive == 'MATR'")
    matr = {}
    for cell in manifest.itertuples():
        data = pd.read_csv(archive.UNSEEN / "cache" / f"{cell.cell}.csv").iloc[:cell.eol]
        np.testing.assert_array_equal(data.cycle, np.arange(1, cell.eol + 1))
        assert (data.soh.iloc[:-1] > .8).all() and data.soh.iloc[-1] <= .8
        matr[cell.cell] = data.soh.to_numpy()

    with (archive.CACHE / "HUST.pkl").open("rb") as file:
        recorded = pickle.load(file)
    censored = {}
    for key, cell in sorted(recorded.items()):
        q = np.asarray(cell["soh"]) / 100
        if (len(q) > 100 and np.isfinite(q).all() and (q > .8).all()
                and np.array_equal(cell["cyc"], np.arange(1, len(q) + 1))):
            censored[key] = q
    return source, matr, censored, eligible, len(recorded)


def run():
    torch.set_num_threads(1)
    source, matr, censored, eligible, total = source_cohorts()
    print(f"Nominal-capacity censoring: {len(censored)}/{total} HUST records, "
          f"last measured cycles {min(map(len, censored.values()))}–{max(map(len, censored.values()))}.",
          flush=True)
    previous = pd.read_csv(archive.OUT / "predictions.csv").query("dataset == 'SNL'")
    expanded = pd.read_csv(archive.OUT / "expanded_lfp/predictions.csv").query("dataset == 'SNL'")
    keys = ["dataset", "cell_id", "cycle", "truth"]
    group = previous[keys + ["ensemble", "landmarks", "recent_patches", "attention_blend"]]
    group = group.merge(expanded[keys + ["expanded_ensemble", "landmarks",
                                        "recent_patches", "attention_blend"]],
                        on=keys, validate="one_to_one", suffixes=("", "_matr"))
    assert len(group) == len(previous) == len(expanded)
    cells = archive.archived_capacity("SNL", eligible["SNL"])
    assert set(group.cell_id).isdisjoint(set(source) | set(matr) | set(censored))
    for suffix, training, column in [
        ("hust", source, "ensemble"), ("matr_hust", source | matr, "expanded_ensemble")
    ]:
        outputs = []
        for mode in ("landmarks", "recent_patches"):
            prediction = archive.fit(training, mode, 42, censored=censored)(cells, group)
            group[f"{mode}_{suffix}"] = prediction
            outputs.append(prediction)
        group[f"attention_blend_{suffix}"] = .75 * group[column] + .25 * np.mean(outputs, axis=0)

    reference = group.rename(columns={"ensemble": "point"})
    rows = []
    for method in group.columns[len(keys):]:
        candidate = group.rename(columns={method: "point"})
        result = compare(reference, candidate).loc["candidate"].to_dict()
        rows.append(dict(method=method, **result))
    directory = archive.OUT / "censored_hust"
    directory.mkdir(parents=True, exist_ok=True)
    group.to_csv(directory / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(directory / "metrics.csv", index=False)
    pd.DataFrame([{"cell_id": cell, "last_measured_cycle": len(q),
                   "last_soh_pct_nominal": q[-1] * 100} for cell, q in censored.items()]).to_csv(
        directory / "source_censoring.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    run()
