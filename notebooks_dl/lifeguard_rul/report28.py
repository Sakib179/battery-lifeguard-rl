"""English report and comparison figure for Notebook 28."""
import numpy as np


def figure(out, cells):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 7.5), layout="constrained")
    ax = fig.subplots(1, 2, sharey=True)
    rows = cells.sort_values(["batch", "mae"]).reset_index(drop=True)
    y = np.arange(len(rows))
    for a, name, before, after, limit in [
        (ax[0], "Average absolute error", "previous_mae", "mae", None),
        (ax[1], "Maximum absolute error", "previous_max", "maximum", 26)
    ]:
        a.hlines(y, rows[before], rows[after], color="#bcc9d3", linewidth=1.6)
        a.scatter(rows[before], y, color="#8394a5", s=29, label="Notebook 27", zorder=3)
        a.scatter(rows[after], y, color="#006e68", s=35, label="Notebook 28", zorder=4)
        a.set_title(name, loc="left", fontweight="bold", pad=12)
        a.set_xlabel("Cycles  ·  lower is better")
        a.spines[:].set_visible(False)
        a.grid(axis="x", color="#e6edf1")
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6)
        a.set_xlim(left=0)
        a.axhline((rows.batch=="2C").sum()-.5, color="#b4c2cc")
        if limit:
            a.axvline(limit, color="#b54727", linestyle="--", label="26-cycle limit")
            a.legend(frameon=False, loc="upper right", bbox_to_anchor=(1., -.095), ncol=3, fontsize=9)
    ax[0].set_yticks(y, [s.replace("XJTU_", "").replace("_battery-", "  /  ") for s in rows.cell_id])
    ax[0].invert_yaxis()
    fig.suptitle("Rolling RUL forecast errors by battery", fontsize=16, fontweight="bold")
    fig.savefig(out / "comparison.png", dpi=155)


def write(out, results, config):
    cells = results["per_cell"]
    figure(out, cells)
    metrics = results["metrics"].set_index("model")
    m = metrics.loc["hybrid"]
    ci = config["paired_bootstrap_95"]
    win = int((cells.change < 0).sum())
    worst = cells.loc[cells.maximum.idxmax()]
    text = [
        "# Notebook 28 | Remaining life on XJTU",
        "",
        f"The exploratory hybrid scored **{m.mae:.4f} cycles** in battery-balanced mean absolute error "
        f"and **{m.maximum:.4f} cycles** in maximum absolute error. "
        f"Both targets {'passed' if m.meets else 'did not jointly pass'} on the matched benchmark.",
        "",
        "## Matched comparison",
        "",
        "All models use the same 546 forecast points from 22 batteries in five whole-battery folds. "
        "The mean weights each battery equally. The maximum is the single largest absolute error. "
        "The criteria are a mean below 7 and a maximum at most 26 cycles before rounding.",
        "",
        "| Model | Battery MAE | Row MAE | Maximum | Errors above 26 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name,r in metrics.iterrows():
        text.append(f"| {name} | {r.mae:.3f} | {r.row_mae:.3f} | {r.maximum:.3f} | {int(r.over26)} |")
    text += [
        "",
        f"Average error fell on {win} of {len(cells)} batteries versus Notebook 27. "
        f"The largest new miss occurred on {worst.cell_id} at cycle {int(worst.worst_cycle)}. "
        f"The mean paired change was {cells.change.mean():+.3f} cycles. "
        f"A descriptive 95% bootstrap interval was [{ci[0]:+.3f}, {ci[1]:+.3f}] cycles "
        "using 10,000 resamples of whole batteries within each rate. It omits selection and retraining uncertainty.",
        "",
        "![Paired errors by battery](comparison.png)",
        "",
        "## Where the change comes from",
        "",
        "E0 is the prior state-aware Gaussian process. Consensus is the earlier GP and temporal convolution "
        "combination. Three alternative models use time-warped degradation curves, raw voltage profiles "
        "and cross-fitted calibration respectively. Formation combines the GP with a ridge ensemble. "
        "At 2C it measures the charge needed to replenish the previous discharge and the change in CV capacity. "
        "At 3C it splits training batteries at the largest supported gap in early discharge voltage. "
        "In the lower-voltage group the model uses early CV taper timing and current decay. In the higher-voltage group it uses current decay and resistance. "
        "A battery's group depends on its measurements. Its identity never selects a correction.",
        "",
        "New lifetime updates stop before 75% of the shortest training lifetime in the group, capped at cycle 150. "
        "Earlier estimates have a 40-cycle half-life. As measured SOH falls, the GP receives more weight. "
        "Fixed attention gives the attention TCN 25% at 3C. Health attention reduces that share near end of life. "
        "The final hybrid also increases it gradually from zero at cycle 50 to at most 25% at cycle 100. "
        "All three variants keep the same 2C prediction.",
        "",
        "## Additional checks",
        "",
        "| Subset | Batteries | Points | Earlier MAE | Hybrid MAE | Hybrid maximum |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name,group in results["slices"].groupby("subset",sort=False):
        a,b = group.itertuples(index=False)
        text.append(f"| {name} | {b.cells} | {b.rows} | {a.mae:.3f} | {b.mae:.3f} | {b.maximum:.3f} |")
    text += [
        "",
        "## Evidence and limits",
        "",
        "The endpoint is the first valid reference discharge at or below 80% of nominal capacity. "
        "Forecasts start at cycle 50 and repeat every 10 cycles. The new lifetime model uses completed cycles. "
        "The GP and attention TCN can also see the current charge. No model sees the current discharge. "
        "The right-censored battery has no measured endpoint and contributes no scored errors. "
        "The all-positive comparison includes the nine additional positive-RUL points outside the historical intersection.",
        "",
        f"Checked {config['prefixes']} raw prefixes and {config['isolated_replays']} isolated lifetime replays. "
        + ("The three attention seeds were refit per fold using Notebook 27 settings."
           if config["attention_refit"] else "The three attention seeds were reused from Notebook 27."),
        "",
        "**Exploratory evaluation.** Earlier errors informed the choice of inputs, subgroup models, "
        "timing and blend. The comparison lists representative variants, not every development trial. "
        "Fitting excludes held-out cells, but repeated design choices on these folds can make the estimates optimistic. "
        "Freeze the recipe and evaluate on new compatible batteries before claiming generalization.",
        "",
        "Open notebooks_dl/28-xjtu-formation-rul.ipynb for saved results. "
        "Use full mode to rebuild all Notebook 28 outputs.",
    ]
    (out / "summary.md").write_text("\n".join(text)+"\n", encoding="utf-8")
