"""Publish the scorecard for the attention experiments."""
from matplotlib.figure import Figure
import numpy as np

HIST = "Hybrid PI-Transformer"


def comparison(frames):
    s = frames["metrics"]
    old = s[(s.batch=="All") & (((s.section=="rolling") & (s.model=="notebook28")) |
                               ((s.section!="rolling") & (s.model==HIST)))]
    new = s[(s.batch=="All") & (s.model=="attention29")]
    return new.merge(old,on=["section","protocol","subset"],suffixes=("","_old"),validate="1:1")


def figure(out, frames):
    table = comparison(frames)
    fig = Figure(figsize=(12, 5.2), layout="constrained")
    axes = fig.subplots(1,3)
    multi = frames["metrics"]
    multi = multi[(multi.section=="multi") & (multi.subset=="overall")]
    pivot = multi.pivot(index="batch", columns="model", values="mape").loc[
        ["All","2C","3C","R2.5","R3","RW"]]
    for ax, name in zip(axes,["early","rolling","multi"]):
        block = table[table.section==name]
        if name == "early":
            labels = [("History" if r.protocol=="completed_history" else "Charge") + " · " + r.subset
                      for r in block.itertuples()]
            a,b = block.mae_old,block.mae
            title = "Early RUL · MAE"
        elif name == "rolling":
            block = block[block.subset!="all_positive"]
            labels = ["Overall","50–90","100–180","SOH ≤88%","Last 50","Last 20"]
            a,b = block.mae_old,block.mae
            title = "Rolling RUL · MAE"
        else:
            labels = pivot.index
            a,b = pivot[HIST],pivot["attention29"]
            title = "Five protocols · MAPE"
        y = np.arange(len(labels))
        ax.barh(y-.16,a,height=.30,color="#94a8bd",label="Notebook 28" if name=="rolling" else "Notebook 26")
        bars = ax.barh(y+.16,b,height=.30,color="#006e68",label="Notebook 29")
        ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=9)
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.set_xlim(0,1.24*max(max(a),max(b)))
        ax.set_title(title,weight="bold",loc="left",pad=12)
        ax.set_xlabel("Percent of observed EOL" if name=="multi" else "Cycles")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=4)
        ax.grid(axis="x",color="#edf0f3")
        ax.set_axisbelow(True)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),frameon=False,ncol=2,fontsize=8)
    fig.suptitle("XJTU forecast errors     /     Lower is better",fontsize=16,fontweight="bold")
    fig.savefig(out/"overview.png",dpi=150)


def write(out, frames, config):
    figure(out,frames)
    comp = comparison(frames)
    lines = [
        "# Notebook 29 | Attention for battery life prediction", "",
        "## Was the target met?", "",
        "Early RUL requires battery MAE below 7 cycles and maximum error below 20 cycles at both checkpoints. "
        "Multi-protocol MAPE must stay below 3% across all 136 forecasts. All comparisons use full precision.",
        "", "| Study | Input | Checkpoint or stage | Cells | Points | Previous MAE | New MAE | Previous max | New max |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"
    ]
    for r in comp[comp.section!="multi"].itertuples():
        lines.append(f"| {r.section} | {r.protocol} | {r.subset} | {r.cells} | {r.rows} | {r.mae_old:.3f} | "
                     f"{r.mae:.3f} | {r.maximum_old:.3f} | {r.maximum:.3f} |")
    lines += ["", "Early and fixed comparisons use Notebook 26’s Hybrid PI-Transformer as the reference. "
        "Rolling uses Notebook 28. MAE averages absolute errors within each battery, then averages over batteries. "
        "Max is the largest individual error. All errors above are in cycles.",
        "", "## Five-protocol comparison", "",
        "MAPE is the mean of 100 × absolute RUL error divided by observed EOL. "
        "Each checkpoint has equal weight in both MAPE and the multi-protocol MAE. "
        "This measures lifetime-relative error within known protocols.", "",
        "| Group | Points | Notebook 26 MAPE | Notebook 29 MAPE | MAE (cycles) | Max (cycles) |",
        "|---|---:|---:|---:|---:|---:|"]
    s = frames["metrics"]
    for (subset,rate), group in s[s.section=="multi"].groupby(["subset","batch"],sort=False):
        if subset!="overall" and rate!="All":
            continue
        old, new = (group.set_index("model").loc[m] for m in (HIST,"attention29"))
        label = rate if subset=="overall" else "Cycle "+subset
        lines.append(f"| {label} | {int(new.rows)} | {old.mape:.3f}% | {new.mape:.3f}% | "
                     f"{new.row_mae:.3f} | {new.maximum:.3f} |")
    lines += ["", "![Error comparison](overview.png)", "", "## Model and evaluation", "",
        "- Early and rolling tests use the original five whole-battery folds, 22 verified batteries and one censored battery. "
        "Completed history ends at the preceding cycle. Current charge also permits the issue charge. "
        "The separate four-battery holdout has its own training set.",
        "- The fixed-rate endpoint is the first valid reference discharge at or below 80% of nominal capacity. "
        "The 546 matched rolling checkpoints remain primary. All 555 positive-RUL checkpoints are a sensitivity check. "
        "The final 20 and 50 cycles are defined only after forecasting.",
        "- At 3C, three trainable attention heads compare CV currents and post-discharge relaxation across batteries. "
        "For each training query the attention memory excludes its own battery. In the other voltage group, a bounded "
        "log-life estimate can extend predictions past training support. This exploratory adjustment affects few cells. "
        "The without_extension results in metrics.csv quantify its effect.",
        "- As 3C health declines, multiple heads match recent trends to training trajectories. Their reliability is "
        "estimated by holding out entire training cells. At 2C a smaller ridge model estimates lifetime from replenishment "
        "and CV expansion using at most the first 149 cycles. Its predicted EOL then stays fixed.",
        "- The five-protocol study uses its own fold assignments and published mixed-rate endpoints. It compares similar "
        "charge or discharge phases using several attention bandwidths. R2.5 and RW estimate EOL from the first 49 cycles "
        "or fewer. Later checkpoints subtract elapsed cycles. R3 uses updated discharge histories.",
        "", "## Model checks", "",
        "| Rolling model | MAE | Max |", "|---|---:|---:|"]
    for r in s[(s.section=="rolling") & (s.batch=="All") & (s.subset=="overall")].itertuples():
        lines.append(f"| {r.model} | {r.mae:.3f} | {r.maximum:.3f} |")
    lines += ["", "Patch and loghead are independent outputs of a two-block, four-head Transformer trained over three seeds. "
        "It reads five formation and five recent patches. The main attention29 forecast uses the smaller specialist models. "
        "The existing Notebook 27 TCN and Notebook 28 reference predictions were reused and checked against their original folds.",
        "", "## Uncertainty and limits", "",
        "| Study | Input | Cycle | Change | Descriptive 95% interval | Improved cells |",
        "|---|---|---|---:|---|---:|"]
    for r in frames["paired"].itertuples():
        lines.append(f"| {r.section} | {r.protocol} | {r.subset} | {r.change:+.3f} {r.unit} | "
                     f"[{r.low:+.3f}, {r.high:+.3f}] | {r.improved}/{r.cells} |")
    lines += ["", "Negative change means lower error. Intervals use 10,000 paired resamples of whole batteries within protocol. "
        "They omit model selection and training uncertainty. The multi-protocol change is in MAPE percentage points.",
        "", f"Verified {config['raw_prefixes']} raw input prefixes, {config['isolated_prefixes']} isolated fixed-rate "
        f"replays and {config['multi_prefixes']} mixed-benchmark replays. Test labels and future observations were withheld "
        "from the additional layers. See run_config.json for input and source hashes.",
        "", "**Exploratory results.** These batteries informed feature, window, protocol and model choices across repeated trials. "
        "The measured improvements may be optimistic. Freeze this recipe and test on independent cells before publication. "
        "There is no calibrated prediction interval for Notebook 29."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
