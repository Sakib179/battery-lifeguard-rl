"""Build the compact Notebook 30 comparison from unrounded forecasts."""
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def write(out, pred, metrics):
    full = metrics.query("window == 'full'")
    shown = full[full.model.ne("raw_history_soh_pct")]
    fig = Figure(figsize=(11,4.0), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("Current SOH   /   Error in percentage points   /   Lower is better", weight="bold")
    for i,(field, title, limit) in enumerate([("mae","Battery-balanced mean",.05),("maximum","Largest miss",1)]):
        ax = fig.add_subplot(1,2,i+1)
        ax.set_title(title,fontsize=11)
        values = shown[field]
        bars = ax.barh(range(len(values)),values,height=.62,
                       color=["#8398ad" if x.startswith("24") else "#157967" if passed else "#456696"
                              for x,passed in zip(shown.label,shown.met)])
        ax.bar_label(bars,fmt="%.4f",fontsize=9,padding=4)
        ax.set_yticks(range(len(values)),shown.label if not i else [""]*len(values))
        ax.invert_yaxis()
        ax.set_xlim(0,values.max()*1.28)
        ax.axvline(limit,color="#b85226",linestyle="--",linewidth=1.2,label=f"Target < {limit:g} pp")
        ax.legend(frameon=False,loc="lower right",fontsize=9)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.tick_params(length=0,labelsize=9)
    fig.savefig(out/"overview.png",dpi=150)
    lines = ["# Notebook 30 | Attention for current battery health","",
             "All 6,937 records from 23 batteries are included using the original five whole-battery folds. "
             "The primary MAE averages absolute errors within each battery and then across batteries equally. "
             "The pooled MAE weights each cycle equally. The maximum is the single largest miss. "
             "Targets apply to battery-balanced MAE below 0.05 pp and maximum below 1 pp. Values are percentage points.","",
             "![SOH comparison](overview.png)","",
             "| Method | MAE | Pooled MAE | Maximum | First 10 MAE | Last 20 MAE | Both targets |",
             "|---|---:|---:|---:|---:|---:|---|"]
    by = metrics.set_index(["model","window"])
    for r in full.itertuples():
        first,last = (by.loc[(r.model,w),"mae"] for w in ("first","last"))
        lines.append(f"| {r.label} | {r.mae:.5f} | {r.row_mae:.5f} | {r.maximum:.5f} | {first:.5f} | {last:.5f} | {'Yes' if r.met else 'No'} |")
    lines += ["","## When each estimate becomes available","",
        "- **Charge only** uses the completed charge and pre-load relaxation. Three learned heads query eight lagged charge tokens. Three training seeds are averaged. A causal guard limits spurious gains during abnormal recharge. The cutoff is later than Notebook 24’s 0.2 A taper.",
        "- **Charge + past discharge** uses the same current charge plus previous measured discharge health. A three-head network attends over six tokens and estimates the next change. Three random initializations are averaged. A voltage regression handles the first cycle, then training peers help during formation. A recharge correction applied to " + str(int(pred.reset.sum())) + " rows is experimental. The uncorrected attention result is included.",
        "- **Online estimates** start with either of the above and update if voltage rises by more than 100 mV in less than two seconds under stable discharge current. At that instant, the system reports the integrated current already delivered as a lower bound. The model cannot anticipate such a recording fault at charge time.",
        "- **Partial discharge** uses no past SOH. Three attention heads retrieve similar training curves and estimate remaining capacity using local slopes at the first 2.80 V crossing. An earlier alarm uses the same lower bound. This is a late estimate, with a median of %.1f minutes of discharge already observed." % (pred.ds280.median()/60),
        "","## Sensor event",""]
    for r in pred[pred.alarm_s.notna()].itertuples():
        lines.append(f"{r.cell_id}, cycle {r.cycle}. A {r.jump_v:.4f} V jump occurred {r.alarm_s:.2f} seconds after loading. "
                     f"The pre-load history estimate was {r.history_soh_pct:.4f}%. The alarm updated it to {r.alarm_pp:.4f}%. "
                     f"The recorded label is {r.observed_soh_pct:.4f}%. The normal 2.50 V cutoff was not reached. The recorded capacity can understate true health.")
    lines += ["","## Interpretation","",
              "Both pre-load estimates miss the maximum target. The online comparisons include later sensor evidence on the alarm row. Never cite these as charge-only results. Current discharge capacity is used only to verify the label. Predictions are scored without rounding or removing flagged labels.",
              "", "These are exploratory results. The original errors informed the model design and alarm rule. Only one alarm occurred. Its effectiveness on new faults is unknown. Validate on new batteries and independent sensor interruptions before deployment."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
