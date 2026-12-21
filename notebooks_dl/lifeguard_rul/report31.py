"""Report and figure for the paired external evaluation."""
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np


def plot(out, metrics, r):
    fig = Figure(figsize=(10,6.6),layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2,2)
    colors = ["#395987","#00816c","#888d98"]
    for ax,model,window,series,title in (
            (axes[0,0],"online","after_first",["zero","few","previous"],"Current SOH after first reading (pp)"),
            (axes[0,1],"reserve","rolling",["zero","few","support_mean"],"Rolling RUL (cycles)")):
        g = metrics[(metrics.model==model)&(metrics.window==window)]
        for i,key in enumerate(series):
            vals = g[g.method==key].set_index("dataset").loc[["SDU","Tongji"],"mae"]
            label = dict(zero="Zero-shot", few="Three cells", previous="Previous SOH",
                         support_mean="Mean life")[key]
            bars = ax.bar(np.arange(2)+.24*(i-1),vals,.22,color=colors[i],label=label)
            ax.bar_label(bars,fmt="%.3f" if model=="online" else "%.1f",fontsize=9,padding=3)
        ax.set_xticks([0,1],["SDU","Tongji"])
        ax.set_ylim(0,ax.get_ylim()[1]*1.33)
        ax.set_title(title,loc="left",fontsize=12)
        ax.set_ylabel("Mean absolute error")
        ax.legend(ncol=3,loc="upper center",fontsize=9,frameon=False)
    for ax,(ds,g) in zip(axes[1],r.query("role=='test' and cycle==50 and actual>0").groupby("dataset")):
        lo = min(g.eol.min(),g.lifetime.min(),(g.few+50).min())-20
        hi = max(g.eol.max(),g.lifetime.max(),(g.few+50).max())+20
        ax.plot([lo,hi],[lo,hi],"--",color=colors[2],lw=1,label="Perfect")
        for method,marker,c in zip(["zero","few"],["o","^"],colors):
            ax.scatter(g.eol,g[method]+50,color=c,marker=marker,s=32,label="Zero-shot" if method=="zero" else "Three cells")
        ax.set(xlabel="Observed EOL (cycle)",ylabel="Predicted EOL (cycle)",xlim=(lo,hi),ylim=(lo,hi))
        ax.set_title(f"{ds} at cycle 50  ·  {len(g)} batteries",loc="left",fontsize=12)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#edf0f4")
    fig.savefig(out/"overview.png",dpi=160)


def write(out, manifest, metrics, sensitivity, r, shift):
    plot(out,metrics,r)
    lines = ["""# External validation of current SOH and remaining life

**Three local batteries helped current SOH on Tongji. RUL did not transfer reliably to either cohort.** The SDU lifetime estimates barely vary between batteries. The calibrated model matches a simple mean-life estimate on the evaluated SDU cells.

![Mean errors and individual lifetime forecasts](overview.png)

## Fixed split

Lower is better. Each entry shows **mean absolute error / largest absolute error**. Each battery has equal weight in the mean. The maximum is the single worst checkpoint. SOH uses percentage points (pp) and RUL uses cycles. Both settings use the same test batteries for each row.

| Cohort | Estimate | Cells | Readings | Zero-shot | Few-shot | Simple baseline |
|---|---|---:|---:|---:|---:|---:|"""]
    for model,window,name,baseline in [
        ("online","all","History SOH, all",""), ("online","first","History SOH, first",""),
        ("online","after_first","History SOH, later","previous"),
        ("charge","all","Charge only, all",""),
        ("partial","all","Discharge through 2.80 V",""),
        ("reserve","rolling","Rolling RUL","support_mean"),
        ("reserve","50","RUL at 50","support_mean"),
        ("reserve","100","RUL at 100","support_mean")]:
        for ds,g in metrics[(metrics.model==model)&(metrics.window==window)].groupby("dataset"):
            d = g.set_index("method")
            n = 2 if model=="reserve" else 4
            def fmt(k):
                return f"{d.at[k,'mae']:.{n}f} / {d.at[k,'maximum']:.{n}f}" if k else "—"
            lines.append(f"| {ds} | {name} | {d.at['zero','cells']} | {d.at['zero','rows']:,} | {fmt('zero')} | {fmt('few')} | {fmt(baseline)} |")
    lines.append("""
The SOH baseline repeats the last measured SOH. The RUL baseline uses the mean observed lifetime of the same three support batteries minus the issue cycle, floored at zero. A median baseline is in metrics.csv. The 2.80 V model uses only qualifying discharges. Just one SDU support cell qualifies for that model, so its SDU result is one-shot.

## How dependent is RUL on which three batteries are available?

Every three-cell combination from verified lifetimes was used once for calibration and the remaining verified cells were scored. These overlapping splits are a sensitivity analysis. They are not independent replications or a way to pick the best split.

| Dataset | Cycle | Splits | Zero-shot MAE | Few-shot MAE | Mean-life MAE | Few-shot MAE, 10th–90th percentile |
|---|---:|---:|---:|---:|---:|---:|""")
    for v in sensitivity.itertuples():
        lines.append(f"| {v.dataset} | {v.cycle} | {v.splits} | {v.zero_mean:.2f} | {v.few_mean:.2f} | {v.mean_baseline:.2f} | {v.few_p10:.2f}–{v.few_p90:.2f} |")
    lines.append("\n## Cohorts and interpretation\n")
    for ds,g in manifest.groupby("dataset"):
        support = ", ".join(g.loc[g.role=="support","cell_id"])
        test = g[g.role=="test"]
        v = r[(r.dataset==ds)&(r.role=="test")&(r.cycle==50)&(r.actual>0)]
        h = shift[(shift.dataset==ds)&shift.verified&(shift.role=="test")]
        clipped = h[["balance_z","rise_z"]].abs().ge(3).all(axis=1).sum()
        lines.append(f"- **{ds}** used {support} for adaptation. Of {len(test)} test cells, {test.eol.isna().sum()} had no observed crossing. At cycle 50 the source model predicted EOL of {v.lifetime.min():.2f}–{v.lifetime.max():.2f} for verified cells. Actual EOL ranged from {v.eol.min():.0f} to {v.eol.max():.0f}. Both model inputs reached their clipping limits on {clipped} of {len(h)} verified test cells.")
    lines.append("""
- The RUL model limits charge balance and change in constant-voltage capacity to three source standard deviations in either direction. At cycle 50, both inputs hit the same lower bound for all verified SDU test batteries. Their predicted lifetimes become identical. Three-cell calibration shifts that value to the support mean. See feature_shift.csv for the original and clipped values.
- The Tongji history estimator passes the original SOH thresholds of MAE below 0.05 pp and maximum below 1 pp after adaptation. On SDU, repeating the previous measurement is better after the first record. A lower mean can hide worse maximum errors, as with Tongji charge-only estimates. Calibration increases Tongji partial-discharge MAE.
- The XJTU reference scores were 0.03015 pp for online SOH and 4.267 cycles for rolling RUL. The external populations, protocols and checkpoint counts differ. These are context for the scale of error.
- Tongji has just five verified test lifetimes. All RUL errors condition on an observed crossing and may underrepresent long-lived cells. A useful next experiment would train on several charge rates, model censored lifetimes and reserve a new cohort for confirmation.

## Reproduction and timing

1. Use SDU cells 1–22 and Tongji2 CY25-05_1 cells 1–23, both at 25 °C, 0.5C charge and 1C discharge. Rescale current and Ah by 2 / rated Ah to match the 2 Ah source. Preserve time and voltage. For each dataset draw three complete verified cells without replacement with NumPy seed 31. No support cell is scored on the fixed split. One shot means one labeled battery history.
2. Define SOH as 100 × maximum discharge Ah / rated Ah. Keep readings up to and including the first observation at or below 80%, or the last record for incomplete cells. Use original cycle numbers for RUL and consecutive available readings for SOH history. Tongji begins at cycle 2 and has gaps. Archive life labels are logged separately. No missing endpoint is imputed.
3. Refit Notebook 30 on 23 XJTU cells. Zero-shot means no external fitting. Online HistoryAttention sees the present charge, relaxation and earlier measured SOH. No voltage alarm occurred. The few-shot run fine-tunes a separate copy for six epochs per dataset and adapts first-charge bias and early peer memory. ChargeAttention provides a comparison without any test discharge history. The partial model requires a later voltage crossing. Both supplementary methods use support median residuals by stage (first, 2–25, later).
4. Notebook 29 has no 0.5C branch. Route to the nearest 2C branch, a ridge model trained on seven verified XJTU cells. This tests that branch under a rate shift. The 3C attention branch was not evaluated here. Forecast every ten cycles from 50, using data through the previous cycle. Freeze predicted lifetime after 150. Few-shot fits a regularized linear correction per issue age using only the three support lifetimes. Score positive observed RUL only.
5. The replay check hides the current SOH at the last available test reading through cycle 100 and removes later observations. It also masks test lifetimes and cycle-100 RUL inputs. Predictions must agree with the original run. See config.json for checks and seeds, manifest.csv for cell assignments, per_cell.csv for individual errors, and metrics.csv for pooled errors, signed bias and worst cases. The RUL prediction file includes support and censored rows for auditing.

**Dataset credits**  
SDU, *Deep sorting of reused batteries for enabling long term consistency grouping with unknown prior conditions*, Cell Reports Physical Science (2025).  
Tongji, *Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation*, Nature Communications (2022).
""")
    (out/"summary.md").write_text("\n".join(lines),encoding="utf-8")
