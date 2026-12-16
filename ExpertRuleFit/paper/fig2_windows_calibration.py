"""Fig. 2: AUROC by observation window (mean and SD over folds) and pooled calibration at 12 h, from aggregated data."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# results folder of experiment/run.py after experiment/report.py; default the main analysis
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "erf" / "results_windows"
SUFFIX = "" if RES.name == "results_windows" else "_" + RES.name.removeprefix("results_windows_")
OUT = Path(__file__).resolve().parent / "output"
# fixed categorical order (reference palette slots 1-5), one marker shape per model for print
MODELS = [("erf_xgb", "ERF", "#257de0", "o"), ("erf_xgb_prio", "ERF-EK", "#f47230", "s"),
          ("erf_only_unpen", "Expert-only", "#00b894", "^"), ("rulefit_xgb", "RuleFit", "#f2a600", "D"),
          ("xgboost", "XGBoost", "#ee7fac", "v")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

summ = pd.read_csv(RES / "summary.csv")
cal = pd.read_csv(RES / "calibration_pooled.csv")
cal = cal[cal["window"] == 12]

fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.4), gridspec_kw={"width_ratios": [1.35, 1]})
windows = [3, 6, 9, 12]
for i, (key, name, col, mk) in enumerate(MODELS):
    d = summ[summ["model"] == key].set_index("window").loc[windows]
    x = [w + (i - 2) * 0.28 for w in windows]  # small dodge so error bars do not overlap
    a.errorbar(x, d["auroc"], yerr=d["auroc_sd"], color=col, marker=mk, ms=4, lw=1.2, elinewidth=0.8,
               capsize=0, markeredgecolor="white", markeredgewidth=0.6, label=name, zorder=3)
a.set_xticks(windows, [f"{w} h" for w in windows])
a.set_xlabel("Observation window")
a.set_ylabel("AUROC (mean ± SD over folds)")
a.set_ylim(0.62, 0.78)
a.yaxis.grid(True, color=GRID, lw=0.6)
a.set_axisbelow(True)
a.set_title("a", loc="left", fontweight="bold", color=INK)

b.plot([0, 1], [0, 1], ls="--", lw=0.8, color=MUTED, zorder=1)
for key, name, col, mk in MODELS:
    d = cal[cal["model"] == key]
    b.plot(d["mean_pred"], d["obs_rate"], color=col, marker=mk, ms=3.5, lw=1.2,
           markeredgecolor="white", markeredgewidth=0.5, zorder=3)
b.set_xlim(0, 1)
b.set_ylim(0, 1)
b.set_aspect("equal")
b.set_xlabel("Mean predicted risk")
b.set_ylabel("Observed AKI rate")
b.grid(True, color=GRID, lw=0.6)
b.set_axisbelow(True)
b.set_title("b", loc="left", fontweight="bold", color=INK)

fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=7,
           handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / f"fig2_windows_calibration{SUFFIX}.pdf")
fig.savefig(OUT / f"fig2_windows_calibration{SUFFIX}.png", dpi=300)
