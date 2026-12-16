"""Markdown report with figures from the aggregated results of run.py."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import pool_bins  # noqa: E402

from expertrulefit.estimator import display_rule # noqa: E402

TITLE = "Real cohort: five models at 3, 6, 9 and 12 h on the 12 h cohort (aggregated results)"
LABEL = {"erf_xgb": "ERF (XGB rules)", "erf_xgb_prio": "ERF EKprio (optional EK penalty 0.5)",
         "erf_only_unpen": "ERF expert only, lambda = 0", "rulefit_xgb": "RuleFit (no EK)", "xgboost": "XGBoost"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
METRICS = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("brier", "Brier"), ("cal_slope", "Cal. slope"),
           ("cal_intercept", "Cal. intercept"), ("accuracy", "Accuracy"), ("precision", "Precision"),
           ("recall", "Recall"), ("f1", "F1"), ("threshold", "Cut-off"), ("n_terms", "Terms"), ("avg_rule_length", "Rule length"),
           ("prop_ek", "EK share")]
FLOW_ORDER = ["admissions", "classes 0-2", "excluded: own death before t0 + h", "excluded: not in the ICU at t0 + h",
              "excluded: died without AKI in the window", "0: died without AKI in the window",
              "0: discharged alive without AKI before t0 + 72 h",
              "analysed", "events", "event rate"]


def summary(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, w), g in folds.groupby(["model", "window"]):
        r = dict(model=m, window=w, folds=len(g))
        for k, _ in METRICS:
            if k in g and g[k].notna().any():  # older results have no threshold metrics
                r[k] = g[k].mean()
                r[k + "_sd"] = g[k].std()
        rows.append(r)
    return pd.DataFrame(rows)


def _fmt(v, k):
    if pd.isna(v):
        return "–"
    return f"{v:.1f}" if k == "n_terms" else f"{v:.3f}"


def table(s: pd.DataFrame, models) -> list[str]:
    lines = ["| Model | Window | " + " | ".join(t for _, t in METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
    for _, r in s[s.model.isin(models)].sort_values(["window", "model"]).iterrows():
        cells = [f"{_fmt(r.get(k), k)} ± {_fmt(r.get(k + '_sd'), k)}" if pd.notna(r.get(k)) else "–"
                 for k, _ in METRICS]
        lines.append(f"| {LABEL[r.model]} | {r.window} h | " + " | ".join(cells) + " |")
    return lines


def fig_auroc(s, models, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    windows = sorted(s.window.unique())
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = s[s.model == m].set_index("window").reindex(windows)
        ax.bar(np.arange(len(windows)) + i * w - 0.4 + w / 2, g["auroc"], w * 0.9, yerr=g["auroc_sd"],
               color=COLORS[i], label=LABEL[m], capsize=2)
    ax.set_xticks(range(len(windows)), [f"{x} h" for x in windows])
    ax.set_ylim(max(0.5, np.nanmin(s[s.model.isin(models)]["auroc"]) - 0.08), 1)
    ax.set_ylabel("AUROC (mean ± sd over folds)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_calibration(pooled: pd.DataFrame, models, window, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    for i, m in enumerate(models):
        g = pooled[(pooled.model == m) & (pooled.window == window)]
        if len(g):
            ax.plot(g["mean_pred"], g["obs_rate"], "-o", ms=4, color=COLORS[i], label=LABEL[m])
    ax.set_xlabel("Mean predicted risk (bin)")
    ax.set_ylabel("Observed AKI rate (bin)")
    ax.set_title(f"Calibration, {window} h window (bins ≥ 20)", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def label_section(info: dict) -> list[str]:
    first = next(iter(info.values()))
    flow = first["label_flow"]
    deaths = first.get("deaths", "exclude")  # results made before the option existed excluded the deaths
    L = ["## Label", "",
         "**Target: AKI within 72 h, assuming no AKI after ICU discharge** (`experiment/labels.py`). The start is "
         "the outcome class of `cohort/aki_outcome.py`. Deaths are matched per admission. Then:", "",
         "1. Admissions with AKI by t0 + 12 h or without an AKI tag (class 3) are excluded.",
         "2. Admissions whose own death is before t0 + 12 h are excluded.",
         "3. Admissions no longer in the ICU at t0 + 12 h are excluded (landmark eligibility).",
         "4. AKI observed in (t0 + 12 h, t0 + 72 h] = 1.",
         "5. Death without AKI in that window = " + ("excluded" if deaths == "exclude" else "0 (death competes with AKI)")
         + ", in the ICU or after discharge.",
         "6. Discharged alive without AKI = 0 (no AKI after ICU discharge is assumed).", "",
         "| Step | Admissions |", "|---|---|"]
    for k in [k for k in FLOW_ORDER if k in flow]:
        v = flow[k]
        L.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    L += ["", "Counts under 20 are shown as <20.", "",
          "**One cohort for every window:** the 12 h landmark cohort and its labels, with the same admissions and "
          "folds at every window. Admissions without AKI by t0 + 12 h have none by an earlier landmark either. Only "
          "the observation window of the features changes (data in [t0, t0 + h)), so differences between windows "
          "come from the hours of data alone.", ""]
    return L


def windows_section(folds: pd.DataFrame, info: dict) -> list[str]:
    """Metrics by window, with paired fold differences against the longest window."""
    wins = sorted(set(folds.window))
    ref = max(wins)
    L = [f"## By observation window (paired against {ref} h)", "",
         f"Same admissions, labels and folds at every window. Δ = window minus {ref} h per fold; positive "
         "Δ AUROC and negative Δ Brier are better.", "",
         "| Model | Window | AUROC | Δ AUROC (mean ± sd) | Folds better | Brier | Δ Brier |",
         "|---|---|---|---|---|---|---|"]
    for m in [m for m in LABEL if m in set(folds.model)]:
        b = folds[(folds.model == m) & (folds.window == ref)].set_index("fold")
        for w in wins:
            a = folds[(folds.model == m) & (folds.window == w)].set_index("fold")
            cells = [f"{a.auroc.mean():.3f}", "–", "–", f"{a.brier.mean():.4f}", "–"]
            common = a.index.intersection(b.index)
            if w != ref and len(common) >= 2:
                da = (a.loc[common, "auroc"] - b.loc[common, "auroc"]).astype(float)
                db = (a.loc[common, "brier"] - b.loc[common, "brier"]).astype(float)
                cells[1:3] = [f"{da.mean():+.4f} ± {da.std():.4f}", f"{int((da > 0).sum())}/{len(common)}"]
                cells[4] = f"{db.mean():+.4f}"
            L.append(f"| {LABEL[m]} | {w} h | " + " | ".join(cells) + " |")
    L.append("")
    conf = {w: info[str(w)]["ek_confirmatory"] for w in wins}
    diff = [w for w in wins if conf[w] != conf[ref]]
    if diff:
        L += ["Confirmatory expert terms that differ from the " + f"{ref} h window: "
              + "; ".join(f"{w} h: " + ", ".join(f"`{t}`" for t in conf[w]) for w in diff)
              + ". The rest of the expert list is the same at every window (thresholds chosen on 12 h).", ""]
    return L


def terms_section(results: Path) -> list[str]:
    L = ["## Final models (fitted on all admissions of a window)", ""]
    for f in sorted(results.glob("terms_*.csv")):
        L += [f"**{f.stem.replace('terms_', '')}** (top 15 terms by importance)", "",
              "| Term | Type | Coefficient | Support | Importance |", "|---|---|---|---|---|"]
        for _, r in pd.read_csv(f).head(15).iterrows():
            sup = "–" if pd.isna(r.support) else f"{r.support:.3f}"
            term = display_rule(str(r.term)).replace("|", r"\|")
            L.append(f"| `{term}` | {r.type} | {r.coefficient:+.3f} | {sup} | {r.importance:.3f} |")
        L.append("")
    return L


def status_section(results: Path) -> list[str]:
    L = ["## Expert terms in the final models", "",
         "Every expert term offered: in the model (non-zero coefficient), coefficient 0 (dropped by the "
         "lasso), or removed before the fit (support below 2.5% or above 97.5%, or a duplicate of a kept rule). "
         "Support = share of admissions the rule selects.", ""]
    for f in sorted(results.glob("ek_status_*.csv")):
        t = pd.read_csv(f)
        pen = t["penalised"].astype(object).fillna("").astype(str)
        L += [f"**{f.stem.replace('ek_status_', '')}**", "",
              "| Id | Term | Role | Status | Coefficient | Support |", "|---|---|---|---|---|---|"]
        for (_, r), p in zip(t.iterrows(), pen):
            coef = "–" if pd.isna(r.coefficient) else f"{r.coefficient:+.3f}"
            sup = "–" if pd.isna(r.support) else f"{r.support:.3f}"
            st = f"{r.status} (penalised: separation, {p})" if p else r.status
            L.append(f"| {r.id} | `{r.term}` | {r.role} | {st} | {coef} | {sup} |")
        L.append("")
        if (pen != "").any():
            L += ["A confirmatory rule marked *penalised* covers only one outcome class in the fit, so its "
                  "unpenalised coefficient would be infinite; it got the standard penalty instead. Check such a "
                  "rule for leakage or a coding error.", ""]
    return L


def confirmatory_section(folds: pd.DataFrame) -> list[str]:
    cols = ["n_demoted", "n_demoted_cv", "n_conf_removed"]
    hit = folds[(folds[cols].fillna(0) > 0).any(axis=1)]
    L = ["## Confirmatory rules: removed or penalised", ""]
    if not len(hit):
        return L + ["None: in every fold, every confirmatory rule entered the fit and stayed unpenalised.", ""]
    L += ["Folds in which a confirmatory rule was removed before the fit (support or duplicate) or penalised "
          "because it separates the classes (final fit / cv.glmnet's fold fits):", "",
          "| Model | Window | Folds | Removed | Penalised (final fit) | Penalised (cv folds) |",
          "|---|---|---|---|---|---|"]
    for (m, w), g in hit.groupby(["model", "window"]):
        cnt = {c: int((g[c].fillna(0) > 0).sum()) for c in cols}
        L.append(f"| {LABEL[m]} | {w} h | {len(g)} | {cnt['n_conf_removed']} | {cnt['n_demoted']} | "
                 f"{cnt['n_demoted_cv']} |")
    return L + [""]


def build(results: Path, out: Path, fig_prefix: str = "windows", title: str = TITLE) -> Path:
    figs = out.parent / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    keys = ["model", "window", "fold"]  # sorted, so the sums do not depend on which fold finished first
    all_folds = pd.read_csv(results / "folds.csv").sort_values(keys, ignore_index=True)
    folds = all_folds[all_folds["error"].isna()]
    s = summary(folds)
    s.to_csv(results / "summary.csv", index=False)
    bins = pd.read_csv(results / "bins.csv").sort_values(keys + ["bin"], ignore_index=True)
    pooled = pd.DataFrame([dict(model=m, window=w, **{k: r[k] for k in ("lo", "hi", "n", "mean_pred", "obs_rate")})
                           for (m, w), g in bins.groupby(["model", "window"]) for r in pool_bins(g.to_dict("records"))])
    pooled.to_csv(results / "calibration_pooled.csv", index=False)
    info = json.loads((results / "cohort_info.json").read_text())
    models = [m for m in ["erf_xgb", "erf_xgb_prio", "erf_only_unpen", "rulefit_xgb", "xgboost"] if m in set(s.model)]
    L = [f"# {title}", "",
         "Generated by `experiment/report.py`. Patient-level 5-fold cross-validation "
         "(`StratifiedGroupKFold` by patient, seed 2026); every number is a mean ± sd over the 5 test folds. "
         "Only aggregated results are stored; no identifiers or row-level predictions.", ""]
    L += label_section(info)
    L += ["## Data", "", "| Window | Admissions | Patients | Events | Event rate | Features | Expert terms used |",
          "|---|---|---|---|---|---|---|"]
    for w, d in info.items():
        dd = d["data"]
        L.append(f"| {w} h | {dd['n_admissions']} | {dd['n_patients']} | {dd['n_events']} | "
                 f"{dd['event_rate']:.3f} | {dd['n_features']} | {len(d['ek_used'])} |")
    fig_auroc(s, models, figs / f"{fig_prefix}_auroc.png")
    L += ["", "## Main comparison", "", f"![AUROC](figures/{fig_prefix}_auroc.png)", ""] + table(s, models) + [""]
    for w in sorted(pooled.window.unique()):
        fig_calibration(pooled, models, w, figs / f"{fig_prefix}_calibration_{w}h.png")
        L.append(f"![calibration {w} h](figures/{fig_prefix}_calibration_{w}h.png)")
    L.append("")
    L += windows_section(folds, info) + terms_section(results) + status_section(results)
    L += confirmatory_section(folds)
    w0 = next(iter(info))
    L += ["## Expert rules not used", "", f"From the rule list `rules/expert_rules.csv` (shown for the {w0} h window):", ""]
    L += [f"- {i} `{term}`: {why}" for i, term, why in info[w0]["ek_unmatched"]] or ["- none: every term matched a column"]
    L.append("")
    err = all_folds[all_folds["error"].notna()]
    if len(err):
        L += ["## Failed fits", ""] + [f"- {r.model} {r.window} h fold {r.fold}: {r.error}" for _, r in err.iterrows()] + [""]
    out.write_text("\n".join(L), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_windows")
    ap.add_argument("--out", default=None, help="default: REPORT.md in the results folder")
    a = ap.parse_args()
    res = Path(a.results)
    build(res, Path(a.out) if a.out else res / "REPORT.md")
