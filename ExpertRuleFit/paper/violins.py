"""Violins of the raw values behind the model variables in [t0, t0 + 12 h) (creatinine from ICU admission), by outcome,
with % missing per window;
and the share of admissions with each binary input per window.

    python paper/violins.py [--out paper/output/violins]
"""
import argparse
import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
COMPLETE = HERE.parent
sys.modules.setdefault("bq", types.ModuleType("bq"))  # features.py imports bq, which opens a bigquery client
sys.path[:0] = [str(COMPLETE / "erf" / "src"), str(COMPLETE / "erf" / "experiment"), str(COMPLETE / "cohort"),
                str(HERE)]
import features as F  # noqa: E402
from plot_style import GRAYS, GRID, INK, INK2, MUTED, SERIES, SURFACE, kde_shape, style  # noqa: E402
from load import cohort_labels, load_window  # noqa: E402
from privacy import check_outputs  # noqa: E402

ROOT = COMPLETE / "data_local"
V = F.V
WINDOWS = (3, 6, 9, 12)
MIN_CELL = 20
GROUPS = [("all", "All"), (0, "No AKI"), (1, "AKI")]
VARS = [("creatinine", "Creatinine", "µmol/L"), ("urine_output", "Urine output", "mL/kg/h"), ("map", "MAP", "mmHg"),
        ("cvp", "CVP", "mmHg"), ("lactate", "Lactate", "mmol/L"), ("chloride", "Chloride", "mmol/L"),
        ("nee", "NEE", "µg/kg/min"), ("age", "Age", "years")]
BINARY = [("inotrope_any", "Any inotrope"), ("hes_given", "Hydroxyethyl starch"), ("nephrotox_48h", "Nephrotoxic drug"),
          ("nephrotox_48h_noproph", "Nephrotoxic drug, without prophylactic vancomycin"),
          ("therapeutic_abx", "Therapeutic antibiotics"), ("surgery_cardiac", "Cardiac surgery")]


def cohort(hours, labels):
    c = pd.read_parquet(ROOT / "cohort_12h.parquet")
    c = F.prepare_cohort(c[c[V].isin(labels[V])], hours)
    return c.merge(labels, on=V, how="inner", validate="one_to_one")


def nee_records(drugs, weights, coh):
    """Norepinephrine equivalent of every vasopressor infusion record that overlaps the window (µg/kg/min)."""
    d = F._infusions(drugs)
    d = d[d["ingredient"].isin(list(F.NEE_FACTOR))].copy()
    d["ug"] = pd.to_numeric(d["quantity"], errors="coerce").where(d["dose_unit"].isin(F.MASS_UNITS)) * 1000.0
    d = d[d["ug"] > 0]
    kg = d[V].map(weights).fillna(F.DEFAULT_WEIGHT).astype(float)
    d["value"] = d["ug"] / d["dur_min"] / kg * d["ingredient"].map(F.NEE_FACTOR)
    d = F._attach(d, coh)
    d = d[(d["t_start"] < d["w_end"]) & (d["t_end"] > d["t0"])]
    return d[[V, "value"]]


def values(raw, hours, labels):
    """Raw values per variable in [t0, t0 + hours), one row per value, kept in memory."""
    coh = cohort(hours, labels)
    parts = F.split_measurement(raw["measurement"], F.load_items())
    weights = F.admission_weights(raw["weights"])
    cl = parts["chloride"]
    parts["chloride"] = cl[cl["concept_id"] == F.CL_LAB]  # the model uses lab chloride only
    out = {}
    for name in ("creatinine", "lactate", "cvp", "chloride"):
        start = "icu_start" if name == "creatinine" else "t0"  # the model's creatinine counts from icu admission
        r = F._in_window(F._attach(parts[name][[V, "t", "value"]].dropna(), coh), start=start)
        out[name] = r[[V, "value"]]
    hr = F.urine_hourly(raw["measurement"], weights, coh)
    out["urine_output"] = hr[[V, "ml_kg_h"]].rename(columns={"ml_kg_h": "value"})
    m = F._in_window(F._attach(raw["map"][[V, "t", "map"]].dropna(), coh))
    out["map"] = m[[V, "map"]].rename(columns={"map": "value"})
    out["nee"] = nee_records(raw["drugs"], weights, coh)
    out["age"] = pd.DataFrame({V: coh[V], "value": F.age_mid(coh["approx_age"]).to_numpy()})  # as the model sees it
    return {k: v.merge(coh[[V, "label"]], on=V, how="inner") for k, v in out.items()}, coh


def summarise(vals, n_adm):
    """Aggregated rows only: value quantiles per outcome and % of admissions without any value."""
    rows = []
    for g, _ in GROUPS:
        v = vals if g == "all" else vals[vals["label"] == g]
        n = n_adm[g]
        with_value = v[V].nunique()
        missing = n - with_value
        row = dict(group=str(g), n_admissions=n, n_values=len(v),
                   pct_missing=np.nan if 0 < missing < MIN_CELL else round(100 * missing / n, 1))
        if len(v) >= MIN_CELL:
            q = np.percentile(v["value"], [5, 25, 50, 75, 95])
            row.update(p05=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4])
        rows.append(row)
    return rows


def violin(ax, v, i, colour, half=0.38):
    v = v[np.isfinite(v)]
    levels, counts = np.unique(v, return_counts=True)
    if len(levels) <= 10:  # banded values (age): mirrored bars instead of a smoothed shape
        w = counts / counts.max()
        ax.barh(levels, 2 * w * half, height=4, left=i - w * half, color=colour, alpha=0.35, edgecolor=colour, lw=1.2)
        y = np.array([levels[0] - 2, levels[-1] + 2])
    else:
        y, w = kde_shape(v)
        if (v >= 0).all():
            y = np.clip(y, 0, None)
        ax.fill_betweenx(y, i - w * half, i + w * half, facecolor=colour, alpha=0.35, edgecolor=colour, lw=1.2)
    p05, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    ax.vlines(i, p05, p95, color=INK2, lw=1)
    ax.vlines(i, p25, p75, color=INK2, lw=4.5)
    ax.scatter([i], [p50], s=30, color="#ffffff", edgecolor=colour, linewidth=1.8, zorder=3)
    return y[0], y[-1]


def strip(ax, m, first):
    cmap = LinearSegmentedColormap.from_list("grays", GRAYS)
    ax.imshow(np.nan_to_num(m, nan=0), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            x = m[i, j]
            txt = "-" if np.isnan(x) else (f"{x:.0f}" if x >= 1 or x == 0 else "<1")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="#ffffff" if x > 55 else INK)
    ax.set_xticks(range(len(GROUPS)), [lbl for _, lbl in GROUPS], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(WINDOWS)), [f"{h} h" for h in WINDOWS], fontsize=7.5)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(np.arange(-0.5, len(GROUPS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(WINDOWS)), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if first:
        ax.set_ylabel("% missing", fontsize=7.5, color=INK2)


def binary_inputs():
    """Share of admissions with each binary input (1) per window, as the models see it."""
    rows = []
    for name, label in BINARY:
        row = dict(input=name, description=label)
        for h in WINDOWS:
            X, *_ = load_window(h, ROOT, "zero")
            k, n = int((X[name] == 1).sum()), len(X)
            row[f"pct_yes_{h}h"] = np.nan if 0 < k < MIN_CELL or 0 < n - k < MIN_CELL else round(100 * k / n, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def figure(by_window, summary, out):
    style()
    fig = plt.figure(figsize=(14, 8.8))
    outer = fig.add_gridspec(2, 4, hspace=0.34, wspace=0.28, top=0.86, bottom=0.09, left=0.05, right=0.99)
    for k, (name, label, unit) in enumerate(VARS):
        cell = outer[k // 4, k % 4].subgridspec(2, 1, height_ratios=[3, 1.3], hspace=0.3)
        ax = fig.add_subplot(cell[0])
        v = by_window[12][name]
        ends = [violin(ax, v.loc[v["label"] == g, "value"].to_numpy(dtype=float), i, SERIES[i])
                for i, g in enumerate((0, 1))]
        lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([])
        ax.set_ylim(lo - (hi - lo) * 0.03, hi + (hi - lo) * 0.05)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8)
        ax.set_title(f"{label} ({unit})", loc="left", fontsize=10.5, color=INK)
        s = summary[summary["variable"] == name].set_index(["window", "group"])["pct_missing"]
        m = np.array([[s.get((h, str(g)), np.nan) for g, _ in GROUPS] for h in WINDOWS], dtype=float)
        strip(fig.add_subplot(cell[1]), m, k % 4 == 0)
    fig.suptitle("Raw values behind the model variables in the first 12 h after shock onset, by outcome",
                 x=0.05, y=0.985, ha="left", fontsize=14, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.6, edgecolor=c) for c in SERIES[:2]]
    fig.legend(handles, ["No AKI by t0 + 72 h", "AKI in (t0 + 12 h, t0 + 72 h]"], loc="upper left",
               bbox_to_anchor=(0.05, 0.955), ncol=2, frameon=False, fontsize=9)
    n = summary[(summary["window"] == 12) & (summary["variable"] == "map")].set_index("group")["n_admissions"]
    fig.text(0.05, 0.012, f"Violins: all values in [t0, t0 + 12 h) of the {n['all']:,} analysed admissions "
             f"({n['1']:,} AKI, {n['0']:,} no AKI; deaths without AKI by t0 + 72 h count as no AKI); the most "
             "extreme values are not drawn. White dot = median, thick bar = 25th-75th percentile, thin line = "
             "5th-95th percentile. Creatinine counts from ICU admission (up to t0 + h), as the model's creatinine "
             "terms do. Urine output per hour (mL/kg/h); NEE = norepinephrine equivalent of each "
             "vasopressor infusion record; chloride from the laboratory only (serum or plasma), as in the model; age "
             "is stored only as a band (18-39, 40-49, ..., 80+ years) and shown at the band midpoints the model uses. "
             "Strips: % of admissions without any value in [t0, t0 + h); darker = more missing; '-' = fewer than 20 "
             "admissions.", color=MUTED, fontsize=7.5, wrap=True)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"violins_raw_12h.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "output" / "violins"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    labels, _ = cohort_labels(ROOT, "zero")
    raw = {k: pd.read_parquet(ROOT / "extracts" / f"{k}.parquet") for k in ("measurement", "map", "drugs", "weights")}
    by_window, rows = {}, []
    for h in WINDOWS:
        vals, coh = values(raw, h, labels)
        by_window[h] = vals
        n_adm = {"all": len(coh), 0: int((coh["label"] == 0).sum()), 1: int((coh["label"] == 1).sum())}
        for name, *_ in VARS:
            rows += [dict(variable=name, window=h, **r) for r in summarise(vals[name], n_adm)]
    summary = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    b = binary_inputs()
    b.to_csv(out / "binary_inputs.csv", index=False)
    cols = [f"pct_yes_{h}h" for h in WINDOWS]
    md = ["| Binary input | " + " | ".join(f"{h} h" for h in WINDOWS) + " |", "|---|" + "---|" * len(WINDOWS)]
    md += ["| " + r.description + " | " + " | ".join("<20" if pd.isna(r[c]) else f"{r[c]:.1f}" for c in cols) + " |"
           for _, r in b.iterrows()]
    md += ["", f"% of the {len(load_window(12, ROOT, 'zero')[1]):,} analysed admissions with the input = 1 in the "
           "window (drug exposures from t0 - 48 h, inotropes from t0, up to t0 + h; cardiac surgery is fixed per "
           "admission); the rest have 0."]
    (out / "binary_inputs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    figure(by_window, summary, out)
    problems = check_outputs(out)
    if problems:
        raise SystemExit(f"privacy check failed: {problems}")


if __name__ == "__main__":
    main()
