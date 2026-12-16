"""Table 1: the analysed admissions at the 12 h landmark, overall and by AKI within 72 h."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
COMPLETE = HERE.parent
sys.path[:0] = [str(COMPLETE / "erf" / "src"), str(COMPLETE / "erf" / "experiment")]
from load import cohort_labels  # noqa: E402

DATA = COMPLETE / "data_local"
OUT = HERE / "output"
V = "visit_occurrence_id"
MIN_CELL = 20
CONTINUOUS = [("cr_baseline", "Baseline creatinine, µmol/L", 0), ("egfr_base", "Baseline eGFR, mL/min/1.73 m²", 0),
              ("uo_mean", "Urine output, mL/kg/h", 2), ("uo_run_lt05", "Longest run < 0.5 mL/kg/h, h", 0),
              ("map_frac_lt65", "Share of time with MAP < 65 mmHg", 2), ("lac_max", "Highest lactate, mmol/L", 1),
              ("nee_max", "Highest norepinephrine equivalent, µg/kg/min", 2)]
BINARY = [("inotrope_any", "Inotrope infusion"), ("therapeutic_abx", "Therapeutic antibiotics"),
          ("nephrotox_48h", "Nephrotoxic drug"), ("hes_given", "Hydroxyethyl starch")]


def count(mask, n):
    k = int(mask.sum())
    return f"<{MIN_CELL}" if 0 < k < MIN_CELL else f"{k:,} ({100 * k / n:.1f})"


def median_iqr(s, digits):
    s = s.dropna()
    if len(s) < MIN_CELL:
        return "-"
    q = s.quantile([0.25, 0.5, 0.75])
    return f"{q[0.5]:.{digits}f} [{q[0.25]:.{digits}f}, {q[0.75]:.{digits}f}]"


def table(d):
    groups = {"Overall": d, "AKI": d[d["label"] == 1], "No AKI": d[d["label"] == 0]}
    rows = [["Admissions, n"] + [f"{len(g):,}" for g in groups.values()] + [""],
            ["Patients, n"] + [f"{g['person_id'].nunique():,}" for g in groups.values()] + [""]]
    for band in sorted(d["age_band"].dropna().unique()):
        rows.append([f"Age {band} y"] + [count(g["age_band"] == band, len(g)) for g in groups.values()] + [""])
    rows.append(["Female"] + [count(g["sex"] == "FEMALE", len(g)) for g in groups.values()]
                + [f"{100 * d['sex'].isna().mean():.1f}"])
    rows.append(["Cardiac surgery"] + [count(g["surgery_cardiac"] == 1, len(g)) for g in groups.values()] + [""])
    rows.append(["ICU admission 2013 or later"] + [count(g["period"] == "2013 block", len(g)) for g in groups.values()]
                + [""])
    for col, name, digits in CONTINUOUS:
        rows.append([name] + [median_iqr(g[col], digits) for g in groups.values()]
                    + [f"{100 * d[col].isna().mean():.1f}"])
    for col, name in BINARY:
        rows.append([name] + [count(g[col] == 1, len(g)) for g in groups.values()] + [""])
    return pd.DataFrame(rows, columns=["Characteristic", *groups, "Missing (%)"])


def main(deaths="zero"):
    labels, flow = cohort_labels(DATA, deaths)
    cohort = pd.read_parquet(DATA / "cohort_12h.parquet", columns=[V, "sex"])
    feats = pd.read_parquet(DATA / "features" / "features_12h.parquet")
    d = labels.merge(feats, on=V, how="left").merge(cohort, on=V, how="left")
    t = table(d)
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    body = "".join("| " + " | ".join(map(str, r)) + " |\n" for r in t.itertuples(index=False))
    notes = (f"\nValues are n (%) or median [25th, 75th percentile]. Missing: share of all {len(d):,} admissions "
             f"without a value. Counts from 1 to {MIN_CELL - 1} are shown as <{MIN_CELL}, and a median needs at least "
             f"{MIN_CELL} values. AKI: KDIGO AKI in (t0 + 12 h, t0 + 72 h] (landmark labels, "
             f"{flow['events']:,} events; deaths without AKI in the window "
             f"{'excluded' if deaths == 'exclude' else 'counted as no AKI'}). Measurements cover [t0, t0 + 12 h); "
             "baseline creatinine is the median of the "
             "30 days before ICU admission, else the first ICU value; eGFR by CKD-EPI 2021; drug exposures count from "
             "t0 - 48 h. Ages are approximate (birth year only). A patient with admissions in both groups is counted "
             "in each.\n\n"
             f"Source: data_local (cohort_12h, features_12h), labels from erf/experiment/labels.py. Made by "
             f"paper/table1.py on {date.today():%d %b %Y}.\n")
    OUT.mkdir(exist_ok=True)
    out = OUT / ("table1_deaths_excluded.md" if deaths == "exclude" else "table1.md")
    out.write_text("# Table 1: admissions at the 12 h landmark\n\n" + head + body + notes, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "zero")
