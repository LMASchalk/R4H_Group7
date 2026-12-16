"""KDIGO AKI stages from creatinine, urine output and RRT, and the outcome class at the 12 h landmark after t0."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bq

DATA = Path(__file__).resolve().parents[1] / "data_local"
V = "visit_occurrence_id"
T = "measurement_datetime"
LANDMARK_H, HORIZON_H = 12, 72 # outcome 0: no aki; 1: aki in (t0 + 12 h, t0 + 72 h]; 2: later; 3: by t0 + 12 h or no stage
OLD_DAYS = 7   # stages from before t0 - 7 days do not count
BASELINE_DAYS = 30
BASELINE_TRIM = (40, 400)

CREATININE = """
WITH creatinine_values AS (
    SELECT m.person_id, m.visit_occurrence_id, v.visit_start_datetime, v.visit_end_datetime,
           m.measurement_datetime, m.measurement_id, m.value_as_number, m.unit_concept_id, m.provider_id
    FROM measurement AS m
    JOIN visit_occurrence AS v ON m.person_id = v.person_id AND m.visit_occurrence_id = v.visit_occurrence_id
    WHERE m.measurement_concept_id = 3020564
        AND m.provider_id IS NOT NULL
        AND m.measurement_datetime <= v.visit_end_datetime
),
eligible_visits AS (
    SELECT person_id, visit_occurrence_id
    FROM creatinine_values
    GROUP BY person_id, visit_occurrence_id
    HAVING COUNT(*) >= 3
)
SELECT c.*
FROM creatinine_values AS c
JOIN eligible_visits AS e ON c.person_id = e.person_id AND c.visit_occurrence_id = e.visit_occurrence_id
ORDER BY c.person_id, c.visit_occurrence_id, c.measurement_datetime, c.measurement_id"""

URINE = """
WITH patient_weights AS (
    SELECT person_id, visit_occurrence_id, value_as_number AS weight, unit_source_value AS weight_unit
    FROM measurement
    WHERE measurement_concept_id IN (37206608, 3025315, 3023166, 3026600, 3013762)
        AND provider_id IS NULL
        AND value_as_number IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY person_id, visit_occurrence_id ORDER BY measurement_datetime ASC NULLS LAST, measurement_id) = 1
)
SELECT m.person_id, m.visit_occurrence_id, v.visit_start_datetime, m.measurement_datetime, m.measurement_id,
       m.value_as_number, m.unit_source_value, m.unit_concept_id, w.weight, w.weight_unit
FROM measurement AS m
JOIN visit_occurrence AS v ON m.person_id = v.person_id AND m.visit_occurrence_id = v.visit_occurrence_id
JOIN patient_weights AS w ON m.person_id = w.person_id AND m.visit_occurrence_id = w.visit_occurrence_id
WHERE m.measurement_concept_id = 3014315
    AND m.provider_id IS NOT NULL
    AND m.value_as_number IS NOT NULL
    AND m.measurement_datetime >= v.visit_start_datetime
    AND m.measurement_datetime <= v.visit_end_datetime
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY m.person_id, m.visit_occurrence_id, m.measurement_datetime, m.value_as_number,
                 m.unit_concept_id, m.unit_source_value
    ORDER BY m.measurement_id) = 1
ORDER BY m.person_id, m.visit_occurrence_id, m.measurement_datetime, m.measurement_id"""

FIRST_RRT = """
SELECT visit_occurrence_id, MIN(procedure_datetime) AS measurement_datetime
FROM procedure_occurrence
WHERE procedure_concept_id IN (4051330, 4049846, 4052537, 4120120)
  AND (provider_id BETWEEN 1 AND 61 OR provider_id IS NULL)
  AND procedure_datetime IS NOT NULL
  AND visit_occurrence_id IS NOT NULL
GROUP BY visit_occurrence_id"""


def drop_old_stages(tags, t0):
    old = tags[T] < tags[V].map(t0) - pd.Timedelta(days=OLD_DAYS)
    tags.loc[old & tags["AKI_tag"].notna(), "AKI_tag"] = 0
    return tags


def running_max(tags):
    return tags.groupby(V, sort=False)["AKI_tag"].cummax().astype("Int64")


def trim(s):
    return s.where(s.between(*BASELINE_TRIM))


def creatinine_tags(c, t0):
    """Stage per value: ratio to the baseline, or stage 1 for a rise of 26.5 umol/L above the lowest value of the past 48 h."""
    value = pd.to_numeric(c["value_as_number"], errors="coerce").astype(float)
    start = c["visit_start_datetime"]
    pre = (c[T] < start) & (c[T] > start - pd.Timedelta(days=BASELINE_DAYS))
    base = trim(c[V].map(value[pre].groupby(c.loc[pre, V]).median()))
    post = (c[T] > start) & value.notna()
    first, low = value[post].groupby(c.loc[post, V]).first(), value[post].groupby(c.loc[post, V]).min()
    fallback = first.where((first > 0) & (low / first >= 2 / 3))   # no fallback when values later fall by a third
    base = trim(base.fillna(c[V].map(fallback))).astype(float)

    d = pd.DataFrame({V: c[V].astype(int), T: c[T], "creatinine": value})
    ratio = d["creatinine"] / base
    d["AKI_tag"] = np.select([ratio >= 3.0, ratio >= 2.0, ratio >= 1.5], [3, 2, 1], default=0).astype(float)
    d.loc[ratio.isna(), "AKI_tag"] = np.nan
    per_time = d.groupby([V, T], as_index=False)["creatinine"].min()
    per_time["lowest_48h"] = (per_time.groupby(V, sort=False).rolling("48h", on=T, closed="left")["creatinine"]
                              .min().to_numpy())
    d = d.merge(per_time[[V, T, "lowest_48h"]], on=[V, T], how="left")
    rise = (d["creatinine"] - d["lowest_48h"]).ge(26.5)
    d.loc[rise, "AKI_tag"] = d.loc[rise, "AKI_tag"].fillna(0).clip(lower=1)
    d = drop_old_stages(d, t0)
    d["AKI_tag"] = running_max(d)
    return d


def urine_tags(u, t0):
    """Stage per record from the running hours below 0.5 and 0.3 mL/kg/h and without urine."""
    u = u.assign(value_as_number=pd.to_numeric(u["value_as_number"]), weight=pd.to_numeric(u["weight"]))
    u = u[u["value_as_number"].between(0, 5000, inclusive="left")]
    moment = ["person_id", V, T]
    u = u.groupby(moment, as_index=False).agg({c: "sum" if c == "value_as_number" else "first"
                                               for c in u.columns if c not in moment})
    hours = u.groupby(["person_id", V])[T].diff().dt.total_seconds() / 3600
    d = pd.DataFrame({V: u[V].astype(int), T: u[T], "hours": hours,
                      "rate": u["value_as_number"] / u["weight"] / hours})

    def streak_hours(flag):
        h = d["hours"].where(flag, 0).fillna(0)
        return h.groupby([d[V], (~flag).groupby(d[V]).cumsum()]).cumsum()

    low, very_low, anuria = streak_hours(d["rate"] < 0.5), streak_hours(d["rate"] < 0.3), streak_hours(d["rate"] == 0)
    d["AKI_tag"] = np.select([(very_low >= 24) | (anuria >= 12), low >= 12, low >= 6], [3, 2, 1], default=0)
    d = drop_old_stages(d, t0)
    d["AKI_tag"] = running_max(d)
    return d


def outcome(tags, cohort):
    m = tags.merge(cohort[[V, "first_shock_start_time"]], on=V, how="inner", validate="many_to_one")
    h = (m[T] - m["first_shock_start_time"]).dt.total_seconds() / 3600
    aki = m["AKI_tag"].ge(1)
    flags = pd.DataFrame({V: m[V], "c1": aki & h.gt(LANDMARK_H) & h.le(HORIZON_H), "c2": aki & h.gt(HORIZON_H),
                          "c3": aki & h.le(LANDMARK_H)}).groupby(V).any()
    flags["c3"] |= m.groupby(V)["AKI_tag"].apply(lambda s: s.isna().all())
    out = cohort[cohort[V].isin(set(m[V]))].copy()
    out["outcome"] = 0
    for k in (2, 1, 3):  # later classes override earlier ones
        out.loc[out[V].map(flags[f"c{k}"]).eq(True), "outcome"] = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    data = bq.fetch({"creatinine": (CREATININE, []), "urine": (URINE, []), "rrt": (FIRST_RRT, [])}, a.dry_run)
    if a.dry_run:
        return
    cohort = pd.read_parquet(DATA / "shock_cohort.parquet")
    t0 = cohort.set_index(V)["first_shock_start_time"]
    rrt = drop_old_stages(data["rrt"].assign(AKI_tag=3), t0)
    tags = pd.concat([urine_tags(data["urine"], t0)[[V, T, "AKI_tag"]],
                      creatinine_tags(data["creatinine"], t0)[[V, T, "AKI_tag"]],
                      rrt.loc[rrt["AKI_tag"].gt(0), [V, T, "AKI_tag"]]], ignore_index=True).dropna(subset=[T])
    tags = (tags.groupby([V, T], as_index=False)["AKI_tag"].max()   # the highest stage at the same moment
                .sort_values([V, T]).reset_index(drop=True))
    tags["AKI_tag"] = running_max(tags).groupby(tags[V], sort=False).ffill().astype("Int64")
    outcome(tags, cohort).to_parquet(DATA / "cohort_12h.parquet", index=False)


if __name__ == "__main__":
    main()
