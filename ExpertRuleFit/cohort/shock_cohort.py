"""Shock cohort: ICU stays of at least 6 h with a vasopressor episode of at least 1 h; t0 is the start of the first one."""
import argparse
from pathlib import Path

import pandas as pd

import bq

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data_local"
V = "visit_occurrence_id"
VASOPRESSORS = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin", "terlipressin"]
MASS_UNITS = ["mg", "µg", "g"]   # for these drugs quantity holds mg when the dose is charted in a mass unit
MIN_ICU_H = 6
MIN_EPISODE_H = 1
GAP_MIN = 60
DOPAMINE_MIN = 5.0  # ug/kg/min
WEIGHT_RANGE = (30.0, 300.0)
DEFAULT_WEIGHT = 80.0

SPINE = f"""
SELECT v.visit_occurrence_id, v.person_id, v.visit_start_datetime AS icu_start, v.visit_end_datetime AS icu_end,
       sp.concept_name AS specialty, g.concept_name AS sex,
       EXTRACT(YEAR FROM v.visit_start_datetime) - p.year_of_birth AS approx_age, d.death_datetime
FROM visit_occurrence AS v
JOIN person AS p USING (person_id)
LEFT JOIN care_site AS cs ON cs.care_site_id = v.care_site_id
LEFT JOIN provider AS pr ON pr.provider_id = v.provider_id
LEFT JOIN concept AS sp ON sp.concept_id = pr.specialty_concept_id
LEFT JOIN concept AS g ON g.concept_id = p.gender_concept_id
LEFT JOIN death AS d ON d.person_id = v.person_id
WHERE cs.care_site_name = 'Intensive Care'
  AND TIMESTAMP_DIFF(v.visit_end_datetime, v.visit_start_datetime, SECOND) >= {MIN_ICU_H} * 3600"""

VASOPRESSOR_ROWS = """
WITH prod AS (
  SELECT DISTINCT s.drug_concept_id, s.ingredient_concept_id, LOWER(c.concept_name) AS ingredient
  FROM drug_strength AS s
  JOIN concept AS c ON c.concept_id = s.ingredient_concept_id
  WHERE LOWER(c.concept_name) IN UNNEST(@ingr)
)
SELECT de.visit_occurrence_id, de.drug_exposure_start_datetime AS t_start, de.drug_exposure_end_datetime AS t_end,
       IF(COALESCE(TRIM(de.dose_unit_source_value), '') IN UNNEST(@mass), CAST(de.quantity AS FLOAT64), NULL) AS mg,
       r.concept_name AS route, p.ingredient
FROM drug_exposure AS de
JOIN prod AS p ON p.drug_concept_id = de.drug_concept_id
LEFT JOIN concept AS r ON r.concept_id = de.route_concept_id"""

WEIGHTS = """
SELECT visit_occurrence_id, measurement_datetime AS t, CAST(value_as_number AS FLOAT64) AS value
FROM measurement
WHERE provider_id IS NULL
  AND measurement_concept_id IN UNNEST(@cids)
  AND value_as_number IS NOT NULL"""


def first_weight(w):
    w = w[w["value"].between(*WEIGHT_RANGE)].sort_values(["t", "value"], kind="stable")
    return w.groupby(V)["value"].first()


def first_episode_start(rows, icu, weights):
    """Start of the first episode of at least 1 h, built from the vasopressor rows that count."""
    r = rows.merge(icu[[V, "icu_start", "icu_end"]], on=V)
    dur_min = (r["t_end"] - r["t_start"]).dt.total_seconds() / 60
    kg = r[V].map(weights).fillna(DEFAULT_WEIGHT)
    low_dopamine = r["ingredient"].eq("dopamine") & (r["mg"] * 1000 / dur_min / kg <= DOPAMINE_MIN)
    counts = (r["route"].str.strip().str.lower().str.contains("intraven", na=False)
              & (r["t_start"] < r["icu_end"]) & (r["t_end"] > r["icu_start"])
              & (dur_min > 1) & (r["mg"] > 0) & ~low_dopamine)
    r = r[counts.to_numpy(dtype=bool)].assign(
        s=lambda d: d[["t_start", "icu_start"]].max(axis=1), e=lambda d: d[["t_end", "icu_end"]].min(axis=1))
    r = r.sort_values([V, "s", "e"])
    prev_end = r.groupby(V)["e"].cummax().groupby(r[V]).shift()
    r["ep"] = (prev_end.isna() | (r["s"] > prev_end + pd.Timedelta(minutes=GAP_MIN))).astype(int).groupby(r[V]).cumsum()
    ep = r.groupby([V, "ep"]).agg(start=("s", "min"), end=("e", "max"))
    ep = ep[(ep["end"] - ep["start"]).dt.total_seconds() / 3600 >= MIN_EPISODE_H]
    return ep.groupby(level=V)["start"].min().rename("first_shock_start_time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    weight_ids = pd.read_csv(HERE / "items" / "weight.csv")["concept_id"].astype(int).tolist()
    data = bq.fetch({"spine": (SPINE, []),
                     "vasopressors": (VASOPRESSOR_ROWS, [("ingr", "STRING", VASOPRESSORS),
                                                         ("mass", "STRING", MASS_UNITS)]),
                     "weights": (WEIGHTS, [("cids", "INT64", weight_ids)])}, a.dry_run)
    if a.dry_run:
        return
    icu = data["spine"]
    t0 = first_episode_start(data["vasopressors"], icu, first_weight(data["weights"]))
    OUT.mkdir(exist_ok=True)
    icu.merge(t0, left_on=V, right_index=True).sort_values(V).to_parquet(OUT / "shock_cohort.parquet", index=False)


if __name__ == "__main__":
    main()
