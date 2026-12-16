"""ERF and XGBoost variables of the 12 h cohort: one row per admission, summaries over [t0, t0 + hours)."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import bq

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_local"
EXTRACTS = DATA / "extracts"
V = "visit_occurrence_id"
ONE_H = pd.Timedelta(hours=1)
WINDOWS = (3, 6, 9, 12)
MAX_HOURS = 12  # the extracts stop at t0 + 12 h
LOOKBACK_H = 48   # drug exposures count from t0 - 48 h

CREAT = 3020564
URINE = 3014315
CL_LAB = 3014576
VANCO = 43295826
IV_ROUTE = 4171047
URINE_COMP = {"UrineCAD": "bladder", "UrineSupraPubis": "bladder", "UrineIncontinentie": "bladder",
              "UrineUP": "ileoconduit", "UrineSplint Li": "splint_l", "UrineSplint Re": "splint_r"}
URINE_LEFT_OUT = [3007123, 21491173]  # spontaneous voiding and nephrostomy, not in the outcome
UO_MAX_ML = 5000.0
COVER_MIN = 0.5  # share of an hour an hourly urine value needs
DEFAULT_WEIGHT = 80.0
WEIGHT_RANGE = (30.0, 300.0)
# updated norepinephrine equivalent score; vasopressin has no rows
NEE_FACTOR = {"norepinephrine": 1.0, "epinephrine": 1.0, "dopamine": 0.01, "phenylephrine": 0.06, "terlipressin": 10.0}
MASS_UNITS = ["mg", "µg", "g"] # for the vasopressors and erythromycin quantity holds mg when charted in a mass unit
SDD_PRODUCTS = [902722, 901845, 1717240]   # tobramycin, colistin, amphotericin b: SDD is charted on the ingredient
ADMISSION_TYPE_CONCEPTS = [37154585, 4144257]
SDD_PROCEDURE = 4128881
BP_ITEMS = {"ABP gemiddeld": "abp_mean", "ABP systolisch": "abp_sys", "ABP diastolisch": "abp_dia",
            "ABP gemiddeld II": "abp2_mean", "ABP systolisch II": "abp2_sys", "ABP diastolisch II": "abp2_dia",
            "Niet invasieve bloeddruk gemiddeld": "nibp_mean", "Niet invasieve bloeddruk systolisch": "nibp_sys",
            "Niet invasieve bloeddruk diastolisch": "nibp_dia"}
MAP_RANGE = (20, 250)
BASELINE_DAYS = 30
BASELINE_TRIM = (40.0, 400.0)
MIN_CREAT_VALUES = 3
AGE_EDGES = [-np.inf, 40, 50, 60, 70, 80, np.inf]
AGE_BANDS = ["18-39", "40-49", "50-59", "60-69", "70-79", "80+"]
AGE_MIDS = [30, 45, 55, 65, 75, 85]

TIMES = [V, "t0", "w_end", "icu_start", "icu_end", "lookback"]
VARIABLES = ["map_frac_lt65", "map_twa", "uo_run_lt05", "uo_mean", "cr_baseline", "cr_base_measured", "egfr_base",
             "cr_ratio", "cr_delta", "lac_max", "lac_last", "nee_max", "nee_end", "inotrope_any", "hes_given",
             "surgery_cardiac", "nephrotox_48h", "nephrotox_48h_noproph", "therapeutic_abx", "age_band", "age_mid",
             "cvp_mean", "mpp_mean", "cl_max", "cl_delta"]
MEASURED = ["creatinine", "lactate", "urine_output", "cvp", "chloride"]
ITEM_FILES = MEASURED + ["weight", "vasopressors", "inotropes", "colloids", "nephrotoxic_drugs", "blood_pressure"]


def load_items():
    out = {}
    for name in ITEM_FILES:
        d = pd.read_csv(HERE / "items" / f"{name}.csv", keep_default_na=False, na_values=[""])
        out[name] = d.assign(concept_id=d["concept_id"].astype("int64"))
    return out


def prepare_cohort(df, hours):
    # the row order of the cohort table the experiments were run on
    c = df.sort_values(["specialty", "first_shock_start_time", V], na_position="first", kind="stable")
    c = c.rename(columns={"first_shock_start_time": "t0"}).reset_index(drop=True)
    c["w_end"] = pd.concat([c["t0"] + pd.Timedelta(hours=hours), c["icu_end"]], axis=1).min(axis=1)
    c["lookback"] = c["t0"] - pd.Timedelta(hours=LOOKBACK_H)
    c["period"] = np.where(c["icu_start"].dt.year < 2013, "2006 block", "2013 block")
    return c


def _attach(rows, coh):
    return rows.merge(coh[TIMES], on=V, how="inner")


def _in_window(r, t="t", start="t0"):
    return r[(r[t] >= r[start]) & (r[t] < r["w_end"])]


def _per_adm(df, coh, fill=None):
    out = df.reindex(pd.Index(coh[V], name=V))
    return out if fill is None else out.fillna(fill)


def _flag(s, coh):
    return s.reindex(pd.Index(coh[V], name=V)).fillna(0).astype(int)


def split_measurement(rows, items):
    key = rows["concept_id"].astype(str) + "|" + rows["item"].astype(str)
    out = {}
    for name in MEASURED:
        k = items[name]
        out[name] = rows[key.isin(set(k["concept_id"].astype(str) + "|" + k["item"].astype(str)))]
    return out


def match_drugs(rows, kept, by_item):
    k = kept[kept["origin_table"] == "drug_exposure"]
    if not by_item:
        return rows[rows["drug_concept_id"].isin(k["concept_id"])]
    pair = pd.Series(list(zip(rows["drug_concept_id"], rows["item"])), index=rows.index)
    return rows[pair.isin(set(zip(k["concept_id"], k["item"])))]


def map_summary(rows, coh):
    m = _in_window(_attach(rows[[V, "t", "map"]].dropna(), coh)).sort_values([V, "t"], kind="stable")
    nxt = m.groupby(V)["t"].shift(-1)
    m["w"] = (nxt.fillna(m["w_end"]) - m["t"]) / ONE_H
    g = m.assign(low=m["w"] * (m["map"] < 65), wmap=m["w"] * m["map"]).groupby(V)[["w", "low", "wmap"]].sum()
    w = g["w"].where(g["w"] > 0)
    return _per_adm(pd.DataFrame({"map_frac_lt65": g["low"] / w, "map_twa": g["wmap"] / w}), coh)


def admission_weights(rows):
    w = rows.assign(kg=pd.to_numeric(rows["value"], errors="coerce"))
    w = w[w["kg"].between(*WEIGHT_RANGE)].sort_values(["t", "kg"], kind="stable")
    return w.groupby(V)["kg"].first()


def urine_intervals(rows):
    """Collection intervals per compartment: volume over the time since the previous record."""
    u = rows[(rows["concept_id"] == URINE) & rows["item"].isin(list(URINE_COMP))]
    u = u.drop_duplicates([V, "t", "item", "value"]).copy()  # urine rows are stored twice
    u["comp"] = u["item"].map(URINE_COMP)
    u["value"] = pd.to_numeric(u["value"], errors="coerce")
    u["bad"] = ~u["value"].between(0, UO_MAX_ML, inclusive="left")
    g = (u.groupby([V, "comp", "t"], as_index=False).agg(value=("value", "sum"), bad=("bad", "any"))
          .sort_values([V, "comp", "t"]))
    g["t_prev"] = g.groupby([V, "comp"])["t"].shift()
    iv = g[g["t_prev"].notna() & ~g["bad"]].copy()
    iv["rate"] = iv["value"] / ((iv["t"] - iv["t_prev"]) / ONE_H)
    return iv


def urine_hourly(rows, weights, coh):
    """Valid hourly urine output (mL/kg/h) per hour since t0, from records charted up to the window end."""
    cols = [V, "hour", "vol", "span", "weight_kg", "ml_kg_h"]
    iv = _attach(urine_intervals(rows), coh)
    iv = iv[(iv["t"] > iv["t0"]) & (iv["t"] <= iv["w_end"])].reset_index(drop=True)
    if iv.empty:
        return pd.DataFrame(columns=cols)
    hs = (iv[["t_prev", "t0"]].max(axis=1) - iv["t0"]) / ONE_H
    he = (iv["t"] - iv["t0"]) / ONE_H
    first = np.floor(hs).astype(int)
    n = (np.ceil(he).astype(int) - first).clip(lower=1)
    r = iv.loc[iv.index.repeat(n)].copy()
    r["hour"] = first.loc[r.index].to_numpy() + r.groupby(level=0).cumcount().to_numpy()
    r["lo"] = np.maximum(hs.loc[r.index].to_numpy(), r["hour"])
    r["hi"] = np.minimum(he.loc[r.index].to_numpy(), r["hour"] + 1)
    r = r[r["hi"] > r["lo"]]
    r["vol"] = r["rate"] * (r["hi"] - r["lo"])
    out = r.groupby([V, "hour"], as_index=False).agg(vol=("vol", "sum"), lo=("lo", "min"), hi=("hi", "max"))
    out["span"] = out["hi"] - out["lo"]
    out = out[out["span"] > COVER_MIN].copy()
    out["weight_kg"] = out[V].map(weights).fillna(DEFAULT_WEIGHT).astype(float)
    out["ml_kg_h"] = out["vol"] / out["span"] / out["weight_kg"]
    return out[cols].sort_values([V, "hour"]).reset_index(drop=True)


def urine_summary(rows, weights, coh):
    """Longest run of consecutive valid hours below 0.5 mL/kg/h, and total urine over weight and covered hours."""
    hr = urine_hourly(rows, weights, coh)
    if hr.empty:
        return _per_adm(pd.DataFrame(columns=["uo_run_lt05", "uo_mean"], dtype=float), coh)
    hr["low"] = hr["ml_kg_h"] < 0.5
    prev_hour = hr.groupby(V)["hour"].shift()
    prev_low = hr.groupby(V)["low"].shift().astype("boolean").fillna(False).astype(bool)
    cont = hr["low"] & prev_low & (hr["hour"] == prev_hour + 1)
    hr["run"] = (~cont).cumsum()
    runs = hr[hr["low"]].groupby([V, "run"]).size().groupby(level=0).max()
    g = hr.groupby(V).agg(vol=("vol", "sum"), span=("span", "sum"), kg=("weight_kg", "first"))
    out = pd.DataFrame({"uo_run_lt05": runs.reindex(g.index).fillna(0).astype(float),
                        "uo_mean": g["vol"] / (g["span"] * g["kg"])})
    return _per_adm(out, coh)


def _trim(s):
    return s.where(s.between(*BASELINE_TRIM))


def creatinine_baseline(rows, coh):
    """Median of the 30 days before ICU admission, else the first ICU value unless it later falls by a third."""
    c = _attach(rows[[V, "t", "value"]], coh)
    c = c[c["t"] <= c["icu_end"]]
    n = c.groupby(V).size()
    ok = pd.Index(n[n >= MIN_CREAT_VALUES].index, name=V)
    c = c[c[V].isin(ok)].assign(value=lambda d: pd.to_numeric(d["value"], errors="coerce"))
    pre = c[(c["t"] < c["icu_start"]) & (c["t"] > c["icu_start"] - pd.Timedelta(days=BASELINE_DAYS))]
    base = _trim(pre.groupby(V)["value"].median()).reindex(ok)
    measured = base.notna().astype(float)
    post = c[(c["t"] > c["icu_start"]) & c["value"].notna()].sort_values([V, "t", "value"], kind="stable")
    first, low = post.groupby(V)["value"].first(), post.groupby(V)["value"].min()
    fallback = first.where((first > 0) & (low / first >= 2 / 3)).reindex(ok)
    base = _trim(base.fillna(fallback))
    return _per_adm(pd.DataFrame({"cr_baseline": base, "cr_base_measured": measured.where(base.notna())}), coh)


def ckd_epi_2021(scr_umol, age, sex):
    s = pd.Series(sex, dtype="string").str.upper()
    fem = s.eq("FEMALE").fillna(False).to_numpy(dtype=bool)
    known = s.isin(["MALE", "FEMALE"]).fillna(False).to_numpy(dtype=bool)
    k, a = np.where(fem, 0.7, 0.9), np.where(fem, -0.241, -0.302)
    r = pd.to_numeric(pd.Series(scr_umol), errors="coerce").to_numpy(dtype=float) / 88.4 / k
    age = pd.to_numeric(pd.Series(age), errors="coerce").to_numpy(dtype=float)
    e = 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.2 * 0.9938 ** age * np.where(fem, 1.012, 1.0)
    return pd.Series(np.where(known, e, np.nan), index=pd.Series(scr_umol).index)


def age_band(age):
    return pd.cut(pd.Series(age, dtype=float), AGE_EDGES, right=False, labels=AGE_BANDS).astype("string")


def age_mid(age):
    return pd.cut(pd.Series(age, dtype=float), AGE_EDGES, right=False, labels=AGE_MIDS).astype(float)


def creatinine_summary(rows, coh):
    b = creatinine_baseline(rows, coh)
    c = _attach(rows[[V, "t", "value"]], coh)
    c = c[(c["t"] >= c["icu_start"]) & (c["t"] < c["w_end"]) & c["value"].notna()]
    last = c.sort_values([V, "t", "value"], kind="stable").groupby(V)["value"].last().reindex(b.index)
    p = coh.set_index(V).reindex(b.index)
    b["egfr_base"] = ckd_epi_2021(b["cr_baseline"], age_mid(p["approx_age"]).to_numpy(), p["sex"].to_numpy()).to_numpy()
    b["cr_ratio"] = last / b["cr_baseline"]
    b["cr_delta"] = last - b["cr_baseline"]
    return b


def _max_last(rows, coh):
    r = _in_window(_attach(rows[[V, "t", "value", "item"]].dropna(subset=["value"]), coh))
    r = r.assign(lab=~r["item"].str.contains("Astrup"))
    r = r.sort_values([V, "t", "lab", "value"], kind="stable")  # at the same moment the lab value beats the blood gas
    g = r.groupby(V)["value"]
    return g.max(), g.last()


def lactate_summary(rows, coh):
    mx, last = _max_last(rows, coh)
    return _per_adm(pd.DataFrame({"lac_max": mx, "lac_last": last}), coh)


def cvp_summary(rows, map_rows, coh):
    c = _in_window(_attach(rows[[V, "t", "value"]].dropna(), coh))
    m = _in_window(_attach(map_rows[[V, "t", "map"]].dropna(), coh))
    c = c.assign(hour=np.floor((c["t"] - c["t0"]) / ONE_H).astype(int))
    m = m.assign(hour=np.floor((m["t"] - m["t0"]) / ONE_H).astype(int))
    c = c.join(m.groupby([V, "hour"])["map"].median(), on=[V, "hour"])
    out = pd.DataFrame({"cvp_mean": c.groupby(V)["value"].mean(),
                        "mpp_mean": (c["map"] - c["value"]).groupby(c[V]).mean()})
    return _per_adm(out, coh)


def chloride_summary(rows, coh):
    r = rows[rows["concept_id"] == CL_LAB]
    mx, last = _max_last(r, coh)
    b = _attach(r[[V, "t", "value"]].dropna(), coh)
    before = b[b["t"] < b["t0"]].sort_values([V, "t", "value"], kind="stable").groupby(V)["value"].last()
    return _per_adm(pd.DataFrame({"cl_max": mx, "cl_delta": last - before}), coh)


def _infusions(rows):
    d = rows[rows["route_concept_id"] == IV_ROUTE].copy()
    d["dur_min"] = (d["t_end"] - d["t_start"]) / pd.Timedelta(minutes=1)
    return d[d["dur_min"] > 1]


def nee_summary(rows, weights, coh):
    """Highest and end-of-window norepinephrine equivalent (ug/kg/min) of the intravenous infusions running together."""
    d = _infusions(rows)
    d = d[d["ingredient"].isin(list(NEE_FACTOR))].copy()
    d["ug"] = pd.to_numeric(d["quantity"], errors="coerce").where(d["dose_unit"].isin(MASS_UNITS)) * 1000.0
    d = d[d["ug"] > 0]
    kg = d[V].map(weights).fillna(DEFAULT_WEIGHT).astype(float)
    d["nee"] = d["ug"] / d["dur_min"] / kg * d["ingredient"].map(NEE_FACTOR)
    d = _attach(d, coh)
    d["s"] = d[["t_start", "t0"]].max(axis=1)
    d["e"] = d[["t_end", "w_end"]].min(axis=1)
    d = d[d["e"] > d["s"]]
    if d.empty:
        return _per_adm(pd.DataFrame(columns=["nee_max", "nee_end"], dtype=float), coh, fill=0.0)
    ev = pd.concat([pd.DataFrame({V: d[V], "t": d["s"], "delta": d["nee"]}),
                    pd.DataFrame({V: d[V], "t": d["e"], "delta": -d["nee"]})])
    ev = ev.sort_values([V, "t", "delta"], kind="stable") # ends before starts at the same moment
    ev["level"] = ev.groupby(V)["delta"].cumsum().clip(lower=0)
    end = d[d["t_end"] >= d["w_end"]].groupby(V)["nee"].agg(math.fsum)  # exact sum, independent of row order
    return _per_adm(pd.DataFrame({"nee_max": ev.groupby(V)["level"].max(), "nee_end": end}), coh, fill=0.0)


def inotrope_any(rows, coh):
    d = _attach(_infusions(rows), coh)
    d = d[(pd.to_numeric(d["quantity"], errors="coerce") > 0) & (d["t_start"] < d["w_end"]) & (d["t_end"] > d["t0"])]
    return _flag(d.groupby(V).size().gt(0), coh)


def exposure_any(rows, coh, lookback_h=LOOKBACK_H):
    d = _attach(rows, coh)
    d = d[(d["t_start"] < d["w_end"]) & (d["t_end"] >= d["t0"] - pd.Timedelta(hours=lookback_h))]
    return _flag(d.groupby(V).size().gt(0), coh)


def nephrotox(rows, coh, flags):
    r = rows.reset_index(drop=True)
    cs = r[[V]].merge(flags[[V, "cardiac_surgery"]], on=V, how="left")["cardiac_surgery"]
    start = r[V].map(coh.set_index(V)["icu_start"])
    proph = ((r["drug_concept_id"] == VANCO) & cs.astype("boolean").fillna(False).to_numpy(dtype=bool)
             & (r["t_start"] < start + pd.Timedelta(hours=24)))
    return pd.DataFrame({"nephrotox_48h": exposure_any(r, coh), "nephrotox_48h_noproph": exposure_any(r[~proph], coh)})


def admission_flags(coh, abx, admission_type, sdd_procedure):
    a = admission_type.dropna(subset=["value"]).sort_values(["t", "value"], kind="stable")
    first = a.groupby(V)["value"].first().str.strip().str.lower()
    sdd = set(abx.loc[abx["is_sdd"], V]) | set(sdd_procedure[V])
    return pd.DataFrame({V: coh[V], "cardiac_surgery": coh["specialty"].eq("Cardiac Surgery"),
                         "sdd": coh[V].isin(sdd),
                         "elective_e1": coh[V].map(first).fillna("").str.contains("geplande chirurgie")})


def therapeutic_abx(abx, flags, coh):
    """1 if an IV J01/J02 antibiotic from t0 - 48 h is not SDD and not one of the prophylaxis patterns."""
    iv = abx["route"].astype("string").str.strip().str.lower().str.contains("intraven").fillna(False)
    a = _attach(abx[iv.to_numpy(dtype=bool) & ~abx["is_sdd"].to_numpy(dtype=bool)], coh)
    a = a[(a["t_start"] < a["w_end"]) & (a["t_end"] >= a["lookback"])]
    a = a.merge(flags[[V, "cardiac_surgery", "sdd", "elective_e1"]], on=V, how="left")
    for c in ("cardiac_surgery", "sdd", "elective_e1"):
        a[c] = a[c].astype("boolean").fillna(False).to_numpy(dtype=bool)
    ing = a["ingredient"].astype(str).str.lower()
    since = a["t_start"] - a["icu_start"]
    proph = (ing.str.contains("cefazolin")
             | (ing.str.contains("cefotaxime") & a["sdd"] & (since < pd.Timedelta(days=4)))
             | (ing.str.contains("vancomycin") & a["cardiac_surgery"] & (since < pd.Timedelta(hours=24)))
             | (ing.str.contains("erythromycin") & (pd.to_numeric(a["mg"], errors="coerce") <= 250))
             | (a["elective_e1"] & (since < pd.Timedelta(hours=24))))
    return _flag(a[~proph].groupby(V).size().gt(0), coh)


def compute(cohort, raw, items, hours):
    coh = prepare_cohort(cohort, hours)
    parts = split_measurement(raw["measurement"], items)
    w = admission_weights(raw["weights"])
    d = raw["drugs"]
    flags = admission_flags(coh, raw["antibiotics"], raw["admission_type"], raw["sdd_procedure"])
    p = coh.set_index(V)
    frames = [
        map_summary(raw["map"], coh),
        urine_summary(parts["urine_output"], w, coh),
        creatinine_summary(parts["creatinine"], coh),
        lactate_summary(parts["lactate"], coh),
        nee_summary(match_drugs(d, items["vasopressors"], by_item=False), w, coh),
        inotrope_any(match_drugs(d, items["inotropes"], by_item=False), coh).rename("inotrope_any"),
        exposure_any(match_drugs(d, items["colloids"], by_item=True), coh).rename("hes_given"),
        p["specialty"].eq("Cardiac Surgery").fillna(False).astype(int).rename("surgery_cardiac"),
        nephrotox(match_drugs(d, items["nephrotoxic_drugs"], by_item=True), coh, flags),
        therapeutic_abx(raw["antibiotics"], flags, coh).rename("therapeutic_abx"),
        pd.DataFrame({"age_band": age_band(p["approx_age"]).to_numpy(), "age_mid": age_mid(p["approx_age"]).to_numpy()},
                     index=p.index),
        cvp_summary(parts["cvp"], raw["map"], coh),
        chloride_summary(parts["chloride"], coh),
    ]
    out = pd.concat(frames, axis=1)
    return coh[[V, "person_id", "period"]].join(out, on=V)[[V, "person_id", "period"] + VARIABLES]


def _avg2(a, b):
    return f"(COALESCE({a}, {b}) + COALESCE({b}, {a})) / 2"


def _in_range(x):
    return f"IF({x} BETWEEN {MAP_RANGE[0]} AND {MAP_RANGE[1]}, {x}, NULL)"


def extract_sql(cohort_table, items):
    c = f"""WITH c AS (
  SELECT visit_occurrence_id, first_shock_start_time AS t0, icu_start, icu_end FROM `{cohort_table}`
)"""
    m = pd.concat([items[n] for n in MEASURED])
    m = m[(m["origin_table"] == "measurement") & ~m["concept_id"].isin(URINE_LEFT_OUT)]
    meas = f"""{c}
SELECT m.visit_occurrence_id, m.measurement_datetime AS t, CAST(m.value_as_number AS FLOAT64) AS value,
       m.measurement_concept_id AS concept_id, m.measurement_source_value AS item
FROM measurement AS m
JOIN c ON c.visit_occurrence_id = m.visit_occurrence_id
WHERE m.provider_id IS NOT NULL
  AND m.measurement_concept_id IN UNNEST(@cids)
  AND CONCAT(CAST(m.measurement_concept_id AS STRING), '|', m.measurement_source_value) IN UNNEST(@keys)
  AND m.measurement_datetime <= c.icu_end
  AND (m.measurement_concept_id = {CREAT}
       OR (m.measurement_datetime >= c.icu_start
           AND m.measurement_datetime < TIMESTAMP_ADD(c.t0, INTERVAL {MAX_HOURS} HOUR)))"""
    weights = f"""{c}
SELECT m.visit_occurrence_id, m.measurement_datetime AS t, CAST(m.value_as_number AS FLOAT64) AS value
FROM measurement AS m
JOIN c ON c.visit_occurrence_id = m.visit_occurrence_id
WHERE m.provider_id IS NULL
  AND m.measurement_concept_id IN UNNEST(@cids)
  AND m.value_as_number IS NOT NULL"""
    dk = pd.concat([items[n] for n in ["vasopressors", "inotropes", "colloids", "nephrotoxic_drugs"]])
    dk = dk[dk["origin_table"] == "drug_exposure"]
    drugs = f"""{c},
single AS (  -- ingredient of the single-ingredient products
  SELECT s.drug_concept_id, LOWER(ANY_VALUE(i.concept_name)) AS ingredient
  FROM drug_strength AS s
  JOIN concept AS i ON i.concept_id = s.ingredient_concept_id
  GROUP BY s.drug_concept_id
  HAVING COUNT(DISTINCT s.ingredient_concept_id) = 1
)
SELECT d.visit_occurrence_id, d.drug_concept_id, d.drug_source_value AS item, d.route_concept_id,
       d.drug_exposure_start_datetime AS t_start, d.drug_exposure_end_datetime AS t_end,
       CAST(d.quantity AS FLOAT64) AS quantity, COALESCE(TRIM(d.dose_unit_source_value), '') AS dose_unit, s.ingredient
FROM drug_exposure AS d
JOIN c ON c.visit_occurrence_id = d.visit_occurrence_id
LEFT JOIN single AS s ON s.drug_concept_id = d.drug_concept_id
WHERE d.drug_concept_id IN UNNEST(@cids)
  AND (d.drug_concept_id != 0 OR d.drug_source_value IN UNNEST(@items0))
  AND d.drug_exposure_start_datetime < TIMESTAMP_ADD(c.t0, INTERVAL {MAX_HOURS} HOUR)
  AND d.drug_exposure_end_datetime >= TIMESTAMP_SUB(c.t0, INTERVAL {LOOKBACK_H} HOUR)"""
    pivots = ",\n         ".join(f"AVG(IF(m.measurement_source_value = '{i}', CAST(m.value_as_number AS FLOAT64), NULL))"
                                f" AS {col}" for i, col in BP_ITEMS.items())
    inv_calc = f"({_avg2('abp_sys', 'abp2_sys')} + 2 * {_avg2('abp_dia', 'abp2_dia')}) / 3"
    map_sql = f"""{c},
w AS (
  SELECT m.visit_occurrence_id, m.measurement_datetime AS t,
         {pivots}
  FROM measurement AS m
  JOIN c ON c.visit_occurrence_id = m.visit_occurrence_id
  WHERE m.measurement_concept_id IN UNNEST(@cids)
    AND (m.provider_id IS NULL OR m.provider_id IS NOT NULL)
    AND m.measurement_source_value IN UNNEST(@items)
    AND m.measurement_datetime >= c.t0
    AND m.measurement_datetime < TIMESTAMP_ADD(c.t0, INTERVAL {MAX_HOURS} HOUR)
  GROUP BY 1, 2
),
x AS (  -- invasive mean, invasive from systolic and diastolic, cuff mean, cuff from systolic and diastolic
  SELECT visit_occurrence_id, t,
         COALESCE({_avg2(_in_range('abp_mean'), _in_range('abp2_mean'))}, {_in_range(inv_calc)},
                  {_in_range('nibp_mean')}, {_in_range('((nibp_sys + 2 * nibp_dia) / 3)')}) AS map
  FROM w
)
SELECT * FROM x WHERE map IS NOT NULL"""
    antibiotics = f"""{c},
prod AS (
  SELECT DISTINCT s.drug_concept_id, s.ingredient_concept_id, LOWER(i.concept_name) AS ingredient
  FROM drug_strength AS s
  JOIN concept AS i ON i.concept_id = s.ingredient_concept_id
  WHERE s.drug_concept_id IN (
    SELECT ca.descendant_concept_id
    FROM concept_ancestor AS ca
    JOIN concept AS a ON a.concept_id = ca.ancestor_concept_id
    WHERE a.vocabulary_id = 'ATC' AND REGEXP_CONTAINS(a.concept_code, r'^(J01|J02)'))
)
SELECT d.visit_occurrence_id, d.drug_exposure_start_datetime AS t_start, d.drug_exposure_end_datetime AS t_end,
       p.ingredient, d.drug_concept_id IN UNNEST(@sdd) AS is_sdd, r.concept_name AS route,
       IF(COALESCE(TRIM(d.dose_unit_source_value), '') IN UNNEST(@mass), CAST(d.quantity AS FLOAT64), NULL) AS mg
FROM drug_exposure AS d
JOIN c ON c.visit_occurrence_id = d.visit_occurrence_id
JOIN prod AS p ON p.drug_concept_id = d.drug_concept_id
LEFT JOIN concept AS r ON r.concept_id = d.route_concept_id"""
    admission_type = f"""{c}
SELECT o.visit_occurrence_id, o.observation_datetime AS t, COALESCE(o.value_as_string, o.value_source_value) AS value
FROM observation AS o
JOIN c ON c.visit_occurrence_id = o.visit_occurrence_id
WHERE o.provider_id IS NOT NULL
  AND o.observation_concept_id IN UNNEST(@cids)
  AND LOWER(TRIM(o.observation_source_value)) = 'nice opname type'"""
    sdd_procedure = f"""{c}
SELECT DISTINCT p.visit_occurrence_id
FROM procedure_occurrence AS p
JOIN c ON c.visit_occurrence_id = p.visit_occurrence_id
WHERE p.provider_id IS NOT NULL
  AND p.procedure_concept_id = {SDD_PROCEDURE}"""
    bp = items["blood_pressure"]
    return {
        "measurement": (meas, [("cids", "INT64", sorted(m["concept_id"].unique().tolist())),
                               ("keys", "STRING", sorted(set(m["concept_id"].astype(str) + "|" + m["item"])))]),
        "weights": (weights, [("cids", "INT64", sorted(items["weight"]["concept_id"].unique().tolist()))]),
        "drugs": (drugs, [("cids", "INT64", sorted(dk["concept_id"].unique().tolist())),
                          ("items0", "STRING", sorted(dk.loc[dk["concept_id"] == 0, "item"].unique().tolist()))]),
        "map": (map_sql, [("cids", "INT64", sorted(bp["concept_id"].unique().tolist())),
                          ("items", "STRING", list(BP_ITEMS))]),
        "antibiotics": (antibiotics, [("sdd", "INT64", SDD_PRODUCTS), ("mass", "STRING", MASS_UNITS)]),
        "admission_type": (admission_type, [("cids", "INT64", ADMISSION_TYPE_CONCEPTS)]),
        "sdd_procedure": (sdd_procedure, []),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cohort = pd.read_parquet(DATA / "cohort_12h.parquet")
    items = load_items()
    if a.extract:
        bq.upload(cohort, "cohort_12h")
        raw = bq.fetch(extract_sql(f"{bq.DATASET}.cohort_12h", items), a.dry_run)
        EXTRACTS.mkdir(parents=True, exist_ok=True)
        for name, df in raw.items():
            df.to_parquet(EXTRACTS / f"{name}.parquet", index=False)
    if a.compute:
        raw = {f.stem: pd.read_parquet(f) for f in EXTRACTS.glob("*.parquet")}
        (DATA / "features").mkdir(exist_ok=True)
        for h in WINDOWS:
            compute(cohort, raw, items, h).to_parquet(DATA / "features" / f"features_{h}h.parquet", index=False)


if __name__ == "__main__":
    main()
