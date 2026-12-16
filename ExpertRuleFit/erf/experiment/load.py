"""Features of one observation window with the labels of the 12 h landmark cohort, one row per admission."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from expertrulefit.config import cohort_file, data_dir, extracts_dir, features_file
from labels import landmark_labels

V = "visit_occurrence_id"
DROP_COLS = [V, "person_id", "period", "age_band"]
COHORT_HOURS = 12
CREAT = 3020564
VALID_CREAT = (10.0, 3000.0)


def cohort_labels(root: Path, deaths: str = "zero"):
    co = pd.read_parquet(cohort_file(root), columns=[V, "first_shock_start_time", "icu_end", "death_datetime", "outcome"])
    lab, flow = landmark_labels(co, hours=COHORT_HOURS, deaths=deaths)
    keep = lab.notna().to_numpy()
    return pd.DataFrame({V: co[V].to_numpy()[keep], "label": lab.to_numpy()[keep].astype(int)}), flow


def cr_chg48(hours: float, root: Path) -> pd.Series:
    co = pd.read_parquet(cohort_file(root), columns=[V, "icu_end", "first_shock_start_time"])
    w_end = pd.concat([co["first_shock_start_time"] + pd.Timedelta(hours=hours), co["icu_end"]], axis=1).min(axis=1)
    m = pd.read_parquet(extracts_dir(root) / "measurement.parquet", columns=[V, "t", "value", "concept_id"])
    m = m[(m["concept_id"] == CREAT) & m["value"].between(*VALID_CREAT)][[V, "t", "value"]]
    d = m.merge(pd.DataFrame({V: co[V], "w_end": w_end}), on=V, how="inner")
    d = d[(d["t"] < d["w_end"]) & (d["t"] >= d["w_end"] - pd.Timedelta(hours=48))]
    g = d.sort_values([V, "t", "value"], kind="stable").groupby(V)["value"]
    return (g.last() - g.min()).where(g.size() >= 2)


def load_window(hours: int, root=None, deaths: str = "zero"):
    """(X, y, groups, flow) for one window, with NaN kept in X and person_id as groups."""
    root = Path(root) if root is not None else data_dir()
    lab, flow = cohort_labels(root, deaths)
    d = pd.read_parquet(features_file(hours, root)).merge(lab, on=V, how="inner", validate="one_to_one")
    d = d.reset_index(drop=True)
    flow["with features"] = int(len(d))
    d["cr_chg48"] = d[V].map(cr_chg48(hours, root))
    X = d.drop(columns=[c for c in DROP_COLS + ["label"] if c in d.columns])
    X = X.select_dtypes(include=[np.number]).astype(float)
    return X, d["label"].astype(int).to_numpy(), d["person_id"].astype("int64").to_numpy(), flow


def describe(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> dict:
    return dict(n_admissions=int(len(y)), n_patients=int(len(np.unique(groups))),
                n_events=int(y.sum()), event_rate=round(float(y.mean()), 4), n_features=int(X.shape[1]),
                missing_share={c: round(float(v), 3) for c, v in X.isna().mean().items() if v > 0})
