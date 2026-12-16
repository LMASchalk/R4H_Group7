"""Landmark labels (AKI within 72 h) with death matched per admission."""
from __future__ import annotations

import numpy as np
import pandas as pd

V = "visit_occurrence_id"
MIN_CELL = 20
DEATHS = ("zero", "exclude")


def landmark_labels(cohort: pd.DataFrame, hours: float = 12, horizon: float = 72, deaths: str = "zero"):
    """Label aligned with ``cohort`` (1, 0, NaN = excluded); deaths without AKI in the window count as 0 or are excluded."""
    if deaths not in DEATHS:
        raise ValueError(f"deaths must be one of {DEATHS}")
    pre = cohort["outcome"]
    t0 = pd.to_datetime(cohort["first_shock_start_time"])
    landmark, end = t0 + pd.Timedelta(hours=hours), t0 + pd.Timedelta(hours=horizon)
    death = pd.to_datetime(cohort["death_datetime"])
    icu_end = pd.to_datetime(cohort["icu_end"])

    flow = {"admissions": int(len(cohort))}
    keep = pre.isin([0, 1, 2]).to_numpy().copy()
    flow["classes 0-2"] = int(keep.sum())

    own_early_death = (death < landmark).to_numpy() # nat compares false
    flow["excluded: own death before t0 + h"] = int((keep & own_early_death).sum())
    keep &= ~own_early_death

    not_in_icu = (icu_end <= landmark).to_numpy()
    flow["excluded: not in the ICU at t0 + h"] = int((keep & not_in_icu).sum())
    keep &= ~not_in_icu

    event = (pre == 1).to_numpy()
    died = ((death >= landmark) & (death <= end)).to_numpy()
    no_event_died = keep & ~event & died
    if deaths == "exclude":
        flow["excluded: died without AKI in the window"] = int(no_event_died.sum())
        keep &= ~no_event_died
    else:
        flow["0: died without AKI in the window"] = int(no_event_died.sum())

    early = keep & ~event & ~died & (icu_end < end).to_numpy()
    flow["0: discharged alive without AKI before t0 + 72 h"] = int(early.sum())

    label = pd.Series(np.where(keep, event.astype(float), np.nan), index=cohort.index, name="label")
    flow["analysed"] = int(keep.sum())
    flow["events"] = int((keep & event).sum())
    flow["event rate"] = round(flow["events"] / flow["analysed"], 4) if flow["analysed"] else None
    return label, flow


def flow_for_output(flow: dict) -> dict:
    return {k: f"<{MIN_CELL}" if isinstance(v, int) and 0 < v < MIN_CELL else v for k, v in flow.items()}
