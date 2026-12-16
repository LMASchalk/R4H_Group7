"""AKI-balanced split of the 12 h landmark cohort, grouped by patient: 80/20 development/test, a 70/10 train/val cut
inside the development part (the LSTM's split) and, separately, 5 folds; the row-level file stays in data_local.

    python experiment/split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expertrulefit.config import _root, features_file  # noqa: E402
from load import V, cohort_labels   # noqa: E402

SEED = 2026


def split_file(root=None) -> Path:
    return _root(root) / "split_aki_balanced_12h.csv"


def _cut(y, groups, k):
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


def make_split(root=None) -> pd.DataFrame:
    lab, _ = cohort_labels(_root(root), "zero")
    s = pd.read_parquet(features_file(12, root), columns=[V, "person_id"]).merge(lab, on=V, how="inner",
                                                                                 validate="one_to_one")
    s["label"] = s["label"].astype(int)
    dev_i, test_i = _cut(s["label"], s["person_id"], 5)[0]
    s["part"] = "dev"
    s.loc[s.index[test_i], "part"] = "test"
    dev = s.loc[s.index[dev_i]]
    _, val_i = _cut(dev["label"], dev["person_id"], 8)[0]
    s["lstm_part"] = np.where(s["part"] == "test", "test", "train")
    s.loc[dev.index[val_i], "lstm_part"] = "val"
    s["fold"] = pd.array([pd.NA] * len(s), dtype="Int64")
    for k, (_, te) in enumerate(_cut(dev["label"], dev["person_id"], 5), start=1):
        s.loc[dev.index[te], "fold"] = k
    return s


def main():
    s = make_split()
    for col in ("part", "lstm_part"):
        if (s.groupby("person_id")[col].nunique() > 1).any():
            raise SystemExit(f"a patient is in more than one {col}")
    data = s.to_csv(index=False, lineterminator="\n").encode()
    path = split_file()
    if path.exists() and path.read_bytes() != data:
        raise SystemExit(f"{path.name} exists with other content; not overwritten")
    path.write_bytes(data)


if __name__ == "__main__":
    main()
