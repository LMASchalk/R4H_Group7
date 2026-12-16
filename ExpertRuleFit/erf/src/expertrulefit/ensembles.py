"""Candidate rules from an XGBoost ensemble with R-ERF's gbm settings, extracted and pruned as in genrulesGBM."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import intrees


def _float32_lt_boundary(t: float) -> float:
    t32 = np.float32(t)
    return (float(np.nextafter(t32, np.float32(-np.inf))) + float(t32)) / 2.0


def xgb_tree_list(booster, columns, nan_columns) -> dict:
    """xgboost trees as inTrees tree matrices with strict splits, keeping the missing side only for ``nan_columns``."""
    trees = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"]
    names = list(booster.feature_names) if booster.feature_names else list(columns)
    pos = {str(c): i + 1 for i, c in enumerate(columns)}
    nan_pos = {pos[str(c)] for c in nan_columns}
    out = []
    for tr in trees:
        lc, rc = tr["left_children"], tr["right_children"]
        a = np.zeros((len(lc), 7))
        for k in range(len(lc)):
            if lc[k] == -1:
                a[k, :5] = [0, 0, 0, 0, -1]
                continue
            j = pos[str(names[tr["split_indices"][k]])]
            side = (1 if tr["default_left"][k] else 2) if j in nan_pos else 0
            a[k] = [lc[k] + 1, rc[k] + 1, j, _float32_lt_boundary(tr["split_conditions"][k]), 1, side, 1]
        out.append(a)
    return {"ntree": len(out), "list": out}


def genrules_xgb(X: pd.DataFrame, y, nt: int, S: int, L: int, rng: np.random.Generator) -> list[str]:
    """Rules of an XGBoost ensemble (trees of at most L splits), halved by take1 and pruned on classification error."""
    import xgboost as xgb
    X = X.reset_index(drop=True)
    X.columns = [str(c) for c in X.columns]
    y01 = np.asarray(pd.Series(y).astype(str).astype(float))
    p, N = float(np.mean(y01)), len(y01)
    clf = xgb.XGBClassifier(n_estimators=nt, learning_rate=0.01, subsample=min(1.0, (11 * np.sqrt(N) + 1) / N),
                            reg_lambda=0.0, gamma=0.0, min_child_weight=S * p * (1 - p), n_jobs=1,
                            random_state=int(rng.integers(0, 2**31 - 1)), missing=np.nan, max_depth=L,
                            grow_policy="lossguide", max_leaves=L + 1, tree_method="hist", max_bin=1024)
    clf.fit(X.astype(float), np.asarray(y01, int))
    tl = xgb_tree_list(clf.get_booster(), X.columns, [c for c in X.columns if X[c].isna().any()])
    rules = list(dict.fromkeys(r for d in range(1, L + 1) for r in intrees.extract_rules(tl, nt, d)))
    rules = [rules[k - 1] for k in intrees.take1(len(rules), rng) if k - 1 < len(rules)]
    target = np.asarray(pd.Series(y).astype(str))
    cache = {}
    metric = [m for m in (intrees.measure_rule(r, X, target, cache) for r in rules) if m[0] != "-1"]
    return list(dict.fromkeys(intrees.prune_rule(m, X, target, 0.025, cache)[3] for m in metric))
