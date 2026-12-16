"""Discrimination and calibration metrics, and calibration bins that pool across folds without row-level predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

BIN_EDGES = np.linspace(0, 1, 11)
MIN_CELL = 20  # smallest group that may be reported


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Calibration slope (logistic regression of y on logit(p)) and intercept (calibration in the large, slope fixed at 1)."""
    y = np.asarray(y, int)
    lp = _logit(p)
    slope = float(LogisticRegression(C=np.inf, max_iter=1000).fit(lp[:, None], y).coef_[0, 0])

    def nll(a):
        z = a + lp
        return float(np.sum(np.logaddexp(0, z) - y * z))

    intercept = float(minimize_scalar(nll, bounds=(-10, 10), method="bounded").x)
    return slope, intercept


def fold_metrics(y, p) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    slope, intercept = calibration_slope_intercept(y, p)
    return dict(n=int(len(y)), events=int(y.sum()), auroc=float(roc_auc_score(y, p)),
                auprc=float(average_precision_score(y, p)), brier=float(np.mean((p - y) ** 2)),
                cal_slope=slope, cal_intercept=intercept, mean_pred=float(p.mean()), event_rate=float(y.mean()))


def f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(np.asarray(y, int), np.asarray(p, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
    return float(thr[np.argmax(f1[:-1])])  # first maximum = lowest cut-off


def threshold_metrics(y, p, t) -> dict:
    y = np.asarray(y, int)
    pred = np.asarray(p, float) >= t
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return dict(threshold=float(t), accuracy=float((pred == (y == 1)).mean()), precision=precision, recall=recall, f1=f1)


def fold_bins(y, p) -> list[dict]:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    idx = np.clip(np.digitize(p, BIN_EDGES[1:-1]), 0, len(BIN_EDGES) - 2)
    return [dict(bin=int(b), lo=float(BIN_EDGES[b]), hi=float(BIN_EDGES[b + 1]), n=int((idx == b).sum()),
                 sum_pred=float(p[idx == b].sum()), sum_obs=float(y[idx == b].sum()))
            for b in range(len(BIN_EDGES) - 1)]


def pool_bins(bins) -> list[dict]:
    """Sum fold bins, merging every bin with fewer than MIN_CELL admissions into its neighbour."""
    df = pd.DataFrame(bins).groupby(["bin", "lo", "hi"], as_index=False)[["n", "sum_pred", "sum_obs"]].sum()
    df = df[df.n > 0].sort_values("bin").to_dict("records")
    merged = []
    for b in df:
        if merged and merged[-1]["n"] < MIN_CELL:
            m = merged[-1]
            m.update(hi=b["hi"], n=m["n"] + b["n"], sum_pred=m["sum_pred"] + b["sum_pred"],
                     sum_obs=m["sum_obs"] + b["sum_obs"])
        else:
            merged.append(dict(b))
    if len(merged) > 1 and merged[-1]["n"] < MIN_CELL:
        last = merged.pop()
        m = merged[-1]
        m.update(hi=last["hi"], n=m["n"] + last["n"], sum_pred=m["sum_pred"] + last["sum_pred"],
                 sum_obs=m["sum_obs"] + last["sum_obs"])
    for m in merged:
        m["mean_pred"] = m["sum_pred"] / m["n"]
        m["obs_rate"] = m["sum_obs"] / m["n"]
    return merged
