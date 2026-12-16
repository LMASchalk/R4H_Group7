"""Score LSTM test predictions with the metrics of the ERF models: AUROC, AUPRC, Brier, calibration slope and intercept, and F1, accuracy, precision and recall at a 0.5 cut-off, with 95% CIs from a patient-level bootstrap.

Self-contained: the metric functions are copies of those in metrics.py (a test checks they give the same numbers).
Scores every LSTM_{h}_predictions.csv (visit_id, probability, y) against the test part of the split file, with outcome_binary as the label.

Usage:
  python score_lstm.py --split split_12hr.csv --preds predictions --out lstm_metrics.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

V = "visit_occurrence_id"
N_BOOT, BOOT_SEED = 2000, 2026
METRICS = ["auroc", "auprc", "brier", "cal_slope", "cal_intercept", "f1", "accuracy", "precision", "recall"]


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


def cut_metrics(y, p, cut: float = 0.5) -> dict:
    """F1, accuracy, precision and recall when a predicted risk of at least ``cut`` counts as AKI."""
    y = np.asarray(y, int)
    yhat = (np.asarray(p, float) >= cut).astype(int)
    return dict(f1=float(f1_score(y, yhat, zero_division=0)), accuracy=float(accuracy_score(y, yhat)),
                precision=float(precision_score(y, yhat, zero_division=0)),
                recall=float(recall_score(y, yhat, zero_division=0)), flagged=float(yhat.mean()))


def scores(y, p) -> dict:
    return {**fold_metrics(y, p), **cut_metrics(y, p)}


def score_window(y, p, groups, n_boot: int = N_BOOT) -> dict:
    """Metrics of one window with 95% CIs from resampling patients."""
    r = scores(y, p)
    rng = np.random.default_rng(BOOT_SEED)
    pats = np.unique(groups)
    rows_of = {q: np.flatnonzero(groups == q) for q in pats}
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[q] for q in rng.choice(pats, len(pats), replace=True)])
        if y[idx].min() != y[idx].max():
            boot.append(scores(y[idx], p[idx]))
    boot = pd.DataFrame(boot)
    for k in METRICS:
        r[f"{k}_lo"], r[f"{k}_hi"] = boot[k].quantile([0.025, 0.975])
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_12hr.csv")
    ap.add_argument("--preds", default="predictions", help="folder with LSTM_{h}_predictions.csv")
    ap.add_argument("--out", default="lstm_metrics.csv")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.split)
    test = sp.loc[sp["split"] == "test", [V, "person_id", "outcome_binary"]]
    rows = []
    for f in sorted(Path(a.preds).glob("LSTM_*_predictions.csv")):
        lp = pd.read_csv(f).rename(columns={"visit_id": V})
        d = test.merge(lp, on=V, how="inner")
        r = score_window(d["outcome_binary"].to_numpy(int), d["probability"].to_numpy(float),
                         d["person_id"].to_numpy(), a.n_boot)
        rows.append(dict(window=int(f.stem.split("_")[1]), test_admissions=len(test),
                         missing_predictions=len(test) - len(d),
                         y_differs_from_outcome_binary=int((d["y"] != d["outcome_binary"]).sum()), **r))
    out = pd.DataFrame(rows).sort_values("window")
    out.to_csv(a.out, index=False)
    print(out[["window", "n", "missing_predictions", "auroc", "auprc", "brier", "cal_slope", "f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
