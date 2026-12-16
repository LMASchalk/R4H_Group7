"""One-time evaluation on the held-out 20% of the AKI-balanced split: the five models with the final expert list,
fitted once per window on the development 80% (seed 2026) and scored once on the test part; aggregated outputs only.

    python experiment/split.py
    python experiment/heldout.py      # results_heldout/
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expertrulefit.config import data_dir, features_file  # noqa: E402
from load import V, cohort_labels, describe  # noqa: E402
from metrics import MIN_CELL, fold_bins, fold_metrics, pool_bins, threshold_metrics   # noqa: E402
from privacy import check_outputs # noqa: E402
from run import ERF_MODELS, MODELS, SEED, _fit, ek_status, load_setup  # noqa: E402
from split import split_file  # noqa: E402

WINDOWS = (3, 6, 9, 12)
CUT = 0.5  # one fixed cut-off for the threshold metrics of every model
N_BOOT = 2000
METRICS = ["auroc", "auprc", "brier", "cal_slope", "cal_intercept", "accuracy", "precision", "recall", "f1"]


def data(hours, root):
    """The window's data with masks of the development and test parts, in the row order of load_window."""
    X, y, g, _, ek = load_setup(hours, root)
    lab, _ = cohort_labels(root, "zero")
    ids = pd.read_parquet(features_file(hours, root), columns=[V]).merge(lab[[V]], on=V, how="inner")[V]
    part = ids.map(pd.read_csv(split_file(root), usecols=[V, "part"]).set_index(V)["part"]).to_numpy()
    dev, test = part == "dev", part == "test"
    if not (dev | test).all() or set(g[dev]) & set(g[test]):
        raise SystemExit("the split file does not match the admissions, or a patient is in both parts")
    return X, y, g, ek, dev, test


def scores(y, p) -> dict:
    return {**fold_metrics(y, p), **threshold_metrics(y, p, CUT)}


def fit_predict(name, hours, root, out):
    X, y, _, ek, dev, test = data(hours, root)
    Xd = X[dev].reset_index(drop=True)
    model, notice = _fit(name, ek, SEED, Xd, y[dev])
    if hours == 12 and name != "xgboost":
        tab = model.term_table()
        tab["n_admissions"] = int(dev.sum())
        small = tab["support"].notna() & (tab["support"] * dev.sum() < MIN_CELL)
        tab.loc[small, "term"] = f"(rule covering < {MIN_CELL} admissions, suppressed)"
        tab.loc[small, "support"] = np.nan
        tab.to_csv(Path(out) / f"terms_{name}_12h.csv", index=False)
        if ERF_MODELS[name][0]:
            ek_status(model, ek, Xd).to_csv(Path(out) / f"ek_status_{name}_12h.csv", index=False)
    return name, hours, model.predict_proba(X[test].reset_index(drop=True))[:, 1], notice


def bootstrap(y, groups, preds: dict) -> pd.DataFrame:
    """Metrics of every model in 2,000 resamples of patients, with the paired AUROC difference against ERF."""
    rng = np.random.default_rng(SEED)
    pats = np.unique(groups)
    rows_of = {q: np.flatnonzero(groups == q) for q in pats}
    out = []
    for b in range(N_BOOT):
        idx = np.concatenate([rows_of[q] for q in rng.choice(pats, len(pats), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        r = {m: scores(y[idx], p[idx]) for m, p in preds.items()}
        out += [dict(b=b, model=m, **{k: r[m][k] for k in METRICS},
                     d_auroc_vs_erf=r[m]["auroc"] - r["erf_xgb"]["auroc"]) for m in preds]
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_heldout")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args(argv)
    out, root = Path(a.out), data_dir()
    if (out / "summary.csv").exists():
        raise SystemExit(f"{out} already holds results; the test part is scored once")
    out.mkdir(parents=True, exist_ok=True)
    info, truth = {}, {}
    for h in WINDOWS:
        X, y, g, _, dev, test = data(h, root)
        truth[h] = (y[test], g[test])
        info[str(h)] = dict(development=describe(X[dev], y[dev], g[dev]), test=describe(X[test], y[test], g[test]))
    info.update(models=MODELS, seed=SEED, cut_off=CUT, n_boot=N_BOOT)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    preds, notices = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for f in [ex.submit(fit_predict, m, h, root, str(out)) for h in WINDOWS for m in MODELS]:
            m, h, p, notice = f.result()
            preds[h, m], notices[h, m] = p, notice
    rows, cal = [], []
    for h in WINDOWS:
        y, g = truth[h]
        p = {m: preds[h, m] for m in MODELS}
        boot = bootstrap(y, g, p)
        for m in MODELS:
            r = dict(window=h, model=m, **scores(y, p[m]))
            for k in METRICS:
                r[f"{k}_lo"], r[f"{k}_hi"] = boot.loc[boot.model == m, k].quantile([0.025, 0.975])
            d = boot.loc[boot.model == m, "d_auroc_vs_erf"]
            r["d_auroc_vs_erf"] = r["auroc"] - fold_metrics(y, p["erf_xgb"])["auroc"]
            r["d_auroc_vs_erf_lo"], r["d_auroc_vs_erf_hi"] = d.quantile([0.025, 0.975])
            rows.append(dict(r, notice=notices[h, m]))
        cal += [dict(window=h, model=m, **b) for m in MODELS for b in pool_bins(fold_bins(y, p[m]))]
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(cal).to_csv(out / "calibration.csv", index=False)
    problems = check_outputs(out)
    if problems:
        raise SystemExit(f"privacy check failed: {problems}")


if __name__ == "__main__":
    main()
