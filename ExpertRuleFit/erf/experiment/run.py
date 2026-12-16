"""Three ERF variants, RuleFit and XGBoost at observation windows of 3, 6, 9 and 12 h on the 12 h landmark cohort, with patient-level 5-fold cross-validation and aggregated outputs only."""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from expert_knowledge import expert_terms  # noqa: E402
from labels import flow_for_output # noqa: E402
from load import describe, features_file, load_window   # noqa: E402
from metrics import MIN_CELL, f1_threshold, fold_bins, fold_metrics, threshold_metrics   # noqa: E402

COLUMNS = ["model", "window", "fold", "n", "events", "auroc", "auprc", "brier", "cal_slope", "cal_intercept",
           "mean_pred", "event_rate", "threshold", "accuracy", "precision", "recall", "f1", "n_terms", "avg_rule_length", "prop_ek", "n_ek_terms", "n_data_rules",
           "n_conf_in", "n_conf_removed", "n_demoted", "n_demoted_cv", "seconds", "error"]
SEED = 2026
N_FOLDS = 5
# name -> (uses expert knowledge, estimator options)
ERF_MODELS = {
    "erf_xgb": (True, {}),
    "erf_xgb_prio": (True, dict(optional_penalty=0.5)),  # ekprio: optional expert terms half penalised
    "erf_only_unpen": (True, dict(expert_only=True, s="none")), # expert terms only, lambda = 0
    "rulefit_xgb": (False, {}),
}
MODELS = list(ERF_MODELS) + ["xgboost"]
_NOTICES = (("first lambda did not converge", "confirmatory rule penalised (separation)"),
            ("confirmatory expert rule(s) removed", "confirmatory rule removed before the fit"),
            ("is constant in the training data", "constant linear term"),
            ("maxit reached", "glmnet path truncated"))


def make_model(name: str, ek: dict, seed: int):
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=1, random_state=seed,
                                 eval_metric="logloss")
    from expertrulefit.estimator import ExpertRuleFitClassifier
    uses_ek, kw = ERF_MODELS[name]
    if uses_ek:
        kw = dict(kw, **{k: ek[k] or None for k in ("confirmatory_rules", "optional_rules", "confirmatory_linear",
                                                     "optional_linear")})
    return ExpertRuleFitClassifier(random_state=seed, **kw)


def _squash(t: str) -> str:
    return "".join(str(t).split())


def erf_summary(model) -> dict:
    """Aggregated model facts for folds.csv, with the fate of the confirmatory terms."""
    if not hasattr(model, "n_terms_"):
        return {}
    tab = model.term_table()
    conf = [_squash(t) for t in (model.confirmatory_rules or []) + (model.confirmatory_linear or [])]
    in_model = {_squash(t) for t in model.confirmatory_ek_}
    removed = {_squash(t) for t in model.removed_ek_}
    st = model.state_
    return dict(n_terms=int(model.n_terms_), avg_rule_length=float(model.avg_rule_length_),
                prop_ek=float(model.prop_ek_), n_ek_terms=int(tab["type"].str.contains("expert|EK|confirmatory").sum()),
                n_data_rules=int((tab["type"] == "data rule").sum()),
                n_conf_in=sum(t in in_model for t in conf), n_conf_removed=sum(t in removed for t in conf),
                n_demoted=len(st["demoted_cols"]), n_demoted_cv=len(st["cv_demoted_cols"]))


def _fit(name, ek, seed, X, y):
    """Fit one model and return it with short codes of the package's warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", module=r"expertrulefit\.")
        model = make_model(name, ek, seed).fit(X, y)
    codes = []
    for w in caught:
        code = next((c for key, c in _NOTICES if key in str(w.message)), "other package warning")
        if code not in codes:
            codes.append(code)
    return model, "; ".join(codes)


def load_setup(hours, root, deaths="zero"):
    X, y, g, flow = load_window(hours, root, deaths)
    return X, y, g, flow, expert_terms(X.columns, hours)


def _fit_fold(name, hours, fold, tr, te, root, deaths="zero"):
    X, y, _, _, ek = load_setup(hours, root, deaths)
    t0 = time.time()
    model, notice = _fit(name, ek, SEED + fold, X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    t = f1_threshold(y[tr], model.predict_proba(X.iloc[tr])[:, 1])  # cut-off from the training fold only
    row = dict(model=name, window=hours, fold=fold, **fold_metrics(y[te], p), **threshold_metrics(y[te], p, t),
               **erf_summary(model),
               seconds=round(time.time() - t0, 1), notice=notice)
    bins = [dict(model=name, window=hours, fold=fold, **b) for b in fold_bins(y[te], p)]
    return row, bins


def folds_for(y, groups):
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


def run(models, windows, out, root=None, workers=8, deaths="zero"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folds_csv, bins_csv = out / "folds.csv", out / "bins.csv"
    for f in (folds_csv, bins_csv):
        f.unlink(missing_ok=True)
    info, jobs, first = {}, [], None
    for h in windows:
        X, y, g, flow, ek = load_setup(h, root, deaths)
        ids = pd.read_parquet(features_file(h, root), columns=["visit_occurrence_id"]).iloc[:, 0].to_numpy()
        if first is None:
            first = (ids, y, g)
        elif not (np.array_equal(ids, first[0]) and np.array_equal(y, first[1]) and np.array_equal(g, first[2])):
            raise ValueError(f"the {h} h window does not have the same admissions in the same order")
        info[str(h)] = dict(data=describe(X, y, g), label_flow=flow_for_output(flow), deaths=deaths, ek_used=ek["used_ids"],
                            ek_confirmatory=ek["confirmatory_rules"] + ek["confirmatory_linear"],
                            ek_optional=ek["optional_rules"] + ek["optional_linear"],
                            ek_unmatched=[list(u) for u in ek["unmatched"]])
        jobs += [(m, h, k, tr, te) for k, (tr, te) in enumerate(folds_for(y, g), start=1) for m in models]
    (out / "cohort_info.json").write_text(json.dumps(info, indent=1))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fit_fold, m, h, k, tr, te, root, deaths): (m, h, k) for m, h, k, tr, te in jobs}
        for f in as_completed(futs):
            m, h, k = futs[f]
            try:
                row, bins = f.result()
            except Exception as e:   # keep going; the message holds no data
                row, bins = dict(model=m, window=h, fold=k, error=type(e).__name__ + ": " + str(e)[:150]), []
            pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(folds_csv, mode="a", header=not folds_csv.exists(),
                                                                index=False)
            if bins:
                pd.DataFrame(bins).to_csv(bins_csv, mode="a", header=not bins_csv.exists(), index=False)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fit_final, m, h, root, out, deaths) for h in windows for m in models if m != "xgboost"]
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                print(f"final fit failed: {type(e).__name__}", flush=True)


def fit_final(m, h, root, out, deaths="zero"):
    X, y, _, _, ek = load_setup(h, root, deaths)
    model, _ = _fit(m, ek, SEED, X, y)
    tab = model.term_table()
    tab["n_admissions"] = len(y)
    small = tab["support"].notna() & (tab["support"] * len(y) < MIN_CELL)
    tab.loc[small, "term"] = f"(rule covering < {MIN_CELL} admissions, suppressed)"
    tab.loc[small, "support"] = np.nan
    tab.to_csv(Path(out) / f"terms_{m}_{h}h.csv", index=False)
    if ERF_MODELS[m][0]:
        ek_status(model, ek, X).to_csv(Path(out) / f"ek_status_{m}_{h}h.csv", index=False)


def ek_status(model, ek, X) -> pd.DataFrame:
    """Fate of every expert term in a fitted model: in the model, coefficient 0 or removed before the fit."""
    from expertrulefit.rules import eval_rule
    tab = model.term_table()
    coef = {_squash(t): c for t, c in zip(tab["term"], tab["coefficient"])}
    removed = {_squash(t) for t in model.removed_ek_}
    demoted = {_squash(t) for t in model.demoted_ek_}
    demoted_cv = {_squash(t) for t in model.demoted_ek_cv_}
    roles = ([(t, "confirmatory rule") for t in ek["confirmatory_rules"]]
             + [(t, "optional rule") for t in ek["optional_rules"]]
             + [(t, "confirmatory linear") for t in ek["confirmatory_linear"]]
             + [(t, "optional linear") for t in ek["optional_linear"]])
    rows = []
    for t, role in roles:
        key = _squash(t)
        sup = float(np.mean(eval_rule(t, X))) if "rule" in role else np.nan
        if key in coef:
            status, b = "in model", coef[key]
        elif key in removed:
            low = model.minsup
            status = "removed: support" if sup <= low or sup >= 1 - low else "removed: duplicate"
            b = np.nan
        else:
            status, b = "coefficient 0", 0.0
        if not np.isnan(sup) and min(sup, 1 - sup) * len(X) < MIN_CELL:
            sup = np.nan   # small cell suppressed
        penalised = "final fit" if key in demoted else "cv folds" if key in demoted_cv else ""
        rows.append(dict(id=ek["term_ids"].get(t, ""), term=t, role=role, status=status, coefficient=b, support=sup,
                         penalised=penalised))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="3,6,9,12")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default="results_windows")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deaths", default="zero", choices=["zero", "exclude"],
                    help="deaths without AKI in the outcome window: counted as 0 (main analysis) or excluded")
    a = ap.parse_args(argv)
    run([m.strip() for m in a.models.split(",")], [int(w) for w in a.windows.split(",")], a.out, workers=a.workers,
        deaths=a.deaths)


if __name__ == "__main__":
    main()
