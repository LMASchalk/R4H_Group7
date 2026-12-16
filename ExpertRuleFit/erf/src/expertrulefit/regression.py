"""Penalised logistic regression on the term matrix, as R-ERF's ``regularized_regression``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import glmnet as G

_RULE_OPS = ("<", ">", "=", "%in%", "isna(", "notna(")


def regularized_regression(X: pd.DataFrame, y, s: str, confirmatory_cols, optional_cols, optional_penalty: float,
                           alpha: float, rng: np.random.Generator) -> dict:
    """cv.glmnet with penalty 0 for confirmatory and ``optional_penalty`` for optional columns (1-based), at lambda.1se or, for any other s, lambda = 0."""
    names = list(X.columns)
    pfac = np.ones(X.shape[1])
    if confirmatory_cols:
        pfac[np.asarray(confirmatory_cols, int) - 1] = 0.0
    if optional_cols:
        pfac[np.asarray(optional_cols, int) - 1] = optional_penalty
    y01 = np.asarray(pd.Series(y).astype(str).astype(float))
    cvfit = G.cv_glmnet_binomial(X.to_numpy(dtype=float), y01, alpha=alpha, penalty_factor=pfac, rng=rng)
    fit = cvfit["glmnet_fit"]
    a0, beta = G.coef_at(fit, [cvfit["lambda_1se"] if s == "lambda.1se" else 0.0])
    a0, beta = float(a0[0]), beta[:, 0]
    features = [n for n, b in zip(names, beta) if b != 0]
    rules = [f for f in features if any(op in str(f) for op in _RULE_OPS)]
    return dict(features=features, a0=a0, beta=beta,
                n_terms=int((np.concatenate([[a0], beta]) != 0).sum()) - 1,
                avg_rule_length=float(np.mean([r.count("&") + 1 for r in rules])) if rules else float("nan"),
                demoted_cols=[j + 1 for j in fit["demoted"]],   # confirmatory columns penalised after separation
                cv_demoted_cols=sorted({j + 1 for d in cvfit["fold_demoted"] for j in d}))
