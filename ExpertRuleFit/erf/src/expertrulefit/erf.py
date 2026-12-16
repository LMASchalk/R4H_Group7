"""Expert RuleFit: candidate rules, the term matrix with expert terms, the penalised fit and its expert-knowledge summary."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .ensembles import genrules_xgb
from .regression import regularized_regression
from .rules import contains, create_x, names_to_numbers, names_to_positions, positions_to_names, rule_matrix


def expert_rule_fit(X: pd.DataFrame, y, optional_rules=None, confirmatory_rules=None, optional_linear=None,
                    confirmatory_linear=None, expert_only=False, optional_penalty=1.0, ntree=250, L=3, S=6,
                    minsup=0.025, corelim=1.0, alpha=0.9, s="lambda.1se", rng=None) -> dict:
    """Fit ERF on X (NaN allowed) and "0"/"1" labels y; returns the state for prediction and the model summary."""
    X = X.reset_index(drop=True).copy()
    y = pd.Series(y)
    opt_rules = names_to_positions(X, optional_rules) or []
    conf_rules = names_to_positions(X, confirmatory_rules) or []
    all_rules = names_to_positions(X, list(optional_rules or []) + list(confirmatory_rules or [])) or []
    linear = names_to_numbers(X, list(optional_linear or []) + list(confirmatory_linear or []))
    opt_lin = [f"X[,{v}]" for v in names_to_numbers(X, optional_linear)]
    conf_lin = [f"X[,{v}]" for v in names_to_numbers(X, confirmatory_linear)]
    conf_set = set(conf_rules)

    def ranks(rules):  # confirmatory rules win the correlation filter, then the other expert rules
        return [0 if r in conf_set else 1 if r in set(all_rules) else 2 for r in rules]

    if expert_only:
        Xr, rules = create_x(X, all_rules, t=0, corelim=1, priority=ranks(all_rules))
    else:
        cand = genrules_xgb(X, y, nt=ntree, S=S, L=L, rng=rng) + all_rules
        Xr, rules = create_x(X, cand, t=minsup, corelim=corelim, priority=ranks(cand))
    removed = [r for r in all_rules if r not in rules]
    lost = [r for r in removed if r in conf_set]
    if lost:
        warnings.warn(f"confirmatory expert rule(s) removed before the fit (support or duplicate): "
                      f"{positions_to_names(X, lost)}")

    # linear terms: 0.4 * (x - mean) / sd on the observed values, missing values set to the mean
    mul, sdl = [], []
    for l in linear:
        col = X.iloc[:, l - 1].to_numpy(dtype=float)
        if np.isnan(col).any():
            mul.append(float(np.nanmean(col)))
            sdl.append(float(np.nanstd(col, ddof=1)))
        else:
            mul.append(float(np.mean(col)))
            sdl.append(float(np.std(col, ddof=1)))
        if not sdl[-1] > 0: # constant, or fewer than two observed values
            warnings.warn(f"linear term {X.columns[l - 1]!r} is constant in the training data; it contributes 0")
            sdl[-1] = float("inf")
    for i, l in enumerate(linear):
        name = X.columns[l - 1]
        X[name] = (0.4 * ((X[name].astype(float) - mul[i]) / sdl[i])).fillna(0.0)

    columns = ["Intercept"] + [f"X[,{l}]" for l in linear] + rules
    Xt = pd.DataFrame(np.hstack([np.ones((len(X), 1)), X.iloc[:, [l - 1 for l in linear]].to_numpy(dtype=float),
                                 np.asarray(Xr, dtype=float).reshape(len(X), -1)]),
                      columns=pd.Index(columns, dtype=object))

    def cols_of(terms):
        return [i + 1 for t in terms for i, c in enumerate(columns) if c == t]

    conf_cols, opt_cols = cols_of(conf_rules + conf_lin), cols_of(opt_rules + opt_lin)
    reg = regularized_regression(Xt, y, s=s, confirmatory_cols=conf_cols, optional_cols=opt_cols,
                                 optional_penalty=optional_penalty, alpha=alpha, rng=rng)
    ek_in = contains(opt_rules + opt_lin, reg["features"]) + contains(conf_rules + conf_lin, reg["features"])
    state = dict(columns=[str(c) for c in X.columns], rules=rules, linear_terms=linear, mul=mul, sdl=sdl,
                 xt_columns=columns, a0=reg["a0"], beta=np.asarray(reg["beta"], float), confirmatory_cols=conf_cols,
                 optional_cols=opt_cols, demoted_cols=reg["demoted_cols"], cv_demoted_cols=reg["cv_demoted_cols"])

    def names(v):
        return positions_to_names(X, v) or []

    return dict(state=state, train=Xt.to_numpy(dtype=float), n_terms=reg["n_terms"],
                avg_rule_length=reg["avg_rule_length"],
                prop_ek=len(ek_in) / reg["n_terms"] if reg["n_terms"] else 0.0,
                confirmatory_ek=names(contains(conf_rules + conf_lin, reg["features"])), removed_ek=names(removed),
                demoted_ek=names([columns[j - 1] for j in reg["demoted_cols"]]),
                demoted_ek_cv=names([columns[j - 1] for j in reg["cv_demoted_cols"]]))


def predict_link(state: dict, Xnew: pd.DataFrame) -> np.ndarray:
    Xn = Xnew.reset_index(drop=True).copy()
    Xn.columns = [str(c) for c in Xn.columns]
    Xn = Xn[state["columns"]]
    parts = [np.ones((len(Xn), 1))]
    for i, l in enumerate(state["linear_terms"]):
        v = Xn.iloc[:, l - 1].astype(float)
        parts.append((0.4 * ((v - state["mul"][i]) / state["sdl"][i])).fillna(0.0).to_numpy()[:, None])
    parts.append(rule_matrix(Xn, state["rules"]).reshape(len(Xn), -1))
    return np.hstack(parts) @ state["beta"] + state["a0"]
