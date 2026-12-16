"""scikit-learn estimator around ``expert_rule_fit`` that predicts new data after fitting."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .erf import expert_rule_fit, predict_link
from .rules import positions_to_names


class ExpertRuleFitClassifier(ClassifierMixin, BaseEstimator):
    """Expert RuleFit for a binary outcome with XGBoost rules; X may contain NaN."""

    def __init__(self, confirmatory_rules=None, optional_rules=None, confirmatory_linear=None, optional_linear=None,
                 expert_only=False, optional_penalty=1.0, ntree=250, L=3, S=6, minsup=0.025, corelim=1.0,
                 alpha=0.9, s="lambda.1se", random_state=None):
        self.confirmatory_rules = confirmatory_rules
        self.optional_rules = optional_rules
        self.confirmatory_linear = confirmatory_linear
        self.optional_linear = optional_linear
        self.expert_only = expert_only
        self.optional_penalty = optional_penalty
        self.ntree = ntree
        self.L = L
        self.S = S
        self.minsup = minsup
        self.corelim = corelim
        self.alpha = alpha
        self.s = s
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("ExpertRuleFitClassifier needs exactly two classes")
        m = expert_rule_fit(
            self._as_frame(X), np.where(y == self.classes_[1], "1", "0"), optional_rules=self.optional_rules,
            confirmatory_rules=self.confirmatory_rules, optional_linear=self.optional_linear,
            confirmatory_linear=self.confirmatory_linear, expert_only=self.expert_only,
            optional_penalty=self.optional_penalty, ntree=self.ntree, L=self.L, S=self.S, minsup=self.minsup,
            corelim=self.corelim, alpha=self.alpha, s=self.s, rng=np.random.default_rng(self.random_state))
        self.state_ = m["state"]
        self._train_mean = m["train"].mean(axis=0)
        self._train_sd = m["train"].std(axis=0)
        self.n_terms_ = m["n_terms"]
        self.avg_rule_length_ = m["avg_rule_length"]
        self.prop_ek_ = m["prop_ek"]
        self.confirmatory_ek_ = m["confirmatory_ek"]
        self.removed_ek_ = m["removed_ek"]
        self.demoted_ek_ = m["demoted_ek"]  # confirmatory rules penalised after separating the classes
        self.demoted_ek_cv_ = m["demoted_ek_cv"] # the same, in the cv.glmnet fold fits only
        return self

    def decision_function(self, X):
        check_is_fitted(self, "state_")
        return predict_link(self.state_, self._as_frame(X))

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return np.where(self.decision_function(X) > 0, self.classes_[1], self.classes_[0])

    def term_table(self) -> pd.DataFrame:
        """Terms with a non-zero coefficient: type, support and Friedman-Popescu importance, most important first."""
        check_is_fitted(self, "state_")
        st = self.state_
        conf, opt, demoted = set(st["confirmatory_cols"]), set(st["optional_cols"]), set(st["demoted_cols"])
        lin = {f"X[,{l}]" for l in st["linear_terms"]}
        names = positions_to_names(pd.DataFrame(columns=st["columns"]), st["xt_columns"]) or []
        rows = []
        for k, (col, name, b) in enumerate(zip(st["xt_columns"], names, st["beta"])):
            if b == 0 or col == "Intercept":
                continue
            if col in lin:
                kind = "linear (confirmatory)" if k + 1 in conf else "linear (optional EK)" if k + 1 in opt else "linear"
                imp, sup, length = abs(b) * self._train_sd[k], np.nan, np.nan
            else:
                kind = ("expert rule (confirmatory, penalised: separation)" if k + 1 in demoted
                        else "expert rule (confirmatory)" if k + 1 in conf
                        else "expert rule (optional)" if k + 1 in opt else "data rule")
                sup = self._train_mean[k]
                imp, length = abs(b) * np.sqrt(sup * (1 - sup)), col.count("&") + 1
            rows.append(dict(term=name or col, display=display_rule(name or col), type=kind, coefficient=b,
                             support=sup, length=length, importance=imp))
        tab = pd.DataFrame(rows, columns=["term", "display", "type", "coefficient", "support", "length", "importance"])
        return tab.sort_values("importance", ascending=False, ignore_index=True)

    @staticmethod
    def _as_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            out = X.reset_index(drop=True).copy()
        else:
            arr = np.asarray(X, dtype=float)
            out = pd.DataFrame(arr, columns=[f"x{i + 1}" for i in range(arr.shape[1])])
        out.columns = [str(c) for c in out.columns]
        return out


_STRICT_ATOM = re.compile(r"(<|>=)\s*(-?\d+\.\d{9,}(?:[eE][-+]?\d+)?)")


def display_rule(rule: str) -> str:
    def rep(m):
        b = float(m.group(2))
        t32 = np.nextafter(np.float32(b), np.float32(np.inf)) if float(np.float32(b)) <= b else np.float32(b)
        return f"{m.group(1)}{np.format_float_positional(t32, unique=True, trim='-')}"
    return _STRICT_ATOM.sub(rep, rule)
