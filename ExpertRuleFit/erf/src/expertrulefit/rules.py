"""Rule strings: R number formatting, evaluation, the rule matrix with its support and correlation filter, and name/position translation."""
from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
import pandas as pd


def r_num2str(x: float) -> str:
    """Format a double the way R's ``as.character()`` does (15 significant digits, ``scipen = 0``)."""
    x = float(x)
    if math.isnan(x):
        return "NA"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0:
        return "0"
    mant, exp = f"{x:.14e}".split("e")
    exp = int(exp)
    sign = "-" if mant.startswith("-") else ""
    digits = mant.lstrip("-").replace(".", "").rstrip("0") or "0"
    nsig = len(digits)
    sci = f"{sign}{digits[0] + ('.' + digits[1:] if nsig > 1 else '')}e{'+' if exp >= 0 else '-'}{abs(exp):02d}"
    if exp >= 0:
        fixed = digits + "0" * (exp + 1 - nsig) if nsig <= exp + 1 else digits[: exp + 1] + "." + digits[exp + 1:]
    else:
        fixed = "0." + "0" * (-exp - 1) + digits
    fixed = sign + fixed
    return fixed if len(fixed) <= len(sci) else sci


_NUM = r"[-+]?(?:Inf|[0-9.eE+-]+)"  # r prints infinite split points as Inf
_POS_COND = re.compile(rf"^\s*X\[\s*,\s*(\d+)\s*\]\s*(<=|>=|==|!=|<|>)\s*({_NUM})\s*$")
_NAME_COND = re.compile(rf"^\s*([A-Za-z.][A-Za-z0-9._]*)\s*(<=|>=|==|!=|<|>)\s*({_NUM})\s*$")
_REF = r"X\[\s*,\s*\d+\s*\]|[A-Za-z.][A-Za-z0-9._]*"
_NA_ATOM = re.compile(rf"^\s*(isna|notna)\(\s*({_REF})\s*\)\s*$")
_MISSING_DIR = re.compile(rf"^\s*\(\s*(?P<base>[^|()]+?)\s*\|\s*isna\(\s*(?P<ref>{_REF})\s*\)\s*\)\s*$")


def _compare(col: np.ndarray, op: str, value: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        out = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater, "==": np.equal,
               "!=": np.not_equal}[op](col, value)
    return out & ~pd.isna(col) # a comparison with a missing value never matches


def _column(X, j: int) -> np.ndarray:
    return X.iloc[:, j].to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)[:, j]


def _ref_column(ref: str, X) -> np.ndarray:
    m = re.match(r"^X\[\s*,\s*(\d+)\s*\]$", ref.strip())
    if m:
        return _column(X, int(m.group(1)) - 1)
    if not isinstance(X, pd.DataFrame) or ref.strip() not in X.columns:
        raise ValueError(f"unknown column {ref!r} in rule")
    return X[ref.strip()].to_numpy()


def eval_condition(cond: str, X) -> np.ndarray:
    """One atom of a rule (comparison, ``isna``/``notna`` or missing-side atom) as a boolean vector."""
    m = _NA_ATOM.match(cond)
    if m:
        miss = pd.isna(_ref_column(m.group(2), X))
        return np.asarray(miss if m.group(1) == "isna" else ~miss, dtype=bool)
    m = _MISSING_DIR.match(cond)
    if m:
        return eval_condition(m.group("base"), X) | np.asarray(pd.isna(_ref_column(m.group("ref"), X)), bool)
    m = _POS_COND.match(cond)
    if m:
        return _compare(_column(X, int(m.group(1)) - 1).astype(float), m.group(2), float(m.group(3)))
    m = _NAME_COND.match(cond)
    if m and isinstance(X, pd.DataFrame) and m.group(1) in X.columns:
        return _compare(X[m.group(1)].to_numpy().astype(float), m.group(2), float(m.group(3)))
    raise ValueError(f"unsupported rule condition {cond!r}")


def eval_rule(rule: str, X) -> np.ndarray:
    result = np.ones(len(X), dtype=bool)
    for cond in rule.split("&"):
        result &= eval_condition(cond, X)
    return result


def create_x(X, rules: Sequence[str], t: float, corelim: float, priority: Sequence[int]):
    """Rule matrix and kept rules after the support filter (t, 1 - t) and the correlation filter, higher priority (lower rank) first."""
    rules = list(rules)
    Xr = rule_matrix(X, rules)
    sup = Xr.mean(axis=0)
    ind = np.arange(len(rules))[~((sup <= t) | (sup >= 1 - t))]
    if len(ind) == 0:
        return Xr[:, ind], []
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.atleast_2d(np.corrcoef(Xr[:, ind], rowvar=False))
    rank = np.asarray(priority)[ind]
    kept: list[int] = []
    for j in sorted(range(len(ind)), key=lambda j: (rank[j], j)):
        if not kept or not np.any(np.abs(C[j, kept]) >= corelim - 1e-9):
            kept.append(j)
    ind = ind[sorted(kept)]
    return Xr[:, ind], [rules[i] for i in ind]


def rule_matrix(X, rules: Sequence[str]) -> np.ndarray:
    Xr = np.zeros((len(X), len(rules)), dtype=float)
    for i, r in enumerate(rules):
        Xr[eval_rule(r, X), i] = 1.0
    return Xr


def _translate(strings, mapping: dict, pattern: str):
    """Replace whole tokens by ``mapping``; a string without any match becomes None."""
    if not strings:
        return None
    rx = re.compile(pattern)
    out = []
    for s in strings:
        if s is None:
            out.append(None)
            continue
        hit = [False]

        def rep(m):
            if m.group(0) in mapping:
                hit[0] = True
                return mapping[m.group(0)]
            return m.group(0)

        t = rx.sub(rep, s)
        out.append(t if hit[0] else None)
    return out


def names_to_positions(X, name_strings):
    mapping = {str(n): f"X[,{i + 1}]" for i, n in enumerate(X.columns)}
    return _translate(name_strings, mapping, r"(?<![A-Za-z0-9._\[])[A-Za-z.][A-Za-z0-9._]*")


def positions_to_names(X, pos_strings):
    mapping = {f"X[,{i + 1}]": str(n) for i, n in enumerate(X.columns)}
    return _translate(pos_strings, mapping, r"X\[,\d+\]")


def names_to_numbers(X, names) -> list[int]:
    cols = list(X.columns)
    return [[k + 1 for k, c in enumerate(cols) if c == a][-1] for a in names or []]


def contains(subset, superset) -> list:
    sup = set(x for x in (superset or []) if x is not None)
    return [s for s in subset or [] if s is not None and s in sup]
