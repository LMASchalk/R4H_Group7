"""Rule extraction, metrics and pruning as in the R package inTrees 1.4, for XGBoost tree lists with strict splits and a missing side."""
from __future__ import annotations

import numpy as np

from .rules import _POS_COND, _column, _compare, eval_condition, r_num2str

LEFT, RIGHT, VAR, POINT, STATUS, MISSING = 0, 1, 2, 3, 4, 5


def _tree_visit(tree, row, rule, length, max_length, rules_out):
    """inTrees::treeVisit, with rule an insertion-ordered dict variable -> condition."""
    if tree[row, STATUS] == -1 or length == max_length:
        rules_out.append(rule)
        return
    ref, v = f"X[,{int(tree[row, VAR])}]", repr(float(tree[row, POINT]))
    l_value, r_value = f"{ref}<{v}", f"{ref}>={v}"
    if tree[row, MISSING] == 1:
        l_value = f"({l_value} | isna({ref}))"
    elif tree[row, MISSING] == 2:
        r_value = f"({r_value} | isna({ref}))"
    key = str(int(tree[row, VAR]))

    def extend(value):
        r = dict(rule)
        r[key] = r[key] + " & " + value if key in r else value
        return r

    _tree_visit(tree, int(tree[row, LEFT]) - 1, extend(l_value), length + 1, max_length, rules_out)
    _tree_visit(tree, int(tree[row, RIGHT]) - 1, extend(r_value), length + 1, max_length, rules_out)


def extract_rules(tree_list, ntree: int, maxdepth: int) -> list[str]:
    rules: list[dict] = []
    for tree in tree_list["list"][:ntree]:
        if tree.shape[0] > 1:
            _tree_visit(tree, 0, {}, 0, maxdepth, rules)
    return [" & ".join(r[v] for v in sorted(r, key=float)) for r in rules if r]


def _match(conds, X, cache: dict) -> np.ndarray:
    """Rows matching every condition, each condition's vector computed once per X and kept in ``cache``."""
    out = np.ones(len(X), dtype=bool)
    for c in conds:
        c = c.strip()
        if c not in cache:
            m = _POS_COND.match(c)
            cache[c] = (_compare(_column(X, int(m.group(1)) - 1).astype(float), m.group(2), float(m.group(3)))
                        if m else eval_condition(c, X))
        out &= cache[c]
    return out


def _r_round(x: float, digits: int) -> float:
    p = 10.0 ** digits
    lo, hi = np.floor(x * p) / p, np.ceil(x * p) / p
    if x - lo < hi - x:
        return float(lo)
    if hi - x < x - lo:
        return float(hi)
    return float(lo) if int(round(lo * p)) % 2 == 0 else float(hi)


def measure_rule(rule_exec: str, X, target, cache: dict, pred=None):
    """inTrees::measureRule on a class target: [length, frequency, error, condition, prediction] as strings."""
    conds = rule_exec.split(" & ")
    ys = target[_match(conds, X, cache)]
    m = len(ys)
    if m == 0:
        return ["-1", "-1", "-1", "", ""]
    if pred is None:
        levels = sorted(set(target))
        pred = levels[int(np.argmax([(ys == lv).sum() for lv in levels]))]
    err = 1 - _r_round(int((ys == str(pred)).sum()) / m, 3)
    return [r_num2str(len(conds)), r_num2str(_r_round(m / len(X), 3)), r_num2str(err), rule_exec, str(pred)]


def prune_rule(rule, X, target, max_decay: float, cache: dict):
    """inTrees::pruneSingleRule with relative error decay (typeDecay = 1)."""
    new_metric = measure_rule(rule[3], X, target, cache)
    err_orig = float(new_metric[2])
    rule_v = rule[3].split(" & ")
    if len(rule_v) == 1:
        return new_metric
    for i in range(len(rule_v), 0, -1):
        rest = rule_v[: i - 1] + rule_v[i:] if i <= len(rule_v) else list(rule_v)
        metric_tmp = measure_rule(" & ".join(rest), X, target, cache, rule[4])
        if (float(metric_tmp[2]) - err_orig) / max(err_orig, 1e-06) <= max_decay:
            rule_v, new_metric = rest, metric_tmp
            if len(rule_v) <= 1:
                break
    return new_metric


def take1(length: int, rng: np.random.Generator) -> list[int]:
    m = max(1, length // 2) if length >= 1 else 0
    return [2 * i + 1 if rng.integers(0, 2) == 0 else 2 * i + 2 for i in range(m)]
