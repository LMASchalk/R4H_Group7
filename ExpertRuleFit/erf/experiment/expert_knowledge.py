"""The final expert term list: the rule list with the decided drops, replacements and additions, per window."""
from __future__ import annotations

import csv
import re

from expertrulefit.config import rule_list_path

DROP = ("R01", "R04", "R06", "R08", "R09", "R12", "R17", "R18", "R21", "R22", "R27", "R29", "X01")
REPLACE = {"R14": "surgery_cardiac == 0"}
CONFIRMATORY = ("R02", "R03", "L01")
EXTRA_RULES = {"R06b": "nee_end > 0", "R17b": "nee_end == 0 & (lac_last <= 2 | isna(lac_last))",
               "R18b": "uo_mean >= 0.5 & cr_chg48 < 26.5"}
EXTRA_LINEAR = {"LN1": "uo_mean", "LN3": "cvp_mean", "LN5": "uo_run_lt05"}
WINDOW_SWAP = {3: ("R02", "R07", "uo_mean < 0.5")}  # r02 cannot hold at 3 h, so r07 takes its place
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def _variables(term: str) -> set:
    return {t for t in _TOKEN.findall(term) if t not in ("isna", "notna")}


def expert_terms(columns, hours: int) -> dict:
    """Confirmatory and optional rules and linear terms for one window, with their ids and the unmatched terms."""
    drop, extra, conf = set(DROP), dict(EXTRA_RULES), set(CONFIRMATORY)
    if hours in WINDOW_SWAP:
        old, new, term = WINDOW_SWAP[hours]
        drop.add(old)
        extra[new] = term
        conf = (conf - {old}) | {new}
    with open(rule_list_path(), encoding="utf-8", newline="") as f:
        listed = [(r["id"].strip(), REPLACE.get(r["id"].strip(), r["term"].strip()), r["kind"].strip())
                  for r in csv.DictReader(f) if r["id"].strip() not in drop]
    candidates = (listed + [(i, t, "rule") for i, t in extra.items()]
                  + [(i, t, "linear") for i, t in EXTRA_LINEAR.items()])
    ek = dict(confirmatory_rules=[], optional_rules=[], confirmatory_linear=[], optional_linear=[], used_ids=[],
              unmatched=[], term_ids={})
    for rid, term, kind in candidates:
        missing = sorted(_variables(term) - set(columns))
        if missing:
            ek["unmatched"].append((rid, term, "not in feature table: " + ", ".join(missing)))
            continue
        role = "confirmatory" if rid in conf else "optional"
        ek[f"{role}_{'linear' if kind == 'linear' else 'rules'}"].append(term)
        ek["used_ids"].append(rid)
        ek["term_ids"][term] = rid
    return ek
