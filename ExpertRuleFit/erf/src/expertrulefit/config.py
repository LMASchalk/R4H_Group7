"""Where the patient-level AmsterdamUMCdb files and the expert rule list are."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("ERF_DATA_DIR", REPO.parent / "data_local"))


def _root(root) -> Path:
    return Path(root) if root is not None else data_dir()


def features_file(hours, root=None) -> Path:
    return _root(root) / "features" / f"features_{hours:g}h.parquet"


def extracts_dir(root=None) -> Path:
    return _root(root) / "extracts"


def cohort_file(root=None) -> Path:
    return _root(root) / "cohort_12h.parquet"


def rule_list_path() -> Path:
    return Path(os.environ.get("ERF_RULE_LIST", REPO / "rules" / "expert_rules.csv"))
