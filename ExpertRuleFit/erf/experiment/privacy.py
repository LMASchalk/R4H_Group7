"""Check that a results folder holds aggregated outputs only; bins.csv stays local and is skipped."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

FORBIDDEN = ("visit_occurrence_id", "person_id", "patient", "admission_id", "subject")
MAX_ROWS = 500  # row limit of an aggregated output
MIN_CELL = 20


def check_outputs(results_dir) -> list[str]:
    """Problems found in the folder; an empty list means it can be shared."""
    problems = []
    d = Path(results_dir)
    for f in sorted(d.glob("*.csv")):
        if f.name == "bins.csv":
            continue
        df = pd.read_csv(f)
        if "n" in df.columns:
            n = pd.to_numeric(df["n"], errors="coerce")
            if ((n > 0) & (n < MIN_CELL)).any():
                problems.append(f"{f.name}: a cell has fewer than {MIN_CELL} admissions")
        cols = [c.lower() for c in df.columns]
        for bad in FORBIDDEN:
            if any(bad in c for c in cols):
                problems.append(f"{f.name}: identifier-like column ({bad})")
        if len(df) > MAX_ROWS:
            problems.append(f"{f.name}: {len(df)} rows (row-level data?)")
        if f.name.startswith("terms_") and "support" in df and "n_admissions" in df:
            if (df["support"].dropna() * df["n_admissions"].iloc[0] < MIN_CELL).any():
                problems.append(f"{f.name}: a rule covers fewer than {MIN_CELL} admissions")
    for f in d.glob("*"):
        if f.suffix.lower() in (".parquet", ".feather", ".pkl", ".npy", ".npz"):
            problems.append(f"{f.name}: binary data file in results")
    return problems


if __name__ == "__main__":
    found = check_outputs(sys.argv[1] if len(sys.argv) > 1 else "results_windows")
    print("\n".join(found) or "ok: aggregated outputs only")
    sys.exit(1 if found else 0)
