"""Execute the forecasting notebooks with a reduced budget (CI smoke test).

The notebooks are run in pipeline order from ``notebooks/`` so their relative
paths (``../data``, ``../outputs/results``, ...) resolve as in a normal run.  Before
execution, the budget constants of each notebook are lowered in the CI
checkout only (the repository files are never committed back):

    N_TRIALS = <n>   ->  SMOKE_N_TRIALS  (default 2)
    N_EPOCHS = <n>   ->  SMOKE_N_EPOCHS  (default 2)
    PATIENCE = <n>   ->  SMOKE_PATIENCE  (default 1)

Usage (from the repository root)::

    python src/smoke_notebooks.py
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"

NOTEBOOKS = (
    "01_rf.ipynb",
    "02_sarimax.ipynb",
    "03_lstm.ipynb",
    "04_ensemble.ipynb",
    "05_results.ipynb",
)

OVERRIDES = {
    "N_TRIALS": os.environ.get("SMOKE_N_TRIALS", "2"),
    "N_EPOCHS": os.environ.get("SMOKE_N_EPOCHS", "2"),
    "PATIENCE": os.environ.get("SMOKE_PATIENCE", "1"),
}

CELL_TIMEOUT_S = int(os.environ.get("SMOKE_CELL_TIMEOUT", "1800"))


def reduce_budget(nb) -> list[str]:
    """Lower the budget constants in every code cell; return what changed."""
    changes = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for name, value in OVERRIDES.items():
            pattern = re.compile(rf"^(\s*{name}\s*=\s*)\d+", re.MULTILINE)
            new_source, n = pattern.subn(rf"\g<1>{value}", cell.source)
            if n:
                cell.source = new_source
                changes.append(f"{name}={value}")
    return changes


def main() -> int:
    missing = [name for name in NOTEBOOKS if not (NOTEBOOK_DIR / name).exists()]
    if missing:
        print(f"Missing notebooks in {NOTEBOOK_DIR}: {', '.join(missing)}")
        return 1

    for name in NOTEBOOKS:
        path = NOTEBOOK_DIR / name
        nb = nbformat.read(path, as_version=4)
        changes = reduce_budget(nb)
        print(f"\n=== {name}" + (f"  ({', '.join(changes)})" if changes else ""), flush=True)

        start = time.perf_counter()
        client = NotebookClient(
            nb,
            timeout=CELL_TIMEOUT_S,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOK_DIR)}},
        )
        try:
            client.execute()
        finally:
            # Keep the executed copy for the workflow artifact.
            nbformat.write(nb, path)
        print(f"    ok in {time.perf_counter() - start:.0f} s", flush=True)

    print("\nAll notebooks executed successfully on the synthetic dataset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
