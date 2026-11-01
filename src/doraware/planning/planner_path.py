"""The single place where the State Lattice planner repository is made importable.

The planner (git submodule ``third_party/state_lattice_based_valet_parking``)
is a flat collection of top-level modules (``state_lattice``, ``vehicle``,
``trajectory``, ...) that import each other by bare name, so its directory
has to be on ``sys.path``. Only :mod:`doraware.planning` (and tests that build
the planner's scenarios) call :func:`ensure_planner_importable`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PLANNER_DIR = Path(os.environ.get("DORAWARE_PLANNER_DIR",
                                  REPO_ROOT / "third_party" / "state_lattice_based_valet_parking"))


def ensure_planner_importable() -> Path:
    """Put the planner directory first on ``sys.path`` (idempotent)."""
    if not (PLANNER_DIR / "state_lattice.py").is_file():
        raise ImportError(f"State Lattice planner not found in {PLANNER_DIR} "
                          "(git submodule update --init?)")
    p = str(PLANNER_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    return PLANNER_DIR
