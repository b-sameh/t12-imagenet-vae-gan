#!/usr/bin/env python3
"""CLI wrapper for `src/data/build_subset.py`."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.build_subset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
