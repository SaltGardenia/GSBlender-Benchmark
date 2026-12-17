"""Wrapper: evaluate a manifest of external runs and write an aggregate report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.cli import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(["evaluate-runs", *sys.argv[1:]]))
