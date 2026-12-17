"""Wrapper: evaluate one external run directory with the Benchmark evaluator.

Usage::

    python scripts/evaluate_external_run.py \
      --task benchmark/tasks/grand_challenge/g01_scan_to_editable_asset.json \
      --run-dir runs/gs_gui_v9/gui_20261217_035732 \
      --out reports/external/g01.json
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.cli import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(["evaluate-run", *sys.argv[1:]]))
