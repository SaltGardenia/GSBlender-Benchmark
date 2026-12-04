"""从运行目录重新生成报告（脚本入口，等价于 ``gsbench report``）。

示例::

    python scripts/generate_report.py runs/run-20260101-120000 --output-dir reports
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.cli import main  # noqa: E402


def run(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return main(["report", *args])


if __name__ == "__main__":
    raise SystemExit(run())
