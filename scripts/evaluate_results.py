"""评测已有结果 / 校验数据集（脚本入口）。

示例::

    python scripts/evaluate_results.py runs/run-20260101-120000 --report-dir reports
    python scripts/evaluate_results.py --validate --strict
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.cli import main  # noqa: E402


def run(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--report-dir" in args:
        i = args.index("--report-dir")
        args[i : i + 2] = ["--output-dir", args[i + 1]]
    return main(["report", *args])


def validate(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return main(["validate", *args])


if __name__ == "__main__":
    if "--validate" in sys.argv[1:]:
        raise SystemExit(validate([a for a in sys.argv[1:] if a != "--validate"]))
    raise SystemExit(run())
