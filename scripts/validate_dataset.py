"""校验任务文件、数据划分与资产 GT 标注质量。

示例::

    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --strict --tasks benchmark/tasks
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.cli import main, make_console_utf8  # noqa: E402


def run(argv: list[str] | None = None) -> int:
    make_console_utf8()
    args = sys.argv[1:] if argv is None else argv
    return main(["validate", *args])


if __name__ == "__main__":
    raise SystemExit(run())
