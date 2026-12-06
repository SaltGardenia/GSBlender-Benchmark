"""运行 Benchmark（脚本入口，等价于 ``gsbench run``）。

示例::

    python scripts/run_benchmark.py --config configs/benchmark/demo.yaml --report
    python scripts/run_benchmark.py --tasks benchmark/tasks/structured --agent rule-based
    python scripts/run_benchmark.py --split test --agent configs/agents/random.yaml --report
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.cli import main  # noqa: E402


def run(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return main(["run", *args])


if __name__ == "__main__":
    raise SystemExit(run())
