"""Replay 一条轨迹（脚本入口，等价于 ``gsbench replay``）。

三种模式在代码里由 :class:`~gsblender_benchmark.replay.replay_engine.ReplayEngine` 提供：

* Exact Replay（默认）：按原参数逐步重放，输出一致性报告；
* Agent Replay：重新让同一 Agent 决策（``--mode agent --agent <config>``）；
* Cross-Agent Replay：换一个 Agent（``--mode cross --agent <other config>``）。

示例::

    python scripts/replay_trace.py runs/run-xxx/traces/editing_geometry_move_001.json --report out/replay.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.agents.registry import build_agent  # noqa: E402
from gsblender_benchmark.core.assets import AssetLibrary  # noqa: E402
from gsblender_benchmark.core.task import BenchmarkTask  # noqa: E402
from gsblender_benchmark.replay.replay_engine import ReplayEngine  # noqa: E402
from gsblender_benchmark.replay.trace_schema import ReplayTrace  # noqa: E402
from gsblender_benchmark.utils import load_json  # noqa: E402


def _load_yaml(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--mode", default="exact", choices=["exact", "agent", "cross"])
    parser.add_argument("--agent", default=None, help="agent YAML config (agent/cross modes)")
    parser.add_argument("--asset-library", default=str(ROOT / "benchmark/datasets/asset_library.json"))
    parser.add_argument("--asset", default=None, help="override asset id (if the original asset is missing)")
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--stop-step", type=int, default=None)
    parser.add_argument("--report", default=None, help="write markdown/json replay report")
    args = parser.parse_args(argv)

    data = load_json(args.trace)
    trace = ReplayTrace.from_dict(data)
    task_data = data.get("scoring_task") or data.get("task") or {}
    if not task_data:
        print("error: trace does not embed the task definition", file=sys.stderr)
        return 2
    task = BenchmarkTask.from_dict(task_data)
    library = AssetLibrary.load(Path(args.asset_library), root=ROOT)
    if args.asset:
        task.asset_id = args.asset
    asset = library.load_asset(task.asset_id)

    factory = None
    if args.mode in ("agent", "cross"):
        if not args.agent:
            print("error: --agent is required for agent/cross replay", file=sys.stderr)
            return 2
        cfg = _load_yaml(args.agent)
        factory = lambda: build_agent(cfg)  # noqa: E731

    engine = ReplayEngine(task, asset, agent_factory=factory)
    if args.mode == "exact":
        outcome = engine.exact_replay(trace, start_step=args.start_step, stop_step=args.stop_step)
    else:
        outcome = engine.agent_replay(trace, agent_factory=factory)
    if outcome.report is not None:
        print(f"[{args.mode}] consistency={outcome.report.consistency} passed={outcome.report.passed}")
        print(f"divergences: {len(outcome.report.divergences)}")
        for divergence in outcome.report.divergences[:20]:
            print(f"  step {divergence.step}: {divergence.field}: {divergence.expected!r} -> {divergence.actual!r}")
    if outcome.evaluation is not None:
        print(f"score={outcome.evaluation.score:.4f}")
    if args.report:
        engine.export_report(outcome, args.report)
        print(f"report -> {args.report}")
    return 0 if (outcome.report is None or outcome.report.passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
