"""端到端 Demo：生成生产资产 → 跑两个 baseline → 出报告 → Exact Replay 校验。

这是 ``docs/quickstart.md`` 里那条命令的实现，也用于 CI 的 e2e 测试。

用法::

    python examples/run_demo.py [--output-dir runs_demo] [--skip-replay]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.agents.random_agent import RandomAgent  # noqa: E402
from gsblender_benchmark.agents.rule_based import RuleBasedAgent  # noqa: E402
from gsblender_benchmark.core.assets import AssetLibrary  # noqa: E402
from gsblender_benchmark.core.runner import BenchmarkRunner, RunConfig  # noqa: E402
from gsblender_benchmark.core.task import BenchmarkTask  # noqa: E402
from gsblender_benchmark.replay.replay_engine import ReplayEngine  # noqa: E402
from gsblender_benchmark.replay.trace_schema import ReplayTrace  # noqa: E402
from gsblender_benchmark.reports.generator import ReportGenerator  # noqa: E402
from gsblender_benchmark.cli import make_console_utf8  # noqa: E402
from gsblender_benchmark.utils import load_json  # noqa: E402


def ensure_demo_data(root: Path) -> None:
    """生成 21 个生产任务用到的合成资产（P01–P16 / G01–G05 + 隐藏故障变体 + 参考图）。"""
    sys.path.insert(0, str(root / "scripts"))
    from generate_production_data import generate, scan  # type: ignore

    target = root / "benchmark/datasets/synthetic/3dgs/prod_drill/asset.npz"
    if not target.is_file():
        generate(root)
        scan(root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "runs_demo"))
    parser.add_argument("--report-dir", default=str(ROOT / "reports_demo"))
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args(argv)
    make_console_utf8()
    ensure_demo_data(ROOT)

    results = {}
    for name, factory in (("rule-based", RuleBasedAgent), ("random", lambda: RandomAgent(seed=0))):
        # 生产任务是复合任务（每项都需要多次观察/改写），超时给到 300s；
        # 无 GPU 时 numpy 渲染器足够跑完 21 个任务。
        cfg = RunConfig(mode="full", split="test", output_dir=args.output_dir, run_name=f"demo-{name}", resume=False, task_timeout_s=300)
        runner = BenchmarkRunner(factory, cfg)
        outcomes = runner.run()
        paths = ReportGenerator(args.report_dir).generate(
            outcomes,
            run_id=f"demo-{name}",
            environment=runner.environment,
            agent=next((o.agent for o in outcomes if o.agent), {}),
            benchmark_version=outcomes[0].task.version if outcomes else None,
            dataset_version=runner.dataset.manifest.version,
            evaluation_mode="agent",
        )
        results[name] = outcomes
        print(f"[{name}] report: {paths['md']}")

    if args.skip_replay:
        return 0

    # 挑一个成功的任务做 Exact Replay
    candidate = next((o for o in results["rule-based"] if o.trace_path and o.status in ("ok", "partial")), None)
    if candidate is None:
        print("no replayable trace", file=sys.stderr)
        return 1
    data = load_json(candidate.trace_path)
    trace = ReplayTrace.from_dict(data)
    task = BenchmarkTask.from_dict(data["task"])
    library = AssetLibrary.load(ROOT / "benchmark/datasets/asset_library.json", root=ROOT)
    engine = ReplayEngine(task, library.load_asset(task.asset_id))
    outcome = engine.exact_replay(trace)
    engine.export_report(outcome, Path(args.report_dir) / "replay" / f"{task.task_id}.md")
    print(f"[replay] {task.task_id}: consistency={outcome.report.consistency} passed={outcome.report.passed}")
    return 0 if outcome.report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
