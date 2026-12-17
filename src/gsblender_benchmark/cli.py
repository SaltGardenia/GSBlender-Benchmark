"""``gsbench`` 命令行入口。

子命令：

* ``run``        —— 运行 Benchmark（单任务 / 任务集 / 完整）
* ``report``     —— 由已有运行目录重新生成报告
* ``replay``     —— Exact Replay 并输出一致性报告
* ``compare``    —— 对比两条轨迹
* ``leaderboard``—— 生成 / 导入排行榜
* ``evaluate-run`` —— 评测一个外部 run 目录（Harness / 第三方 Agent）
* ``validate``   —— 校验任务、划分与资产 GT
* ``list``       —— 列出任务、Agent、评测器、指标
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["main", "build_parser", "DEFAULT_OUTPUT_DIR"]


#: run 输出根目录的默认值。用绝对路径而不是 ``"runs"``：相对路径跟随当前工作
#: 目录，同一个 config 换个目录执行就会攒出第二套 run，续跑与报告都对不上。
DEFAULT_OUTPUT_DIR = Path.home() / ".gsblender-benchmark" / "runs"


def _root() -> Path:
    return Path.cwd()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gsbench", description="GSBlender Benchmark CLI")
    parser.add_argument("--version", action="store_true", help="print version and exit")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run the benchmark")
    src = run.add_mutually_exclusive_group()
    src.add_argument("--config", help="benchmark YAML config (e.g. configs/benchmark/demo.yaml)")
    src.add_argument("--tasks", nargs="+", help="task files or directories")
    run.add_argument("--agent", help="agent YAML config or agent type name")
    run.add_argument("--mode", choices=["single", "set", "full"], default=None)
    run.add_argument("--split", default=None)
    run.add_argument("--task-ids", nargs="+", default=None)
    run.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"run 输出根目录（默认 {DEFAULT_OUTPUT_DIR}，绝对路径）",
    )
    run.add_argument("--run-name", default=None)
    run.add_argument("--timeout", type=float, default=None)
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--evaluation-mode", choices=["model", "agent"], default=None)
    run.add_argument("--weight-profile", default=None, help="report weights: default | path to JSON")
    run.add_argument("--report", action="store_true", help="generate a report after running")
    run.add_argument("--report-dir", default="reports")

    report = sub.add_parser("report", help="regenerate a report from a run directory")
    report.add_argument("run_dir")
    report.add_argument("--output-dir", default="reports")
    report.add_argument("--format", nargs="+", default=["json", "md", "csv"])

    replay = sub.add_parser("replay", help="exact replay a recorded trace")
    replay.add_argument("trace")
    replay.add_argument("--asset-library", default="benchmark/datasets/asset_library.json")
    replay.add_argument("--report", default=None, help="write markdown/json report here")

    compare = sub.add_parser("compare", help="compare two traces")
    compare.add_argument("original")
    compare.add_argument("replay")
    compare.add_argument("--out", default=None)

    lb = sub.add_parser("leaderboard", help="build or ingest leaderboard entries")
    lb.add_argument("--ingest", nargs="+", default=None, help="report dirs or summary.json files")
    lb.add_argument("--store", default="leaderboard.json")
    lb.add_argument("--benchmark-version", default=None)
    lb.add_argument("--dataset-version", default=None)
    lb.add_argument("--evaluation-mode", default="agent", choices=["model", "agent"])
    lb.add_argument("--out", default=None, help="markdown output path")

    ev = sub.add_parser("evaluate-run", help="evaluate an external run directory")
    ev.add_argument("--task", required=True, help="task JSON file")
    ev.add_argument("--run-dir", required=True, help="run directory with run_report.json/trace.jsonl/final_asset.npz")
    ev.add_argument("--asset-library", default="benchmark/datasets/asset_library.json")
    ev.add_argument("--contract", default=None, help="optional contract.json (parameters/effect/stage)")
    ev.add_argument("--stage-map", default=None, help="optional JSON file mapping tool -> stage")
    ev.add_argument("--profile", default=None, help="toolset profile override (benchmark-24/gsblender-311/custom)")
    ev.add_argument("--sidecar", default=None, help="optional region sidecar path")
    ev.add_argument("--align", choices=["xyz", "index"], default="xyz")
    ev.add_argument("--atol", type=float, default=1e-6)
    ev.add_argument("--out", default=None, help="write JSON report here")

    evs = sub.add_parser("evaluate-runs", help="evaluate a manifest of external run directories")
    evs.add_argument("--manifest", required=True, help="JSON list of {task, run_dir, profile?}")
    evs.add_argument("--asset-library", default="benchmark/datasets/asset_library.json")
    evs.add_argument("--contract", default=None)
    evs.add_argument("--out", default=None, help="write JSON report here")
    evs.add_argument("--markdown", default=None, help="write Markdown report here")

    val = sub.add_parser("validate", help="validate tasks, splits and assets")
    val.add_argument("--tasks", default="benchmark/tasks")
    val.add_argument("--strict", action="store_true")

    lst = sub.add_parser("list", help="list tasks / agents / evaluators / metrics")
    lst.add_argument("what", choices=["tasks", "agents", "evaluators", "metrics", "datasets"], default="tasks", nargs="?")
    return parser


def make_console_utf8() -> None:
    """把 stdout/stderr 切到 UTF-8，避免 Windows 默认 cp1252/GBK 控制台在输出中文时崩溃。

    报告与排行榜里含中文说明，``print`` 到 chcp 936/1252 的终端会抛
    ``UnicodeEncodeError``。``errors="replace"`` 保证即使终端不支持 UTF-8 也不会中断。
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding in ("utf8", "utf_8"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # pragma: no cover - 非标准流
            pass


def main(argv: list[str] | None = None) -> int:
    make_console_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        from . import __version__

        print(__version__)
        return 0
    if args.command is None:
        parser.print_help()
        return 0
    handler = globals().get(f"_cmd_{args.command.replace('-', '_')}")
    if handler is None:
        parser.error(f"unknown command {args.command}")
    return int(handler(args) or 0)


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------


def _common_evaluation_mode(outcomes: list[Any]) -> str | None:
    modes = {o.task.evaluation_mode.value for o in outcomes}
    return modes.pop() if len(modes) == 1 else None


def _dataset_version(runner: Any) -> str | None:
    try:
        return runner.dataset.manifest.version
    except Exception:
        return None


def _load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _build_agent_factory(agent_spec: str | None, config: dict[str, Any] | None) -> Any:
    from .agents.registry import build_agent

    if agent_spec:
        path = Path(agent_spec)
        cfg = _load_yaml(path) if path.suffix in (".yaml", ".yml") else {"type": agent_spec}
        return lambda: build_agent(cfg)
    if config and config.get("agent"):
        cfg = dict(config["agent"])
        return lambda: build_agent(cfg)
    return lambda: build_agent({"type": "rule-based"})


def _cmd_evaluate_run(args: argparse.Namespace) -> int:
    from .core.assets import AssetLibrary
    from .core.validation import load_task
    from .ingest.external_run import ExternalRunAdapter

    task = load_task(args.task)
    library = AssetLibrary.load(Path(args.asset_library), root=Path.cwd())
    contract = None
    if args.contract:
        from .agents.contract_source import load_contract

        contract = load_contract(args.contract)
    stage_map = None
    if args.stage_map:
        from .utils import load_json

        raw = load_json(args.stage_map)
        stage_map = {str(k): str(v) for k, v in (raw or {}).items()}
    evaluation = ExternalRunAdapter(
        task,
        args.run_dir,
        library,
        contract=contract,
        stage_map=stage_map,
        profile=args.profile,
        sidecar=args.sidecar,
        align=args.align,
        atol=args.atol,
    ).evaluate()
    if args.out:
        evaluation.write(args.out)
    data = evaluation.to_dict()
    print(
        f"{data['task_id']}: status={data['evaluation_status']} "
        f"benchmark={data['benchmark_status']} evidence={data['evidence_level']} "
        f"score={data['score']}"
    )
    if data.get("not_evaluable_reason"):
        print(f"  not_evaluable: {data['not_evaluable_reason']}", file=sys.stderr)
    if data.get("error"):
        print(f"  error: {data['error']}", file=sys.stderr)
    if args.out:
        print(f"report: {args.out}")
    if data["evaluation_status"] == "evaluator_error":
        return 3
    if data["evaluation_status"] == "not_evaluable":
        return 2
    return 0


def _cmd_evaluate_runs(args: argparse.Namespace) -> int:
    from .core.assets import AssetLibrary
    from .core.validation import load_task
    from .ingest.external_run import ExternalRunAdapter
    from .ingest.report import summarize_external, write_external_report
    from .utils import load_json

    manifest = load_json(args.manifest)
    items = manifest.get("runs") if isinstance(manifest, dict) else manifest
    if not isinstance(items, list):
        print("error: manifest must be a list or {runs: [...]}", file=sys.stderr)
        return 1
    library = AssetLibrary.load(Path(args.asset_library), root=Path.cwd())
    contract = None
    if args.contract:
        from .agents.contract_source import load_contract

        contract = load_contract(args.contract)
    evaluations = []
    for item in items:
        if not isinstance(item, dict) or not item.get("task") or not item.get("run_dir"):
            print(f"error: invalid manifest item: {item!r}", file=sys.stderr)
            return 1
        task = load_task(item["task"])
        evaluations.append(
            ExternalRunAdapter(
                task,
                item["run_dir"],
                library,
                contract=contract,
                profile=item.get("profile"),
                sidecar=item.get("sidecar"),
                align=item.get("align", "xyz"),
            ).evaluate()
        )
    if args.out:
        report = write_external_report(evaluations, args.out)
    else:
        report = summarize_external(evaluations)
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(report.to_markdown(), encoding="utf-8")
    print(
        f"runs={report.total} scoreable={report.scoreable} coverage={report.evaluation_coverage:.1%} "
        f"mean={report.mean_score} not_evaluable={report.not_evaluable} evaluator_error={report.evaluator_error}"
    )
    if report.evaluator_error:
        return 3
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .core.runner import BenchmarkRunner, RunConfig
    from .core.validation import load_tasks
    from .reports.generator import ReportGenerator
    from .utils import write_json_atomic

    config: dict[str, Any] = {}
    if args.config:
        config = _load_yaml(args.config)
    run_cfg = RunConfig.from_dict(config.get("run") or {})
    if args.mode:
        run_cfg.mode = args.mode
    if args.split:
        run_cfg.split = args.split
    if args.task_ids:
        run_cfg.task_ids = list(args.task_ids)
        if args.mode is None and not args.config:
            run_cfg.mode = "set"
    if args.output_dir:
        run_cfg.output_dir = args.output_dir
    if args.run_name:
        run_cfg.run_name = args.run_name
    if args.timeout is not None:
        run_cfg.task_timeout_s = args.timeout
    if args.no_resume:
        run_cfg.resume = False
    if args.evaluation_mode:
        run_cfg.evaluation_mode = args.evaluation_mode

    factory = _build_agent_factory(args.agent, config)
    tasks = None
    if args.tasks:
        loaded, failures = load_tasks(args.tasks, strict=False)
        for failure in failures:
            print(f"skip invalid task: {failure}", file=sys.stderr)
        tasks = loaded
        if run_cfg.mode not in ("single", "set"):
            run_cfg.mode = "set" if len(tasks) > 1 else "single"
        if run_cfg.mode == "set" and len(tasks) > 1:
            run_cfg.task_ids = None
        elif run_cfg.mode == "single" and tasks:
            tasks = tasks[:1]
    if run_cfg.mode == "single" and tasks is not None and len(tasks) != 1:
        tasks = tasks[:1]

    try:
        runner = BenchmarkRunner(factory, run_cfg)
    except ModuleNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    outcomes = runner.run(tasks)
    agent_info = next((o.agent for o in outcomes if o.agent), {})
    manifest = {
        "run_id": runner.run_dir.name,
        "agent": agent_info,
        "config": run_cfg.to_dict(),
        "evaluation_mode": run_cfg.evaluation_mode or _common_evaluation_mode(outcomes),
        "benchmark_version": outcomes[0].task.version if outcomes else None,
        "dataset_version": _dataset_version(runner),
        "tasks": [o.task.task_id for o in outcomes],
    }
    from .utils import load_json as _load_json

    existing = _load_json(runner.run_dir / "manifest.json") if (runner.run_dir / "manifest.json").is_file() else {}
    write_json_atomic(runner.run_dir / "manifest.json", {**existing, **manifest})
    print(f"\nrun: {runner.run_dir}")
    print(f"tasks: {len(outcomes)}  done: {sum(1 for o in outcomes if o.status in ('ok', 'partial'))}")
    for outcome in outcomes:
        score = "nan" if outcome.score is None else f"{outcome.score:.4f}"
        print(f"  {outcome.task.task_id:<42} {outcome.status:<8} {score}")
    if args.report:
        paths = ReportGenerator(args.report_dir).generate(
            outcomes,
            run_id=runner.run_dir.name,
            environment=runner.environment,
            agent=agent_info,
            evaluation_mode=manifest["evaluation_mode"],
            benchmark_version=manifest["benchmark_version"],
            dataset_version=manifest["dataset_version"],
        )
        print("report:", ", ".join(str(p) for p in paths.values()))
    return 0


def _outcomes_from_run_dir(run_dir: Path) -> tuple[list[Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    from .core.runner import TaskOutcome, _result_from_dict
    from .core.task import BenchmarkTask
    from .utils import load_json

    outcomes = []
    env: dict[str, Any] = {}
    agent: dict[str, Any] = {}
    manifest = run_dir / "manifest.json"
    if manifest.is_file():
        data = load_json(manifest)
        agent = data.get("agent") or {}
    env_file = run_dir / "environment.json"
    if env_file.is_file():
        env = load_json(env_file)
    for path in sorted((run_dir / "results").glob("*.json")):
        data = load_json(path)
        try:
            task = BenchmarkTask.from_dict(data.get("task") or {"task_id": data["task_id"], "category": data["category"],
                                                            "asset_id": data.get("asset_id", ""), "representation": data.get("representation", "3DGS"),
                                                            "input": {"instruction": ""}, "evaluation": {"evaluator": data.get("evaluator", "unknown")}})
        except Exception as exc:
            print(f"skip unreadable result {path.name}: {exc}", file=sys.stderr)
            continue
        outcomes.append(
            TaskOutcome(
                task=task,
                status=data["status"],
                result=_result_from_dict(data["result"]) if data.get("result") else None,
                error=data.get("error"),
                trace_path=data.get("trace_path"),
                duration_s=float(data.get("duration_s", 0.0)),
                session_stats=data.get("session_stats") or {},
                agent=data.get("agent") or {},
                environment=data.get("environment") or {},
            )
        )
        env = env or (data.get("environment") or {})
        agent = agent or (data.get("agent") or {})
    if not outcomes:
        print(f"no results under {run_dir}", file=sys.stderr)
    run_cfg = load_json(manifest) if manifest.is_file() else {}
    return outcomes, env, agent, run_cfg


def _cmd_report(args: argparse.Namespace) -> int:
    from .reports.generator import ReportGenerator
    from .utils import load_json

    run_dir = Path(args.run_dir)
    if (run_dir / "results").is_dir():
        outcomes, env, agent, run_cfg = _outcomes_from_run_dir(run_dir)
        run_id = run_dir.name
    else:
        outcomes, env, agent, run_cfg = _outcomes_from_run_dir(run_dir.parent)
        run_id = run_dir.name
    weights = None
    profile = Path.cwd() / "configs" / "benchmark" / "weights.json"
    if profile.is_file():
        weights = load_json(profile)
    paths = ReportGenerator(args.output_dir).generate(
        outcomes,
        run_id=run_id,
        environment=env,
        agent=agent,
        weights=weights,
        evaluation_mode=run_cfg.get("evaluation_mode"),
        benchmark_version=(outcomes[0].task.version if outcomes else None),
        dataset_version=run_cfg.get("dataset_version"),
        formats=tuple(args.format),
    )
    for key, path in paths.items():
        print(f"{key}: {path}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from .core.assets import AssetLibrary
    from .core.task import BenchmarkTask
    from .replay.replay_engine import ReplayEngine
    from .replay.trace_schema import ReplayTrace
    from .utils import load_json

    trace_data = load_json(args.trace)
    trace = ReplayTrace.from_dict(trace_data)
    task_data = trace_data.get("scoring_task") or trace_data.get("task") or {}
    if not task_data:
        print("error: trace has no embedded task; use scripts/replay_trace.py --task", file=sys.stderr)
        return 2
    task = BenchmarkTask.from_dict(task_data)
    library = AssetLibrary.load(Path(args.asset_library), root=Path("."))
    asset = library.load_asset(task.asset_id)
    engine = ReplayEngine(task, asset)
    outcome = engine.exact_replay(trace)
    print(f"consistency: {outcome.report.consistency} passed={outcome.report.passed}")
    print(f"initial_state_match={outcome.report.initial_state_match} final_state_match={outcome.report.final_state_match}")
    if outcome.evaluation is not None:
        print(f"score={outcome.evaluation.score:.4f} (original {trace.result.get('score') if trace.result else 'n/a'})")
    for divergence in outcome.report.divergences[:20]:
        print(f"  step {divergence.step}: {divergence.field}: {divergence.expected!r} -> {divergence.actual!r}")
    if args.report:
        engine.export_report(outcome, args.report)
        print(f"report written to {args.report}")
    return 0 if outcome.report.passed else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    from .replay.comparison import compare_traces
    from .replay.trace_schema import ReplayTrace

    original = ReplayTrace.load(args.original)
    other = ReplayTrace.load(args.replay)
    report = compare_traces(original, other)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(report.to_markdown(), encoding="utf-8")
    return 0 if report.passed else 1


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    from .reports.leaderboard import Leaderboard

    board = Leaderboard(args.store)
    if args.ingest:
        for item in args.ingest:
            entries = board.ingest_report_dir(item)
            print(f"ingested {len(entries)} entr(ies) from {item}")
    if args.benchmark_version:
        markdown = board.to_markdown(
            benchmark_version=args.benchmark_version,
            dataset_version=args.dataset_version,
            evaluation_mode=args.evaluation_mode,
        )
        print(markdown)
        if args.out:
            Path(args.out).write_text(markdown, encoding="utf-8")
            print(f"written to {args.out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from .core.assets import AssetLibrary
    from .core.validation import TaskValidator, load_tasks
    from .datasets.loader import check_ground_truth_quality

    root = _root()
    tasks, failures = load_tasks(Path(args.tasks), strict=False)
    validator = TaskValidator()
    problem = 0
    print(f"tasks: {len(tasks)} valid, {len(failures)} invalid")
    for failure in failures:
        problem += 1
        print(f"  INVALID {failure}", file=sys.stderr)
    for task in tasks:
        if not task.has_ground_truth:
            print(f"  WARN {task.task_id}: no ground_truth (evaluator may skip)")
    from .datasets.loader import Dataset

    dataset = Dataset.load(root=root)
    split_errors = dataset.splits.validate()
    print(f"splits: {len(split_errors)} problem(s)")
    for err in split_errors:
        problem += 1
        print(f"  ERROR {err}", file=sys.stderr)
    library = AssetLibrary.load(root / "benchmark/datasets/asset_library.json", root=root)
    available = 0
    for asset_id in library.asset_ids():
        try:
            asset = library.load_asset(asset_id)
        except FileNotFoundError:
            print(f"  SKIP  {asset_id}: not downloaded")
            continue
        available += 1
        report = check_ground_truth_quality(asset)
        status = "OK" if report["ok"] else "WARN"
        print(f"  {status}  {asset_id} ({asset.count} gaussians)")
        for issue in report["issues"]:
            print(f"        - {issue}")
    print(f"assets: {available} available, {len(library)} registered")
    del validator
    return 1 if (problem and args.strict) else 0


def _cmd_list(args: argparse.Namespace) -> int:
    if args.what == "tasks":
        from .datasets.loader import Dataset, summarize_tasks

        dataset = Dataset.load(root=_root())
        print(json.dumps(summarize_tasks(dataset.tasks), indent=2, ensure_ascii=False))
        for task in dataset.tasks:
            print(f"  {task.task_id:<42} {task.category.value:<15} {task.evaluation.evaluator}")
    elif args.what == "agents":
        from .agents.registry import available_agents

        print("\n".join(available_agents()))
    elif args.what == "evaluators":
        from .evaluators import available_evaluators

        print("\n".join(available_evaluators()))
    elif args.what == "metrics":
        from .evaluators.metrics import METRIC_REGISTRY, higher_is_better

        for name, (_fn, _higher) in sorted(METRIC_REGISTRY.items()):
            print(f"{name:<32} {'higher' if higher_is_better(name) else 'lower'}-is-better")
    elif args.what == "datasets":
        from .datasets.loader import DatasetManifest

        manifest = DatasetManifest.load(_root() / "benchmark/datasets/manifests/dataset_manifest.json", root=_root())
        print(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
