"""Replay Engine（开发清单 §7.3 / §7.4）。

三种模式必须严格区分，不能混为一谈：

======== ==================================== ==============================
模式     做什么                               验证什么
======== ==================================== ==============================
Exact    按原轨迹的工具参数逐步重放            环境与工具执行的一致性
Agent    用同一 Agent、同一任务重新决策        模型决策的可重复性
Cross    把同一任务交给另一个 Agent            不同 Agent 的能力差异
======== ==================================== ==============================

不能承诺 GPU 渲染与大模型推理 bitwise 一致，因此比较分三级：
``strict``（资产哈希与指标完全一致）/ ``tolerant``（指标在容差内）/
``divergent``（超出容差或执行路径不同）。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.gaussian import GaussianAsset
from ..core.render import NumpyRenderer
from ..core.session import AgentSession
from ..core.task import BenchmarkTask
from ..core.tools import build_toolset
from ..evaluators.base import EvaluationResult
from ..utils import ensure_dir, get_logger, load_json, set_global_seed, write_json_atomic
from .comparison import ReplayReport, compare_traces
from .recorder import TraceRecorder
from .trace_schema import ReplayEvent, ReplayTrace

__all__ = ["ReplayMode", "ReplayEngine", "ReplayOutcome", "StepResult"]

log = get_logger(__name__)


class ReplayMode:
    EXACT = "exact"
    AGENT = "agent"
    CROSS = "cross"


@dataclass
class StepResult:
    index: int
    event: ReplayEvent
    executed: bool
    ok: bool
    state_version: int | None
    error: str | None = None
    divergence: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "event_id": self.event.event_id,
            "tool": self.event.tool,
            "executed": self.executed,
            "ok": self.ok,
            "state_version": self.state_version,
            "error": self.error,
            "divergence": list(self.divergence),
        }


@dataclass
class ReplayOutcome:
    trace: ReplayTrace
    steps: list[StepResult]
    report: ReplayReport | None = None
    evaluation: EvaluationResult | None = None
    paused_at: int | None = None


class ReplayEngine:
    """轨迹重放与逐步执行。

    Parameters
    ----------
    task : BenchmarkTask
        原任务（含 GT，用于重新评测；不会传给 Agent）。
    asset : GaussianAsset
        初始资产。Exact Replay 会校验其哈希与原轨迹一致。
    agent_factory : Callable[[], Any] | None
        Agent 模式使用。
    tool_source : Any
        外部工具源（GSBlender 等）。未提供时从 ``agent_factory()`` 声明的工具源取，
        因此接入的编排工具在重放里与正式运行使用同一套工具注册与权限标注。
    """

    def __init__(
        self,
        task: BenchmarkTask,
        asset: GaussianAsset,
        *,
        agent_factory: Callable[[], Any] | None = None,
        renderer: Any = None,
        artifact_dir: str | Path | None = None,
        seed: int | None = None,
        tool_source: Any = None,
    ) -> None:
        self.task = task
        self.asset = asset
        self.agent_factory = agent_factory
        self.renderer = renderer or NumpyRenderer()
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.seed = task.seed if seed is None else seed
        self.tool_source = tool_source

    # ---- Exact Replay ---------------------------------------------------
    def restore_initial_state(self, trace: ReplayTrace) -> list[str]:
        """校验初始资产 / 场景 / 相机 / 光照能否恢复。返回不一致的项。"""
        problems: list[str] = []
        expected = (trace.initial_state or {}).get("asset_hash")
        actual = self.asset.digest()
        if expected and expected != actual:
            problems.append(f"asset hash mismatch: trace={expected} asset={actual}")
        env_expected = (trace.environment or {}).get("renderer")
        env_actual = getattr(self.renderer, "name", type(self.renderer).__name__)
        if env_expected and env_expected != env_actual:
            problems.append(f"renderer mismatch: trace={env_expected} now={env_actual}")
        return problems

    def _new_session(self, trace: ReplayTrace) -> tuple[AgentSession, TraceRecorder]:
        recorder = TraceRecorder(self.task, environment=trace.environment, renderer=self.renderer)
        recorder.set_agent({**trace.agent, "replay_of": trace.trace_id})
        recorder.deterministic = dict(trace.deterministic or {})
        allowed = self.task.constraints.allowed_tools
        tools = self._toolset(list(allowed) if allowed else None, trace)
        session = AgentSession(
            task_id=self.task.task_id,
            asset=self.asset,
            tools=tools,
            constraints=self.task.constraints,
            artifact_dir=self.artifact_dir,
            renderer=self.renderer,
            max_tool_calls=self.task.constraints.max_tool_calls,
            recorder=recorder,
            asset_hash=self.asset.digest(),
        )
        session.agent_info = recorder.agent
        recorder.bind_session(session)
        return session, recorder

    def exact_replay(
        self,
        trace: ReplayTrace,
        *,
        start_step: int = 0,
        stop_step: int | None = None,
        pause_at: int | None = None,
        on_step: Callable[[StepResult], None] | None = None,
    ) -> ReplayOutcome:
        """按原参数重放。``pause_at`` 用于交互式单步调试（返回 ``paused_at``）。"""
        set_global_seed(self.seed + int((trace.deterministic or {}).get("seeds", {}).get("task", 0)))
        problems = self.restore_initial_state(trace)
        session, recorder = self._new_session(trace)
        results: list[StepResult] = []
        paused = None
        tool_events = [e for e in trace.events if e.type not in ("note", "final")]
        for idx, event in enumerate(tool_events):
            if idx < start_step:
                continue
            if stop_step is not None and idx >= stop_step:
                break
            if pause_at is not None and idx == pause_at:
                paused = idx
                break
            step = self._replay_event(session, recorder, event, idx)
            results.append(step)
            if on_step is not None:
                on_step(step)
        record = session.finish(self._final_output(trace), task=self.task)
        replay_trace = recorder.build(record, result=None, final_output=self._final_output(trace))
        self._restore_camera_lighting(session, trace)  # 在 final 事件之后恢复，避免污染逐条对比
        evaluation = self._evaluate(record)
        replay_trace.result = evaluation.to_dict()
        if not (evaluation.metrics or evaluation.details):
            # 评测不适用（缺 GT）时保留分数占位，但指标沿用原轨迹以便对比
            if trace.result and trace.result.get("metrics"):
                evaluation.metrics = dict(trace.result["metrics"])
                replay_trace.result = evaluation.to_dict()
                replay_trace.notes.append("replay evaluation had no GT; metrics copied from the original trace")
        report = compare_traces(trace, replay_trace, mode=ReplayMode.EXACT)
        if problems:
            report.initial_state_match = False
            report.notes.extend(problems)
            report.passed = False
            report.consistency = "incomparable"
        return ReplayOutcome(trace=replay_trace, steps=results, report=report, evaluation=evaluation, paused_at=paused)

    def _replay_event(self, session: AgentSession, recorder: TraceRecorder, event: ReplayEvent, idx: int) -> StepResult:
        if event.type == "observation" and event.result.get("ok") is None:
            # 纯观察事件（非工具触发）：按记录的相机/光照重渲染一次
            try:
                obs = session.render(
                    camera=event.camera_pose or {},
                    lighting=event.lighting or {},
                    render_settings=event.render_settings or {},
                    tool=event.tool,
                )
                return StepResult(idx, event, True, True, obs.state_version)
            except Exception as exc:
                return StepResult(idx, event, True, False, None, error=str(exc))
        if event.type == "observation":
            # 渲染工具：按原参数调用同名渲染工具，保证状态版本与原始一致
            tool = event.tool or "render_view"
            arguments = dict(event.arguments or {})
            arguments.setdefault("camera", event.camera_pose or {})
            arguments.setdefault("lighting", event.lighting or {})
            if event.render_settings:
                arguments.setdefault("render_settings", event.render_settings)
            result = session.call(tool, arguments, observer="replay")
            divergence = []
            if bool(result.ok) != bool(event.result.get("ok", event.status == "ok")):
                divergence.append({"field": "result.ok", "expected": event.result.get("ok"), "actual": result.ok})
            if event.state_version is not None and result.version != event.state_version:
                divergence.append({"field": "state_version", "expected": event.state_version, "actual": result.version})
            return StepResult(idx, event, True, result.ok, result.version, error=result.error, divergence=divergence)
        tool = event.tool or ""
        result = session.call(tool, dict(event.arguments or {}), observer="replay")
        divergence = []
        if bool(result.ok) != (event.status == "ok"):
            divergence.append({"field": "status", "expected": event.status, "actual": "ok" if result.ok else "failed"})
        if event.state_version is not None and result.version != event.state_version:
            divergence.append({"field": "state_version", "expected": event.state_version, "actual": result.version})
        return StepResult(idx, event, True, result.ok, result.version, error=result.error, divergence=divergence)

    def _restore_camera_lighting(self, session: AgentSession, trace: ReplayTrace) -> None:
        camera = (trace.initial_state or {}).get("camera")
        lighting = (trace.initial_state or {}).get("lighting")
        if camera or lighting:
            try:
                session.render(camera=camera or {}, lighting=lighting or {})
            except Exception as exc:  # pragma: no cover - 渲染失败不应阻断重放记录
                log.debug("final camera/lighting restore failed: %s", exc)

    # ---- Agent / Cross Replay ------------------------------------------
    def _toolset(self, names: list[str] | None, trace: ReplayTrace | None = None) -> dict[str, Any]:
        """重放用的工具集。

        外部编排工具（GSBlender 等）的注册表在运行时才可用，且不在内置 ``TOOL_REGISTRY``
        里；``tool_source`` 与 Runner 用的是同一个适配层。``exact_replay`` 不需要执行
        工具，因此拿不到工具源时退回内置工具即可。
        """
        from ..agents.base import tool_source_of, toolset_from_source

        source = self.tool_source
        if source is None and self.agent_factory is not None:
            try:
                source = tool_source_of(self.agent_factory())
            except Exception:  # 工具源拿不到不影响逐条重放（参数来自轨迹）
                source = None
        tools = toolset_from_source(source, names) if source is not None else None
        return tools or build_toolset(names)

    def agent_replay(self, trace: ReplayTrace | None = None, *, agent_factory: Callable[[], Any] | None = None) -> ReplayOutcome:
        """用 Agent 重新决策（不重放参数）。返回的 trace 可以与原轨迹对比。"""
        factory = agent_factory or self.agent_factory
        if factory is None:
            raise ValueError("agent_replay requires an agent_factory")
        from ..core.runner import BenchmarkRunner, RunConfig

        output_dir = Path(self.artifact_dir.parent) if self.artifact_dir else Path("runs")
        runner = BenchmarkRunner(
            factory,
            RunConfig(mode="single", output_dir=str(output_dir),
                      run_name=f"replay-{self.task.task_id}", resume=False, save_traces=True),
            dataset=_single_asset_dataset(self.task, self.asset),
            renderer=self.renderer,
        )
        outcomes = runner.run([self.task])
        if not outcomes:
            raise RuntimeError("agent replay produced no outcome")
        outcome = outcomes[0]
        replay_trace = self._trace_from_outcome(outcome)
        report = compare_traces(trace, replay_trace, mode=ReplayMode.AGENT, compare_results=True) if trace else None
        return ReplayOutcome(trace=replay_trace, steps=[], report=report, evaluation=outcome.result)

    def cross_agent_replay(self, other_agent_factory: Callable[[], Any], reference: ReplayTrace | None = None) -> ReplayOutcome:
        return self.agent_replay(reference, agent_factory=other_agent_factory)

    def _trace_from_outcome(self, outcome: Any) -> ReplayTrace:
        if outcome.trace_path and Path(outcome.trace_path).is_file():
            return ReplayTrace.load(outcome.trace_path)
        recorder = TraceRecorder(self.task, environment=outcome.environment, renderer=self.renderer)
        recorder.set_agent(outcome.agent)
        raise FileNotFoundError("agent replay did not save a trace; enable save_traces")

    def _evaluate(self, record: Any) -> EvaluationResult:
        from ..evaluators import build_evaluator  # 延迟导入，避免 core <-> evaluators 循环

        evaluator = build_evaluator(self.task.evaluation.evaluator, self.task.evaluation.options)
        return evaluator(self.task, record, asset=self.asset)

    @staticmethod
    def _final_output(trace: ReplayTrace) -> Any:
        for event in reversed(trace.events):
            if event.type == "final":
                return event.extra.get("final_output")
        return trace.final_output

    # ---- 交互式单步 -----------------------------------------------------
    def stepwise(
        self,
        trace: ReplayTrace,
        *,
        start_step: int = 0,
        until: int | None = None,
    ) -> Iterator[StepResult]:
        """逐步执行生成器：调用方每次 ``next()`` 执行一步，实现暂停/继续。"""
        session, recorder = self._new_session(trace)
        tool_events = [e for e in trace.events if e.type not in ("note", "final")]
        end = len(tool_events) if until is None else until
        for idx in range(start_step, end):
            yield self._replay_event(session, recorder, tool_events[idx], idx)

    # ---- 失败定位与报告 -------------------------------------------------
    @staticmethod
    def locate_failures(outcome: ReplayOutcome) -> list[dict[str, Any]]:
        found = []
        for step in outcome.steps:
            if not step.ok or step.divergence:
                found.append(step.to_dict())
        if outcome.report is not None:
            found.extend({"step": d.step, "field": d.field, "expected": d.expected, "actual": d.actual} for d in outcome.report.divergences)
        return found

    def export_report(self, outcome: ReplayOutcome, path: str | Path) -> Path:
        path = Path(path)
        ensure_dir(path.parent)
        if outcome.report is not None:
            outcome.report.save(path.with_suffix(".json"))
            path.write_text(outcome.report.to_markdown(), encoding="utf-8")
        else:
            write_json_atomic(path.with_suffix(".json"), {"steps": [s.to_dict() for s in outcome.steps]})
        return path

    def comparison_report(self, original: ReplayTrace, others: list[ReplayTrace], path: str | Path) -> Path:
        """多次实验并排比较（开发清单 §7.5）。"""
        rows = []
        for trace in [original, *others]:
            rows.append(
                {
                    "trace_id": trace.trace_id,
                    "agent": trace.agent,
                    "tool_calls": len(trace.tool_events()),
                    "observations": len(trace.observation_events()),
                    "final_asset_hash": (trace.final_state or {}).get("asset_hash"),
                    "score": (trace.result or {}).get("score"),
                    "primary_metric": (trace.result or {}).get("primary_metric"),
                }
            )
        payload = {"task_id": self.task.task_id, "runs": rows}
        path = Path(path)
        ensure_dir(path.parent)
        write_json_atomic(path, payload)
        return path


def load_task_and_asset(trace_path: str | Path, *, root: str | Path = ".") -> tuple[BenchmarkTask, GaussianAsset, ReplayTrace]:
    """从轨迹文件恢复 (任务, 初始资产)。"""
    from ..core.assets import AssetLibrary
    from ..core.task import BenchmarkTask

    trace = ReplayTrace.load(trace_path)
    data = load_json(trace_path)
    task_data = data.get("scoring_task") or data.get("task") or {}
    if not task_data:
        raise ValueError("trace does not embed the task definition; pass the task file explicitly")
    task = BenchmarkTask.from_dict(task_data)
    library = AssetLibrary.load(Path(root) / "benchmark/datasets/asset_library.json", root=root)
    asset = library.load_asset(task.asset_id)
    return task, asset, trace


def _single_asset_dataset(task: BenchmarkTask, asset: GaussianAsset) -> Any:
    from ..core.assets import AssetLibrary
    from ..datasets import Dataset, Splits

    library = AssetLibrary()
    library.register_inline(task.asset_id, asset)
    return Dataset(tasks=[task], splits=Splits(test=[task.asset_id]), library=library)
