"""Benchmark Runner（开发清单 §1.1 与 §12 Phase 1）。

职责：
* 单任务 / 任务集 / 完整 Benchmark 三种运行模式；
* 单任务超时控制（``SIGALRM`` 在 Unix，主线程 ``sys.settrace`` 在 Windows）；
* 失败隔离：一个任务失败/超时不影响其余任务；
* 断点续跑：结果逐任务落盘，``resume`` 时跳过指纹一致且已完成的任务；
* 记录 Blender / GSBlender / Renderer / CUDA / Python 等版本信息；
* 为每个任务生成 :class:`~gsblender_benchmark.replay.ReplayTrace`。

运行器本身**不做任何假设**：资产、Agent、渲染器、评测器都可以替换。
"""

from __future__ import annotations

import platform
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__
from ..evaluators.base import EvaluationResult
from ..utils import ensure_dir, get_logger, set_global_seed, sha256_json, write_json_atomic
from .assets import AssetLibrary
from .gaussian import GaussianAsset
from .render import NumpyRenderer
from .session import AgentSession, BudgetExceededError, ToolError
from .task import BenchmarkTask
from .tools import build_toolset

__all__ = [
    "RunConfig",
    "TaskOutcome",
    "TaskTimeoutError",
    "BenchmarkRunner",
    "collect_environment",
    "timeout_guard",
]

log = get_logger(__name__)


class TaskTimeoutError(TimeoutError):
    """单任务超时。"""


# ---------------------------------------------------------------------------
# 超时控制
# ---------------------------------------------------------------------------


@contextmanager
def timeout_guard(seconds: float | None) -> Iterator[None]:
    """跨平台的单任务超时。

    * Unix：``signal.setitimer``，可打断纯 Python 与阻塞 I/O；
    * Windows：主线程用 ``sys.settrace`` 在每行/每次调用检查截止时间；
      非主线程无法安装 trace，退化为仅在工具调用边界检查（见于 ``AgentSession``）。
    """
    if seconds is None or seconds <= 0:
        yield
        return
    if sys.platform != "win32" and threading.current_thread() is threading.main_thread():
        import signal

        def _handler(signum: int, frame: Any) -> None:
            raise TaskTimeoutError(f"task timeout after {seconds}s")

        old = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
        return

    deadline = time.time() + seconds
    old_trace = sys.gettrace()
    main_thread = threading.current_thread() is threading.main_thread()

    def _trace(frame: Any, event: str, arg: Any) -> Any:
        if time.time() > deadline:
            raise TaskTimeoutError(f"task timeout after {seconds}s")
        return _trace if main_thread else None

    if main_thread:
        sys.settrace(_trace)
    try:
        yield
    finally:
        if main_thread:
            sys.settrace(old_trace)


# ---------------------------------------------------------------------------
# 环境信息
# ---------------------------------------------------------------------------


def collect_environment(*, renderer: Any = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """记录评测环境的版本快照。缺失的组件记为 ``None`` 而不是报错。"""
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.platform(),
        "platform": sys.platform,
        "benchmark_version": __version__,
        "numpy": _pkg_version("numpy"),
        "blender": _blender_version(),
        "gsblender": _pkg_version("gsblender") or _pkg_version("bpy_extras"),
        "renderer": _renderer_name(renderer),
        "cuda": _cuda_version(),
        "gpu": _gpu_name(),
        "torch": _pkg_version("torch"),
    }
    if extra:
        env.update(extra)
    return env


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def _blender_version() -> str | None:
    try:  # pragma: no cover - 仅 Blender 内可用
        import bpy  # type: ignore

        return ".".join(str(v) for v in bpy.app.version)
    except Exception:
        return _pkg_version("bpy")


def _cuda_version() -> str | None:
    try:  # pragma: no cover - 取决于 GPU
        import torch

        return torch.version.cuda if torch.cuda.is_available() else None
    except Exception:
        return None


def _gpu_name() -> str | None:
    try:  # pragma: no cover
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def _renderer_name(renderer: Any) -> str:
    if renderer is None:
        return "numpy"
    return str(getattr(renderer, "name", type(renderer).__name__))


# ---------------------------------------------------------------------------
# 配置与结果
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """一次运行的配置（也可以从 YAML 读入，见 ``configs/``）。"""

    mode: str = "set"  # single | set | full
    split: str | None = None  # train | val | test（mode=full 时必填）
    output_dir: str | Path = "runs"
    run_name: str | None = None
    resume: bool = True
    task_timeout_s: float = 300.0
    max_tool_calls: int | None = None
    max_observations: int | None = None
    on_missing_asset: str = "skip"  # skip | error
    on_validation_error: str = "skip"  # skip | error
    save_traces: bool = True
    save_snapshots: bool = False
    record_images: bool = True
    max_tasks: int | None = None
    categories: list[str] | None = None
    difficulties: list[str] | None = None
    tags: list[str] | None = None
    task_ids: list[str] | None = None
    evaluation_mode: str | None = None  # model | agent | None(全部)
    renderer: str = "numpy"  # numpy | gsblender
    render_settings: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    fail_fast: bool = False
    asset_library: str | None = None
    tasks_root: str | None = None
    splits_path: str | None = None
    manifest_path: str | None = None
    dataset_root: str = "."
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "extra"}
        out.update(self.extra)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in data.items() if k in known and k != "extra"}
        cfg = cls(**kwargs)
        cfg.extra = {k: v for k, v in data.items() if k not in known}
        return cfg


@dataclass
class TaskOutcome:
    task: BenchmarkTask
    status: str  # ok | partial | failed | timeout | skipped
    result: EvaluationResult | None = None
    error: str | None = None
    trace_path: str | None = None
    duration_s: float = 0.0
    session_stats: dict[str, Any] = field(default_factory=dict)
    agent: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float | None:
        return None if self.result is None else self.result.score

    @property
    def completed(self) -> bool:
        if self.status not in ("ok", "partial") or self.result is None or not self.result.ok:
            return False
        return bool(self.result.score >= self.task.evaluation.pass_threshold) or self.result.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task.task_id,
            "category": self.task.category.value,
            "difficulty": self.task.difficulty.value,
            "representation": self.task.representation.value,
            "weight": self.task.weight,
            "version": self.task.version,
            "asset_id": self.task.asset_id,
            "status": self.status,
            "error": self.error,
            "result": self.result.to_dict() if self.result else None,
            "score": self.score,
            "passed": None if self.result is None else self.result.passed,
            "completed": self.completed,
            "duration_s": round(self.duration_s, 6),
            "session_stats": dict(self.session_stats),
            "agent": dict(self.agent),
            "trace_path": self.trace_path,
            "evaluator": self.task.evaluation.evaluator,
            "primary_metric": None if self.result is None else self.result.primary_metric,
        }

    # 供报告层使用的便利属性
    @property
    def done(self) -> bool:
        return self.status in ("ok", "partial") and self.result is not None and self.result.ok


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    def __init__(
        self,
        agent_factory: Callable[[], Any],
        config: RunConfig | None = None,
        *,
        dataset: Any | None = None,  # Datasets.Dataset；用 Any 避免 core <-> datasets 循环
        library: AssetLibrary | None = None,
        renderer: Any = None,
    ) -> None:
        from ..datasets import Dataset  # 延迟导入，避免 core <-> datasets 循环

        self.config = config or RunConfig()
        self._agent_factory = agent_factory
        self.dataset = dataset or Dataset.load(
            root=self.config.dataset_root,
            tasks_root=self.config.tasks_root or "benchmark/tasks",
            splits_path=self.config.splits_path or "benchmark/datasets/splits/splits.json",
            manifest_path=self.config.manifest_path or "benchmark/datasets/manifests/dataset_manifest.json",
            asset_library_path=self.config.asset_library or "benchmark/datasets/asset_library.json",
        )
        self.library = library or self.dataset.library
        self.renderer = renderer or (None if self.config.renderer == "blender" else NumpyRenderer(self.config.render_settings))
        self.run_id = self.config.run_name or time.strftime("run-%Y%m%d-%H%M%S")
        self.run_dir = ensure_dir(Path(self.config.output_dir) / self.run_id)
        self.trace_dir = ensure_dir(self.run_dir / "traces")
        self.environment = collect_environment(renderer=self.renderer)
        self.environment["config"] = self.config.to_dict()
        # 续跑判断只依赖「影响结果的环境」，输出目录/续跑开关这类配置不算
        volatile = ("output_dir", "run_name", "resume", "fail_fast", "max_tasks")
        self._environment_hash = sha256_json(
            {k: v for k, v in self.environment.items() if k != "config"}
            | {"config": {k: v for k, v in self.config.to_dict().items() if k not in volatile}}
        )
        self._outcomes: list[TaskOutcome] = []
        write_json_atomic(self.run_dir / "manifest.json", {
            "run_id": self.run_id,
            "config": self.config.to_dict(),
            "environment": self.environment,
            "dataset_version": getattr(getattr(self.dataset, "manifest", None), "version", None),
        })

    # ---- 任务选择 -------------------------------------------------------
    def _resolve_tasks(self, tasks: list[BenchmarkTask] | None) -> list[BenchmarkTask]:
        from ..datasets.loader import select_tasks

        mode = self.config.mode
        all_tasks = list(tasks) if tasks is not None else self.dataset.tasks
        if mode == "single":
            if not all_tasks and self.config.task_ids is None:
                raise ValueError("mode=single requires exactly one task")
        elif mode == "full":
            split = self.config.split or "test"
            allowed = set(self.dataset.splits.assets(split))
            if allowed != {"*"}:
                all_tasks = [t for t in all_tasks if t.asset_id in allowed]
        selected = select_tasks(
            all_tasks,
            categories=self.config.categories,
            difficulties=self.config.difficulties,
            tags=self.config.tags,
            task_ids=self.config.task_ids,
        )
        if self.config.evaluation_mode:
            selected = [t for t in selected if t.evaluation_mode.value == self.config.evaluation_mode]
        if mode == "single":
            selected = selected[:1]
        if self.config.max_tasks is not None:
            selected = selected[: self.config.max_tasks]
        return selected

    # ---- 主入口 ---------------------------------------------------------
    def run(self, tasks: list[BenchmarkTask] | None = None) -> list[TaskOutcome]:
        selected = self._resolve_tasks(tasks)
        log.info("run %s: %d task(s), output=%s", self.run_id, len(selected), self.run_dir)
        write_json_atomic(self.run_dir / "environment.json", self.environment)
        self._outcomes = []
        for task in selected:
            outcome = self._run_one(task)
            self._outcomes.append(outcome)
            if self.config.fail_fast and outcome.status == "failed":
                log.warning("fail_fast: aborting after %s", task.task_id)
                break
        return self._outcomes

    @property
    def outcomes(self) -> list[TaskOutcome]:
        return list(self._outcomes)

    def _task_result_path(self, task_id: str) -> Path:
        return self.run_dir / "results" / f"{task_id}.json"

    def _load_cached(self, task: BenchmarkTask) -> TaskOutcome | None:
        path = self._task_result_path(task.task_id)
        if not path.is_file():
            return None
        try:
            from ..utils import load_json

            data = load_json(path)
        except Exception:
            return None
        if data.get("task_fingerprint") != task.fingerprint:
            return None
        if data.get("environment_hash") not in (None, self._environment_hash):
            log.info("%s: environment changed, re-running", task.task_id)
            return None
        return TaskOutcome(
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

    def _run_one(self, task: BenchmarkTask) -> TaskOutcome:
        from ..replay.comparison import finish_trace
        from ..replay.recorder import TraceRecorder

        if self.config.resume:
            cached = self._load_cached(task)
            if cached is not None:
                log.info("%s: cached (%s)", task.task_id, cached.status)
                if self.config.save_traces and cached.trace_path is None:
                    cached.trace_path = None
                return cached

        ensure_dir(self.run_dir / "results")
        started = time.time()
        set_global_seed(task.seed + self.config.seed)
        outcome = TaskOutcome(task=task, status="failed")
        recorder = TraceRecorder(task, environment=self.environment, renderer=self.renderer)
        agent: Any = None
        try:
            asset = self.library.load_asset(task.asset_id)
        except FileNotFoundError as exc:
            if self.config.on_missing_asset == "error":
                outcome = TaskOutcome(task=task, status="failed", error=str(exc), duration_s=time.time() - started)
                self._persist(outcome)
                return outcome
            log.warning("%s: asset '%s' missing, skipping (%s)", task.task_id, task.asset_id, exc)
            outcome = TaskOutcome(task=task, status="skipped", error=str(exc), duration_s=time.time() - started)
            self._persist(outcome)
            return outcome

        agent = self._agent_factory()
        agent_name = getattr(agent, "name", type(agent).__name__)
        caps = getattr(agent, "capabilities", None)
        info = {
            "name": agent_name,
            "model": getattr(agent, "model_name", None) or getattr(agent, "model", None),
            "framework": getattr(agent, "framework", None),
            "capabilities": caps.to_dict() if hasattr(caps, "to_dict") else None,
            "options": _jsonable(getattr(agent, "public_options", lambda: None)()),
        }
        recorder.set_agent(info)
        tools = self._toolset_for(task, agent)
        timeout = task.constraints.time_limit_s or self.config.task_timeout_s
        session = AgentSession(
            task_id=task.task_id,
            asset=asset,
            tools=tools,
            constraints=task.constraints,
            artifact_dir=(self.run_dir / "artifacts" / task.task_id) if self.config.record_images else None,
            renderer=self.renderer,
            deadline=time.time() + timeout,
            max_tool_calls=self.config.max_tool_calls,
            max_observations=self.config.max_observations,
            recorder=recorder,
            asset_hash=asset.digest(),
        )
        session.agent_info = info
        recorder.bind_session(session)

        final_output: Any = None
        failure: dict[str, Any] | None = None
        outcome = TaskOutcome(task=task, status="ok")
        try:
            with timeout_guard(timeout):
                final_output = self._drive_agent(agent, task, session)
        except TaskTimeoutError as exc:
            outcome.status = "timeout"
            failure = {"type": "timeout", "message": str(exc)}
        except BudgetExceededError as exc:
            outcome.status = "timeout"
            failure = {"type": "budget", "message": str(exc)}
        except Exception as exc:  # Agent 内部异常：隔离到该任务
            outcome.status = "failed"
            failure = {"type": "agent_error", "message": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            log.error("%s: agent error: %s", task.task_id, failure["message"])
            log.debug(failure["traceback"])
        else:
            # Agent 正常结束。会话里出现工具/渲染失败时标记 partial（不阻断评测），
            # 由各 Evaluator 自行判断是否影响任务完成。空选区属于可预期的探测结果
            # （例如随机 baseline 在阈值筛选后继续编辑），不计入失败。
            unexpected = [c for c in session.calls if not c.ok and c.result.error_type != "EmptySelectionError"]
            if unexpected:
                outcome.status = "partial"
                outcome.error = f"{len(unexpected)} tool call(s) failed"
        finally:
            try:
                record = session.finish(final_output, failure=failure, task=task)
            except Exception as exc:  # pragma: no cover - 防御
                record = session.finish(final_output, failure={"type": "session", "message": str(exc)})
            if session.artifact_dir is not None:
                session.save_artifacts_manifest()

        outcome.session_stats = record.stats.to_dict()
        outcome.agent = info
        outcome.environment = self.environment

        try:
            if outcome.status in ("failed", "timeout"):
                reason = failure["type"] if failure else "failed"
                message = failure["message"] if failure and failure.get("message") else reason
                outcome.result = EvaluationResult.skipped(task.task_id, task.evaluation.evaluator, message)
                outcome.error = outcome.error or message
            else:
                evaluation = self._evaluate(task, record, session.asset)
                outcome.result = evaluation
                if not evaluation.ok:
                    outcome.status = "skipped"
                    outcome.error = evaluation.skipped_reason
                elif outcome.status != "partial":
                    outcome.status = "ok"
        except Exception as exc:  # 轨迹/评测阶段的任何异常都不能吞掉
            outcome.status = "failed"
            outcome.error = f"{type(exc).__name__}: {exc}"
            log.error("%s: post-run failure: %s", task.task_id, traceback.format_exc())
            outcome.result = outcome.result or EvaluationResult.skipped(task.task_id, task.evaluation.evaluator, outcome.error)
        outcome.duration_s = time.time() - started

        finish_trace(recorder, task, record, outcome.result, final_output, skip_images=not self.config.record_images)
        if self.config.save_traces:
            trace_path = self.trace_dir / f"{task.task_id}.json"
            recorder.write(trace_path)
            outcome.trace_path = str(trace_path)
        if self.config.save_snapshots:
            snap_dir = ensure_dir(self.run_dir / "snapshots" / task.task_id)
            from .gaussian import save_asset_npz

            save_asset_npz(asset, snap_dir / "final.npz")
        self._persist(outcome)
        log.info("%s: %s score=%.4f (%.2fs)", task.task_id, outcome.status, outcome.result.score if outcome.result else float("nan"), outcome.duration_s)
        return outcome

    def _persist(self, outcome: TaskOutcome) -> None:
        payload = outcome.to_dict()
        payload["task_fingerprint"] = outcome.task.fingerprint
        payload["environment_hash"] = self._environment_hash
        payload["environment"] = self.environment
        path = self._task_result_path(outcome.task.task_id)
        write_json_atomic(path, payload)

    # ---- Agent 驱动 -----------------------------------------------------
    def _tool_names(self, task: BenchmarkTask, agent: Any) -> list[str]:
        """任务声明的允许清单优先；否则给全部内置工具。"""
        allowed = task.constraints.allowed_tools
        if allowed:
            return list(allowed)
        return list(build_toolset())

    def _toolset_for(self, task: BenchmarkTask, agent: Any) -> dict[str, Any]:
        """工具集：Agent 声明了工具源（如 GSBlender）就用它的注册表，否则用内置工具。

        ``allowed_tools`` 对两者一视同仁：外部工具源只暴露任务允许的工具；
        校验仍由 :class:`AgentSession` 完成（被拒绝的调用同样计入 ``max_tool_calls``）。
        """
        from ..agents.base import tool_source_of, toolset_from_source

        allowed = task.constraints.allowed_tools
        source = tool_source_of(agent)
        if source is not None:
            tools = toolset_from_source(source, list(allowed) if allowed else None)
            if tools:
                return tools
        return build_toolset(list(allowed) if allowed else None)

    def _drive_agent(self, agent: Any, task: BenchmarkTask, session: AgentSession) -> Any:
        from ..agents.base import AgentResponse, AgentToolProxy, ObservationPayload

        views = task.agent_view()
        specs = session.tool_specs()
        agent.initialize(views, specs)
        proxy = AgentToolProxy(session)
        for setter in ("attach_tools", "attach_session", "bind"):
            if hasattr(agent, setter):
                try:
                    getattr(agent, setter)(proxy)
                except TypeError:
                    pass
        caps = getattr(agent, "capabilities", None)
        model_based = bool(getattr(caps, "model_based", False))
        default_rounds = 1 if model_based else 32
        max_rounds = int(getattr(caps, "max_rounds", None) or default_rounds)
        if session.max_tool_calls is not None:
            # 预算比轮次更紧时提前收敛，避免空转
            max_rounds = min(max_rounds, int(session.max_tool_calls) + 1)
        if not model_based:
            # 先给一次静态观察（只读上下文，不消耗渲染预算）
            session._make_observation(image=None, kind="initial", camera=task.input.camera, lighting=task.input.lighting, rendered=False)
        observation = ObservationPayload(
            step=0,
            kind="task",
            content=views.to_dict(),
            images=list(getattr(task.input, "images", []) or []),
            state_version=session.asset.version,
        )
        final: Any = None
        for round_idx in range(max_rounds):
            response = AgentResponse.coerce(agent.run(observation))
            session.stats.tokens_in += int(response.tokens_in or 0)
            session.stats.tokens_out += int(response.tokens_out or 0)
            session.stats.cost += float(response.cost or 0.0)
            if response.done:
                final = response.final
                break
            if not response.tool_calls:
                if model_based:
                    final = response.final
                    break
                raise ToolError("agent produced neither tool calls nor a final answer")
            last_result = None
            for call in response.tool_calls:
                last_result = session.call(call.tool, call.arguments, observer=getattr(agent, "name", "agent"))
            observation = ObservationPayload(
                step=round_idx + 1,
                kind="tool_result",
                content=last_result.data if last_result is not None else None,
                tool_result=last_result,
                state_version=session.asset.version,
            )
            if session.last_observation is not None and session.last_observation.image is not None:
                observation.images = [session.last_observation.image]
        else:
            if final is None:
                final = agent.finalize() if hasattr(agent, "finalize") else None
        if final is None and hasattr(agent, "finalize"):
            try:
                final = agent.finalize()
            except Exception:
                final = None
        return final

    # ---- 评测 -----------------------------------------------------------
    def _evaluate(self, task: BenchmarkTask, record: Any, asset: GaussianAsset) -> EvaluationResult:
        from ..evaluators import build_evaluator  # 延迟导入，避免 core <-> evaluators 循环

        evaluator = build_evaluator(task.evaluation.evaluator, task.evaluation.options)
        try:
            return evaluator(task, record, asset=asset)
        except Exception as exc:
            log.error("%s: evaluator %s failed: %s", task.task_id, task.evaluation.evaluator, exc)
            return EvaluationResult.skipped(task.task_id, task.evaluation.evaluator, f"{type(exc).__name__}: {exc}")


def _result_from_dict(data: dict[str, Any]) -> EvaluationResult:
    return EvaluationResult(
        task_id=data["task_id"],
        evaluator=data["evaluator"],
        metrics=data.get("metrics") or {},
        primary_metric=data.get("primary_metric", "score"),
        score=float(data.get("score", float("nan"))),
        passed=bool(data.get("passed", False)),
        details=data.get("details") or {},
        skipped_reason=data.get("skipped_reason"),
    )


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    try:
        import json

        from ..utils import json_default

        return json.loads(json.dumps(value, default=json_default))
    except Exception:
        return str(value)


def build_runner_from_config(
    config_path: str | Path,
    agent_factory: Callable[[], Any] | None = None,
    *,
    root: str | Path = ".",
) -> BenchmarkRunner:
    """从 ``configs/benchmark/*.yaml`` 构造 Runner。"""
    import yaml

    with open(config_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = RunConfig.from_dict(raw.get("run", raw))
    if raw.get("tasks"):
        cfg.extra.setdefault("task_file", raw["tasks"])
    if agent_factory is None:
        from ..agents.registry import build_agent

        agent_cfg = raw.get("agent") or {}
        factory = lambda: build_agent(agent_cfg)  # noqa: E731
    else:
        factory = agent_factory
    return BenchmarkRunner(factory, cfg)
