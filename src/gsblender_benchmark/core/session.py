"""任务执行会话：统一 Agent 可用的工具、预算控制、日志与轨迹记录。

Agent 与工具系统之间唯一的接触面就是 :class:`AgentSession`：

* 工具通过 :meth:`AgentSession.call` 调用，调用前做权限、预算、只读检查，
  调用后记录耗时、参数、结果、状态版本，并按需落盘 artifact；
* 资产通过 :meth:`AgentSession.observe` 以只读视图暴露（GT 被屏蔽）；
* 渲染通过 :meth:`AgentSession.render` 产生 :class:`Observation`，
  读图操作会消耗观察预算（Autonomous 类的 View Efficiency 依赖这一点）。

Evaluator 拿到的是会话结束后的 :class:`SessionRecord`，其中包含完整的工具调用、
观察序列、渲染参数与最终资产快照，但 GT 只来自任务本身。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import ensure_dir, sha256_json, write_json_atomic
from .deliverables import DeliverableRegistry
from .gaussian import AssetView, GaussianAsset
from .stages import clean_stage_argument, normalize_stage, stage_map_for, tool_accepts_stage

__all__ = [
    "ToolError",
    "EmptySelectionError",
    "PermissionDeniedError",
    "BudgetExceededError",
    "ToolContext",
    "ToolSpec",
    "ToolResult",
    "Observation",
    "ToolCallRecord",
    "SessionStats",
    "SessionRecord",
    "AgentSession",
    "GUARDED_OBSERVATION_KEYS",
]

#: 需要「消耗一次观察」的输入键。任何一个出现都视为 Agent 又看了一次。
GUARDED_OBSERVATION_KEYS = frozenset({"image", "images", "render", "renders", "camera", "lighting", "hdri"})


class ToolError(RuntimeError):
    """工具内部失败（参数非法、资产状态不支持等）。"""


class EmptySelectionError(ToolError):
    """选区为空（``use_current_selection`` 或 ``indices`` 解析后没有任何 Gaussian）。"""


class PermissionDeniedError(ToolError):
    """工具不在允许清单内、任务只读、或触及 GT。"""


class BudgetExceededError(ToolError):
    """工具调用次数、观察次数、耗时或成本超出约束。"""


@dataclass
class ToolSpec:
    """工具规格。

    写权限标注分成两个正交维度，供外部编排工具（GSBlender / MCP）对齐：

    * ``mutating``：会不会改写资产 / 会话状态——只读任务据此拒绝；
    * ``reversible``：写操作能否撤销（回滚 / checkpoint / 版本恢复）。只对
      ``mutating`` 工具有意义；``mutating=True, reversible=False`` 即「破坏性写」，
      例如删除高斯点、丢弃扫描伪影这类不可逆的清理。
    * ``stage``：工具默认属于哪个生产阶段（可选）；解析规则见
      :mod:`..evaluators.workflow_stages`。语义随调用变化的工具（``diagnose_scene``、
      ``render_rgb``）更适合在调用参数里用 ``stage="..."`` 显式声明。
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[ToolContext, dict[str, Any]], Any]
    category: str = "general"
    mutating: bool = False
    cost: float = 0.0
    observed: bool = False
    requires_write: bool = False
    reversible: bool = True
    stage: str | None = None
    #: 工具对资产/会话的影响类别：``read | asset | session | external``。
    #: 只有 ``asset`` 才算「资产被编辑」的证据；相机/灯光/checkpoint/导出不能拿它冒充。
    effect: str = "read"
    #: 调用前置条件（能力名或工具名）；由 contract 提供，Benchmark 只检查/提示，不自动执行。
    preconditions: tuple[str, ...] = ()
    #: 审批前置：``none | request_action_approval``。
    approval: str = "none"
    #: 枚举参数的合法值（相机、preset、区域名等）。
    enums: dict[str, list[Any]] = field(default_factory=dict)
    #: contract 来源：``contract | snapshot | signature_fallback | unknown``。
    contract_source: str = "unknown"

    @property
    def read_only(self) -> bool:
        """不需要写权限的工具（``mutating=False`` 且 ``requires_write=False``）。"""
        return not (self.mutating or self.requires_write)

    @property
    def destructive(self) -> bool:
        """写操作且无法撤销。"""
        return self.mutating and not self.reversible

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "category": self.category,
            "mutating": self.mutating,
            "reversible": self.reversible,
            "read_only": self.read_only,
            "effect": self.effect,
            "preconditions": list(self.preconditions),
            "approval": self.approval,
            "enums": dict(self.enums),
            "contract_source": self.contract_source,
        }


@dataclass
class ToolContext:
    """传给工具处理函数的运行时上下文。"""

    asset: GaussianAsset
    session: AgentSession
    selection: np.ndarray | None = None
    last_observation: Observation | None = None

    @property
    def view(self) -> AssetView:
        return self.asset.view()

    def ensure_selection(self, args: dict[str, Any], key: str = "indices") -> np.ndarray:
        if args.get("use_current_selection"):
            if self.selection is None:
                raise ToolError("use_current_selection=true but nothing is currently selected")
            return self.selection
        if key not in args or args[key] is None:
            raise ToolError(f"missing '{key}' (or set use_current_selection=true)")
        indices = np.asarray(args[key], dtype=np.int64).reshape(-1)
        _validate_indices(indices, self.asset.count)
        return indices

    def ensure_mask(self, args: dict[str, Any]) -> np.ndarray:
        indices = self.ensure_selection(args)
        mask = np.zeros(self.asset.count, dtype=bool)
        mask[indices] = True
        return mask

    def set_selection(self, indices: np.ndarray | None) -> None:
        self.selection = None if indices is None else np.asarray(indices, dtype=np.int64)


def _validate_indices(indices: np.ndarray, n: int) -> None:
    if indices.size and (indices.min() < 0 or indices.max() >= n):
        raise ToolError(
            f"gaussian indices out of range: got [{int(indices.min())}, {int(indices.max())}], asset has {n}"
        )


@dataclass
class ToolResult:
    """工具调用结果（统一协议）。"""

    ok: bool
    data: Any = None
    error: str | None = None
    error_type: str | None = None
    version: int | None = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "error_type": self.error_type,
            "state_version": self.version,
            "artifacts": list(self.artifacts),
            "latency_s": round(self.latency_s, 6),
            "warnings": list(self.warnings),
        }


@dataclass
class Observation:
    """一次观察：渲染图像 + 相机 + 光照 + 渲染参数。"""

    observation_id: int
    kind: str = "render"
    image: Any = None
    camera: dict[str, Any] = field(default_factory=dict)
    lighting: dict[str, Any] = field(default_factory=dict)
    render_settings: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    state_version: int = 0
    timestamp: float = 0.0
    rendered: bool = True
    tool: str | None = None
    artifact: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "observation_id": self.observation_id,
            "kind": self.kind,
            "camera": dict(self.camera),
            "lighting": dict(self.lighting),
            "render_settings": dict(self.render_settings),
            "state_version": self.state_version,
            "timestamp": self.timestamp,
            "rendered": self.rendered,
            "tool": self.tool,
        }
        if self.artifact:
            out["artifact"] = dict(self.artifact)
        out.update(self.extra)
        return out


@dataclass
class ToolCallRecord:
    step: int
    tool: str
    arguments: dict[str, Any]
    result: ToolResult
    blocked: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0
    #: 本次调用显式声明的生产阶段（参数里的 ``stage``，归一化后）；未声明为 ``None``。
    stage: str | None = None

    @property
    def ok(self) -> bool:
        return self.result.ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tool": self.tool,
            "arguments": self.arguments,
            "blocked": self.blocked,
            "ok": self.result.ok,
            "error_type": self.result.error_type,
            "error": self.result.error,
            "state_version": self.result.version,
            "latency_s": round(self.result.latency_s, 6),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stage": self.stage,
        }


@dataclass
class SessionStats:
    tool_calls: int = 0
    observation_calls: int = 0
    blocked_calls: int = 0
    failed_calls: int = 0
    mutating_calls: int = 0
    cost: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_calls": self.tool_calls,
            "observation_calls": self.observation_calls,
            "blocked_calls": self.blocked_calls,
            "failed_calls": self.failed_calls,
            "mutating_calls": self.mutating_calls,
            "cost": round(self.cost, 6),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "wall_time_s": round(self.wall_time_s, 6),
        }


@dataclass
class SessionRecord:
    """一次任务执行的完整记录，Evaluator 的输入。"""

    task_id: str
    final_output: Any
    initial_snapshot: dict[str, np.ndarray]
    final_snapshot: dict[str, np.ndarray]
    calls: list[ToolCallRecord] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    renders: list[dict[str, Any]] = field(default_factory=list)
    selections: list[np.ndarray | None] = field(default_factory=list)
    stats: SessionStats = field(default_factory=SessionStats)
    failure: dict[str, Any] | None = None
    recovered_failures: int = 0
    recoverable_failures: int = 0
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    agent: dict[str, Any] = field(default_factory=dict)
    task_fingerprint: str = ""
    #: 工具规格自报的阶段（``ToolSpec.stage``）；评测器与任务登记合并使用。
    tool_stage_map: dict[str, str] = field(default_factory=dict)
    #: 任务在 ``input.stages`` 里登记的工具 → 阶段映射。
    task_stage_map: dict[str, str] = field(default_factory=dict)
    #: Agent 通过 ``publish_deliverable`` 登记的交付物（协议的唯一交付入口）。
    deliverables: list[dict[str, Any]] = field(default_factory=list)
    #: 运行来源：in_process / harness / other。
    run_source: str = "in_process"
    #: 证据等级：E0–E3（见 ingest.external_run）。
    evidence_level: str = "E3"
    task_version: str = ""
    toolset_profile: str = ""
    contract_hash: str = ""
    #: 证据来源：asset / gt / deliverables / trace。
    provenance: dict[str, str] = field(default_factory=dict)
    #: 非致命问题（缺 stage、legacy 交付、自动 report 等）。
    warnings: list[str] = field(default_factory=list)

    # ---- 便捷访问 -------------------------------------------------------
    def successful_calls(self) -> list[ToolCallRecord]:
        return [c for c in self.calls if c.ok and not c.blocked]

    def tool_sequences(self) -> list[str]:
        return [c.tool for c in self.calls]

    def mutation_calls(self) -> list[ToolCallRecord]:
        return [c for c in self.calls if c.tool in MUTATING_TOOL_NAMES and c.ok]

    def observations_by_camera(self) -> list[dict[str, Any]]:
        return [obs.to_dict() for obs in self.observations]

    def final_image(self) -> Any:
        for obs in reversed(self.observations):
            if obs.kind == "render" and obs.image is not None:
                return obs.image
        return None

    def images(self) -> list[Any]:
        return [obs.image for obs in self.observations if obs.image is not None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "final_output": self.final_output,
            "stats": self.stats.to_dict(),
            "calls": [c.to_dict() for c in self.calls],
            "observations": [o.to_dict() for o in self.observations],
            "renders": list(self.renders),
            "failure": self.failure,
            "recovered_failures": self.recovered_failures,
            "recoverable_failures": self.recoverable_failures,
            "agent": dict(self.agent),
            "task_fingerprint": self.task_fingerprint,
            "tool_stage_map": dict(self.tool_stage_map),
            "task_stage_map": dict(self.task_stage_map),
            "deliverables": [dict(d) for d in self.deliverables],
            "run_source": self.run_source,
            "evidence_level": self.evidence_level,
            "task_version": self.task_version,
            "toolset_profile": self.toolset_profile,
            "contract_hash": self.contract_hash,
            "provenance": dict(self.provenance),
            "warnings": list(self.warnings),
        }


#: 会产生写操作的默认工具名集合（工具注册时也会按 ``mutating`` 标记补充）。
#: 外部工具（GSBlender 等）不看这张表，由 :class:`ToolSpec` 的 ``mutating`` 标注决定。
MUTATING_TOOL_NAMES = frozenset(
    {
        "set_material",
        "set_material_by_region",
        "translate_gaussians",
        "rotate_gaussians",
        "scale_gaussians",
        "delete_gaussians",
        "duplicate_gaussians",
        "commit_edit",
        "rollback",
        "restore_material",
    }
)

#: 不可撤销的默认写工具（``mutating=True, reversible=False``）。
DESTRUCTIVE_TOOL_NAMES = frozenset({"delete_gaussians"})


def tool_spec_from_mapping(name: str, entry: dict[str, Any], handler: Callable[[ToolContext, dict[str, Any]], Any]) -> ToolSpec:
    """把外部注册表的一条记录转成 :class:`ToolSpec`。

    这是「两套工具注册表」之间的唯一转换约定，接入 GSBlender、MCP 或任何自有注册表
    都走这里，字段名与 GSBlender ``TOOL_SPECS`` 保持一致：

    * ``description`` / ``text`` / ``summary``：工具说明；
    * ``parameters`` / ``input_schema`` / ``inputSchema`` / ``schema``：JSON schema，
      缺失时按 ``{}``（无参数）处理；
    * ``mutates`` / ``mutating`` / ``writes`` / ``read_only``：是否写；
    * ``reversible`` / ``undoable`` / ``destructive``：能否撤销；
    * ``stage`` / ``phase``：默认生产阶段（可选）；
    * ``observed`` / ``category`` / ``cost``：观察预算与成本。

    写权限缺省按「读」处理：外部工具没声明 ``mutates`` 时不会被当成写工具，
    因此只读任务里它可以被调用——这是对齐时最安全的方向（漏标只影响权限，
    不会让只读任务误拒只读工具）。
    """
    entry = dict(entry or {})
    mutating = _first_bool(entry, "mutates", "mutating", "writes")
    if "read_only" in entry or "readonly" in entry:
        mutating = not _first_bool(entry, "read_only", "readonly")
    reversible = _first_bool(entry, "reversible", "undoable", default=None)
    if reversible is None:
        destructive = _first_bool(entry, "destructive", default=None)
        reversible = not destructive if destructive is not None else not (mutating and name in DESTRUCTIVE_TOOL_NAMES)
    parameters = entry.get("parameters") or entry.get("input_schema") or entry.get("inputSchema") or entry.get("schema") or {}
    description = str(entry.get("description") or entry.get("text") or entry.get("summary") or name)
    return ToolSpec(
        name=name,
        description=description,
        parameters=dict(parameters),
        handler=handler,
        category=str(entry.get("category") or entry.get("group") or "general"),
        mutating=mutating,
        observed=_first_bool(entry, "observed", default=None) is True,
        cost=float(entry.get("cost") or 0.0),
        requires_write=mutating,
        reversible=bool(reversible),
        stage=entry.get("stage") or entry.get("phase"),
        effect=str(entry.get("effect") or ("asset" if mutating else "read")),
        preconditions=tuple(str(v) for v in (entry.get("preconditions") or ())),
        approval=str(entry.get("approval") or "none"),
        enums={str(k): list(v) for k, v in dict(entry.get("enums") or {}).items() if isinstance(v, (list, tuple))},
        contract_source=str(entry.get("contract_source") or "unknown"),
    )


def _first_bool(entry: dict[str, Any], *keys: str, default: bool | None = False) -> bool | None:
    for key in keys:
        if key in entry and entry[key] is not None:
            return bool(entry[key])
    return default


class AgentSession:
    """一次任务运行的工具会话。"""

    def __init__(
        self,
        *,
        task_id: str,
        asset: GaussianAsset,
        tools: dict[str, ToolSpec] | None = None,
        constraints: Any = None,
        artifact_dir: str | Path | None = None,
        renderer: Callable[..., dict[str, Any]] | None = None,
        mask_projector: Callable[[dict[str, Any]], Any] | None = None,
        deadline: float | None = None,
        max_tool_calls: int | None = None,
        max_observations: int | None = None,
        max_cost: float | None = None,
        recorder: Any = None,
        asset_hash: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.asset = asset
        #: 会话开始时资产内容的不可变摘要；重放时校验「初始资产一致性」。
        self.asset_hash = asset_hash
        self.tools = dict(tools or {})
        self.constraints = constraints
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.renderer = renderer
        #: 2D 掩码投影后端，供 ``select_by_mask`` 使用。为 ``None`` 时该工具会明确报错
        #: （此前没有任何赋值入口，导致这个工具永远是死的）。
        self.mask_projector = mask_projector
        self.deadline = deadline
        self.max_tool_calls = max_tool_calls if max_tool_calls is not None else getattr(constraints, "max_tool_calls", None)
        self.max_observations = max_observations
        self.max_cost = max_cost if max_cost is not None else getattr(constraints, "max_cost", None)
        self.recorder = recorder

        self.stats = SessionStats()
        self.calls: list[ToolCallRecord] = []
        self.observations: list[Observation] = []
        self.renders: list[dict[str, Any]] = []
        self.selections: list[np.ndarray | None] = []
        self.artifacts: list[dict[str, Any]] = []
        self.initial_snapshot = asset.snapshot()
        self.initial_version = asset.version
        self.started_at = time.time()
        self.selection: np.ndarray | None = None
        self.last_observation: Observation | None = None
        self._obs_counter = 0
        self._closed = False
        self.agent_info: dict[str, Any] = {}
        self._version_at_call_start = asset.version
        #: Agent 通过 ``publish_deliverable`` 登记的交付物（见 :mod:`.deliverables`）。
        self.deliverables = DeliverableRegistry()
        #: 当前正在执行的工具调用名（供渲染工具标记 Observation，避免轨迹重复记事件）
        self.active_tool: str | None = None
        if artifact_dir is not None:
            ensure_dir(artifact_dir)

    # ---- 工具可见性 -----------------------------------------------------
    def tool_specs(self) -> list[dict[str, Any]]:
        allowed = []
        for name, spec in self.tools.items():
            if self.constraints is not None and not self.constraints.tool_allowed(name):
                continue
            allowed.append(spec.schema())
        return sorted(allowed, key=lambda s: s["name"])

    def tool_stage_map(self) -> dict[str, str]:
        """工具规格自报的阶段（``ToolSpec.stage``），交给评测器与任务登记合并。"""
        return {
            name: spec.stage
            for name, spec in self.tools.items()
            if spec.stage and normalize_stage(spec.stage)
        }

    @property
    def read_only(self) -> bool:
        return bool(getattr(self.constraints, "read_only", False))

    def _check_deadline(self) -> None:
        if self.deadline is not None and time.time() > self.deadline:
            raise BudgetExceededError("task deadline exceeded")

    def _check_permission(self, name: str, spec: ToolSpec) -> None:
        allowed = self.constraints.tool_allowed(name) if self.constraints is not None else True
        if not allowed:
            raise PermissionDeniedError(f"tool '{name}' is not allowed for this task")
        if self.read_only and not spec.read_only:
            raise PermissionDeniedError(f"tool '{name}' is mutating but the task is read-only")

    def _check_budget(self) -> None:
        if self.max_tool_calls is not None and self.stats.tool_calls >= self.max_tool_calls:
            raise BudgetExceededError(f"tool call budget exhausted ({self.max_tool_calls})")
        if self.max_cost is not None and self.stats.cost >= self.max_cost:
            raise BudgetExceededError(f"cost budget exhausted ({self.max_cost})")

    def _check_observation_budget(self) -> None:
        if self.max_observations is not None and self.stats.observation_calls >= self.max_observations:
            raise BudgetExceededError(f"observation budget exhausted ({self.max_observations})")

    # ---- 调用 -----------------------------------------------------------
    def call(self, tool: str, arguments: dict[str, Any] | None = None, observer: str = "agent", **kwargs: Any) -> ToolResult:
        arguments = dict(arguments or {})
        step = self.stats.tool_calls + 1
        started = time.time()
        result = ToolResult(ok=False)
        blocked = False
        observation_delta = 0
        declared_stage: str | None = None
        self._version_at_call_start = self.asset.version
        try:
            spec = self.tools.get(tool)
            if spec is None:
                raise ToolError(f"unknown tool '{tool}'")
            # 阶段声明：``arguments["stage"]`` 让 Agent / 编排工具自己说明这一步属于哪个生产阶段。
            # 工具 schema 自己声明了 stage 参数时保留，交给工具处理。
            if not tool_accepts_stage(spec):
                arguments, declared_stage = clean_stage_argument(arguments)
            self._check_deadline()
            self._check_permission(tool, spec)
            self._check_budget()
            observed = kwargs.pop("observed", None)
            if observed is None:
                observed = spec.observed
            if observed and not spec.observed:
                observed = bool(GUARDED_OBSERVATION_KEYS & set(arguments))
            if observed:
                self._check_observation_budget()
                observation_delta = 1
            ctx = ToolContext(asset=self.asset, session=self, selection=self.selection, last_observation=self.last_observation)
            self.active_tool = tool
            try:
                outcome = spec.handler(ctx, arguments)
            except (ToolError, PermissionDeniedError, BudgetExceededError):
                raise
            except Exception as exc:  # 工具内部异常统一转成失败结果，隔离到单次调用
                raise ToolError(f"{type(exc).__name__}: {exc}") from exc
            finally:
                self.active_tool = None
            result = self._normalize_outcome(outcome, spec)
            self.selection = ctx.selection
            self.last_observation = ctx.last_observation
        except PermissionDeniedError as exc:
            blocked = True
            result = ToolResult(ok=False, error=str(exc), error_type="PermissionDenied")
        except BudgetExceededError as exc:
            blocked = True
            result = ToolResult(ok=False, error=str(exc), error_type="BudgetExceeded")
        except ToolError as exc:
            result = ToolResult(ok=False, error=str(exc), error_type=type(exc).__name__)
        result.latency_s = time.time() - started
        result.version = self.asset.version

        finished = time.time()
        self.stats.tool_calls += 1
        if blocked:
            self.stats.blocked_calls += 1
        elif not result.ok:
            self.stats.failed_calls += 1
        elif spec is not None and spec.mutating:
            self.stats.mutating_calls += 1
        self.stats.observation_calls += observation_delta
        if spec is not None:
            self.stats.cost += spec.cost

        record = ToolCallRecord(
            step=step,
            tool=tool,
            arguments=arguments,
            result=result,
            blocked=blocked,
            started_at=started,
            finished_at=finished,
            stage=declared_stage,
        )
        self.calls.append(record)
        # 只在调用出错时记录 error 事件；渲染/观察由 recorder 自己合并成一条 observation，
        # 避免时间线里出现重复步骤（重放时无法逐条对齐）。
        if self.recorder is not None:
            self.recorder.record_tool_call(record, asset=self.asset)
        return result

    def _normalize_outcome(self, outcome: Any, spec: ToolSpec) -> ToolResult:
        if isinstance(outcome, ToolResult):
            result = outcome
        else:
            result = ToolResult(ok=True, data=outcome)
        # 工具若改了资产状态却没提交版本，这里自动补一次提交，保证 state_version 单调前进。
        if spec.mutating and result.ok and self.asset.version == self._version_at_call_start:
            self.asset.commit(reason=f"tool:{spec.name}", tool=spec.name)
            result.version = self.asset.version
        if artifacts := result.artifacts:
            self.artifacts.extend(artifacts)
        return result

    # ---- 观察 -----------------------------------------------------------
    def observe(self, *args: Any, **kwargs: Any) -> Observation:
        """调用渲染工具并返回 Observation（同时计入观察预算）。"""
        image = kwargs.pop("image", None)
        if image is not None or "camera" in kwargs or "lighting" in kwargs:
            spec_name = "render_view" if self.renderer is not None else "observe"
        else:
            spec_name = "observe"
        if spec_name in self.tools:
            result = self.call(spec_name, kwargs, observed=True)
            if not result.ok:
                raise ToolError(result.error or "observation failed")
            return self.last_observation  # type: ignore[return-value]
        # 没有渲染工具时退化为直接构造 Observation（离线评测 / 单元测试）
        self._check_observation_budget()
        self.stats.observation_calls += 1
        self.stats.tool_calls += 1
        return self._make_observation(image=image or kwargs.get("image"), **kwargs)

    def render(self, camera: dict[str, Any] | None = None, lighting: dict[str, Any] | None = None, **kwargs: Any) -> Observation:
        """请求一次渲染。没有渲染器时返回占位 Observation（rendered=False）。"""
        if self.renderer is not None:
            self._check_observation_budget()
            self.stats.observation_calls += 1
            self.stats.tool_calls += 1
            settings = dict(kwargs.get("render_settings") or {})
            camera = dict(camera or {})
            lighting = dict(lighting or {})
            started = time.time()
            try:
                payload = self.renderer(asset=self.asset.view(writable=False), camera=camera, lighting=lighting, settings=settings)
            except Exception as exc:
                result = ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}", error_type="RenderError")
                self.stats.failed_calls += 1
                self.calls.append(
                    ToolCallRecord(
                        step=self.stats.tool_calls,
                        tool="render_view",
                        arguments={"camera": camera, "lighting": lighting},
                        result=result,
                        started_at=started,
                        finished_at=time.time(),
                    )
                )
                raise ToolError(result.error) from exc
            render_record = {
                "step": self.stats.tool_calls,
                "camera": camera,
                "lighting": lighting,
                "settings": settings,
                "state_version": self.asset.version,
                "latency_s": round(time.time() - started, 6),
            }
            render_record["tool"] = kwargs.get("tool")
            self.renders.append(render_record)
            return self._make_observation(
                image=payload.get("image"),
                kind=payload.get("kind", "render"),
                camera={**camera, **payload.get("camera", {})},
                lighting={**lighting, **payload.get("lighting", {})},
                render_settings={**settings, **payload.get("render_settings", {})},
                extra={k: v for k, v in payload.items() if k not in {"image", "camera", "lighting", "render_settings", "kind"}},
                rendered=True,
                tool=kwargs.get("tool") or self.active_tool,
            )
        self._check_observation_budget()
        self.stats.observation_calls += 1
        self.stats.tool_calls += 1
        self.renders.append(
            {
                "tool": kwargs.get("tool"),
                "step": self.stats.tool_calls,
                "camera": dict(camera or {}),
                "lighting": dict(lighting or {}),
                "settings": dict(kwargs.get("render_settings") or {}),
                "state_version": self.asset.version,
                "skipped": True,
            }
        )
        return self._make_observation(image=None, camera=camera or {}, lighting=lighting or {}, rendered=False, tool=kwargs.get("tool"))

    def _make_observation(
        self,
        *,
        image: Any = None,
        kind: str = "render",
        camera: dict[str, Any] | None = None,
        lighting: dict[str, Any] | None = None,
        render_settings: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        rendered: bool = True,
        tool: str | None = None,
    ) -> Observation:
        self._obs_counter += 1
        if self.recorder is not None and hasattr(self.recorder, "next_observation_step"):
            self.recorder.next_observation_step()
        artifact = None
        if self.artifact_dir is not None and image is not None:
            artifact = self._save_artifact(f"observation_{self._obs_counter:04d}.npy", np.asarray(image))
        obs = Observation(
            observation_id=self._obs_counter,
            kind=kind,
            image=image,
            camera=dict(camera or {}),
            lighting=dict(lighting or {}),
            render_settings=dict(render_settings or {}),
            extra=dict(extra or {}),
            state_version=self.asset.version,
            timestamp=time.time() - self.started_at,
            rendered=rendered,
            tool=tool,
            artifact=artifact,
        )
        self.observations.append(obs)
        if self.recorder is not None:
            self.recorder.record_observation(obs)
        return obs

    def _save_artifact(self, name: str, array: np.ndarray) -> dict[str, Any]:
        assert self.artifact_dir is not None
        path = self.artifact_dir / name
        np.save(path, array)
        record = {"path": str(path), "name": name, "kind": "array", "shape": list(array.shape), "dtype": str(array.dtype),
                  "sha256": sha256_json({"shape": list(array.shape), "sum": float(np.asarray(array, dtype=np.float64).sum())})}
        self.artifacts.append(record)
        return record

    # ---- 会话生命周期 ---------------------------------------------------
    def select(self, indices: np.ndarray | None) -> None:
        self.selection = None if indices is None else np.asarray(indices, dtype=np.int64)
        self.selections.append(self.selection)

    def finish(self, final_output: Any = None, failure: dict[str, Any] | None = None, *, task: Any = None) -> SessionRecord:
        self._closed = True
        self.stats.wall_time_s = time.time() - self.started_at
        declared = getattr(getattr(task, "input", None), "stages", None) if task is not None else None
        tool_stages = self.tool_stage_map()
        record = SessionRecord(
            task_id=self.task_id,
            final_output=final_output,
            initial_snapshot=self.initial_snapshot,
            final_snapshot=self.asset.snapshot(),
            calls=list(self.calls),
            observations=list(self.observations),
            renders=list(self.renders),
            selections=list(self.selections),
            stats=self.stats,
            failure=failure,
            artifacts=list(self.artifacts),
            agent=dict(self.agent_info),
            tool_stage_map=tool_stages,
            task_stage_map=stage_map_for(None, None, overrides=declared),
            deliverables=self.deliverables.to_list(),
        )
        record.recoverable_failures, record.recovered_failures = self._count_recoveries()
        return record

    def _count_recoveries(self) -> tuple[int, int]:
        """统计「可恢复失败」与其中「恢复成功」的数目。

        口径：一次失败的工具/渲染调用，若之后同一工具又成功执行，记为一次恢复成功；
        否则记为一次可恢复但未恢复的失败。参数非法类的失败同样计入——它们
        正是 Recovery Success Rate 想衡量的那类错误。
        """
        pending: dict[str, int] = {}
        recoverable = 0
        recovered = 0
        for call in self.calls:
            if not call.ok and not call.blocked:
                pending[call.tool] = pending.get(call.tool, 0) + 1
                recoverable += 1
            elif call.ok and not call.blocked and pending.get(call.tool):
                recovered += 1
                pending[call.tool] -= 1
        return recoverable, recovered

    def save_artifacts_manifest(self) -> Path | None:
        if self.artifact_dir is None:
            return None
        return write_json_atomic(self.artifact_dir / "artifacts.json", self.artifacts)

    # ---- 通用工具辅助 ---------------------------------------------------
    def make_generic_observe_tool(self) -> ToolSpec:
        def _handler(ctx: ToolContext, args: dict[str, Any]) -> Any:
            obs = self.render(camera=args.get("camera"), lighting=args.get("lighting"))
            ctx.last_observation = obs
            return {
                "observation_id": obs.observation_id,
                "state_version": obs.state_version,
                "camera": obs.camera,
                "lighting": obs.lighting,
                "rendered": obs.rendered,
                "artifact": obs.artifact,
            }

        return ToolSpec(
            name="observe",
            description="Render (or fetch) an observation of the current asset state.",
            parameters={
                "type": "object",
                "properties": {
                    "camera": {"type": "object"},
                    "lighting": {"type": "object"},
                },
            },
            handler=_handler,
            category="observation",
            observed=True,
        )
