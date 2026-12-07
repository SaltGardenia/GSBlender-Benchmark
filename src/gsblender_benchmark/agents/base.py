"""统一 Agent 接口（开发清单 §1.3）。

::

    class BenchmarkAgent:
        def initialize(self, task, tools): ...
        def run(self, observation) -> AgentResponse | dict | str | None: ...
        def finalize(self) -> Any: ...

* ``initialize`` 拿到 :class:`AgentTaskView`（无 GT）和工具清单；
* ``run`` 每次拿到 :class:`ObservationPayload`（首次是静态输入，之后是工具返回）；
* ``finalize`` 返回最终答案（统一格式见 :class:`AgentResponse`）。

工具只能通过 :class:`AgentToolProxy` 调用，因此权限、预算、只读约束对所有
Agent 一视同仁——这也是「所有 Baseline 遵守相同操作权限」的实现方式。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..core.session import AgentSession, ToolResult, ToolSpec
from ..core.task import AgentTaskView

__all__ = [
    "BenchmarkAgent",
    "AgentResponse",
    "ToolCall",
    "ObservationPayload",
    "AgentToolProxy",
    "AgentRunError",
    "AgentCapabilities",
    "tool_source_of",
    "toolset_from_source",
]


class AgentRunError(RuntimeError):
    """Agent 自身异常（区别于工具失败）。"""


@dataclass
class AgentCapabilities:
    """声明 Agent 的能力，Runner 用来决定给哪些任务/工具集。

    * ``model_based``：属于 Model Evaluation（直接回答），不调用工具；
    * ``multimodal``：能消费渲染图像；
    * ``supports_mcp`` / ``supports_sdk``：适配器类型，仅用于报告。
    """

    model_based: bool = False
    multimodal: bool = False
    supports_mcp: bool = False
    supports_sdk: bool = False
    max_rounds: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_based": self.model_based,
            "multimodal": self.multimodal,
            "supports_mcp": self.supports_mcp,
            "supports_sdk": self.supports_sdk,
            "max_rounds": self.max_rounds,
        }


@dataclass
class ToolCall:
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationPayload:
    """Agent 在每一步看到的内容。"""

    step: int
    kind: str
    content: Any
    images: list[Any] = field(default_factory=list)
    tool_result: ToolResult | None = None
    state_version: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "content": self.content,
            "num_images": len(self.images),
            "tool_result": self.tool_result.to_dict() if self.tool_result else None,
            "state_version": self.state_version,
            "error": self.error,
        }


@dataclass
class AgentResponse:
    """Agent 的一步输出：要么继续调工具，要么给出最终答案。"""

    tool_calls: list[ToolCall] = field(default_factory=list)
    final: Any = None
    done: bool = False
    thinking: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    stops_reason: str | None = None

    @classmethod
    def answer(cls, payload: Any, **kwargs: Any) -> AgentResponse:
        return cls(final=payload, done=True, **kwargs)

    @classmethod
    def act(cls, calls: list[ToolCall] | list[dict[str, Any]], **kwargs: Any) -> AgentResponse:
        normalized = [c if isinstance(c, ToolCall) else ToolCall(tool=c.get("tool") or c.get("name", ""), arguments=c.get("arguments") or {}) for c in calls]
        return cls(tool_calls=normalized, **kwargs)

    @classmethod
    def coerce(cls, value: Any) -> AgentResponse:
        if isinstance(value, AgentResponse):
            return value
        return cls(final=value, done=True)


@runtime_checkable
class BenchmarkAgent(Protocol):
    name: str
    capabilities: AgentCapabilities

    def initialize(self, task: AgentTaskView, tools: list[dict[str, Any]]) -> None: ...

    def run(self, observation: ObservationPayload) -> Any: ...

    def finalize(self) -> Any: ...


def tool_source_of(agent: Any) -> Any:
    """取出 Agent 声明的工具源（可选协议成员 ``tool_source``）。

    内置工具由 Benchmark 提供时 Agent 不需要声明；接入外部编排工具（GSBlender）
    时，Agent 声明一个工具源对象即可，Runner / 重放 / 评测都按同一个来源构建工具集：

    * 工具源对象，需提供 ``build_toolset(names=None) -> dict[str, ToolSpec]``，
      例如 :class:`~gsblender_benchmark.agents.gsblender_tools.GSBlenderToolSource`；
    * 工厂函数 / 可调用对象，返回上述工具源。

    找不到时返回 ``None``，Runner 回落到内置 ``TOOL_REGISTRY``。
    裸 dict 不算工具源：它没有名字解析与权限标注，误当工具集用会静默丢失约束。
    """
    source = getattr(agent, "tool_source", None)
    if source is None:
        source = getattr(agent, "toolset", None)
    if source is None:
        return None
    if callable(source) and not hasattr(source, "build_toolset"):
        try:
            source = source()
        except TypeError:  # 需要参数的工厂不是工具源
            return None
    if hasattr(source, "build_toolset") or hasattr(source, "tools_for"):
        return source
    return None


def toolset_from_source(source: Any, names: list[str] | None = None) -> dict[str, ToolSpec] | None:
    """按工具源构建工具集；``names`` 为空表示该工具源的全部工具。无法构建时返回 ``None``。"""
    if source is None:
        return None
    for method in ("build_toolset", "tools_for"):
        fn = getattr(source, method, None)
        if callable(fn):
            return dict(fn(names) or {})
    return None


class AgentToolProxy:
    """Agent 侧的工具调用入口：所有调用都经过 :class:`AgentSession`。"""

    def __init__(self, session: AgentSession) -> None:
        self._session = session

    @property
    def specs(self) -> list[dict[str, Any]]:
        return self._session.tool_specs()

    def call(self, tool: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        started = time.time()
        result = self._session.call(tool, arguments or {})
        result.latency_s = time.time() - started if not result.latency_s else result.latency_s
        return result

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def _call(**kwargs: Any) -> ToolResult:
            return self.call(name, kwargs)

        return _call


class SimpleAgent:
    """实现 :class:`BenchmarkAgent` 的便捷基类（子类只需覆盖 ``act``）。"""

    name: str = "simple"
    capabilities = AgentCapabilities()

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.task: AgentTaskView | None = None
        self.tools: AgentToolProxy | None = None
        self.history: list[ObservationPayload] = []

    def initialize(self, task: AgentTaskView, tools: list[dict[str, Any]]) -> None:
        self.task = task
        self.tool_specs = tools

    def attach_tools(self, proxy: AgentToolProxy) -> None:
        self.tools = proxy

    def run(self, observation: ObservationPayload) -> Any:
        self.history.append(observation)
        return self.act(observation)

    def act(self, observation: ObservationPayload) -> Any:  # pragma: no cover - 抽象
        raise NotImplementedError

    def finalize(self) -> Any:
        return None
