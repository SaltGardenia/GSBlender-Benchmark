"""Agent 适配器：把不同形态的 Agent 统一成 :class:`BenchmarkAgent`。

* :class:`PythonAgentAdapter` —— 包装任意带 ``run``/``step``/``act`` 方法的对象或函数；
* :class:`GSBlenderSDKAgent` —— 通过 GSBlender Python SDK 调用工具；
* :class:`MCPAgent` —— 通过 MCP 服务器暴露的工具（``call_tool`` 回调）；
* :class:`VLMAdapter` —— 多模态模型 API 的最薄封装（提示词构造 + 解析由调用方注入）。

所有适配器都复用 :class:`AgentToolProxy`，因此权限与预算控制与 Agent 实现无关。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..core.session import ToolResult
from .base import (
    AgentCapabilities,
    AgentResponse,
    AgentToolProxy,
    BenchmarkAgent,
    ObservationPayload,
    ToolCall,
)

__all__ = [
    "PythonAgentAdapter",
    "FunctionAgentAdapter",
    "GSBlenderSDKAgent",
    "MCPAgent",
    "VLMAdapter",
    "ToolCallingLoopAgent",
    "parse_tool_calls",
]


def parse_tool_calls(value: Any) -> list[ToolCall]:
    """把模型返回的多种「工具调用」表示统一成 :class:`ToolCall` 列表。

    支持：``ToolCall`` / ``{"tool": ..., "arguments": ...}`` / OpenAI 风格
    ``{"name": ..., "arguments": "<json>"}`` / ``[tool_name, {...}]``。
    """
    if value is None:
        return []
    if isinstance(value, ToolCall):
        return [value]
    if isinstance(value, dict):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []
    out: list[ToolCall] = []
    for item in items:
        if isinstance(item, ToolCall):
            out.append(item)
        elif isinstance(item, dict):
            name = item.get("tool") or item.get("name") or item.get("function", {}).get("name")
            args = item.get("arguments", item.get("args", item.get("function", {}).get("arguments", {})))
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except json.JSONDecodeError:
                    args = {}
            if name:
                out.append(ToolCall(tool=str(name), arguments=dict(args or {})))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append(ToolCall(tool=str(item[0]), arguments=dict(item[1] or {})))
    return out


@dataclass
class _AdapterBase:
    name: str = "adapter"
    model: str | None = None
    framework: str | None = "gsblender-benchmark"
    capabilities: AgentCapabilities = field(default_factory=AgentCapabilities)

    def initialize(self, task: Any, tools: list[dict[str, Any]]) -> None:
        self.task_view = task
        self.tool_specs = tools

    def attach_tools(self, proxy: AgentToolProxy) -> None:
        self.tools = proxy

    def finalize(self) -> Any:
        return getattr(self, "_last_final", None)

    @property
    def public_options(self) -> Callable[[], dict[str, Any] | None]:
        return lambda: None

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.model, "framework": self.framework}


class PythonAgentAdapter(_AdapterBase):
    """包装任意 Python Agent。

    ``target`` 可以是：

    * 对象，具备 ``run(observation)`` / ``step(observation)`` / ``act(observation)``；
    * 可调用对象 ``f(observation) -> response``。

    如果对象有 ``initialize``/``finalize`` 也会被转发。
    """

    def __init__(
        self,
        target: Any,
        *,
        name: str | None = None,
        model: str | None = None,
        framework: str | None = None,
        capabilities: AgentCapabilities | None = None,
        tool_source: Any = None,
    ) -> None:
        self.target = target
        self.name = name or getattr(target, "name", type(target).__name__)
        self.model = model or getattr(target, "model", None) or getattr(target, "model_name", None)
        self.framework = framework or getattr(target, "framework", "python")
        self.capabilities = capabilities or getattr(target, "capabilities", AgentCapabilities())
        # 外部编排工具（GSBlender / MCP）的工具源：Runner 按它构建工具集，权限与阶段标注随之生效。
        self.tool_source = tool_source if tool_source is not None else getattr(target, "tool_source", None)
        self._last_final = None

    def initialize(self, task: Any, tools: list[dict[str, Any]]) -> None:
        super().initialize(task, tools)
        init = getattr(self.target, "initialize", None)
        if callable(init):
            init(task, tools)

    def attach_tools(self, proxy: AgentToolProxy) -> None:
        super().attach_tools(proxy)
        for setter in ("attach_tools", "attach_session", "bind"):
            fn = getattr(self.target, setter, None)
            if callable(fn):
                fn(proxy)
                return

    def run(self, observation: ObservationPayload) -> Any:
        for method in ("run", "step", "act", "__call__"):
            fn = getattr(self.target, method, None)
            if callable(fn):
                response = AgentResponse.coerce(fn(observation))
                break
        else:
            raise TypeError(f"target {type(self.target).__name__} has no run/step/act method")
        if response.done:
            self._last_final = response.final
        return response

    def finalize(self) -> Any:
        fn = getattr(self.target, "finalize", None)
        if callable(fn):
            value = fn()
            if value is not None:
                return value
        return self._last_final


class FunctionAgentAdapter(PythonAgentAdapter):
    def __init__(self, fn: Callable[[ObservationPayload], Any], *, name: str = "function-agent", **kwargs: Any) -> None:
        super().__init__(fn, name=name, **kwargs)


class GSBlenderSDKAgent(PythonAgentAdapter):
    """通过 GSBlender Python SDK 执行工具。

    ``sdk_factory`` 返回一个对象，其方法名与工具名一致（如 ``select_by_region_name``、
    ``set_material``）。适配器会把工具代理转交给它，使 Agent 代码可以直接调用 SDK。
    """

    def __init__(self, sdk_factory: Callable[[], Any] | None = None, target: Any = None, **kwargs: Any) -> None:
        # ``sdk_factory`` 每次运行新建 SDK 会话；复用同一个 SDK 实例（如 GSBlender
        # ``workdir`` 长会话）时直接传 ``target=``，避免 Runner 新建工厂把状态丢掉。
        if target is None:
            if sdk_factory is None:
                raise TypeError("GSBlenderSDKAgent requires sdk_factory or target")
            target = sdk_factory()
        kwargs.setdefault("name", getattr(target, "name", None) or "gsblender-sdk")
        super().__init__(target, framework="gsblender-sdk", **kwargs)
        self.capabilities = AgentCapabilities(supports_sdk=True)

    def initialize(self, task: Any, tools: list[dict[str, Any]]) -> None:
        super().initialize(task, tools)
        client = getattr(self.target, "client", self.target)
        if hasattr(client, "set_tool_proxy"):
            client.set_tool_proxy(self.tools)


@dataclass
class MCPAgent(_AdapterBase):
    """MCP Agent：模型侧决策由 ``llm_fn`` 提供，工具调用走 MCP 服务器的 ``call_tool``。

    ``llm_fn(messages, tools) -> {"tool_calls": [...], "content": ...}``
    ``call_tool(name, arguments) -> ToolResult | dict``

    工具执行优先走 MCP 服务器，但若任务约束更严格（例如只读），仍然会被
    :class:`AgentSession` 拦截——保证同一 Agent 在不同任务上遵守相同权限。
    """

    llm_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any] | None = None
    call_tool: Callable[[str, dict[str, Any]], Any] | None = None
    max_rounds: int = 12

    def __post_init__(self) -> None:
        self.name = self.name if self.name != "adapter" else "mcp-agent"
        self.framework = "mcp"
        self.capabilities = AgentCapabilities(supports_mcp=True, multimodal=True, max_rounds=self.max_rounds)
        self._last_final = None
        self._messages: list[dict[str, Any]] = []

    def run(self, observation: ObservationPayload) -> AgentResponse:
        if self.llm_fn is None:
            raise ValueError("MCPAgent requires an llm_fn")
        content = observation.content if observation.kind == "task" else {
            "tool": observation.tool_result.to_dict() if observation.tool_result else None,
        }
        if observation.kind == "task":
            self._messages = [{"role": "user", "content": content}]
        else:
            self._messages.append({"role": "tool", "content": content})
        decision = self.llm_fn(self._messages, self.tool_specs)
        calls = parse_tool_calls(decision.get("tool_calls") or decision.get("tool_call") if isinstance(decision, dict) else None)
        if calls:
            self._messages.append({"role": "assistant", "content": {"tool_calls": [c.__dict__ for c in calls]}})
            return AgentResponse.act(calls)
        final = decision.get("content") if isinstance(decision, dict) else decision
        self._last_final = final
        return AgentResponse.answer(final)

    def call_tool_remote(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if self.call_tool is None:
            raise ValueError("no MCP tool bridge configured")
        result = self.call_tool(name, arguments)
        return result if isinstance(result, ToolResult) else ToolResult(ok=True, data=result)


class VLMAdapter(_AdapterBase):
    """多模态模型适配器：单步或多步。

    * ``respond(messages, images) -> {"tool_calls": ..., "content": ...}``：模型调用；
    * ``system_prompt``：任务指令的组装模板，默认把 instruction 与约束拼在一起；
    * ``single_step=True`` 时只允许一次调用并直接产出最终答案（Model Evaluation）。
    """

    def __init__(
        self,
        respond: Callable[[list[dict[str, Any]], list[Any]], Any],
        *,
        name: str = "vlm",
        model: str | None = None,
        single_step: bool = True,
        max_rounds: int = 1,
        system_prompt: str | None = None,
        record_raw: bool = True,
    ) -> None:
        self.respond = respond
        self.name = name
        self.model = model
        self.framework = "vlm-api"
        self.capabilities = AgentCapabilities(model_based=single_step, multimodal=True, max_rounds=max_rounds)
        self.system_prompt = system_prompt or DEFAULT_VLM_SYSTEM_PROMPT
        self.record_raw = record_raw
        self._last_final = None
        self.responses: list[Any] = []

    def initialize(self, task: Any, tools: list[dict[str, Any]]) -> None:
        super().initialize(task, tools)
        self.responses = []

    def run(self, observation: ObservationPayload) -> AgentResponse:
        messages = [{"role": "system", "content": self.system_prompt}]
        if observation.kind == "task":
            task = observation.content
            messages.append(
                {
                    "role": "user",
                    "content": task.get("observation", {}),
                }
            )
        else:
            messages.append({"role": "tool", "content": observation.content})
        raw = self.respond(messages, list(observation.images))
        if self.record_raw:
            self.responses.append(raw)
        if isinstance(raw, AgentResponse):
            return raw
        if isinstance(raw, dict):
            calls = parse_tool_calls(raw.get("tool_calls") or raw.get("tool_call"))
            if calls and not raw.get("content"):
                return AgentResponse.act(calls)
            final = raw.get("content", raw.get("answer", raw))
            self._last_final = final
            return AgentResponse.answer(final, tokens_in=int(raw.get("tokens_in", 0)), tokens_out=int(raw.get("tokens_out", 0)))
        self._last_final = raw
        return AgentResponse.answer(raw)


DEFAULT_VLM_SYSTEM_PROMPT = (
    "You are an agent operating on a 3D Gaussian Splatting asset through tools. "
    "You only see the task instruction, declared constraints and tool outputs. "
    "Ground-truth labels are NOT available. "
    'Answer with JSON: {"action": "<name>", "arguments": {...}} or {"done": true, "answer": {...}}.'
)


class ToolCallingLoopAgent:
    """工具调用循环的通用实现，VLM/MCP Agent 可复用。

    子类只需实现 :meth:`decide`（返回 :class:`AgentResponse`）。
    """

    name = "tool-loop"
    capabilities = AgentCapabilities(multimodal=True, max_rounds=16)

    def act(self, observation: ObservationPayload) -> AgentResponse:
        return self.decide(observation)

    def decide(self, observation: ObservationPayload) -> AgentResponse:  # pragma: no cover - 抽象
        raise NotImplementedError


def is_benchmark_agent(obj: Any) -> bool:
    return isinstance(obj, BenchmarkAgent) or all(hasattr(obj, m) for m in ("initialize", "run", "finalize"))
