"""Agent 注册表：配置文件里写 ``{"type": "rule-based", ...}`` 即可构造。

第三方接入示例（开发清单 §10.3）::

    from gsblender_benchmark.agents import register_agent

    @register_agent("my-agent")
    def build_my_agent(**options):
        return MyAgent(**options)

然后在 ``configs/agents/my-agent.yaml`` 里写 ``type: my-agent``。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .adapters import GSBlenderSDKAgent, MCPAgent, PythonAgentAdapter, VLMAdapter
from .random_agent import RandomAgent
from .rule_based import RuleBasedAgent
from .vlm import ClosedLoopAgent, MultiStepVLMAgent, SingleStepVLMAgent, StaticVLMResponder

__all__ = ["AGENT_FACTORIES", "register_agent", "build_agent", "available_agents", "AGENTS"]

AGENT_FACTORIES: dict[str, Callable[..., Any]] = {}


def register_agent(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        AGENT_FACTORIES[name] = fn
        return fn

    return decorator


register_agent("random")(lambda **kw: RandomAgent(**kw))
register_agent("rule-based")(lambda **kw: RuleBasedAgent(**kw))
register_agent("single-step-vlm")(lambda respond=None, **kw: SingleStepVLMAgent(respond or _default_responder(kw), **kw))
register_agent("multi-step-vlm")(lambda respond=None, **kw: MultiStepVLMAgent(respond or _default_responder(kw), **kw))
register_agent("closed-loop-vlm")(lambda respond=None, **kw: ClosedLoopAgent(respond or _default_responder(kw), **kw))
register_agent("vlm")(lambda respond=None, **kw: VLMAdapter(respond or _default_responder(kw), **kw))
register_agent("python")(lambda target=None, **kw: PythonAgentAdapter(target, **kw))
register_agent("gsblender-sdk")(lambda sdk_factory=None, **kw: GSBlenderSDKAgent(sdk_factory or (lambda: None), **kw))
register_agent("mcp")(lambda llm_fn=None, call_tool=None, **kw: MCPAgent(llm_fn=llm_fn, call_tool=call_tool, **kw))


def _default_responder(options: dict[str, Any]) -> Callable[..., Any]:
    """配置里没有提供 ``respond`` 时，用脚本化的响应序列（便于离线复现）。"""
    script = options.pop("responses", None) or [{"content": {"action": "finish"}}]
    return StaticVLMResponder(script)


def build_agent(config: dict[str, Any] | str | None = None) -> Any:
    """从配置构造 Agent。``config`` 可以是名字字符串或 ``{"type": ..., ...}``。"""
    if config is None:
        raise ValueError("agent config is required")
    if isinstance(config, str):
        config = {"type": config}
    config = dict(config)
    kind = config.pop("type", None)
    if kind is None:
        raise ValueError("agent config needs 'type'")
    if kind not in AGENT_FACTORIES:
        raise KeyError(f"unknown agent type '{kind}'; available: {sorted(AGENT_FACTORIES)}")
    if "respond" in config and isinstance(config["respond"], str):
        raise ValueError("'respond' must be a callable; use 'responses' for scripted runs")
    return AGENT_FACTORIES[kind](**config)


def available_agents() -> list[str]:
    return sorted(AGENT_FACTORIES)


class _AgentsView:
    """兼容 :data:`AGENTS` 名字，提供 ``names()`` 与 ``get()``。"""

    def names(self) -> list[str]:
        return available_agents()

    def get(self, name: str) -> Callable[..., Any]:
        try:
            return AGENT_FACTORIES[name]
        except KeyError:
            raise KeyError(f"unknown agent '{name}'; available: {available_agents()}") from None

    def __contains__(self, name: str) -> bool:
        return name in AGENT_FACTORIES


AGENTS = _AgentsView()
