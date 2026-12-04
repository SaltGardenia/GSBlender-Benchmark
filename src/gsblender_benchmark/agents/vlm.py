"""VLM Baseline：Single-step / Multi-step / Closed-loop。

三者共用 :class:`VLMAdapter` 的「模型调用」抽象，差别只在控制循环：

* **Single-step**：一次调用直接输出答案（Model Evaluation）；
* **Multi-step**：多轮「观察 → 调用工具 → 再观察」，只看结构化结果与图像；
* **Closed-loop**：在 multi-step 之上要求必须在修改后渲染验证，并根据验证结果
  决定回滚或再修改。

``respond`` 可以是真实 API 调用，也可以是记录下来的模型响应（``StaticVLMResponder``），
后者用于离线复现与 CI 测试——两者使用完全相同的控制流，保证结果可比。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from .adapters import VLMAdapter, parse_tool_calls
from .base import AgentCapabilities, AgentResponse, ObservationPayload, ToolCall

__all__ = ["SingleStepVLMAgent", "MultiStepVLMAgent", "ClosedLoopAgent", "StaticVLMResponder"]

MUTATING_TOOLS = (
    "set_material",
    "set_material_by_region",
    "translate_gaussians",
    "rotate_gaussians",
    "scale_gaussians",
    "delete_gaussians",
    "duplicate_gaussians",
)


class StaticVLMResponder:
    """按顺序返回预置的模型响应（dict / str / 列表），用于离线复现。"""

    def __init__(self, responses: list[Any], *, repeat_last: bool = True) -> None:
        self.responses = list(responses)
        self.repeat_last = repeat_last
        self.calls: list[dict[str, Any]] = []

    def __call__(self, messages: list[dict[str, Any]], images: list[Any]) -> Any:
        self.calls.append({"messages": copy.deepcopy(messages), "num_images": len(images)})
        if not self.responses:
            return {"content": {"action": "finish"}}
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[index]

    @classmethod
    def from_steps(cls, steps: list[Any]) -> StaticVLMResponder:
        return cls(steps)


class SingleStepVLMAgent(VLMAdapter):
    """单次调用基线：不调用工具，直接给出 JSON 答案。"""

    def __init__(self, respond: Callable[..., Any], *, name: str = "single-step-vlm", model: str | None = None) -> None:
        super().__init__(respond, name=name, model=model, single_step=True, max_rounds=1)
        self.capabilities = AgentCapabilities(model_based=True, multimodal=True, max_rounds=1)


class MultiStepVLMAgent(VLMAdapter):
    """多轮观察 + 工具调用基线。"""

    def __init__(
        self,
        respond: Callable[..., Any],
        *,
        name: str = "multi-step-vlm",
        model: str | None = None,
        max_rounds: int = 8,
    ) -> None:
        super().__init__(respond, name=name, model=model, single_step=False, max_rounds=max_rounds)
        self.capabilities = AgentCapabilities(model_based=False, multimodal=True, max_rounds=max_rounds)
        self.mutations = 0


def ClosedLoopVLMAgent(respond: Callable[..., Any], **kwargs: Any) -> MultiStepVLMAgent:
    """工厂函数：Closed-loop 从 Multi-step 的配置出发，改动在 :class:`ClosedLoopAgent`。"""


class ClosedLoopAgent(MultiStepVLMAgent):
    """闭环基线：修改后必须渲染验证；验证不通过则回滚或再次修改。

    验证协议：
    1. 每次写操作后自动 ``render_view``（消耗一次观察预算）；
    2. 把渲染结果交回模型，模型可返回 ``{"tool_calls": [...]}`` 继续修正，
       或 ``{"done": true}`` 结束；
    3. 若模型要求 ``rollback``，回滚到最近一次写操作之前的版本。
    """

    name = "closed-loop-vlm"

    def __init__(self, respond: Callable[..., Any], *, model: str | None = None, max_rounds: int = 12, verify_lighting: str = "verify") -> None:
        super().__init__(respond, name="closed-loop-vlm", model=model, max_rounds=max_rounds)
        self.verify_lighting = verify_lighting
        self._pending_verify: str | None = None
        self._version_before_write: int | None = None

    def run(self, observation: ObservationPayload) -> AgentResponse:
        if getattr(self, "_need_verify", False) and observation.kind == "tool_result":
            self._need_verify = False
            self._version_before_write = self._last_version
            return AgentResponse.act(
                [ToolCall("render_view", {"camera": {}, "lighting": {"name": self.verify_lighting, "hdri": self.verify_lighting}})]
            )
        response = super().run(observation)
        if response.tool_calls:
            tools = [c.tool for c in response.tool_calls]
            if any(t in MUTATING_TOOLS for t in tools):
                self.mutations += 1
                self._need_verify = True
                self._last_version = getattr(self, "_current_version", None)
            if "rollback" in tools and self._version_before_write is not None:
                for call in response.tool_calls:
                    if call.tool == "rollback":
                        call.arguments.setdefault("version", max(self._version_before_write - 1, 0))
        return response

    # 让 Runner/会话把当前状态版本告知 Agent（可选钩子）
    def attach_tools(self, proxy: Any) -> None:
        super().attach_tools(proxy)
        session = getattr(proxy, "_session", None)
        if session is not None:
            self._current_version = session.asset.version

    @property
    def public_options(self) -> Callable[[], dict[str, Any]]:
        return lambda: {"max_rounds": self.capabilities.max_rounds, "verify_lighting": self.verify_lighting}


def make_scripted_responses(plan: list[Any]) -> StaticVLMResponder:
    """便捷函数：把「工具调用计划」转成模型响应序列。"""
    responses = []
    for item in plan:
        if isinstance(item, str):
            responses.append({"content": item})
        elif isinstance(item, dict) and ("tool" in item or "tool_calls" in item):
            calls = item.get("tool_calls") or [{k: v for k, v in item.items() if k in ("tool", "arguments")}]
            responses.append({"tool_calls": calls})
        else:
            responses.append(item)
    return StaticVLMResponder(responses)


def parse_json_block(text: str) -> dict[str, Any] | None:
    """从模型自由文本中抽出第一段 JSON（真实 API 经常带 markdown 包裹）。"""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text
        text = text.removeprefix("json").strip()
    for start, end in (("{", "}"), ("[", "]")):
        i, j = text.find(start), text.rfind(end)
        if i >= 0 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None


def coerce_calls(raw: Any) -> list[ToolCall]:
    return parse_tool_calls(raw)
