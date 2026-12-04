"""Random Agent：随机选择工具与参数，提供最低能力基线。

它必须**真的**能产生所有动作类型（选择、材质、几何、渲染），否则
Random baseline 会系统性地低估「瞎猜」的分数。
"""

from __future__ import annotations

import random
from typing import Any

from .base import AgentCapabilities, AgentResponse, ObservationPayload, ToolCall

__all__ = ["RandomAgent"]

MUTATING = ("set_material", "translate_gaussians", "rotate_gaussians", "scale_gaussians", "delete_gaussians", "duplicate_gaussians")


class RandomAgent:
    name = "random"
    framework = "gsblender-benchmark"
    model = None
    capabilities = AgentCapabilities(multimodal=False, max_rounds=8)

    def __init__(self, *, seed: int = 0, max_steps: int = 6, select_probability: float = 0.6, mutate_probability: float = 0.5) -> None:
        self.rng = random.Random(seed)
        self.max_steps = int(max_steps)
        self.select_probability = float(select_probability)
        self.mutate_probability = float(mutate_probability)
        self.task = None
        self.tools = None
        self._n_gaussians = 0
        self._counts: dict[str, int] = {}

    @property
    def public_options(self):
        return lambda: {
            "seed": self.rng.seed,
            "max_steps": self.max_steps,
            "select_probability": self.select_probability,
            "mutate_probability": self.mutate_probability,
        }

    def initialize(self, task: Any, tools: list[dict[str, Any]]) -> None:
        self.task = task
        self.tools = tools
        self._counts = {}
        observation = getattr(task, "observation", None) or {}
        self._n_gaussians = int(observation.get("num_gaussians") or 0) if isinstance(observation, dict) else 0

    def attach_tools(self, proxy: Any) -> None:
        self.proxy = proxy

    def _available(self) -> list[str]:
        return [t["name"] for t in self.tools or []]

    def run(self, observation: ObservationPayload) -> AgentResponse:
        if observation.kind == "task":
            if "describe_asset" not in self._available():
                return self._finish()
            self._awaiting_describe = True
            return AgentResponse.act([ToolCall("describe_asset", {})])
        if getattr(self, "_awaiting_describe", False):
            self._awaiting_describe = False
            result = observation.tool_result
            if result is not None and result.ok and isinstance(result.data, dict):
                self._n_gaussians = int(result.data.get("num_gaussians") or self._n_gaussians)
        step = observation.step
        if step >= self.max_steps:
            return self._finish()
        available = [t for t in self._available() if t in ("select_by_threshold", "select_by_bbox", *MUTATING, "render_view")]
        if not available:
            return self._finish()
        choice = self.rng.choice(available)
        arguments = self._arguments_for(choice)
        self._counts[choice] = self._counts.get(choice, 0) + 1
        return AgentResponse.act([ToolCall(choice, arguments)])

    def _arguments_for(self, tool: str) -> dict[str, Any]:
        n = max(self._n_gaussians, 1)
        if tool == "select_by_threshold":
            attribute = self.rng.choice(["opacity", "roughness"])
            lo = self.rng.uniform(0.0, 0.6)
            return {"attribute": attribute, "min": lo, "max": min(1.0, lo + self.rng.uniform(0.2, 0.5))}
        if tool == "select_by_bbox":
            span = self.rng.uniform(0.2, 1.0)
            center = [self.rng.uniform(-0.5, 0.5) for _ in range(3)]
            return {"min": [c - span for c in center], "max": [c + span for c in center]}
        if tool == "set_material":
            return {
                "use_current_selection": True,
                "albedo": [self.rng.random() for _ in range(3)],
                "roughness": self.rng.random(),
                "metallic": self.rng.random(),
            }
        if tool == "translate_gaussians":
            return {"use_current_selection": True, "offset": [self.rng.uniform(-0.2, 0.2) for _ in range(3)]}
        if tool == "rotate_gaussians":
            return {"use_current_selection": True, "rotation_vector": [self.rng.uniform(-1.0, 1.0) for _ in range(3)]}
        if tool == "scale_gaussians":
            return {"use_current_selection": True, "factor": self.rng.uniform(0.8, 1.2)}
        if tool == "delete_gaussians":
            return {"use_current_selection": True}
        if tool == "duplicate_gaussians":
            return {"use_current_selection": True, "offset": [0.01, 0.0, 0.0]}
        if tool == "render_view":
            return {"camera": {"position": [self.rng.uniform(-3, 3), -3.0, self.rng.uniform(0.0, 3.0)]}}
        del n
        return {}

    def _finish(self) -> AgentResponse:
        payload: dict[str, Any] = {"action": "finish", "completed": True}
        try:
            info = self.proxy.call("get_selection_info", {})
            if info.ok and isinstance(info.data, dict):
                payload["selected_gaussians"] = info.data.get("indices", [])
        except Exception:
            pass
        return AgentResponse.answer(payload)
