"""Rule-based Agent：固定规则 + 固定流程，衡量「工具自动化」本身的上限。

流程（与任务类别无关的通用模板）：

1. ``describe_asset`` 了解资产与可用区域；
2. 若任务给了目标区域名 → ``select_by_region_name``，否则用包围盒/阈值选择；
3. 编辑类任务：``set_material`` 写入目标参数；
4. 渲染一次验证；
5. 用 ``get_material`` 读回参数，偏差过大则再写一次（最多两轮）。

它完全不理解图像，只消费工具返回的结构化数据，因此不会受数据泄漏影响。
"""

from __future__ import annotations

from typing import Any

from .base import AgentCapabilities, AgentResponse, ObservationPayload, ToolCall

__all__ = ["RuleBasedAgent"]


class RuleBasedAgent:
    name = "rule-based"
    framework = "gsblender-benchmark"
    model = None
    capabilities = AgentCapabilities(multimodal=False, max_rounds=12)

    def __init__(
        self,
        *,
        expected_material: dict[str, Any] | None = None,
        target_regions: list[str] | None = None,
        geometry_offset: list[float] | None = None,
        epsilon: float = 1e-3,
    ) -> None:
        self.expected_material = dict(expected_material or {})
        self.target_regions = list(target_regions or [])
        self.geometry_offset = list(geometry_offset or [])
        self.epsilon = float(epsilon)
        self.stage = "init"
        self.attempts = 0
        self.selected = 0
        self.target_params: dict[str, Any] = {}

    @property
    def public_options(self):
        return lambda: {
            "expected_material": self.expected_material,
            "target_regions": self.target_regions,
            "geometry_offset": self.geometry_offset,
            "epsilon": self.epsilon,
        }

    def initialize(self, task: Any, tools: list[dict[str, Any]]) -> None:
        self.task = task
        self.tools = tools
        self.names = {t["name"] for t in tools}
        # 任务对 Agent 可见的部分：输入、约束与 expected_output（不含 GT 数值）
        self.target_regions = self.target_regions or list((task.constraints or {}).get("target_regions") or [])
        constraint = (task.constraints or {}).get("expected_material") if isinstance(task.constraints, dict) else None
        if isinstance(constraint, dict) and not self.expected_material:
            self.expected_material = dict(constraint)
        self.stage = "describe"
        self.attempts = 0
        self.template = "generic"

    def attach_tools(self, proxy: Any) -> None:
        self.proxy = proxy

    # ------------------------------------------------------------------
    def run(self, observation: ObservationPayload) -> AgentResponse:
        if self.stage == "describe" and "describe_asset" in self.names:
            self.stage = "plan"
            return AgentResponse.act([ToolCall("describe_asset", {})])
        if self.stage == "plan":
            return self._plan(observation)
        if self.stage == "select":
            return self._select(observation)
        if self.stage == "write":
            return self._write(observation)
        if self.stage == "verify":
            return self._verify(observation)
        return AgentResponse.answer(self._final())

    # ------------------------------------------------------------------
    def _plan(self, observation: ObservationPayload) -> AgentResponse:
        asset = (observation.tool_result.data if observation.tool_result else None) or {}
        self.regions = list(asset.get("available_regions") or [])
        self.num_gaussians = int(asset.get("num_gaussians") or 0)
        attributes = asset.get("attributes") or {}
        if "translate_gaussians" in self.names and "xyz" in attributes:
            self.template = "geometry-translate"
        elif self.expected_material and "set_material" in self.names:
            self.template = "material"
        else:
            self.template = "select-only"
        self.stage = "select"
        return self._select(observation)

    def _select(self, observation: ObservationPayload) -> AgentResponse:
        self.stage = "write"
        data = observation.tool_result.data if (observation.tool_result and observation.tool_result.ok) else None
        if isinstance(data, dict) and "selected" in data:
            self._last_count = int(data["selected"])
        if self.target_regions and "select_by_region_name" in self.names:
            return AgentResponse.act([ToolCall("select_by_region_name", {"names": self.target_regions})])
        if "select_by_threshold" in self.names:
            return AgentResponse.act([ToolCall("select_by_threshold", {"attribute": "opacity", "min": 0.5, "max": 1.0})])
        return AgentResponse.act([ToolCall("describe_asset", {})])

    def _write(self, observation: ObservationPayload) -> AgentResponse:
        self.stage = "verify"
        self.attempts += 1
        if self.template == "geometry-translate":
            offset = self.geometry_offset or [0.0, 0.0, 0.1]
            return AgentResponse.act([ToolCall("translate_gaussians", {"use_current_selection": True, "offset": offset})])
        if self.template == "select-only" or not self.expected_material or "set_material" not in self.names:
            return self._render_or_finish()
        arguments = {"use_current_selection": True}
        for key in ("albedo", "roughness", "metallic"):
            if key in self.expected_material:
                arguments[key] = self.expected_material[key]
        return AgentResponse.act([ToolCall("set_material", arguments)])

    def _verify(self, observation: ObservationPayload) -> AgentResponse:
        if self.template != "material" or "get_material" not in self.names or not self.expected_material:
            return self._render_or_finish()
        read = self.proxy.call("get_material", {"scope": "selection"})
        if not read.ok or not isinstance(read.data, dict):
            return self._render_or_finish()
        current = read.data
        mismatch = False
        for key, value in self.expected_material.items():
            got = current.get(key)
            if got is None:
                mismatch = True
                break
            if key == "albedo":
                if max(abs(float(a) - float(b)) for a, b in zip(got, value)) > self.epsilon:
                    mismatch = True
            elif abs(float(got) - float(value)) > self.epsilon:
                mismatch = True
        if mismatch and self.attempts < 2:
            self.stage = "write"
            return self._write(observation)
        return self._render_or_finish()

    def _render_or_finish(self) -> AgentResponse:
        if "render_view" in self.names:
            self.names.discard("render_view")  # 只渲染一次
            return AgentResponse.act([ToolCall("render_view", {"camera": {}, "lighting": {"name": "verify"}})])
        return AgentResponse.answer(self._final())

    def _final(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": "finish", "attempts": self.attempts}
        count = getattr(self, "_last_count", None)
        if count is not None:
            payload["count"] = count
        if "get_selection_info" in getattr(self, "names", set()):
            info = self.proxy.call("get_selection_info", {})
            if info.ok and isinstance(info.data, dict):
                payload["selected_gaussians"] = info.data.get("indices", [])
                payload["selected"] = info.data.get("selected", 0)
        return payload
