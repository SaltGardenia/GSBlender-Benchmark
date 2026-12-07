"""GSBlender 接口对齐测试：阶段词表、只读 / 撤销标注、工具源适配。

覆盖三种对接方式，全部不需要安装 GSBlender：

1. 阶段：内置默认表 + 工具自报 + 任务登记 + 调用级 ``stage`` 声明；
2. 权限：``read_only`` 任务拒绝写工具，``reversible=False`` 标出破坏性写；
3. 适配：``TOOL_SPECS`` → ``ToolSpec`` 的名称 / 参数 / 签名 schema 换算，
   以及 Runner 按 Agent 的工具源构建工具集。
"""

from __future__ import annotations

import numpy as np
import pytest

from gsblender_benchmark.agents.base import AgentResponse, ToolCall, tool_source_of
from gsblender_benchmark.agents.gsblender_tools import (
    ArgumentAdapter,
    GSBlenderToolSource,
    build_gsblender_tools,
    dispatch_sdk,
    schema_from_signature,
)
from gsblender_benchmark.core.session import AgentSession, ToolError
from gsblender_benchmark.core.stages import (
    DEFAULT_STAGE_OF_TOOL,
    STAGE_ORDER,
    normalize_stage,
    stage_for_call,
    stage_map_for,
)
from gsblender_benchmark.core.task import BenchmarkTask, Constraints
from gsblender_benchmark.core.tools import build_toolset
from gsblender_benchmark.evaluators.production.grand_challenge import production_stage_map


# ---------------------------------------------------------------- 阶段词表


def test_normalize_stage_accepts_aliases_and_standard_names():
    assert normalize_stage("diagnose") == "diagnose"
    assert normalize_stage("Diagnosis") == "diagnose"
    assert normalize_stage("debug") == "diagnose"
    assert normalize_stage("render") == "inspect"
    assert normalize_stage("region") == "structure"
    assert normalize_stage("export") == "deliver"
    assert normalize_stage("recover") == "recover"
    assert normalize_stage("nonsense") is None
    assert normalize_stage(None) is None
    assert set(STAGE_ORDER) >= {"diagnose", "inspect", "structure", "geometry", "material", "deliver"}


def test_stage_map_merges_tool_specs_and_task_registration():
    class Spec:
        def __init__(self, stage):
            self.stage = stage

    specs = {"diagnose_scene": Spec("diagnose"), "custom_tool": Spec(None)}
    task_stages = [{"tool": "render_rgb", "stage": "inspect"}]
    mapping = stage_map_for(None, specs, overrides=task_stages)
    assert mapping["diagnose_scene"] == "diagnose"
    assert mapping["render_rgb"] == "inspect"
    assert "custom_tool" not in mapping  # 没标阶段、也没登记的工具体现在 workflow_unmapped_tools 里
    assert mapping["describe_asset"] == DEFAULT_STAGE_OF_TOOL["describe_asset"]


def test_task_can_register_external_tool_names_in_all_supported_forms():
    task = BenchmarkTask.from_dict(
        {
            "task_id": "t",
            "category": "material",
            "asset_id": "a",
            "evaluation": {"evaluator": "production_grand_challenge"},
            "input": {
                "instruction": "x",
                # 三种登记写法混用，都能被解析
                "stages": [
                    {"tool": "diagnose_scene", "stage": "diagnose"},
                    {"render_rgb": "inspect"},
                    {"structure": ["decompose_components", "list_regions"]},
                ],
            },
        }
    )
    mapping = production_stage_map(task, None)
    assert mapping["diagnose_scene"] == "diagnose"
    assert mapping["render_rgb"] == "inspect"
    assert mapping["decompose_components"] == "structure"
    assert mapping["list_regions"] == "structure"
    # 阶段登记不影响 Agent 看到的输入
    assert "stages" not in task.agent_view().to_dict()["observation"]


# ---------------------------------------------------------------- 会话层


class _Call:
    def __init__(self, tool, arguments=None, stage=None):
        self.tool = tool
        self.arguments = arguments or {}
        self.stage = stage


def test_stage_for_call_prefers_explicit_declaration_then_mapping():
    mapping = {"diagnose_scene": "diagnose"}
    assert stage_for_call(_Call("diagnose_scene"), mapping) == "diagnose"
    assert stage_for_call(_Call("unknown_tool", {"stage": "material"}), mapping) == "material"
    assert stage_for_call(_Call("unknown_tool", {"stage": "analysis"}), mapping) == "diagnose"
    assert stage_for_call(_Call("unknown_tool"), mapping) is None


def _session(asset, tools, **constraints):
    return AgentSession(task_id="t", asset=asset, tools=tools, constraints=Constraints(**constraints))


def test_call_level_stage_is_recorded_and_stripped_from_arguments(vase_asset):
    seen = {}

    def handler(ctx, args):
        seen.update(args)
        return {"ok": True}

    from gsblender_benchmark.core.session import ToolSpec

    tools = {"custom_step": ToolSpec(name="custom_step", description="", parameters={"type": "object"}, handler=handler)}
    session = _session(vase_asset, tools)
    result = session.call("custom_step", {"stage": "diagnose", "x": 1})
    assert result.ok
    assert seen == {"x": 1}  # 阶段标注不会传给工具
    assert session.calls[0].stage == "diagnose"
    assert "stage" not in session.calls[0].arguments


def test_stage_is_kept_when_tool_schema_declares_it_opaque(vase_asset):
    """工具自己声明了 ``stage`` 参数时保留原样，由工具消费。"""

    def handler(ctx, args):
        return {"got": args["stage"]}

    from gsblender_benchmark.core.session import ToolSpec

    spec = ToolSpec(
        name="stage_aware",
        description="",
        parameters={"type": "object", "properties": {"stage": {"type": "string"}}},
        handler=handler,
    )
    session = _session(vase_asset, {"stage_aware": spec})
    result = session.call("stage_aware", {"stage": "material"})
    assert result.ok and result.data == {"got": "material"}
    assert session.calls[0].stage is None


def test_read_only_uses_read_only_flag_not_just_mutating(vase_asset):
    """只读任务拒绝写操作；写标在 ``requires_write`` 上也一样拒绝，且被拒绝的调用照样计数。"""

    def _noop(ctx, args):
        return {}

    from gsblender_benchmark.core.session import ToolSpec

    tools = {
        "writer": ToolSpec(name="writer", description="", parameters={}, handler=_noop, mutating=True, requires_write=True),
        "reader": ToolSpec(name="reader", description="", parameters={}, handler=_noop, mutating=False),
    }
    session = _session(vase_asset, tools, read_only=True, max_tool_calls=5)
    assert session.call("writer", {}).error_type == "PermissionDenied"
    assert session.call("reader", {}).ok
    assert session.stats.blocked_calls == 1
    assert session.stats.tool_calls == 2  # 被拒绝的调用同样计入预算


def test_destructive_is_a_mutating_operation_that_cannot_be_undone(vase_asset):
    spec = build_toolset()["delete_gaussians"]
    assert spec.mutating and not spec.reversible and spec.destructive
    assert spec.read_only is False and spec.schema()["reversible"] is False
    assert build_toolset()["set_material"].destructive is False


# ---------------------------------------------------------------- 适配层


GSB_SPECS = {
    "get_scene_info": {"id": "SU-01", "layer": "core", "group": "scene", "dispatch": "sdk", "description": "Summary."},
    "diagnose_scene": {"id": "EV-23", "layer": "evaluation", "group": "report", "dispatch": "sdk", "description": "Diag."},
    "render_rgb": {"id": "CO-16", "layer": "perception", "group": "render", "dispatch": "sdk", "description": "RGB."},
    "delete_gaussians": {"id": "GE-07", "layer": "geometry", "group": "edit", "dispatch": "sdk", "mutates": True},
    "set_albedo": {"id": "ME-09", "layer": "material", "group": "edit", "dispatch": "sdk", "mutates": True},
    "restore_checkpoint": {"id": "HC-07", "layer": "history", "group": "checkpoint", "dispatch": "sdk"},
    "get_environment": {"id": "PR-10", "layer": "rendering", "group": "light", "dispatch": "sdk"},
}


class FakeSDK:
    name = "fake-gsblender"

    def __init__(self):
        self.calls = []

    def get_scene_info(self):
        return {"objects": ["kettle"]}

    def diagnose_scene(self, object_id: str = "kettle"):
        return {"object_id": object_id, "issues": []}

    def render_rgb(self, object_id: str = "kettle"):
        return {"image": np.zeros((4, 4, 3))}

    def delete_gaussians(self, indices: list[int] | None = None):
        return {"deleted": len(indices or [])}

    def set_albedo(self, region_id: str, albedo: list[float] | None = None):
        self.calls.append(("set_albedo", region_id, albedo))
        return {"region_id": region_id, "albedo": albedo}

    def restore_checkpoint(self, name: str):
        return {"restored": name}

    def get_environment(self):
        return {"preset": "studio"}


def test_tool_source_maps_names_and_write_flags():
    tools = build_gsblender_tools(GSB_SPECS, FakeSDK())
    # 名称对齐：GSBlender 名 → Benchmark 内置名（render_rgb 归到 render_view）
    assert "describe_asset" in tools and "render_view" in tools
    assert "render_rgb" not in tools
    assert tools["describe_asset"].stage == "diagnose"
    assert tools["render_view"].stage == "inspect" and tools["render_view"].observed
    # 未对齐的名字保持原样，仍按 group 得到阶段
    assert tools["diagnose_scene"].stage == "diagnose"
    assert tools["get_environment"].stage == "inspect"
    # 写 / 撤销标注
    assert tools["set_albedo"].mutating and tools["set_albedo"].reversible
    assert tools["delete_gaussians"].mutating and tools["delete_gaussians"].destructive
    # 目录漏标 mutates、但实现会写：按覆盖表标成写，且不可撤销
    assert tools["restore_checkpoint"].mutating and tools["restore_checkpoint"].destructive


def test_tool_source_parameters_come_from_signatures_and_aliases():
    tools = build_gsblender_tools(GSB_SPECS, FakeSDK())
    schema = tools["diagnose_scene"].parameters
    assert schema["properties"]["object_id"]["type"] == "string"
    # Optional 参数不是必需
    assert "object_id" not in schema.get("required", [])
    albedo_schema = tools["set_albedo"].parameters
    assert albedo_schema["properties"]["albedo"]["type"] == "array"
    assert "region_id" in albedo_schema["required"]


def test_dispatch_sdk_rejects_unknown_and_missing_arguments():
    sdk = FakeSDK()
    assert dispatch_sdk(sdk.set_albedo, {"region_id": "handle", "albedo": [0.1, 0.2, 0.3]})["region_id"] == "handle"
    with pytest.raises(ToolError, match="unexpected argument"):
        dispatch_sdk(sdk.set_albedo, {"region_id": "handle", "fill": [1, 1, 1]})
    with pytest.raises(ToolError, match="missing argument"):
        dispatch_sdk(sdk.set_albedo, {"albedo": [1, 1, 1]})


def test_argument_adapter_renames_and_drops_stage_marker():
    adapter = ArgumentAdapter(per_tool={"set_albedo": {"fill": "albedo"}})
    assert adapter.to_provider("set_albedo", {"region_id": "handle", "fill": [1, 0, 0], "stage": "material"}) == {
        "region_id": "handle",
        "albedo": [1, 0, 0],
    }
    specs = adapter.tool_specs({"diagnose_scene": {"parameters": {"type": "object", "properties": {}}}})
    assert "stage" in specs["diagnose_scene"]["parameters"]["properties"]


def test_schema_from_signature_handles_optionals_and_containers():
    from collections.abc import Sequence

    def tool(object_id: str, indices: list[int] | None = None, *, tolerance: float = 0.1, tags: Sequence[str] = ()):
        ...

    schema = schema_from_signature(tool)
    assert schema["properties"]["tolerance"]["type"] == "number"
    assert schema["properties"]["indices"]["type"] == "array"
    assert schema["properties"]["tags"]["type"] == "array"
    # Optional 参数不是必需
    assert schema["required"] == ["object_id"]


def test_tool_source_runs_through_session_with_budget_and_read_only(vase_asset):
    """GSBlender 工具与内置工具共用会话：预算、只读、阶段记录完全一致。"""
    source = GSBlenderToolSource(GSB_SPECS, FakeSDK())
    tools = source.build_toolset(["get_scene_info", "diagnose_scene", "set_albedo", "render_rgb"])
    session = _session(vase_asset, tools, read_only=True, max_tool_calls=4)

    assert session.call("describe_asset", {}).data == {"objects": ["kettle"]}
    assert session.call("diagnose_scene", {"stage": "diagnose"}).ok
    # 写工具被只读任务拒绝，且计入预算
    denied = session.call("set_albedo", {"region_id": "handle", "albedo": [1, 0, 0]})
    assert denied.error_type == "PermissionDenied"
    assert session.stats.blocked_calls == 1
    assert session.call("render_view", {}).ok
    assert session.stats.observation_calls == 1  # 渲染工具消耗观察预算
    assert session.stats.tool_calls == 4
    # 阶段：别名工具 + 自报阶段都进映射，调用声明也能覆盖
    record = session.finish()
    mapping = production_stage_map(None, record)
    assert mapping["describe_asset"] == "diagnose"
    assert mapping["diagnose_scene"] == "diagnose"
    assert [c.stage for c in record.calls] == [None, "diagnose", None, None]


def test_tool_source_reports_execution_errors_as_tool_errors(vase_asset):
    class BrokenSDK(FakeSDK):
        def get_environment(self):
            raise RuntimeError("GPU missing")

    tools = build_gsblender_tools({"get_environment": GSB_SPECS["get_environment"]}, BrokenSDK())
    session = _session(vase_asset, tools)
    result = session.call("get_environment", {})
    assert not result.ok and "GPU missing" in result.error
    assert session.stats.failed_calls == 1


def test_tool_source_without_target_reports_missing_executor(vase_asset):
    tools = build_gsblender_tools({"diagnose_scene": GSB_SPECS["diagnose_scene"]}, None)
    session = _session(vase_asset, tools)
    result = session.call("diagnose_scene", {})
    assert not result.ok and "no target" in result.error


def test_tool_source_of_finds_source_on_agent_and_adapter():
    source = GSBlenderToolSource(GSB_SPECS, FakeSDK())

    class Agent:
        tool_source = source

    assert tool_source_of(Agent()) is source
    assert tool_source_of(object()) is None
    assert tool_source_of({"x": 1}) is None  # 裸 dict 不是工具源


# ---------------------------------------------------------------- Runner 接入


def _task(allowed=None):
    return BenchmarkTask.from_dict(
        {
            "task_id": "gsb-run",
            "category": "material",
            "asset_id": "vase",
            "evaluation": {"evaluator": "material_reconstruction", "options": {}},
            "input": {"instruction": "diagnose the asset"},
            "constraints": {"allowed_tools": allowed, "max_tool_calls": 3},
        }
    )


class _SourceAgent:
    """只声明工具源的 Agent：工具集由 Runner 按 GSBlender 注册表构建。"""

    name = "gsb-agent"

    def __init__(self):
        self.tool_source = GSBlenderToolSource(GSB_SPECS, FakeSDK())

    def initialize(self, task, tools):
        self.tool_names = [t["name"] for t in tools]

    def run(self, observation):
        if observation.kind == "task":
            return AgentResponse.act([ToolCall("diagnose_scene", {"stage": "diagnose"})])
        return AgentResponse.answer({"action": "finish"})


def test_runner_builds_tools_from_agent_source(tmp_path):
    from gsblender_benchmark.core.runner import BenchmarkRunner, RunConfig

    runner = BenchmarkRunner(_SourceAgent, RunConfig(mode="single", output_dir=str(tmp_path), run_name="gsb"))
    agent = _SourceAgent()
    tools = runner._toolset_for(_task(), agent)
    assert {"describe_asset", "diagnose_scene", "render_view", "delete_gaussians", "get_environment"} <= set(tools)
    assert tools["describe_asset"].stage == "diagnose"

    # 任务允许清单只暴露外部工具源里允许的工具（名字按 GSBlender 原名或别名都可以）
    allowed = runner._toolset_for(_task(allowed=["diagnose_scene", "get_environment"]), agent)
    assert sorted(allowed) == ["diagnose_scene", "get_environment"]


def test_runner_falls_back_to_builtin_tools_without_source(tmp_path):
    from gsblender_benchmark.core.runner import BenchmarkRunner, RunConfig

    runner = BenchmarkRunner(lambda: object(), RunConfig(mode="single", output_dir=str(tmp_path), run_name="x"))
    tools = runner._toolset_for(_task(), object())
    assert "describe_asset" in tools and "diagnose_scene" not in tools
