"""生产阶段词表：把「工具调用」翻译成「生产阶段」。

Grand Challenge 评测（G01–G05）检查 ``workflow_order``，本质是问：
Agent 的调用序列是否按「诊断 → 观察 → 结构 → 几何 → 材质 → 交付」推进。

内置工具可以由本模块的默认表直接映射，但接入外部编排工具（GSBlender / MCP）后，
工具名来自另一套注册表，一个工具还常横跨多个阶段。所以映射按三层合并：

1. **内置默认**：:data:`DEFAULT_STAGE_OF_TOOL`；
2. **工具自报**：工具规格里的 ``ToolSpec.stage``（GSBlender ``TOOL_SPECS`` 也可以带 ``stage``）；
3. **任务登记**：任务 ``input.stages`` 里的 ``{"tool": ..., "stage": ...}``（也接受
   ``{stage: [tools]}`` 与列表写法），优先级最高。

三层之外，Agent 还可以**在调用里显式声明阶段**：参数带 ``stage``，会话把它记到
:attr:`~.session.ToolCallRecord.stage`，阶段判定直接采用。语义随调用变化的工具
（``diagnose_scene``、``render_rgb``）用它最合适——Benchmark 不需要认识这些工具名。

标准阶段之外，``recover``（回滚）是允许出现在序列里、但不参与 ``required_stages``
计分的辅助阶段；未知写法保留原文进 ``workflow_stages``，但不会让门槛静默通过。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "STAGE_ARGUMENT_KEY",
    "STAGE_ORDER",
    "STAGE_ALIASES",
    "REQUIRED_STAGE_ORDER",
    "DEFAULT_STAGE_OF_TOOL",
    "normalize_stage",
    "clean_stage_argument",
    "declared_stage",
    "stage_map_for",
    "stage_of_tool",
    "stage_for_call",
    "tool_accepts_stage",
]

#: 工具参数里用来显式声明阶段的键名。
STAGE_ARGUMENT_KEY = "stage"

#: 参与 ``required_stages`` 计分的阶段及其先后。
REQUIRED_STAGE_ORDER = ("diagnose", "inspect", "structure", "geometry", "material", "deliver")

#: 允许出现、但不参与required 计分的辅助阶段。
AUXILIARY_STAGES = ("recover",)

#: 全部标准阶段。
STAGE_ORDER = (*REQUIRED_STAGE_ORDER, *AUXILIARY_STAGES)

#: 常见同义写法 → 标准阶段。外部工具用 ``debug``/``analysis``/``render`` 不必改词表。
STAGE_ALIASES = {
    "diagnosis": "diagnose",
    "analysis": "diagnose",
    "analyze": "diagnose",
    "analyse": "diagnose",
    "debug": "diagnose",
    "inspection": "inspect",
    "observation": "inspect",
    "observe": "inspect",
    "render": "inspect",
    "selection": "structure",
    "segment": "structure",
    "region": "structure",
    "components": "structure",
    "edit": "geometry",
    "transform": "geometry",
    "material_edit": "material",
    "delivery": "deliver",
    "export": "deliver",
    "finish": "deliver",
    "recovery": "recover",
    "rollback": "recover",
}

#: 内置工具 → 阶段。只登记生产流程中语义明确的动词；
#: 外部编排工具的 200+ 工具走「工具自报 / 任务登记 / 调用声明」。
DEFAULT_STAGE_OF_TOOL: dict[str, str] = {
    # 诊断：先看资产本身
    "describe_asset": "diagnose",
    "get_stats": "diagnose",
    "query_gaussians": "diagnose",
    "list_views": "diagnose",
    # 观察：渲染 / 读图
    "render_view": "inspect",
    "observe": "inspect",
    # 结构：选区与分区
    "select_by_region_name": "structure",
    "select_by_bbox": "structure",
    "select_by_mask": "structure",
    "select_by_threshold": "structure",
    "select_connected": "structure",
    "get_selection_info": "structure",
    # 材质：读写材质参数
    "set_material": "material",
    "set_material_by_region": "material",
    "restore_material": "material",
    "get_material": "material",
    # 几何：平移 / 旋转 / 缩放 / 删除 / 复制
    "translate_gaussians": "geometry",
    "rotate_gaussians": "geometry",
    "scale_gaussians": "geometry",
    "delete_gaussians": "geometry",
    "duplicate_gaussians": "geometry",
    # 交付与回滚
    "commit_edit": "deliver",
    "finish": "deliver",
    "rollback": "recover",
}


def normalize_stage(value: Any) -> str | None:
    """把阶段写法归一化成标准名；无法识别时返回 ``None``。"""
    if not isinstance(value, str):
        return None
    stage = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not stage:
        return None
    if stage in STAGE_ORDER:
        return stage
    if stage in STAGE_ALIASES:
        return STAGE_ALIASES[stage]
    if stage.endswith("_stage"):
        return normalize_stage(stage.removesuffix("_stage"))
    return None


def declared_stage(arguments: Any) -> str | None:
    """一次调用参数里声明的阶段（``stage`` 键），归一化；未声明返回 ``None``。"""
    if not isinstance(arguments, Mapping):
        return None
    return normalize_stage(arguments.get(STAGE_ARGUMENT_KEY))


def tool_accepts_stage(spec: Any) -> bool:
    """工具自己的 schema 是否声明了 ``stage`` 参数（声明了就由工具消费，不当作评测标注）。"""
    properties = getattr(spec, "parameters", None) or {}
    if isinstance(props := properties.get("properties"), Mapping):
        return STAGE_ARGUMENT_KEY in props
    return False


def clean_stage_argument(arguments: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """拆出参数里的阶段声明：返回 (去掉 ``stage`` 的参数, 归一化后的阶段)。

    阶段只记在调用记录上，不传给工具处理器——外部编排工具的参数里没有这个字段。
    """
    stage = declared_stage(arguments)
    if stage is None:
        return dict(arguments), None
    return {k: v for k, v in arguments.items() if k != STAGE_ARGUMENT_KEY}, stage


def _entries(mapping: Any) -> Iterable[tuple[str, str]]:
    """接受三种登记写法：``{"tool": stage}`` / ``{stage: [tools]}`` / ``[{"tool","stage"}]``。"""
    if not mapping:
        return
    if isinstance(mapping, Mapping):
        for key, value in mapping.items():
            if isinstance(value, str):
                stage = normalize_stage(value)
                if stage is not None:
                    yield str(key), stage
                elif normalize_stage(key) is not None:
                    # ``{"inspect": "render_rgb"}``：值为单个工具名，键才是阶段
                    yield value, normalize_stage(key)
            elif isinstance(value, (list, tuple)):
                stage = normalize_stage(key)
                if stage is None:
                    continue
                for tool in value:
                    yield str(tool), stage
        return
    for item in mapping:
        if isinstance(item, Mapping):
            tool = item.get("tool") or item.get("name")
            stage = normalize_stage(item.get("stage")) if ("tool" in item or "name" in item) else None
            if tool and stage:
                yield str(tool), stage
                continue
            # 列表里也允许内联 ``{"tool": stage}`` / ``{stage: [tools]}`` 两种简写
            yield from _entries(dict(item))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            tool, stage = item
            normalized = normalize_stage(stage)
            if normalized:
                yield str(tool), normalized


def stage_map_for(task: Any = None, specs: Mapping[str, Any] | None = None, *, overrides: Any = None) -> dict[str, str]:
    """合并各层阶段映射：内置默认 < 工具规格自报 < 任务登记 < ``overrides``。

    ``task`` 可以是 :class:`~.task.BenchmarkTask`（读 ``input.stages``）或
    ``AgentTaskView``（读 ``stages``）；``specs`` 是 ``name -> ToolSpec | dict``，
    也接受直接的 ``name -> stage`` 映射（如 ``SessionRecord.tool_stage_map``）。
    """
    mapping = dict(DEFAULT_STAGE_OF_TOOL)
    if specs:
        for name, spec in specs.items():
            raw = spec if isinstance(spec, str) else (
                spec.get("stage") if isinstance(spec, Mapping) else getattr(spec, "stage", None)
            )
            normalized = normalize_stage(raw)
            if normalized:
                mapping[str(name)] = normalized
    declared = getattr(task, "stages", None)
    if not declared and task is not None:
        task_input = getattr(task, "input", None)
        declared = getattr(task_input, "stages", None) if task_input is not None else None
    for tool, stage in _entries(declared):
        mapping[tool] = stage
    for tool, stage in _entries(overrides):
        mapping[tool] = stage
    return mapping


def stage_of_tool(tool: str, mapping: Mapping[str, str] | None = None) -> str | None:
    """单个工具的阶段；未登记时返回 ``None``。"""
    return (mapping or DEFAULT_STAGE_OF_TOOL).get(tool)


def stage_for_call(call: Any, mapping: Mapping[str, str] | None = None) -> str | None:
    """一次工具调用所属的阶段：调用声明优先，其次查登记表。"""
    declared = normalize_stage(getattr(call, "stage", None))
    if declared:
        return declared
    if isinstance(arguments := getattr(call, "arguments", None), Mapping):
        declared = declared_stage(arguments)
        if declared:
            return declared
    return stage_of_tool(getattr(call, "tool", ""), mapping)
