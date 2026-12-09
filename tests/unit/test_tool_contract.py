"""工具契约自检：schema 合法性、写权限标注、选区约定。

这些断言不测行为，只测「Agent 能不能从 schema 里读对」。
任何一条挂掉都意味着模型要么看不到必需输入，要么会被引导着发一次注定失败的调用。
"""

from __future__ import annotations

import re

import pytest

from gsblender_benchmark.core.tools import (
    DESTRUCTIVE_TOOL_NAMES,
    LEGACY_ALIASES,
    MUTATING_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    TOOL_REGISTRY,
    build_toolset,
)

#: 值可以是任意 JSON 的字段，没法写 ``type``，只能靠 ``description`` 说明。
ANY_TYPE_PROPERTIES = {("publish_deliverable", "content")}


def _specs() -> list[tuple[str, object]]:
    return sorted(TOOL_REGISTRY.items())


def test_every_tool_declares_object_schema():
    for name, spec in _specs():
        params = spec.parameters
        assert isinstance(params, dict), f"{name}: parameters 必须是 dict"
        assert params.get("type") == "object", f"{name}: parameters.type 必须是 object"
        assert "properties" in params, f"{name}: 缺少 properties"


def test_required_keys_exist_in_properties():
    for name, spec in _specs():
        props = spec.parameters.get("properties") or {}
        for key in spec.parameters.get("required") or []:
            assert key in props, f"{name}: required 里的 {key!r} 不在 properties"


def test_anyof_required_keys_exist_in_properties():
    for name, spec in _specs():
        props = spec.parameters.get("properties") or {}
        for branch in spec.parameters.get("anyOf") or []:
            for key in branch.get("required") or []:
                assert key in props, f"{name}: anyOf 里的 {key!r} 不在 properties"


def test_every_property_is_documented():
    """每个属性要么有 type，要么有 description；两者都没有模型完全无从判断。"""
    for name, spec in _specs():
        for key, value in (spec.parameters.get("properties") or {}).items():
            assert isinstance(value, dict), f"{name}.{key}: 属性定义必须是 dict"
            if (name, key) in ANY_TYPE_PROPERTIES:
                assert "description" in value, f"{name}.{key}: 任意类型字段必须有 description"
                continue
            assert "type" in value, f"{name}.{key}: 缺少 type"
            assert "description" in value, f"{name}.{key}: 缺少 description"


def test_required_properties_are_described():
    for name, spec in _specs():
        props = spec.parameters.get("properties") or {}
        for key in spec.parameters.get("required") or []:
            assert "description" in props[key], f"{name}: 必填字段 {key!r} 必须写说明"


def test_declared_arrays_have_item_types():
    """数组字段不写 items/长度，模型就没法知道该传 [x,y,z] 还是 [w,x,y,z]。"""
    for name, spec in _specs():
        for key, value in (spec.parameters.get("properties") or {}).items():
            if value.get("type") != "array":
                continue
            assert "items" in value, f"{name}.{key}: 数组缺少 items"


def test_tools_with_internal_arity_constraints_are_bounded():
    """代码里已经用 shape 校验过的定长向量，schema 里应该同步声明长度。"""
    expected = {
        ("select_by_bbox", "min"): 3,
        ("select_by_bbox", "max"): 3,
        ("translate_gaussians", "offset"): 3,
        ("duplicate_gaussians", "offset"): 3,
        ("rotate_gaussians", "rotation_vector"): 3,
        ("rotate_gaussians", "quaternion"): 4,
        ("rotate_gaussians", "pivot"): 3,
        ("scale_gaussians", "pivot"): 3,
        ("scale_gaussians", "factors"): 3,
        ("set_material", "albedo"): 3,
        ("set_material_by_region", "albedo"): 3,
    }
    for (tool, key), length in expected.items():
        prop = TOOL_REGISTRY[tool].parameters["properties"][key]
        assert prop.get("minItems") == length, f"{tool}.{key}: 应声明 minItems={length}"
        assert prop.get("maxItems") == length, f"{tool}.{key}: 应声明 maxItems={length}"


@pytest.mark.parametrize(
    "tool",
    [
        "set_material",
        "set_material_by_region",
        "rotate_gaussians",
        "select_by_mask",
    ],
)
def test_at_least_one_argument_contract_is_declared(tool):
    """运行时要求「至少一个」，schema 不写就只剩模型自己在失败中学习。"""
    assert TOOL_REGISTRY[tool].parameters.get("anyOf"), f"{tool}: 缺少 anyOf 约束"


@pytest.mark.parametrize(
    "tool",
    [
        "translate_gaussians",
        "rotate_gaussians",
        "scale_gaussians",
        "delete_gaussians",
        "duplicate_gaussians",
    ],
)
def test_geometry_tools_declare_selection_source(tool):
    """写工具靠 ensure_selection 取选区：indices 或 use_current_selection 二选一。"""
    branches = TOOL_REGISTRY[tool].parameters.get("anyOf") or []
    declared = {key for branch in branches for key in branch.get("required") or []}
    assert {"indices", "use_current_selection"} <= declared, (
        f"{tool}: 需要声明 indices/use_current_selection 二选一，实际 {sorted(declared)}"
    )


def test_tools_using_ensure_selection_declare_where_the_selection_comes_from():
    """凡是运行时调 ensure_selection 的工具，都必须让模型看到索引/选区从哪来。

    ensure_selection 的行为是：use_current_selection=true 时取当前选区，
    否则必须显式给 args[key]。schema 不表达这一点，模型只能靠失败来学。
    """
    import inspect

    import gsblender_benchmark.core.tools as tools_module

    offenders = []
    for name, spec in _specs():
        fn = getattr(tools_module, name, None)
        if fn is None:
            continue
        source = inspect.getsource(fn)
        if "ensure_selection" not in source:
            continue
        props = spec.parameters.get("properties") or {}
        # ensure_selection(args, key="seeds") 这类重命名也要认。
        keys = set(re.findall(r'ensure_selection\([^)]*key="([a-z_]+)"', source))
        keys |= {k for k in ("indices", "seeds") if k in props}
        has_switch = "use_current_selection" in props
        if not keys:
            offenders.append(f"{name}(无索引字段)")
        elif not has_switch and not spec.parameters.get("anyOf") and not spec.parameters.get("required"):
            # 既没有 use_current_selection 开关，也没在 required/anyOf 里约束，等于没声明。
            offenders.append(f"{name}(无选区开关)")

    assert not offenders, "未向模型声明选区来源的工具: " + ", ".join(offenders)


def test_scope_defaults_are_visible_in_schema():
    """get_stats 默认 asset、get_material 默认 selection —— 默认值必须写进 schema。"""
    assert TOOL_REGISTRY["get_stats"].parameters["properties"]["scope"].get("default") == "asset"
    assert TOOL_REGISTRY["get_material"].parameters["properties"]["scope"].get("default") == "selection"


def test_restore_material_requires_version():
    """version 缺省为 0，而版本 0 几乎必然不存在；不标必填就会让模型漏传。"""
    assert "version" in TOOL_REGISTRY["restore_material"].parameters.get("required", [])


def test_render_view_does_not_require_camera():
    """空 camera 是合法输入（渲染器有自己的默认机位），不能改成必填。"""
    assert not TOOL_REGISTRY["render_view"].parameters.get("required")


def test_tool_name_lists_partition_the_registry():
    read_only = set(READ_ONLY_TOOL_NAMES)
    mutating = set(MUTATING_TOOL_NAMES)

    assert not read_only & mutating, f"同时出现在只读表和写表: {sorted(read_only & mutating)}"
    assert read_only | mutating == set(TOOL_REGISTRY), (
        f"未归类的工具: {sorted(set(TOOL_REGISTRY) - read_only - mutating)}"
    )


def test_mutating_flag_matches_name_lists():
    for name, spec in _specs():
        if name in MUTATING_TOOL_NAMES:
            assert spec.mutating, f"{name}: 在写表里但 spec.mutating=False"
        else:
            assert not spec.mutating, f"{name}: 在只读表里但 spec.mutating=True"


def test_reversibility_flags():
    for name, spec in _specs():
        expected = name not in DESTRUCTIVE_TOOL_NAMES
        assert spec.reversible is expected, f"{name}: reversible 应为 {expected}"


def test_publish_deliverable_is_usable_in_read_only_tasks():
    """交付是只读任务的唯一产出通道，不能被写权限挡掉。"""
    spec = TOOL_REGISTRY["publish_deliverable"]
    assert spec.name in READ_ONLY_TOOL_NAMES
    assert not spec.mutating


def test_legacy_aliases_resolve_to_real_tools():
    for alias, target in LEGACY_ALIASES.items():
        assert target in TOOL_REGISTRY, f"别名 {alias} 指向不存在的工具 {target}"
        assert build_toolset([alias])[alias] is TOOL_REGISTRY[target]


def test_schema_exposes_write_flags():
    """下发的 schema 要带 mutating/reversible，Agent 才能预判代价。"""
    for name in ("delete_gaussians", "set_material"):
        schema = TOOL_REGISTRY[name].schema()
        assert "mutating" in schema
        assert "reversible" in schema


def test_unknown_tool_fails_loudly():
    with pytest.raises(KeyError):
        build_toolset(["no_such_tool"])
