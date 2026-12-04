"""工具层测试：权限、只读、预算、GT 屏蔽、参数校验与选择正确性。"""

from __future__ import annotations

import numpy as np

from gsblender_benchmark.core.session import AgentSession
from gsblender_benchmark.core.task import BenchmarkTask, Constraints
from gsblender_benchmark.core.tools import build_toolset
from tests.helpers import assert_no_ground_truth


def _restricted_session(asset, allowed, **constraints_kwargs):
    constraints = Constraints(allowed_tools=allowed, **constraints_kwargs)
    return AgentSession(task_id="t", asset=asset, tools=build_toolset(allowed), constraints=constraints)


def test_tool_catalog_is_complete():
    tools = build_toolset()
    for name in (
        "describe_asset",
        "select_by_region_name",
        "select_by_bbox",
        "select_by_threshold",
        "set_material",
        "translate_gaussians",
        "delete_gaussians",
        "render_view",
        "rollback",
    ):
        assert name in tools
    assert all(spec.name for spec in tools.values())


def test_disallowed_tool_is_blocked(vase_asset):
    # 任务允许 set_material 但禁止 delete：delete 由 forbidden_tools 显式拒绝
    constraints = Constraints(allowed_tools=None, forbidden_tools=["delete_gaussians"], read_only=False)
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=constraints)
    result = session.call("delete_gaussians", {"use_current_selection": True, "indices": [0]})
    assert not result.ok
    assert result.error_type == "PermissionDenied"
    assert session.stats.blocked_calls == 1


def test_unknown_tool_returns_error_not_crash(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("no_such_tool", {})
    assert not result.ok
    assert "unknown tool" in result.error


def test_read_only_task_rejects_mutating_tools(vase_asset):
    session = _restricted_session(vase_asset, ["set_material"], read_only=True)
    result = session.call("set_material", {"use_current_selection": True, "indices": [0], "metallic": 1.0})
    assert not result.ok
    assert result.error_type == "PermissionDenied"


def test_describe_asset_hides_ground_truth(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("describe_asset", {})
    assert result.ok
    assert_no_ground_truth(result.data)
    assert result.data["available_regions"] == ["body", "handle"]


def test_get_stats_and_query(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    stats = session.call("get_stats", {})
    assert stats.data["count"] == vase_asset.count
    queried = session.call("query_gaussians", {"conditions": {"opacity_gte": 0.9}, "count_only": True})
    assert 0 <= queried.data["count"] <= vase_asset.count


def test_query_with_unknown_attribute_fails_cleanly(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("query_gaussians", {"conditions": {"banana_gte": 0.5}})
    assert not result.ok
    assert "unknown attribute" in result.error


def test_select_by_region_name(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("select_by_region_name", {"names": ["handle"]})
    assert result.ok
    expected = int(np.sum(np.asarray(vase_asset.get("region_ids")) == 1))
    assert result.data["selected"] == expected
    assert session.selection is not None


def test_select_unknown_region_errors(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("select_by_region_name", {"names": ["spout"]})
    assert not result.ok
    assert "match available regions" in result.error


def test_select_by_bbox_and_threshold(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    bbox = session.call("select_by_bbox", {"min": [-2, -2, -2], "max": [2, 2, 2]})
    assert bbox.data["selected"] == vase_asset.count
    thresh = session.call("select_by_threshold", {"attribute": "metallic", "min": 0.9})
    assert 0 < thresh.data["selected"] < vase_asset.count


def test_set_material_validates_ranges(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    session.call("select_by_region_name", {"names": ["handle"]})
    bad = session.call("set_material", {"use_current_selection": True, "roughness": 2.0})
    assert not bad.ok
    bad_albedo = session.call("set_material", {"use_current_selection": True, "albedo": [1.5, 0, 0]})
    assert not bad_albedo.ok
    ok = session.call("set_material", {"use_current_selection": True, "roughness": 0.3, "metallic": 0.9})
    assert ok.ok
    assert ok.version == 1


def test_set_material_requires_selection(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("set_material", {"metallic": 1.0})
    assert not result.ok
    assert "missing" in result.error


def test_set_material_only_touches_selection(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    session.call("select_by_region_name", {"names": ["handle"]})
    before_body = np.asarray(vase_asset.ground_truth_view().get("metallic_gt"))[np.asarray(vase_asset.get("region_ids")) == 0].copy()
    session.call("set_material", {"use_current_selection": True, "metallic": 0.5})
    after = np.asarray(vase_asset.get("metallic"))
    body = np.asarray(vase_asset.get("region_ids")) == 0
    assert np.allclose(after[body], before_body)


def test_geometry_tools_change_positions(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    session.call("select_by_region_name", {"names": ["handle"]})
    before = np.asarray(vase_asset.get("xyz")).copy()
    moved = session.call("translate_gaussians", {"use_current_selection": True, "offset": [0, 0, 0.1]})
    assert moved.ok
    after = np.asarray(vase_asset.get("xyz"))
    selected = session.selection
    others = np.setdiff1d(np.arange(before.shape[0]), selected)
    assert np.allclose(after[selected] - before[selected], np.array([0, 0, 0.1]), atol=1e-6)
    assert np.allclose(after[others], before[others])
    rotated = session.call("rotate_gaussians", {"use_current_selection": True, "rotation_vector": [0, 0, 0.5], "pivot": [0, 0, 0]})
    assert rotated.ok
    scaled = session.call("scale_gaussians", {"use_current_selection": True, "factor": 1.1})
    assert scaled.ok


def test_delete_and_duplicate_change_count(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    n = vase_asset.count
    session.call("select_by_region_name", {"names": ["handle"]})
    duplicated = session.call("duplicate_gaussians", {"use_current_selection": True, "offset": [0, 0, 0.01]})
    assert duplicated.ok
    assert vase_asset.count > n
    grown = vase_asset.count
    session.call("select_by_region_name", {"names": ["handle"]})
    deleted = session.call("delete_gaussians", {"use_current_selection": True})
    assert deleted.ok
    assert vase_asset.count < grown
    assert vase_asset.get("region_names").tolist() == ["body", "handle"]


def test_delete_whole_asset_refused(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("delete_gaussians", {"indices": list(range(vase_asset.count))})
    assert not result.ok
    assert "whole asset" in result.error


def test_out_of_range_indices_error(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    result = session.call("select_by_threshold", {"attribute": "opacity", "min": -1, "max": 2})
    assert result.ok
    bad = session.call("set_material", {"indices": [vase_asset.count + 5], "metallic": 1.0})
    assert not bad.ok
    assert "out of range" in bad.error


def test_tool_budget_enforced(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None, max_tool_calls=2)
    assert session.call("describe_asset", {}).ok
    assert session.call("get_stats", {}).ok
    blocked = session.call("get_stats", {})
    assert not blocked.ok
    assert blocked.error_type == "BudgetExceeded"


def test_observation_budget_enforced(vase_asset):
    from gsblender_benchmark.core.render import NumpyRenderer

    session = AgentSession(
        task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None, renderer=NumpyRenderer(), max_observations=1
    )
    first = session.call("render_view", {})
    assert first.ok
    second = session.call("render_view", {})
    assert not second.ok
    assert second.error_type == "BudgetExceeded"


def test_deadline_exceeded(vase_asset):
    import time as _time

    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None, deadline=_time.time() - 1)
    result = session.call("describe_asset", {})
    assert not result.ok
    assert result.error_type == "BudgetExceeded"


def test_rollback_restores_version(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    original = np.asarray(vase_asset.get("metallic")).copy()
    session.call("select_by_region_name", {"names": ["handle"]})
    session.call("set_material", {"use_current_selection": True, "metallic": 0.1})
    assert not np.allclose(np.asarray(vase_asset.get("metallic")), original)
    restored = session.call("rollback", {"version": 0})
    assert restored.ok
    assert np.allclose(np.asarray(vase_asset.get("metallic")), original)


def test_render_view_returns_image_not_in_result_payload(vase_asset):
    from gsblender_benchmark.core.render import NumpyRenderer

    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None, renderer=NumpyRenderer())
    result = session.call("render_view", {"camera": {"position": [0, -3, 0.5]}})
    assert result.ok
    assert "image" not in result.data
    assert result.data["image_shape"] == [48, 48, 3]
    assert session.last_observation is not None and session.last_observation.image is not None


def test_session_records_state_versions(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    session.call("select_by_region_name", {"names": ["handle"]})
    session.call("set_material", {"use_current_selection": True, "roughness": 0.1})
    session.call("set_material", {"use_current_selection": True, "roughness": 0.2})
    versions = [c.result.version for c in session.calls if c.ok]
    assert versions[-2] < versions[-1]


def test_record_counts_recoverable_failures(vase_asset):
    session = AgentSession(task_id="t", asset=vase_asset, tools=build_toolset(), constraints=None)
    session.call("select_by_region_name", {"names": ["nope"]})  # 失败
    session.call("select_by_region_name", {"names": ["handle"]})  # 重试成功
    record = session.finish()
    assert record.recoverable_failures == 1
    assert record.recovered_failures == 1


def test_legacy_alias_still_available(vase_asset):
    tools = build_toolset(["select_by_region_id"])
    assert "select_by_region_id" in tools
    session = AgentSession(task_id="t", asset=vase_asset, tools=tools, constraints=None)
    result = session.call("select_by_region_id", {"names": ["handle"]})
    assert result.ok


def test_default_task_permissions_allow_readonly_tools(vase_asset):
    task = BenchmarkTask.from_dict(
        {
            "task_id": "perm_001",
            "category": "understanding",
            "asset_id": "demo_vase",
            "representation": "3DGS",
            "input": {"instruction": "x"},
            "evaluation": {"evaluator": "gaussian_selection"},
            "constraints": {"read_only": True},
        }
    )
    session = AgentSession(task_id=task.task_id, asset=vase_asset, tools=build_toolset(), constraints=task.constraints)
    assert session.call("describe_asset", {}).ok
    result = session.call("set_material", {"indices": [0], "metallic": 1.0})
    assert isinstance(result.error_type, str)
    assert result.error_type == "PermissionDenied"
