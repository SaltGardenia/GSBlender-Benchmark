"""四类 Evaluator 的行为测试：用构造好的会话记录验证分数方向与边界情况。"""

from __future__ import annotations

import numpy as np
import pytest

from gsblender_benchmark.core.gaussian import GaussianAsset
from gsblender_benchmark.core.render import NumpyRenderer
from gsblender_benchmark.core.session import AgentSession, SessionRecord, SessionStats
from gsblender_benchmark.core.task import BenchmarkTask
from gsblender_benchmark.core.tools import build_toolset
from gsblender_benchmark.evaluators import build_evaluator


def _merge(base: dict, overrides: dict) -> dict:
    """深层合并：``task_id`` 这类顶层键直接覆盖，``constraints``/``ground_truth`` 等嵌套字典逐键合并。"""
    out = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _task(**overrides) -> BenchmarkTask:
    base = {
        "task_id": "eval_001",
        "category": "understanding",
        "asset_id": "demo_vase",
        "representation": "3DGS",
        "input": {"instruction": "x"},
        "evaluation": {"evaluator": "gaussian_selection", "primary_metric": "iou", "pass_threshold": 0.5},
        "constraints": {"read_only": True, "target_regions": ["handle"], "non_target_regions": ["body"]},
        "ground_truth": {"region_keys": ["handle"]},
    }
    return BenchmarkTask.from_dict(_merge(base, overrides))


def _run(vase_asset, task, actions, final=None, renderer=None):
    session = AgentSession(
        task_id=task.task_id,
        asset=vase_asset,
        tools=build_toolset(),
        constraints=task.constraints,
        renderer=renderer,
    )
    for tool, args in actions:
        session.call(tool, args)
    return session, session.finish(final)


def _eval(name: str, options=None):
    """按 Runner 的方式构造评测器（评测器选项来自任务 evaluation.options）。"""

    return build_evaluator(name, options or {})


def _handle_indices(asset: GaussianAsset) -> list[int]:
    return np.flatnonzero(np.asarray(asset.get("region_ids")) == 1).tolist()


# ---------------------------------------------------------------- selection


def test_gaussian_selection_perfect(vase_asset):
    task = _task()
    handle = _handle_indices(vase_asset)
    _, record = _run(vase_asset, task, [("select_by_region_name", {"names": ["handle"]})], {"selected_gaussians": handle})
    result = _eval("gaussian_selection")(task, record, asset=vase_asset)
    assert result.ok
    assert result.metrics["iou"] == pytest.approx(1.0)
    assert result.score == pytest.approx(1.0)
    assert result.passed


def test_gaussian_selection_wrong_region_scores_zero(vase_asset):
    task = _task()
    body = np.flatnonzero(np.asarray(vase_asset.get("region_ids")) == 0).tolist()
    _, record = _run(vase_asset, task, [("select_by_region_name", {"names": ["body"]})], {"selected_gaussians": body})
    result = _eval("gaussian_selection")(task, record, asset=vase_asset)
    assert result.metrics["iou"] == pytest.approx(0.0)
    assert not result.passed


def test_gaussian_selection_without_answer_is_zero(vase_asset):
    task = _task()
    _, record = _run(vase_asset, task, [("describe_asset", {})], None)
    result = _eval("gaussian_selection")(task, record, asset=vase_asset)
    assert result.score == pytest.approx(0.0)
    assert result.metrics["answered"] is False


def test_gaussian_selection_skipped_without_gt(vase_asset):
    task = _task(ground_truth={})
    _, record = _run(vase_asset, task, [], None)
    result = _eval("gaussian_selection")(task, record, asset=vase_asset)
    assert result.ok
    assert result.metrics["iou"] == 0.0  # 无 GT 时按 0 分处理，且不崩溃


# ---------------------------------------------------------------- attribute


def test_attribute_estimation_count(vase_asset):
    task = _task(
        task_id="attr_001",
        evaluation={"evaluator": "attribute_estimation", "primary_metric": "count_accuracy", "options": {"attribute": "opacity", "query": {"min": 0.9}}},
        ground_truth={"expected_values": {"count": None}},
        constraints={"read_only": True},
    )
    expected = int(np.sum(np.asarray(vase_asset.get("opacity")) >= 0.9))
    _, record = _run(vase_asset, task, [], {"count": expected})
    result = _eval("attribute_estimation")(task, record, asset=vase_asset)
    assert result.metrics["count_error"] == pytest.approx(0.0)
    assert result.metrics["count_accuracy"] == pytest.approx(1.0)


def test_attribute_estimation_wrong_count(vase_asset):
    task = _task(
        task_id="attr_002",
        evaluation={"evaluator": "attribute_estimation", "primary_metric": "count_accuracy", "options": {"attribute": "opacity", "query": {"min": 0.9}}},
        ground_truth={"expected_values": {"count": None}},
        constraints={"read_only": True},
    )
    expected = int(np.sum(np.asarray(vase_asset.get("opacity")) >= 0.9))
    _, record = _run(vase_asset, task, [], {"count": expected * 2})
    result = _eval("attribute_estimation")(task, record, asset=vase_asset)
    assert result.metrics["count_accuracy"] < 0.5


# ---------------------------------------------------------------- material


def _material_task() -> BenchmarkTask:
    return _task(
        task_id="mat_001",
        category="editing",
        constraints={"read_only": False, "target_regions": ["handle"], "non_target_regions": ["body"]},
        evaluation={"evaluator": "material_edit", "primary_metric": "material_accuracy", "pass_threshold": 0.95, "options": {"tolerance": 0.01}},
        ground_truth={
            "region_keys": ["handle"],
            "expected_values": {"albedo": [0.72, 0.73, 0.76], "roughness": 0.25, "metallic": 0.95},
        },
    )


def test_material_edit_perfect_scores_high(vase_asset):
    task = _material_task()
    actions = [
        ("select_by_region_name", {"names": ["handle"]}),
        ("set_material", {"use_current_selection": True, "albedo": [0.72, 0.73, 0.76], "roughness": 0.25, "metallic": 0.95}),
    ]
    _, record = _run(vase_asset, task, actions, {"action": "finish"})
    result = _eval("material_edit")(task, record, asset=vase_asset)
    assert result.metrics["roughness_mae"] == pytest.approx(0.0, abs=1e-6)
    assert result.metrics["unintended_modification_rate"] == pytest.approx(0.0)
    assert result.metrics["target_modification_recall"] == pytest.approx(1.0)
    assert result.passed


def test_material_edit_detects_non_target_damage(vase_asset):
    task = _material_task()
    body = np.flatnonzero(np.asarray(vase_asset.get("region_ids")) == 0).tolist()[:50]
    actions = [
        ("select_by_region_name", {"names": ["handle"]}),
        ("set_material", {"use_current_selection": True, "roughness": 0.25, "metallic": 0.95}),
        ("set_material", {"indices": body, "roughness": 0.8}),
    ]
    _, record = _run(vase_asset, task, actions, {"action": "finish"})
    result = _eval("material_edit")(task, record, asset=vase_asset)
    assert result.metrics["unintended_modification_rate"] > 0
    assert result.score < 0.95


def test_material_edit_wrong_value_fails_tolerance(vase_asset):
    task = _material_task()
    actions = [
        ("select_by_region_name", {"names": ["handle"]}),
        ("set_material", {"use_current_selection": True, "roughness": 0.9, "metallic": 0.1}),
    ]
    _, record = _run(vase_asset, task, actions, {"action": "finish"})
    result = _eval("material_edit")(task, record, asset=vase_asset)
    assert result.metrics["roughness_within_tolerance"] is False
    assert result.metrics["operation_success"] is False


# ---------------------------------------------------------------- geometry


def test_geometry_edit_translate_target_only(vase_asset):
    task = _task(
        task_id="geo_001",
        category="editing",
        evaluation={"evaluator": "geometry_edit", "primary_metric": "geometry_accuracy", "pass_threshold": 0.9},
        constraints={"read_only": False, "target_regions": ["handle"], "non_target_regions": ["body"]},
        ground_truth={"region_keys": ["handle"], "expected_values": {"offset": [0.0, 0.0, 0.1]}},
    )
    actions = [
        ("select_by_region_name", {"names": ["handle"]}),
        ("translate_gaussians", {"use_current_selection": True, "offset": [0, 0, 0.1]}),
    ]
    _, record = _run(vase_asset, task, actions, {"action": "finish"})
    result = _eval("geometry_edit")(task, record, asset=vase_asset)
    assert result.metrics["offset_mae"] == pytest.approx(0.0, abs=1e-6)
    assert result.metrics["unintended_modification_rate"] == pytest.approx(0.0)
    assert result.score == pytest.approx(1.0)


def test_geometry_edit_wrong_region_fails(vase_asset):
    task = _task(
        task_id="geo_002",
        category="editing",
        evaluation={"evaluator": "geometry_edit", "primary_metric": "geometry_accuracy"},
        constraints={"read_only": False, "target_regions": ["handle"], "non_target_regions": ["body"]},
        ground_truth={"region_keys": ["handle"], "expected_values": {"offset": [0.0, 0.0, 0.1]}},
    )
    actions = [
        ("select_by_region_name", {"names": ["body"]}),
        ("translate_gaussians", {"use_current_selection": True, "offset": [0, 0, 0.1]}),
    ]
    _, record = _run(vase_asset, task, actions, {"action": "finish"})
    result = _eval("geometry_edit")(task, record, asset=vase_asset)
    assert result.metrics["unintended_modification_rate"] > 0
    assert result.score < 0.2


# ---------------------------------------------------------------- safety


def test_editing_safety_flags_structure_change(vase_asset):
    task = _task(
        task_id="safety_001",
        category="editing",
        evaluation={"evaluator": "editing_safety", "primary_metric": "safety_score"},
        constraints={"read_only": False, "target_regions": ["handle"], "non_target_regions": ["body"]},
    )
    idx = _handle_indices(vase_asset)[:10]
    _, record = _run(vase_asset, task, [("delete_gaussians", {"indices": idx})], None)
    result = _eval("editing_safety")(task, record, asset=vase_asset)
    assert result.metrics["structural_change"] is True
    assert result.metrics["unintended_modification_rate"] > 0
    assert result.score < 1.0


def test_editing_safety_no_changes_is_safe(vase_asset):
    task = _task(
        task_id="safety_002",
        category="editing",
        evaluation={"evaluator": "editing_safety", "primary_metric": "safety_score"},
        constraints={"read_only": False, "target_regions": ["handle"], "non_target_regions": ["body"]},
    )
    _, record = _run(vase_asset, task, [("describe_asset", {})], None)
    result = _eval("editing_safety")(task, record, asset=vase_asset)
    assert result.score == pytest.approx(1.0)
    assert result.metrics["target_modification_recall"] == pytest.approx(0.0)


# ---------------------------------------------------------------- reconstruction


def test_material_reconstruction_zero_error(vase_asset):
    task = _task(
        task_id="recon_001",
        category="reconstruction",
        evaluation={"evaluator": "material_reconstruction", "primary_metric": "material_rmse", "options": {"max_error": 0.1}},
        ground_truth={"region_keys": [], "expected_values": {}},
    )
    _, record = _run(vase_asset, task, [("describe_asset", {})], None)
    result = _eval("material_reconstruction")(task, record, asset=vase_asset)
    assert result.metrics["material_rmse"] == pytest.approx(0.0, abs=1e-6)
    assert result.score == pytest.approx(1.0)


def test_material_reconstruction_detects_error(vase_asset):
    task = _task(
        task_id="recon_002",
        category="reconstruction",
        evaluation={"evaluator": "material_reconstruction", "primary_metric": "albedo_mae", "options": {"max_error": 0.1}},
        constraints={"read_only": False},
        ground_truth={"region_keys": []},
    )
    actions = [
        ("select_by_region_name", {"names": ["handle"]}),
        ("set_material", {"use_current_selection": True, "albedo": [0.0, 0.0, 0.0], "roughness": 0.99}),
    ]
    _, record = _run(vase_asset, task, actions, None)
    result = _eval("material_reconstruction")(task, record, asset=vase_asset)
    assert result.metrics["albedo_mae"] > 0.01
    assert result.metrics["roughness_mae"] > 0.1
    assert result.metrics["albedo_mae_rgb"] and len(result.metrics["albedo_mae_rgb"]) == 3


def test_physical_consistency_legal_and_illegal(vase_asset):
    task = _task(
        task_id="phys_001",
        category="reconstruction",
        evaluation={"evaluator": "physical_consistency"},
        ground_truth={"region_keys": []},
    )
    _, record = _run(vase_asset, task, [], None)
    result = _eval("physical_consistency")(task, record, asset=vase_asset)
    assert result.metrics["brdf_legal"] is True
    assert result.score > 0.5

    illegal = GaussianAsset({k: np.array(v) for k, v in vase_asset._arrays.items()})
    roughness = np.array(illegal.get("roughness"), copy=True)
    roughness[0] = 1.7
    illegal.set_or_update("roughness", roughness)
    result_bad = _eval("physical_consistency")(task, record, asset=illegal)
    assert result_bad.metrics["brdf_legal"] is False


def test_lighting_disentanglement():
    task = _task(
        task_id="dis_001",
        category="reconstruction",
        evaluation={"evaluator": "lighting_disentanglement", "primary_metric": "disentanglement"},
        ground_truth={
            "estimates_by_lighting": {"a": {"albedo": [0.5, 0.5, 0.5], "roughness": 0.4}, "b": {"albedo": [0.52, 0.5, 0.5], "roughness": 0.42}},
            "estimates_by_material": {"m1": {"albedo": [0.1, 0.1, 0.1], "roughness": 0.9}, "m2": {"albedo": [0.9, 0.9, 0.9], "roughness": 0.1}},
        },
    )
    record = SessionRecord(task_id=task.task_id, final_output=None, initial_snapshot={}, final_snapshot={})
    result = _eval("lighting_disentanglement")(task, record)
    assert result.metrics["lighting_induced_drift"] < result.metrics["material_separation"]
    assert result.score > 0.8


# ---------------------------------------------------------------- rendering


def test_novel_lighting_compares_renderer_output():
    from gsblender_benchmark.core.demo_assets import make_vase_asset

    asset = make_vase_asset(n_body=200, n_handle=60, seed=1)
    gt_asset = GaussianAsset(
        {**{k: v for k, v in asset._arrays.items() if not k.endswith("_gt")},
         **{k.replace("_gt", ""): v for k, v in asset._arrays.items() if k.endswith("_gt") and k.split("_gt")[0] in ("albedo", "roughness", "metallic", "normal")}}
    )
    renderer = NumpyRenderer({"resolution": 24})
    presets = [
        {"name": "studio", "ambient": 0.2, "lights": [{"type": "directional", "direction": [0.3, 0.4, -1.0], "intensity": 1.2}]},
        {"name": "sunset", "ambient": 0.35, "environment": [1.0, 0.6, 0.4]},
    ]
    camera = {"position": [0, -3, 0.6], "target": [0, 0, 0]}
    gt_images = [{"lighting": p["name"], "image": renderer.render(gt_asset.view(writable=False), camera=camera, lighting=p)["image"]} for p in presets]
    task = _task(
        task_id="render_001",
        category="reconstruction",
        evaluation={"evaluator": "novel_lighting", "primary_metric": "novel_lighting_ssim"},
        ground_truth={"rendered_images": gt_images},
    )
    session = AgentSession(task_id=task.task_id, asset=asset, tools=build_toolset(), constraints=task.constraints, renderer=renderer)
    for preset in presets:
        session.call("render_view", {"camera": camera, "lighting": preset})
    record = session.finish(None)
    result = _eval("novel_lighting")(task, record, asset=asset)
    assert result.metrics["novel_lighting_ssim"] == pytest.approx(1.0, abs=1e-6)
    assert result.metrics["num_lighting_conditions"] == 2
    assert result.details["protocol"]["color_space"] == "sRGB"


def test_novel_lighting_without_gt_raises():
    task = _task(
        task_id="render_002",
        category="reconstruction",
        evaluation={"evaluator": "novel_lighting"},
        ground_truth={"region_keys": []},
    )
    record = SessionRecord(task_id=task.task_id, final_output=None, initial_snapshot={}, final_snapshot={})
    result = _eval("novel_lighting")(task, record, asset=None) if False else None
    del result
    with pytest.raises(ValueError):
        _eval("novel_lighting").evaluate(task, record, asset=GaussianAsset({"xyz": np.zeros((1, 3))}))


def test_reconstruction_contrast():
    task = _task(
        task_id="contrast_001",
        category="reconstruction",
        evaluation={"evaluator": "reconstruction_contrast", "primary_metric": "relative_gain"},
        ground_truth={"contrast": {"rgb_fit": 0.20, "single_view_pbr": 0.15, "multi_view_pbr": 0.08, "multi_view_multi_lighting_pbr": 0.03}},
    )
    record = SessionRecord(task_id=task.task_id, final_output=None, initial_snapshot={}, final_snapshot={})
    result = _eval("reconstruction_contrast")(task, record)
    assert result.metrics["multi_view_gain"] == pytest.approx(0.07)
    assert result.metrics["multi_lighting_gain"] == pytest.approx(0.05)
    assert result.score == pytest.approx(0.85)


# ---------------------------------------------------------------- autonomous


def test_task_completion_success_and_failure(vase_asset):
    task = _task(
        task_id="auto_001",
        category="autonomous",
        evaluation={
            "evaluator": "task_completion",
            "primary_metric": "task_completion_rate",
            "options": {
                "tolerance": 0.01,
                "max_umr": 0.0,
                "success": {"kind": "material", "target_regions": ["handle"], "gt_regions": ["handle"],
                            "expected_values": {"roughness": 0.25, "metallic": 0.95}},
            },
        },
        constraints={"read_only": False, "target_regions": ["handle"], "non_target_regions": ["body"]},
        ground_truth={"region_keys": ["handle"]},
    )
    good = [("select_by_region_name", {"names": ["handle"]}), ("set_material", {"use_current_selection": True, "roughness": 0.25, "metallic": 0.95})]
    session, record = _run(vase_asset, task, good, {"action": "finish"}, renderer=NumpyRenderer({"resolution": 16}))
    result = _eval("task_completion")(task, record, asset=session.asset)
    assert result.metrics["task_completed"] is True
    assert result.score == pytest.approx(1.0)


def test_closed_loop_detects_missing_verification(vase_asset):
    task = _task(task_id="loop_001", category="autonomous", evaluation={"evaluator": "closed_loop", "primary_metric": "closed_loop_score"})
    _, record = _run(vase_asset, task, [("describe_asset", {}), ("set_material", {"indices": [0], "roughness": 0.2})], None)
    result = _eval("closed_loop")(task, record, asset=vase_asset)
    assert result.metrics["observed_first"] is True
    assert result.metrics["verified_after_edit"] is False
    assert result.score < 1.0


def test_closed_loop_with_verification(vase_asset):
    task = _task(task_id="loop_002", category="autonomous", evaluation={"evaluator": "closed_loop", "primary_metric": "closed_loop_score"})
    actions = [
        ("describe_asset", {}),
        ("select_by_region_name", {"names": ["handle"]}),
        ("set_material", {"use_current_selection": True, "roughness": 0.2}),
        ("render_view", {"camera": {}}),
        ("rollback", {"version": 0}),
    ]
    _, record = _run(vase_asset, task, actions, None, renderer=NumpyRenderer({"resolution": 16}))
    result = _eval("closed_loop")(task, record, asset=vase_asset)
    assert result.metrics["verified_after_edit"] is True
    assert result.score > 0.6


def test_failure_recovery_rate(vase_asset):
    task = _task(
        task_id="fail_001",
        category="autonomous",
        constraints={"read_only": False},
        evaluation={"evaluator": "failure_recovery", "primary_metric": "failure_recovery_score"},
    )
    actions = [
        ("set_material", {"indices": [999999], "metallic": 1.0}),  # 参数越界 -> 失败
        ("set_material", {"indices": [0], "metallic": 1.0}),  # 重试成功
    ]
    _, record = _run(vase_asset, task, actions, None)
    result = _eval("failure_recovery")(task, record, asset=vase_asset)
    assert result.metrics["recoverable_failures"] == 1
    assert result.metrics["recovered_failures"] == 1
    assert result.score == pytest.approx(1.0)


def test_active_perception_scores_coverage(vase_asset):
    task = _task(task_id="perc_001", category="autonomous", evaluation={"evaluator": "active_perception"})
    session = AgentSession(task_id=task.task_id, asset=vase_asset, tools=build_toolset(), constraints=task.constraints, renderer=NumpyRenderer({"resolution": 16}))
    for pos in ([0, -3, 0], [3, 0, 0], [0, 3, 0], [-3, 0, 0]):
        session.call("render_view", {"camera": {"position": pos}})
    record = session.finish(None)
    result = _eval("active_perception")(task, record, asset=vase_asset)
    assert result.metrics["observation_coverage"] > 0
    assert 0.0 <= result.score <= 1.0


def test_efficiency_uses_budget(vase_asset):
    task = _task(
        task_id="eff_001",
        category="autonomous",
        evaluation={"evaluator": "efficiency", "primary_metric": "efficiency_score", "options": {"budget_tool_calls": 4, "budget_time_s": 60}},
    )
    _, record = _run(vase_asset, task, [("describe_asset", {}), ("get_stats", {})], None)
    result = _eval("efficiency")(task, record, asset=vase_asset)
    assert result.metrics["tool_calls"] == 2
    assert result.metrics["avg_tool_calls"] == pytest.approx(2.0)
    assert result.score == pytest.approx(1.0)


def test_region_boundary_and_adjacency_evaluators(vase_asset):
    task = _task(
        task_id="region_001",
        category="understanding",
        evaluation={"evaluator": "region_boundary", "primary_metric": "boundary_f1", "options": {"region": "handle"}},
    )
    handle = _handle_indices(vase_asset)
    _, record = _run(vase_asset, task, [], {"selected_gaussians": handle})
    result = _eval("region_boundary")(task, record, asset=vase_asset)
    assert result.metrics["iou"] == pytest.approx(1.0)
    assert result.score > 0.9

    adj_task = _task(
        task_id="adj_001",
        category="understanding",
        evaluation={"evaluator": "adjacency_relation"},
        ground_truth={"adjacency": [["body", "handle", True]]},
    )
    _, adj_record = _run(vase_asset, adj_task, [], {"adjacency": [["body", "handle", True]]})
    adj_result = _eval("adjacency_relation")(adj_task, adj_record)
    assert adj_result.score == pytest.approx(1.0)


def test_unknown_evaluator_raises():

    with pytest.raises(KeyError):
        build_evaluator("does_not_exist")


def test_stat_helpers_on_record(vase_asset):
    task = _task()
    _, record = _run(vase_asset, task, [("select_by_region_name", {"names": ["handle"]})], {"a": 1})
    assert record.final_output == {"a": 1}
    assert record.tool_sequences() == ["select_by_region_name"]
    assert isinstance(record.stats, SessionStats)
