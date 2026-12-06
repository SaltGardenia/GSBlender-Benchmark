"""任务 Schema、加载、GT 隔离与数据划分测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gsblender_benchmark.core.task import BenchmarkTask, Category, Constraints, TaskInput
from gsblender_benchmark.core.validation import (
    TaskValidator,
    ValidationError,
    load_task,
    load_task_schema,
    load_tasks,
)
from tests.helpers.gt_isolation import assert_no_ground_truth

BASE = {
    "task_id": "unit_understanding_001",
    "category": "structured",
    "asset_id": "demo_vase",
    "representation": "3DGS",
    "input": {"instruction": "find the handle"},
    "constraints": {"read_only": True, "target_regions": ["handle"]},
    "expected_output": {"type": "gaussian_selection"},
    "evaluation": {"evaluator": "gaussian_selection", "primary_metric": "iou", "pass_threshold": 0.5},
    "ground_truth": {"region_keys": ["handle"]},
}


def _write(tmp_path: Path, data: dict, name: str = "task.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_schema_file_is_valid_json_schema():
    schema = load_task_schema()
    assert schema["$schema"].startswith("https://json-schema.org/")
    assert "ground_truth" in schema["properties"]


@pytest.mark.parametrize("use_jsonschema", [True, False])
def test_valid_task_passes_both_validators(tmp_path: Path, use_jsonschema: bool):
    validator = TaskValidator(use_jsonschema=use_jsonschema)
    result = validator.validate(BASE)
    assert result.valid, result.errors


@pytest.mark.parametrize("use_jsonschema", [True, False])
def test_missing_fields_fail(tmp_path: Path, use_jsonschema: bool):
    validator = TaskValidator(use_jsonschema=use_jsonschema)
    broken = {k: v for k, v in BASE.items() if k != "evaluation"}
    result = validator.validate(broken)
    assert not result.valid
    assert any("evaluation" in e for e in result.errors)


def test_unknown_category_fails():
    result = TaskValidator().validate({**BASE, "category": "dancing"})
    assert not result.valid


def test_legacy_category_and_difficulty_are_mapped():
    """旧版四类 / easy-medium-hard 仍能加载，但映射到生产类别与 A/S 难度。"""
    task = BenchmarkTask.from_dict({**BASE, "category": "understanding", "difficulty": "hard"})
    assert task.category is Category.STRUCTURED
    assert task.difficulty.value == "S"
    assert TaskValidator().validate({**BASE, "difficulty": "easy"}).valid


def test_production_variant_and_spec_id_roundtrip():
    task = BenchmarkTask.from_dict({**BASE, "variant": "noisy", "spec_id": "P04", "difficulty": "S"})
    payload = task.to_dict()
    assert payload["variant"] == "noisy"
    assert payload["spec_id"] == "P04"
    assert payload["difficulty"] == "S"
    assert BenchmarkTask.from_dict(payload).variant.value == "noisy"
    assert task.agent_view().to_dict()["variant"] == "noisy"
    with pytest.raises(ValueError):
        BenchmarkTask.from_dict({**BASE, "variant": "sprinkles"})


def test_min_tool_calls_enforces_composite_tasks():
    """生产任务不能一次工具调用完成：min_tool_calls < 2 直接判非法。"""
    data = {**BASE, "ground_truth": {"region_keys": ["handle"], "min_tool_calls": 1}}
    assert not TaskValidator().validate(data).valid
    data["ground_truth"]["min_tool_calls"] = 3
    assert TaskValidator().validate(data).valid


def test_ground_truth_leak_in_input_is_rejected():
    leaky = {**BASE, "input": {**BASE["input"], "albedo": [1, 0, 0]}}
    result = TaskValidator().validate(leaky)
    assert not result.valid
    assert any("leakage" in e for e in result.errors)


def test_ground_truth_leak_in_nested_input_is_rejected():
    leaky = {**BASE, "input": {**BASE["input"], "hints": {"answer": "the metal part"}}}
    result = TaskValidator().validate(leaky)
    assert not result.valid


def test_ground_truth_leak_in_expected_output_is_rejected():
    leaky = {**BASE, "expected_output": {"type": "gaussian_selection", "material_gt": [0.9]}}
    result = TaskValidator().validate(leaky)
    assert not result.valid


def test_target_material_is_allowed_in_input():
    data = {
        **BASE,
        "category": "editing",
        "input": {**BASE["input"], "expected_material": {"albedo": [0.5, 0.5, 0.5], "metallic": 1.0}},
    }
    result = TaskValidator().validate(data)
    assert result.valid, result.errors


def test_load_task_and_fingerprint(tmp_path: Path):
    path = _write(tmp_path, BASE)
    task = load_task(path)
    assert task.task_id == BASE["task_id"]
    assert task.category is Category.STRUCTURED
    assert task.constraints.read_only is True
    assert task.fingerprint == load_task(path).fingerprint
    changed = {**BASE, "input": {**BASE["input"], "instruction": "different"}}
    assert load_task(_write(tmp_path, changed, "b.json")).fingerprint != task.fingerprint


def test_load_task_raises_on_leak(tmp_path: Path):
    leaky = {**BASE, "input": {**BASE["input"], "metallic": 1.0}}
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, leaky))


def test_load_tasks_collects_errors_in_non_strict_mode(tmp_path: Path):
    good = _write(tmp_path, BASE, "good.json")
    bad = _write(tmp_path, {**BASE, "task_id": "x"}, "bad.json")  # task_id too short
    tasks, failures = load_tasks([good, bad], strict=False)
    assert len(tasks) == 1
    assert len(failures) == 1


def test_duplicate_task_ids_rejected(tmp_path: Path):
    a = _write(tmp_path, BASE, "a.json")
    b = _write(tmp_path, BASE, "b.json")
    tasks, failures = load_tasks([a, b], strict=False)
    assert len(tasks) == 1
    assert any("duplicate" in str(f) for f in failures)


def test_agent_view_has_no_ground_truth():
    task = BenchmarkTask.from_dict(BASE)
    view = task.agent_view().to_dict()
    assert_no_ground_truth(view)
    assert "ground_truth" not in view
    assert view["constraints"]["target_regions"] == ["handle"]


def test_multiple_tasks_share_asset():
    t1 = BenchmarkTask.from_dict({**BASE, "task_id": "same_asset_001"})
    t2 = BenchmarkTask.from_dict({**BASE, "task_id": "same_asset_002"})
    assert t1.asset_id == t2.asset_id
    assert t1.fingerprint != t2.fingerprint


def test_weight_and_difficulty_validation():
    task = BenchmarkTask.from_dict({**BASE, "weight": 2.5, "difficulty": "hard"})
    assert task.weight == 2.5
    assert task.difficulty.value == "S"
    with pytest.raises(ValueError):
        BenchmarkTask.from_dict({**BASE, "weight": -1})


def test_constraints_tool_permissions():
    c = Constraints(allowed_tools=["describe_asset"], forbidden_tools=["delete_gaussians"])
    assert c.tool_allowed("describe_asset")
    assert not c.tool_allowed("set_material")
    assert not c.tool_allowed("delete_gaussians")
    open_c = Constraints()
    assert open_c.tool_allowed("anything")


def test_task_input_roundtrip_keeps_extra_fields():
    inp = TaskInput.from_dict({"instruction": "x", "expected_material": {"metallic": 1.0}, "note": "hi"})
    out = inp.to_dict()
    assert out["expected_material"] == {"metallic": 1.0}
    assert out["note"] == "hi"


def test_splits_detect_leakage():
    from gsblender_benchmark.datasets.loader import Splits

    splits = Splits(train=["a"], test=["a", "b"])
    errors = splits.validate()
    assert any("both" in e for e in errors)


def test_holdout_must_be_in_test():
    from gsblender_benchmark.datasets.loader import Splits

    splits = Splits(train=["a"], test=["a"], holdout={"unseen_objects": ["b"]})
    assert any("must belong to the test split" in e for e in splits.validate())


def test_repo_tasks_are_all_valid():
    from gsblender_benchmark.datasets.loader import Dataset

    dataset = Dataset.load(root=Path(__file__).resolve().parents[2])
    assert not dataset.task_errors
    assert len(dataset.tasks) >= 21
    assert not dataset.splits.validate()
