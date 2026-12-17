"""外部运行评测桥、资产交换、契约与证据门槛的回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gsblender_benchmark.agents.contract_source import ContractToolSource, load_contract
from gsblender_benchmark.core.assets import AssetEntry, AssetLibrary
from gsblender_benchmark.core.exchange import (
    AssetAlignmentError,
    export_external_asset,
    load_external_asset,
    merge_ground_truth,
)
from gsblender_benchmark.core.gaussian import AssetMetadata, GaussianAsset, save_asset_npz
from gsblender_benchmark.core.task import BenchmarkTask, effective_budget
from gsblender_benchmark.ingest.external_run import evaluate_external_run
from gsblender_benchmark.ingest.report import summarize_external
from gsblender_benchmark.ingest.trace_adapter import parse_trace


def _asset(count: int = 20) -> GaussianAsset:
    rng = np.random.default_rng(7)
    n = count
    region_ids = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=np.int32)
    arrays = {
        "xyz": rng.normal(size=(n, 3)).astype(np.float32),
        "albedo": np.tile(np.array([0.2, 0.2, 0.2], dtype=np.float32), (n, 1)),
        "roughness": np.full(n, 0.8, dtype=np.float32),
        "metallic": np.zeros(n, dtype=np.float32),
        "opacity": np.ones(n, dtype=np.float32),
        "scale": np.full((n, 3), 0.01, dtype=np.float32),
        "rotation": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        "sh": np.zeros((n, 1, 3), dtype=np.float32),
        "region_ids": region_ids,
        "region_names": np.array(["body", "handle"]),
        "region_ids_gt": region_ids,
        "region_names_gt": np.array(["body", "handle"]),
        "material_region_ids_gt": region_ids,
        "material_region_names_gt": np.array(["body", "handle"]),
        "albedo_gt": np.tile(np.array([0.2, 0.2, 0.2], dtype=np.float32), (n, 1)),
        "roughness_gt": np.full(n, 0.8, dtype=np.float32),
        "metallic_gt": np.zeros(n, dtype=np.float32),
    }
    return GaussianAsset(arrays, AssetMetadata("demo_asset", representation="3DGS", renderer="numpy"))


def _task(
    *,
    evidence: dict | None = None,
    deliverables: list[str] | None = None,
    toolset_profile: str = "benchmark-24",
) -> BenchmarkTask:
    return BenchmarkTask.from_dict(
        {
            "task_id": "demo_task",
            "spec_id": "P08",
            "category": "material",
            "asset_id": "demo_asset",
            "representation": "3DGS",
            "input": {"instruction": "change body", "deliverables": deliverables or ["materials", "report"]},
            "constraints": {
                "target_regions": ["body"],
                "non_target_regions": ["handle"],
                "max_tool_calls": 10,
                "time_limit_s": 10,
                "toolset_profile": toolset_profile,
            },
            "evaluation": {
                "evaluator": "material_swap",
                "primary_metric": "overall",
                "pass_threshold": 0.6,
                "options": {
                    "expected_material": {"albedo": [0.9, 0.9, 0.9]},
                    "tolerance": 0.1,
                    "evidence": evidence
                    or {
                        "mode": "hybrid",
                        "require_asset_change": True,
                        "require_target_coverage": True,
                        "require_no_protected_change": True,
                        "require_deliverable_protocol": True,
                    },
                },
            },
            "ground_truth": {
                "target_regions": ["body"],
                "protected_regions": ["handle"],
                "expected_material": {"albedo": [0.9, 0.9, 0.9]},
            },
        }
    )


def _library(tmp_path: Path, asset: GaussianAsset) -> AssetLibrary:
    path = tmp_path / "asset.npz"
    save_asset_npz(asset, path)
    lib = AssetLibrary(root=tmp_path)
    lib.register(AssetEntry(asset_id=asset.metadata.asset_id, representation="3DGS", path=str(path)))
    return lib


def _write_run(
    tmp_path: Path,
    task: BenchmarkTask,
    initial: GaussianAsset,
    *,
    final: GaussianAsset | None,
    deliverables: dict | None = None,
    protocol: bool = True,
    task_id_suffix: str = "_gs",
) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    if final is not None:
        export_external_asset(final, run / "final_asset.npz")
    payload = {"deliverables": deliverables or {"materials": {"body": {}}, "report": {"ok": True}}}
    report = {
        "task_id": task.task_id + task_id_suffix,
        "status": "terminated",
        "summary": {"tool_calls": 3, "duration_s": 1.5, "tokens_in": 12, "tokens_out": 4},
        "final_output": payload,
    }
    (run / "run_report.json").write_text(json.dumps(report), encoding="utf-8")
    events = [
        {"type": "header", "header": {"task_id": task.task_id + task_id_suffix}},
        {
            "type": "event",
            "event_type": "tool_execution",
            "seq": 1,
            "tool_name": "set_material",
            "arguments": {"region_id": "body"},
            "asset_version_before": "0",
            "asset_version_after": "1",
            "result": {"status": "SUCCESS", "output": {}},
            "error": None,
        },
    ]
    if protocol:
        for index, name in enumerate(["materials", "report"], start=2):
            events.append(
                {
                    "type": "event",
                    "event_type": "tool_execution",
                    "seq": index,
                    "tool_name": "publish_deliverable",
                    "arguments": {"name": name, "content": {"ok": True}},
                    "result": {"status": "SUCCESS", "output": {}},
                    "error": None,
                }
            )
    (run / "trace.jsonl").write_text("\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8")
    return run


def _changed(asset: GaussianAsset, *, protected: bool = False) -> GaussianAsset:
    clone = asset.copy()
    albedo = np.asarray(clone.get("albedo")).copy()
    n = asset.count
    target = slice(0, n // 2) if not protected else slice(n // 2, n)
    albedo[target] = np.array([0.9, 0.9, 0.9], dtype=np.float32)
    clone.update("albedo", albedo)
    return clone


# ---------------------------------------------------------------- exchange


def test_exchange_roundtrip_and_gt_merge(tmp_path: Path):
    asset = _asset()
    path = tmp_path / "external.npz"
    export_external_asset(asset, path)
    loaded = load_external_asset(path)
    assert np.allclose(loaded.get("xyz"), asset.get("xyz"))
    assert loaded.get("sh").shape == asset.get("sh").shape
    assert "albedo_gt" not in loaded.array_names

    report = merge_ground_truth(loaded, asset)
    assert report.aligned and report.max_abs_xyz_diff == 0.0
    assert np.allclose(loaded.get("albedo_gt"), asset.get("albedo_gt"))


def test_merge_ground_truth_rejects_row_misalignment():
    asset = _asset()
    shifted = asset.copy()
    xyz = np.asarray(shifted.get("xyz")).copy()
    xyz[0, 0] += 1.0
    shifted.update("xyz", xyz)
    with pytest.raises(AssetAlignmentError):
        merge_ground_truth(shifted, asset)


# ---------------------------------------------------------------- contract


def test_contract_source_uses_parameters_and_effect():
    raw = {
        "schema_version": "gsblender-contract/v1",
        "contract_hash": "sha256:test",
        "tools": {
            "set_material": {
                "parameters": {
                    "type": "object",
                    "properties": {"region_id": {"type": "string"}, "albedo": {"type": "array"}},
                    "required": ["region_id"],
                },
                "effect": "asset",
                "preconditions": ["decompose_components"],
                "approval": "request_action_approval",
                "stage": "material",
                "enums": {"preset": ["studio", "outdoor"]},
                "mutates": True,
            }
        },
        "capabilities": {"material_edit": ["set_material"]},
    }
    contract = load_contract(raw)
    specs = ContractToolSource(contract).tool_specs()
    spec = specs["set_material"]
    assert spec.parameters["properties"]["region_id"]["type"] == "string"
    assert spec.effect == "asset"
    assert spec.preconditions == ("decompose_components",)
    assert spec.approval == "request_action_approval"
    assert spec.contract_source == "contract"
    assert spec.enums["preset"] == ["studio", "outdoor"]
    assert contract.stage_map == {"set_material": "material"}
    assert contract.contract_hash == "sha256:test"


def test_budget_profile_scales_only_integration():
    task = _task()
    official = effective_budget(task)
    assert official["effective_tool_calls"] == 10
    integration = effective_budget(task, "gsblender-311")
    assert integration["effective_tool_calls"] == 120
    assert integration["effective_time_limit_s"] == 900.0
    assert integration["official"] is False


# ---------------------------------------------------------------- bridge


def test_external_run_evaluates_changed_asset(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    run = _write_run(tmp_path, task, initial, final=_changed(initial))
    evaluation = evaluate_external_run(task, run, library)
    data = evaluation.to_dict()
    assert data["evaluation_status"] == "evaluated"
    assert data["evidence_level"] == "E3"
    assert data["provenance"]["gt"] == "row_aligned"
    assert data["score"] > 0.5
    assert data["passed"] is True
    assert data["metrics"]["evidence"]["target_coverage"] == pytest.approx(1.0)


def test_external_run_without_final_asset_is_not_evaluable(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    run = _write_run(tmp_path, task, initial, final=None)
    evaluation = evaluate_external_run(task, run, library)
    data = evaluation.to_dict()
    assert data["evaluation_status"] == "not_evaluable"
    assert data["score"] is None
    assert data["not_evaluable_reason"] == "missing_final_asset"


def test_deliverable_only_task_can_be_e1(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task(evidence={"mode": "deliverables", "require_asset_change": False, "require_deliverable_protocol": True})
    run = _write_run(tmp_path, task, initial, final=None)
    evaluation = evaluate_external_run(task, run, library)
    data = evaluation.to_dict()
    assert data["evaluation_status"] == "partial"
    assert data["evidence_level"] == "E1"
    assert data["score"] is not None


def test_asset_alignment_failure_is_not_evaluable(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    final = _changed(initial)
    run = _write_run(tmp_path, task, initial, final=final)
    # 重新写一个错位的最终资产
    shifted = final.copy()
    xyz = np.asarray(shifted.get("xyz")).copy()
    xyz[0, 0] += 1.0
    shifted.update("xyz", xyz)
    export_external_asset(shifted, run / "final_asset.npz")
    evaluation = evaluate_external_run(task, run, library)
    data = evaluation.to_dict()
    assert data["evaluation_status"] == "not_evaluable"
    assert data["not_evaluable_reason"] == "asset_alignment_failed"


def test_zero_change_is_gated(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    run = _write_run(tmp_path, task, initial, final=initial.copy())
    data = evaluate_external_run(task, run, library).to_dict()
    assert data["metrics"]["hard_gates"]["edit_evidence"]["passed"] is False
    assert data["score"] <= 0.2
    assert data["passed"] is False


def test_protected_change_is_gated(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    run = _write_run(tmp_path, task, initial, final=_changed(initial, protected=True))
    data = evaluate_external_run(task, run, library).to_dict()
    assert data["metrics"]["hard_gates"]["protected_region_gate"]["passed"] is False
    assert data["score"] == 0.0


def test_harness_auto_report_is_not_explicit_delivery(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    run = _write_run(
        tmp_path,
        task,
        initial,
        final=_changed(initial),
        deliverables={"report": {"auto": True}},
        protocol=False,
    )
    data = evaluate_external_run(task, run, library).to_dict()
    evidence = data["metrics"]["evidence"]
    assert "report" in evidence["auto"]
    assert evidence["explicit_completeness"] == 0.0
    assert data["metrics"]["hard_gates"]["deliverable_protocol_gate"]["passed"] is False


def test_trace_adapter_maps_failures_and_recovery(tmp_path: Path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "\n".join(
            json.dumps(item)
            for item in [
                {"type": "header", "header": {"task_id": "t"}},
                {
                    "type": "event",
                    "event_type": "tool_execution",
                    "seq": 1,
                    "tool_name": "x",
                    "arguments": {},
                    "asset_version_before": "0",
                    "asset_version_after": None,
                    "result": {"status": "RETRYABLE_FAILURE"},
                    "error": {"type": "unknown", "message": "boom"},
                },
                {
                    "type": "event",
                    "event_type": "tool_execution",
                    "seq": 2,
                    "tool_name": "x",
                    "arguments": {},
                    "asset_version_before": "0",
                    "asset_version_after": "1",
                    "result": {"status": "SUCCESS"},
                    "error": None,
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    data = parse_trace(trace)
    assert data.stats.tool_calls == 2
    assert data.stats.failed_calls == 1
    assert data.recovered_failures >= 1
    assert data.calls[0].result.error == "boom"


def test_external_report_coverage(tmp_path: Path):
    initial = _asset()
    library = _library(tmp_path, initial)
    task = _task()
    good = _write_run(tmp_path, task, initial, final=_changed(initial))
    good_eval = evaluate_external_run(task, good, library)
    # 同一 task 的第二个 run 放在不同目录
    run2 = tmp_path / "run2"
    run2.mkdir()
    (run2 / "run_report.json").write_text(json.dumps({"task_id": task.task_id + "_gs", "status": "terminated"}), encoding="utf-8")
    bad_eval = evaluate_external_run(task, run2, library)
    report = summarize_external([good_eval, bad_eval]).to_dict()
    assert report["total"] == 2
    assert report["scoreable"] == 1
    assert report["evaluation_coverage"] == 0.5
    assert report["not_evaluable"] == 1
    assert report["asset_tiers"] == {"synthetic": 2}


def test_assemble_dedupes_same_metric_alias():
    from gsblender_benchmark.evaluators.base import EvaluationResult
    from gsblender_benchmark.evaluators.production.common import assemble

    task = _task()
    result = EvaluationResult(
        task_id=task.task_id,
        evaluator="unit",
        metrics={"structural_score": 0.8},
        primary_metric="structural_score",
        score=0.8,
        passed=False,
    )
    out = assemble(
        result,
        task,
        dimension_map={"structural_quality": "structural_score", "structural": "structural_score"},
    )
    assert "structural" not in out.metrics["dimensions"]
    assert out.metrics["dimensions"]["structural_quality"] == pytest.approx(0.8)


def test_cli_evaluate_run(tmp_path: Path):
    from gsblender_benchmark.cli import main

    initial = _asset()
    _library(tmp_path, initial)
    task = _task()
    run = _write_run(tmp_path, task, initial, final=_changed(initial))
    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps(task.to_dict(include_ground_truth=True)), encoding="utf-8")
    library_path = tmp_path / "assets.json"
    library_path.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "asset_id": task.asset_id,
                        "representation": "3DGS",
                        "path": str(tmp_path / "asset.npz"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    assert main(
        [
            "evaluate-run",
            "--task",
            str(task_path),
            "--run-dir",
            str(run),
            "--asset-library",
            str(library_path),
            "--out",
            str(out),
        ]
    ) == 0
    assert out.is_file()
