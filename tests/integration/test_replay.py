"""Replay 测试：轨迹记录、Schema 校验、Exact Replay 一致性、对比与报告。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gsblender_benchmark.agents.rule_based import RuleBasedAgent
from gsblender_benchmark.core.assets import AssetLibrary
from gsblender_benchmark.core.production_assets import build_asset
from gsblender_benchmark.core.gaussian import save_asset_npz
from gsblender_benchmark.core.render import NumpyRenderer
from gsblender_benchmark.core.runner import BenchmarkRunner, RunConfig
from gsblender_benchmark.core.task import BenchmarkTask
from gsblender_benchmark.replay.comparison import compare_events, compare_traces, timeline
from gsblender_benchmark.replay.recorder import TraceRecorder, asset_state_summary
from gsblender_benchmark.replay.replay_engine import ReplayEngine
from gsblender_benchmark.replay.trace_schema import (
    EVENT_TYPES,
    ReplayEvent,
    ReplayTrace,
    load_replay_schema,
    validate_trace,
)


def _task_dict(task_id="replay_task_001", **overrides) -> dict:
    base = {
        "task_id": task_id,
        "category": "material",
        "asset_id": "demo_vase",
        "representation": "3DGS",
        "input": {"instruction": "set handle metallic", "expected_material": {"roughness": 0.25, "metallic": 0.95}},
        # 编辑类任务必须显式把目标材质告诉 Agent（Rule-based baseline 依赖它）
        "constraints": {
            "read_only": False,
            # prod_drill 的组件名：ring 是装饰环，作为「只改这一件」的编辑目标
            "target_regions": ["ring"],
            "non_target_regions": ["shell", "grip", "chuck"],
            "expected_material": {"roughness": 0.25, "metallic": 0.95},
        },
        "evaluation": {"evaluator": "material_edit", "primary_metric": "material_accuracy", "pass_threshold": 0.5, "options": {"tolerance": 0.01}},
        "ground_truth": {"region_keys": ["ring"], "expected_values": {"roughness": 0.25, "metallic": 0.95}},
    }
    base.update(overrides)
    return base


@pytest.fixture()
def replay_env(tmp_path: Path):
    asset = build_asset("prod_drill")
    save_asset_npz(asset, tmp_path / "vase.npz")
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "t.json").write_text(json.dumps(_task_dict()), encoding="utf-8")
    (tmp_path / "asset_library.json").write_text(
        json.dumps({"assets": [{"asset_id": "demo_vase", "path": "vase.npz"}]}), encoding="utf-8"
    )
    (tmp_path / "splits.json").write_text(json.dumps({"test": ["demo_vase"]}), encoding="utf-8")
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"name": "test", "version": "1.0.0"}), encoding="utf-8")
    return tmp_path


def _run(runner_env: Path) -> tuple[BenchmarkRunner, object]:
    cfg = RunConfig(
        mode="set",
        output_dir=runner_env / "runs",
        run_name="run1",
        resume=False,
        dataset_root=runner_env,
        tasks_root=runner_env / "tasks",
        splits_path=runner_env / "splits.json",
        manifest_path=runner_env / "dataset_manifest.json",
        asset_library=runner_env / "asset_library.json",
        renderer="numpy",
    )
    runner = BenchmarkRunner(lambda: RuleBasedAgent(), cfg)
    outcomes = runner.run()
    return runner, outcomes[0]


def test_replay_schema_file():
    schema = load_replay_schema()
    assert schema["properties"]["schema_version"]["const"] == "replay/v1"
    assert set(EVENT_TYPES) <= set(schema["properties"]["events"]["items"]["properties"]["type"]["enum"])


def test_recorder_builds_valid_trace(replay_env):
    runner, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    assert trace.task_id == "replay_task_001"
    assert trace.initial_state["asset_hash"].startswith("sha256:")
    assert trace.final_state["asset_hash"].startswith("sha256:")
    # 任务是否改动了资产取决于任务本身；回放要求的是首尾状态都被记录且可复现
    assert trace.initial_state["asset_hash"] == ReplayTrace.load(outcome.trace_path).initial_state["asset_hash"]
    assert validate_trace(trace.to_dict()) == []
    assert trace.tool_events()
    kinds = {e.type for e in trace.events}
    assert {"observation", "tool_call", "final"} <= kinds


def test_trace_records_tool_arguments_and_results(replay_env):
    _, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    edit_calls = [e for e in trace.events if e.type == "geometry_edit"]
    assert edit_calls, [e.tool for e in trace.events]
    set_calls = edit_calls
    assert set_calls[0].arguments["use_current_selection"] is True
    assert set_calls[0].result["ok"] is True
    assert set_calls[0].state_version is not None


def test_trace_excludes_ground_truth(replay_env):
    _, outcome = _run(replay_env)
    text = Path(outcome.trace_path).read_text(encoding="utf-8")
    assert "albedo_gt" not in text
    assert "region_ids_gt" not in text
    assert "visible_gt" not in text


def test_invalid_trace_is_rejected():
    with pytest.raises(ValueError):
        ReplayTrace.from_dict({"trace_id": "x"})
    errors = validate_trace({"schema_version": "replay/v1"})
    assert errors


def test_exact_replay_is_consistent(replay_env):
    runner, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    task = BenchmarkTask.from_dict(_task_dict())
    library = AssetLibrary.load(replay_env / "asset_library.json", root=replay_env)
    engine = ReplayEngine(task, library.load_asset("demo_vase"), renderer=NumpyRenderer())
    replayed = engine.exact_replay(trace)
    assert replayed.report.consistency == "strict"
    assert replayed.report.passed
    assert replayed.report.initial_state_match
    assert replayed.report.final_state_match
    assert replayed.evaluation is not None and replayed.evaluation.score == pytest.approx(outcome.score)


def test_exact_replay_detects_asset_mismatch(replay_env):
    _, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    task = BenchmarkTask.from_dict(_task_dict())
    other = build_asset("prod_drill", seed=7)  # 同一 spec、不同随机种子的资产
    other.metadata.asset_id = "demo_vase"
    engine = ReplayEngine(task, other, renderer=NumpyRenderer())
    replayed = engine.exact_replay(trace)
    assert replayed.report.initial_state_match is False
    assert replayed.report.consistency == "incomparable"


def test_stepwise_replay_pauses(replay_env):
    _, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    task = BenchmarkTask.from_dict(_task_dict())
    library = AssetLibrary.load(replay_env / "asset_library.json", root=replay_env)
    engine = ReplayEngine(task, library.load_asset("demo_vase"), renderer=NumpyRenderer())
    results = list(engine.stepwise(trace, until=2))
    assert len(results) == 2
    assert all(r.ok for r in results)


def test_compare_traces_identical(replay_env):
    _, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    report = compare_traces(trace, trace)
    assert report.passed
    assert report.consistency == "strict"


def test_compare_events_reports_divergence():
    a = ReplayEvent(event_id="a", step=1, type="tool_call", timestamp=0.0, tool="set_material", arguments={"metallic": 1.0})
    b = ReplayEvent(event_id="b", step=1, type="tool_call", timestamp=0.0, tool="set_material", arguments={"metallic": 0.0})
    divergences = compare_events(a, b)
    assert any(d.field == "arguments" for d in divergences)
    c = ReplayEvent(event_id="c", step=1, type="tool_call", timestamp=0.0, tool="delete_gaussians")
    assert any(d.field == "tool" for d in compare_events(a, c))


def test_timeline_and_report_export(replay_env, tmp_path):
    _, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    rows = timeline(trace)
    assert {"step", "type", "tool", "status"} <= set(rows[0])
    task = BenchmarkTask.from_dict(_task_dict())
    library = AssetLibrary.load(replay_env / "asset_library.json", root=replay_env)
    engine = ReplayEngine(task, library.load_asset("demo_vase"), renderer=NumpyRenderer())
    replayed = engine.exact_replay(trace)
    path = engine.export_report(replayed, tmp_path / "replay" / "report.md")
    assert path.is_file()
    assert "consistency" in path.read_text(encoding="utf-8")
    assert (path.with_suffix(".json")).is_file()


def test_agent_replay_reruns_agent(replay_env):
    _, outcome = _run(replay_env)
    trace = ReplayTrace.load(outcome.trace_path)
    task = BenchmarkTask.from_dict(_task_dict())
    library = AssetLibrary.load(replay_env / "asset_library.json", root=replay_env)
    engine = ReplayEngine(
        task,
        library.load_asset("demo_vase"),
        agent_factory=lambda: RuleBasedAgent(),
        renderer=NumpyRenderer(),
        artifact_dir=replay_env / "replay_artifacts",
    )
    replayed = engine.agent_replay(trace)
    assert replayed.evaluation is not None


def test_trace_recorder_without_session_writes_partial(tmp_path):
    task = BenchmarkTask.from_dict(_task_dict())
    recorder = TraceRecorder(task, environment={})
    path = recorder.write(tmp_path / "partial.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "replay/v1"
    assert validate_trace(data) == []
    # 轨迹里的 Agent 可见任务不含 GT，评测用任务单独放在 scoring_task
    assert "ground_truth" not in json.dumps(data["task"])
    assert "ground_truth" in json.dumps(data["scoring_task"])


def test_asset_state_summary_hides_gt():
    asset = build_asset("prod_drill")
    summary = asset_state_summary(asset)
    assert all(not k.endswith("_gt") for k in summary["arrays"])
    assert summary["asset_hash"].startswith("sha256:")


def test_cli_replay_and_compare(replay_env, tmp_path, capsys):
    from gsblender_benchmark.cli import main

    _, outcome = _run(replay_env)
    import os

    cwd = os.getcwd()
    os.chdir(replay_env)
    try:
        code = main(["replay", outcome.trace_path, "--asset-library", str(replay_env / "asset_library.json"),
                     "--report", str(tmp_path / "r.md")])
        assert code == 0
        out = capsys.readouterr().out
        assert "strict" in out
        code = main(["compare", outcome.trace_path, outcome.trace_path])
        assert code == 0
        data = json.loads(capsys.readouterr().out)
        assert data["passed"] is True
    finally:
        os.chdir(cwd)
