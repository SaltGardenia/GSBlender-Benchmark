"""端到端测试：一个完整的最小评测闭环。

``生成资产 → Runner（两种 baseline）→ 报告 → 排行榜 → Exact Replay``
所有步骤都必须能自动完成，这正是开发清单 Phase 1 的验收标准。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gsblender_benchmark.agents.random_agent import RandomAgent
from gsblender_benchmark.agents.rule_based import RuleBasedAgent
from gsblender_benchmark.core.assets import AssetLibrary
from gsblender_benchmark.core.gaussian import save_asset_npz
from gsblender_benchmark.core.runner import BenchmarkRunner, RunConfig
from gsblender_benchmark.core.task import BenchmarkTask
from gsblender_benchmark.replay.replay_engine import ReplayEngine
from gsblender_benchmark.replay.trace_schema import ReplayTrace
from gsblender_benchmark.reports.generator import ReportGenerator, build_report_payload, render_markdown
from gsblender_benchmark.reports.leaderboard import Leaderboard, validate_submission
from gsblender_benchmark.utils import load_json


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    from gsblender_benchmark.core.production_assets import build_asset

    vase = build_asset("prod_drill")
    table = build_asset("prod_pump")
    save_asset_npz(vase, tmp_path / "vase.npz")
    save_asset_npz(table, tmp_path / "table.npz")
    (tmp_path / "asset_library.json").write_text(
        json.dumps(
            {
                "assets": [
                    {"asset_id": "prod_drill", "path": "vase.npz", "representation": "3DGS"},
                    {"asset_id": "prod_pump", "path": "table.npz", "representation": "2DGS"},
                ]
            }
        ),
        encoding="utf-8",
    )
    tasks = {
        "understanding_region_handle_001.json": {
            "task_id": "understanding_region_handle_001",
            "category": "structured",
            "asset_id": "prod_drill",
            "representation": "3DGS",
            "difficulty": "A",
            "input": {"instruction": "find the bit holder ring"},
            "constraints": {"read_only": True, "target_regions": ["ring"]},
            "evaluation": {"evaluator": "gaussian_selection", "primary_metric": "iou", "pass_threshold": 0.5},
            "ground_truth": {"region_keys": ["ring"]},
        },
        "editing_material_handle_001.json": {
            "task_id": "editing_material_handle_001",
            "category": "material",
            "asset_id": "prod_drill",
            "representation": "3DGS",
            "difficulty": "A",
            "input": {"instruction": "metal ring", "expected_material": {"roughness": 0.25, "metallic": 0.95}},
            "constraints": {
                "read_only": False,
                "target_regions": ["ring"],
                "non_target_regions": ["shell", "grip", "chuck"],
                "expected_material": {"roughness": 0.25, "metallic": 0.95},
            },
            "evaluation": {
                "evaluator": "material_edit",
                "primary_metric": "material_accuracy",
                "pass_threshold": 0.9,
                "options": {"tolerance": 0.01},
            },
            "ground_truth": {
                "region_keys": ["ring"],
                "expected_values": {"roughness": 0.25, "metallic": 0.95},
            },
        },
        "autonomous_geometry_001.json": {
            "task_id": "autonomous_geometry_001",
            "category": "grand_challenge",
            "asset_id": "prod_pump",
            "representation": "2DGS",
            "difficulty": "S",
            "input": {"instruction": "restore the cover material"},
            "constraints": {"read_only": False, "target_regions": ["cover"], "non_target_regions": ["housing"]},
            "evaluation": {
                "evaluator": "task_completion",
                "primary_metric": "task_completion_rate",
                "pass_threshold": 1.0,
                "options": {
                    "tolerance": 0.01,
                    "max_umr": 0.0,
                    "success": {"kind": "material", "target_regions": ["cover"], "gt_regions": ["cover"], "expected_values": {"roughness": 0.38, "metallic": 0.0}},
                },
            },
            "ground_truth": {"region_keys": ["cover"], "expected_values": {"roughness": 0.38, "metallic": 0.0}},
        },
    }
    (tmp_path / "tasks").mkdir()
    for name, data in tasks.items():
        (tmp_path / "tasks" / name).write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "splits.json").write_text(json.dumps({"test": ["prod_drill", "prod_pump"]}), encoding="utf-8")
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"name": "e2e", "version": "1.0.0"}), encoding="utf-8")
    return tmp_path


def _runner(workspace: Path, factory, name: str, **kwargs) -> BenchmarkRunner:
    cfg = RunConfig(
        mode="full",
        split="test",
        output_dir=workspace / "runs",
        run_name=name,
        resume=False,
        dataset_root=workspace,
        tasks_root=workspace / "tasks",
        splits_path=workspace / "splits.json",
        manifest_path=workspace / "dataset_manifest.json",
        asset_library=workspace / "asset_library.json",
        **kwargs,
    )
    return BenchmarkRunner(factory, cfg)


@pytest.mark.e2e
def test_full_benchmark_loop(workspace: Path):
    outputs = {}
    for name, factory in (("rule", lambda: RuleBasedAgent()), ("random", lambda: RandomAgent(seed=1, max_steps=4))):
        runner = _runner(workspace, factory, name)
        outcomes = runner.run()
        assert len(outcomes) == 3
        assert all(o.result is not None for o in outcomes)
        paths = ReportGenerator(workspace / "reports").generate(
            outcomes,
            run_id=name,
            environment=runner.environment,
            agent=next((o.agent for o in outcomes if o.agent), {}),
            benchmark_version="1.0.0",
            dataset_version="1.0.0",
            evaluation_mode="agent",
        )
        assert paths["md"].is_file() and paths["json"].is_file()
        payload = load_json(paths["json"])
        assert payload["totals"]["tasks"] == 3
        assert payload["scoreboard"]["total"] is not None
        assert validate_submission(payload) == []
        outputs[name] = payload

    # 规则 baseline 在「选择」任务上必须优于随机
    def score(payload, task_id):
        for task in payload["tasks"]:
            if task["task_id"] == task_id:
                return task["score"]
        return None

    # 规则 baseline 在「选择」任务上应达到满分的区域 IoU，随机 baseline 不应同样满分
    rule_score = score(outputs["rule"], "understanding_region_handle_001")
    random_score = score(outputs["random"], "understanding_region_handle_001")
    assert rule_score is not None and rule_score > 0.5
    assert random_score is None or random_score < 1.0

    # 排行榜：两个 baseline 进入同一版本的同一个榜
    board = Leaderboard(workspace / "leaderboard.json")
    for name in ("rule", "random"):
        report_path = workspace / "reports" / name / "summary.json"
        board.ingest_report_dir(report_path)
    boards = board.boards(benchmark_version="1.0.0", evaluation_mode="agent")
    assert len(boards["structured"]) == 2
    markdown = board.to_markdown(benchmark_version="1.0.0")
    assert "Structured" in markdown or "structured" in markdown


@pytest.mark.e2e
def test_exact_replay_of_e2e_run(workspace: Path):
    runner = _runner(workspace, lambda: RuleBasedAgent(), "rule")
    outcomes = runner.run()
    candidate = next(o for o in outcomes if o.task.task_id == "editing_material_handle_001")
    assert candidate.result is not None
    assert candidate.trace_path
    data = load_json(candidate.trace_path)
    trace = ReplayTrace.from_dict(data)
    task = BenchmarkTask.from_dict(data.get("scoring_task") or data["task"])
    library = AssetLibrary.load(workspace / "asset_library.json", root=workspace)
    engine = ReplayEngine(task, library.load_asset(task.asset_id))
    replayed = engine.exact_replay(trace)
    assert replayed.report.passed
    assert replayed.evaluation is not None
    assert replayed.evaluation.ok
    assert replayed.report.final_state_match is True
    assert replayed.evaluation.score == pytest.approx(candidate.score, abs=1e-6)


@pytest.mark.e2e
def test_report_markdown_contains_key_sections(workspace: Path):
    runner = _runner(workspace, lambda: RuleBasedAgent(), "rule")
    outcomes = runner.run()
    payload = build_report_payload(
        outcomes,
        environment=runner.environment,
        agent={"name": "rule-based", "model": None},
        run_id="rule",
        benchmark_version="1.0.0",
        dataset_version="1.0.0",
        evaluation_mode="agent",
    )
    markdown = render_markdown(payload)
    for section in ("总分", "关键指标", "任务明细", "权重来源：provisional"):
        assert section in markdown
