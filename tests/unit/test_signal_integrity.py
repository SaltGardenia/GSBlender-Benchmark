"""M0「信号完整性」回归测试。

这里锁住四件曾经会悄悄说谎的事：

1. 评测器崩溃不能伪装成「任务被跳过」或「Agent 失败」；
2. 可选维度缺席时既不按 0 分罚、也不按 1 分送，且不进平均的分母；
3. 交付是否成功看协议登记，不看 ``final_output`` 是否非空；
4. run root 是绝对路径，run name 不能逃出它。
"""

from __future__ import annotations

import numpy as np
import pytest

from gsblender_benchmark.core.runner import TaskState, _safe_run_id
from gsblender_benchmark.core.session import SessionRecord, SessionStats
from gsblender_benchmark.evaluators.production.common import assemble
from gsblender_benchmark.evaluators.base import EvaluationResult
from gsblender_benchmark.reports.metrics import _dimension_summary, _flatten_metrics


# ---------------------------------------------------------------------------
# 状态机
# ---------------------------------------------------------------------------


def test_state_resolve_before_eval_does_not_fail():
    """评测前的那次判定不能因为「还没有评测结果」就判失败。"""
    state = TaskState(tool_failures=2)
    assert state.resolve(pre_eval=True) == ("ok", "success")
    # 评测后仍然没有结果才是有问题
    assert state.resolve()[0] == "failed"


@pytest.mark.parametrize(
    "failure, expected",
    [
        ({"reason": "timeout"}, ("timeout", "timeout")),
        ({"reason": "budget"}, ("timeout", "budget")),
        ({"reason": "agent_error"}, ("failed", "agent_error")),
    ],
)
def test_state_resolve_keeps_failure_reason(failure, expected):
    assert TaskState(failure=failure).resolve() == expected


def test_state_resolve_evaluator_error_is_its_own_status():
    """评测器崩溃要能与 Agent 失败区分开：那不是 Agent 的错。"""
    state = TaskState(evaluation=EvaluationResult(task_id="t", evaluator="e", score=0.0, metrics={}, primary_metric="score", passed=False))
    state.evaluator_error = "ValueError: boom"
    assert state.resolve() == ("evaluator_error", "evaluator_error")


def test_state_resolve_marks_tool_failures_partial():
    result = EvaluationResult(task_id="t", evaluator="e", score=1.0, metrics={}, primary_metric="score", passed=True)
    state = TaskState(evaluation=result, tool_failures=1)
    assert state.resolve() == ("partial", "tool_failures")


def test_state_resolve_skipped_evaluation_is_skipped_not_failed():
    result = EvaluationResult.skipped("t", "e", "missing_ground_truth")
    assert TaskState(evaluation=result).resolve()[0] == "skipped"


# ---------------------------------------------------------------------------
# 可选维度
# ---------------------------------------------------------------------------


def _record() -> SessionRecord:
    return SessionRecord(task_id="t", final_output=None, initial_snapshot={}, final_snapshot={}, stats=SessionStats())


def test_absent_optional_dimension_is_not_penalised(task_factory):
    """material 任务不评 editability 时，该维度既不出现也不拉低平均。"""
    task = task_factory()
    result = EvaluationResult(
        task_id="t",
        evaluator="e",
        score=0.0,
        metrics={"geometric_validity": 0.8, "material_accuracy": 0.6},
        primary_metric="score",
        passed=False,
    )
    out = assemble(
        result,
        task,
        dimension_map={
            "geometric_validity": "geometric_validity",
            "material_accuracy": "material_accuracy",
            "editability": None,
        },
        record=_record(),
    )
    dims = out.metrics["dimensions"]
    assert "editability" not in dims
    assert out.metrics["dimensions_scored"] == ["geometric_validity", "material_accuracy"]
    assert out.metrics["mean_dimension_score"] == pytest.approx(0.7)


def test_missing_metric_counts_as_unscored(task_factory):
    """维度映射到指标，但指标没算出来 —— 同样按未评处理，不进分母。"""
    task = task_factory()
    result = EvaluationResult(task_id="t", evaluator="e", score=0.0, metrics={"a": 0.9}, primary_metric="score", passed=False)
    out = assemble(
        result,
        task,
        dimension_map={"geometric_validity": "a", "material_accuracy": "not_there"},
        record=_record(),
    )
    assert "material_accuracy" not in out.metrics["dimensions_scored"]
    assert out.metrics["mean_dimension_score"] == pytest.approx(0.9)


def test_dimension_weights_are_applied(task_factory):
    task = task_factory()
    # 任务侧 options 里给维度加权：几何 3 倍权重
    task.evaluation.options = {"dimension_weights": {"geometric_validity": 3.0}}
    result = EvaluationResult(
        task_id="t",
        evaluator="e",
        score=0.0,
        metrics={"geometric_validity": 1.0, "material_accuracy": 0.0},
        primary_metric="score",
        passed=False,
    )
    out = assemble(
        result,
        task,
        dimension_map={"geometric_validity": "geometric_validity", "material_accuracy": "material_accuracy"},
        record=_record(),
    )
    # (1.0*3 + 0.0*1) / 4 = 0.75
    assert out.metrics["mean_dimension_score"] == pytest.approx(0.75)


def test_absent_dimension_produces_no_gate(task_factory):
    task = task_factory()
    result = EvaluationResult(task_id="t", evaluator="e", score=0.0, metrics={"a": 1.0}, primary_metric="score", passed=False)
    out = assemble(result, task, dimension_map={"geometric_validity": "a", "editability": None}, record=_record())
    assert "editability" not in out.metrics["hard_gates"]


# ---------------------------------------------------------------------------
# 交付协议
# ---------------------------------------------------------------------------


def test_export_success_follows_protocol_not_final_output(task_factory, vase_asset):
    """Agent 只写了一句结论（final_output 非空）但没有走协议登记，不算导出成功。"""
    from gsblender_benchmark.evaluators.production.structure import ComponentDecompositionEvaluator

    asset = vase_asset
    task = task_factory()
    n = asset.count
    # 有合法划分（评测能跑），但没走 publish_deliverable 登记任何交付物
    record = SessionRecord(
        task_id=task.task_id,
        final_output={"component_labels": [int(i % 2) for i in range(n)]},
        initial_snapshot=asset.snapshot(),
        final_snapshot=asset.snapshot(),
        stats=SessionStats(),
    )
    out = ComponentDecompositionEvaluator()(task, record, asset=asset)
    assert out.metrics["export_success"] == 0.0


def test_published_deliverable_registers_export_success(task_factory, vase_asset):
    from gsblender_benchmark.core.deliverables import DeliverableRegistry
    from gsblender_benchmark.evaluators.production.structure import ComponentDecompositionEvaluator

    asset = vase_asset
    task = task_factory()
    n = asset.count
    registry = DeliverableRegistry()
    registry.publish("components", {"body": [0]})
    record = SessionRecord(
        task_id=task.task_id,
        final_output={"component_labels": [int(i % 2) for i in range(n)]},
        initial_snapshot=asset.snapshot(),
        final_snapshot=asset.snapshot(),
        deliverables=registry.to_list(),
        stats=SessionStats(),
    )
    out = ComponentDecompositionEvaluator()(task, record, asset=asset)
    assert out.metrics["export_success"] == 1.0


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------


class _Outcome:
    def __init__(self, metrics, status="ok"):
        self.status = status
        self.result = EvaluationResult(task_id="t", evaluator="e", score=0.5, metrics=metrics, primary_metric="score", passed=True)


def test_dimension_summary_excludes_overall():
    """``dimensions.overall`` 是聚合分，不能当成第六个维度参与汇总。"""
    summary = _dimension_summary([_Outcome({"dimensions": {"geometric_validity": 0.8, "overall": 0.8}})])
    assert "overall" not in summary
    assert summary["geometric_validity"]["mean"] == pytest.approx(0.8)


def test_dimension_summary_collects_custom_dimensions():
    summary = _dimension_summary([_Outcome({"dimensions": {"my_custom_dim": 0.4}})])
    assert summary["my_custom_dim"]["mean"] == pytest.approx(0.4)


def test_flatten_skips_overall():
    flat = _flatten_metrics({"dimensions": {"geometric_validity": 0.8, "overall": 0.8}})
    assert "dimensions.geometric_validity" in flat
    assert "dimensions.overall" not in flat


# ---------------------------------------------------------------------------
# run root
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["../escape", "..\\escape", "/abs/path", "a/../../b"])
def test_run_name_cannot_escape_run_root(name):
    assert _safe_run_id(name) not in ("..", ".", "")
    assert "/" not in _safe_run_id(name) and "\\" not in _safe_run_id(name)


def test_run_name_rejects_empty():
    with pytest.raises(ValueError):
        _safe_run_id("   ")


def test_output_root_is_absolute(tmp_path, monkeypatch, task_factory, vase_asset, session_factory):
    """相对 output_dir 也解析成绝对路径，且不随调用时的 cwd 漂移。"""
    from gsblender_benchmark.core.runner import BenchmarkRunner, RunConfig

    monkeypatch.chdir(tmp_path)
    cfg = RunConfig(output_dir="relative-runs", run_name="r1", dataset_root=tmp_path)
    runner = BenchmarkRunner(lambda: None, cfg)
    assert runner.output_root.is_absolute()
    assert runner.run_dir == runner.output_root / "r1"
    assert runner.run_dir.is_absolute()
