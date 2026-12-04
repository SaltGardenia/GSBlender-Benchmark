"""自主操作评测：任务完成、操作成功、闭环、主动感知、失败恢复与效率。

这一层只读取 :class:`SessionRecord` 里可观察的事实（工具调用序列、观察序列、
状态版本、最终资产），因此不依赖具体 Agent 实现。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from ..gaussian.selection import EditingSafetyEvaluator, extract_selection
from ..material.edit import MaterialEditEvaluator
from ..metrics import (
    average_tool_calls,
    observation_coverage,
    operation_success_rate,
    recovery_success_rate,
    view_efficiency,
)

__all__ = [
    "TaskCompletionEvaluator",
    "ActivePerceptionEvaluator",
    "ClosedLoopEvaluator",
    "FailureRecoveryEvaluator",
    "EfficiencyEvaluator",
]

MUTATING_PREFIXES = (
    "set_material",
    "translate",
    "rotate",
    "scale",
    "delete",
    "duplicate",
    "restore",
    "commit_edit",
    "rollback",
)


@EVALUATORS("task_completion")
class TaskCompletionEvaluator(BaseEvaluator):
    """Task Completion Rate：主目标达成 + 全程无不可接受的副作用。

    「目标达成」由任务 ``evaluation.options.success`` 描述，支持：
    * ``{"kind": "material", "target_regions": [...], "expected_values": {...}}``
    * ``{"kind": "selection", "region": "..."}``
    * ``{"kind": "manual", "done": <在 ground_truth.expected_values.done>}``
    """

    name = "task_completion"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})
        spec = dict(task.evaluation.options.get("success") or {})
        kind = spec.get("kind", "material")
        metrics: dict[str, Any] = {}
        goal_met = False
        if kind == "material":
            sub_task = _task_with_regions(task, spec)
            sub_eval = MaterialEditEvaluator(task.evaluation.options)
            sub = sub_eval.evaluate(sub_task, record, asset=asset)
            metrics.update(sub.metrics)
            goal_met = bool(sub.metrics.get("operation_success"))
        elif kind == "selection":
            sub_task = _task_with_regions(task, {"target_regions": [spec.get("region")], "gt_regions": [spec.get("region")]})
            from ..gaussian.selection import GaussianSelectionEvaluator

            sub = GaussianSelectionEvaluator(task.evaluation.options).evaluate(sub_task, record, asset=asset)
            metrics.update(sub.metrics)
            goal_met = float(sub.score) >= float(task.evaluation.pass_threshold)
        elif kind == "manual":
            goal_met = bool((task.ground_truth or {}).get("expected_values", {}).get("done", False))
        else:
            raise ValueError(f"unknown success spec kind '{kind}'")

        safety = EditingSafetyEvaluator(task.evaluation.options).evaluate(task, record, asset=asset)
        metrics["unintended_modification_rate"] = safety.metrics["unintended_modification_rate"]
        metrics["target_modification_recall"] = safety.metrics["target_modification_recall"]
        metrics["goal_met"] = goal_met
        metrics["operation_success_rate"] = operation_success_rate(record.stats.successful_calls_count if hasattr(record.stats, "successful_calls_count") else len(record.successful_calls()), len(record.calls))
        metrics["tool_calls"] = record.stats.tool_calls
        metrics["completion_time_s"] = record.stats.wall_time_s
        metrics["task_completed"] = bool(goal_met and safety.metrics["unintended_modification_rate"] <= float(task.evaluation.options.get("max_umr", 0.0)))
        metrics["task_completion_rate"] = 1.0 if metrics["task_completed"] else 0.0
        if record.failure:
            metrics["task_completion_rate"] = 0.0
            metrics["failure"] = record.failure
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "task_completion_rate"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=bool(metrics["task_completed"]),
        )


@EVALUATORS("active_perception")
class ActivePerceptionEvaluator(BaseEvaluator):
    """主动感知：视角覆盖、信息增益、观察成本与 View Efficiency。"""

    name = "active_perception"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        opts = task.evaluation.options or {}
        directions = []
        for obs in record.observations:
            cam = obs.camera or {}
            pos = cam.get("position")
            if pos is not None:
                directions.append(np.asarray(pos, dtype=np.float64))
        coverage = observation_coverage(directions, n_bins=int(opts.get("coverage_bins", 4)))
        images = [np.asarray(o.image) for o in record.observations if o.image is not None]
        gain = 0.0
        for prev, cur in zip(images, images[1:]):
            if prev.shape == cur.shape:
                gain += float(np.mean(np.abs(prev.astype(np.float64) - cur.astype(np.float64))))
        if len(images) > 1:
            gain /= len(images) - 1
        required = int(opts.get("required_observations", (task.input.lighting or {}).get("required_observations", 3)))
        reference = int(opts.get("reference_observations", max(required, 1)))
        efficiency = view_efficiency(information_gain=min(1.0, gain), observations=max(record.stats.observation_calls, 1), reference_observations=reference)
        coverage_target = float(opts.get("coverage_target", 1.0))
        coverage_score = min(1.0, coverage / coverage_target) if coverage_target > 0 else 1.0
        metrics = {
            "observation_coverage": coverage,
            "information_gain": float(gain),
            "observations": record.stats.observation_calls,
            "required_observations": required,
            "observation_cost": float(record.stats.observation_calls),
            "view_efficiency": efficiency,
            "perception_score": float(0.5 * coverage_score + 0.5 * efficiency),
            "uncertainty_reduction": self._uncertainty_reduction(images),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "perception_score"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )

    @staticmethod
    def _uncertainty_reduction(images: list[np.ndarray]) -> float | None:
        if len(images) < 2:
            return None
        diffs = [float(np.mean(np.abs(images[i].astype(np.float64) - images[i - 1].astype(np.float64)))) for i in range(1, len(images))]
        if not diffs or diffs[0] <= 1e-9:
            return 0.0
        return float(np.clip(1.0 - diffs[-1] / diffs[0], 0.0, 1.0))


@EVALUATORS("closed_loop")
class ClosedLoopEvaluator(BaseEvaluator):
    """闭环编辑：观察 → 修改 → 渲染验证 → 修正/回退 的顺序是否成立。"""

    name = "closed_loop"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        steps = [(c.step, c.tool, c.ok) for c in record.calls]
        mutated = [s for s in steps if s[1].startswith(MUTATING_PREFIXES)]
        rendered = [s for s in steps if s[1] in ("render_view", "observe")]
        first_observe = min((s[0] for s in steps if s[1] in ("observe", "render_view", "describe_asset", "list_views")), default=None)
        first_mutate = min((s[0] for s in mutated), default=None)
        render_after_mutate = any(r[0] > first_mutate for r in rendered) if first_mutate is not None else False
        reverted = any(s[1] == "rollback" or s[1] == "restore_material" for s in mutated)
        retried = any(not c.ok for c in record.calls) and any(c.ok for c in record.calls)
        phases = {
            "observed_first": first_observe is not None and (first_mutate is None or first_observe < first_mutate),
            "verified_after_edit": render_after_mutate,
            "recovered_or_corrected": reverted or record.recovered_failures > 0,
        }
        metrics = {
            **phases,
            "mutations": len(mutated),
            "renders": len(rendered),
            "retried_after_error": retried,
            "closed_loop_score": float(sum([phases["observed_first"], phases["verified_after_edit"], phases["recovered_or_corrected"]]) / 3.0),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "closed_loop_score"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


@EVALUATORS("failure_recovery")
class FailureRecoveryEvaluator(BaseEvaluator):
    """失败恢复：Recovery Success Rate 与「是否主动终止」。"""

    name = "failure_recovery"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        recoverable = record.recoverable_failures
        recovered = record.recovered_failures
        rsr = recovery_success_rate(recovered, recoverable)
        terminated = record.failure is not None
        blocked = sum(1 for c in record.calls if c.blocked)
        metrics = {
            "recoverable_failures": recoverable,
            "recovered_failures": recovered,
            "recovery_success_rate": rsr,
            "blocked_calls": blocked,
            "terminated_on_unrecoverable": terminated,
            "failure_recovery_score": 1.0 if recoverable == 0 else float(recovered / recoverable),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "failure_recovery_score"
        score = float(metrics.get(primary) or 0.0)
        if isinstance(metrics["recovery_success_rate"], float) and np.isnan(metrics["recovery_success_rate"]):
            metrics["recovery_success_rate"] = None
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


@EVALUATORS("efficiency")
class EfficiencyEvaluator(BaseEvaluator):
    """效率：工具调用次数、完成时间与 token 消耗（可获取时）。

    分数定义为对预算的达成比例，便于和完成度联合解读；
    绝对数值仍在 ``metrics`` 里，报告会单独列出（Efficiency 榜单用它排序）。
    """

    name = "efficiency"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        opts = task.evaluation.options or {}
        budget_calls = opts.get("budget_tool_calls", task.constraints.max_tool_calls or 20)
        budget_time = opts.get("budget_time_s", task.constraints.time_limit_s or 300.0)
        calls = record.stats.tool_calls
        elapsed = record.stats.wall_time_s
        metrics = {
            "tool_calls": calls,
            "completion_time_s": elapsed,
            "tokens_in": record.stats.tokens_in,
            "tokens_out": record.stats.tokens_out,
            "cost": record.stats.cost,
            "avg_tool_calls": average_tool_calls([calls]),
            "budget_tool_calls": budget_calls,
            "budget_time_s": budget_time,
            "call_efficiency": min(1.0, float(budget_calls) / max(calls, 1)),
            "time_efficiency": min(1.0, float(budget_time) / max(elapsed, 1e-9)),
            "efficiency_score": float(0.5 * min(1.0, float(budget_calls) / max(calls, 1)) + 0.5 * min(1.0, float(budget_time) / max(elapsed, 1e-9))),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "efficiency_score"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


def _task_with_regions(task: BenchmarkTask, spec: dict[str, Any]) -> BenchmarkTask:
    import copy

    cloned = copy.copy(task)
    cloned.constraints = copy.deepcopy(task.constraints)
    cloned.ground_truth = copy.deepcopy(task.ground_truth)
    if "target_regions" in spec:
        cloned.constraints.target_regions = list(spec["target_regions"])
    if "gt_regions" in spec:
        cloned.ground_truth["region_keys"] = list(spec["gt_regions"])
    if "expected_values" in spec:
        cloned.ground_truth["expected_values"] = spec["expected_values"]
    return cloned


def _noop(*_args: Any, **_kwargs: Any) -> None:
    return None


def selected_fraction(record: SessionRecord, n: int) -> float:
    sel = extract_selection(record)
    return 0.0 if sel is None else len(np.unique(sel)) / max(n, 1)
