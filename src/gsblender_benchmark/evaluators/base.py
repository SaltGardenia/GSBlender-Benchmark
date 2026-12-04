"""评测器基类与统一结果结构。

每个 Evaluator 的契约：

* 输入：``task``（含 GT）、``record``（会话记录，无 GT）、可选 ``asset``（最终资产）；
* 输出：:class:`EvaluationResult`，包含全部指标、主指标、分数与失败原因。

Evaluator **不得** 修改资产，也不得把 GT 写入 ``details``（会进入报告与 Replay）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.gaussian import GaussianAsset
from ..core.session import SessionRecord
from ..core.task import BenchmarkTask

__all__ = ["BaseEvaluator", "EvaluationResult", "EvaluatorSkipped"]


class EvaluatorSkipped(RuntimeError):
    """GT 缺失、依赖缺失等导致该任务不可评（报告里标记为 skipped，而不是失败）。"""


@dataclass
class EvaluationResult:
    task_id: str
    evaluator: str
    metrics: dict[str, Any]
    primary_metric: str
    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    skipped_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.skipped_reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "evaluator": self.evaluator,
            "metrics": dict(self.metrics),
            "primary_metric": self.primary_metric,
            "score": self.score,
            "passed": self.passed,
            "details": dict(self.details),
            "skipped_reason": self.skipped_reason,
        }

    @classmethod
    def skipped(cls, task_id: str, evaluator: str, reason: str) -> EvaluationResult:
        return cls(
            task_id=task_id,
            evaluator=evaluator,
            metrics={},
            primary_metric="score",
            score=float("nan"),
            passed=False,
            skipped_reason=reason,
        )


class BaseEvaluator:
    """所有评测器的基类。子类实现 :meth:`evaluate`。"""

    name: str = "base"

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        self.options = dict(options or {})

    def evaluate(
        self,
        task: BenchmarkTask,
        record: SessionRecord,
        *,
        asset: GaussianAsset | None = None,
    ) -> EvaluationResult:  # pragma: no cover - 抽象
        raise NotImplementedError

    def __call__(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        if not task.has_ground_truth and self.requires_ground_truth:
            return EvaluationResult.skipped(task.task_id, self.name, "task has no ground_truth")
        try:
            return self.evaluate(task, record, asset=asset)
        except EvaluatorSkipped as exc:
            return EvaluationResult.skipped(task.task_id, self.name, str(exc))

    @property
    def requires_ground_truth(self) -> bool:
        return True
