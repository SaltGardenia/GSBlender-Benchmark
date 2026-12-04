"""结果聚合与综合评分（开发清单 §9.1 / §9.3）。

四大类分数：

``S_total = w_u S_u + w_e S_e + w_p S_p + w_a S_a``

权重必须公开，并且只在固定 Benchmark 版本与数据集版本下可比。
第一版默认权重刻意标为 ``provisional``——开发清单要求正式权重由实验确定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from collections.abc import Iterable

import numpy as np

from ..evaluators.metrics import aggregate, higher_is_better

__all__ = [
    "CATEGORIES",
    "DEFAULT_CATEGORY_WEIGHTS",
    "CategoryScore",
    "ScoreBoard",
    "compute_scores",
    "group_outcomes",
]

CATEGORIES = ("understanding", "editing", "reconstruction", "autonomous")

#: 权重依据：开发清单 §9.3 指出四类权重需在正式发布前由实验确定。
#: 这里的取值是「基础能力 + 编辑 + 物理重建 + 自主」均衡的先验值，报告中必须标注 provisional。
DEFAULT_CATEGORY_WEIGHTS = {
    "understanding": 0.25,
    "editing": 0.30,
    "reconstruction": 0.25,
    "autonomous": 0.20,
}


def _normalized_for_ranking(metric: str, value: float | None) -> float | None:
    """仅用于排行榜排序的归一化方向（越小越好的指标取负）。

    Leaderboard 不把不同指标混成一个总分，只保证排序方向正确。
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return -float(value) if not higher_is_better(metric) else float(value)


@dataclass
class CategoryScore:
    category: str
    score: float | None
    weight: float
    n_tasks: int
    n_done: int
    n_failed: int
    n_skipped: int
    completion_rate: float
    std: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "score": self.score,
            "weight": self.weight,
            "tasks": self.n_tasks,
            "done": self.n_done,
            "failed": self.n_failed,
            "skipped": self.n_skipped,
            "completion_rate": self.completion_rate,
            "std": self.std,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "metrics": self.metrics,
        }


@dataclass
class ScoreBoard:
    total: float | None
    weights: dict[str, float]
    categories: dict[str, CategoryScore]
    weight_source: str = "provisional"
    n_tasks: int = 0
    n_done: int = 0
    evaluation_mode: str | None = None
    benchmark_version: str | None = None
    dataset_version: str | None = None
    by_difficulty: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_representation: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "weights": dict(self.weights),
            "weight_source": self.weight_source,
            "categories": {k: v.to_dict() for k, v in self.categories.items()},
            "tasks": self.n_tasks,
            "done": self.n_done,
            "evaluation_mode": self.evaluation_mode,
            "benchmark_version": self.benchmark_version,
            "dataset_version": self.dataset_version,
            "by_difficulty": self.by_difficulty,
            "by_representation": self.by_representation,
        }


def _is_done(outcome: Any) -> bool:
    """已完成并成功评测的任务（``ok`` 或带少量工具失败的 ``partial``）。"""
    return outcome.status in ("ok", "partial") and outcome.result is not None and outcome.result.ok


def compute_scores(
    outcomes: Iterable[Any],
    *,
    weights: dict[str, float] | None = None,
    weight_source: str = "provisional",
    evaluation_mode: str | None = None,
    benchmark_version: str | None = None,
    dataset_version: str | None = None,
) -> ScoreBoard:
    outcomes = list(outcomes)
    weights = dict(weights or DEFAULT_CATEGORY_WEIGHTS)
    categories: dict[str, CategoryScore] = {}
    for category in CATEGORIES:
        subset = [o for o in outcomes if getattr(o.task.category, "value", o.task.category) == category]
        done = [o for o in subset if _is_done(o)]
        failed = [o for o in subset if o.status in ("failed", "timeout")]
        skipped = [o for o in subset if o.status == "skipped"]
        values = [float(o.result.score) for o in done if o.result is not None and np.isfinite(o.result.score)]
        weights_list = [float(o.task.weight) for o in done]
        stats = aggregate(values, weights=weights_list) if values else None
        metric_values: dict[str, list[float]] = {}
        for o in done:
            for metric, value in (o.result.metrics or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                    metric_values.setdefault(metric, []).append(float(value))
        category_metrics = {name: aggregate(vals) for name, vals in sorted(metric_values.items())}
        score = None
        if stats is not None:
            weighted = stats.get("weighted_mean")
            score = float(weighted) if weighted is not None else stats.get("mean")
            score = float(np.clip(score, 0.0, 1.0))
        categories[category] = CategoryScore(
            category=category,
            score=score,
            weight=float(weights.get(category, 0.0)),
            n_tasks=len(subset),
            n_done=len(done),
            n_failed=len(failed),
            n_skipped=len(skipped),
            completion_rate=(len(done) / len(subset)) if subset else 0.0,
            std=None if stats is None else stats.get("std"),
            ci_low=None if stats is None else stats.get("ci_low"),
            ci_high=None if stats is None else stats.get("ci_high"),
            metrics=category_metrics,
        )

    usable = {c: s for c, s in categories.items() if s.score is not None}
    if usable:
        weight_sum = sum(max(s.weight, 0.0) for s in usable.values())
        if weight_sum > 0:
            total = sum(s.score * max(s.weight, 0.0) for s in usable.values()) / weight_sum
        else:
            total = float(np.mean([s.score for s in usable.values()]))
    else:
        total = None

    by_difficulty: dict[str, dict[str, Any]] = {}
    for difficulty in sorted({getattr(o.task.difficulty, "value", o.task.difficulty) for o in outcomes}):
        subset = [o for o in outcomes if getattr(o.task.difficulty, "value", o.task.difficulty) == difficulty]
        done = [o for o in subset if _is_done(o)]
        vals = [float(o.result.score) for o in done]
        by_difficulty[difficulty] = {
            "tasks": len(subset),
            "done": len(done),
            **(aggregate(vals) if vals else {"n": 0, "mean": None}),
        }
    by_representation: dict[str, dict[str, Any]] = {}
    for rep in sorted({getattr(o.task.representation, "value", o.task.representation) for o in outcomes}):
        subset = [o for o in outcomes if getattr(o.task.representation, "value", o.task.representation) == rep]
        done = [o for o in subset if _is_done(o)]
        vals = [float(o.result.score) for o in done]
        by_representation[rep] = {"tasks": len(subset), "done": len(done), **(aggregate(vals) if vals else {"n": 0, "mean": None})}

    return ScoreBoard(
        total=total,
        weights={c: float(weights.get(c, 0.0)) for c in CATEGORIES},
        categories=categories,
        weight_source=weight_source,
        n_tasks=len(outcomes),
        n_done=sum(1 for o in outcomes if _is_done(o)),
        evaluation_mode=evaluation_mode,
        benchmark_version=benchmark_version,
        dataset_version=dataset_version,
        by_difficulty=by_difficulty,
        by_representation=by_representation,
    )


def group_outcomes(outcomes: Iterable[Any], key: str) -> dict[str, list[Any]]:
    """按 ``category`` / ``difficulty`` / ``representation`` / ``evaluator`` 分组。"""
    out: dict[str, list[Any]] = {}
    for outcome in outcomes:
        if key == "evaluator":
            value = outcome.task.evaluation.evaluator
        else:
            value = getattr(getattr(outcome.task, key), "value", getattr(outcome.task, key, "unknown"))
        out.setdefault(str(value), []).append(outcome)
    return out
