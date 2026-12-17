"""结果聚合与综合评分（生产 Benchmark §八）。

八类生产分数（六大类 + Grand Challenge 与其他）：

``S_total = Σ w_c S_c / Σ w_c``

同时汇总**五维验收指标**（结构 / 视觉 / 物理 / 可编辑 / 交付）与
**两个贯穿维度**（Modification Scope Accuracy、Recovery & Reproducibility），
这两部分让「总分高但结构没拆对」「总分高但改了不该改的东西」一眼可见。

权重必须公开，并且只在固定 Benchmark 版本与数据集版本下可比。
第一版默认权重刻意标为 ``provisional``——正式权重由实验确定。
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
    "PRODUCTION_DIMENSIONS",
    "CategoryScore",
    "ScoreBoard",
    "compute_scores",
    "group_outcomes",
]

CATEGORIES = (
    "structured",
    "repair",
    "optimization",
    "material",
    "scene",
    "engineering",
    "creation",
    "grand_challenge",
)

#: 权重依据：任务清单 §十 的优先级（结构 > 材料 > 创作/工程 > Grand Challenge）。
#: Grand Challenge 是长流程复合任务，权重最高；报告中必须标注 provisional。
DEFAULT_CATEGORY_WEIGHTS = {
    "structured": 0.18,
    "repair": 0.12,
    "optimization": 0.08,
    "material": 0.18,
    "scene": 0.10,
    "engineering": 0.08,
    "creation": 0.10,
    "grand_challenge": 0.16,
}

#: 五维验收 + 两个贯穿维度（与 ``core.task.PRODUCTION_DIMENSIONS`` 一致）。
PRODUCTION_DIMENSIONS = (
    "structural_quality",
    "visual_quality",
    "physical_quality",
    "editability",
    "production_quality",
    "modification_scope_accuracy",
    "recovery_reproducibility",
)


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
    #: 五维验收 + 两个贯穿维度：维度名 -> {mean, n, std, ci_low, ci_high}
    dimensions: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: 失败归因：原因码 -> 任务数（见 :data:`~..core.runner.FAILURE_REASONS`）。
    failure_reasons: dict[str, int] = field(default_factory=dict)
    #: 各终态的任务数。
    status_counts: dict[str, int] = field(default_factory=dict)
    #: 评测器自身崩溃：``task_id -> {位置: 错误信息}``。子评测器抛异常时任务不会
    #: 变成 ``failed``，分数却因此偏低——不在报告里显式列出来就会被当成「模型做得差」。
    evaluator_errors: dict[str, dict[str, str]] = field(default_factory=dict)
    #: 可评任务 / 全部任务；只报 S_total 不报覆盖率会掩盖「没跑出资产」。
    evaluation_coverage: float = 0.0
    scoreable_rate: float = 0.0
    not_evaluable_reasons: dict[str, int] = field(default_factory=dict)
    #: 证据等级分布（E0–E3）与工具集 profile 分布。
    evidence_levels: dict[str, int] = field(default_factory=dict)
    toolset_profiles: dict[str, int] = field(default_factory=dict)
    #: 资产层级分布（synthetic / production）；混合层级时报告必须禁止横向比较。
    asset_tiers: dict[str, int] = field(default_factory=dict)

    @property
    def tier_mixed(self) -> bool:
        return len([tier for tier in self.asset_tiers if tier != "unknown"]) > 1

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
            "dimensions": self.dimensions,
            "failure_reasons": dict(self.failure_reasons),
            "status_counts": dict(self.status_counts),
            "evaluator_errors": {k: dict(v) for k, v in self.evaluator_errors.items()},
            "evaluation_coverage": self.evaluation_coverage,
            "scoreable_rate": self.scoreable_rate,
            "not_evaluable_reasons": dict(self.not_evaluable_reasons),
            "evidence_levels": dict(self.evidence_levels),
            "toolset_profiles": dict(self.toolset_profiles),
            "asset_tiers": dict(self.asset_tiers),
            "tier_mixed": self.tier_mixed,
        }


def _is_done(outcome: Any) -> bool:
    """已完成并成功评测的任务（``ok`` 或带少量工具失败的 ``partial``）。"""
    return outcome.status in ("ok", "partial") and outcome.result is not None and outcome.result.ok


#: 嵌套指标展开时，用来拼名字的分隔符（``dimensions.geometric_validity``）。
METRIC_NESTED_SEPARATOR = "."

#: ``dimensions`` 子表里不是独立维度、只用于汇总的键。
_NON_DIMENSION_KEYS = frozenset({"overall"})


def _flatten_metrics(metrics: dict[str, Any], prefix: str | None = None) -> dict[str, Any]:
    """把嵌套的数值指标展开成 ``a.b.c`` 的扁平键。

    ``dimensions`` 这类子字典如果原样留在指标里，会被聚合逻辑整体跳过，
    结果是「报告里维度一栏全空」——这正是 M0 要消灭的假信号。展开后
    ``dimensions.geometric_validity`` 等叶子指标都能进入均值。
    """
    out: dict[str, Any] = {}
    for key, value in metrics.items():
        if prefix == "dimensions" and key in _NON_DIMENSION_KEYS:
            continue
        name = f"{prefix}{METRIC_NESTED_SEPARATOR}{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flatten_metrics(value, name))
        else:
            out[name] = value
    return out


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
        skipped = [o for o in subset if o.status in ("skipped", "evaluator_error")]
        values = [float(o.result.score) for o in done if o.result is not None and np.isfinite(o.result.score)]
        weights_list = [float(o.task.weight) for o in done]
        stats = aggregate(values, weights=weights_list) if values else None
        metric_values: dict[str, list[float]] = {}
        for o in done:
            for metric, value in _flatten_metrics(o.result.metrics or {}).items():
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
    dimensions = _dimension_summary(outcomes)
    evaluation_coverage, not_evaluable_reasons = _coverage(outcomes)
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
        dimensions=dimensions,
        failure_reasons=_count_by(outcomes, "reason", fallback=_reason_of),
        status_counts=_count_by(outcomes, "status"),
        evaluator_errors=_evaluator_errors(outcomes),
        evaluation_coverage=evaluation_coverage,
        scoreable_rate=evaluation_coverage,
        not_evaluable_reasons=not_evaluable_reasons,
        evidence_levels=_evidence_levels(outcomes),
        toolset_profiles=_toolset_profiles(outcomes),
        asset_tiers=_asset_tiers(outcomes),
    )


def _coverage(outcomes: list[Any]) -> tuple[float, dict[str, int]]:
    total = len(outcomes)
    if not total:
        return 0.0, {}
    scoreable = 0
    reasons: dict[str, int] = {}
    for outcome in outcomes:
        result = getattr(outcome, "result", None)
        if result is not None and not getattr(result, "skipped_reason", None):
            scoreable += 1
        else:
            reason = getattr(outcome, "reason", None) or getattr(result, "skipped_reason", None) or getattr(outcome, "status", "unknown")
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
    return scoreable / total, dict(sorted(reasons.items()))


def _evidence_levels(outcomes: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        result = getattr(outcome, "result", None)
        metrics = getattr(result, "metrics", None) or {}
        level = (metrics.get("evidence") or {}).get("evidence_level") if isinstance(metrics.get("evidence"), dict) else None
        level = str(level or "unknown")
        counts[level] = counts.get(level, 0) + 1
    return dict(sorted(counts.items()))


def _toolset_profiles(outcomes: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        task = getattr(outcome, "task", None)
        profile = getattr(getattr(task, "constraints", None), "toolset_profile", None) or "unknown"
        counts[str(profile)] = counts.get(str(profile), 0) + 1
    return dict(sorted(counts.items()))


def _asset_tiers(outcomes: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        environment = getattr(outcome, "environment", None) or {}
        tier = str(environment.get("asset_tier") or "unknown")
        counts[tier] = counts.get(tier, 0) + 1
    return dict(sorted(counts.items()))


def _evaluator_errors(outcomes: Iterable[Any]) -> dict[str, dict[str, str]]:
    """收集评测器自身抛出的异常（含 grand challenge 的子评测）。

    这类错误不会把任务判成 ``failed``——分数只是偏低。若不单独列出，报告里
    看起来和「模型没做好」完全一样，归因就无从谈起。
    """
    found: dict[str, dict[str, str]] = {}
    for outcome in outcomes:
        result = getattr(outcome, "result", None)
        if result is None:
            continue
        errors: dict[str, str] = {}
        details = getattr(result, "details", None)
        if isinstance(details, dict):
            if details.get("evaluator_error"):
                errors[""] = str(details["evaluator_error"])
            for part, message in dict(details.get("evaluator_errors") or {}).items():
                errors[str(part)] = str(message)
        metrics = getattr(result, "metrics", None)
        if isinstance(metrics, dict):
            for part, message in dict(metrics.get("part_errors") or {}).items():
                errors.setdefault(str(part), str(message))
        if errors:
            found[str(outcome.task.task_id)] = errors
    return dict(sorted(found.items()))


def _reason_of(outcome: Any) -> str:
    """旧任务结果没有 ``reason``：按状态回退，保证归因表不会空着。"""
    return str(getattr(outcome, "status", "unknown"))


def _count_by(outcomes: Iterable[Any], attr: str, *, fallback: Any = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        value = getattr(outcome, attr, None)
        if value is None and fallback is not None:
            value = fallback(outcome)
        if value is None:
            continue
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _dimension_summary(outcomes: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """汇总五维验收 + 两个贯穿维度。

    只统计任务结果里真实出现的维度：材料任务不评 editability 时，
    该维度不会因为「没写」而被当成 1.0。维度集合也按实际出现动态收集，
    任务自定义的维度名同样会被统计。

    ``dimensions.overall`` 是 :func:`assemble` 写进去的聚合分，不是独立维度，
    汇总时排除（它恒等于任务分，混进来只会重复加权）。
    """
    values: dict[str, list[float]] = {name: [] for name in PRODUCTION_DIMENSIONS}
    for outcome in outcomes:
        if not _is_done(outcome):
            continue
        dims = ((outcome.result.metrics or {}).get("dimensions") or {}) if outcome.result else {}
        for name, value in dims.items():
            if name in _NON_DIMENSION_KEYS:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                values.setdefault(name, []).append(float(value))
        # MSA / Recovery 也可能由 evaluator 直接给出（不经过维度表）
        for name in ("modification_scope_accuracy", "recovery_reproducibility"):
            value = (outcome.result.metrics or {}).get(name) if outcome.result else None
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                if name not in dims:
                    values[name].append(float(value))
    ordered = {name: values[name] for name in PRODUCTION_DIMENSIONS}
    for name in sorted(values):
        if name not in ordered:
            ordered[name] = values[name]
    return {name: (aggregate(vals) if vals else {"n": 0, "mean": None}) for name, vals in ordered.items()}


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
