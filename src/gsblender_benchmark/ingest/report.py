"""外部评测报告：聚合多个 :class:`ExternalEvaluation`，回答「为什么有/没有分」。

报告必须同时给出 ``S_total`` 与覆盖率：只报总分不报 ``not_evaluable``，会把
「没跑出最终资产」伪装成「模型做得差」；只报覆盖率不报分数，则无法比较能力。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Iterable

from .external_run import ExternalEvaluation

__all__ = ["ExternalReport", "summarize_external", "write_external_report"]


@dataclass
class ExternalReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    evaluated: int = 0
    partial: int = 0
    not_evaluable: int = 0
    evaluator_error: int = 0
    passed: int = 0
    scoreable: int = 0
    scores: list[float] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)
    evidence_levels: dict[str, int] = field(default_factory=dict)
    benchmark_status: dict[str, int] = field(default_factory=dict)
    external_status: dict[str, int] = field(default_factory=dict)
    profiles: dict[str, int] = field(default_factory=dict)
    asset_tiers: dict[str, int] = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: int = 0
    failed_calls: int = 0
    blocked_calls: int = 0
    wall_time_s: float = 0.0

    @property
    def evaluation_coverage(self) -> float:
        return (self.scoreable / self.total) if self.total else 0.0

    @property
    def scoreable_rate(self) -> float:
        return self.evaluation_coverage

    @property
    def mean_score(self) -> float | None:
        return (sum(self.scores) / len(self.scores)) if self.scores else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "evaluated": self.evaluated,
            "partial": self.partial,
            "not_evaluable": self.not_evaluable,
            "evaluator_error": self.evaluator_error,
            "passed": self.passed,
            "scoreable": self.scoreable,
            "evaluation_coverage": self.evaluation_coverage,
            "scoreable_rate": self.scoreable_rate,
            "mean_score": self.mean_score,
            "reasons": dict(self.reasons),
            "evidence_levels": dict(self.evidence_levels),
            "benchmark_status": dict(self.benchmark_status),
            "external_status": dict(self.external_status),
            "profiles": dict(self.profiles),
            "asset_tiers": dict(self.asset_tiers),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tool_calls": self.tool_calls,
            "failed_calls": self.failed_calls,
            "blocked_calls": self.blocked_calls,
            "wall_time_s": self.wall_time_s,
            "rows": list(self.rows),
        }

    def to_markdown(self) -> str:
        lines = [
            "# External run evaluation",
            "",
            f"- tasks: {self.total}",
            f"- scoreable: {self.scoreable} ({self.evaluation_coverage:.1%})",
            f"- mean score: {self.mean_score if self.mean_score is None else f'{self.mean_score:.4f}'}",
            f"- passed: {self.passed}",
            f"- not_evaluable: {self.not_evaluable}",
            f"- evaluator_error: {self.evaluator_error}",
            "",
            "| task | external | benchmark | evaluation | evidence | score | reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in self.rows:
            score = row.get("score")
            lines.append(
                "| {task_id} | {external_status} | {benchmark_status} | {evaluation_status} | {evidence_level} | "
                "{score} | {reason} |".format(
                    task_id=row.get("task_id"),
                    external_status=row.get("external_status"),
                    benchmark_status=row.get("benchmark_status"),
                    evaluation_status=row.get("evaluation_status"),
                    evidence_level=row.get("evidence_level"),
                    score="—" if score is None else f"{float(score):.4f}",
                    reason=row.get("not_evaluable_reason") or "",
                )
            )
        return "\n".join(lines) + "\n"


def summarize_external(evaluations: Iterable[ExternalEvaluation]) -> ExternalReport:
    report = ExternalReport()
    for evaluation in evaluations:
        data = evaluation.to_dict()
        report.rows.append(data)
        report.total += 1
        status = data.get("evaluation_status")
        if status == "evaluated":
            report.evaluated += 1
        elif status == "partial":
            report.partial += 1
        elif status == "not_evaluable":
            report.not_evaluable += 1
        elif status == "evaluator_error":
            report.evaluator_error += 1
        if data.get("passed"):
            report.passed += 1
        if data.get("score") is not None:
            report.scores.append(float(data["score"]))
            report.scoreable += 1
        reason = data.get("not_evaluable_reason") or data.get("error") or "none"
        report.reasons[str(reason)] = report.reasons.get(str(reason), 0) + 1
        level = str(data.get("evidence_level") or "E0")
        report.evidence_levels[level] = report.evidence_levels.get(level, 0) + 1
        bstatus = str(data.get("benchmark_status") or "unknown")
        report.benchmark_status[bstatus] = report.benchmark_status.get(bstatus, 0) + 1
        estatus = str(data.get("external_status") or "unknown")
        report.external_status[estatus] = report.external_status.get(estatus, 0) + 1
        profile = str((data.get("metrics") or {}).get("toolset_profile") or data.get("toolset_profile") or "unknown")
        report.profiles[profile] = report.profiles.get(profile, 0) + 1
        tier = str(data.get("asset_tier") or "unknown")
        report.asset_tiers[tier] = report.asset_tiers.get(tier, 0) + 1
        stats = data.get("stats") or {}
        report.tokens_in += int(stats.get("tokens_in") or 0)
        report.tokens_out += int(stats.get("tokens_out") or 0)
        report.tool_calls += int(stats.get("tool_calls") or 0)
        report.failed_calls += int(stats.get("failed_calls") or 0)
        report.blocked_calls += int(stats.get("blocked_calls") or 0)
        report.wall_time_s += float(stats.get("wall_time_s") or 0.0)
    report.reasons = dict(sorted(Counter(report.reasons).items()))
    return report


def write_external_report(evaluations: Iterable[ExternalEvaluation], path: str | Path) -> ExternalReport:
    report = summarize_external(evaluations)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return report
