"""Leaderboard（开发清单 §9.2）。

硬性规则：

* 以 **Benchmark 版本 + 数据集版本** 为键分榜，不同版本的分数不混排；
* Model Evaluation 与 Agent Evaluation 分开两个榜；
* 每条提交包含模型名/版本、Agent 框架、Blender/Renderer、硬件；
* 提交结果文件时先做格式校验，再入库；
* 支持 public / private 两个可见性级别。

存储用单个 JSON 文件（``leaderboard.json``），便于随仓库或单独发布，
不需要数据库即可支撑论文投稿阶段的提交量。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Iterable

from ..evaluators.metrics import higher_is_better
from ..utils import load_json, write_json_atomic
from .metrics import CATEGORIES, DEFAULT_CATEGORY_WEIGHTS

__all__ = [
    "BOARDS",
    "LeaderboardEntry",
    "Leaderboard",
    "REQUIRED_SUBMISSION_FIELDS",
    "validate_submission",
]

#: 五个独立榜单（开发清单 §9.2）。
#: 榜单：八大生产类别各一榜 + 五维验收 + 效率。维度榜用 ``dimensions.<name>`` 形式索引。
BOARDS = (
    "structured",
    "repair",
    "optimization",
    "material",
    "scene",
    "engineering",
    "creation",
    "grand_challenge",
    "dimensions.structural_quality",
    "dimensions.visual_quality",
    "dimensions.physical_quality",
    "dimensions.editability",
    "dimensions.production_quality",
    "efficiency",
)

REQUIRED_SUBMISSION_FIELDS = (
    "benchmark_version",
    "dataset_version",
    "evaluation_mode",
    "agent",
    "scoreboard",
    "environment",
)


def validate_submission(payload: dict[str, Any]) -> list[str]:
    """校验提交的结果文件格式。返回错误列表，空表示通过。"""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["submission must be a JSON object"]
    for key in REQUIRED_SUBMISSION_FIELDS:
        if key not in payload:
            errors.append(f"missing '{key}'")
    if errors:
        return errors
    agent = payload["agent"]
    if not isinstance(agent, dict) or not agent.get("name"):
        errors.append("agent.name is required")
    if payload["evaluation_mode"] not in ("model", "agent"):
        errors.append("evaluation_mode must be 'model' or 'agent'")
    board = payload["scoreboard"]
    if not isinstance(board, dict) or "categories" not in board:
        errors.append("scoreboard.categories is required")
    else:
        missing = [c for c in CATEGORIES if c not in board["categories"]]
        if missing:
            errors.append(f"scoreboard is missing categories: {missing}")
    env = payload["environment"]
    for key in ("blender", "renderer", "python"):
        if key not in env:
            errors.append(f"environment.{key} is required")
    version = str(payload["benchmark_version"])
    if any(str(c.get("version", "")) not in ("", version) for c in (board.get("categories") or {}).values()):
        errors.append("task results must come from the same benchmark_version")
    return errors


@dataclass
class LeaderboardEntry:
    agent_name: str
    model: str | None
    framework: str | None
    benchmark_version: str
    dataset_version: str
    evaluation_mode: str
    scores: dict[str, float | None]
    total: float | None
    efficiency: dict[str, float] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    visibility: str = "public"
    submitted_at: float = field(default_factory=time.time)
    tasks: int = 0
    completion_rate: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_submission(cls, payload: dict[str, Any], *, visibility: str = "public") -> LeaderboardEntry:
        errors = validate_submission(payload)
        if errors:
            raise ValueError("invalid submission: " + "; ".join(errors))
        agent = payload["agent"]
        board = payload["scoreboard"]
        scores = {name: (board["categories"].get(name) or {}).get("score") for name in CATEGORIES}
        tool_usage = payload.get("tool_usage") or {}
        timing = payload.get("timing") or {}
        efficiency = {
            "avg_tool_calls": float(tool_usage.get("mean_calls") or 0.0),
            "avg_time_s": float(timing.get("mean_s") or 0.0),
            "tool_calls": float(tool_usage.get("total_calls") or 0.0),
        }
        return cls(
            agent_name=str(agent["name"]),
            model=agent.get("model"),
            framework=agent.get("framework"),
            benchmark_version=str(payload["benchmark_version"]),
            dataset_version=str(payload["dataset_version"]),
            evaluation_mode=str(payload["evaluation_mode"]),
            scores=scores,
            total=board.get("total"),
            efficiency=efficiency,
            environment=dict(payload["environment"]),
            visibility=visibility,
            tasks=int(payload.get("totals", {}).get("tasks") or 0),
            completion_rate=float(payload.get("totals", {}).get("task_completion_rate") or 0.0),
            extra={
                "hardware": payload["environment"].get("gpu"),
                "source_run": payload.get("run_id"),
                # 五维验收 + 两个贯穿维度随提交一起保存，供维度榜使用
                "dimensions": dict((payload.get("scoreboard") or {}).get("dimensions") or {}),
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "model": self.model,
            "framework": self.framework,
            "benchmark_version": self.benchmark_version,
            "dataset_version": self.dataset_version,
            "evaluation_mode": self.evaluation_mode,
            "scores": dict(self.scores),
            "total": self.total,
            "efficiency": dict(self.efficiency),
            "environment": dict(self.environment),
            "visibility": self.visibility,
            "submitted_at": self.submitted_at,
            "tasks": self.tasks,
            "completion_rate": self.completion_rate,
            **self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeaderboardEntry:
        known = {"agent_name", "model", "framework", "benchmark_version", "dataset_version", "evaluation_mode",
                 "scores", "total", "efficiency", "environment", "visibility", "submitted_at", "tasks", "completion_rate"}
        return cls(
            agent_name=data["agent_name"],
            model=data.get("model"),
            framework=data.get("framework"),
            benchmark_version=str(data["benchmark_version"]),
            dataset_version=str(data["dataset_version"]),
            evaluation_mode=str(data["evaluation_mode"]),
            scores=dict(data.get("scores") or {}),
            total=data.get("total"),
            efficiency=dict(data.get("efficiency") or {}),
            environment=dict(data.get("environment") or {}),
            visibility=data.get("visibility", "public"),
            submitted_at=float(data.get("submitted_at", 0.0)),
            tasks=int(data.get("tasks", 0)),
            completion_rate=float(data.get("completion_rate", 0.0)),
            extra={k: v for k, v in data.items() if k not in known},
        )


def _board_score(entry: LeaderboardEntry, board: str) -> float | None:
    """榜单分数：类别榜直接取 ``scores[category]``，维度榜取 ``extra["dimensions"]``。"""
    if board.startswith("dimensions."):
        return _board_score_of({"dimensions": (entry.extra or {}).get("dimensions")}, board)
    value = entry.scores.get(board)
    return None if value is None else float(value)


def _board_score_of(row: dict[str, Any], board: str) -> float | None:
    if board.startswith("dimensions."):
        dims = row.get("dimensions") or {}
        value = dims.get(board.split(".", 1)[1])
        if isinstance(value, dict):
            value = value.get("mean")
        return None if value is None else float(value)
    value = (row.get("scores") or {}).get(board)
    return None if value is None else float(value)


class Leaderboard:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.entries: list[LeaderboardEntry] = []
        self.category_weights = dict(DEFAULT_CATEGORY_WEIGHTS)
        if self.path and self.path.is_file():
            data = load_json(self.path)
            self.entries = [LeaderboardEntry.from_dict(e) for e in data.get("entries", [])]
            self.category_weights = dict(data.get("category_weights") or self.category_weights)

    # ---- 提交 -----------------------------------------------------------
    def submit(self, payload: dict[str, Any], *, visibility: str = "public") -> LeaderboardEntry:
        entry = LeaderboardEntry.from_submission(payload, visibility=visibility)
        key = (entry.agent_name, entry.model, entry.benchmark_version, entry.dataset_version, entry.evaluation_mode)
        self.entries = [
            e
            for e in self.entries
            if (e.agent_name, e.model, e.benchmark_version, e.dataset_version, e.evaluation_mode) != key
        ]
        self.entries.append(entry)
        self.save()
        return entry

    def save(self) -> None:
        if not self.path:
            return
        write_json_atomic(
            self.path,
            {
                "category_weights": self.category_weights,
                "entries": [e.to_dict() for e in self.entries],
            },
        )

    # ---- 查询 -----------------------------------------------------------
    def boards(
        self,
        *,
        benchmark_version: str,
        dataset_version: str | None = None,
        evaluation_mode: str = "agent",
        include_private: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """按固定版本出榜。不同版本的条目一律不进入同一个榜。"""
        entries = [
            e
            for e in self.entries
            if e.benchmark_version == benchmark_version
            and e.evaluation_mode == evaluation_mode
            and (dataset_version is None or e.dataset_version == dataset_version)
            and (include_private or e.visibility == "public")
        ]
        out: dict[str, list[dict[str, Any]]] = {}
        for board in BOARDS:
            if board == "efficiency":
                ranked = sorted(entries, key=lambda e: (e.efficiency.get("avg_tool_calls") or 1e9, e.efficiency.get("avg_time_s") or 1e9))
                out[board] = [{"rank": i + 1, **e.to_dict()} for i, e in enumerate(ranked)]
            else:
                ranked = sorted(
                    [e for e in entries if _board_score(e, board) is not None],
                    key=lambda e: -(_board_score(e, board) or 0.0),
                )
                out[board] = [{"rank": i + 1, **e.to_dict()} for i, e in enumerate(ranked)]
        return out

    def to_markdown(self, *, benchmark_version: str, dataset_version: str | None = None, evaluation_mode: str = "agent") -> str:
        boards = self.boards(benchmark_version=benchmark_version, dataset_version=dataset_version, evaluation_mode=evaluation_mode)
        lines = [
            f"# GSBlender Benchmark Leaderboard ({evaluation_mode})",
            "",
            f"Benchmark `{benchmark_version}` / dataset `{dataset_version or 'any'}`。",
            "不同数据集版本的分数不可混排。",
            "",
        ]
        titles = {
            "structured": "Structured（P01–P03）",
            "repair": "Repair（P04–P05）",
            "optimization": "Optimization（P06）",
            "material": "Material（P07–P10）",
            "scene": "Scene（P11–P12）",
            "engineering": "Engineering（P13/P16）",
            "creation": "Creation（P14–P15）",
            "grand_challenge": "Grand Challenge（G01–G05）",
            "dimensions.structural_quality": "Dimension · Structural Quality",
            "dimensions.visual_quality": "Dimension · Visual Quality",
            "dimensions.physical_quality": "Dimension · Physical Quality",
            "dimensions.editability": "Dimension · Editability",
            "dimensions.production_quality": "Dimension · Production Quality",
            "efficiency": "Efficiency",
        }
        for board, rows in boards.items():
            lines += [f"## {titles[board]}", ""]
            if board == "efficiency":
                lines += ["| # | agent | model | avg tool calls | avg time (s) |", "| --- | --- | --- | --- | --- |"]
                lines += [f"| {r['rank']} | {r['agent_name']} | {r['model'] or '–'} | {r['efficiency'].get('avg_tool_calls')} | {r['efficiency'].get('avg_time_s')} |" for r in rows]
            else:
                lines += ["| # | agent | model | score | framework | Blender | Renderer | GPU |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
                lines += [
                    f"| {r['rank']} | {r['agent_name']} | {r['model'] or '–'} | {(_board_score_of(r, board) or 0):.4f} | "
                    f"{r['framework'] or '–'} | {r['environment'].get('blender') or '–'} | {r['environment'].get('renderer') or '–'} | "
                    f"{r['environment'].get('gpu') or '–'} |"
                    for r in rows
                ]
            if not rows:
                lines.append("_(暂无提交)_")
            lines.append("")
        return "\n".join(lines)

    def task_details(self, agent_name: str, benchmark_version: str) -> list[dict[str, Any]]:
        out = []
        for entry in self.entries:
            if entry.agent_name == agent_name and entry.benchmark_version == benchmark_version:
                out.append({"model": entry.model, "detail_path": entry.extra.get("detail_path"), "tasks": entry.tasks})
        return out

    def ingest_report_dir(self, report_dir: str | Path, *, visibility: str = "public") -> list[LeaderboardEntry]:
        """批量导入 ``reports/<run>/summary.json``。"""
        report_dir = Path(report_dir)
        files = [report_dir] if report_dir.is_file() else sorted(report_dir.rglob("summary.json"))
        entries = []
        for path in files:
            payload = load_json(path)
            payload.setdefault("summary_path", str(path))
            entry = self.submit(payload, visibility=visibility)
            entry.extra["detail_path"] = str(path)
            entries.append(entry)
        self.save()
        return entries


def rank_by(metric: str) -> bool:
    """返回该指标是否越大越好（供 UI 排序）。"""
    return higher_is_better(metric)


def summarize_entries(entries: Iterable[LeaderboardEntry]) -> dict[str, Any]:
    entries = list(entries)
    return {
        "count": len(entries),
        "agents": sorted({e.agent_name for e in entries}),
        "versions": sorted({e.benchmark_version for e in entries}),
    }
