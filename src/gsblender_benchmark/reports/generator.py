"""报告生成（开发清单 §9.1）。

输出：``summary.json``（机器可读）、``report.md``（人类可读）、
``tasks.csv`` 与 ``metrics.csv``（便于外部分析），以及失败案例清单。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Iterable

from ..utils import ensure_dir, write_json_atomic
from .metrics import CATEGORIES, ScoreBoard, compute_scores

__all__ = ["ReportGenerator", "build_report_payload", "render_markdown", "write_csv", "export_summary_blurb"]


def _pass_threshold(outcomes: list[Any]) -> float | None:
    """任务通过阈值：全部任务一致时返回该值，否则返回 None（逐任务不同）。"""
    thresholds = {
        float(getattr(o.task, "evaluation", None).pass_threshold)
        for o in outcomes
        if getattr(o, "task", None) is not None and getattr(o.task, "evaluation", None) is not None
    }
    return thresholds.pop() if len(thresholds) == 1 else None


def _outcome_dict(outcome: Any) -> dict[str, Any]:
    if hasattr(outcome, "to_dict"):
        return outcome.to_dict()
    return dict(outcome)


def build_report_payload(
    outcomes: Iterable[Any],
    *,
    weights: dict[str, float] | None = None,
    environment: dict[str, Any] | None = None,
    agent: dict[str, Any] | None = None,
    run_id: str | None = None,
    evaluation_mode: str | None = None,
    benchmark_version: str | None = None,
    dataset_version: str | None = None,
    weight_source: str = "provisional",
) -> dict[str, Any]:
    """把任务结果聚合成完整报告数据（JSON 友好）。"""
    outcomes = list(outcomes)
    board: ScoreBoard = compute_scores(
        outcomes,
        weights=weights,
        weight_source=weight_source,
        evaluation_mode=evaluation_mode,
        benchmark_version=benchmark_version,
        dataset_version=dataset_version,
    )
    tasks = [_outcome_dict(o) for o in outcomes]
    failures = [t for t in tasks if t["status"] in ("failed", "timeout")]
    skipped = [t for t in tasks if t["status"] == "skipped"]
    tool_stats = _tool_stats(outcomes)
    timing = _timing(outcomes)
    gpu = {
        "gpu": (environment or {}).get("gpu"),
        "cuda": (environment or {}).get("cuda"),
        "peak_memory_mb": _peak_memory_mb(outcomes),
    }
    return {
        "run_id": run_id,
        "benchmark_version": benchmark_version,
        "dataset_version": dataset_version,
        "evaluation_mode": evaluation_mode,
        "environment": environment or {},
        "agent": agent or {},
        "scoreboard": board.to_dict(),
        "totals": {
            "tasks": len(tasks),
            "completed": sum(1 for t in tasks if t.get("completed")),
            "done": sum(1 for t in tasks if t["status"] in ("ok", "partial") and t.get("result")),
            "failed": len(failures),
            "skipped": len(skipped),
            "task_completion_rate": (sum(1 for t in tasks if t.get("completed")) / len(tasks)) if tasks else 0.0,
            "pass_threshold": _pass_threshold(outcomes),
        },
        "by_category": {c: board.categories[c].to_dict() for c in CATEGORIES},
        "by_difficulty": board.by_difficulty,
        "by_representation": board.by_representation,
        "tool_usage": tool_stats,
        "timing": timing,
        "gpu": gpu,
        "failures": failures,
        "skipped": skipped,
        "tasks": tasks,
    }


def _tool_stats(outcomes: list[Any]) -> dict[str, Any]:
    """工具调用统计。逐工具次数从轨迹里统计（会话统计只有总数）。"""
    per_task: dict[str, int] = {}
    counts_by_tool: dict[str, int] = {}
    blocked = 0
    failed = 0
    for outcome in outcomes:
        stats = getattr(outcome, "session_stats", {}) or {}
        per_task[outcome.task.task_id] = int(stats.get("tool_calls", 0))
        blocked += int(stats.get("blocked_calls", 0))
        failed += int(stats.get("failed_calls", 0))
        for tool, count in _trace_tool_counts(getattr(outcome, "trace_path", None)).items():
            counts_by_tool[tool] = counts_by_tool.get(tool, 0) + count
    values = list(per_task.values())
    return {
        "total_calls": int(sum(values)),
        "mean_calls": (sum(values) / len(values)) if values else 0.0,
        "max_calls": max(values) if values else 0,
        "blocked_calls": blocked,
        "failed_calls": failed,
        "per_task": per_task,
        "counts_by_tool": dict(sorted(counts_by_tool.items(), key=lambda kv: -kv[1])),
    }


def _trace_tool_counts(trace_path: str | None) -> dict[str, int]:
    if not trace_path:
        return {}
    path = Path(trace_path)
    if not path.is_file():
        return {}
    try:
        from ..utils import load_json

        data = load_json(path)
    except Exception:
        return {}
    counts: dict[str, int] = {}
    for event in data.get("events") or []:
        tool = event.get("tool")
        if tool:
            counts[tool] = counts.get(tool, 0) + 1
    return counts


def _timing(outcomes: list[Any]) -> dict[str, Any]:
    durations = [float(getattr(o, "duration_s", 0.0)) for o in outcomes]
    return {
        "total_s": float(sum(durations)),
        "mean_s": (sum(durations) / len(durations)) if durations else 0.0,
        "max_s": max(durations) if durations else 0.0,
        "slowest_task": max(outcomes, key=lambda o: o.duration_s).task.task_id if outcomes else None,
    }


def _peak_memory_mb(outcomes: list[Any]) -> float | None:
    peak = None
    for outcome in outcomes:
        value = (getattr(outcome, "session_stats", {}) or {}).get("peak_memory_mb")
        if value is not None:
            peak = value if peak is None else max(peak, float(value))
    return peak


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(payload: dict[str, Any]) -> str:
    board = payload["scoreboard"]
    totals = payload["totals"]
    env = payload.get("environment") or {}
    agent = payload.get("agent") or {}
    lines: list[str] = [
        f"# GSBlender Benchmark Report — {payload.get('run_id') or 'run'}",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
        f"| Benchmark 版本 | `{payload.get('benchmark_version')}` |",
        f"| 数据集版本 | `{payload.get('dataset_version')}` |",
        f"| 评测模式 | `{payload.get('evaluation_mode')}` |",
        f"| Agent | `{agent.get('name')}` / model `{agent.get('model')}` |",
        f"| Blender | `{env.get('blender')}` |",
        f"| GSBlender | `{env.get('gsblender')}` |",
        f"| Renderer | `{env.get('renderer')}` |",
        f"| Python | `{env.get('python')}` |",
        f"| CUDA / GPU | `{env.get('cuda')}` / `{env.get('gpu')}` |",
        "",
        "## 总分",
        "",
        f"**S_total = {_fmt(board['total'])}**  （权重来源：{board['weight_source']}）",
        "",
        "| 维度 | 分数 | 权重 | 任务 | 完成 | 失败 | 跳过 | 标准差 | 95% CI |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, cat in board["categories"].items():
        ci = "–" if cat["ci_low"] is None else f"[{cat['ci_low']:.3f}, {cat['ci_high']:.3f}]"
        lines.append(
            f"| {name} | {_fmt(cat['score'])} | {cat['weight']:.2f} | {cat['tasks']} | {cat['done']} | {cat['failed']} | {cat['skipped']} | {_fmt(cat['std'])} | {ci} |"
        )
    lines += [
        "",
        f"任务通过率 **{totals['task_completion_rate']:.1%}** "
        f"({totals['completed']}/{totals['tasks']}，阈值 {_fmt(totals.get('pass_threshold'))})，"
        f"已评测 {totals['done']}，失败 {totals['failed']}，跳过 {totals['skipped']}。",
        "",
    ]
    dimensions = board.get("dimensions") or {}
    if dimensions:
        lines += [
            "## 生产验收五维 + 两个贯穿维度",
            "",
            "维度只统计「任务确实要求了该维度」的结果；硬性门槛未通过的任务不会因此抬高分。",
            "",
            "| 维度 | 均值 | 任务数 | 标准差 | 95% CI |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, stats in dimensions.items():
            if not stats or stats.get("mean") is None:
                lines.append(f"| {name} | – | 0 | – | – |")
                continue
            ci = "–" if stats.get("ci_low") is None else f"[{stats['ci_low']:.3f}, {stats['ci_high']:.3f}]"
            lines.append(f"| {name} | {_fmt(stats.get('mean'))} | {stats.get('n')} | {_fmt(stats.get('std'))} | {ci} |")
        lines.append("")
    lines += [
        "## 关键指标",
        "",
        "以下为各类别下主指标与关键指标的均值（已忽略不适用项）：",
        "",
    ]
    for name, cat in board["categories"].items():
        keys = [k for k in cat["metrics"] if k in KEY_METRICS]
        if not keys:
            continue
        lines += [f"### {name}", "", "| 指标 | 均值 | 标准差 | n |", "| --- | --- | --- | --- |"]
        for key in keys:
            stats = cat["metrics"][key]
            lines.append(f"| {key} | {_fmt(stats.get('mean'))} | {_fmt(stats.get('std'))} | {stats.get('n')} |")
        lines.append("")

    lines += ["## 难度与表示", "", "| 分组 | 任务 | 完成 | 均值 |", "| --- | --- | --- | --- |"]
    for group, values in list(board["by_difficulty"].items()) + list(board["by_representation"].items()):
        lines.append(f"| {group} | {values.get('tasks')} | {values.get('done')} | {_fmt(values.get('mean'))} |")
    lines += [
        "",
        "## 资源与效率",
        "",
        "| 指标 | 值 |",
        "| --- | --- |",
        f"| 工具调用总数 / 均值 | {payload['tool_usage']['total_calls']} / {payload['tool_usage']['mean_calls']:.2f} |",
        f"| 被拒绝调用 | {payload['tool_usage']['blocked_calls']} |",
        f"| 失败调用 | {payload['tool_usage']['failed_calls']} |",
        f"| 总耗时 (s) | {payload['timing']['total_s']:.2f} |",
        f"| 平均耗时 (s) | {payload['timing']['mean_s']:.2f} |",
        f"| 显存峰值 (MB) | {_fmt(payload['gpu'].get('peak_memory_mb'), 0)} |",
        "",
    ]
    if payload["failures"]:
        lines += ["## 失败案例", "", "| 任务 | 状态 | 原因 | Replay |", "| --- | --- | --- | --- |"]
        for item in payload["failures"]:
            trace = item.get("trace_path")
            reason = (item.get("error") or "").replace("|", "\\|")[:120]
            lines.append(f"| {item['task_id']} | {item['status']} | {reason} | {'[trace](' + trace + ')' if trace else '–'} |")
        lines.append("")
    if payload["skipped"]:
        lines += ["## 跳过任务", "", "| 任务 | 原因 |", "| --- | --- |"]
        for item in payload["skipped"][:100]:
            lines.append(f"| {item['task_id']} | {(item.get('error') or '').replace('|', chr(92) + '|')[:160]} |")
        lines.append("")
    lines += [
        "## 任务明细",
        "",
        "| 任务 | 类别 | 难度 | 状态 | 主指标 | 分数 | 通过 | 工具调用 | 耗时(s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task in payload["tasks"]:
        result = task.get("result") or {}
        lines.append(
            "| {task_id} | {cat} | {diff} | {status} | {metric} | {score} | {passed} | {calls} | {dur:.2f} |".format(
                task_id=task["task_id"],
                cat=task["category"],
                diff=task["difficulty"],
                status=task["status"],
                metric=result.get("primary_metric", "–"),
                score=_fmt(task.get("score")),
                passed=result.get("passed", "–"),
                calls=task.get("session_stats", {}).get("tool_calls", 0),
                dur=task.get("duration_s", 0.0),
            )
        )
    lines += [
        "",
        "---",
        "",
        "> 说明：Appearance Quality、Material Accuracy、Physical Consistency 是三个独立维度，",
        "> 本报告分别列出，不合并为单一分数；总分权重为 provisional，正式权重需由实验确定。",
    ]
    return "\n".join(lines) + "\n"


KEY_METRICS = {
    "iou",
    "precision",
    "recall",
    "boundary_f1",
    "albedo_mae",
    "roughness_mae",
    "metallic_mae",
    "material_rmse",
    "unintended_modification_rate",
    "target_modification_recall",
    "novel_lighting_psnr",
    "novel_lighting_ssim",
    "task_completion_rate",
    "operation_success_rate",
    "observation_coverage",
    "view_efficiency",
    "recovery_success_rate",
    "tool_calls",
}


def write_csv(payload: dict[str, Any], path: str | Path) -> Path:
    import csv

    path = Path(path)
    ensure_dir(path.parent)
    rows = payload["tasks"]
    fieldnames = [
        "task_id",
        "category",
        "difficulty",
        "representation",
        "asset_id",
        "evaluator",
        "status",
        "primary_metric",
        "score",
        "weight",
        "passed",
        "completed",
        "duration_s",
        "tool_calls",
        "observation_calls",
        "failed_calls",
        "blocked_calls",
    ]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            flat["tool_calls"] = (row.get("session_stats") or {}).get("tool_calls")
            flat["observation_calls"] = (row.get("session_stats") or {}).get("observation_calls")
            flat["failed_calls"] = (row.get("session_stats") or {}).get("failed_calls")
            flat["blocked_calls"] = (row.get("session_stats") or {}).get("blocked_calls")
            writer.writerow(flat)
    return path


def write_metrics_csv(payload: dict[str, Any], path: str | Path) -> Path:
    import csv

    path = Path(path)
    ensure_dir(path.parent)
    rows = []
    for task in payload["tasks"]:
        result = task.get("result") or {}
        for metric, value in (result.get("metrics") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append({"task_id": task["task_id"], "category": task["category"], "metric": metric, "value": value})
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["task_id", "category", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def export_summary_blurb(payload: dict[str, Any]) -> str:
    """生成可直接粘贴到 PR / 论文附录的实验摘要。"""
    board = payload["scoreboard"]
    agent = payload.get("agent") or {}
    parts = [
        f"{agent.get('name', 'agent')} (model: {agent.get('model')}) on GSBlender Benchmark "
        f"v{payload.get('benchmark_version')} / dataset {payload.get('dataset_version')}: "
        f"S_total={_fmt(board['total'])}, " + ", ".join(
            f"{name}={_fmt(cat['score'])}" for name, cat in board["categories"].items()
        ),
        f"task completion={payload['totals']['task_completion_rate']:.1%}",
        f"avg tool calls={payload['tool_usage']['mean_calls']:.1f}",
    ]
    return "; ".join(parts) + "."


class ReportGenerator:
    """把一次运行导出为完整报告目录。"""

    def __init__(self, output_dir: str | Path = "reports") -> None:
        self.output_dir = Path(output_dir)

    def generate(
        self,
        outcomes: Iterable[Any],
        *,
        run_id: str | None = None,
        environment: dict[str, Any] | None = None,
        agent: dict[str, Any] | None = None,
        weights: dict[str, float] | None = None,
        evaluation_mode: str | None = None,
        benchmark_version: str | None = None,
        dataset_version: str | None = None,
        formats: tuple[str, ...] = ("json", "md", "csv"),
    ) -> dict[str, Path]:
        payload = build_report_payload(
            outcomes,
            weights=weights,
            environment=environment,
            agent=agent,
            run_id=run_id,
            evaluation_mode=evaluation_mode,
            benchmark_version=benchmark_version,
            dataset_version=dataset_version,
        )
        stem = run_id or "report"
        out = ensure_dir(self.output_dir / stem) if run_id else ensure_dir(self.output_dir)
        paths: dict[str, Path] = {}
        if "json" in formats:
            paths["json"] = write_json_atomic(out / "summary.json", payload)
        if "md" in formats:
            md = out / "report.md"
            md.write_text(render_markdown(payload), encoding="utf-8")
            paths["md"] = md
        if "csv" in formats:
            paths["tasks_csv"] = write_csv(payload, out / "tasks.csv")
            paths["metrics_csv"] = write_metrics_csv(payload, out / "metrics.csv")
        paths["blurb"] = out / "summary.txt"
        paths["blurb"].write_text(export_summary_blurb(payload) + "\n", encoding="utf-8")
        return paths
