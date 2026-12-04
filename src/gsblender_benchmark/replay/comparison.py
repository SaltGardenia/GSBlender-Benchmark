"""轨迹对比与重放报告（开发清单 §7.3 / §7.5 的数据部分）。

* :func:`compare_traces` —— 两条轨迹的逐步对比（工具序列、参数、结果、状态哈希）；
* :class:`ReplayReport` —— 一次重放的结论：一致性等级、漂移位置、导出 Markdown；
* :func:`timeline` —— 供可视化（``reports.visualization``）使用的扁平时间线。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils import write_json_atomic
from .trace_schema import ReplayEvent, ReplayTrace

__all__ = [
    "Divergence",
    "ReplayReport",
    "compare_traces",
    "compare_events",
    "timeline",
    "ConsistencyLevel",
]

#: 一致性等级（开发清单 §7.4：严格确定性 / 数值容差一致 / 决策可重复）。
ConsistencyLevel = str  # "strict" | "tolerant" | "divergent" | "incomparable"


@dataclass
class Divergence:
    step: int
    field: str
    expected: Any
    actual: Any
    severity: str = "major"  # major | minor

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "field": self.field, "expected": self.expected, "actual": self.actual, "severity": self.severity}


@dataclass
class ReplayReport:
    original_trace_id: str
    replay_trace_id: str
    task_id: str
    mode: str
    consistency: ConsistencyLevel
    divergences: list[Divergence] = field(default_factory=list)
    initial_state_match: bool = True
    final_state_match: bool = False
    result_match: bool | None = None
    metric_deltas: dict[str, float] = field(default_factory=dict)
    steps_compared: int = 0
    notes: list[str] = field(default_factory=list)
    passed: bool = True

    def add(self, divergence: Divergence) -> None:
        self.divergences.append(divergence)
        if divergence.severity == "major":
            self.passed = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_trace_id": self.original_trace_id,
            "replay_trace_id": self.replay_trace_id,
            "task_id": self.task_id,
            "mode": self.mode,
            "consistency": self.consistency,
            "passed": self.passed,
            "initial_state_match": self.initial_state_match,
            "final_state_match": self.final_state_match,
            "result_match": self.result_match,
            "steps_compared": self.steps_compared,
            "divergences": [d.to_dict() for d in self.divergences],
            "metric_deltas": dict(self.metric_deltas),
            "notes": list(self.notes),
        }

    def save(self, path: str | Path) -> Path:
        return write_json_atomic(path, self.to_dict())

    def to_markdown(self) -> str:
        lines = [
            f"# Replay report — {self.task_id}",
            "",
            f"- mode: `{self.mode}`",
            f"- consistency: **{self.consistency}**",
            f"- initial state match: {self.initial_state_match}",
            f"- final state match: {self.final_state_match}",
            f"- result match: {self.result_match}",
            f"- steps compared: {self.steps_compared}",
            f"- passed: {self.passed}",
            "",
        ]
        if self.metric_deltas:
            lines += ["## Metric deltas", "", "| metric | delta |", "| --- | --- |"]
            lines += [f"| {k} | {v:+.6g} |" for k, v in sorted(self.metric_deltas.items())]
            lines.append("")
        if self.divergences:
            lines += ["## Divergences", "", "| step | field | severity | expected | actual |", "| --- | --- | --- | --- | --- |"]
            for d in self.divergences[:50]:
                lines.append(f"| {d.step} | {d.field} | {d.severity} | `{_short(d.expected)}` | `{_short(d.actual)}` |")
            if len(self.divergences) > 50:
                lines.append(f"| … | ({len(self.divergences) - 50} more) | | | |")
            lines.append("")
        if self.notes:
            lines += ["## Notes", ""] + [f"- {n}" for n in self.notes]
        return "\n".join(lines) + "\n"


def _short(value: Any, limit: int = 60) -> str:
    text = str(value).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def compare_events(
    expected: ReplayEvent,
    actual: ReplayEvent,
    *,
    tolerance: float = 1e-6,
    compare_results: bool = True,
) -> list[Divergence]:
    """单步对比：工具名、参数、结果、状态版本。"""
    out: list[Divergence] = []
    if expected.tool != actual.tool:
        out.append(Divergence(expected.step, "tool", expected.tool, actual.tool))
    if expected.type != actual.type:
        out.append(Divergence(expected.step, "type", expected.type, actual.type, "minor"))
    if _normalize(expected.arguments) != _normalize(actual.arguments):
        out.append(Divergence(expected.step, "arguments", expected.arguments, actual.arguments))
    if expected.status != actual.status:
        out.append(Divergence(expected.step, "status", expected.status, actual.status, "minor"))
    if compare_results:
        ok_expected = expected.result.get("ok") if isinstance(expected.result, dict) else None
        ok_actual = actual.result.get("ok") if isinstance(actual.result, dict) else None
        if ok_expected != ok_actual:
            out.append(Divergence(expected.step, "result.ok", ok_expected, ok_actual))
        err_expected = (expected.error or {}).get("type") if expected.error else None
        err_actual = (actual.error or {}).get("type") if actual.error else None
        if err_expected != err_actual:
            out.append(Divergence(expected.step, "error.type", err_expected, err_actual, "minor"))
    if expected.state_version is not None and actual.state_version is not None and expected.state_version != actual.state_version:
        out.append(Divergence(expected.step, "state_version", expected.state_version, actual.state_version))
    return out


def compare_traces(
    original: ReplayTrace,
    replay: ReplayTrace,
    *,
    mode: str = "exact",
    tolerance: float = 1e-6,
    compare_results: bool = True,
) -> ReplayReport:
    report = ReplayReport(
        original_trace_id=original.trace_id,
        replay_trace_id=replay.trace_id,
        task_id=original.task_id,
        mode=mode,
        consistency="strict",
    )
    if original.task_id != replay.task_id:
        report.consistency = "incomparable"
        report.add(Divergence(0, "task_id", original.task_id, replay.task_id))
        return report
    original_hash = (original.initial_state or {}).get("asset_hash")
    replay_hash = (replay.initial_state or {}).get("asset_hash")
    report.initial_state_match = original_hash == replay_hash
    if not report.initial_state_match:
        report.add(Divergence(0, "initial_state.asset_hash", original_hash, replay_hash))

    expected_tools = [e for e in original.events if e.type != "note"]
    actual_tools = [e for e in replay.events if e.type != "note"]
    report.steps_compared = min(len(expected_tools), len(actual_tools))
    for exp, act in zip(expected_tools, actual_tools):
        for divergence in compare_events(exp, act, tolerance=tolerance, compare_results=compare_results):
            report.add(divergence)
    if len(expected_tools) != len(actual_tools):
        report.notes.append(f"event count differs: {len(expected_tools)} vs {len(actual_tools)}")
        report.add(Divergence(report.steps_compared, "event_count", len(expected_tools), len(actual_tools)))

    report.final_state_match = (original.final_state or {}).get("asset_hash") == (replay.final_state or {}).get("asset_hash")
    if not report.final_state_match:
        report.add(Divergence(report.steps_compared, "final_state.asset_hash", original.final_state.get("asset_hash"), replay.final_state.get("asset_hash")))

    if original.result and replay.result:
        report.result_match = _compare_results(original.result, replay.result, tolerance, report.metric_deltas)
    elif original.result and replay.result is None:
        report.notes.append("replay produced no evaluation result")
        report.result_match = False

    if report.passed and report.result_match is not False:
        report.consistency = "strict"
    elif report.result_match is not False:
        report.consistency = "tolerant"
    else:
        report.consistency = "divergent"
    return report


def _compare_results(a: dict[str, Any], b: dict[str, Any], tolerance: float, deltas: dict[str, float]) -> bool:
    ma = a.get("metrics") or {}
    mb = b.get("metrics") or {}
    same = True
    for key, value in ma.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        other = mb.get(key)
        if not isinstance(other, (int, float)) or isinstance(other, bool):
            continue
        delta = float(other) - float(value)
        deltas[key] = delta
        if abs(delta) > tolerance:
            same = False
    return same


def _normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items() if k not in ("timestamp", "started_at", "finished_at")}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, float):
        return round(value, 9)
    return value


def timeline(trace: ReplayTrace) -> list[dict[str, Any]]:
    """扁平时间线：每步的类型、工具、相机、选择、材料变化、状态版本与成败。"""
    out = []
    for event in trace.events:
        out.append(
            {
                "step": event.step,
                "type": event.type,
                "status": event.status,
                "tool": event.tool,
                "camera": event.camera_pose.get("position") if event.camera_pose else None,
                "lighting": event.lighting.get("name") if event.lighting else None,
                "selection_size": len(event.selection or []),
                "material_delta": event.material_delta,
                "state_version": event.state_version,
                "error": event.error,
                "timestamp": event.timestamp,
            }
        )
    return out


def finish_trace(
    recorder: Any,
    task: Any,
    record: Any,
    result: Any = None,
    final_output: Any = None,
    *,
    skip_images: bool = True,
) -> ReplayTrace:
    """把会话记录固化成 ReplayTrace（Runner 与 Replay Engine 共用）。"""
    trace = recorder.build(record, result=result, final_output=final_output)
    if skip_images:
        for event in trace.events:
            if event.type == "observation":
                event.artifacts = [a for a in event.artifacts if a and a.get("kind") != "raw_image"]
    return trace
