"""Harness ``trace.jsonl`` → Benchmark ``ToolCallRecord`` / ``SessionStats``。

Harness 的事件是「执行流」而不是 Benchmark 的「工具调用记录」：成功/失败写在
``result.status``，错误是一个 ``{type,message}`` 对象，阶段可能只在任务登记里。
本模块只做结构换算，不评价对错；无法解释的字段写进 ``warnings``，不静默丢弃。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from ..core.session import Observation, SessionStats, ToolCallRecord, ToolResult

__all__ = ["TraceData", "read_jsonl", "parse_trace", "normalize_status"]

_SUCCESS = frozenset({"SUCCESS", "OK", "PASSED", "PASS", "DONE", "COMPLETED"})
_BLOCKED = frozenset({"REQUIRES_APPROVAL", "BLOCKED", "PERMISSION_DENIED", "APPROVAL_REQUIRED"})


def normalize_status(value: Any) -> str:
    return str(value or "").strip().upper()


def read_jsonl(path: str | Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """读 ``trace.jsonl``；返回 ``(header, events)``。"""
    header: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, dict):
                continue
            if item.get("type") == "header":
                header = dict(item.get("header") or {})
            elif item.get("type") == "event":
                events.append(item)
    return header, events


def _version(value: Any) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _error_payload(event: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[str | None, str | None]:
    raw = event.get("error") or result.get("error")
    if isinstance(raw, Mapping):
        typ = raw.get("type")
        msg = raw.get("message") or raw.get("detail")
        return (str(typ) if typ is not None else None, str(msg) if msg is not None else None)
    if raw:
        return (None, str(raw))
    return (None, None)


@dataclass
class TraceData:
    header: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    calls: list[ToolCallRecord] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    stats: SessionStats = field(default_factory=SessionStats)
    warnings: list[str] = field(default_factory=list)
    statuses: dict[str, int] = field(default_factory=dict)
    recoverable_failures: int = 0
    recovered_failures: int = 0

    @property
    def tool_sequences(self) -> list[str]:
        return [call.tool for call in self.calls]


def parse_trace(
    path: str | Path,
    *,
    stage_map: Mapping[str, str] | None = None,
) -> TraceData:
    """解析 trace。``stage_map`` 是 ``tool -> stage``；缺失时只记录 ``None``。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"trace not found: {p}")
    header, events = read_jsonl(p)
    data = TraceData(header=dict(header or {}), events=events)
    failed_tools: set[str] = set()
    recovered_tools: set[str] = set()
    recovery_events = 0
    for event in events:
        event_type = event.get("event_type")
        if event_type == "tool_execution":
            tool = str(event.get("tool_name") or "")
            result = event.get("result") if isinstance(event.get("result"), Mapping) else {}
            status = normalize_status(result.get("status"))
            ok = status in _SUCCESS or (not status and event.get("error") is None)
            blocked = status in _BLOCKED
            version = _version(event.get("asset_version_after"))
            error_type, error = _error_payload(event, result)
            if blocked:
                error_type = error_type or "permission_denied"
                error = error or "blocked by approval policy"
            tool_result = ToolResult(
                ok=bool(ok and not blocked),
                data=result.get("output", result.get("outputs", result)),
                error=error,
                error_type=error_type,
                version=version,
                latency_s=float(event.get("latency_s") or result.get("latency_s") or 0.0),
            )
            call = ToolCallRecord(
                step=int(event.get("seq") or len(data.calls) + 1),
                tool=tool,
                arguments=dict(event.get("arguments") or {}),
                result=tool_result,
                blocked=blocked,
                started_at=0.0,
                finished_at=0.0,
                stage=(stage_map or {}).get(tool),
            )
            data.calls.append(call)
            data.stats.tool_calls += 1
            if blocked:
                data.stats.blocked_calls += 1
            elif not tool_result.ok:
                data.stats.failed_calls += 1
                failed_tools.add(tool)
            else:
                if tool in failed_tools:
                    recovered_tools.add(tool)
                before = _version(event.get("asset_version_before"))
                if version is not None and before is not None and version > before:
                    data.stats.mutating_calls += 1
            data.statuses[status or "UNKNOWN"] = data.statuses.get(status or "UNKNOWN", 0) + 1
        elif event_type == "asset_observation":
            detail = event.get("detail") or {}
            data.observations.append(
                Observation(
                    observation_id=len(data.observations),
                    kind=str(detail.get("kind") or "asset"),
                    camera=dict(detail.get("camera") or {}),
                    lighting=dict(detail.get("lighting") or {}),
                    state_version=_version(event.get("asset_version_after")) or 0,
                    rendered=bool(detail.get("num_images") or False),
                    tool="observer",
                )
            )
            data.stats.observation_calls += 1
        elif event_type in {"recovery", "retry"}:
            recovery_events += 1
            detail = event.get("detail") or {}
            decision = detail.get("decision") if isinstance(detail.get("decision"), Mapping) else {}
            action = str(decision.get("action") or detail.get("action") or "")
            if action in {"retry", "replan"}:
                data.recoverable_failures += 1
            if action == "retry" and bool(detail.get("success")):
                data.recovered_failures += 1
    # 一次调用失败、同工具后来成功，按「恢复」计；其余 recoverable 用 recovery 事件补齐。
    data.recovered_failures = max(data.recovered_failures, len(recovered_tools))
    data.recoverable_failures = max(data.recoverable_failures, len(failed_tools), recovery_events)
    if not data.calls:
        data.warnings.append("trace has no tool_execution events")
    return data
