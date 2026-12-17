"""Harness/外部 run 的交付物 → Benchmark ``DeliverableRegistry`` 条目。

交付物有三种来源，必须保留 provenance，不能混成一个「已交付」布尔值：

* ``protocol``：Agent 显式调用 ``publish_deliverable``；
* ``harness_final_output``：Harness 从调用记录/最终输出里整理的 legacy 交付物；
* ``harness_auto``：Harness 每轮自动附加的 ``history`` / ``report``（不算 Agent 交付）。

外部桥把这些条目写进 ``SessionRecord.deliverables``；评测器通过
``published_deliverables`` 读取，报告再按 kind 统计协议符合度。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "AUTO_DELIVERABLES",
    "deliverable_names",
    "deliverables_from_final_output",
    "deliverables_from_trace",
    "merge_deliverables",
    "required_deliverable_names",
]

#: Harness 自动生成的交付物名。它们可以作为过程证据，但默认不算显式交付。
AUTO_DELIVERABLES = frozenset({"history", "report"})


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def deliverables_from_final_output(final_output: Any) -> list[dict[str, Any]]:
    """把 Harness ``final_output`` 里的 ``deliverables`` 转成登记条目。"""
    payload = _maybe_json(final_output)
    if not isinstance(payload, Mapping):
        return []
    raw = payload.get("deliverables")
    if raw is None:
        raw = payload.get("components")
    raw = _maybe_json(raw)
    out: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        items: Iterable[tuple[Any, Any]] = raw.items()
    elif isinstance(raw, list):
        pairs: list[tuple[Any, Any]] = []
        for item in raw:
            item = _maybe_json(item)
            if isinstance(item, str):
                pairs.append((item, None))
            elif isinstance(item, Mapping):
                if "name" in item:
                    pairs.append((item["name"], item.get("content", item)))
                elif len(item) == 1:
                    pairs.append(next(iter(item.items())))
        items = pairs
    else:
        items = []
    for name, content in items:
        name = str(name).strip()
        if not name:
            continue
        auto = name in AUTO_DELIVERABLES
        out.append(
            {
                "name": name,
                "content": content,
                "kind": "harness_auto" if auto else "harness_final_output",
                "step": 0,
                "has_content": content is not None,
            }
        )
    return out


def deliverables_from_trace(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """从 trace 的 ``publish_deliverable`` 调用读取显式交付物。"""
    out: list[dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "tool_execution":
            continue
        if str(event.get("tool_name") or "") != "publish_deliverable":
            continue
        result = event.get("result") if isinstance(event.get("result"), Mapping) else {}
        if str(result.get("status") or "").upper() not in {"SUCCESS", "OK", "PASSED", "DONE"}:
            continue
        args = event.get("arguments") if isinstance(event.get("arguments"), Mapping) else {}
        name = args.get("name")
        if not isinstance(name, str) or not name.strip():
            # 有些实现把 publish 的结果放在 output 里；尽量兼容。
            output = result.get("output")
            if isinstance(output, Mapping):
                name = output.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        out.append(
            {
                "name": name.strip(),
                "content": args.get("content"),
                "kind": "protocol",
                "step": int(event.get("seq") or 0),
                "has_content": args.get("content") is not None,
            }
        )
    return out


def merge_deliverables(*groups: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """按名称合并；后写入覆盖先写入，顺序保留首次出现的位置。"""
    merged: dict[str, dict[str, Any]] = {}
    for group in groups:
        for item in group:
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            merged[name] = {
                "name": name,
                "content": item.get("content"),
                "kind": item.get("kind") or "unknown",
                "step": int(item.get("step") or 0),
                "has_content": bool(item.get("has_content", item.get("content") is not None)),
            }
    return list(merged.values())


def deliverable_names(record: Any) -> set[str]:
    from ..core.deliverables import published_deliverables

    return set(published_deliverables(record).names())


def required_deliverable_names(task: Any) -> list[str]:
    names: list[str] = []
    for item in (getattr(task.input, "deliverables", None) or []):
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, Mapping) and item.get("name"):
            names.append(str(item["name"]))
    return names
