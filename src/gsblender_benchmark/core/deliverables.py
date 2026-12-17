"""交付协议：Agent 通过**工具**声明交付物，而不是靠猜测最终输出的字段名。

历史上交付物有两种写法并存：``final_output["deliverables"]`` 与
``final_output["components"]``，评测器不得不对一堆键名做猜测（``loads_json``、
``deliverable_payload`` 的兼容分支）。一旦 Agent 把交付物写在别的键下，评测就会
给出「交付不完整」的假信号。

本模块把交付物收敛成一个协议：

* Agent 调用 :class:`~..core.tools.publish_deliverable` 工具登记交付物
  （名字 + 内容 + 可选 ``kind``）；
* 会话把登记结果保存在 :attr:`AgentSession.deliverables`，会话结束时写入
  :class:`~..core.session.SessionRecord`；
* 评测器只读 ``record.deliverables``，不再解析 ``final_output`` 的结构。

任务侧仍用 ``input.deliverables`` 声明「要交什么」；协议规定 Agent 必须用工具
显式登记，避免「写了但名字不对」被误判为未交付。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "DELIVERABLE_TOOL",
    "Deliverable",
    "DeliverableRegistry",
    "published_deliverables",
    "DEFAULT_DELIVERABLE_REGISTRY",
    "load_deliverable_registry",
]


#: 交付工具名（契约的一部分，见 GSBlender ``contract.json``）。
DELIVERABLE_TOOL = "publish_deliverable"

#: 仓库内的交付物注册表（任务、Evaluator、报告共用同一份名字/类型/别名）。
DEFAULT_DELIVERABLE_REGISTRY = Path(__file__).resolve().parents[3] / "benchmark" / "deliverables" / "registry.json"


def load_deliverable_registry(path: str | Path | None = None) -> dict[str, Any]:
    """读取交付物注册表；不存在时返回空表（离线单测不依赖仓库布局）。"""
    p = Path(path) if path is not None else DEFAULT_DELIVERABLE_REGISTRY
    if not p.is_file():
        return {"schema_version": "benchmark-deliverables/v1", "deliverables": {}}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"deliverable registry must be an object: {p}")
    items = raw.get("deliverables")
    if not isinstance(items, dict):
        raise ValueError(f"deliverable registry.deliverables must be an object: {p}")
    return raw


@dataclass
class Deliverable:
    """一条已登记的交付物。"""

    name: str
    content: Any = None
    kind: str | None = None
    step: int = 0
    #: 原始参数里是否带 ``content``（只登记名字时为 ``False``）。
    has_content: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "step": self.step,
            "has_content": self.has_content,
            "content": self.content,
        }


class DeliverableRegistry:
    """已登记交付物：同名后写覆盖先写，顺序保留首次登记的位置。"""

    def __init__(self) -> None:
        self._items: dict[str, Deliverable] = {}

    def publish(self, name: str, content: Any = None, *, kind: str | None = None, step: int = 0, has_content: bool = True) -> Deliverable:
        clean = str(name).strip()
        if not clean:
            raise ValueError("deliverable name must be a non-empty string")
        item = Deliverable(name=clean, content=content, kind=kind, step=step, has_content=has_content)
        self._items[clean] = item
        return item

    def get(self, name: str) -> Deliverable | None:
        return self._items.get(str(name))

    def __contains__(self, name: object) -> bool:
        return str(name) in self._items

    def __len__(self) -> int:
        return len(self._items)

    def names(self) -> list[str]:
        return list(self._items)

    def payload(self) -> dict[str, Any]:
        """``{名称: 内容}``：只登记名字的交付物内容为 ``True``（与原 ``deliverables`` 语义一致）。"""
        return {name: (item.content if item.has_content else True) for name, item in self._items.items()}

    def items(self) -> list[Deliverable]:
        return list(self._items.values())

    def to_list(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self._items.values()]


def publish_deliverable(registry: DeliverableRegistry, arguments: dict[str, Any], *, step: int = 0) -> dict[str, Any]:
    """工具处理器本体：校验参数并登记交付物。"""
    name = arguments.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("missing required parameter 'name' (string)")
    kind = arguments.get("kind")
    if kind is not None and not isinstance(kind, str):
        raise ValueError("'kind' must be a string when provided")
    has_content = "content" in arguments and arguments.get("content") is not None
    item = registry.publish(name, arguments.get("content"), kind=kind, step=step, has_content=has_content)
    return {
        "name": item.name,
        "kind": item.kind,
        "deliverables": registry.names(),
        "count": len(registry),
    }


def coerce_legacy_deliverables(raw: Any) -> DeliverableRegistry:
    """把旧式 ``deliverables`` / ``components`` 写法读进注册表（只用于兼容与迁移）。"""
    registry = DeliverableRegistry()
    value = _maybe_json(raw)
    if isinstance(value, dict):
        for key, item in value.items():
            registry.publish(str(key), item, kind="legacy")
    elif isinstance(value, list):
        for item in value:
            item = _maybe_json(item)
            if isinstance(item, str):
                registry.publish(item, kind="legacy", has_content=False)
            elif isinstance(item, dict):
                if "name" in item:
                    registry.publish(str(item["name"]), item.get("content", item), kind="legacy")
                elif len(item) == 1:
                    key, val = next(iter(item.items()))
                    registry.publish(str(key), val, kind="legacy")
    return registry


def published_deliverables(record: Any) -> DeliverableRegistry:
    """从会话记录里取交付物。

    正式路径是 ``record.deliverables``（工具登记）。为兼容历史 trace / 调用了
    ``publish_deliverable`` 之前的 Agent，回退到解析 ``final_output``——但回退
    结果会标记 ``kind="legacy"``，便于报告里统计「有多少任务还在走旧路径」。
    """
    items = getattr(record, "deliverables", None)
    if items:
        registry = DeliverableRegistry()
        for item in items:
            if isinstance(item, Deliverable):
                registry._items[item.name] = item
            elif isinstance(item, dict) and item.get("name"):
                registry.publish(
                    str(item["name"]),
                    item.get("content"),
                    kind=item.get("kind"),
                    step=int(item.get("step") or 0),
                    has_content=bool(item.get("has_content", True)),
                )
        if len(registry):
            return registry
    return coerce_legacy_deliverables(_legacy_raw(record))


def _legacy_raw(record: Any) -> Any:
    out = getattr(record, "final_output", None)
    if isinstance(out, str):
        out = _maybe_json(out)
    if not isinstance(out, dict):
        return None
    for key in ("deliverables", "components", "deliverable"):
        if key in out:
            return out[key]
    return None


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value
