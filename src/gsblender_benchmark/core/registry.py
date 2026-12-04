"""注册表：Agent、Evaluator、渲染器与数据集按名字注册，配置里只写名字。

这样第三方研究者新增一个 Agent 或 Evaluator 时，只需要 ``register("x")``
并在配置里引用，不需要改动 Runner。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from ..utils import get_logger

__all__ = ["Registry", "AGENTS", "EVALUATORS", "RENDERERS", "DATASETS", "register", "get"]

T = TypeVar("T")

log = get_logger(__name__)


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, obj: T, *, overwrite: bool = False) -> T:
        if name in self._items and not overwrite:
            raise KeyError(f"{self.kind} '{name}' already registered")
        self._items[name] = obj
        return obj

    def __call__(self, name: str) -> Callable[[T], T]:
        def decorator(obj: T) -> T:
            self.register(name, obj)
            return obj

        return decorator

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} '{name}'; available: {sorted(self._items)}") from None

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def names(self) -> list[str]:
        return sorted(self._items)

    def items(self) -> dict[str, T]:
        return dict(self._items)


AGENTS: Registry[Any] = Registry("agent")
EVALUATORS: Registry[Any] = Registry("evaluator")
RENDERERS: Registry[Any] = Registry("renderer")
DATASETS: Registry[Any] = Registry("dataset")


def register(kind: str, name: str) -> Callable[[T], T]:
    registry = {"agent": AGENTS, "evaluator": EVALUATORS, "renderer": RENDERERS, "dataset": DATASETS}[kind]
    return registry(name)


def get(kind: str, name: str) -> Any:
    registry = {"agent": AGENTS, "evaluator": EVALUATORS, "renderer": RENDERERS, "dataset": DATASETS}[kind]
    return registry.get(name)
