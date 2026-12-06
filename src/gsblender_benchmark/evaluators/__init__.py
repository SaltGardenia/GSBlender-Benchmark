"""评测器包。

导入本包即完成全部内置评测器的注册（``EVALUATORS``）。

* ``evaluators.metrics``   统一指标定义
* ``evaluators.gaussian``  Gaussian 级：选择、属性、几何、安全
* ``evaluators.region``    区域级：边界、多视角一致性、邻接关系
* ``evaluators.material``  材料级：编辑、重建、边界、物理一致性、光照解耦
* ``evaluators.rendering`` 渲染级：外观质量、新光照、新视角、对照实验
* ``evaluators.autonomous`` 运行级：任务完成、主动感知、闭环、恢复、效率
* ``evaluators.production`` 生产级：P01–P16 / G01–G05 的五维验收 + 硬性门槛
"""

from __future__ import annotations

from ..core.registry import EVALUATORS
from . import autonomous, gaussian, material, production, region, rendering  # noqa: F401  触发注册
from .base import BaseEvaluator, EvaluationResult, EvaluatorSkipped
from .metrics import METRIC_REGISTRY, MetricUnavailable

__all__ = [
    "BaseEvaluator",
    "EvaluationResult",
    "EvaluatorSkipped",
    "EVALUATORS",
    "METRIC_REGISTRY",
    "MetricUnavailable",
    "build_evaluator",
    "available_evaluators",
]


def build_evaluator(name: str, options: dict | None = None) -> BaseEvaluator:
    cls = EVALUATORS.get(name)
    return cls(options or {})


def available_evaluators() -> list[str]:
    return EVALUATORS.names()
