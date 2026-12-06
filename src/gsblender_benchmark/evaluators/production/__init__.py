"""生产类评测器：面向真实 3DGS 资产生产流程的复合任务验收（P01–P16 / G01–G05）。

* ``structure``      P01 组件分解 / P02 可编辑性改造 / P03 装配关系与爆炸图
* ``repair``         P04 扫描缺陷修复 / P05 多视角完整性修复 / P06 轻量化
* ``material``       P07 多材料 PBR 重建 / P08 区域材料替换 / P09 反射异常 / P10 跨资产材料统一
* ``scene``          P11 电商场景 / P12 多环境适配 / P13 多平台交付 / P14 动画 / P15 参考设计 / P16 版本管理
* ``grand_challenge`` G01–G05 长流程复合任务

所有生产评测器最终都通过 :func:`gsblender_benchmark.evaluators.production.common.assemble`
汇总成五维验收 + 两个贯穿维度，并写出硬性门槛结论。
"""

from __future__ import annotations

from .common import DIMENSION_METRICS, GATE_METRICS, assemble
from .grand_challenge import (
    GRAND_CHALLENGE_DIMENSION_MAP,
    ProductionGrandChallengeEvaluator,
    QualityAuditEvaluator,
)
from .material import (
    MATERIAL_DIMENSION_MAP,
    MaterialReconstructionProductionEvaluator,
    MaterialSwapEvaluator,
    MaterialUnificationEvaluator,
    ReflectionRepairEvaluator,
)
from .repair import REPAIR_DIMENSION_MAP, CompletenessEvaluator, LightweightingEvaluator, RepairEvaluator
from .scene import (
    CREATION_DIMENSION_MAP,
    ENGINEERING_DIMENSION_MAP,
    SCENE_DIMENSION_MAP,
    AnimationEvaluator,
    DeliveryEvaluator,
    MultiSceneEvaluator,
    ProductSceneEvaluator,
    ReferenceRedesignEvaluator,
    VersioningEvaluator,
)
from .structure import (
    STRUCTURE_DIMENSION_MAP,
    AssemblyEvaluator,
    AssemblyStructureEvaluator,
    ComponentDecompositionEvaluator,
    EditableAssetEvaluator,
    StructureGrandChallengeEvaluator,
)

__all__ = [
    "assemble",
    "DIMENSION_METRICS",
    "GATE_METRICS",
    "STRUCTURE_DIMENSION_MAP",
    "REPAIR_DIMENSION_MAP",
    "MATERIAL_DIMENSION_MAP",
    "SCENE_DIMENSION_MAP",
    "ENGINEERING_DIMENSION_MAP",
    "CREATION_DIMENSION_MAP",
    "GRAND_CHALLENGE_DIMENSION_MAP",
    "ComponentDecompositionEvaluator",
    "EditableAssetEvaluator",
    "AssemblyEvaluator",
    "StructureGrandChallengeEvaluator",
    "AssemblyStructureEvaluator",
    "RepairEvaluator",
    "CompletenessEvaluator",
    "LightweightingEvaluator",
    "MaterialReconstructionProductionEvaluator",
    "MaterialSwapEvaluator",
    "ReflectionRepairEvaluator",
    "MaterialUnificationEvaluator",
    "ProductSceneEvaluator",
    "MultiSceneEvaluator",
    "DeliveryEvaluator",
    "AnimationEvaluator",
    "ReferenceRedesignEvaluator",
    "VersioningEvaluator",
    "ProductionGrandChallengeEvaluator",
    "QualityAuditEvaluator",
]
