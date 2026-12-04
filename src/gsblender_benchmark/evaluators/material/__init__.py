"""材料类评测器：编辑、重建、边界、物理一致性与光照-材质解耦。"""

from .edit import (
    LightingDisentanglementEvaluator,
    MaterialBoundaryEvaluator,
    MaterialEditEvaluator,
    MaterialReconstructionEvaluator,
    PhysicalConsistencyEvaluator,
)

__all__ = [
    "MaterialEditEvaluator",
    "MaterialReconstructionEvaluator",
    "MaterialBoundaryEvaluator",
    "PhysicalConsistencyEvaluator",
    "LightingDisentanglementEvaluator",
]
