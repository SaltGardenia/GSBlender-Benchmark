"""区域级评测器：多视角一致性、区域边界、邻接关系。"""

from .consistency import (
    AdjacencyRelationEvaluator,
    MultiViewConsistencyEvaluator,
    RegionBoundaryEvaluator,
)

__all__ = ["MultiViewConsistencyEvaluator", "RegionBoundaryEvaluator", "AdjacencyRelationEvaluator"]
