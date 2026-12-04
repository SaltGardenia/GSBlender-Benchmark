"""数据集子集的注册表封装。"""

from __future__ import annotations

from ..core.registry import Registry
from .loader import DatasetRegistry, DatasetSpec

__all__ = ["DatasetRegistry", "DatasetSpec", "DATASETS"]

DATASETS: Registry[DatasetSpec] = Registry("dataset")
