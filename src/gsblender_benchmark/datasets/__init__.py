"""数据集模块：划分（splits）、清单（manifest）、加载（loader）与 GT 质量检查。

数据集本身（``benchmark/datasets/synthetic|real_world`` 下的大文件）不随仓库发布，
仓库只提供结构、清单与校验工具；下载后放进约定目录即可被 :class:`AssetLibrary` 找到。
"""

from .loader import (
    DEFAULT_ASSET_LIBRARY,
    DEFAULT_MANIFEST,
    DEFAULT_SPLITS,
    DEFAULT_TASKS_ROOT,
    Dataset,
    DatasetManifest,
    DatasetSpec,
    Splits,
    check_ground_truth_quality,
    check_splits,
    load_splits,
    load_tasks_for_split,
    select_tasks,
    summarize_tasks,
)
from .registry import DATASETS, DatasetRegistry

__all__ = [
    "Dataset",
    "DatasetManifest",
    "DatasetSpec",
    "DatasetRegistry",
    "DATASETS",
    "Splits",
    "load_splits",
    "load_tasks_for_split",
    "select_tasks",
    "check_ground_truth_quality",
    "check_splits",
    "summarize_tasks",
    "DEFAULT_SPLITS",
    "DEFAULT_MANIFEST",
    "DEFAULT_ASSET_LIBRARY",
    "DEFAULT_TASKS_ROOT",
]
