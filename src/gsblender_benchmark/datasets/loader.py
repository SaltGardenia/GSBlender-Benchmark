"""数据集加载：划分、清单、按 split 取任务、GT 质量检查。

划分规则（开发清单 §8.4）：**按物体实例划分**，同一资产不允许同时出现在
train/val/test；同时保证存在未见物体、未见材质、未见光照、未见视角测试集，
这些用 ``holdout`` 标签描述并由 :func:`check_splits` 验证。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.assets import AssetLibrary
from ..core.task import BenchmarkTask, Category, Difficulty
from ..core.validation import TaskValidator, iter_task_files, load_tasks
from ..utils import load_json

__all__ = [
    "Splits",
    "load_splits",
    "DatasetSpec",
    "DatasetManifest",
    "DatasetRegistry",
    "Dataset",
    "load_tasks_for_split",
    "select_tasks",
    "check_ground_truth_quality",
    "summarize_tasks",
    "check_splits",
    "DEFAULT_SPLITS",
    "DEFAULT_MANIFEST",
    "DEFAULT_ASSET_LIBRARY",
    "DEFAULT_TASKS_ROOT",
]

#: 相对于仓库根的默认路径。
DEFAULT_DATASETS_ROOT = "benchmark/datasets"
DEFAULT_SPLITS = f"{DEFAULT_DATASETS_ROOT}/splits/splits.json"
DEFAULT_MANIFEST = f"{DEFAULT_DATASETS_ROOT}/manifests/dataset_manifest.json"
DEFAULT_ASSET_LIBRARY = f"{DEFAULT_DATASETS_ROOT}/asset_library.json"
DEFAULT_TASKS_ROOT = "benchmark/tasks"

SPLIT_NAMES = ("train", "val", "test")


def _resolve(path: str | Path, root: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


@dataclass
class Splits:
    """train/val/test 划分 + 按类别的 holdout 标记。"""

    train: list[str] = field(default_factory=list)
    val: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)
    #: {"unseen_objects": [...asset_id], "unseen_materials": [...], "unseen_lighting": [...], "unseen_views": [...]}
    holdout: dict[str, list[str]] = field(default_factory=dict)
    version: str = "1.0.0"

    def assets(self, split: str) -> list[str]:
        if split not in SPLIT_NAMES:
            raise KeyError(f"unknown split '{split}'")
        return list(getattr(self, split))

    def split_of(self, asset_id: str) -> list[str]:
        return [name for name in SPLIT_NAMES if asset_id in getattr(self, name)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
            "holdout": {k: list(v) for k, v in self.holdout.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Splits:
        return cls(
            train=list(data.get("train") or []),
            val=list(data.get("val") or []),
            test=list(data.get("test") or []),
            holdout={k: list(v) for k, v in (data.get("holdout") or {}).items()},
            version=str(data.get("version", "1.0.0")),
        )

    def validate(self) -> list[str]:
        return check_splits(self)


def load_splits(path: str | Path | None, root: str | Path = ".") -> Splits:
    if path is None:
        return Splits(test=["*"])
    resolved = _resolve(path, root)
    if not resolved.is_file():
        return Splits(test=["*"])
    return Splits.from_dict(load_json(resolved))


def check_splits(splits: Splits) -> list[str]:
    """校验划分不泄漏：同一资产不得跨 split；holdout 集合必须落在 test 内。"""
    errors: list[str] = []
    seen: dict[str, str] = {}
    for name in SPLIT_NAMES:
        for asset_id in getattr(splits, name):
            if asset_id in seen:
                errors.append(f"asset '{asset_id}' appears in both '{seen[asset_id]}' and '{name}'")
            seen[asset_id] = name
    for key, assets in splits.holdout.items():
        for asset_id in assets:
            if asset_id not in splits.test:
                errors.append(f"holdout '{key}' asset '{asset_id}' must belong to the test split")
    if not splits.test:
        errors.append("test split is empty")
    return errors


@dataclass
class DatasetSpec:
    name: str
    version: str = "1.0.0"
    representation: str = "3DGS"
    kind: str = "synthetic"  # synthetic | real_world
    root: str | None = None
    license: str | None = None
    notes: str | None = None
    size_gaussians: str | None = None
    num_views: int | None = None
    lighting: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSpec:
        known = {"name", "version", "representation", "kind", "root", "license", "notes", "size_gaussians", "num_views", "lighting"}
        spec = cls(**{k: v for k, v in data.items() if k in known})
        spec.extra = {k: v for k, v in data.items() if k not in known}  # type: ignore[attr-defined]
        return spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "representation": self.representation,
            "kind": self.kind,
            "root": self.root,
            "license": self.license,
            "notes": self.notes,
            "size_gaussians": self.size_gaussians,
            "num_views": self.num_views,
            "lighting": self.lighting,
        }


@dataclass
class DatasetManifest:
    name: str
    version: str = "1.0.0"
    released: str | None = None
    license: str | None = None
    frozen_test: bool = True
    subsets: list[DatasetSpec] = field(default_factory=list)
    changelog: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetManifest:
        return cls(
            name=data.get("name", "gsblender-benchmark"),
            version=str(data.get("version", "1.0.0")),
            released=data.get("released"),
            license=data.get("license"),
            frozen_test=bool(data.get("frozen_test", True)),
            subsets=[DatasetSpec.from_dict(d) for d in data.get("subsets", [])],
            changelog=list(data.get("changelog") or []),
        )

    @classmethod
    def load(cls, path: str | Path | None, root: str | Path = ".") -> DatasetManifest:
        if path is None:
            return cls(name="gsblender-benchmark")
        resolved = _resolve(path, root)
        if not resolved.is_file():
            return cls(name="gsblender-benchmark")
        return cls.from_dict(load_json(resolved))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "released": self.released,
            "license": self.license,
            "frozen_test": self.frozen_test,
            "subsets": [s.to_dict() for s in self.subsets],
            "changelog": list(self.changelog),
        }


class DatasetRegistry:
    """按名字登记数据集子集（3DGS/2DGS、合成/真实、规模等级等）。"""

    def __init__(self, manifest: DatasetManifest | None = None) -> None:
        self.manifest = manifest or DatasetManifest(name="gsblender-benchmark")
        self._subsets = {s.name: s for s in self.manifest.subsets}

    def register(self, spec: DatasetSpec) -> None:
        self._subsets[spec.name] = spec
        self.manifest.subsets = list(self._subsets.values())

    def get(self, name: str) -> DatasetSpec:
        try:
            return self._subsets[name]
        except KeyError:
            raise KeyError(f"unknown dataset subset '{name}'; available: {sorted(self._subsets)}") from None

    def names(self) -> list[str]:
        return sorted(self._subsets)


@dataclass
class Dataset:
    """一个可运行的数据集视图：任务 + 划分 + 资产库。"""

    tasks: list[BenchmarkTask]
    splits: Splits
    library: AssetLibrary
    manifest: DatasetManifest = field(default_factory=lambda: DatasetManifest(name="gsblender-benchmark"))
    task_errors: list[str] = field(default_factory=list)

    @classmethod
    def load(
        cls,
        *,
        root: str | Path = ".",
        tasks_root: str | Path = DEFAULT_TASKS_ROOT,
        splits_path: str | Path | None = DEFAULT_SPLITS,
        manifest_path: str | Path | None = DEFAULT_MANIFEST,
        asset_library_path: str | Path | None = DEFAULT_ASSET_LIBRARY,
        validator: TaskValidator | None = None,
    ) -> Dataset:
        root = Path(root)
        tasks_root_resolved = _resolve(tasks_root, root)
        tasks, failures = load_tasks(tasks_root_resolved, validator=validator, strict=False) if tasks_root_resolved.exists() else ([], [])
        return cls(
            tasks=tasks,
            splits=load_splits(splits_path, root),
            library=AssetLibrary.load(_resolve(asset_library_path, root) if asset_library_path else None, root=root),
            manifest=DatasetManifest.load(_resolve(manifest_path, root) if manifest_path else None, root=root),
            task_errors=[str(f) for f in failures],
        )

    def tasks_for_split(self, split: str) -> list[BenchmarkTask]:
        allowed = self.splits.assets(split)
        if allowed == ["*"]:
            return list(self.tasks)
        return [t for t in self.tasks if t.asset_id in set(allowed)]

    def available_asset_ids(self) -> set[str]:
        out = set()
        for asset_id in self.library.asset_ids():
            try:
                self.library.load_asset(asset_id)
                out.add(asset_id)
            except FileNotFoundError:
                continue
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.to_dict(),
            "splits": self.splits.to_dict(),
            "num_tasks": len(self.tasks),
            "assets": self.library.asset_ids(),
            "task_errors": list(self.task_errors),
        }


def load_tasks_for_split(
    dataset: Dataset,
    split: str,
    *,
    categories: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    max_tasks: int | None = None,
    include_missing_assets: bool = True,
) -> list[BenchmarkTask]:
    tasks = dataset.tasks_for_split(split)
    tasks = select_tasks(tasks, categories=categories, difficulties=difficulties, tags=tags)
    if not include_missing_assets:
        available = dataset.available_asset_ids()
        tasks = [t for t in tasks if t.asset_id in available]
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    return tasks


def select_tasks(
    tasks: Iterable[BenchmarkTask],
    *,
    categories: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    asset_ids: Iterable[str] | None = None,
    task_ids: Iterable[str] | None = None,
    representations: Iterable[str] | None = None,
) -> list[BenchmarkTask]:
    cats = {Category(c) for c in categories} if categories else None
    diffs = {Difficulty(str(d).lower()) for d in difficulties} if difficulties else None
    tag_set = {t.lower() for t in tags} if tags else None
    asset_set = set(asset_ids) if asset_ids else None
    id_set = set(task_ids) if task_ids else None
    rep_set = set(representations) if representations else None
    out = []
    for task in tasks:
        if cats and task.category not in cats:
            continue
        if diffs and task.difficulty not in diffs:
            continue
        if tag_set and not tag_set & {t.lower() for t in task.tags}:
            continue
        if asset_set and task.asset_id not in asset_set:
            continue
        if id_set and task.task_id not in id_set:
            continue
        if rep_set and task.representation.value not in rep_set:
            continue
        out.append(task)
    return out


def check_ground_truth_quality(asset: Any, *, region_key: str = "region_ids_gt") -> dict[str, Any]:
    """GT 标注质量检查：必填数组、取值域、覆盖率、空区域、重复命名。"""
    from ..core.gaussian import is_gt_key

    issues: list[str] = []
    report: dict[str, Any] = {"asset_id": getattr(asset.metadata, "asset_id", "?"), "issues": issues, "ok": True}
    gt_keys = [k for k in asset.array_names if is_gt_key(k)]
    if not gt_keys:
        issues.append("asset carries no *_gt arrays")
    for key in ("opacity", "xyz"):
        if key not in asset:
            issues.append(f"required attribute '{key}' missing")
    for key in ("opacity",):
        if key in asset:
            values = np.asarray(asset.get(key), dtype=np.float64)
            if values.min() < 0 or values.max() > 1:
                issues.append(f"'{key}' outside [0, 1]")
    for key, upper in (("roughness", 1.0), ("metallic", 1.0)):
        if key in asset:
            values = np.asarray(asset.get(key), dtype=np.float64)
            if values.min() < 0 or values.max() > upper:
                issues.append(f"'{key}' outside [0, {upper}]")
    if "albedo" in asset:
        values = np.asarray(asset.get("albedo"), dtype=np.float64)
        if values.min() < 0 or values.max() > 1:
            issues.append("'albedo' outside [0, 1]")
    if region_key in asset:
        ids = np.asarray(asset.get(region_key))
        names = asset.get("region_names_gt", asset.get("region_names"))
        report["num_regions"] = int(len(np.unique(ids)))
        if names is not None:
            name_list = [str(n) for n in np.asarray(names).reshape(-1)]
            if len(set(name_list)) != len(name_list):
                issues.append("duplicate region names")
            if len(np.unique(ids)) > len(name_list):
                issues.append("more region ids than region names")
        coverage = int(np.sum(ids >= 0))
        report["region_coverage"] = coverage / max(asset.count, 1)
        if report["region_coverage"] < 0.5:
            issues.append(f"region labels cover only {report['region_coverage']:.1%} of gaussians")
        empty = [int(i) for i in np.unique(ids) if i >= 0 and np.sum(ids == i) == 0]
        if empty:
            issues.append(f"empty regions: {empty}")
    report["ok"] = not any(i for i in issues if not i.startswith("asset carries no"))
    return report


def summarize_tasks(tasks: Iterable[BenchmarkTask]) -> dict[str, Any]:
    tasks = list(tasks)
    by_cat: dict[str, int] = {}
    by_diff: dict[str, int] = {}
    by_rep: dict[str, int] = {}
    for task in tasks:
        by_cat[task.category.value] = by_cat.get(task.category.value, 0) + 1
        by_diff[task.difficulty.value] = by_diff.get(task.difficulty.value, 0) + 1
        by_rep[task.representation.value] = by_rep.get(task.representation.value, 0) + 1
    return {
        "total": len(tasks),
        "by_category": by_cat,
        "by_difficulty": by_diff,
        "by_representation": by_rep,
        "assets": sorted({t.asset_id for t in tasks}),
        "evaluators": sorted({t.evaluation.evaluator for t in tasks}),
    }


def task_files(root: str | Path) -> list[Path]:
    return iter_task_files(root)
