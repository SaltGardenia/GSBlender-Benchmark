"""Pytest 共享 fixture。

所有测试都只依赖 numpy（+ 可选 jsonschema），不需要 Blender / GPU / 数据集：
demo 资产在临时目录中按需生成，避免测试之间互相影响。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from gsblender_benchmark.core.assets import AssetEntry, AssetLibrary
from gsblender_benchmark.core.gaussian import AssetMetadata, GaussianAsset, save_asset_npz
from gsblender_benchmark.core.production_assets import MATERIALS, _sample, build_asset, build_variant
from gsblender_benchmark.core.production_assets import Component as Part
from gsblender_benchmark.core.session import AgentSession, SessionRecord, SessionStats
from gsblender_benchmark.core.task import (
    BenchmarkTask,
    Category,
    Constraints,
    EvaluationSpec,
    TaskInput,
)
from gsblender_benchmark.core.tools import build_toolset

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


def _downsample(asset: GaussianAsset, keep_every: int) -> GaussianAsset:
    """均匀下采样点云；逐点数组一起裁，图例级数组（*_names）保持原样。"""
    total = asset.count
    mask = np.zeros(total, dtype=bool)
    mask[::keep_every] = True
    arrays = {}
    for key in asset.array_names:
        value = np.asarray(asset.get(key))
        if (
            value.ndim
            and value.shape[0] == total
            and not key.endswith("_names")
            and not key.endswith("_names_gt")
        ):
            arrays[key] = value[mask]
        else:
            arrays[key] = value
    metadata = AssetMetadata(**asset.metadata.__dict__)
    metadata.extra = dict(asset.metadata.extra)
    return GaussianAsset(arrays, metadata)


@pytest.fixture(scope="session")
def drill_asset() -> GaussianAsset:
    return _downsample(build_asset("prod_drill"), 7)


@pytest.fixture(scope="session")
def pump_asset() -> GaussianAsset:
    return _downsample(build_asset("prod_pump"), 10)


@pytest.fixture(scope="session")
def scan_asset() -> GaussianAsset:
    """带扫描缺陷（飞点 / 重影 / 法线翻转 / 抖动）的退化资产。"""
    return _downsample(build_variant("prod_lamp_scan", "noisy")[1], 4)


@pytest.fixture(scope="session")
def component_asset() -> GaussianAsset:
    """干净台灯：组件 / 层级 / Pivot / 材料 GT 齐全。"""
    return _downsample(build_asset("prod_lamp_scan"), 4)


@pytest.fixture()
def vase_asset() -> GaussianAsset:
    """两件金属/陶瓷件的小资产（保留旧测试 ``demo_vase`` 的 body + handle 语义）。"""
    rng = np.random.default_rng(3)
    parts = [
        Part("body", "cylinder", (0.0, 0.0, 0.0), (0.3, 0.55), "ceramic", 420),
        Part("handle", "torus", (0.34, 0.0, 0.02), (0.13, 0.035), "chrome", 120, parent="body"),
    ]
    chunks = []
    for index, part in enumerate(parts):
        points, normals = _sample(part, rng)
        n = points.shape[0]
        material = MATERIALS[part.material]
        chunks.append(
            {
                "xyz": points.astype(np.float32),
                "normal": normals.astype(np.float32),
                "scale": np.abs(rng.normal(0.03, 0.005, size=(n, 3))).astype(np.float32),
                "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
                "opacity": np.full(n, 0.95, dtype=np.float32),
                "sh": np.zeros((n, 1, 3), dtype=np.float32),
                "albedo": np.tile(np.asarray(material["albedo"], dtype=np.float32), (n, 1)),
                "roughness": np.full(n, material["roughness"], dtype=np.float32),
                "metallic": np.full(n, material["metallic"], dtype=np.float32),
                "region_ids": np.full(n, index, dtype=np.int32),
                "component_ids_gt": np.full(n, index, dtype=np.int32),
                "material_region_ids_gt": np.full(n, index, dtype=np.int32),
                "object_ids_gt": np.zeros(n, dtype=np.int32),
            }
        )
    arrays = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    n = arrays["xyz"].shape[0]
    arrays["region_names"] = np.asarray(["body", "handle"])
    arrays["region_names_gt"] = np.asarray(["body", "handle"])
    arrays["material_region_names_gt"] = np.asarray(["ceramic", "chrome"])
    for key in ("albedo", "roughness", "metallic", "normal"):
        arrays[f"{key}_gt"] = arrays[key].copy()
    arrays["visible_gt"] = np.ones(n, dtype=bool)
    arrays["preserve_gt"] = np.zeros(n, dtype=bool)
    arrays["artifact_gt"] = np.zeros(n, dtype=bool)
    metadata = AssetMetadata(asset_id="demo_vase", representation="3DGS", renderer="numpy", tags=["unit"])
    metadata.extra = {"views": []}
    return GaussianAsset(arrays, metadata)


@pytest.fixture()
def table_asset() -> GaussianAsset:
    """两个物体的 2DGS 小资产（保留旧测试 ``demo_table`` 的 table_top + cup 语义）。"""
    rng = np.random.default_rng(5)
    n_top, n_cup = 120, 60
    top = np.stack([rng.uniform(-1.2, 1.2, n_top), rng.uniform(-0.9, 0.9, n_top), np.full(n_top, -0.05)], axis=1)
    center = np.array([0.3, 0.1, 0.2])
    cup = rng.normal(size=(n_cup, 3))
    cup = cup / np.linalg.norm(cup, axis=1, keepdims=True) * 0.25 + center
    xyz = np.concatenate([top, cup]).astype(np.float32)
    normals = np.concatenate([np.tile([0.0, 0.0, 1.0], (n_top, 1)), cup - center]).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    n = xyz.shape[0]
    ids = np.concatenate([np.zeros(n_top), np.ones(n_cup)]).astype(np.int32)
    arrays = {
        "xyz": xyz,
        "normal": normals,
        "scale": np.full((n, 3), 0.03, dtype=np.float32),
        "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
        "opacity": np.full(n, 0.95, dtype=np.float32),
        "sh": np.zeros((n, 1, 3), dtype=np.float32),
        "albedo": np.concatenate(
            [np.tile(np.asarray(MATERIALS["wood"]["albedo"], dtype=np.float32), (n_top, 1)),
             np.tile(np.asarray(MATERIALS["ceramic"]["albedo"], dtype=np.float32), (n_cup, 1))]
        ),
        "roughness": np.concatenate([np.full(n_top, 0.68), np.full(n_cup, 0.35)]).astype(np.float32),
        "metallic": np.zeros(n, dtype=np.float32),
        "region_ids": ids,
        "component_ids_gt": ids,
        "material_region_ids_gt": ids,
        "object_ids_gt": ids,
        "region_names": np.asarray(["table_top", "cup"]),
        "region_names_gt": np.asarray(["table_top", "cup"]),
        "material_region_names_gt": np.asarray(["wood", "ceramic"]),
        "visible_gt": np.ones(n, dtype=bool),
        "preserve_gt": np.zeros(n, dtype=bool),
        "artifact_gt": np.zeros(n, dtype=bool),
    }
    for key in ("albedo", "roughness", "metallic", "normal"):
        arrays[f"{key}_gt"] = arrays[key].copy()
    metadata = AssetMetadata(asset_id="demo_table", representation="2DGS", renderer="numpy", tags=["unit"])
    metadata.extra = {"views": [{"name": "front", "position": [0.0, -3.0, 0.8], "target": [0.0, 0.0, 0.0]}]}
    return GaussianAsset(arrays, metadata)


@pytest.fixture()
def library(tmp_path: Path, vase_asset: GaussianAsset, table_asset: GaussianAsset) -> AssetLibrary:
    lib = AssetLibrary(root=tmp_path)
    for asset in (vase_asset, table_asset):
        path = tmp_path / f"{asset.metadata.asset_id}.npz"
        save_asset_npz(asset, path)
    for asset in (vase_asset, table_asset):
        lib.register(
            AssetEntry(
                asset_id=asset.metadata.asset_id,
                representation=asset.metadata.representation,
                path=str(tmp_path / f"{asset.metadata.asset_id}.npz"),
            )
        )
    return lib


def make_task(**overrides) -> BenchmarkTask:
    base = dict(
        task_id="unit_task_001",
        category=Category.STRUCTURED,
        asset_id="demo_vase",
        representation="3DGS",
        input=TaskInput(instruction="select the handle"),
        evaluation=EvaluationSpec(evaluator="gaussian_selection", primary_metric="iou", pass_threshold=0.5),
        ground_truth={"region_keys": ["handle"]},
        constraints=Constraints(read_only=True, allowed_tools=["describe_asset", "select_by_region_name", "get_selection_info"]),
    )
    base.update(overrides)
    return BenchmarkTask(**base)


@pytest.fixture()
def task_factory():
    return make_task


@pytest.fixture()
def session_factory(vase_asset: GaussianAsset):
    def build(task: BenchmarkTask | None = None, asset: GaussianAsset | None = None, **kwargs):
        task = task or make_task()
        asset = asset or vase_asset
        return AgentSession(
            task_id=task.task_id,
            asset=asset,
            tools=build_toolset(task.constraints.allowed_tools) if task.constraints.allowed_tools else build_toolset(),
            constraints=task.constraints,
            **kwargs,
        )

    return build


def record_from_snapshots(
    before: GaussianAsset,
    after: GaussianAsset,
    *,
    final_output=None,
    calls=None,
    observations=None,
) -> SessionRecord:
    record = SessionRecord(
        task_id="unit_task_001",
        final_output=final_output,
        initial_snapshot=before.snapshot(),
        final_snapshot=after.snapshot(),
        calls=calls or [],
        observations=observations or [],
        stats=SessionStats(),
    )
    return record


@pytest.fixture()
def make_record():
    return record_from_snapshots


@pytest.fixture(autouse=True)
def _clean_cwd(monkeypatch, tmp_path: Path):
    """部分默认路径相对 CWD，测试里统一切到仓库根。"""
    monkeypatch.chdir(REPO_ROOT)
    yield


@pytest.fixture()
def tiny_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 20
    return {
        "xyz": rng.normal(size=(n, 3)).astype(np.float32),
        "opacity": np.full(n, 0.9, dtype=np.float32),
        "albedo": np.tile(np.array([0.5, 0.5, 0.5], dtype=np.float32), (n, 1)),
        "roughness": np.full(n, 0.5, dtype=np.float32),
        "metallic": np.zeros(n, dtype=np.float32),
    }


def copy_tree(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst
