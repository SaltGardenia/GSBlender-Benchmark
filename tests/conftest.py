"""Pytest 共享 fixture。

所有测试都只依赖 numpy（+ 可选 jsonschema），不需要 Blender / GPU / 数据集：
demo 资产在临时目录中按需生成，避免测试之间互相影响。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from gsblender_benchmark.core.assets import AssetLibrary
from gsblender_benchmark.core.demo_assets import make_table_asset, make_vase_asset
from gsblender_benchmark.core.gaussian import GaussianAsset, save_asset_npz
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


@pytest.fixture()
def vase_asset() -> GaussianAsset:
    return make_vase_asset(n_body=240, n_handle=80, seed=3)


@pytest.fixture()
def table_asset() -> GaussianAsset:
    return make_table_asset(n_top=120, n_cup=60, seed=5)


@pytest.fixture()
def library(tmp_path: Path, vase_asset: GaussianAsset, table_asset: GaussianAsset) -> AssetLibrary:
    lib = AssetLibrary(root=tmp_path)
    for asset in (vase_asset, table_asset):
        path = tmp_path / f"{asset.metadata.asset_id}.npz"
        save_asset_npz(asset, path)
    from gsblender_benchmark.core.assets import AssetEntry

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
        category=Category.UNDERSTANDING,
        asset_id="demo_vase",
        representation="3DGS",
        input=TaskInput(instruction="select the handle"),
        evaluation=EvaluationSpec(evaluator="gaussian_selection", primary_metric="iou", pass_threshold=0.5),
        ground_truth={"region_keys": ["handle"]},
        constraints=Constraints(read_only=True),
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
