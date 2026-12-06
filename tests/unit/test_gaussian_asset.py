"""Gaussian 资产、版本管理与 GT 访问控制测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gsblender_benchmark.core.assets import AssetLibrary
from gsblender_benchmark.core.gaussian import (
    AssetView,
    GaussianAsset,
    GroundTruthAccessError,
    arrays_digest,
    pbr_diff_mask,
    pbr_max_abs_diff,
    save_asset_npz,
)
from gsblender_benchmark.utils import load_json
from tests.helpers import assert_no_ground_truth


def test_asset_requires_xyz(tiny_arrays):
    arrays = dict(tiny_arrays)
    arrays.pop("xyz")
    with pytest.raises(ValueError):
        GaussianAsset(arrays)


def test_asset_length_mismatch_rejected(tiny_arrays):
    arrays = dict(tiny_arrays)
    arrays["opacity"] = np.zeros(3, dtype=np.float32)
    with pytest.raises(ValueError):
        GaussianAsset(arrays)


def test_legend_arrays_do_not_need_gaussian_length(tiny_arrays):
    arrays = {**tiny_arrays, "region_names": np.asarray(["a", "b"]), "region_ids": np.zeros(20, dtype=np.int32)}
    asset = GaussianAsset(arrays)
    assert asset.count == 20


def test_gt_view_reads_gt_arrays(vase_asset):
    gt = vase_asset.ground_truth_view()
    assert "albedo_gt" in gt.names()
    assert gt.get("region_names_gt") is not None
    masks = gt.region_masks("material_region_ids_gt")
    assert set(masks) == {"body", "handle"}


def test_agent_view_blocks_gt_arrays(vase_asset):
    view = vase_asset.view()
    assert "albedo_gt" not in view
    with pytest.raises(GroundTruthAccessError):
        view.get("albedo_gt")
    with pytest.raises(GroundTruthAccessError):
        view.get("region_ids_gt")
    # 非 GT 的可读
    assert view.get("albedo") is not None


def test_agent_view_named_arrays_hide_gt(vase_asset):
    names = vase_asset.view().names()
    assert all(not n.endswith("_gt") for n in names)


def test_asset_to_dict_hides_gt_when_requested(vase_asset):
    payload = vase_asset.to_dict(include_gt=False)
    assert_no_ground_truth(payload)


def test_versioning_and_rollback(tiny_arrays):
    asset = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    assert asset.version == 0
    xyz = np.array(asset.get("xyz"), copy=True)
    xyz[0] += 1.0
    asset.set_or_update("xyz", xyz)
    version = asset.commit("move")
    assert version == 1
    assert asset.history[-1]["reason"] == "move"
    # 版本 0 永远是构造时的初始状态
    asset.rollback(0)
    assert np.allclose(asset.get("xyz"), tiny_arrays["xyz"])


def test_resize_requires_all_arrays(tiny_arrays):
    asset = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    asset.set_or_update("xyz", np.zeros((5, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        asset.commit("bad resize")


def test_set_or_update_allows_shrinking_everything(tiny_arrays):
    asset = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    keep = np.zeros(20, dtype=bool)
    keep[:10] = True
    for key in list(asset.array_names):
        asset.set_or_update(key, np.asarray(asset.get(key))[keep])
    asset.commit("delete")
    assert asset.count == 10


def test_digest_detects_change(tiny_arrays):
    a = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    before = a.digest()
    xyz = np.array(a.get("xyz"), copy=True)
    xyz[0, 0] += 0.5
    a.set_or_update("xyz", xyz)
    assert a.digest() != before


def test_digest_ignores_gt_when_not_requested(tiny_arrays):
    arrays = {**tiny_arrays, "albedo_gt": tiny_arrays["albedo"].copy()}
    a = GaussianAsset({k: v.copy() for k, v in arrays.items()})
    a.digest()
    arrays2 = {**arrays, "albedo_gt": tiny_arrays["albedo"] * 2}
    b = GaussianAsset({k: v.copy() for k, v in arrays2.items()})
    assert a.digest() == b.digest()
    assert a.digest(include_gt=True) != b.digest(include_gt=True)


def test_arrays_digest_stable():
    arrs = {"a": np.zeros(3, dtype=np.float32)}
    assert arrays_digest(arrs) == arrays_digest({"a": np.zeros(3, dtype=np.float32)})


def test_pbr_diff_mask_and_max_diff(tiny_arrays):
    before = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    after = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    metallic = np.array(after.get("metallic"), copy=True)
    metallic[:5] = 1.0
    after.set_or_update("metallic", metallic)
    masks = pbr_diff_mask(before, after)
    assert masks["metallic"].sum() == 5
    assert masks["albedo"].sum() == 0
    diffs = pbr_max_abs_diff(before, after)
    assert diffs["metallic"] == 1.0


def test_subview_preserves_global_indices(tiny_arrays):
    asset = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    view = asset.view()
    mask = np.zeros(20, dtype=bool)
    mask[[2, 4, 6]] = True
    sub = view.subview(mask)
    assert sub.count == 20
    assert sub.get("xyz").shape == (3, 3)
    assert sub.selected_indices().tolist() == [2, 4, 6]
    assert sub.index_of(np.array([2, 4, 6])).tolist() == [0, 1, 2]


def test_save_and_load_npz_roundtrip(tmp_path: Path, vase_asset):
    path = tmp_path / "asset.npz"
    save_asset_npz(vase_asset, path)
    loaded = GaussianAsset.from_npz(path)
    assert loaded.count == vase_asset.count
    assert loaded.digest(include_gt=True) == vase_asset.digest(include_gt=True)
    assert loaded.metadata.hash.startswith("sha256:")


def test_asset_dict_roundtrip(vase_asset):
    payload = vase_asset.to_dict()
    restored = GaussianAsset.from_dict(payload)
    assert restored.count == vase_asset.count
    assert restored.get("region_names").tolist() == vase_asset.get("region_names").tolist()
    assert restored.digest(include_gt=True) == vase_asset.digest(include_gt=True)


def test_library_loads_asset_and_metadata(tmp_path: Path, vase_asset):
    save_asset_npz(vase_asset, tmp_path / "demo_vase.npz")
    (tmp_path / "asset_library.json").write_text(
        '{"assets": [{"asset_id": "demo_vase", "path": "demo_vase.npz", "representation": "3DGS"}]}',
        encoding="utf-8",
    )
    lib = AssetLibrary.load(tmp_path / "asset_library.json", root=tmp_path)
    asset = lib.load_asset("demo_vase")
    assert asset.metadata.asset_id == "demo_vase"
    assert asset.metadata.hash.startswith("sha256:")


def test_library_missing_asset_raises(tmp_path: Path):
    lib = AssetLibrary.load(None)
    with pytest.raises(KeyError):
        lib.load_asset("nope")


def test_readonly_view_rejects_writes(tiny_arrays):
    asset = GaussianAsset({k: v.copy() for k, v in tiny_arrays.items()})
    view: AssetView = asset.view(writable=False)
    with pytest.raises(PermissionError):
        view.writable_asset()


def test_repo_asset_library_parses():
    root = Path(__file__).resolve().parents[2]
    data = load_json(root / "benchmark/datasets/asset_library.json")
    ids = {entry["asset_id"] for entry in data["assets"]}
    assert "prod_drill" in ids
    assert "prod_lamp_scan__noisy" in ids
