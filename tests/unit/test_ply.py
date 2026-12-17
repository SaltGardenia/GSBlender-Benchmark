"""3DGS PLY 读取/写回与生产规模边界指标回归。"""

from __future__ import annotations

import numpy as np
import pytest

from gsblender_benchmark.core.assets import AssetEntry
from gsblender_benchmark.core.gaussian import GaussianAsset
from gsblender_benchmark.core.ply import PlyError, load_ply, read_ply_header, write_ply
from gsblender_benchmark.evaluators.metrics import boundary_f1


def _asset(n: int = 6) -> GaussianAsset:
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(n, 3)).astype(np.float32)
    sh = rng.normal(size=(n, 16, 3)).astype(np.float32) * 0.2
    return GaussianAsset(
        {
            "xyz": xyz,
            "sh": sh,
            "opacity": np.linspace(0.2, 0.8, n, dtype=np.float32),
            "scale": np.full((n, 3), 0.02, dtype=np.float32),
            "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
            "roughness": np.full(n, 0.5, dtype=np.float32),
            "metallic": np.zeros(n, dtype=np.float32),
        }
    )


def test_ply_roundtrip_preserves_3dgs_fields(tmp_path):
    original = _asset()
    path = write_ply(tmp_path / "roundtrip.ply", original)
    header = read_ply_header(path)
    assert header.vertex_count == original.count
    assert "f_rest_44" in header.names

    loaded = load_ply(path)
    assert loaded.count == original.count
    np.testing.assert_allclose(loaded.get("xyz"), original.get("xyz"), atol=1e-6)
    np.testing.assert_allclose(loaded.get("sh"), original.get("sh"), atol=1e-5)
    np.testing.assert_allclose(loaded.get("opacity"), original.get("opacity"), atol=1e-6)
    np.testing.assert_allclose(loaded.get("scale"), original.get("scale"), rtol=1e-6)
    np.testing.assert_allclose(loaded.get("rotation"), original.get("rotation"), atol=1e-6)


def test_ply_uses_logit_and_log_space(tmp_path):
    # 直接手写 1 个顶点：opacity=0 -> sigmoid 0.5，scale=0 -> exp 1.0。
    path = tmp_path / "one.ply"
    props = ["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = "\n".join(
        ["ply", "format binary_little_endian 1.0", "element vertex 1", *(f"property float {p}" for p in props), "end_header"]
    )
    row = np.zeros(1, dtype=[(p, "<f4") for p in props])
    row["rot_0"] = 2.0
    path.write_bytes(header.encode("ascii") + b"\n" + row.tobytes())

    loaded = load_ply(path)
    assert loaded.get("opacity")[0] == pytest.approx(0.5)
    np.testing.assert_allclose(loaded.get("scale")[0], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(loaded.get("rotation")[0], [1.0, 0.0, 0.0, 0.0])


def test_ply_rejects_non_ply_and_truncated_files(tmp_path):
    bad = tmp_path / "bad.ply"
    bad.write_text("not a ply file", encoding="utf-8")
    with pytest.raises(PlyError):
        read_ply_header(bad)

    path = write_ply(tmp_path / "truncated.ply", _asset())
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(PlyError, match="truncated"):
        load_ply(path)


def test_asset_entry_loads_ply_and_marks_tier(tmp_path):
    path = write_ply(tmp_path / "asset.ply", _asset())
    entry = AssetEntry(asset_id="prod_demo", path=str(path), format="ply", tier="production")
    asset = entry.materialize()
    assert asset.count == 6
    assert asset.metadata.extra["tier"] == "production"


def test_boundary_f1_scales_to_large_inputs():
    """5000 点以上走 KD-tree/空间格，不能构造 N×N 邻接矩阵。"""
    rng = np.random.default_rng(3)
    coords = rng.random((6000, 3))
    gt = coords[:, 0] < 0.5
    pred = coords[:, 0] < 0.5
    assert boundary_f1(gt, gt, coords, tolerance=0.02) > 0.8
    assert boundary_f1(pred, gt, coords, tolerance=0.02) > 0.8
