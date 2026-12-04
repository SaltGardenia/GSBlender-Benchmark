"""示例资产工厂：生成两个可以独立评测的合成资产（无需下载数据集）。

* ``demo_vase``   3DGS 花瓶：瓶身（ceramic）+ 金属把手（metal），
  带 ``region_ids``/``region_names``（Agent 可见）与 ``*_gt`` 标签/材质（仅 Evaluator 可见）；
* ``demo_table``  2DGS 桌面场景：两个物体，用于几何编辑与自主任务。

这两个资产**故意保留了训练/测试分离之外的「未见过物体」标记**，
可以直接用来跑通 Phase 1 的完整评测闭环（runner → evaluator → report → replay）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .gaussian import AssetMetadata, GaussianAsset

__all__ = ["make_vase_asset", "make_table_asset", "demo_assets", "MATERIAL_PRESETS"]

MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "ceramic": {"albedo": [0.86, 0.84, 0.80], "roughness": 0.35, "metallic": 0.0},
    "metal": {"albedo": [0.72, 0.73, 0.76], "roughness": 0.22, "metallic": 0.95},
    "plastic": {"albedo": [0.15, 0.35, 0.62], "roughness": 0.55, "metallic": 0.0},
    "rubber": {"albedo": [0.08, 0.08, 0.09], "roughness": 0.92, "metallic": 0.0},
    "wood": {"albedo": [0.45, 0.30, 0.18], "roughness": 0.70, "metallic": 0.0},
}


def _fibonacci_sphere(n: int, radius: float, center: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    xyz = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    xyz = xyz * radius * (1.0 + rng.normal(0.0, 0.004, size=(n, 1)))
    return xyz + center


def _torus(n: int, major: float, minor: float, center: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n, dtype=np.float64) + 0.5
    u = i * (2 * np.pi) * (1 + 5**0.5) * 0.5 % (2 * np.pi)
    v = i * 2.399963 % (2 * np.pi)
    x = (major + minor * np.cos(v)) * np.cos(u)
    y = (major + minor * np.cos(v)) * np.sin(u)
    z = minor * np.sin(v)
    xyz = np.stack([x, y, z], axis=1) + center
    normals = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], axis=1)
    xyz += rng.normal(0.0, 0.003, size=xyz.shape)
    return xyz, normals


def _make_gaussians(
    xyz: np.ndarray,
    normals: np.ndarray,
    material: dict[str, Any],
    rng: np.random.Generator,
    scale: float = 0.035,
) -> dict[str, np.ndarray]:
    n = xyz.shape[0]
    return {
        "xyz": xyz.astype(np.float32),
        "normal": normals.astype(np.float32),
        "scale": np.abs(rng.normal(scale, scale * 0.2, size=(n, 3))).astype(np.float32),
        "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
        "opacity": np.clip(rng.normal(0.92, 0.05, size=n), 0.0, 1.0).astype(np.float32),
        "sh": np.zeros((n, 1, 3), dtype=np.float32),
        "albedo": np.tile(np.asarray(material["albedo"], dtype=np.float32), (n, 1)),
        "roughness": np.full(n, material["roughness"], dtype=np.float32),
        "metallic": np.full(n, material["metallic"], dtype=np.float32),
    }


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in parts[0]:
        out[key] = np.concatenate([p[key] for p in parts], axis=0)
    return out


def make_vase_asset(*, n_body: int = 2400, n_handle: int = 700, seed: int = 7, representation: str = "3DGS") -> GaussianAsset:
    rng = np.random.default_rng(seed)
    body_xyz = _fibonacci_sphere(n_body, 1.0, np.array([0.0, 0.0, 0.0]), rng)
    body_xyz[:, 2] *= 1.25
    body_normals = body_xyz / (np.linalg.norm(body_xyz, axis=1, keepdims=True) + 1e-9)
    handle_xyz, handle_normals = _torus(n_handle, 1.05, 0.12, np.array([0.0, 0.0, 0.15]), rng)

    body = _make_gaussians(body_xyz, body_normals, MATERIAL_PRESETS["ceramic"], rng)
    handle = _make_gaussians(handle_xyz, handle_normals, MATERIAL_PRESETS["metal"], rng)
    arrays = _concat([body, handle])
    n = arrays["xyz"].shape[0]
    region_ids = np.concatenate([np.zeros(n_body, dtype=np.int32), np.ones(n_handle, dtype=np.int32)])
    arrays["region_ids"] = region_ids
    arrays["region_names"] = np.asarray(["body", "handle"])
    arrays["object_ids_gt"] = np.zeros(n, dtype=np.int32)
    arrays["component_ids_gt"] = region_ids.copy()
    arrays["material_region_ids_gt"] = region_ids.copy()
    arrays["region_names_gt"] = np.asarray(["body", "handle"])
    arrays["albedo_gt"] = arrays["albedo"].copy()
    arrays["roughness_gt"] = arrays["roughness"].copy()
    arrays["metallic_gt"] = arrays["metallic"].copy()
    arrays["normal_gt"] = arrays["normal"].copy()
    # 可见性 GT：全部视为可见（单视角合成资产）
    arrays["visible_gt"] = np.ones(n, dtype=bool)
    metadata = AssetMetadata(
        asset_id="demo_vase",
        representation=representation,
        renderer="numpy",
        tags=["synthetic", "unseen_objects", "multi_material"],
        extra={
            "views": [
                {"name": "front", "position": [0.0, -3.0, 0.6], "target": [0.0, 0.0, 0.0]},
                {"name": "side", "position": [3.0, 0.0, 0.6], "target": [0.0, 0.0, 0.0]},
                {"name": "top", "position": [0.0, 0.0, 3.5], "target": [0.0, 0.0, 0.0]},
            ],
            "lighting_presets": [
                {"name": "studio", "ambient": 0.2, "lights": [{"type": "directional", "direction": [0.3, 0.4, -1.0], "intensity": 1.2}]},
                {"name": "sunset", "ambient": 0.35, "environment": [1.0, 0.6, 0.4], "lights": [{"type": "point", "position": [2.0, -2.0, 2.0], "intensity": 1.0}]},
                {"name": "hdri_overcast", "ambient": 0.55, "environment": [0.8, 0.85, 0.9], "hdri": "overcast", "lights": []},
            ],
        },
    )
    return GaussianAsset(arrays, metadata)


def make_table_asset(*, n_top: int = 1200, n_cup: int = 600, seed: int = 11) -> GaussianAsset:
    rng = np.random.default_rng(seed)
    top_xyz = np.stack(
        [rng.uniform(-1.2, 1.2, n_top), rng.uniform(-0.9, 0.9, n_top), np.full(n_top, -0.05) + rng.normal(0, 0.003, n_top)],
        axis=1,
    )
    top_normals = np.tile(np.array([0.0, 0.0, 1.0]), (n_top, 1))
    cup_xyz = _fibonacci_sphere(n_cup, 0.25, np.array([0.3, 0.1, 0.2]), rng)
    cup_normals = cup_xyz - np.array([0.3, 0.1, 0.2])
    cup_normals /= np.linalg.norm(cup_normals, axis=1, keepdims=True) + 1e-9
    arrays = _concat(
        [
            _make_gaussians(top_xyz, top_normals, MATERIAL_PRESETS["wood"], rng, scale=0.05),
            _make_gaussians(cup_xyz, cup_normals, MATERIAL_PRESETS["plastic"], rng, scale=0.02),
        ]
    )
    n = arrays["xyz"].shape[0]
    region_ids = np.concatenate([np.zeros(n_top, dtype=np.int32), np.ones(n_cup, dtype=np.int32)])
    arrays["region_ids"] = region_ids
    arrays["region_names"] = np.asarray(["table_top", "cup"])
    arrays["object_ids_gt"] = region_ids.copy()
    arrays["component_ids_gt"] = region_ids.copy()
    arrays["material_region_ids_gt"] = region_ids.copy()
    arrays["region_names_gt"] = np.asarray(["table_top", "cup"])
    for key in ("albedo", "roughness", "metallic", "normal"):
        arrays[f"{key}_gt"] = arrays[key].copy()
    arrays["visible_gt"] = np.ones(n, dtype=bool)
    metadata = AssetMetadata(
        asset_id="demo_table",
        representation="2DGS",
        renderer="numpy",
        tags=["synthetic", "unseen_objects", "occlusion"],
        extra={
            "views": [
                {"name": "front", "position": [0.0, -3.0, 0.8], "target": [0.0, 0.0, 0.0]},
                {"name": "left", "position": [-3.0, 0.0, 0.8], "target": [0.0, 0.0, 0.0]},
            ],
            "lighting_presets": [
                {"name": "studio", "ambient": 0.25, "lights": [{"type": "directional", "direction": [0.0, 0.2, -1.0], "intensity": 1.1}]},
                {"name": "warm", "ambient": 0.3, "environment": [1.0, 0.8, 0.6], "lights": []},
            ],
        },
    )
    return GaussianAsset(arrays, metadata)


def demo_assets() -> dict[str, GaussianAsset]:
    return {"demo_vase": make_vase_asset(), "demo_table": make_table_asset()}
