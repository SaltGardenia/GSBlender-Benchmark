"""生成生产任务用的参考设计图（P15）。

参考图 = 把「目标外观」渲染出来，只作为 Agent 的视觉输入（``input.images``），
不包含任何 GT 数值。这里用与资产相同的 numpy 渲染器保证可比，
换到 Blender 渲染器时只需替换 ``render`` 实现。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .gaussian import GaussianAsset
from .production_assets import MATERIALS, view_by_name

__all__ = ["make_reference_image", "save_reference_image"]


def make_reference_image(
    asset: GaussianAsset,
    *,
    material_overrides: dict[str, str],
    camera: dict[str, Any] | None = None,
    lighting: dict[str, Any] | None = None,
    resolution: int = 96,
) -> np.ndarray:
    """把指定组件换成目标材质后渲染一张参考图。

    ``material_overrides``：``{组件名: 材质名}``，材质名来自
    :data:`gsblender_benchmark.core.production_assets.MATERIALS`。
    """
    from .render import NumpyRenderer

    styled = asset.copy()
    names = [str(n) for n in np.asarray(styled.get("region_names_gt")).reshape(-1)]
    ids = np.asarray(styled.get("component_ids_gt")).reshape(-1)
    for component, material_name in material_overrides.items():
        if component not in names:
            continue
        mask = ids == names.index(component)
        material = MATERIALS[material_name]
        albedo = np.asarray(styled.get("albedo")).copy()
        roughness = np.asarray(styled.get("roughness")).copy()
        metallic = np.asarray(styled.get("metallic")).copy()
        albedo[mask] = np.asarray(material["albedo"], dtype=np.float32)
        roughness[mask] = material["roughness"]
        metallic[mask] = material["metallic"]
        styled.update("albedo", albedo.astype(np.float32))
        styled.update("roughness", roughness.astype(np.float32))
        styled.update("metallic", metallic.astype(np.float32))
    renderer = NumpyRenderer({"resolution": resolution})
    payload = renderer.render(
        styled.view(writable=False),
        camera=camera or view_by_name(asset, "front"),
        lighting=lighting or {"ambient": 0.2, "lights": [{"type": "directional", "direction": [0.3, 0.4, -1.0], "intensity": 1.2}]},
    )
    return np.asarray(payload["image"], dtype=np.float32)


def save_reference_image(image: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 不依赖 pillow：npz 是仓库内参考图的默认格式，评测端用同一个读取函数。
    np.savez_compressed(path, image=np.asarray(image, dtype=np.float32))
    return path

