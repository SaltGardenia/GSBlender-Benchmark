"""最终资产适配：找文件、转格式、合并 GT、计算数组差异。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Iterable

import numpy as np

from ..core.exchange import AlignmentReport, load_external_asset, merge_ground_truth
from ..core.gaussian import GaussianAsset

__all__ = [
    "ExternalAsset",
    "find_final_assets",
    "load_final_asset",
    "asset_diff",
    "summarize_asset_diff",
]

_PBR_KEYS = ("albedo", "roughness", "metallic")
_GEOMETRY_KEYS = ("xyz", "scale", "rotation", "normal", "opacity", "sh")


@dataclass
class ExternalAsset:
    """外部最终资产 + 它的对齐/来源信息。"""

    asset: GaussianAsset
    path: Path
    sidecar: Path | None = None
    alignment: AlignmentReport | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sidecar": str(self.sidecar) if self.sidecar else None,
            "gaussian_count": self.asset.count,
            "alignment": self.alignment.to_dict() if self.alignment else None,
            "warnings": list(self.warnings),
        }


def find_final_assets(run_dir: str | Path) -> list[Path]:
    """找 run 目录里的最终资产；优先标准名，其次 ``final_asset_*.npz``。"""
    root = Path(run_dir)
    if not root.is_dir():
        return []
    exact = [root / "final_asset.npz", root / "final_asset.gsblender.npz"]
    found = [p for p in exact if p.is_file()]
    for p in sorted(root.glob("final_asset*.npz")):
        if p not in found:
            found.append(p)
    return found


def load_final_asset(
    run_dir: str | Path,
    initial: GaussianAsset,
    *,
    sidecar: str | Path | None = None,
    align: str = "xyz",
    atol: float = 1e-6,
) -> ExternalAsset | None:
    """加载最终资产并合并原始 GT；没有最终资产时返回 ``None``。"""
    paths = find_final_assets(run_dir)
    if not paths:
        return None
    path = paths[0]
    asset = load_external_asset(path, sidecar=sidecar)
    report = merge_ground_truth(asset, initial, align=align, atol=atol)
    meta = asset.metadata.extra or {}
    sidecar_path = Path(meta["region_sidecar"]) if meta.get("region_sidecar") else None
    warnings = list(meta.get("exchange_warnings") or [])
    return ExternalAsset(asset=asset, path=path, sidecar=sidecar_path, alignment=report, warnings=warnings)


def asset_diff(
    before: GaussianAsset,
    after: GaussianAsset,
    *,
    tol: float = 1e-6,
) -> dict[str, np.ndarray]:
    """逐 Gaussian 的材质/几何变化掩码。

    数量变化（删除/复制）无法逐行对齐时，把多出来/缺失的行视为变化；调用方
    仍应通过 :func:`merge_ground_truth` 的 ``N`` 校验决定是否可评 GT 指标。
    """
    n = min(before.count, after.count)
    changed_material = np.zeros(n, dtype=bool)
    changed_geometry = np.zeros(n, dtype=bool)
    if n:
        for key in _PBR_KEYS:
            a = before.get(key)
            b = after.get(key)
            if a is None or b is None:
                continue
            a = np.asarray(a)[:n].reshape(n, -1).astype(np.float64)
            b = np.asarray(b)[:n].reshape(n, -1).astype(np.float64)
            if a.shape != b.shape:
                changed_material[:] = True
                continue
            changed_material |= np.any(np.abs(a - b) > tol, axis=1)
        for key in _GEOMETRY_KEYS:
            a = before.get(key)
            b = after.get(key)
            if a is None or b is None:
                continue
            a = np.asarray(a)[:n].reshape(n, -1).astype(np.float64)
            b = np.asarray(b)[:n].reshape(n, -1).astype(np.float64)
            if a.shape != b.shape:
                changed_geometry[:] = True
                continue
            changed_geometry |= np.any(np.abs(a - b) > tol, axis=1)
    changed = changed_material | changed_geometry
    count_changed = before.count != after.count
    return {
        "material": changed_material,
        "geometry": changed_geometry,
        "changed": changed,
        "count_changed": np.asarray(count_changed),
    }


def summarize_asset_diff(diff: dict[str, np.ndarray]) -> dict[str, Any]:
    material = np.asarray(diff.get("material", []), dtype=bool)
    geometry = np.asarray(diff.get("geometry", []), dtype=bool)
    changed = np.asarray(diff.get("changed", []), dtype=bool)
    return {
        "material_changed": int(material.sum()),
        "geometry_changed": int(geometry.sum()),
        "changed": int(changed.sum()),
        "count_changed": bool(np.asarray(diff.get("count_changed", False)).any()),
    }


def region_mask(asset: GaussianAsset, names: Iterable[str]) -> np.ndarray:
    """按非 GT 的 ``region_ids/region_names`` 取区域并集（sidecar 派生的区域）。"""
    ids = asset.get("region_ids")
    labels = asset.get("region_names")
    mask = np.zeros(asset.count, dtype=bool)
    if ids is None or labels is None:
        return mask
    name_list = [str(name) for name in np.asarray(labels).reshape(-1)]
    wanted = {str(name) for name in names}
    picked = [i for i, name in enumerate(name_list) if name in wanted]
    if picked:
        mask |= np.isin(np.asarray(ids).reshape(-1), picked)
    return mask
