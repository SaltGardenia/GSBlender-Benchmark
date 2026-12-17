"""资产库：资产 id -> 磁盘资产路径 + 元数据，并负责按任务加载资产。

目录约定（见 ``benchmark/datasets/README.md``）::

    benchmark/datasets/
      synthetic/{3dgs,2dgs}/<asset_id>/asset.npz
    benchmark/datasets/real_world/{3dgs,2dgs}/<asset_id>/asset.npz
    benchmark/datasets/annotations/<split>.json      # 任务文件
    benchmark/datasets/splits/splits.json            # train/val/test 划分
    benchmark/datasets/manifests/dataset_manifest.json

``asset_library.json`` 是可选的覆盖文件，支持把某个 asset_id 指到任意路径
（例如用户下载的大型数据集目录），也支持内联数组（测试与小规模 Demo）。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils import load_json, write_json_atomic
from .gaussian import AssetMetadata, GaussianAsset, asset_from_dict

__all__ = ["AssetEntry", "AssetLibrary"]


def _resolve(path: str | None, root: Path) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    return str(p)


@dataclass
class AssetEntry:
    asset_id: str
    representation: str = "3DGS"
    path: str | None = None
    blend_file: str | None = None
    renderer: str | None = None
    #: 资产格式：benchmark（xyz）/ gsblender（position + sidecar）/ ply（3DGS）。
    format: str = "benchmark"
    #: GSBlender 区域 sidecar 路径（format=gsblender 时可选）。
    sidecar: str | None = None
    #: 资产层级：synthetic / production；报告按 tier 分开统计，禁止跨层比较。
    tier: str = "synthetic"
    tags: list[str] = field(default_factory=list)
    inline: dict[str, Any] | None = None
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "asset_id": self.asset_id,
            "representation": self.representation,
            "path": self.path,
            "blend_file": self.blend_file,
            "renderer": self.renderer,
            "format": self.format,
            "sidecar": self.sidecar,
            "tier": self.tier,
            "tags": list(self.tags),
            "checkpoints": copy.deepcopy(self.checkpoints),
        }
        if self.inline is not None:
            out["inline"] = self.inline
        out.update(copy.deepcopy(self.extra))
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], root: Path) -> AssetEntry:
        known = {"asset_id", "representation", "path", "blend_file", "renderer", "format", "sidecar", "tier", "tags", "inline", "checkpoints"}
        tier = str(data.get("tier") or ("production" if data.get("kind") == "production" else "synthetic"))
        return cls(
            asset_id=str(data["asset_id"]),
            representation=str(data.get("representation", "3DGS")),
            path=_resolve(data.get("path"), root),
            blend_file=_resolve(data.get("blend_file"), root),
            renderer=data.get("renderer"),
            format=str(data.get("format") or "benchmark"),
            sidecar=_resolve(data.get("sidecar"), root),
            tier=tier,
            tags=list(data.get("tags") or []),
            inline=data.get("inline"),
            checkpoints=copy.deepcopy(data.get("checkpoints") or []),
            extra={k: v for k, v in data.items() if k not in known},
        )

    def materialize(self) -> GaussianAsset:
        """加载资产。内联数据优先（可在内存中构造小资产），否则读取 npz / gsblender / ply。"""
        extra = copy.deepcopy(self.extra)
        extra.setdefault("tier", self.tier)
        metadata = AssetMetadata(
            asset_id=self.asset_id,
            representation=self.representation,
            blend_file=self.blend_file,
            renderer=self.renderer,
            tags=list(self.tags),
            extra=extra,
        )
        if self.inline is not None:
            asset = asset_from_dict(self.inline, metadata=metadata)
            return asset
        if self.path is None:
            raise FileNotFoundError(
                f"asset '{self.asset_id}' has no path and no inline data. "
                "Download the dataset and register it in asset_library.json."
            )
        path = Path(self.path)
        if not path.is_file():
            raise FileNotFoundError(
                f"asset '{self.asset_id}' not found at {path}. "
                "数据集未下载时相关任务会被跳过（runner 默认 on_missing_asset=skip）。"
            )
        if self.format == "gsblender":
            from .exchange import load_external_asset

            asset = load_external_asset(path, sidecar=self.sidecar, metadata=metadata)
            return asset
        if self.format == "ply":
            from .ply import load_ply

            asset = load_ply(path, asset_id=self.asset_id, tier=self.tier)
            asset.metadata.tags = list(self.tags)
            asset.metadata.extra.update(extra)
            return asset
        asset = GaussianAsset.from_npz(path, metadata)
        return asset


class AssetLibrary:
    """asset_id -> AssetEntry 的注册表。"""

    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root)
        self._entries: dict[str, AssetEntry] = {}

    @classmethod
    def load(cls, path: str | Path | None, root: str | Path = ".") -> AssetLibrary:
        lib = cls(root=root)
        if path is None:
            return lib
        path = Path(path)
        if not path.is_file():
            return lib
        raw = load_json(path)
        entries = raw.get("assets", raw) if isinstance(raw, dict) else raw
        if isinstance(entries, dict):
            iterable = [dict({"asset_id": k}, **v) for k, v in entries.items()]
        else:
            iterable = entries
        for item in iterable:
            entry = AssetEntry.from_dict(item, Path(root))
            lib.register(entry)
        return lib

    def register(self, entry: AssetEntry) -> None:
        self._entries[entry.asset_id] = entry

    def register_inline(self, asset_id: str, asset: GaussianAsset, **kwargs: Any) -> AssetEntry:
        entry = AssetEntry(
            asset_id=asset_id,
            representation=asset.metadata.representation,
            inline=asset.to_dict(include_gt=True),
            renderer=asset.metadata.renderer,
            **kwargs,
        )
        self.register(entry)
        return entry

    def __contains__(self, asset_id: str) -> bool:
        return asset_id in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, asset_id: str) -> AssetEntry:
        if asset_id not in self._entries:
            raise KeyError(f"unknown asset_id '{asset_id}' (registered: {sorted(self._entries)})")
        return self._entries[asset_id]

    def asset_ids(self) -> list[str]:
        return sorted(self._entries)

    def load_asset(self, asset_id: str) -> GaussianAsset:
        return self.get(asset_id).materialize()

    def to_dict(self) -> dict[str, Any]:
        return {"assets": [e.to_dict() for e in self._entries.values()]}

    def save(self, path: str | Path) -> Path:
        return write_json_atomic(path, self.to_dict())
