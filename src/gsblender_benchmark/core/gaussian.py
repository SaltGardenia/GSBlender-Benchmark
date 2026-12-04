"""Gaussian / 2DGS 资产的内存表示、版本管理与 GT 语义访问控制。

资产在磁盘上的格式（由 GSBlender 导出）是 ``.npz``：

必需数组
    ``xyz``      (N, 3) float32  —— 高斯中心
    ``opacity``  (N,)   float32  —— 0..1（未 sigmoid 前的 logits 由 ``metadata`` 标明）

可选数组
    ``scale``    (N, 3)             —— 各向异性尺度（3DGS）或 (N, 2) 圆盘半径（2DGS）
    ``rotation`` (N, 4)             —— 四元数 (w, x, y, z)
    ``sh``       (N, C, 3)          —— SH 系数
    ``normal``   (N, 3)             —— 2DGS 圆盘法线
    ``albedo``   (N, 3)             —— PBR 基色
    ``roughness``(N,)               —— PBR 粗糙度
    ``metallic`` (N,)               —— PBR 金属度

GT 数组一律以 ``*_gt`` 结尾（``object_ids_gt`` / ``component_ids_gt`` /
``material_region_ids_gt`` / ``visible_gt`` 等）。

**GT 隔离**：:meth:`GaussianAsset.view`（Agent 工具拿到的句柄）在读取 ``*_gt``
数据集时抛出 :class:`GroundTruthAccessError`；数值材料 GT 通过
:meth:`GaussianAsset.ground_truth_view` 单独对 Evaluator 开放。
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import json_default, load_json

__all__ = [
    "GroundTruthAccessError",
    "GaussianAsset",
    "AssetView",
    "GroundTruthView",
    "asset_from_npz",
    "asset_from_dict",
    "save_asset_npz",
    "arrays_digest",
    "CAUSAL_ARRAYS",
    "pbr_diff_mask",
    "pbr_max_abs_diff",
]

#: 参与「Gaussian 是否发生变化」判定的数组。材料参数刻意不在此列：
#: 材料数值变化单独由 PBR 指标衡量，否则 uncured material edit 会被算成几何变化。
CAUSAL_ARRAYS = ("xyz", "scale", "rotation", "normal", "opacity", "sh")

GT_SUFFIX = "_gt"

#: 与 Gaussian 数量无关的「图例」数组（区域名字、材料名字等）。
LEGEND_ARRAYS = frozenset({"region_names", "material_names", "class_names", "category_names"})


class GroundTruthAccessError(PermissionError):
    """Agent 试图读取 GT 时抛出。"""


def arrays_digest(arrays: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        digest.update(key.encode("utf-8"))
        digest.update(str(arr.dtype).encode())
        digest.update(str(arr.shape).encode())
        digest.update(arr.tobytes())
    return "sha256:" + digest.hexdigest()


def _as_array(value: Any, dtype: Any = None) -> np.ndarray:
    if isinstance(value, str):
        return np.load(io.BytesIO(base64.b64decode(value)), allow_pickle=False)
    arr = np.array(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


@dataclass
class AssetMetadata:
    asset_id: str
    representation: str = "3DGS"
    path: str | None = None
    hash: str | None = None
    blend_file: str | None = None
    renderer: str | None = None
    gaussian_count: int = 0
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "asset_id": self.asset_id,
            "representation": self.representation,
            "path": self.path,
            "hash": self.hash,
            "blend_file": self.blend_file,
            "renderer": self.renderer,
            "gaussian_count": self.gaussian_count,
            "tags": list(self.tags),
        }
        out.update(copy.deepcopy(self.extra))
        return out


class GaussianAsset:
    """一份 Gaussian 资产的内存状态 + 版本号。

    每次写操作都通过 :meth:`commit` 生成新版本（深拷贝快照），这样：
    * 轨迹里的 ``state_version`` 能精确指向某一步的状态；
    * 编辑安全评测能对比「写前」与「写后」，计算 UMR；
    * 事务回滚只需恢复快照。
    """

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        metadata: AssetMetadata | None = None,
        *,
        version: int = 0,
        parent: GaussianAsset | None = None,
    ) -> None:
        self._arrays = {k: np.asarray(v) for k, v in arrays.items()}
        self.metadata = metadata or AssetMetadata(asset_id="unnamed")
        self.version = version
        self._parent = parent
        #: 版本号 -> 该版本固化的数组快照（版本 0 即构造时的初始状态）
        self._snapshots: dict[int, dict[str, np.ndarray]] = {version: {k: v.copy() for k, v in self._arrays.items()}}
        self._history: list[dict[str, Any]] = []
        self._validate()

    # ---- 构造 -----------------------------------------------------------
    def _validate(self) -> None:
        if "xyz" not in self._arrays:
            raise ValueError(f"asset {self.metadata.asset_id}: missing required array 'xyz'")
        n = self.count
        for key, arr in self._arrays.items():
            if is_gt_key(key) or is_legend_key(key):
                continue
            if arr.ndim == 0:
                raise ValueError(f"asset {self.metadata.asset_id}: array '{key}' is scalar")
            if arr.shape[0] != n:
                raise ValueError(
                    f"asset {self.metadata.asset_id}: array '{key}' has {arr.shape[0]} rows, expected {n}"
                )
        if self._arrays["xyz"].shape[1:] != (3,):
            raise ValueError(f"asset {self.metadata.asset_id}: xyz must be (N, 3)")
        self.metadata.gaussian_count = n
        self.metadata.representation = self.metadata.representation or ("2DGS" if "normal" in self._arrays else "3DGS")

    @classmethod
    def from_npz(cls, path: str | Path, metadata: AssetMetadata | None = None) -> GaussianAsset:
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: np.array(data[k]) for k in data.files}
        meta_path = path.with_suffix(".meta.json")
        if metadata is None and meta_path.is_file():
            raw = load_json(meta_path)
            metadata = AssetMetadata(
                asset_id=raw.get("asset_id", path.stem),
                representation=raw.get("representation", "3DGS"),
                renderer=raw.get("renderer"),
                tags=list(raw.get("tags") or []),
                extra={k: v for k, v in raw.items() if k not in {"asset_id", "representation", "renderer", "tags"}},
            )
        if metadata is None:
            metadata = AssetMetadata(asset_id=path.stem)
        metadata.path = str(path)
        metadata.hash = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if metadata.blend_file is None and path.with_suffix(".blend").is_file():
            metadata.blend_file = str(path.with_suffix(".blend"))
        return cls(arrays, metadata)

    @classmethod
    def from_dict(cls, data: dict[str, Any], metadata: AssetMetadata | None = None) -> GaussianAsset:
        source = data.get("arrays") or data
        specs = data.get("array_specs") or {}
        arrays = {}
        for key, value in source.items():
            raw = _as_array(value)
            spec = specs.get(key)
            if spec and tuple(raw.shape) != tuple(spec["shape"]):
                raw = raw.reshape(spec["shape"])
            arrays[key] = raw
        meta = data.get("metadata") if "arrays" in data else None
        if metadata is None and meta:
            metadata = AssetMetadata(
                asset_id=meta.get("asset_id", "unnamed"),
                representation=meta.get("representation", "3DGS"),
                renderer=meta.get("renderer"),
                tags=list(meta.get("tags") or []),
                extra={k: v for k, v in meta.items() if k not in {"asset_id", "representation", "renderer", "tags"}},
            )
        return cls(arrays, metadata)

    def to_dict(self, include_gt: bool = True) -> dict[str, Any]:
        arrays: dict[str, str] = {}
        specs: dict[str, dict[str, Any]] = {}
        for key, arr in self._arrays.items():
            if is_gt_key(key) and not include_gt:
                continue
            # 统一用 numpy 的 .npy 编码（含 dtype/形状/字节序），字符串与数值数组都好处理
            buffer = io.BytesIO()
            np.save(buffer, arr, allow_pickle=False)
            arrays[key] = base64.b64encode(buffer.getvalue()).decode("ascii")
            specs[key] = {"dtype": str(arr.dtype), "shape": list(arr.shape)}
        return {"metadata": self.metadata.to_dict(), "version": self.version, "arrays": arrays, "array_specs": specs}

    # ---- 基本访问 -------------------------------------------------------
    @property
    def count(self) -> int:
        return int(self._arrays["xyz"].shape[0])

    @property
    def array_names(self) -> list[str]:
        return sorted(self._arrays)

    def __contains__(self, key: str) -> bool:
        return key in self._arrays

    def get(self, key: str, default: Any = None) -> Any:
        return self._arrays.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """新增一个数组；已存在则报错（新增/覆盖语义分开，避免误用）。"""
        if key in self._arrays:
            raise KeyError(f"array '{key}' already exists; use update()")
        arr = np.asarray(value)
        if arr.ndim and arr.shape[0] != self.count:
            raise ValueError(f"array '{key}' length {arr.shape[0]} != gaussian count {self.count}")
        self._arrays[key] = arr

    def set_or_update(self, key: str, value: Any) -> None:
        """工具层写接口：存在则覆盖（允许改变 N，用于删除/复制），不存在则新增。

        长度只能「一起变」：所有与 Gaussian 一一对应的数组必须最终统一。因此当
        当前仍有数组长度不一致时，先写入，再在 :meth:`_validate_lengths` 里统一检查；
        工具在删除/复制时会遍历全部数组依次写入。
        """
        arr = np.asarray(value)
        if arr.ndim == 0:
            raise ValueError(f"array '{key}' must have at least one dimension")
        self._arrays[key] = arr
        self.metadata.gaussian_count = self.count

    def _validate_lengths(self) -> None:
        n = self.count
        mismatched = [
            key
            for key, arr in self._arrays.items()
            if not is_legend_key(key) and arr.ndim and arr.shape[0] != n
        ]
        if mismatched:
            raise ValueError(
                f"inconsistent gaussian count {n}; arrays with a different length: "
                + ", ".join(f"{k}({self._arrays[k].shape[0]})" for k in mismatched)
            )

    def update(self, key: str, value: Any) -> None:
        arr = np.asarray(value)
        if key not in self._arrays:
            raise KeyError(f"array '{key}' does not exist")
        if arr.shape != self._arrays[key].shape:
            raise ValueError(f"array '{key}' shape {arr.shape} != {self._arrays[key].shape}")
        self._arrays[key] = arr

    def remove(self, key: str) -> None:
        if key in ("xyz",):
            raise KeyError("cannot remove xyz")
        self._arrays.pop(key, None)

    def copy(self) -> GaussianAsset:
        clone = GaussianAsset(
            {k: v.copy() for k, v in self._arrays.items()},
            copy.deepcopy(self.metadata),
            version=self.version,
            parent=self,
        )
        return clone

    # ---- 版本管理 -------------------------------------------------------
    def commit(self, reason: str = "", tool: str | None = None) -> int:
        """把当前修改固化成一个新版本，返回新版本号。

        语义：``commit`` 之前的所有修改都属于「版本 N-1 的快照」，因此先把本次改动
        记到当前版本号下，再让版本号 +1。这样 ``rollback(0)`` 总能回到构造时的状态。
        """
        self._validate_lengths()
        self._snapshots[self.version + 1] = {k: v.copy() for k, v in self._arrays.items()}
        self.version += 1
        self._history.append({"version": self.version, "reason": reason, "tool": tool})
        return self.version

    def rollback(self, version: int | None = None) -> int:
        """回滚到某个快照版本（默认回滚当前版本内的未提交修改前状态）。"""
        target = self.version if version is None else version
        snapshot = self._snapshots.get(target)
        if snapshot is None:
            # 回滚到最初的版本 0：若未保存快照则改为从父资产恢复
            if target == 0 and self._parent is not None:
                self._arrays = {k: v.copy() for k, v in self._parent._arrays.items()}
            else:
                raise KeyError(f"no snapshot for version {target}")
        else:
            self._arrays = {k: v.copy() for k, v in snapshot.items()}
        self.version = target
        return self.version

    def snapshot(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._arrays.items()}

    def restore(self, snapshot: dict[str, np.ndarray]) -> None:
        self._arrays = {k: v.copy() for k, v in snapshot.items()}

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    # ---- 语义访问控制 ---------------------------------------------------
    def view(self, mask: np.ndarray | None = None, *, writable: bool = True) -> AssetView:
        """Agent 侧句柄：屏蔽 ``*_gt`` 数据集。"""
        return AssetView(self, mask=mask, writable=writable)

    def ground_truth_view(self) -> GroundTruthView:
        """Evaluator 侧句柄：允许读取 ``*_gt`` 数据与数值材料 GT。"""
        return GroundTruthView(self)

    # ---- 差异计算 -------------------------------------------------------
    def causal_arrays(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in self._arrays.items() if k in CAUSAL_ARRAYS}

    def pbr_arrays(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in self._arrays.items() if k in ("albedo", "roughness", "metallic")}

    def digest(self, include_gt: bool = False) -> str:
        arrays = {k: v for k, v in self._arrays.items() if include_gt or not is_gt_key(k)}
        return arrays_digest(arrays)


class AssetView:
    """只读/写受限的资产视图，Agent 工具唯一允许持有的资产句柄。"""

    def __init__(self, asset: GaussianAsset, mask: np.ndarray | None = None, writable: bool = True) -> None:
        self._asset = asset
        self._mask = None if mask is None else np.asarray(mask, dtype=bool)
        self._writable = writable

    def __repr__(self) -> str:
        return f"AssetView(asset_id={self._asset.metadata.asset_id!r}, n={self.count}, writable={self._writable})"

    @property
    def metadata(self) -> AssetMetadata:
        return self._asset.metadata

    @property
    def version(self) -> int:
        return self._asset.version

    @property
    def count(self) -> int:
        return self._asset.count

    @property
    def writable(self) -> bool:
        return self._writable

    def _guard(self, key: str) -> None:
        if is_gt_key(key):
            raise GroundTruthAccessError(
                f"'{key}' is ground-truth data and is not exposed to agents. "
                "Use scene properties / masks / renders instead."
            )

    def names(self) -> list[str]:
        return [k for k in self._asset.array_names if not is_gt_key(k)]

    def __contains__(self, key: str) -> bool:
        return not is_gt_key(key) and key in self._asset

    def get(self, key: str, default: Any = None) -> np.ndarray | Any:
        self._guard(key)
        value = self._asset.get(key)
        if value is None:
            return default
        if self._mask is not None and value.ndim and value.shape[0] == self.count:
            return value[self._mask]
        return value

    def index_of(self, global_indices: np.ndarray) -> np.ndarray:
        """把全局 Gaussian 下标映射到当前视图内的下标。"""
        if self._mask is None:
            return np.asarray(global_indices, dtype=np.int64)
        lookup = np.full(self.count, -1, dtype=np.int64)
        lookup[self._mask] = np.arange(int(self._mask.sum()))
        return lookup[np.asarray(global_indices, dtype=np.int64)]

    def subview(self, mask: np.ndarray) -> AssetView:
        """在当前可见集合上再取子集，保持全局下标语义。"""
        mask = np.asarray(mask, dtype=bool)
        if self._mask is None:
            combined = mask
        else:
            combined = np.zeros(self.count, dtype=bool)
            combined[self._mask] = mask
        return AssetView(self._asset, mask=combined, writable=self._writable)

    def selected_indices(self) -> np.ndarray:
        if self._mask is None:
            return np.arange(self.count, dtype=np.int64)
        return np.flatnonzero(self._mask)

    def writable_asset(self) -> GaussianAsset:
        if not self._writable:
            raise PermissionError("asset view is read-only")
        return self._asset


class GroundTruthView:
    """Evaluator 专用：可读全部数组（含 ``*_gt``）。"""

    def __init__(self, asset: GaussianAsset) -> None:
        self._asset = asset

    @property
    def asset(self) -> GaussianAsset:
        return self._asset

    @property
    def count(self) -> int:
        return self._asset.count

    def names(self) -> list[str]:
        return self._asset.array_names

    def __contains__(self, key: str) -> bool:
        return key in self._asset

    def get(self, key: str, default: Any = None) -> Any:
        value = self._asset.get(key)
        return default if value is None else value

    def material_gt(self) -> dict[str, np.ndarray]:
        out = {}
        for key in ("albedo_gt", "roughness_gt", "metallic_gt"):
            if key in self._asset:
                out[key] = self._asset.get(key)
        return out

    def region_masks(self, region_key: str = "material_region_ids_gt") -> dict[str, np.ndarray]:
        ids = self._asset.get(region_key)
        if ids is None:
            return {}
        names = self._asset.get("region_names_gt")
        out: dict[str, np.ndarray] = {}
        for idx in np.unique(ids):
            if names is not None:
                label = str(np.asarray(names)[int(idx)])
            else:
                label = f"region_{int(idx)}"
            out[label] = ids == idx
        return out


# ---- 辅助函数 --------------------------------------------------------


def is_gt_key(key: str) -> bool:
    return key.endswith(GT_SUFFIX) or key in ("material_gt", "gt", "ground_truth")


def is_legend_key(key: str) -> bool:
    """与 Gaussian 数量无关的图例数组（如 ``region_names_gt``）。"""
    return key in LEGEND_ARRAYS or key.endswith("_names_gt") or key.endswith("_names")


def asset_from_npz(path: str | Path, metadata: AssetMetadata | None = None) -> GaussianAsset:
    return GaussianAsset.from_npz(path, metadata)


def asset_from_dict(data: dict[str, Any], metadata: AssetMetadata | None = None) -> GaussianAsset:
    return GaussianAsset.from_dict(data, metadata)


def save_asset_npz(asset: GaussianAsset, path: str | Path, include_gt: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: v for k, v in asset._arrays.items() if include_gt or not is_gt_key(k)
    }
    np.savez_compressed(path, **arrays)
    return path


def _unwrap_asset(obj: Any) -> GaussianAsset:
    """同时接受 GaussianAsset 与 GroundTruthView。"""
    if isinstance(obj, GaussianAsset):
        return obj
    asset = getattr(obj, "asset", None)
    if isinstance(asset, GaussianAsset):
        return asset
    raise TypeError(f"expected GaussianAsset, got {type(obj).__name__}")


def pbr_diff_mask(before: Any, after: Any, tol: float = 1e-6) -> dict[str, np.ndarray]:
    """对每个 PBR 参数返回「该参数发生变化的 Gaussian」布尔掩码。"""
    before = _unwrap_asset(before)
    after = _unwrap_asset(after)
    out: dict[str, np.ndarray] = {}
    n = min(before.count, after.count)
    if n <= 0:
        return out
    for key in ("albedo", "roughness", "metallic"):
        a = before.get(key)
        b = after.get(key)
        if a is None or b is None:
            continue
        a = np.asarray(a).reshape(before.count, -1)[:n]
        b = np.asarray(b).reshape(after.count, -1)[:n]
        out[key] = np.any(np.abs(a - b) > tol, axis=1)
    return out


def pbr_max_abs_diff(before: Any, after: Any) -> dict[str, float]:
    before = _unwrap_asset(before)
    after = _unwrap_asset(after)
    out: dict[str, float] = {}
    n = min(before.count, after.count)
    if n == 0:
        return out
    for key in ("albedo", "roughness", "metallic"):
        a, b = before.get(key), after.get(key)
        if a is None or b is None:
            continue
        out[key] = float(np.max(np.abs(np.asarray(a)[:n].astype(np.float64) - np.asarray(b)[:n].astype(np.float64))))
    return out


def summarize_gt_keys(asset: GaussianAsset) -> dict[str, Any]:
    out = {}
    for key in asset.array_names:
        if is_gt_key(key):
            out[key] = {"shape": list(asset.get(key).shape), "dtype": str(asset.get(key).dtype)}
    return out


def _json_default(obj: Any) -> Any:  # pragma: no cover - 兼容旧调用
    return json_default(obj)


def iter_arrays(asset: GaussianAsset) -> Iterator[tuple[str, np.ndarray]]:
    yield from asset._arrays.items()
