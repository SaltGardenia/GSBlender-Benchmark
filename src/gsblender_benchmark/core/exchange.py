"""资产交换契约：Benchmark npz ↔ GSBlender npz。

Benchmark 的内部约定是 ``xyz`` + 内嵌 ``*_gt``；GSBlender 的导出约定是
``position`` + ``sh_dc/sh_rest`` + 独立的区域 sidecar。两套格式之间的换算不应该
散落在每个接入方的脚本里，因此集中在本模块：

* :func:`load_external_asset` —— 读 GSBlender 风格 npz，统一成 ``GaussianAsset``；
* :func:`export_external_asset` —— 把内部资产写成 GSBlender 可读的 npz + sidecar；
* :func:`merge_ground_truth` —— 把原始 Benchmark 资产的 GT 按行合并到最终资产。

三条硬规则：

1. **行对齐**：合并 GT 前必须校验 ``N`` 与 ``xyz`` 逐行一致；不一致直接抛
   :class:`AssetAlignmentError`，不允许「差不多就行」地错位评分；
2. **不把 sidecar 当 GT**：sidecar 里的区域是 Agent 编辑后的区域标注，只能作为
   ``region_ids/region_names``，GT 必须来自原始资产；
3. **默认不导出 GT**：避免把评测答案写进 Agent 可读的资产文件。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Mapping

import numpy as np

from .gaussian import AssetMetadata, GaussianAsset, is_gt_key, is_legend_key

__all__ = [
    "ExchangeError",
    "AssetAlignmentError",
    "REGION_SIDECAR_SUFFIX",
    "normalize_external_arrays",
    "load_external_asset",
    "export_external_asset",
    "merge_ground_truth",
    "find_region_sidecar",
    "region_sidecar_payload",
]

#: GSBlender 区域 sidecar 的默认后缀（``final_asset.npz`` → ``final_asset.gsblender.regions.json``）。
REGION_SIDECAR_SUFFIX = ".gsblender.regions.json"

#: 可以进入 ``AssetMetadata.extra`` 的字符串字段（不是逐 Gaussian 数组）。
_METADATA_KEYS = ("name", "representation", "metadata", "asset_id", "object_id")

#: 外部资产里表示「已删除」的数组；保留它不会影响评测，但会让 count 语义更完整。
_OPTIONAL_PER_GAUSSIAN = frozenset({"deleted"})


class ExchangeError(ValueError):
    """资产交换失败（格式不兼容、缺必需数组等）。"""


class AssetAlignmentError(ExchangeError):
    """最终资产与原始资产的 Gaussian 行不一致，不能合并 GT。"""


@dataclass
class AlignmentReport:
    """GT 合并报告。"""

    aligned: bool
    count_before: int
    count_after: int
    max_abs_xyz_diff: float | None = None
    copied: list[str] = field(default_factory=list)
    kept_final: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned": self.aligned,
            "count_before": self.count_before,
            "count_after": self.count_after,
            "max_abs_xyz_diff": self.max_abs_xyz_diff,
            "copied": list(self.copied),
            "kept_final": list(self.kept_final),
            "warnings": list(self.warnings),
        }


def _string_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        elif value.size == 1:
            value = value.reshape(-1)[0]
        else:
            return None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(value, str):
        return value
    return str(value)


def _as_sh_block(value: np.ndarray) -> np.ndarray:
    """把 SH 数组规整成 ``(N, C, 3)``。"""
    arr = np.asarray(value)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr.reshape(arr.shape[0], 1, 3)
    if arr.ndim == 2 and arr.shape[1] % 3 == 0:
        return arr.reshape(arr.shape[0], arr.shape[1] // 3, 3)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ExchangeError(f"SH array must be (N,3) or (N,C,3), got {arr.shape}")


def normalize_external_arrays(
    arrays: Mapping[str, Any],
    *,
    count: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[str]]:
    """把外部 npz 的数组名/形状规整为 Benchmark 约定。

    Returns
    -------
    (arrays, metadata, warnings)
        ``arrays`` 只含逐 Gaussian 数组与图例数组；``metadata`` 收集
        ``name/representation/metadata`` 等非数组信息；``warnings`` 记录被丢弃的
        非逐 Gaussian 数组，供报告显示（不静默丢数据）。
    """
    raw = {str(k): np.asarray(v) for k, v in dict(arrays).items()}
    n = count
    metadata: dict[str, Any] = {}
    warnings: list[str] = []

    if "position" in raw and "xyz" not in raw:
        raw["xyz"] = raw.pop("position")
    elif "position" in raw and "xyz" in raw:
        # 两个都有：保留 xyz，position 丢弃；如果内容不同，给出警告。
        if raw["position"].shape == raw["xyz"].shape and not np.allclose(raw["position"], raw["xyz"]):
            warnings.append("both 'position' and 'xyz' exist and differ; kept 'xyz'")
        raw.pop("position", None)

    if "xyz" in raw and n is None:
        n = int(raw["xyz"].shape[0]) if raw["xyz"].ndim >= 1 else None

    if "sh" not in raw:
        dc = raw.pop("sh_dc", None)
        rest = raw.pop("sh_rest", None)
        if dc is not None:
            blocks = [_as_sh_block(dc)]
            if rest is not None:
                blocks.append(_as_sh_block(rest))
            raw["sh"] = np.concatenate(blocks, axis=1)
        elif rest is not None:
            # 只有 sh_rest 时没有 DC 项，仍保留，但报告里提示。
            raw["sh"] = _as_sh_block(rest)
            warnings.append("external asset has 'sh_rest' but no 'sh_dc'")
    else:
        raw.pop("sh_dc", None)
        raw.pop("sh_rest", None)

    for key in _METADATA_KEYS:
        value = raw.get(key)
        if value is None:
            continue
        if value.ndim == 0 or (value.ndim == 1 and value.size <= 4 and value.dtype.kind in "OUS"):
            text = _string_value(value)
            if text:
                metadata[key] = text
            raw.pop(key, None)

    # 去掉标量元数据与长度为 1 的字符串数组；保留逐 Gaussian / 图例数组。
    clean: dict[str, np.ndarray] = {}
    n = count
    for key, arr in raw.items():
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if is_legend_key(key):
            clean[key] = arr
            continue
        if arr.ndim == 0:
            text = _string_value(arr)
            if text:
                metadata[key] = text
            else:
                warnings.append(f"dropped scalar array '{key}'")
            continue
        if arr.dtype.kind in "OUS":
            # 逐 Gaussian 的字符串数组（极少见）保留；否则当作元数据。
            if arr.ndim == 1 and arr.shape[0] >= max(n or 0, 2):
                clean[key] = arr
            else:
                text = _string_value(arr)
                if text:
                    metadata[key] = text
                else:
                    warnings.append(f"dropped string array '{key}'")
            continue
        if n is not None and arr.shape[0] != n:
            warnings.append(f"dropped array '{key}' with leading dim {arr.shape[0]} != {n}")
            continue
        clean[key] = arr

    if "xyz" not in clean:
        raise ExchangeError("external asset is missing 'position'/'xyz'")
    if clean["xyz"].ndim != 2 or clean["xyz"].shape[1] != 3:
        raise ExchangeError(f"'xyz' must be (N,3), got {clean['xyz'].shape}")
    return clean, metadata, warnings


def _parse_metadata_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    text = _string_value(value)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def find_region_sidecar(path: str | Path) -> Path | None:
    """按常见命名找区域 sidecar。"""
    p = Path(path)
    candidates = [
        p.with_suffix(REGION_SIDECAR_SUFFIX),
        p.with_name(p.stem + REGION_SIDECAR_SUFFIX),
        p.parent / "asset.gsblender.regions.json",
        p.parent / "regions.json",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


def _apply_region_annotations(asset: GaussianAsset, sidecar: Mapping[str, Any]) -> list[str]:
    """把 sidecar 的 ``regions.<name>.stable_ids`` 写成非 GT 的 region 数组。"""
    warnings: list[str] = []
    regions = sidecar.get("regions") or {}
    if not isinstance(regions, Mapping) or not regions:
        return warnings
    if asset.get("region_ids") is not None and asset.get("region_names") is not None:
        return ["asset already has region_ids/region_names; sidecar not applied"]
    n = asset.count
    ids = np.full(n, -1, dtype=np.int32)
    names: list[str] = []
    for index, (name, entry) in enumerate(regions.items()):
        if not isinstance(entry, Mapping):
            warnings.append(f"region '{name}' sidecar entry is not an object")
            continue
        stable = entry.get("stable_ids")
        if stable is None:
            stable = entry.get("indices")
        if stable is None:
            warnings.append(f"region '{name}' has no stable_ids")
            continue
        idx = np.asarray(stable, dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < n)]
        if idx.size == 0:
            warnings.append(f"region '{name}' has no valid indices")
            continue
        # 只填入尚未分配的点，避免重叠区域静默覆盖。
        free = ids[idx] < 0
        ids[idx[free]] = index
        names.append(str(name))
    if not names:
        return warnings
    asset.set_or_update("region_ids", ids)
    asset.set_or_update("region_names", np.asarray(names))
    return warnings


def load_external_asset(
    path: str | Path,
    *,
    sidecar: str | Path | None = None,
    metadata: AssetMetadata | None = None,
    apply_sidecar: bool = True,
) -> GaussianAsset:
    """加载 GSBlender 风格资产。

    ``metadata`` 为空时从 npz 内的 ``name/representation/metadata`` 推断；
    ``sidecar`` 为空时按 :data:`REGION_SIDECAR_SUFFIX` 自动查找。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"external asset not found: {p}")
    with np.load(p, allow_pickle=False) as data:
        raw = {key: np.array(data[key]) for key in data.files}
    meta_info = _parse_metadata_json(raw.get("metadata"))
    arrays, extra, warnings = normalize_external_arrays(raw)
    meta = metadata or AssetMetadata(
        asset_id=str(meta_info.get("asset_id") or extra.get("asset_id") or extra.get("name") or p.stem),
        representation=str(meta_info.get("representation") or extra.get("representation") or "3DGS"),
        renderer=str(meta_info.get("renderer") or "gsblender"),
        tags=list(meta_info.get("tags") or []),
        extra={**extra, **{k: v for k, v in meta_info.items() if k not in {"asset_id", "representation", "renderer", "tags"}}},
    )
    meta.path = str(p)
    meta.extra.setdefault("exchange_warnings", warnings)
    asset = GaussianAsset(arrays, meta)
    if apply_sidecar:
        sidecar_path = Path(sidecar) if sidecar else find_region_sidecar(p)
        if sidecar_path is not None:
            try:
                payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                meta.extra.setdefault("exchange_warnings", []).append(f"failed to read sidecar {sidecar_path}: {exc}")
            else:
                meta.extra["region_sidecar"] = str(sidecar_path)
                sidecar_warnings = _apply_region_annotations(asset, payload)
                if sidecar_warnings:
                    meta.extra.setdefault("exchange_warnings", []).extend(sidecar_warnings)
    return asset


def _region_sidecar_payload(asset: GaussianAsset) -> dict[str, Any] | None:
    ids = asset.get("region_ids")
    names = asset.get("region_names")
    if ids is None or names is None:
        return None
    ids = np.asarray(ids).reshape(-1)
    names = [str(n) for n in np.asarray(names).reshape(-1)]
    regions: dict[str, Any] = {}
    for index, name in enumerate(names):
        stable = np.flatnonzero(ids == index).tolist()
        regions[name] = {
            "kind": "material",
            "parent": None,
            "description": "exported by gsblender_benchmark.exchange",
            "tags": {},
            "material_target": {},
            "gaussian_count": len(stable),
            "stable_ids": stable,
        }
    return {
        "format": "gsblender/region-annotations/1",
        "object": asset.metadata.asset_id,
        "gaussian_count": asset.count,
        "regions": regions,
    }


def region_sidecar_payload(asset: GaussianAsset) -> dict[str, Any] | None:
    """公开的区域 sidecar 构建函数（测试与脚本复用）。"""
    return _region_sidecar_payload(asset)


def export_external_asset(
    asset: GaussianAsset,
    path: str | Path,
    *,
    sidecar: bool = True,
    include_gt: bool = False,
) -> dict[str, Any]:
    """把内部资产导出成 GSBlender 可读的 npz（``position`` + ``sh_dc/sh_rest``）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for key, value in asset.snapshot().items():
        if not include_gt and is_gt_key(key):
            continue
        if key == "xyz":
            arrays["position"] = value
        elif key == "sh":
            sh = np.asarray(value)
            if sh.ndim == 2:
                sh = _as_sh_block(sh)
            arrays["sh_dc"] = sh[:, :1, :]
            if sh.shape[1] > 1:
                arrays["sh_rest"] = sh[:, 1:, :]
        else:
            arrays[key] = value
    arrays["name"] = np.asarray(asset.metadata.asset_id)
    arrays["representation"] = np.asarray(asset.metadata.representation)
    arrays["metadata"] = np.asarray(json.dumps(asset.metadata.to_dict(), ensure_ascii=False))
    np.savez_compressed(p, **arrays)

    sidecar_path: Path | None = None
    if sidecar:
        payload = _region_sidecar_payload(asset)
        if payload is not None:
            sidecar_path = p.with_suffix(REGION_SIDECAR_SUFFIX)
            sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "path": str(p),
        "sidecar": str(sidecar_path) if sidecar_path else None,
        "gaussian_count": asset.count,
        "arrays": sorted(arrays),
    }


def merge_ground_truth(
    final: GaussianAsset,
    source: GaussianAsset,
    *,
    align: str = "xyz",
    atol: float = 1e-6,
) -> AlignmentReport:
    """把 ``source`` 的 GT 与区域标注按行合并进 ``final``。

    ``align='xyz'`` 时要求两侧 ``xyz`` 逐行一致；``align='index'`` 时只校验数量。
    失败抛 :class:`AssetAlignmentError`，调用方应把任务标成不可评，而不是继续评分。
    """
    if final.count != source.count:
        raise AssetAlignmentError(f"gaussian count mismatch: final={final.count}, source={source.count}")
    max_diff: float | None = None
    if align == "xyz":
        a = np.asarray(final.get("xyz"), dtype=np.float64)
        b = np.asarray(source.get("xyz"), dtype=np.float64)
        if a.shape != b.shape:
            raise AssetAlignmentError(f"xyz shape mismatch: final={a.shape}, source={b.shape}")
        max_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        if max_diff > atol:
            raise AssetAlignmentError(f"xyz rows are not aligned (max abs diff={max_diff:.6g} > {atol})")
    elif align != "index":
        raise ValueError(f"unknown alignment mode: {align!r}")

    copied: list[str] = []
    kept_final: list[str] = []
    warnings: list[str] = []
    for key in source.array_names:
        is_gt = is_gt_key(key)
        is_region = key in ("region_ids", "region_names")
        if not (is_gt or is_region):
            continue
        if is_region and final.get(key) is not None:
            kept_final.append(key)
            continue
        value = np.array(source.get(key), copy=True)
        if final.get(key) is not None:
            kept_final.append(key)
            continue
        final.set_or_update(key, value)
        copied.append(key)
    if "region_names_gt" in source.array_names and "region_ids_gt" not in source.array_names:
        warnings.append("source has region_names_gt but no region_ids_gt")
    return AlignmentReport(
        aligned=True,
        count_before=source.count,
        count_after=final.count,
        max_abs_xyz_diff=max_diff,
        copied=copied,
        kept_final=kept_final,
        warnings=warnings,
    )
