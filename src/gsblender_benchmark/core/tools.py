"""默认工具集：理解、选择、材质、几何、观察。

工具运行在 Benchmark 内部（CPU + numpy），因此不依赖 Blender/GPU 也能复现。
接入 GSBlender 时，只要把同名工具替换成调用 GSBlender Python SDK / MCP 的实现，
Agent 与 Evaluator 完全不用改。

工具函数签名统一为 ``handler(ctx: ToolContext, args: dict) -> Any | ToolResult``，
抛 ``ToolError`` 表示可被 Agent 感知并重试的普通失败。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .gaussian import LEGEND_ARRAYS, is_legend_key
from .session import EmptySelectionError, ToolContext, ToolError, ToolResult, ToolSpec

__all__ = [
    "TOOL_REGISTRY",
    "register_tool",
    "build_toolset",
    "all_tool_names",
    "default_tool_names",
    "READ_ONLY_TOOL_NAMES",
    "MUTATING_TOOL_NAMES",
    "DESTRUCTIVE_TOOL_NAMES",
    "LEGACY_ALIASES",
]


TOOL_REGISTRY: dict[str, ToolSpec] = {}

#: 只读工具，所有任务（包括 read_only 任务）都可使用。
READ_ONLY_TOOL_NAMES = (
    "describe_asset",
    "get_stats",
    "query_gaussians",
    "select_by_region_name",
    "select_by_bbox",
    "select_by_mask",
    "select_by_threshold",
    "select_connected",
    "get_material",
    "get_selection_info",
    "render_view",
    "list_views",
    "observe",
    "publish_deliverable",
)

#: 写工具，read_only 任务会被拒绝。
MUTATING_TOOL_NAMES = (
    "set_material",
    "set_material_by_region",
    "restore_material",
    "translate_gaussians",
    "rotate_gaussians",
    "scale_gaussians",
    "delete_gaussians",
    "duplicate_gaussians",
    "commit_edit",
    "rollback",
)

#: 不可撤销的写工具（删除类）：``mutating=True, reversible=False``。
DESTRUCTIVE_TOOL_NAMES = ("delete_gaussians",)

#: 旧名字兼容（开发清单里的示例名）。
LEGACY_ALIASES = {
    "select_by_region_id": "select_by_region_name",
    "render": "render_view",
}


def register_tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
    *,
    category: str = "general",
    mutating: bool = False,
    observed: bool = False,
    cost: float = 0.0,
    reversible: bool | None = None,
    stage: str | None = None,
) -> Callable[[Callable[[ToolContext, dict[str, Any]], Any]], Callable[[ToolContext, dict[str, Any]], Any]]:
    """登记一个内置工具。

    ``reversible`` 缺省时按 ``name`` 推断（见 :data:`DESTRUCTIVE_TOOL_NAMES`）；
    ``stage`` 缺省时由 :data:`~.stages.DEFAULT_STAGE_OF_TOOL` 提供。
    """
    if reversible is None:
        reversible = not (mutating and name in DESTRUCTIVE_TOOL_NAMES)

    def decorator(fn: Callable[[ToolContext, dict[str, Any]], Any]) -> Callable[[ToolContext, dict[str, Any]], Any]:
        TOOL_REGISTRY[name] = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=fn,
            category=category,
            mutating=mutating,
            observed=observed,
            cost=cost,
            requires_write=mutating,
            reversible=reversible,
            stage=stage,
        )
        return fn

    return decorator


def all_tool_names() -> list[str]:
    return sorted(list(TOOL_REGISTRY) + list(LEGACY_ALIASES))


def default_tool_names() -> list[str]:
    return sorted(TOOL_REGISTRY)


def build_toolset(names: list[str] | None = None, *, include_aliases: bool = True) -> dict[str, ToolSpec]:
    """按名字取出工具；名字不存在时报错，避免 Agent 静默失去能力。"""
    names = default_tool_names() if names is None else list(names)
    out: dict[str, ToolSpec] = {}
    for name in names:
        if name in TOOL_REGISTRY:
            out[name] = TOOL_REGISTRY[name]
        elif include_aliases and name in LEGACY_ALIASES:
            out[name] = TOOL_REGISTRY[LEGACY_ALIASES[name]]
        else:
            raise KeyError(f"unknown tool '{name}'")
    return out


# ---------------------------------------------------------------------------
# 只读：资产概览
# ---------------------------------------------------------------------------


@register_tool(
    "describe_asset",
    "Describe the loaded asset: representation, gaussian count, available attributes, scene metadata.",
    {"type": "object", "properties": {}},
    category="understanding",
)
def describe_asset(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    view = ctx.view
    meta = view.metadata
    attrs = {}
    for key in view.names():
        arr = view.get(key)
        if arr is None or not hasattr(arr, "shape"):
            continue
        stats: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        if arr.dtype.kind in "fiu":
            flat = np.asarray(arr, dtype=np.float64)
            stats.update({"min": float(np.min(flat)), "max": float(np.max(flat)), "mean": float(np.mean(flat))})
        attrs[key] = stats
    return {
        "asset_id": meta.asset_id,
        "representation": meta.representation,
        "num_gaussians": view.count,
        "attributes": attrs,
        "available_regions": _region_names(view),
        "scene": _public_metadata(meta.extra),
        "gaussian_count_level": _count_level(view.count),
    }


@register_tool(
    "get_stats",
    "Return statistics (count, bounds, mean opacity) of the whole asset or the current selection.",
    {
        "type": "object",
        "properties": {
            "scope": {
                "type": "string",
                "enum": ["asset", "selection"],
                "default": "asset",
                "description": "Which gaussians to measure; defaults to 'asset'.",
            }
        },
    },
    category="understanding",
)
def get_stats(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    scope = args.get("scope", "asset")
    if scope == "selection" and ctx.selection is None:
        raise ToolError("scope=selection but nothing is selected")
    xyz = ctx.view.get("xyz")
    if scope == "selection":
        xyz = xyz[ctx.selection]
    out = {
        "scope": scope,
        "count": int(xyz.shape[0]),
        "bounds_min": xyz.min(axis=0).tolist() if xyz.size else [0, 0, 0],
        "bounds_max": xyz.max(axis=0).tolist() if xyz.size else [0, 0, 0],
    }
    opacity = ctx.view.get("opacity")
    if opacity is not None:
        op = opacity if scope == "asset" else opacity[ctx.selection]  # type: ignore[index]
        out["opacity_mean"] = float(np.mean(op)) if len(op) else 0.0
    return out


@register_tool(
    "query_gaussians",
    "Count or sample gaussians whose attributes satisfy a query, e.g. {'opacity_gte': 0.5, 'y_le': 0.0}.",
    {
        "type": "object",
        "properties": {
            "conditions": {
                "type": "object",
                "description": "Attribute predicates, e.g. {'opacity_gte': 0.5, 'y_le': 0.0}.",
            },
            "count_only": {"type": "boolean", "default": False, "description": "Return only the count."},
        },
        "required": ["conditions"],
    },
    category="understanding",
)
def query_gaussians(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    conditions = args.get("conditions") or {}
    if not conditions:
        raise ToolError("conditions must not be empty")
    mask = _evaluate_conditions(ctx, conditions)
    indices = np.flatnonzero(mask)
    out: dict[str, Any] = {"count": int(indices.size), "fraction": float(indices.size) / max(ctx.asset.count, 1)}
    if args.get("count_only"):
        return out
    limit = int(args.get("limit", 32))
    out["indices"] = indices[:limit].tolist()
    out["truncated"] = bool(indices.size > limit)
    return out


# ---------------------------------------------------------------------------
# 选择
# ---------------------------------------------------------------------------


@register_tool(
    "select_by_region_name",
    "Select every gaussian whose semantic region label equals one of the given names.",
    {
        "type": "object",
        "properties": {
            "names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Region labels to select, e.g. ['handle'].",
            }
        },
        "required": ["names"],
    },
    category="selection",
)
def select_by_region_name(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    names = args.get("names") or []
    if not names:
        raise ToolError("names must not be empty")
    return _select(ctx, _region_mask_by_name(ctx, names), {"kind": "region_name", "names": list(names)})


@register_tool(
    "select_by_bbox",
    "Select all gaussians whose centers fall inside an axis-aligned box (world space).",
    {
        "type": "object",
        "properties": {
            "min": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Lower corner [x, y, z] in world space.",
            },
            "max": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Upper corner [x, y, z] in world space.",
            },
            "pad": {"type": "number", "default": 0.0, "description": "Grow the box by this much on every axis."},
        },
        "required": ["min", "max"],
    },
    category="selection",
)
def select_by_bbox(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    lo = np.asarray([float(v) for v in args["min"]])
    hi = np.asarray([float(v) for v in args["max"]])
    if lo.shape != (3,) or hi.shape != (3,):
        raise ToolError("min/max must have 3 components")
    pad = float(args.get("pad", 0.0))
    xyz = ctx.view.get("xyz")
    mask = np.all((xyz >= lo - pad) & (xyz <= hi + pad), axis=1)
    return _select(ctx, mask, {"kind": "bbox", "min": lo.tolist(), "max": hi.tolist(), "pad": pad})


@register_tool(
    "select_by_mask",
    "Select gaussians by an opacity threshold and/or a pluggable scorer (e.g. mask projection adapter).",
    {
        "type": "object",
        "properties": {
            "min_opacity": {"type": "number", "description": "Inclusive lower opacity bound."},
            "max_opacity": {"type": "number", "description": "Inclusive upper opacity bound."},
            "attribute": {"type": "string", "description": "Scalar attribute to threshold on."},
            "min_value": {"type": "number", "description": "Inclusive lower bound for 'attribute'."},
            "max_value": {"type": "number", "description": "Inclusive upper bound for 'attribute'."},
            "mask_path": {"type": "string", "description": "Path to a 2D mask projected through a camera."},
        },
        # 所有过滤器都是可选的，但一个都不给就什么也选不出来。
        "anyOf": [
            {"required": ["min_opacity"]},
            {"required": ["max_opacity"]},
            {"required": ["attribute"]},
            {"required": ["mask_path"]},
        ],
    },
    category="selection",
)
def select_by_mask(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    http = getattr(ctx.session, "mask_projector", None)
    if http is None:
        raise ToolError(
            "no 2D-mask projection backend is configured; install a GSBlender mask projector "
            "or use select_by_bbox / select_by_threshold"
        )
    mask = http(args)
    return _select(ctx, np.asarray(mask, dtype=bool), {"kind": "mask", **args})


@register_tool(
    "select_by_threshold",
    "Select gaussians whose scalar attribute (opacity/roughness/metallic/scale) lies in [min, max].",
    {
        "type": "object",
        "properties": {
            "attribute": {
                "type": "string",
                "description": "Scalar attribute name: opacity, roughness, metallic or scale.",
            },
            "min": {"type": "number", "description": "Inclusive lower bound."},
            "max": {"type": "number", "description": "Inclusive upper bound."},
        },
        "required": ["attribute"],
    },
    category="selection",
)
def select_by_threshold(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    values = _scalar_attribute(ctx, args["attribute"])
    lo = -(np.inf) if args.get("min") is None else float(args["min"])
    hi = np.inf if args.get("max") is None else float(args["max"])
    mask = (values >= lo) & (values <= hi)
    return _select(ctx, mask, {"kind": "threshold", "attribute": args["attribute"], "min": lo, "max": hi})


@register_tool(
    "select_connected",
    "Grow a selection from seed gaussians across a spatial kNN graph, optionally rejecting discontinuous normal jumps.",
    {
        "type": "object",
        "properties": {
            "seeds": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Gaussian indices to grow from (required).",
            },
            "k": {"type": "integer", "default": 8, "description": "kNN degree of the connectivity graph."},
            "radius": {"type": "number", "description": "Optional hard distance cutoff for edges."},
            "normal_tolerance_deg": {
                "type": "number",
                "description": "Reject edges whose normals differ by more than this angle.",
            },
        },
        "required": ["seeds"],
    },
    category="selection",
)
def select_connected(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    seeds = ctx.ensure_selection(args, key="seeds")
    from ..graph import knn_connectivity, region_grow

    xyz = ctx.view.get("xyz")
    k = int(args.get("k", 8))
    radius = args.get("radius")
    knn, dist = knn_connectivity(xyz, k=k, radius=radius)
    normals = ctx.view.get("normal")
    mask = region_grow(knn, seeds, ctx.asset.count, normals=normals, normal_tolerance_deg=args.get("normal_tolerance_deg"))
    return _select(ctx, mask, {"kind": "connected", "seeds": seeds.tolist(), "k": k, "radius": radius})


@register_tool(
    "get_selection_info",
    "Report the current selection: size, bounds, mean material values.",
    {"type": "object", "properties": {}},
    category="selection",
)
def get_selection_info(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    if ctx.selection is None:
        return {"selected": 0, "indices": []}
    idx = ctx.selection
    xyz = ctx.view.get("xyz")[idx]
    out: dict[str, Any] = {
        "selected": int(idx.size),
        "fraction": float(idx.size) / max(ctx.asset.count, 1),
        "bounds_min": xyz.min(axis=0).tolist() if idx.size else [0, 0, 0],
        "bounds_max": xyz.max(axis=0).tolist() if idx.size else [0, 0, 0],
        # 完整选择用于评测；预览只回传前若干个下标，避免超大数组塞进工具日志
        "indices": idx.tolist() if idx.size <= 4096 else idx[:4096].tolist(),
        "indices_truncated": bool(idx.size > 4096),
    }
    return out


# ---------------------------------------------------------------------------
# 材质
# ---------------------------------------------------------------------------


@register_tool(
    "set_material",
    "Set PBR parameters (albedo list[3], roughness, metallic) on the current selection or explicit indices.",
    {
        "type": "object",
        "properties": {
            "albedo": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Base color [r, g, b], each in [0, 1].",
            },
            "roughness": {"type": "number", "description": "Roughness in [0, 1]."},
            "metallic": {"type": "number", "description": "Metallic in [0, 1]."},
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "Explicit gaussian indices."},
            "use_current_selection": {"type": "boolean", "description": "Apply to the current selection."},
        },
        # 运行时要求「至少给一个材质字段」且靠 ensure_selection 取选区，
        # 两者合并进一条 anyOf（多条 anyOf 会互相覆盖）。
        "anyOf": [
            {"required": ["albedo", "indices"]},
            {"required": ["albedo", "use_current_selection"]},
            {"required": ["roughness", "indices"]},
            {"required": ["roughness", "use_current_selection"]},
            {"required": ["metallic", "indices"]},
            {"required": ["metallic", "use_current_selection"]},
        ],
    },
    category="material",
    mutating=True,
)
def set_material(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    idx = ctx.ensure_selection(args)
    if idx.size == 0:
        raise EmptySelectionError("empty selection")
    if not any(k in args for k in ("albedo", "roughness", "metallic")):
        raise ToolError("nothing to set: provide albedo, roughness and/or metallic")
    touched = {}
    asset = ctx.session.asset
    if "albedo" in args:
        albedo = np.asarray(args["albedo"], dtype=np.float32).reshape(-1)
        if albedo.size != 3:
            raise ToolError("albedo must have 3 components")
        if np.any(albedo < 0) or np.any(albedo > 1):
            raise ToolError("albedo values must be within [0, 1]")
        current = np.array(asset.get("albedo"), copy=True) if "albedo" in asset else np.ones((asset.count, 3), np.float32)
        current[idx] = albedo
        asset.set_or_update("albedo", current.astype(np.float32))
        touched["albedo"] = albedo.tolist()
    for key, upper in (("roughness", 1.0), ("metallic", 1.0)):
        if key in args:
            value = float(args[key])
            if value < 0 or value > upper:
                raise ToolError(f"{key} must be within [0, {upper}]")
            current = np.array(asset.get(key, np.zeros(asset.count, np.float32)), copy=True, dtype=np.float32)
            current = current.reshape(asset.count) if current.size == asset.count else current
            current[idx] = value
            asset.set_or_update(key, current.astype(np.float32))
            touched[key] = value
    version = asset.commit(reason="set_material", tool="set_material")
    return ToolResult(ok=True, data={"updated": int(idx.size), "material": touched}, version=version)


@register_tool(
    "set_material_by_region",
    "Apply PBR parameters to a semantic region by name (convenience wrapper over set_material).",
    {
        "type": "object",
        "properties": {
            "region": {"type": "string", "description": "Semantic region label, e.g. 'handle'."},
            "albedo": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Base color [r, g, b], each in [0, 1].",
            },
            "roughness": {"type": "number", "description": "Roughness in [0, 1]."},
            "metallic": {"type": "number", "description": "Metallic in [0, 1]."},
        },
        "required": ["region"],
        # 同 set_material：光给 region 不给材质字段是没有意义的调用。
        "anyOf": [{"required": ["albedo"]}, {"required": ["roughness"]}, {"required": ["metallic"]}],
    },
    category="material",
    mutating=True,
)
def set_material_by_region(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    mask = _region_mask_by_name(ctx, [args["region"]])
    if not mask.any():
        raise ToolError(f"region '{args['region']}' not found; available: {_region_names(ctx.view)}")
    ctx.set_selection(np.flatnonzero(mask))
    return set_material(ctx, {**{k: v for k, v in args.items() if k != "region"}, "use_current_selection": True})


@register_tool(
    "get_material",
    "Read mean PBR parameters of the current selection or the whole asset.",
    {
        "type": "object",
        "properties": {
            "scope": {
                "type": "string",
                "enum": ["asset", "selection"],
                "default": "selection",
                "description": "Which gaussians to read; defaults to 'selection' (unlike get_stats).",
            }
        },
    },
    category="material",
)
def get_material(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    scope = args.get("scope", "selection")
    if scope == "selection" and ctx.selection is None:
        raise ToolError("scope=selection but nothing is selected")
    sel = None if scope == "asset" else ctx.selection
    out: dict[str, Any] = {"scope": scope}
    for key in ("albedo", "roughness", "metallic"):
        arr = ctx.view.get(key, ctx.view.get("base_color") if key == "albedo" else None)
        if arr is None:
            continue
        vals = arr if sel is None else arr[sel]
        if vals.size:
            out[key] = np.mean(np.asarray(vals, dtype=np.float64), axis=0).tolist()
            if key == "albedo":
                out["albedo_rgb"] = out[key]
    return out


@register_tool(
    "restore_material",
    "Restore the material parameters of the selection (or whole asset) to an earlier asset version.",
    {
        "type": "object",
        "properties": {
            # 缺省是 0，而 0 几乎必然不是一个存在的快照版本；标成 required 才不会让模型漏传。
            "version": {"type": "integer", "description": "Source asset version to restore material from."},
            "scope": {
                "type": "string",
                "enum": ["asset", "selection"],
                "default": "asset",
                "description": "Which gaussians to restore; defaults to 'asset'.",
            },
            "indices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Explicit gaussian indices; only used when scope='selection'.",
            },
            "use_current_selection": {
                "type": "boolean",
                "description": "Restore the current selection; only used when scope='selection'.",
            },
        },
        "required": ["version"],
    },
    category="material",
    mutating=True,
)
def restore_material(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    asset = ctx.session.asset
    version = int(args.get("version", 0))
    snapshot = asset._snapshots.get(version)
    if snapshot is None:
        raise ToolError(f"no snapshot for version {version}")
    scope = args.get("scope", "asset")
    for key in ("albedo", "roughness", "metallic"):
        if key not in snapshot:
            continue
        target = np.array(snapshot[key], copy=True)
        current = np.array(asset.get(key), copy=True)
        if scope == "asset":
            asset.set_or_update(key, target)
        else:
            idx = ctx.ensure_selection(args)
            current[idx] = target[idx]
            asset.set_or_update(key, current)
    new_version = asset.commit(reason=f"restore_material(v{version})", tool="restore_material")
    return ToolResult(ok=True, data={"restored_from": version}, version=new_version)


# ---------------------------------------------------------------------------
# 几何
# ---------------------------------------------------------------------------


@register_tool(
    "translate_gaussians",
    "Translate selected gaussian centers (and 2DGS/3DGS normals are kept) by a 3-vector offset.",
    {
        "type": "object",
        "properties": {
            "offset": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Translation [dx, dy, dz] in world space.",
            },
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "Explicit gaussian indices."},
            "use_current_selection": {"type": "boolean", "description": "Move the current selection."},
        },
        "required": ["offset"],
        # 与 delete_gaussians 同一套选区规则：显式 indices 或当前选区，二者必居其一。
        "anyOf": [{"required": ["indices"]}, {"required": ["use_current_selection"]}],
    },
    category="geometry",
    mutating=True,
)
def translate_gaussians(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    idx = ctx.ensure_selection(args)
    offset = np.asarray(args["offset"], dtype=np.float32).reshape(-1)
    if offset.size != 3:
        raise ToolError("offset must have 3 components")
    xyz = np.array(ctx.session.asset.get("xyz"), copy=True)
    xyz[idx] += offset
    ctx.session.asset.set_or_update("xyz", xyz.astype(np.float32))
    version = ctx.session.asset.commit(reason="translate", tool="translate_gaussians")
    return ToolResult(ok=True, data={"moved": int(idx.size)}, version=version)


@register_tool(
    "rotate_gaussians",
    "Rotate selected gaussians around a pivot by a rotation-vector (Rodrigues) or quaternion.",
    {
        "type": "object",
        "properties": {
            "pivot": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Rotation pivot [x, y, z]; defaults to the origin.",
            },
            "rotation_vector": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Axis-angle vector (Rodrigues); its length is the angle in radians.",
            },
            "quaternion": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Rotation quaternion (w, x, y, z).",
            },
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "Explicit gaussian indices."},
            "use_current_selection": {"type": "boolean", "description": "Rotate the current selection."},
        },
        # 运行时是「rotation_vector / quaternion 二选一」，不写进 schema 就只能靠模型猜。
        # 选区来源混进同一条 anyOf；再加一条会整体覆盖掉这一条。与 delete_gaussians 规则一致：
        # 要么给 indices，要么沿用当前选区（API 调用场景需要显式置 true）。
        "anyOf": [
            {"required": ["rotation_vector", "indices"]},
            {"required": ["rotation_vector", "use_current_selection"]},
            {"required": ["quaternion", "indices"]},
            {"required": ["quaternion", "use_current_selection"]},
        ],
    },
    category="geometry",
    mutating=True,
)
def rotate_gaussians(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    idx = ctx.ensure_selection(args)
    if "rotation_vector" in args:
        rvec = np.asarray(args["rotation_vector"], dtype=np.float64).reshape(-1)
        if rvec.size != 3:
            raise ToolError("rotation_vector must have 3 components")
        theta = float(np.linalg.norm(rvec))
        if theta < 1e-12:
            rot = np.eye(3)
        else:
            axis = rvec / theta
            rot = _rodrigues(axis, theta)
    elif "quaternion" in args:
        quat = np.asarray(args["quaternion"], dtype=np.float64).reshape(-1)
        if quat.size != 4:
            raise ToolError("quaternion must have 4 components (w, x, y, z)")
        quat = quat / (np.linalg.norm(quat) + 1e-12)
        w, x, y, z = quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
    else:
        raise ToolError("provide rotation_vector or quaternion")
    pivot = np.asarray(args.get("pivot", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
    if pivot.size != 3:
        raise ToolError("pivot must have 3 components")
    asset = ctx.session.asset
    xyz = np.array(asset.get("xyz"), copy=True, dtype=np.float64)
    xyz[idx] = (xyz[idx] - pivot) @ rot.T + pivot
    asset.set_or_update("xyz", xyz.astype(np.float32))
    normal = asset.get("normal")
    if normal is not None:
        normals = np.array(normal, copy=True, dtype=np.float64)
        normals[idx] = normals[idx] @ rot.T
        asset.set_or_update("normal", normals.astype(np.float32))
    version = asset.commit(reason="rotate", tool="rotate_gaussians")
    return ToolResult(ok=True, data={"rotated": int(idx.size)}, version=version)


@register_tool(
    "scale_gaussians",
    "Scale selected gaussians (uniform or per-axis) about a pivot.",
    {
        "type": "object",
        "properties": {
            "factor": {"type": "number", "description": "Uniform scale factor (> 0)."},
            "factors": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Per-axis factors [sx, sy, sz] (> 0); overrides 'factor'.",
            },
            "pivot": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Scaling pivot [x, y, z]; defaults to the origin.",
            },
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "Explicit gaussian indices."},
            "use_current_selection": {"type": "boolean", "description": "Scale the current selection."},
        },
        "required": ["factor"],
        # 与 delete_gaussians 同一套选区规则：显式 indices 或当前选区，二者必居其一。
        "anyOf": [{"required": ["indices"]}, {"required": ["use_current_selection"]}],
    },
    category="geometry",
    mutating=True,
)
def scale_gaussians(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    idx = ctx.ensure_selection(args)
    factor = float(args.get("factor", 1.0))
    if factor <= 0:
        raise ToolError("factor must be positive")
    factors = np.full(3, factor)
    if "factors" in args:
        factors = np.asarray(args["factors"], dtype=np.float64).reshape(-1)
        if factors.size != 3 or np.any(factors <= 0):
            raise ToolError("factors must be 3 positive numbers")
    pivot = np.asarray(args.get("pivot", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
    asset = ctx.session.asset
    xyz = np.array(asset.get("xyz"), copy=True, dtype=np.float64)
    xyz[idx] = (xyz[idx] - pivot) * factors + pivot
    asset.set_or_update("xyz", xyz.astype(np.float32))
    scale = asset.get("scale")
    if scale is not None:
        scales = np.array(scale, copy=True, dtype=np.float64)
        dims = scales.shape[1]
        scales[idx] = scales[idx] * factors[:dims]
        asset.set_or_update("scale", scales.astype(np.float32))
    version = asset.commit(reason="scale", tool="scale_gaussians")
    return ToolResult(ok=True, data={"scaled": int(idx.size), "factors": factors.tolist()}, version=version)


@register_tool(
    "delete_gaussians",
    "Delete selected gaussians from the asset.",
    {
        "type": "object",
        "properties": {
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "Explicit gaussian indices."},
            "use_current_selection": {"type": "boolean", "description": "Delete the current selection."},
        },
        # 两种选区来源至少要给一个，否则调用必然失败。
        "anyOf": [{"required": ["indices"]}, {"required": ["use_current_selection"]}],
    },
    category="geometry",
    mutating=True,
)
def delete_gaussians(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    idx = ctx.ensure_selection(args)
    if idx.size == 0:
        raise EmptySelectionError("empty selection")
    if idx.size >= ctx.session.asset.count:
        raise ToolError("refusing to delete the whole asset")
    asset = ctx.session.asset
    keep = np.ones(asset.count, dtype=bool)
    keep[idx] = False
    for key in list(asset.array_names):
        if key in LEGEND_ARRAYS or is_legend_key(key):
            continue
        asset.set_or_update(key, np.asarray(asset.get(key))[keep])
    version = asset.commit(reason="delete", tool="delete_gaussians")
    ctx.set_selection(None)
    return ToolResult(ok=True, data={"deleted": int(idx.size), "remaining": asset.count}, version=version)


@register_tool(
    "duplicate_gaussians",
    "Duplicate selected gaussians with an offset appended to the asset.",
    {
        "type": "object",
        "properties": {
            "offset": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "Translation applied to the copies, [dx, dy, dz].",
            },
            "indices": {"type": "array", "items": {"type": "integer"}, "description": "Explicit gaussian indices."},
            "use_current_selection": {"type": "boolean", "description": "Duplicate the current selection."},
        },
        "required": ["offset"],
        # 与 delete_gaussians 同一套选区规则：显式 indices 或当前选区，二者必居其一。
        "anyOf": [{"required": ["indices"]}, {"required": ["use_current_selection"]}],
    },
    category="geometry",
    mutating=True,
)
def duplicate_gaussians(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    idx = ctx.ensure_selection(args)
    offset = np.asarray(args["offset"], dtype=np.float32).reshape(-1)
    if offset.size != 3:
        raise ToolError("offset must have 3 components")
    asset = ctx.session.asset
    for key in list(asset.array_names):
        if key in LEGEND_ARRAYS or is_legend_key(key):
            continue  # 图例数组（区域名等）与 Gaussian 数量无关
        arr = np.asarray(asset.get(key))
        clone = np.array(arr[idx], copy=True)
        if key == "xyz":
            clone = clone + offset
        asset.set_or_update(key, np.concatenate([arr, clone], axis=0))
    version = asset.commit(reason="duplicate", tool="duplicate_gaussians")
    return ToolResult(ok=True, data={"duplicated": int(idx.size), "count": asset.count}, version=version)


# ---------------------------------------------------------------------------
# 事务
# ---------------------------------------------------------------------------


@register_tool(
    "commit_edit",
    "Commit the current in-memory edits as a new asset version.",
    {"type": "object", "properties": {"reason": {"type": "string", "description": "Free-text commit reason."}}},
    category="transaction",
    mutating=True,
)
def commit_edit(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    version = ctx.session.asset.commit(reason=args.get("reason", "commit_edit"), tool="commit_edit")
    return ToolResult(ok=True, data={"version": version}, version=version)


@register_tool(
    "rollback",
    "Roll the asset back to a previously committed version.",
    {
        "type": "object",
        "properties": {
            "version": {"type": "integer", "description": "Target asset version; must be a committed version."}
        },
        "required": ["version"],
    },
    category="transaction",
    mutating=True,
)
def rollback(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    try:
        version = ctx.session.asset.rollback(int(args["version"]))
    except KeyError as exc:
        raise ToolError(str(exc)) from exc
    ctx.set_selection(None)
    return ToolResult(ok=True, data={"version": version}, version=version)


# ---------------------------------------------------------------------------
# 渲染 / 观察
# ---------------------------------------------------------------------------


@register_tool(
    "render_view",
    "Render the current asset from a camera (and optionally under a given lighting) and return the image. "
    "Pass save_as='<deliverable name>' to keep the render as a deliverable artifact.",
    {
        "type": "object",
        "properties": {
            "camera": {"type": "object", "description": "Camera spec, e.g. {'eye': [x,y,z], 'look_at': [x,y,z]}."},
            "lighting": {"type": "object", "description": "Lighting spec, e.g. {'type': 'hdri', 'intensity': 1.0}."},
            "render_settings": {"type": "object", "description": "Resolution / samples / background overrides."},
            "save_as": {
                "type": "string",
                "description": "Deliverable name; keeps this render as a deliverable artifact.",
            },
        },
        # camera 可省略：渲染器自己决定默认机位，空 camera 是合法输入。
    },
    category="observation",
    observed=True,
)
def render_view(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    obs = ctx.session.render(
        camera=args.get("camera") or {},
        lighting=args.get("lighting") or {},
        render_settings=args.get("render_settings") or {},
    )
    # 交付渲染（主视觉图 / 细节图 / 变体预览）：登记为会话产物，评测器按 name 找回图像。
    # 没有运行时目录时不落盘，避免 read_only 场景写文件。
    label = args.get("save_as")
    if label and obs.image is not None and getattr(ctx.session, "artifact_dir", None) is not None:
        artifact = ctx.session._save_artifact(f"deliverable_{str(label).replace('/', '_')}.npy", np.asarray(obs.image))
        artifact["kind"] = "deliverable"
        obs.artifact = artifact
    ctx.last_observation = obs
    # 图像通过 Observation.images 交给多模态 Agent；工具返回值里只放形状，
    # 避免把整张图塞进工具调用日志/轨迹。
    return {
        "observation_id": obs.observation_id,
        "state_version": obs.state_version,
        "camera": obs.camera,
        "lighting": obs.lighting,
        "rendered": obs.rendered,
        "artifact": obs.artifact,
        "image_shape": list(np.asarray(obs.image).shape) if obs.image is not None else None,
    }


@register_tool(
    "observe",
    "Alias of render_view that also returns the observed image payload.",
    {
        "type": "object",
        "properties": {
            "camera": {"type": "object", "description": "Camera spec; defaults to the renderer's preset."},
            "lighting": {"type": "object", "description": "Lighting spec; defaults to the renderer's preset."},
        },
    },
    category="observation",
    observed=True,
)
def observe(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    return render_view(ctx, args)


@register_tool(
    "list_views",
    "List the standard evaluation views available for this asset (camera presets, lighting presets).",
    {"type": "object", "properties": {}},
    category="observation",
)
def list_views(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    meta = ctx.view.metadata.extra
    return {
        "views": list(meta.get("views") or []),
        "lighting_presets": list(meta.get("lighting_presets") or []),
        "has_renderer": ctx.session.renderer is not None,
    }


@register_tool(
    "publish_deliverable",
    "Publish one deliverable (name + optional content). Call once per required deliverable; "
    "this is how deliverables reach the evaluator, instead of stuffing them into the final answer.",
    {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Deliverable name exactly as declared by the task."},
            "content": {"description": "Deliverable payload: object, array, or JSON string."},
            "kind": {"type": "string", "description": "Optional hint, e.g. 'report', 'export', 'image'."},
        },
        "required": ["name"],
    },
    category="delivery",
)
def publish_deliverable(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    from .deliverables import publish_deliverable as _publish

    try:
        return _publish(ctx.session.deliverables, args, step=ctx.session.stats.tool_calls + 1)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------


def _region_names(view) -> list[str]:
    names = view.get("region_names")
    if names is None:
        return []
    return [str(n) for n in np.asarray(names).reshape(-1)]


def _public_metadata(extra: dict[str, Any]) -> dict[str, Any]:
    public = {}
    for key, value in extra.items():
        if key.endswith("_gt") or key in {"ground_truth", "gt"}:
            continue
        public[key] = value
    return public


def _count_level(n: int) -> str:
    if n < 10_000:
        return "small"
    if n < 100_000:
        return "medium"
    return "large"


def _region_mask_by_name(ctx: ToolContext, names: list[str]) -> np.ndarray:
    ids = ctx.view.get("region_ids")
    labels = _region_names(ctx.view)
    if ids is None or not labels:
        raise ToolError("this asset exposes no semantic region labels; use spatial selection instead")
    wanted = {name.strip().lower() for name in names}
    matching = [i for i, label in enumerate(labels) if label.lower() in wanted]
    if not matching:
        raise ToolError(f"none of {names} match available regions {labels}")
    return np.isin(ids, matching)


def _scalar_attribute(ctx: ToolContext, name: str) -> np.ndarray:
    n = ctx.asset.count
    if name in ("scale", "scales"):
        scale = ctx.view.get("scale")
        if scale is None:
            raise ToolError("asset has no 'scale' attribute")
        return np.asarray(scale).reshape(n, -1).max(axis=1)
    arr = ctx.view.get(name)
    if arr is None:
        raise ToolError(f"unknown attribute '{name}'")
    arr = np.asarray(arr)
    return arr.reshape(n, -1)[:, 0] if arr.ndim > 1 else arr


def _evaluate_conditions(ctx: ToolContext, conditions: dict[str, Any]) -> np.ndarray:
    n = ctx.asset.count
    mask = np.ones(n, dtype=bool)
    for key, bound in conditions.items():
        attr, _, op = key.partition("_")
        if key in ("material", "albedo"):
            attr = key
            op = ""
        values = _scalar_attribute(ctx, attr)
        if op in ("gte", "ge"):
            mask &= values >= float(bound)
        elif op in ("lte", "le"):
            mask &= values <= float(bound)
        elif op in ("gt",):
            mask &= values > float(bound)
        elif op in ("lt",):
            mask &= values < float(bound)
        else:
            mask &= np.isclose(values, float(bound), atol=1e-6)
    return mask


#: 工具返回值里最多回传多少个下标（会话内部保留完整选择；这只是给 Agent 看的摘要）。
MAX_INDEX_PREVIEW = 64


def _select(ctx: ToolContext, mask: np.ndarray, detail: dict[str, Any]) -> dict[str, Any]:
    indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    ctx.set_selection(indices)
    return {
        "selected": int(indices.size),
        "fraction": float(indices.size) / max(ctx.asset.count, 1),
        "indices": indices[:MAX_INDEX_PREVIEW].tolist(),
        "indices_truncated": bool(indices.size > MAX_INDEX_PREVIEW),
        "detail": detail,
    }


def _rodrigues(axis: np.ndarray, theta: float) -> np.ndarray:
    x, y, z = axis / (np.linalg.norm(axis) + 1e-12)
    c, s = np.cos(theta), np.sin(theta)
    C = 1 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ]
    )
