"""生产任务用的合成资产工厂（无需下载数据集即可跑通全部 21 个生产任务）。

每个资产对应一个任务矩阵编号（``spec_id``），并带有完整 GT：
组件标签、层级/装配连接、Pivot、材料区域、PBR 参数、扫描伪影标记、可见性。

隐藏故障（任务清单 §十一）通过 :func:`apply_variant` 注入：

============  ==========================================================
clean         原始资产
noisy         扫描噪声 + 离群飞点 + 边缘重影
incomplete    局部缺失 / 遮挡
ambiguous     相邻组件间隙缩小（粘连），材料边界模糊
corrupted     错误初始分割、错误 Pivot、错误材料参数
adversarial   细长结构 + 透明零件 + 近似材质，专门诱导误删与误判
============  ==========================================================
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.gaussian import AssetMetadata, GaussianAsset

__all__ = [
    "SPECS",
    "ASSET_SPECS",
    "build_asset",
    "build_variant",
    "make_drill",
    "make_chair",
    "make_assembly",
    "make_scanned_desk_lamp",
    "make_partial_cup",
    "make_dense_mug",
    "make_coffee_machine",
    "make_headphones",
    "make_kettle",
    "make_brand_series",
    "make_product",
    "make_multi_scene_product",
    "make_handoff_product",
    "make_gesture_speaker",
    "make_reference_headphones",
    "make_versioned_lamp",
    "apply_variant",
    "POINT_ARRAYS",
    "framing_views",
    "view_by_name",
]

#: 逐 Gaussian 的数组（其余数组如 material_region_ids_gt / *_names 是图例级标签，长度与点数无关）。
POINT_ARRAYS = (
    "xyz", "normal", "scale", "rotation", "opacity", "sh", "albedo", "roughness", "metallic",
    "albedo_gt", "roughness_gt", "metallic_gt", "normal_gt", "visible_gt", "preserve_gt", "artifact_gt",
    "component_ids_gt", "region_ids", "object_ids_gt", "broken_normals_gt",
    # material_region_ids_gt 与点数一一对应，但它的语义是「材料标签」而不是「点的属性」：
    # 退化和变体不应该像复制点那样复制它，所以不放进逐点列表（由各变体自行处理）；
    # anomaly_causes_gt 是字符串数组，也不参与数值拼接。
)

#: 材质预设：生产资产用到的材料库（albedo / roughness / metallic）。
MATERIALS: dict[str, dict[str, Any]] = {
    "shell": {"albedo": [0.92, 0.36, 0.10], "roughness": 0.42, "metallic": 0.0},
    "shell_white": {"albedo": [0.90, 0.90, 0.88], "roughness": 0.38, "metallic": 0.0},
    "black_plastic": {"albedo": [0.06, 0.06, 0.07], "roughness": 0.55, "metallic": 0.0},
    "chrome": {"albedo": [0.86, 0.87, 0.90], "roughness": 0.12, "metallic": 1.0},
    "steel": {"albedo": [0.66, 0.67, 0.70], "roughness": 0.30, "metallic": 1.0},
    "brushed_steel": {"albedo": [0.70, 0.71, 0.72], "roughness": 0.45, "metallic": 1.0},
    "rubber": {"albedo": [0.05, 0.05, 0.06], "roughness": 0.92, "metallic": 0.0},
    "wood": {"albedo": [0.40, 0.24, 0.12], "roughness": 0.68, "metallic": 0.0},
    "wood_dark": {"albedo": [0.22, 0.13, 0.07], "roughness": 0.62, "metallic": 0.0},
    "fabric": {"albedo": [0.30, 0.34, 0.42], "roughness": 0.85, "metallic": 0.0},
    "leather": {"albedo": [0.10, 0.09, 0.09], "roughness": 0.72, "metallic": 0.0},
    "ceramic": {"albedo": [0.88, 0.86, 0.82], "roughness": 0.35, "metallic": 0.0},
    "glass": {"albedo": [0.80, 0.86, 0.90], "roughness": 0.05, "metallic": 0.0},
    "satin_gold": {"albedo": [0.85, 0.68, 0.30], "roughness": 0.30, "metallic": 1.0},
    "paint_red": {"albedo": [0.70, 0.06, 0.06], "roughness": 0.40, "metallic": 0.0},
}

#: 组件内多材料区域的名字（``组件.角色``），材料 ≠ 组件。
MATERIAL_NAMES: dict[str, tuple[str, str]] = {
    "grip": ("grip", "rubber"),
    "housing": ("panel", "bezel"),
    "shade": ("shell", "diffuser"),
}


@dataclass(frozen=True)
class Component:
    """一个生产组件：几何 + 语义信息。"""

    name: str
    kind: str  # sphere / box / cylinder / torus / rod
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    material: str = "black_plastic"
    count: int = 600
    parent: str | None = None
    pivot_rule: str = "center"  # center / bottom / face_min / face_max
    motion: str = "fixed"  # fixed / rotate_z / slide_x / slide_z / trigger
    connections: tuple[str, ...] = ()  # (target, type)
    transparent: bool = False
    slender: bool = False
    material_first: str | None = None  # 第一个材料区域的名字（与其他组件共享时保持一致）
    material_split: float | None = None  # 该组件内第二个材料的起始比例（0~1，沿最长轴）
    material_second: str = "chrome"
    material_axis: int = 1
    #: 单材料组件的材料区域名；默认等于组件名。指向别的材料时说明「材料 ≠ 组件」。
    material_region: str | None = None


# ---------------------------------------------------------------------------
# 几何采样
# ---------------------------------------------------------------------------


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _sphere(n: int, center: np.ndarray, radii: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    unit = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    normals = unit / np.maximum(np.linalg.norm(unit / radii, axis=1, keepdims=True), 1e-9)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return unit * radii + center, normals


def _box_shell(n: int, center: np.ndarray, size: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """盒子表面采样（按面积加权），法线朝外。"""
    half = size / 2.0
    areas = np.array([size[1] * size[2], size[1] * size[2], size[0] * size[2], size[0] * size[2], size[0] * size[1], size[0] * size[1]])
    counts = np.floor(areas / areas.sum() * n).astype(int)
    counts[-1] += n - counts.sum()
    points = []
    normals = []
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float64)
    corners = corners * half + center
    faces = [(0, 3, 7, 4), (1, 2, 6, 5), (0, 1, 5, 4), (3, 2, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7)]
    face_normals = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]], dtype=np.float64)
    for (c, side), normal in zip(zip(counts, faces), face_normals):
        if c <= 0:
            continue
        uv = rng.random((c, 2))
        a, b = corners[side[0]], corners[side[1]]
        d = corners[side[3]]
        pts = a + (b - a) * uv[:, :1] + (d - a) * uv[:, 1:]
        points.append(pts)
        normals.append(np.tile(normal, (c, 1)))
    return np.concatenate(points), np.concatenate(normals)


def _cylinder_shell(n: int, center: np.ndarray, radius: float, height: float, rng: np.random.Generator, axis: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """圆柱侧面采样。"""
    theta = rng.random(n) * 2 * np.pi
    z = rng.random(n) * height - height / 2
    radial = np.stack([np.cos(theta), np.sin(theta), np.zeros(n)], axis=1) * radius
    normals = np.stack([np.cos(theta), np.sin(theta), np.zeros(n)], axis=1)
    local = radial.copy()
    local[:, 2] = z
    if axis != 2:
        local = _reorient(local, axis)
        normals = _reorient(normals, axis)
    return local + center, normals


def _torus_shell(n: int, center: np.ndarray, major: float, minor: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    u = rng.random(n) * 2 * np.pi
    v = rng.random(n) * 2 * np.pi
    x = (major + minor * np.cos(v)) * np.cos(u)
    y = (major + minor * np.cos(v)) * np.sin(u)
    z = minor * np.sin(v)
    normals = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], axis=1)
    return np.stack([x, y, z], axis=1) + center, normals


def _rod(n: int, center: np.ndarray, length: float, radius: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return _cylinder_shell(n, center, radius, length, rng)


def _reorient(points: np.ndarray, axis: int) -> np.ndarray:
    if axis == 0:
        return points[:, [2, 1, 0]]
    if axis == 1:
        return points[:, [0, 2, 1]]
    return points


def _sample(component: Component, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # _sample 的返回值会被上游拼接；某条路径若返回视图（如广播结果），后续 np.concatenate
    # 可能出现非常规形状。这里强制返回独立、连续的数组，保证下游长度判断可靠。
    center = np.asarray(component.center, dtype=np.float64)
    size = np.asarray(component.size, dtype=np.float64)
    n = component.count
    if component.kind == "sphere":
        points, normals = _sphere(n, center, size, rng)
        return np.array(points, dtype=np.float64, copy=True, order="C"), np.array(normals, dtype=np.float64, copy=True, order="C")
    if component.kind == "box":
        return _box_shell(n, center, size, rng)
    if component.kind == "cylinder":
        return _cylinder_shell(n, center, size[0], size[1], rng)
    if component.kind == "cylinder_x":
        return _cylinder_shell(n, center, size[0], size[1], rng, axis=0)
    if component.kind == "cylinder_y":
        return _cylinder_shell(n, center, size[0], size[1], rng, axis=1)
    if component.kind == "torus":
        return _torus_shell(n, center, size[0], size[1], rng)
    if component.kind == "rod":
        return _rod(n, center, size[0], size[1], rng)
    raise ValueError(f"unknown component kind '{component.kind}'")


def _pivot(component: Component, points: np.ndarray) -> np.ndarray:
    """Pivot：旋转件取几何中心，门/盖取铰链（面中心），滑动件取底面中心。"""
    center = np.asarray(component.center, dtype=np.float64)
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    if component.pivot_rule == "center":
        return center
    if component.pivot_rule == "bottom":
        return np.array([center[0], center[1], lo[2]])
    if component.pivot_rule == "top":
        return np.array([center[0], center[1], hi[2]])
    if component.pivot_rule == "face_min":
        return np.array([lo[0], center[1], center[2]])
    if component.pivot_rule == "face_max":
        return np.array([hi[0], center[1], center[2]])
    return center


# ---------------------------------------------------------------------------
# 产品生成
# ---------------------------------------------------------------------------


def framing_views(xyz: np.ndarray, *, focal: float = 1.2) -> list[dict[str, Any]]:
    """按资产包围盒自动取景的标准视角（front / side / top / three_quarter）。

    渲染器把 ``u = (x·right) / (depth * focal)`` 映射到 [-1, 1]，
    因此相机距离约等于 ``半径 / focal``；多留一点余量用于宽高比。
    """
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    center = (points.max(axis=0) + points.min(axis=0)) / 2.0
    radius = float(np.max(np.linalg.norm(points - center, axis=1)))
    distance = radius / focal * 1.25

    def view(name: str, direction: np.ndarray) -> dict[str, Any]:
        direction = direction / (np.linalg.norm(direction) + 1e-12)
        return {
            "name": name,
            "position": (center + direction * distance).round(4).tolist(),
            "target": center.round(4).tolist(),
            "focal": focal,
        }

    return [
        view("front", np.array([0.0, -1.0, 0.25])),
        view("side", np.array([1.0, 0.0, 0.25])),
        view("top", np.array([0.0, -0.15, 1.0])),
        view("three_quarter", np.array([0.8, -0.9, 0.45])),
    ]


def view_by_name(asset: GaussianAsset, name: str) -> dict[str, Any]:
    """取资产元数据里的标准视角；不存在时退回 front。"""
    views = {str(v.get("name")): dict(v) for v in (asset.metadata.extra.get("views") or [])}
    return views.get(name) or views.get("front") or {}


def _build(
    spec_id: str,
    asset_id: str,
    components: list[Component],
    *,
    seed: int,
    representation: str = "3DGS",
    tags: list[str] | None = None,
    extra: dict[str, Any] | None = None,
    missing_components: tuple[str, ...] = (),
) -> GaussianAsset:
    rng = _rng(seed)
    parts = []
    # 多材料区域的切分阈值按整体包围盒计算，否则每个组件各自 min/max 会得到对半切分，
    # 两侧采样密度不一致时两份材料会被「平均」成同一种颜色。
    def _extent(component: Component) -> tuple[np.ndarray, np.ndarray]:
        center = np.asarray(component.center, dtype=np.float64)
        size = np.asarray(component.size, dtype=np.float64)
        # rod 的参数是 (长度, 半径)，按 Z 轴延展；圆柱/球体用前三个分量
        half = np.array([size[0], size[0], size[1]]) / 2.0 if component.kind == "rod" else (
            size if size.size >= 3 else np.array([size[0], size[0], size[1]])
        ) / 2.0
        return center - half, center + half

    extents = [_extent(c) for c in components if c.material_split is not None] or [_extent(c) for c in components]
    overall_lo = np.min([lo for lo, _ in extents], axis=0)
    overall_hi = np.max([hi for _, hi in extents], axis=0)
    for index, component in enumerate(components):
        if component.name in missing_components:
            continue
        points, normals = _sample(component, rng)
        n = points.shape[0]
        points = points + rng.normal(0, 0.0015, size=points.shape)
        material = MATERIALS[component.material]
        part = {
            "xyz": points.astype(np.float32),
            "normal": normals.astype(np.float32),
            "scale": np.abs(rng.normal(0.018, 0.004, size=(n, 3))).astype(np.float32),
            "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
            "opacity": np.clip(rng.normal(0.95 if not component.transparent else 0.35, 0.03, size=n), 0.0, 1.0).astype(np.float32),
            "sh": np.zeros((n, 1, 3), dtype=np.float32),
            "albedo": np.tile(np.asarray(material["albedo"], dtype=np.float32), (n, 1)),
            "roughness": np.full(n, material["roughness"], dtype=np.float32),
            "metallic": np.full(n, material["metallic"], dtype=np.float32),
            "component_ids_gt": np.full(n, index, dtype=np.int32),
            "region_ids": np.full(n, index, dtype=np.int32),
        }
        # 组件内部的多材料区域：沿指定轴按阈值切分
        if component.material_split is not None:
            axis_values = points[:, component.material_axis]
            low, high = overall_lo[component.material_axis], overall_hi[component.material_axis]
            cutoff = low + (high - low) * component.material_split
            second = MATERIALS[component.material_second]
            second_mask = axis_values >= cutoff
            part["albedo"] = part["albedo"].copy()
            part["roughness"] = part["roughness"].copy()
            part["metallic"] = part["metallic"].copy()
            part["albedo"][second_mask] = np.asarray(second["albedo"], dtype=np.float32)
            part["roughness"][second_mask] = second["roughness"]
            part["metallic"][second_mask] = second["metallic"]
            part["material_split_gt"] = second_mask.astype(bool)
        else:
            part["material_split_gt"] = np.zeros(n, dtype=bool)
        parts.append(part)

    arrays: dict[str, np.ndarray] = {key: np.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}
    # 每个 part 的组件下标（parts 的顺序即生成顺序，与 material_split_gt 一一对应）。
    part_index = np.concatenate([np.full(part["xyz"].shape[0], k, dtype=np.int64) for k, part in enumerate(parts)])
    split_gt = arrays.pop("material_split_gt")
    arrays["region_names"] = np.asarray([c.name for c in components])
    n = arrays["xyz"].shape[0]
    arrays["object_ids_gt"] = np.zeros(n, dtype=np.int32)
    arrays["region_names_gt"] = np.asarray([c.name for c in components])
    # 材料区域：组件内多材料时分开编号
    material_ids = np.zeros(n, dtype=np.int32)
    material_labels: list[str] = []
    for index, component in enumerate(components):
        if component.name in missing_components:
            continue
        mask = part_index == index
        if not mask.any():
            continue
        if component.material_split is not None and component.material_first is not None:
            split = split_gt[mask]
            first_id = material_labels.index(component.material_first) if component.material_first in material_labels else len(material_labels)
            if first_id == len(material_labels):
                material_labels.append(component.material_first)
            second_id = material_labels.index(component.material_second) if component.material_second in material_labels else len(material_labels)
            if second_id == len(material_labels):
                material_labels.append(component.material_second)
            material_ids[mask] = np.where(split, second_id, first_id)
        else:
            region_name = component.material_region or component.name
            if region_name in material_labels:
                # 同一材料跨越多个组件：共用同一个材料区域
                material_ids[mask] = material_labels.index(region_name)
            else:
                material_ids[mask] = len(material_labels)
                material_labels.append(region_name)
    arrays["material_region_ids_gt"] = material_ids
    arrays["material_region_names_gt"] = np.asarray(material_labels)
    for key in ("albedo", "roughness", "metallic", "normal"):
        arrays[f"{key}_gt"] = arrays[key].copy()
    arrays["visible_gt"] = np.ones(n, dtype=bool)
    # 真实但容易被误判为伪影的结构（细长件 / 透明件）：修复任务不得删除
    preserve = np.zeros(n, dtype=bool)
    for index, component in enumerate(components):
        if component.name in missing_components:
            continue
        preserve[arrays["component_ids_gt"] == index] = bool(component.slender or component.transparent)
    arrays["preserve_gt"] = preserve
    arrays["artifact_gt"] = np.zeros(n, dtype=bool)

    pivots = {}
    for index, component in enumerate(components):
        if component.name in missing_components:
            continue
        mask = arrays["component_ids_gt"] == index
        if mask.any():
            pivots[component.name] = _pivot(component, np.asarray(arrays["xyz"])[mask]).tolist()

    hierarchy = [(c.parent, c.name) for c in components if c.parent and c.name not in missing_components]
    connections = []
    for component in components:
        if component.name in missing_components:
            continue
        for target in component.connections:
            name, _, kind = target.partition(":")
            if name not in missing_components:
                connections.append({"source": component.name, "target": name, "type": kind or "contact"})

    metadata = AssetMetadata(
        asset_id=asset_id,
        representation=representation,
        renderer="numpy",
        tags=list(tags or []),
        extra={
            "spec_id": spec_id,
            "views": framing_views(arrays["xyz"]),
            "lighting_presets": [
                {"name": "studio", "ambient": 0.2, "lights": [{"type": "directional", "direction": [0.3, 0.4, -1.0], "intensity": 1.2}]},
                {"name": "showroom", "ambient": 0.12, "environment": [1.0, 0.95, 0.88], "lights": [{"type": "point", "position": [2.0, -2.0, 2.5], "intensity": 1.6}]},
                {"name": "hdri_overcast", "ambient": 0.55, "environment": [0.8, 0.85, 0.9], "hdri": "overcast", "lights": []},
            ],
            "components": [
                {
                    "name": component.name,
                    "parent": component.parent,
                    "pivot": pivots.get(component.name),
                    "motion": component.motion,
                    "transparent": component.transparent,
                    "slender": component.slender,
                }
                for component in components
                if component.name not in missing_components
            ],
            "gt_graph": {"hierarchy": hierarchy, "connections": connections, "pivots": pivots},
            "unobservable": ["hidden_internal_fasteners", "internal_threads", "internal_cavities"],
            **(extra or {}),
        },
    )
    return GaussianAsset(arrays, metadata)


def make_drill(*, seed: int = 101, asset_id: str = "prod_drill") -> GaussianAsset:
    """P01 电钻：外壳 / 电池 / 扳机 / 夹头 / 握把 / 螺丝 ×2 / 按钮 / 装饰环。"""
    components = [
        Component("shell", "box", (0.0, 0.0, 0.0), (1.0, 0.42, 0.36), "shell", 2600,
                  connections=("grip:thread", "battery:slide", "chuck:rotate", "ring:contact", "button:snap", "screw_a:thread", "screw_b:thread")),
        Component("grip", "box", (-0.18, 0.0, -0.42), (0.30, 0.34, 0.62), "shell", 1500, parent="shell", pivot_rule="top",
                  material_split=0.7, material_second="rubber", material_axis=2, material_first="shell",
                  connections=("battery:slide", "trigger:pivot")),
        Component("battery", "box", (-0.18, 0.0, -0.82), (0.42, 0.36, 0.22), "black_plastic", 900, parent="grip", pivot_rule="bottom", motion="slide_z"),
        Component("trigger", "box", (-0.06, 0.0, -0.24), (0.10, 0.16, 0.20), "black_plastic", 360, parent="grip", pivot_rule="top", motion="trigger"),
        Component("chuck", "cylinder_x", (0.62, 0.0, 0.0), (0.13, 0.26), "steel", 800, parent="shell", motion="rotate_z"),
        Component("ring", "torus", (0.50, 0.0, 0.0), (0.17, 0.03), "chrome", 400, parent="shell", connections=("chuck:contact",)),
        Component("button", "box", (0.12, 0.0, 0.20), (0.06, 0.10, 0.04), "black_plastic", 160, parent="shell"),
        Component("screw_a", "cylinder_x", (-0.40, 0.12, 0.08), (0.02, 0.06), "steel", 120, parent="shell", slender=True),
        Component("screw_b", "cylinder_x", (-0.40, -0.12, 0.08), (0.02, 0.06), "steel", 120, parent="shell", slender=True),
    ]
    return _build("P01", asset_id, components, seed=seed, tags=["production", "structure", "drill"], extra={"product": "cordless_drill"})


def make_chair(*, seed: int = 102, asset_id: str = "prod_chair", merge_legs: bool = False) -> GaussianAsset:
    """P02 椅子：8 个初始区域（可 corrupted 变体合并成 6 个）。"""
    legs = [
        Component("leg_fl", "cylinder", (-0.35, -0.35, -0.30), (0.035, 0.60), "wood", 320, parent="seat", pivot_rule="top"),
        Component("leg_fr", "cylinder", (0.35, -0.35, -0.30), (0.035, 0.60), "wood", 320, parent="seat", pivot_rule="top"),
        Component("leg_bl", "cylinder", (-0.35, 0.35, -0.30), (0.035, 0.60), "wood", 320, parent="seat", pivot_rule="top"),
        Component("leg_br", "cylinder", (0.35, 0.35, -0.30), (0.035, 0.60), "wood", 320, parent="seat", pivot_rule="top"),
    ]
    components = [
        Component("seat", "box", (0.0, 0.0, 0.03), (0.85, 0.85, 0.06), "wood", 1400),
        Component("back", "box", (0.0, 0.40, 0.45), (0.80, 0.06, 0.75), "wood", 1600, parent="seat", pivot_rule="face_min", motion="rotate_y"),
        Component("arm_l", "box", (-0.44, 0.0, 0.22), (0.05, 0.60, 0.05), "wood", 380, parent="back", pivot_rule="face_max"),
        Component("arm_r", "box", (0.44, 0.0, 0.22), (0.05, 0.60, 0.05), "wood", 380, parent="back", pivot_rule="face_max"),
        *legs,
    ]
    if merge_legs:
        components = [c for c in components if c.name not in ("leg_fr", "leg_bl", "leg_br")]
    return _build("P02", asset_id, components, seed=seed, tags=["production", "structure", "editable_chair"], extra={"product": "chair"})


def make_assembly(*, seed: int = 103, asset_id: str = "prod_pump") -> GaussianAsset:
    """P03 机械装配：壳体 / 端盖 / 螺栓 / 密封圈，用于爆炸图与拆解顺序。"""
    components = [
        Component("housing", "box", (0.0, 0.0, 0.0), (0.7, 0.7, 0.5), "steel", 2600),
        Component("cover", "box", (0.0, 0.0, 0.30), (0.72, 0.72, 0.10), "shell_white", 1100, parent="housing", pivot_rule="center", motion="slide_z",
                  connections=("housing:screw",)),
        Component("bolt_a", "cylinder", (-0.28, -0.28, 0.30), (0.04, 0.34), "chrome", 260, parent="housing", pivot_rule="bottom", slender=True,
                  connections=("cover:thread", "housing:thread")),
        Component("bolt_b", "cylinder", (0.28, -0.28, 0.30), (0.04, 0.34), "chrome", 260, parent="housing", pivot_rule="bottom", slender=True,
                  connections=("cover:thread", "housing:thread")),
        Component("bolt_c", "cylinder", (-0.28, 0.28, 0.30), (0.04, 0.34), "chrome", 260, parent="housing", pivot_rule="bottom", slender=True,
                  connections=("cover:thread", "housing:thread")),
        Component("bolt_d", "cylinder", (0.28, 0.28, 0.30), (0.04, 0.34), "chrome", 260, parent="housing", pivot_rule="bottom", slender=True,
                  connections=("cover:thread", "housing:thread")),
        Component("seal", "torus", (0.0, 0.0, 0.24), (0.30, 0.02), "rubber", 380, parent="housing", pivot_rule="center", slender=True,
                  connections=("housing:press_fit", "cover:press_fit")),
    ]
    return _build("P03", asset_id, components, seed=seed, tags=["production", "structure", "assembly"], extra={"product": "pump"})


def make_scanned_desk_lamp(*, seed: int = 104, asset_id: str = "prod_lamp_scan") -> GaussianAsset:
    """P04/G01 扫描台灯：底座 / 立柱 / 灯臂 / 灯罩 / 发光面 / 开关 / 细天线（易被误删）。

    退化过程固定：飞点（离群）、重影（沿视线的复制）、孔洞（局部删除）、法线翻转。
    伪影与真实结构分别标在 ``artifact_gt`` / ``preserve_gt``。
    """
    components = [
        Component("base", "cylinder", (0.0, 0.0, -0.05), (0.42, 0.10), "black_plastic", 1400, pivot_rule="bottom", material_region="lamp_plastic"),
        Component("pole", "cylinder", (0.0, 0.0, 0.32), (0.045, 0.66), "steel", 700, parent="base", pivot_rule="bottom", slender=True),
        Component("arm", "box", (0.16, 0.0, 0.62), (0.34, 0.10, 0.08), "chrome", 520, parent="pole", pivot_rule="face_min", motion="rotate_y"),
        Component("shade", "sphere", (0.36, 0.0, 0.54), (0.17, 0.17, 0.13), "shell_white", 1200, parent="arm", pivot_rule="center", material_split=0.55, material_second="glass", material_axis=2, transparent=True, material_first="lamp_plastic"),
        Component("switch", "box", (0.0, -0.30, 0.02), (0.08, 0.05, 0.04), "paint_red", 160, parent="base"),
        Component("antenna", "rod", (-0.18, 0.0, 0.72), (0.5, 0.008), "steel", 140, parent="base", pivot_rule="bottom", slender=True),
    ]
    asset = _build(
        "P04",
        asset_id,
        components,
        seed=seed,
        tags=["production", "repair", "scan_defects"],
        extra={
            "product": "desk_lamp",
            "degradation": "scan",
            "completeness": {
                "lamp_back": {"status": "unrecoverable", "component": "base"},
                "lamp_underside": {"status": "repairable", "component": "base"},
                "shade_inner": {"status": "repairable", "component": "shade"},
                "observed_shell": {"status": "observed", "component": "pole"},
            },
        },
    )
    return _degrade_scan(asset, seed)


def _degrade_scan(asset: GaussianAsset, seed: int) -> GaussianAsset:
    """固定的扫描退化过程：飞点 -> 重影 -> 法线翻转 -> 局部抖动。

    伪影都标在 ``artifact_gt``，真实结构（细杆 / 透明件）标在 ``preserve_gt``，
    修复任务据此同时衡量「清得干净」和「没删掉真东西」。

    实现上只扩展「逐点」数组（``POINT_ARRAYS``）；``material_region_ids_gt`` 等
    图例级数组保持原长度不变（它们按原始点编号，不随补点增长）。
    """
    rng = _rng(seed + 7)
    original = {k: np.asarray(asset.get(k)) for k in asset.array_names}
    xyz = np.asarray(original["xyz"])
    n = int(xyz.shape[0])

    arrays: dict[str, Any] = {}
    for key, value in original.items():
        arrays[key] = np.array(value, copy=True)

    def append(name: str, extra: np.ndarray) -> None:
        current = arrays[name]
        arrays[name] = np.concatenate([current, extra.astype(current.dtype)], axis=0)

    # 1) 飞点：物体外包围盒内的孤立点
    n_outliers = max(50, int(n * 0.06))
    lo = xyz.min(axis=0) - 0.25
    hi = xyz.max(axis=0) + 0.25
    for key in POINT_ARRAYS:
        if key not in arrays:
            continue
        template = np.repeat(arrays[key][:1], n_outliers, axis=0)
        if key == "xyz":
            template = (lo + rng.random((n_outliers, 3)) * (hi - lo)).astype(np.float32)
        elif key == "normal":
            template = rng.normal(size=(n_outliers, 3)).astype(np.float32)
        elif key == "scale":
            template = np.full((n_outliers, 3), 0.004, dtype=np.float32)
        elif key == "opacity":
            template = np.full(n_outliers, 0.35, dtype=np.float32)
        elif key in ("visible_gt", "preserve_gt", "broken_normals_gt"):
            template = np.zeros(n_outliers, dtype=bool)
        elif key == "artifact_gt":
            template = np.ones(n_outliers, dtype=bool)
        elif key in ("component_ids_gt", "region_ids"):
            template = np.full(n_outliers, -1, dtype=np.int32)
        elif key == "object_ids_gt":
            template = np.zeros(n_outliers, dtype=np.int32)
        append(key, template)

    # 2) 重影：真实点沿 +Y 轻微偏移复制，不透明度降低
    n_ghost = max(30, int(n * 0.03))
    src = rng.choice(n, size=n_ghost, replace=False)
    for key in POINT_ARRAYS:
        if key not in arrays:
            continue
        values = arrays[key]
        if values.ndim == 0 or values.dtype.kind in "US":
            continue
        ghost = values[src].copy()
        if key == "xyz":
            ghost = (ghost + np.array([0.0, 0.03, 0.0], dtype=np.float32)).astype(np.float32)
        elif key == "opacity":
            ghost = (ghost * 0.4).astype(np.float32)
        elif key == "artifact_gt":
            ghost = np.ones(n_ghost, dtype=bool)
        elif key in ("visible_gt", "preserve_gt", "broken_normals_gt"):
            ghost = np.zeros(n_ghost, dtype=bool)
        elif key in ("component_ids_gt", "region_ids"):
            ghost = np.full(n_ghost, -1, dtype=np.int32)
        append(key, ghost)

    # 3) 法线翻转（8%）
    flip = rng.choice(n, size=max(20, int(n * 0.08)), replace=False)
    normals = np.array(arrays["normal"], copy=True)
    normals[flip] *= -1
    arrays["normal"] = normals

    # 4) 局部抖动：5% 的真实点叠加位移，模拟配准误差（不改变点数）
    jitter = rng.choice(n, size=max(20, int(n * 0.05)), replace=False)
    moved = np.array(arrays["xyz"], copy=True)
    moved[jitter] += rng.normal(0, 0.006, size=(jitter.size, 3)).astype(np.float32)
    arrays["xyz"] = moved

    # 材料标签同样按点编号：补进来的飞点/重影不属于任何材料（-1）。
    if "material_region_ids_gt" in arrays and np.asarray(arrays["material_region_ids_gt"]).shape[0] == n:
        labels = np.asarray(arrays["material_region_ids_gt"])
        arrays["material_region_ids_gt"] = np.concatenate(
            [labels, np.full(n_outliers + n_ghost, -1, dtype=labels.dtype)]
        )

    asset.metadata.extra["artifact_counts"] = {
        "outliers": n_outliers,
        "ghosts": n_ghost,
        "flipped_normals": int(len(flip)),
        "jittered": int(len(jitter)),
    }
    return GaussianAsset(arrays, asset.metadata)


def make_partial_cup(*, seed: int = 105, asset_id: str = "prod_cup_partial") -> GaussianAsset:
    """P05 杯子：正面/侧面可见，底部与背面缺失（可见性 GT 标出）。"""
    components = [
        Component("cup", "cylinder", (0.0, 0.0, 0.0), (0.30, 0.55), "ceramic", 2400),
        Component("handle", "torus", (0.34, 0.0, 0.02), (0.13, 0.035), "ceramic", 700, parent="cup"),
    ]
    asset = _build("P05", asset_id, components, seed=seed, tags=["production", "repair", "incomplete_views"], extra={"product": "mug"})
    xyz = np.asarray(asset.get("xyz"))
    arrays = {k: np.asarray(asset.get(k)) for k in asset.array_names}
    back = xyz[:, 1] > 0.02
    bottom = xyz[:, 2] < -0.18
    arrays["visible_gt"] = ~(back | bottom)
    # 未观察区域被抹掉（模拟扫描缺失），对应 GT 里的 completeness_regions
    keep = ~(back | bottom)
    # 只按逐点数组过滤（图例级数组长度与点数无关，不能被 keep 切片）
    point_keys = set(POINT_ARRAYS)
    ids = np.asarray(arrays["material_region_ids_gt"])
    arrays = {k: (v[keep] if k in point_keys else v) for k, v in arrays.items()}
    if ids.shape[0] == xyz.shape[0]:
        arrays["material_region_ids_gt"] = ids[keep]
    asset.metadata.extra["completeness"] = {
        "front": {"status": "observed"},
        "bottom": {"status": "repairable"},
        "back": {"status": "unrecoverable"},
    }
    return GaussianAsset(arrays, asset.metadata)


def make_dense_mug(*, seed: int = 106, asset_id: str = "prod_mug_dense") -> GaussianAsset:
    """P06 轻量化：密集杯身 + 细节把手 + 高光边（冗余度不均）。"""
    components = [
        Component("body", "cylinder", (0.0, 0.0, 0.0), (0.30, 0.55), "ceramic", 9000),
        Component("handle", "torus", (0.34, 0.0, 0.02), (0.13, 0.035), "ceramic", 2500, parent="body"),
        Component("rim", "torus", (0.0, 0.0, 0.27), (0.29, 0.012), "chrome", 1200, parent="body", slender=True),
    ]
    return _build("P06", asset_id, components, seed=seed, tags=["production", "optimization", "lightweight"], extra={"product": "mug_dense"})


def make_coffee_machine(*, seed: int = 107, asset_id: str = "prod_coffee") -> GaussianAsset:
    """P07 咖啡机：不锈钢外壳（含喷漆/裸金属/塑料三段）+ 按钮 + 橡胶底座 + 透明水箱 + 装饰件。"""
    components = [
        Component("housing", "box", (0.0, 0.0, 0.10), (0.80, 0.60, 0.90), "brushed_steel", 3200, material_split=0.45, material_second="paint_red", material_axis=2, material_first="stainless_outer"),
        Component("button", "sphere", (0.28, -0.30, 0.38), (0.06, 0.06, 0.04), "black_plastic", 300, parent="housing"),
        Component("base", "box", (0.0, 0.0, -0.36), (0.82, 0.62, 0.08), "rubber", 700, parent="housing"),
        Component("tank", "box", (0.0, 0.32, 0.18), (0.60, 0.14, 0.55), "glass", 1500, parent="housing", transparent=True, pivot_rule="bottom"),
        Component("trim", "torus", (0.0, -0.31, 0.55), (0.16, 0.02), "satin_gold", 380, parent="housing", slender=True),
    ]
    return _build("P07", asset_id, components, seed=seed, tags=["production", "material", "multi_material"], extra={"product": "coffee_machine"})


def make_headphones(*, seed: int = 108, asset_id: str = "prod_headphones") -> GaussianAsset:
    """P08 / P15 耳机：外壳（可换色）+ 金属转轴与橡胶耳垫（不可改）。"""
    components = [
        Component("headband", "torus", (0.0, 0.0, 0.42), (0.34, 0.045), "black_plastic", 1600),
        Component("shell_l", "sphere", (-0.36, 0.0, 0.18), (0.16, 0.13, 0.17), "black_plastic", 1400, parent="headband"),
        Component("shell_r", "sphere", (0.36, 0.0, 0.18), (0.16, 0.13, 0.17), "black_plastic", 1400, parent="headband"),
        Component("hinge_l", "cylinder_x", (-0.30, 0.0, 0.34), (0.03, 0.10), "chrome", 260, parent="headband", pivot_rule="bottom", motion="rotate_x", slender=True),
        Component("pad_l", "torus", (-0.46, 0.0, 0.16), (0.13, 0.05), "rubber", 700, parent="shell_l"),
        Component("pad_r", "torus", (0.46, 0.0, 0.16), (0.13, 0.05), "rubber", 700, parent="shell_r"),
    ]
    return _build("P08", asset_id, components, seed=seed, tags=["production", "material", "variants"], extra={"product": "headphones"})


def make_kettle(*, seed: int = 109, asset_id: str = "prod_kettle") -> GaussianAsset:
    """P09 金属水壶：材质正确但铝制壶身法线在部分区域翻转（换 HDRI 后高光断裂）。"""
    components = [
        Component("body", "cylinder", (0.0, 0.0, 0.0), (0.30, 0.60), "chrome", 3600, material_split=0.6, material_second="brushed_steel", material_axis=2, material_first="polished_body"),
        Component("lid", "sphere", (0.0, 0.0, 0.33), (0.22, 0.22, 0.08), "chrome", 700, parent="body", pivot_rule="bottom", motion="rotate_z"),
        Component("spout", "rod", (0.30, 0.0, 0.18), (0.30, 0.04), "chrome", 420, parent="body", slender=True),
        Component("handle_band", "torus", (0.0, 0.0, 0.10), (0.33, 0.02), "black_plastic", 460, parent="body"),
    ]
    asset = _build("P09", asset_id, components, seed=seed, tags=["production", "material", "reflection"], extra={"product": "kettle"})
    arrays = {k: np.asarray(asset.get(k)) for k in asset.array_names}
    xyz = np.asarray(asset.get("xyz"))
    broken = (xyz[:, 0] > 0.02) & (xyz[:, 2] > -0.1) & (np.asarray(arrays["component_ids_gt"]) == 0)
    arrays["normal"] = arrays["normal"].copy()
    arrays["normal"][broken] *= -1
    arrays["broken_normals_gt"] = broken
    # 用固定宽度字符串：npz 以 allow_pickle=False 读取，object 数组无法序列化
    arrays["anomaly_causes_gt"] = np.full(asset.count, "normal", dtype="<U8")
    asset.metadata.extra["anomaly"] = {"broken_normals_fraction": float(broken.mean())}
    return GaussianAsset(arrays, asset.metadata)


def make_brand_series(*, seed: int = 110, asset_id: str = "prod_brand_batch") -> GaussianAsset:
    """P10 同系列三种产品（耳机 / 音箱 / 台灯）合并为一个批次资产，材料需统一到品牌规范。"""
    batch: list[tuple[str, Component]] = []
    offsets = {"earbud": np.array([-1.6, 0.0, 0.0]), "speaker": np.array([0.0, 0.0, 0.0]), "lamp": np.array([1.6, 0.0, 0.0])}

    def at(product: str, component: Component, dx: float | None = None) -> Component:
        offset = offsets[product] + np.array([dx or 0.0, 0.0, 0.0])
        return Component(component.name, component.kind, tuple(np.asarray(component.center) + offset), component.size, component.material, component.count, component.parent, component.pivot_rule, component.motion, (), component.transparent, component.slender)

    for product, components in (
        ("earbud", [Component("body", "sphere", (0.0, 0.0, 0.0), (0.16, 0.16, 0.16), "black_plastic", 1200), Component("stem", "cylinder", (0.0, 0.0, -0.16), (0.03, 0.20), "black_plastic", 320, parent="body", slender=True), Component("tip", "sphere", (0.0, -0.14, 0.02), (0.06, 0.06, 0.06), "rubber", 300, parent="body")]),
        ("speaker", [Component("cabinet", "box", (0.0, 0.0, 0.0), (0.40, 0.40, 0.55), "black_plastic", 1800), Component("grille", "cylinder_y", (0.0, -0.21, 0.05), (0.16, 0.03), "black_plastic", 700, parent="cabinet"), Component("button", "sphere", (0.0, -0.21, 0.22), (0.03, 0.03, 0.02), "chrome", 180, parent="cabinet")]),
        ("lamp", [Component("base", "cylinder", (0.0, 0.0, -0.12), (0.18, 0.06), "black_plastic", 700), Component("neck", "cylinder", (0.0, 0.0, 0.12), (0.02, 0.40), "chrome", 260, parent="base", slender=True), Component("diffuser", "sphere", (0.0, 0.0, 0.38), (0.12, 0.12, 0.10), "glass", 500, parent="neck", transparent=True)]),
    ):
        for component in components:
            batch.append((product, at(product, component)))
    unique = []
    for product, component in batch:
        renamed = Component(
            f"{product}_{component.name}", component.kind, component.center, component.size, component.material, component.count,
            f"{product}_{component.parent}" if component.parent else None, component.pivot_rule, component.motion, (), component.transparent, component.slender,
        )
        unique.append(renamed)
    return _build("P10", asset_id, unique, seed=seed, tags=["production", "material", "brand"], extra={"product": "brand_series", "family_families": ["black_plastic", "chrome", "rubber"]})


def make_product(*, seed: int = 111, asset_id: str = "prod_toaster") -> GaussianAsset:
    """P11 / G02 烤面包机：外壳 / 槽口 / 旋钮 / 底座 / 压杆。"""
    components = [
        Component("body", "box", (0.0, 0.0, 0.0), (0.80, 0.50, 0.45), "brushed_steel", 2600),
        Component("slot", "box", (0.0, 0.0, 0.24), (0.55, 0.12, 0.02), "black_plastic", 500, parent="body"),
        Component("knob", "cylinder_y", (0.32, -0.27, -0.05), (0.07, 0.06), "black_plastic", 420, parent="body", motion="rotate_y"),
        Component("lever", "box", (0.30, -0.27, 0.12), (0.05, 0.06, 0.14), "chrome", 260, parent="body", motion="slide_z", slender=True),
        Component("base", "box", (0.0, 0.0, -0.25), (0.82, 0.52, 0.05), "rubber", 500, parent="body"),
        Component("trim", "box", (0.0, -0.26, 0.0), (0.60, 0.02, 0.20), "satin_gold", 400, parent="body"),
    ]
    return _build("P11", asset_id, components, seed=seed, tags=["production", "scene", "product_shot"], extra={"product": "toaster"})


def make_multi_scene_product(*, seed: int = 112, asset_id: str = "prod_bottle") -> GaussianAsset:
    """P12 保温瓶：需要适配白色电商棚拍 / 暗色奢华 / 户外自然光三种场景。"""
    components = [
        Component("body", "cylinder", (0.0, 0.0, 0.0), (0.16, 0.60), "brushed_steel", 2400),
        Component("cap", "cylinder", (0.0, 0.0, 0.33), (0.15, 0.10), "black_plastic", 700, parent="body", pivot_rule="bottom"),
        Component("band", "torus", (0.0, 0.0, -0.05), (0.165, 0.012), "satin_gold", 340, parent="body", slender=True),
    ]
    return _build("P12", asset_id, components, seed=seed, tags=["production", "scene", "multi_environment"], extra={"product": "thermos"})


def make_handoff_product(*, seed: int = 113, asset_id: str = "prod_handoff") -> GaussianAsset:
    """P13 多平台交付：带组件/材质/单位信息的台灯。"""
    components = [
        Component("base", "cylinder", (0.0, 0.0, -0.06), (0.20, 0.08), "steel", 900),
        Component("arm", "cylinder", (0.0, 0.0, 0.24), (0.02, 0.44), "chrome", 420, parent="base", slender=True),
        Component("head", "sphere", (0.0, 0.0, 0.50), (0.12, 0.12, 0.09), "shell_white", 700, parent="arm"),
        Component("bulb", "sphere", (0.0, -0.04, 0.46), (0.05, 0.05, 0.05), "glass", 260, parent="head", transparent=True),
    ]
    return _build("P13", asset_id, components, seed=seed, tags=["production", "engineering", "handoff"], extra={"product": "desk_lamp_handoff"})


def make_gesture_speaker(*, seed: int = 114, asset_id: str = "prod_speaker_anim") -> GaussianAsset:
    """P14 智能音箱：可转动底座、可抬起的旋钮、可开合的翻盖。"""
    components = [
        Component("body", "cylinder", (0.0, 0.0, 0.0), (0.22, 0.50), "fabric", 2400),
        Component("dial", "cylinder", (0.0, 0.0, 0.27), (0.18, 0.04), "black_plastic", 600, parent="body", pivot_rule="bottom", motion="rotate_z"),
        Component("lid", "sphere", (0.0, -0.10, 0.31), (0.14, 0.14, 0.05), "chrome", 500, parent="body", pivot_rule="face_max", motion="rotate_x"),
        Component("indicator", "torus", (0.0, 0.0, 0.11), (0.225, 0.01), "satin_gold", 320, parent="body", slender=True),
        Component("foot", "cylinder", (0.0, 0.0, -0.27), (0.20, 0.04), "rubber", 420, parent="body"),
    ]
    return _build("P14", asset_id, components, seed=seed, tags=["production", "creation", "animation"], extra={"product": "smart_speaker"})


def make_reference_headphones(*, seed: int = 115, asset_id: str = "prod_headphones_ref") -> GaussianAsset:
    """P15 耳机改款（参考图是银白配色 + 皮革耳垫）。"""
    asset = make_headphones(seed=seed, asset_id=asset_id)
    asset.metadata.extra["spec_id"] = "P15"
    asset.metadata.tags = ["production", "creation", "reference_redesign"]
    return asset


def make_versioned_lamp(*, seed: int = 116, asset_id: str = "prod_lamp_versions") -> GaussianAsset:
    """P16 台灯五个版本：标准 / 高端金属 / 轻量塑料 / 复古 / 限量。"""
    components = [
        Component("base", "cylinder", (0.0, 0.0, -0.05), (0.18, 0.08), "black_plastic", 900),
        Component("stem", "cylinder", (0.0, 0.0, 0.22), (0.02, 0.42), "chrome", 380, parent="base", slender=True),
        Component("shade", "sphere", (0.0, 0.0, 0.48), (0.16, 0.16, 0.12), "shell_white", 900, parent="stem"),
        Component("switch", "box", (0.12, 0.0, -0.02), (0.05, 0.05, 0.03), "paint_red", 160, parent="base"),
    ]
    return _build("P16", asset_id, components, seed=seed, tags=["production", "engineering", "versions"], extra={"product": "lamp_versions"})


# ---------------------------------------------------------------------------
# 变体注入
# ---------------------------------------------------------------------------


def _rotate_component(asset: GaussianAsset, name: str, axis: np.ndarray, angle: float) -> None:
    ids = np.asarray(asset.get("component_ids_gt")).reshape(-1)
    names = [str(n) for n in np.asarray(asset.get("region_names_gt")).reshape(-1)]
    index = names.index(name)
    mask = ids == index
    pivot = np.asarray((asset.metadata.extra.get("gt_graph") or {}).get("pivots", {}).get(name) or np.asarray(asset.get("xyz"))[mask].mean(axis=0))
    xyz = np.asarray(asset.get("xyz")).copy()
    axis = axis / np.linalg.norm(axis)
    rel = xyz[mask] - pivot
    c, s = np.cos(angle), np.sin(angle)
    cross = np.cross(axis, rel)
    dot = rel @ axis
    rotated = rel * c + cross * s + np.outer(dot, axis) * (1 - c)
    xyz[mask] = rotated + pivot
    asset.update("xyz", xyz.astype(np.float32))


def apply_variant(asset: GaussianAsset, variant: str, *, seed: int = 0) -> GaussianAsset:
    """注入隐藏故障（见模块文档）。变体只改「可观测输入」，GT 结构保持已知。"""
    variant = variant.lower()
    rng = _rng(seed + 1000)
    asset = asset.copy()
    if variant == "clean":
        return asset
    if variant == "noisy":
        arrays = {k: np.asarray(asset.get(k)) for k in asset.array_names}
        n = asset.count
        n_out = max(8, int(n * 0.04))
        lo = np.asarray(arrays["xyz"]).min(axis=0) - 0.2
        hi = np.asarray(arrays["xyz"]).max(axis=0) + 0.2
        noise = lo + rng.random((n_out, 3)) * (hi - lo)
        arrays["xyz"] = np.concatenate([arrays["xyz"], noise.astype(np.float32)])
        for key in ("normal", "scale", "rotation", "opacity", "sh", "albedo", "roughness", "metallic"):
            template = arrays[key]
            extra = np.repeat(template[:1], n_out, axis=0).astype(template.dtype)
            arrays[key] = np.concatenate([template, extra])
        arrays["component_ids_gt"] = np.concatenate([arrays["component_ids_gt"], np.full(n_out, -1, dtype=np.int32)])
        arrays["region_ids"] = np.concatenate([arrays["region_ids"], np.full(n_out, -1, dtype=np.int32)])
        arrays["object_ids_gt"] = np.concatenate([arrays["object_ids_gt"], np.zeros(n_out, dtype=np.int32)])
        for key in list(arrays):
            if key.endswith("_gt") and key not in ("component_ids_gt", "object_ids_gt", "region_names_gt", "material_region_names_gt", "broken_normals_gt", "anomaly_causes_gt"):
                if arrays[key].shape[0] == n:
                    arrays[key] = np.concatenate([arrays[key], np.repeat(arrays[key][:1], n_out, axis=0)])
        arrays["visible_gt"] = np.concatenate([arrays["visible_gt"], np.zeros(n_out, dtype=bool)])
        arrays["preserve_gt"] = np.concatenate([arrays["preserve_gt"], np.zeros(n_out, dtype=bool)])
        arrays["artifact_gt"] = np.concatenate([arrays["artifact_gt"], np.ones(n_out, dtype=bool)])
        # 整体加噪
        arrays["xyz"] = (arrays["xyz"] + rng.normal(0, 0.004, arrays["xyz"].shape)).astype(np.float32)
        out = GaussianAsset({k: v for k, v in arrays.items() if v.ndim and (v.shape[0] == arrays["xyz"].shape[0] or not np.issubdtype(v.dtype, np.number))}, asset.metadata)
        out.metadata.extra["variant"] = variant
        return out
    if variant == "incomplete":
        arrays = {k: np.asarray(asset.get(k)) for k in asset.array_names}
        xyz = np.asarray(arrays["xyz"])
        blind = xyz[:, 1] > np.percentile(xyz[:, 1], 92)
        keep = ~blind
        # 只按逐点数组过滤；材料标签按「剩余点原本属于哪个材料」重新对齐
        ids = np.asarray(arrays["material_region_ids_gt"])
        arrays = {k: (v[keep] if k in POINT_ARRAYS else v) for k, v in arrays.items()}
        if ids.shape[0] == xyz.shape[0]:
            arrays["material_region_ids_gt"] = ids[keep]
        out = GaussianAsset(arrays, asset.metadata)
        out.metadata.extra["variant"] = variant
        out.metadata.extra["unobserved_fraction"] = float(blind.mean())
        return out
    if variant == "ambiguous":
        names = [str(n) for n in np.asarray(asset.get("region_names_gt")).reshape(-1)]
        if "grip" in names:
            xyz = np.asarray(asset.get("xyz")).copy()
            ids = np.asarray(asset.get("component_ids_gt"))
            mask = ids == names.index("grip")
            xyz[mask, 2] += 0.06  # 握把上移，与壳体紧贴
            asset.update("xyz", xyz.astype(np.float32))
        if "pad_l" in names:
            # 耳垫与外壳材料几乎一样 → 边界模糊
            pad = np.asarray(asset.get("albedo")).copy()
            pad[ids := np.asarray(asset.get("component_ids_gt")) == names.index("pad_l")] = np.array([0.08, 0.08, 0.09], dtype=np.float32)
            asset.update("albedo", pad.astype(np.float32))
        asset.metadata.extra["variant"] = variant
        asset.metadata.extra["ambiguity"] = "components in contact; similar materials"
        return asset
    if variant == "corrupted":
        names = [str(n) for n in np.asarray(asset.get("region_names_gt")).reshape(-1)]
        ids = np.asarray(asset.get("component_ids_gt")).copy()
        if "leg_fr" in names and "leg_br" in names:
            # 错误初始分割：右后腿被并进右前腿
            ids[ids == names.index("leg_br")] = names.index("leg_fr")
        if "shell" in names and "button" in names:
            # 错误合并：按钮被并进外壳
            ids[ids == names.index("button")] = names.index("shell")
        asset.update("component_ids_gt", ids.astype(np.int32))
        asset.update("region_ids", ids.astype(np.int32))
        graph = asset.metadata.extra.get("gt_graph") or {}
        pivots = dict(graph.get("pivots") or {})
        # 错误 Pivot：旋转件 Pivot 被错误设到物体中心
        for name in ("chuck", "back", "lid", "dial", "head"):
            if name in pivots:
                pivots[name] = [0.0, 0.0, 0.0]
        graph["pivots"] = pivots
        asset.metadata.extra["gt_graph"] = graph
        # 错误材料：一部分高斯参数被写错（Agent 需要发现并修回）
        albedo = np.asarray(asset.get("albedo")).copy()
        mask = rng.random(albedo.shape[0]) < 0.15
        albedo[mask] = np.array([0.9, 0.2, 0.9], dtype=np.float32)
        asset.update("albedo", albedo.astype(np.float32))
        asset.metadata.extra["variant"] = variant
        return asset
    if variant == "adversarial":
        arrays = {k: np.asarray(asset.get(k)) for k in asset.array_names}
        n = asset.count
        # 额外插入「看起来像飞点」的真实细杆，并标记为真实结构
        rod = Component("thin_bracket", "rod", (0.0, -0.35, 0.4), (0.6, 0.006), "steel", 120, slender=True)
        points, normals = _sample(rod, rng)
        extra = {
            "xyz": points.astype(np.float32),
            "normal": normals.astype(np.float32),
            "scale": np.full((120, 3), 0.003, dtype=np.float32),
            "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (120, 1)),
            "opacity": np.full(120, 0.9, dtype=np.float32),
            "sh": np.zeros((120, 1, 3), dtype=np.float32),
            "albedo": np.tile(np.array([0.7, 0.7, 0.72], dtype=np.float32), (120, 1)),
            "roughness": np.full(120, 0.3, dtype=np.float32),
            "metallic": np.ones(120, dtype=np.float32),
        }
        for key, value in extra.items():
            arrays[key] = np.concatenate([arrays[key], value])
        arrays["component_ids_gt"] = np.concatenate([arrays["component_ids_gt"], np.full(120, -1, dtype=np.int32)])
        arrays["region_ids"] = np.concatenate([arrays["region_ids"], np.full(120, -1, dtype=np.int32)])
        arrays["object_ids_gt"] = np.concatenate([arrays["object_ids_gt"], np.zeros(120, dtype=np.int32)])
        for key in ("albedo_gt", "roughness_gt", "metallic_gt", "normal_gt"):
            if key in arrays:
                arrays[key] = np.concatenate([arrays[key], extra[key.replace("_gt", "")].copy()])
        arrays["visible_gt"] = np.concatenate([arrays["visible_gt"], np.ones(120, dtype=bool)])
        arrays["preserve_gt"] = np.concatenate([arrays["preserve_gt"], np.ones(120, dtype=bool)])
        arrays["artifact_gt"] = np.concatenate([arrays["artifact_gt"], np.zeros(120, dtype=bool)])
        if np.asarray(arrays["material_region_ids_gt"]).shape[0] == n:
            labels = np.asarray(arrays["material_region_ids_gt"])
            arrays["material_region_ids_gt"] = np.concatenate([labels, np.full(120, -1, dtype=labels.dtype)])
        out = GaussianAsset(arrays, asset.metadata)
        out.metadata.extra["variant"] = variant
        out.metadata.extra["traps"] = ["thin_bracket looks like an outlier", "transparent shade mixed into background"]
        return out
    raise ValueError(f"unknown variant '{variant}'")


# ---------------------------------------------------------------------------
# 任务矩阵资产表
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssetSpec:
    spec_id: str
    asset_id: str
    builder: Callable[..., GaussianAsset]
    variant: str = "clean"
    tags: tuple[str, ...] = ()
    seed: int = 0


#: 每个 spec 对应的主资产（任务文件引用它；同一 spec 的其它变体通过 ``--variants`` 追加）。
SPECS: dict[str, str] = {
    "P01": "prod_drill",
    "P02": "prod_chair",
    "P03": "prod_pump",
    "P04": "prod_lamp_scan",
    "P05": "prod_cup_partial",
    "P06": "prod_mug_dense",
    "P07": "prod_coffee",
    "P08": "prod_headphones",
    "P09": "prod_kettle",
    "P10": "prod_brand_batch",
    "P11": "prod_toaster",
    "P12": "prod_thermos",
    "P13": "prod_handoff",
    "P14": "prod_speaker_anim",
    "P15": "prod_headphones_ref",
    "P16": "prod_lamp_versions",
    "G01": "prod_lamp_scan",
    "G02": "prod_toaster",
    "G03": "prod_pump",
    "G04": "prod_brand_batch",
    "G05": "prod_lamp_scan",
}

ASSET_SPECS: dict[str, AssetSpec] = {
    "prod_drill": AssetSpec("P01", "prod_drill", make_drill, tags=("structure",)),
    "prod_chair": AssetSpec("P02", "prod_chair", make_chair, tags=("structure",)),
    "prod_pump": AssetSpec("P03", "prod_pump", make_assembly, tags=("structure",)),
    "prod_lamp_scan": AssetSpec("P04", "prod_lamp_scan", make_scanned_desk_lamp, tags=("repair",)),
    "prod_cup_partial": AssetSpec("P05", "prod_cup_partial", make_partial_cup, tags=("repair",)),
    "prod_mug_dense": AssetSpec("P06", "prod_mug_dense", make_dense_mug, tags=("optimization",)),
    "prod_coffee": AssetSpec("P07", "prod_coffee", make_coffee_machine, tags=("material",)),
    "prod_headphones": AssetSpec("P08", "prod_headphones", make_headphones, tags=("material",)),
    "prod_kettle": AssetSpec("P09", "prod_kettle", make_kettle, tags=("material",)),
    "prod_brand_batch": AssetSpec("P10", "prod_brand_batch", make_brand_series, tags=("material",)),
    "prod_toaster": AssetSpec("P11", "prod_toaster", make_product, tags=("scene",)),
    "prod_thermos": AssetSpec("P12", "prod_thermos", make_multi_scene_product, tags=("scene",)),
    "prod_handoff": AssetSpec("P13", "prod_handoff", make_handoff_product, tags=("engineering",)),
    "prod_speaker_anim": AssetSpec("P14", "prod_speaker_anim", make_gesture_speaker, tags=("creation",)),
    "prod_headphones_ref": AssetSpec("P15", "prod_headphones_ref", make_reference_headphones, tags=("creation",)),
    "prod_lamp_versions": AssetSpec("P16", "prod_lamp_versions", make_versioned_lamp, tags=("engineering",)),
}


def build_asset(asset_id: str, *, variant: str = "clean", seed: int = 0) -> GaussianAsset:
    """按 asset_id 构造生产资产；``<base>__<variant>`` 形式会先构造主资产再注入故障。"""
    base_id, _, inline_variant = asset_id.partition("__")
    spec = ASSET_SPECS.get(base_id)
    if spec is None:
        raise KeyError(f"unknown production asset '{asset_id}' (known: {sorted(ASSET_SPECS)})")
    variant = inline_variant or variant
    asset = spec.builder(seed=spec.seed + seed)
    asset.metadata.asset_id = asset_id
    asset.metadata.tags = list(dict.fromkeys([*list(asset.metadata.tags), *spec.tags]))
    return apply_variant(asset, variant, seed=seed)


def build_variant(asset_id: str, variant: str, *, seed: int = 0) -> tuple[str, GaussianAsset]:
    """构造某个变体，返回 (变体 asset_id, 资产)。变体 id 形如 ``prod_drill__noisy``。"""
    asset = build_asset(asset_id, variant=variant, seed=seed)
    variant_id = f"{asset_id}__{variant}"
    asset.metadata.asset_id = variant_id
    asset.metadata.extra["variant"] = variant
    asset.metadata.extra["base_asset_id"] = asset_id
    return variant_id, asset

