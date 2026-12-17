"""生产级评测的公共构件。

这一层把「每个任务的 evaluator 结果」翻译成统一的生产验收语言：

* **五维验收**（开发清单 §八）：``structural_quality`` / ``visual_quality`` /
  ``physical_quality`` / ``editability`` / ``production_quality``；
* **两个贯穿维度**：``modification_scope_accuracy``（是否只改了被授权的对象）与
  ``recovery_reproducibility``（出错能否恢复、结果能否重放）。

各生产 evaluator 只负责计算自己领域内的原始指标，然后调用 :func:`assemble`，
把指标映射到五个维度（``dimension_map`` 可以覆盖默认映射），并汇总
``gate`` —— 硬性门槛。门槛一旦不通过，即使渲染图再好也不能拿到完整交付分。

约定
----
* 维度分只在「该任务确实要求了这个维度」时出现（例如材料任务不评 editability），
  避免用一个虚构的 1.0 把总分抬高；
* ``hard_gates`` 来自任务 ``evaluation.options.hard_gates``，默认导出五个维度都要过；
* ``score`` = 平均维度分 × 门槛惩罚；``passed`` = 所有硬门槛通过 且 ``score >= pass_threshold``。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ...core.deliverables import published_deliverables
from ...core.gaussian import GaussianAsset
from ...core.session import SessionRecord
from ...core.task import PRODUCTION_DIMENSIONS, BenchmarkTask
from ..base import EvaluationResult
from ..evidence import apply_evidence_gates, collect_evidence
from ..gaussian.selection import _region_mask, extract_selection, parse_answer, session_changed_mask
from ..metrics import boundary_f1, region_iou

__all__ = [
    "DIMENSION_METRICS",
    "GATE_METRICS",
    "changed_mask",
    "region_union",
    "mask_iou",
    "partition_agreement",
    "hierarchy_f1",
    "connection_graph_f1",
    "graph_edge_f1",
    "pivot_error",
    "chamfer_distance",
    "outlier_statistics",
    "cluster_labels",
    "answer",
    "deliverable_names",
    "loads_json",
    "deliverable_payload",
    "load_reference_image",
    "deliverable_completeness",
    "read_image",
    "assemble",
    "clone_ground_truth",
    "label_mask",
    "selection_set",
    "diag_of",
    "boundary_value",
]

#: 每个维度默认读取的指标名（按顺序取第一个存在的）。任务可以用 ``options.dimension_map`` 覆盖。
DIMENSION_METRICS: dict[str, tuple[str, ...]] = {
    "structural_quality": ("structural_quality", "structural_score", "component_iou", "iou", "hierarchy_f1", "accuracy"),
    "visual_quality": ("visual_quality", "visual_score", "rendering_consistency", "psnr", "silhouette_preservation", "score"),
    "physical_quality": ("physical_quality", "physical_score", "material_accuracy", "material_rmse", "novel_lighting_consistency"),
    "editability": ("editability", "editability_score", "transform_success_rate", "reassembly_success"),
    "production_quality": ("production_quality", "production_score", "deliverable_completeness", "export_success"),
}

#: 出现在 ``metrics`` 里、名字以这些前缀开头的指标会单独作为门槛使用。
GATE_METRICS: tuple[str, ...] = (
    "structure_gate",
    "rendering_gate",
    "material_gate",
    "legality_gate",
    "quality_gate",
    "delivery_gate",
    "budget_gate",
)

DEFAULT_PASS_THRESHOLD = 0.75


# ---------------------------------------------------------------------------
# 掩码与集合
# ---------------------------------------------------------------------------


def region_union(task: BenchmarkTask, asset: GaussianAsset, names: Iterable[str]) -> np.ndarray:
    mask = np.zeros(asset.count, dtype=bool)
    for name in names:
        mask |= _region_mask(task, asset, str(name))
    return mask


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    return region_iou(pred, gt)


def partition_agreement(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """把「乱序、可合并、可分裂」的组件划分与 GT 划分比对。

    单纯算 IoU 会把正确的划分判错（标签置换、GT 本应合并的两个区域被拆成两个），
    这里用贪心一对一匹配给出：
    ``component_iou``（每对匹配对里较低的那个 IoU 的平均）、``ari``（调整兰德指数，
    允许分裂/合并时仍有意义）、``matched`` 与 ``mean_iou``。
    """
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt = np.asarray(gt, dtype=np.int64).reshape(-1)
    if pred.size != gt.size:
        return {"component_iou": 0.0, "ari": -1.0, "precision": 0.0, "recall": 0.0, "matched": 0}
    pp = pred >= 0
    gp = gt >= 0
    p_ids = [int(v) for v in np.unique(pred[pp])]
    g_ids = [int(v) for v in np.unique(gt[gp])]
    overlaps: list[tuple[float, float, int, int]] = []
    for p in p_ids:
        pm = pred == p
        for g in g_ids:
            gm = gt == g
            inter = float(np.sum(pm & gm))
            if inter <= 0:
                continue
            union = float(np.sum(pm | gm))
            overlaps.append((inter / union, inter, p, g))
    overlaps.sort(key=lambda t: (t[0], t[1]), reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    ious: list[float] = []
    for iou_value, _inter, p, g in overlaps:
        if p in used_p or g in used_g:
            continue
        used_p.add(p)
        used_g.add(g)
        ious.append(iou_value)
    precision = len(ious) / max(len(p_ids), 1)
    recall = len(ious) / max(len(g_ids), 1)
    return {
        "component_iou": float(np.mean(ious)) if ious else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "matched": len(ious),
        "predicted_components": len(p_ids),
        "gt_components": len(g_ids),
        "precision": precision,
        "recall": recall,
        "ari": _adjusted_rand(pred, gt),
    }


def _adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """调整兰德指数（ARI），用于评价「无标签一致性」。"""
    n = a.size
    if n == 0:
        return 1.0
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.float64)
    np.add.at(table, (ai, bi), 1.0)
    comb = lambda x: float(np.sum(x * (x - 1.0) / 2.0))  # noqa: E731
    index = comb(table)
    row = comb(table.sum(axis=1))
    col = comb(table.sum(axis=0))
    total = n * (n - 1.0) / 2.0
    expected = row * col / total if total > 0 else 0.0
    maximum = 0.5 * (row + col)
    if maximum - expected == 0:
        return 1.0 if index == expected else 0.0
    return float((index - expected) / (maximum - expected))


def changed_mask(
    record: SessionRecord,
    *,
    arrays: Sequence[str] = ("xyz", "scale", "rotation", "normal", "opacity", "sh", "albedo", "roughness", "metallic"),
    tol: float = 1e-6,
    align: str = "identity",
) -> np.ndarray:
    return session_changed_mask(record, arrays=tuple(arrays), tol=tol, align=align)


# ---------------------------------------------------------------------------
# 图结构（层级 / 连接 / 装配）
# ---------------------------------------------------------------------------


def _edge_set(edges: Any) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for edge in edges or []:
        if isinstance(edge, str):
            parts = edge.replace("->", "/").replace(">", "/").split("/")
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            parts = [str(edge[0]), str(edge[1])]
        else:
            continue
        parts = [p.strip() for p in parts if p and p.strip()]
        if len(parts) == 2:
            out.add((parts[0], parts[1]))
    return out


def graph_edge_f1(pred: Any, gt: Any) -> dict[str, float]:
    """通用边集合 F1：输入可以是 ``[["a","b"], ...]``、``["a->b"]`` 或直接是集合。"""
    p = _edge_set(pred)
    g = _edge_set(gt)
    if not g and not p:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not g or not p:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(p & g)
    precision = tp / len(p)
    recall = tp / len(g)
    f1_score = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1_score, "missing_edges": sorted(f"{a}->{b}" for a, b in g - p), "spurious_edges": sorted(f"{a}->{b}" for a, b in p - g)}


def hierarchy_f1(pred: Any, gt: Any) -> float:
    """层级 F1：比较「父子边」（``parent->child``）集合。"""
    return graph_edge_f1(pred, gt)["f1"]


def connection_graph_f1(pred: Any, gt: Any) -> float:
    """连接关系 F1：比较「组件接触/装配连接」边集合（无向，``a->b`` 与 ``b->a`` 视为同一条）。"""
    def undirected(edges: Any) -> set[tuple[str, str]]:
        out = set()
        for a, b in _edge_set(edges):
            out.add((a, b) if a <= b else (b, a))
        return out

    p = undirected(pred)
    g = undirected(gt)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    tp = len(p & g)
    precision = tp / len(p)
    recall = tp / len(g)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# 几何
# ---------------------------------------------------------------------------


def _pivot_from_entry(entry: Any) -> np.ndarray | None:
    if isinstance(entry, dict):
        for key in ("pivot", "origin", "position", "center"):
            if key in entry:
                return np.asarray(entry[key], dtype=np.float64).reshape(3)
    elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
        return np.asarray(entry[:3], dtype=np.float64)
    return None


def pivot_error(pred_pivots: dict[str, Any], gt_pivots: dict[str, Any], *, diag: float) -> dict[str, Any]:
    """Pivot 位置误差：归一化到物体包围盒对角线的平均误差（0 最好，1 ≈ 半个对角线）。"""
    errors: dict[str, float] = {}
    for name, gt in gt_pivots.items():
        pred = _pivot_from_entry(pred_pivots.get(name)) if pred_pivots else None
        if pred is None:
            continue
        gt_vec = _pivot_from_entry(gt)
        if gt_vec is None:
            continue
        errors[name] = float(np.linalg.norm(pred - gt_vec) / max(diag, 1e-9))
    missing = [name for name in gt_pivots if name not in pred_pivots]
    if not errors:
        return {"pivot_position_error": 1.0, "missing_pivots": sorted(gt_pivots), "pivot_accuracy": 0.0}
    mean_err = float(np.mean(list(errors.values())))
    return {
        "pivot_position_error": mean_err,
        "pivot_errors": errors,
        "missing_pivots": sorted(missing),
        "pivot_accuracy": float(np.clip(1.0 - 2.0 * mean_err, 0.0, 1.0)),
    }


def chamfer_distance(a: np.ndarray, b: np.ndarray, *, max_points: int = 2000) -> float:
    """对称 Chamfer 距离（点云足够大时抽样，保证评测端确定性且可控）。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if a.size == 0 or b.size == 0:
        return float("inf")
    stride_a = max(1, a.shape[0] // max_points)
    stride_b = max(1, b.shape[0] // max_points)
    a = a[::stride_a]
    b = b[::stride_b]
    # 分块计算最近邻，避免 N*M 的完整距离矩阵
    def one_way(src: np.ndarray, dst: np.ndarray) -> float:
        best = np.full(src.shape[0], np.inf)
        chunk = max(1, 4096 // max(dst.shape[0], 1))
        for start in range(0, src.shape[0], chunk):
            block = src[start : start + chunk]
            dist = np.sum((block[:, None, :] - dst[None, :, :]) ** 2, axis=-1)
            best[start : start + chunk] = dist.min(axis=1)
        return float(np.mean(np.sqrt(best)))

    return 0.5 * (one_way(a, b) + one_way(b, a))


def outlier_statistics(asset: GaussianAsset, *, k: int = 8) -> dict[str, float]:
    """kNN 距离统计：离群 Gaussian 检测的可复现基线。"""
    xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(-1, 3)
    n = xyz.shape[0]
    if n <= k + 1:
        return {"mean_knn": 0.0, "p95_knn": 0.0, "median_knn": 0.0}
    sample = xyz[:: max(1, n // 1500)]
    mean_dist = np.empty(sample.shape[0])
    chunk = max(1, 4096 // max(xyz.shape[0], 1))
    for start in range(0, sample.shape[0], chunk):
        block = sample[start : start + chunk]
        dist = np.sqrt(np.sum((block[:, None, :] - xyz[None, :, :]) ** 2, axis=-1))
        dist.sort(axis=1)
        mean_dist[start : start + chunk] = dist[:, 1 : k + 1].mean(axis=1)
    return {
        "mean_knn": float(mean_dist.mean()),
        "median_knn": float(np.median(mean_dist)),
        "p95_knn": float(np.percentile(mean_dist, 95)),
    }


def cluster_labels(coords: np.ndarray, *, radius: float) -> np.ndarray:
    """基于半径的简单连通聚类（网格加速），用于「分成了几个组件」的粗略判定。"""
    pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    n = pts.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    cell = max(radius, 1e-9)
    grid: dict[tuple[int, int, int], list[int]] = {}
    keys = np.floor(pts / cell).astype(np.int64)
    for idx, key in enumerate(map(tuple, keys)):
        grid.setdefault(key, []).append(idx)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    current = 0
    for seed in range(n):
        if labels[seed] >= 0:
            continue
        stack = [seed]
        labels[seed] = current
        while stack:
            i = stack.pop()
            kx, ky, kz = keys[i]
            for dx, dy, dz in offsets:
                for j in grid.get((kx + dx, ky + dy, kz + dz), ()):
                    if labels[j] < 0 and np.linalg.norm(pts[i] - pts[j]) <= cell:
                        labels[j] = current
                        stack.append(j)
        current += 1
    return labels


# ---------------------------------------------------------------------------
# Agent 输出
# ---------------------------------------------------------------------------


def answer(record: SessionRecord) -> dict[str, Any]:
    """Agent 的最终输出（dict 形态，已把 ``answer`` 与 ``arguments`` 展平）。"""
    return parse_answer(record)


def loads_json(value: Any) -> Any:
    """交付物里常见的「JSON 字符串」兼容：能解析就解析，否则原样返回 ``None``。"""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return None
    return value


def deliverable_payload(record: SessionRecord) -> dict[str, Any]:
    """完成时回传的交付物：``{"deliverable 名称": 内容}``。

    正式来源是 :func:`~...core.deliverables.published_deliverables`（Agent 通过
    ``publish_deliverable`` 工具登记）。历史上还允许把交付物塞进
    ``final_output`` 的 ``deliverables`` / ``components`` 等键，这条路径仍然可用
    但会在 ``deliverable_protocol`` 里标记为 legacy。
    """
    return published_deliverables(record).payload()


def deliverable_names(record: SessionRecord) -> set[str]:
    """Agent 实际交付了哪些交付物名。"""
    return set(published_deliverables(record).names())


def deliverable_protocol(record: SessionRecord) -> str:
    """交付物的来源：``tool``（协议路径）或 ``legacy``（回退解析 ``final_output``）。"""
    registry = published_deliverables(record)
    kinds = {item.kind for item in registry.items()}
    if len(registry) == 0:
        return "none"
    return "legacy" if kinds == {"legacy"} else "tool"


def deliverable_completeness(record: SessionRecord, task: BenchmarkTask) -> dict[str, Any]:
    """交付完整度：任务声明的交付物里，Agent 真正交付了多少（并检查结构字段是否齐全）。

    ``deliverable_protocol`` 记录交付物的来源，方便在报告里区分「Agent 未交付」
    与「Agent 交付了但走的旧路径」。
    """
    required = []
    for item in task.input.deliverables or []:
        if isinstance(item, str):
            required.append(item)
        elif isinstance(item, dict) and item.get("name"):
            required.append(str(item["name"]))
    protocol = deliverable_protocol(record)
    if not required:
        return {
            "required": [],
            "delivered": sorted(deliverable_names(record)),
            "missing": [],
            "deliverable_completeness": 1.0,
            "deliverable_protocol": protocol,
        }
    delivered = deliverable_names(record)
    missing = [name for name in required if name not in delivered]
    return {
        "required": required,
        "delivered": sorted(delivered),
        "missing": missing,
        "deliverable_completeness": float(len(required) - len(missing)) / len(required),
        "deliverable_protocol": protocol,
    }


def load_reference_image(record: SessionRecord, source: Any) -> np.ndarray | None:
    """加载参考图 / 渲染产物。

    Agent 通常不能在会话里直接写文件，因此渲染交付物通过会话产物
    （``record.artifacts`` 里的 ``image`` / ``array``）回传；同时兼容 ``path``。
    读取失败返回 ``None``，由调用方决定是否跳过该维度。
    """
    if source is None:
        return None
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, dict):
        name = source.get("name")
        path = source.get("path")
    else:
        name = source if isinstance(source, str) and not Path(str(source)).exists() else None
        path = source if isinstance(source, str) else None
    for item in reversed(record.artifacts or []):
        if not isinstance(item, dict):
            continue
        if name is not None and item.get("name") != name:
            if not (path and item.get("path") == path):
                continue
        data = item.get("image", item.get("array"))
        if data is not None:
            return np.asarray(data, dtype=np.float32)
        path = item.get("path")
        if path:
            return read_image(Path(path))
    if path:
        return read_image(Path(path))
    return None


def read_image(path: Path) -> np.ndarray | None:
    try:
        if path.suffix == ".npy":
            return np.load(path, allow_pickle=False)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                key = "image" if "image" in data else list(data.keys())[0]
                return np.asarray(data[key], dtype=np.float32)
        from PIL import Image  # 可选依赖：仅当交付物是 png/jpg 时使用

        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def assemble(
    result: EvaluationResult,
    task: BenchmarkTask,
    *,
    dimension_map: dict[str, str | Sequence[str] | float | None] | None = None,
    default_dimensions: Sequence[str] = ("production_quality",),
    record: SessionRecord | None = None,
    notes: str | None = None,
) -> EvaluationResult:
    """把 evaluator 指标汇总为五维验收 + 两个贯穿维度，并写出硬门槛结论。

    ``dimension_map`` 的值可以是：

    * 指标名（str）：直接取该指标；
    * 指标名列表：取第一个存在的；
    * 常数（float）：该维度固定为该分数（例如未要求场景设计的任务，场景分不算）；
    * ``None``：该任务不评这个维度（维度分不出现）。

    ``None`` 与「该指标缺失」都算未评：未评的维度不进平均的分母，也不生成硬门槛，
    因此可选维度既不会被当成 0 分冤枉 Agent，也不会被当成 1 分白送分。
    ``options.dimension_weights`` 可以给参与计分的维度加权。

    映射非空即表示「本任务只评这些维度」：没列进去的固定维度不会回退到
    :data:`DIMENSION_METRICS` 的默认指标，而是在结果里直接缺席。映射为空时才
    退回「五维全评 + 默认指标表」的老行为。
    """
    metrics = dict(result.metrics)
    options = dict(task.evaluation.options or {})
    mapping = dict(dimension_map or {})
    for name, spec in (options.get("dimension_map") or {}).items():
        mapping[name] = spec

    dimensions: dict[str, float] = {}
    sources: dict[str, str] = {}
    # 固定维度表在前，映射里出现的自定义维度跟在其后：允许评测器定义自己的维度，
    # 但顺序稳定，不随 dict 插入顺序抖动。
    # 同一指标来源只能计一次：Grand Challenge 曾同时写 structural_quality 与 structural，
    # 导致 5 个维度被重复平均成 9 个键。
    def _candidates(spec: Any) -> list[str]:
        if isinstance(spec, str):
            return [spec]
        if isinstance(spec, (list, tuple)):
            return [str(item) for item in spec if isinstance(item, str)]
        return []

    used_metrics: set[str] = set()
    for dim in PRODUCTION_DIMENSIONS:
        used_metrics.update(_candidates(mapping.get(dim)))
    extra_dims: list[str] = []
    for dim, spec in mapping.items():
        if dim in PRODUCTION_DIMENSIONS:
            continue
        candidates = _candidates(spec)
        if candidates and set(candidates) & used_metrics:
            continue
        extra_dims.append(dim)
    for dim in (*PRODUCTION_DIMENSIONS, *extra_dims):
        if dim in mapping:
            spec = mapping[dim]
            if spec is None:
                continue
            if isinstance(spec, (int, float)):
                dimensions[dim] = float(np.clip(spec, 0.0, 1.0))
                sources[dim] = "constant"
                continue
            candidates = [spec] if isinstance(spec, str) else list(spec)
            picked = None
            for key in candidates:
                value = metrics.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                    picked = (key, float(value))
                    break
            if picked is not None:
                dimensions[dim] = float(np.clip(picked[1], 0.0, 1.0))
                sources[dim] = picked[0]
            continue
        # 映射里没写的维度：只有「映射没声明任何维度」时才回退到默认指标表。
        # 一旦 evaluator 显式挑了要评的维度，没挑的就是「本任务不评」，不能靠
        # 默认指标表悄悄补上一个 0 分维度把人拉下水。
        if mapping:
            continue
        for key in DIMENSION_METRICS.get(dim, ()):
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                dimensions[dim] = float(np.clip(float(value), 0.0, 1.0))
                sources[dim] = key
                break

    primary = result.primary_metric if result.primary_metric != "score" else "score"
    primary_value = metrics.get(primary) if isinstance(metrics.get(primary), (int, float)) else result.score
    if not dimensions:
        dimensions["production_quality"] = float(np.clip(primary_value if primary_value is not None else result.score, 0.0, 1.0))
        sources["production_quality"] = "primary"

    # ---- 硬门槛 ---------------------------------------------------------
    # evaluator 可以自己声明门槛（例如长流程的「阶段门槛」），此时优先使用。
    registered = metrics.pop("hard_gates", None)
    gate_spec = registered if isinstance(registered, dict) and registered else options.get("hard_gates")
    if gate_spec is None:
        gate_spec = {dim: float(options.get("gate_threshold", 0.5)) for dim in dimensions}
    elif isinstance(gate_spec, (int, float)):
        gate_spec = {dim: float(gate_spec) for dim in dimensions}
    gates: dict[str, dict[str, Any]] = {}
    for dim, threshold in dict(gate_spec).items():
        if dim.endswith("_gate"):
            key = dim
            value = metrics.get(key)
            value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0
        else:
            if dim not in dimensions:
                continue
            key = dim
            value = dimensions[dim]
        gates[key] = {"value": value, "threshold": float(threshold), "passed": bool(value >= float(threshold))}
    for key, value in metrics.items():
        if key in gates:
            continue
        if any(key.startswith(prefix) for prefix in GATE_METRICS) and isinstance(value, (int, float)) and not isinstance(value, bool):
            threshold = float((options.get("gate_thresholds") or {}).get(key, 0.5))
            gates[key] = {"value": float(value), "threshold": threshold, "passed": bool(float(value) >= threshold)}

    evidence = None
    score_cap: float | None = None
    if record is not None:
        try:
            evidence = collect_evidence(task, record)
            gates, score_cap = apply_evidence_gates(metrics, task, evidence, gates=gates)
            gates_passed = all(g["passed"] for g in gates.values())
        except Exception as exc:  # 证据采集失败不能拖垮评测，但必须可见
            metrics.setdefault("evidence_errors", []).append(f"{type(exc).__name__}: {exc}")
            evidence = None
            gates_passed = all(g["passed"] for g in gates.values())
    else:
        gates_passed = all(g["passed"] for g in gates.values())
    # 只有真正算出来的维度参与平均：可选维度缺失时不被当成 0 分（那是冤枉 Agent），
    # 也不被当成 1 分（那是白送分）。缺失就不进分母。
    dim_weights = {name: 1.0 for name in dimensions}
    for name, weight in (options.get("dimension_weights") or {}).items():
        if name in dim_weights:
            dim_weights[name] = float(weight)
    total_weight = sum(w for w in dim_weights.values() if w > 0)
    if total_weight > 0:
        mean_dimension = float(sum(dimensions[n] * dim_weights[n] for n in dimensions if dim_weights[n] > 0) / total_weight)
    else:
        mean_dimension = float(np.mean(list(dimensions.values())))
    score = mean_dimension * (1.0 if gates_passed else float(options.get("gate_penalty", 0.5)))
    if score_cap is not None:
        score = min(score, float(score_cap))
    score = float(np.clip(score, 0.0, 1.0))
    pass_threshold = float(task.evaluation.pass_threshold or DEFAULT_PASS_THRESHOLD)
    passed = bool(gates_passed and score >= pass_threshold and result.skipped_reason is None)

    #: 本次任务实际参与计分的维度（未评的可选维度不在其中；``overall`` 是聚合分不算）。
    scored = sorted(dimensions)
    dimensions["overall"] = score
    metrics["dimensions"] = dimensions
    metrics["dimension_sources"] = sources
    metrics["dimensions_scored"] = scored
    metrics["hard_gates"] = gates
    metrics["hard_gates_passed"] = gates_passed
    metrics["mean_dimension_score"] = mean_dimension
    if notes:
        metrics["notes"] = notes
    details = dict(result.details or {})
    if record is not None:
        details.setdefault("record_stats", dict(record.stats.to_dict()))
    return EvaluationResult(
        task_id=result.task_id,
        evaluator=result.evaluator,
        metrics=metrics,
        primary_metric="overall",
        score=score,
        passed=passed,
        details=details,
        skipped_reason=result.skipped_reason,
    )


def clone_ground_truth(task: BenchmarkTask) -> dict[str, Any]:
    return copy.deepcopy(task.ground_truth or {})


def label_mask(asset: GaussianAsset, key: str, names: Sequence[str]) -> np.ndarray:
    """按 ``key``（如 ``material_region_ids_gt``）+ ``region_names_gt`` 取若干标签的并集。"""
    mask = np.zeros(asset.count, dtype=bool)
    for name in names:
        mask |= _label_mask_for(asset, key, name)
    return mask


def _label_mask_for(asset: GaussianAsset, key: str, name: str) -> np.ndarray:
    ids = asset.get(key)
    names = asset.get("region_names_gt", asset.get("region_names"))
    if ids is None or names is None:
        return np.zeros(asset.count, dtype=bool)
    name_list = [str(n) for n in np.asarray(names).reshape(-1)]
    idx = [i for i, n in enumerate(name_list) if n == name]
    if not idx:
        return np.zeros(asset.count, dtype=bool)
    return np.isin(np.asarray(ids), idx)


def selection_set(record: SessionRecord) -> np.ndarray | None:
    return extract_selection(record)


def diag_of(asset: GaussianAsset) -> float:
    xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(-1, 3)
    if xyz.size == 0:
        return 1.0
    return float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))


def boundary_value(pred: np.ndarray, gt: np.ndarray, coords: np.ndarray, *, tolerance: float | None = None) -> float:
    if tolerance is None:
        # 容差取物体尺度的 1%，与 Gaussian 半径同量级；固定像素容差在缩放过的资产上会失真。
        span = coords.max(axis=0) - coords.min(axis=0) if len(coords) else np.zeros(3)
        tolerance = max(float(np.mean(span)) * 0.01, 1e-6)
    try:
        return float(boundary_f1(pred.astype(np.int8), gt.astype(np.int8), coords=coords, tolerance=tolerance))
    except Exception:
        return region_iou(pred, gt)
