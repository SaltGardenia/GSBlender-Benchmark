"""统一指标实现（纯 numpy）。

约定（评测协议明确记录在 ``docs/evaluation_metrics.md``）：

* **Region IoU** ``I = |R_pred ∩ R_gt| / |R_pred ∪ R_gt|``，Gaussian 级。
  ``R_pred`` 与 ``R_gt`` 为空时 IoU 记为 1.0（两边都没选到，视为一致），
  只有一边为空记为 0.0。
* **Precision / Recall / F1**：``TP = |P ∩ G|``，``FP = |P - G|``，``FN = |G - P|``；
  ``P`` 或 ``G`` 为空的边界情况按同样规则处理（双空为 1，单空为 0）。
* **Boundary F1**：在 2D 高斯（或 2DGS 投影后）里先求区域的形态学边界再算
  precision/recall，容差 ``tolerance`` 像素。
* **Material MAE / RMSE**：**逐参数、逐通道**计算，绝不把三种参数混成一个数。
  Albedo 先展开为 3 个通道各算一次再取平均，并同时报告 ``albedo_mae_rgb``。
* **Unintended Modification Rate** ``UMR = |G_changed ∩ G_non-target| / |G_non-target|``，
  用编辑前后的 PBR 数组差异判定 ``G_changed``；同时报告 Target Modification Recall
  防止「什么都不改」策略刷低分。
* **PSNR**：在 ``[0,1]`` 浮点、给定 ``data_range`` 下计算，可选 ``mask`` 排除背景；
  颜色空间（sRGB / 线性）由调用方在 ``evaluation.options`` 中声明并写入报告。
* **SSIM**：11x11 高斯窗、``sigma=1.5``、``K1=0.01``、``K2=0.03``。
* **置信区间**：默认 t 分布的 95% CI（``n<2`` 时退化为 ``[-inf, inf]`` 语义的点估计）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

__all__ = [
    "MetricUnavailable",
    "METRIC_REGISTRY",
    "higher_is_better",
    "region_iou",
    "precision",
    "recall",
    "f1",
    "prf_counts",
    "boundary_mask",
    "boundary_f1",
    "selection_boundary_f1",
    "bbox_iou_3d",
    "object_count_accuracy",
    "spatial_relation_accuracy",
    "attribute_estimation_error",
    "material_mae",
    "material_rmse",
    "unintended_modification_rate",
    "target_modification_recall",
    "operation_success_rate",
    "task_completion_rate",
    "recovery_success_rate",
    "closed_loop_rate",
    "average_tool_calls",
    "average_completion_time",
    "observation_coverage",
    "view_efficiency",
    "information_gain",
    "uncertainty_reduction",
    "novel_lighting_psnr",
    "novel_lighting_ssim",
    "novel_view_psnr",
    "lpips_distance",
    "image_mae",
    "psnr",
    "ssim",
    "confidence_interval",
    "aggregate",
    "register_metric",
]


class MetricUnavailable(RuntimeError):
    """指标依赖缺失（例如未安装 torch 却要求 LPIPS）。"""


#: 指标注册表：名字 -> (函数, 是否越大越好)。报告与 Leaderboard 依赖它统一方向。
METRIC_REGISTRY: dict[str, tuple[Callable[..., Any], bool]] = {}


def register_metric(name: str, *, higher_is_better: bool = True) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        METRIC_REGISTRY[name] = (fn, higher_is_better)
        return fn

    return decorator


def higher_is_better(metric: str) -> bool:
    if metric in METRIC_REGISTRY:
        return METRIC_REGISTRY[metric][1]
    lowered = metric.lower()
    if any(tok in lowered for tok in ("mae", "rmse", "error", "umr", "unintended", "latency", "time", "cost")):
        return False
    return True


# ---------------------------------------------------------------------------
# Gaussian 级：集合指标
# ---------------------------------------------------------------------------


def _as_bool(values: Any) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(values, dtype=bool).reshape(-1)


def _as_index_set(values: Any, n: int | None = None) -> np.ndarray:
    if values is None:
        return np.zeros(0, dtype=np.int64)
    if isinstance(values, np.ndarray) and values.dtype == bool:
        return np.flatnonzero(values.reshape(-1))
    idx = np.asarray(values).reshape(-1)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(idx.astype(np.int64))


def prf_counts(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    return int(np.sum(pred & gt)), int(np.sum(pred & ~gt)), int(np.sum(~pred & gt))


@register_metric("region_iou")
def region_iou(pred: Any, gt: Any, n: int | None = None) -> float:
    p = _as_bool(pred)
    g = _as_bool(gt)
    if p is None or g is None:
        raise ValueError("region_iou requires both prediction and ground truth")
    if p.shape != g.shape:
        size = max(p.size, g.size) if n is None else n
        p = _reshape_to(p, size)
        g = _reshape_to(g, size)
    union = int(np.sum(p | g))
    if union == 0:
        return 1.0
    return float(np.sum(p & g)) / union


def _reshape_to(values: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros(size, dtype=bool)
    take = min(size, values.size)
    out[:take] = values[:take]
    return out


@register_metric("precision")
def precision(pred: Any, gt: Any) -> float:
    p = _as_bool(pred)
    g = _as_bool(gt)
    if p is None or g is None:
        raise ValueError("precision requires prediction and ground truth")
    tp, fp, _ = prf_counts(p, g)
    if tp + fp == 0:
        return 1.0 if int(np.sum(g)) == 0 else 0.0
    return tp / (tp + fp)


@register_metric("recall")
def recall(pred: Any, gt: Any) -> float:
    p = _as_bool(pred)
    g = _as_bool(gt)
    if p is None or g is None:
        raise ValueError("recall requires prediction and ground truth")
    tp, _, fn = prf_counts(p, g)
    if tp + fn == 0:
        return 1.0 if int(np.sum(p)) == 0 else 0.0
    return tp / (tp + fn)


@register_metric("f1")
def f1(pred: Any, gt: Any) -> float:
    p = precision(pred, gt)
    r = recall(pred, gt)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def _union_of(pairs: Sequence[tuple[np.ndarray, np.ndarray]], n: int) -> tuple[np.ndarray, np.ndarray]:
    pred = np.zeros(n, dtype=bool)
    gt = np.zeros(n, dtype=bool)
    for p, g in pairs:
        pred |= _reshape_to(_as_index_bool(p, n), n)
        gt |= _reshape_to(_as_index_bool(g, n), n)
    return pred, gt


def _as_index_bool(values: Any, n: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == bool and arr.size == n:
        return arr.reshape(-1)
    out = np.zeros(n, dtype=bool)
    idx = arr.astype(np.int64).reshape(-1)
    if idx.size:
        idx = idx[(idx >= 0) & (idx < n)]
        out[idx] = True
    return out


# ---------------------------------------------------------------------------
# Gaussian 级：边界
# ---------------------------------------------------------------------------


def boundary_mask(ci: np.ndarray, cj: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """在 ``grid[start:end] = point_index`` 的栅格上求区域边界（4 邻域内有异类即为边界）。"""
    h, w = grid.shape
    result: set[int] = set()
    for dy, dx in ((0, 1), (1, 0)):
        a = grid[0 : h - dy or h, 0 : w - dx or w] if (dy or dx) else grid
        b = grid[dy:, dx:] if (dy or dx) else grid
        valid = (a >= 0) & (b >= 0)
        diff = valid & (a != b)
        ys, xs = np.nonzero(diff)
        for y, x in zip(ys, xs):
            ga, gb = int(a[y, x]), int(b[y, x])
            if ga >= 0:
                result.add(ga)
            if gb >= 0:
                result.add(gb)
    del ci, cj
    return np.asarray(sorted(result), dtype=np.int64)


@register_metric("boundary_f1")
def boundary_f1(
    pred_mask: Any,
    gt_mask: Any,
    coords: Any | None = None,
    *,
    tolerance: float = 1.0,
    resolution: int | None = None,
) -> float:
    """区域边界识别准确率。

    算法：
    1. 在 kNN 邻接图上求「区域边界点」——掩码内、邻居中有掩码外的点；
    2. 两边边界点之间做距离匹配，容差 ``tolerance`` 内即算命中；
    3. 对 precision（预测边界中命中比例）与 recall（GT 边界被命中比例）取 F1。

    ``coords`` 为该资产 Gaussian 的坐标 (N, 2/3)，是必需参数：没有几何就无法定义边界。
    """
    pred = _as_bool(pred_mask)
    gt = _as_bool(gt_mask)
    if pred is None or gt is None:
        raise ValueError("boundary_f1 requires masks")
    if coords is None:
        raise ValueError("boundary_f1 requires 'coords' (N x 2/3) to extract region boundaries")
    coords_arr = np.asarray(coords, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] < 2:
        raise ValueError("coords must be (N, 2) or (N, 3)")
    n = coords_arr.shape[0]
    pred = pred[:n]
    gt = gt[:n]
    gt_boundary = _region_boundary_points(coords_arr, gt.astype(np.int64))
    pred_boundary = _region_boundary_points(coords_arr, pred.astype(np.int64))
    if pred_boundary.size == 0 and gt_boundary.size == 0:
        return 1.0
    if pred_boundary.size == 0 or gt_boundary.size == 0:
        return 0.0
    tol = max(float(tolerance), 1e-9)
    pa = coords_arr[pred_boundary]
    gb = coords_arr[gt_boundary]
    hits_pred = _points_within(pa, gb, tol)
    hits_gt = _points_within(gb, pa, tol)
    p = float(hits_pred.mean())
    r = float(hits_gt.mean())
    return 0.0 if p + r == 0 else float(2 * p * r / (p + r))


def _points_within(query: np.ndarray, reference: np.ndarray, tolerance: float) -> np.ndarray:
    """返回每个 query 点在 tolerance 内是否存在 reference 点。

    Naive 版本是 ``O(Q*R)`` 的两两距离矩阵；生产资产（≥26 万 Gaussian）的
    边界点动辄上万，会直接吃掉几 GB 内存。这里按 tolerance 做空间哈希，
    只检查相邻 27（2D 为 9）个格子；小规模数据仍走精确的向量化路径。
    """
    if query.size == 0 or reference.size == 0:
        return np.zeros(len(query), dtype=bool)
    if len(query) * len(reference) <= 1_000_000:
        diff = query[:, None, :] - reference[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2)).min(axis=1) <= tolerance

    # 可选加速：scipy 已安装时用 KD-tree；未安装时下面的空间哈希完全等价。
    try:
        from scipy.spatial import cKDTree  # type: ignore

        distances, _ = cKDTree(reference).query(query, k=1, distance_upper_bound=tolerance)
        return np.isfinite(distances)
    except ImportError:
        pass

    cell = max(float(tolerance), 1e-12)
    cells = np.floor(reference / cell).astype(np.int64)
    grid: dict[tuple[int, ...], list[np.ndarray]] = {}
    for key, point in zip(map(tuple, cells), reference):
        grid.setdefault(key, []).append(point)
    buckets = {key: np.asarray(points, dtype=np.float64) for key, points in grid.items()}
    offsets = np.array(list(np.ndindex(*(3,) * reference.shape[1])), dtype=np.int64) - 1
    hits = np.zeros(len(query), dtype=bool)
    for i, point in enumerate(query):
        base = np.floor(point / cell).astype(np.int64)
        for offset in offsets:
            bucket = buckets.get(tuple((base + offset).tolist()))
            if bucket is None:
                continue
            if np.any(np.sqrt(np.sum((bucket - point) ** 2, axis=1)) <= tolerance):
                hits[i] = True
                break
    return hits


def _region_boundary_points(coords: np.ndarray, labels: np.ndarray, k: int = 8) -> np.ndarray:
    """用 kNN 邻接判定区域边界：邻居中至少一个标签不同的点即为边界点。

    标签 0/1 表示「不在区域 / 在区域」，因此边界点就是邻居里混有另一类的点。
    小数据走精确的稠密 kNN；生产规模（上万点）改用 KD-tree / 空间格，
    避免构造 ``N×N`` 邻接矩阵（26 万点需要 65 GB）。
    """
    labels = np.asarray(labels).reshape(-1)
    idx = np.arange(labels.shape[0])
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    if idx.size <= 3 or coords.shape[1] < 2:
        return idx
    if idx.size <= 4000:
        from ..graph import knn_connectivity  # 延迟导入，避免 metrics <-> graph 循环

        adj, _ = knn_connectivity(coords[idx], k=min(k, idx.size - 1))
        sub = labels[idx]
        boundary_flags = np.array([np.any(sub[adj[i]] != sub[i]) for i in range(sub.shape[0])])
        return idx[boundary_flags]

    sub = labels[idx]
    try:
        from scipy.spatial import cKDTree  # type: ignore

        neighbours = cKDTree(coords[idx]).query(coords[idx], k=min(k, idx.size - 1))[1]
        boundary_flags = np.any(sub[neighbours] != sub[:, None], axis=1)
        return idx[boundary_flags]
    except ImportError:
        pass

    # 无 scipy 时的近似：按平均间距建空间格，检查相邻格中是否有不同标签。
    # 边界点只会被“多标”而不会被“漏标”，适合作为大资产上的兜底。
    xyz = np.asarray(coords[idx], dtype=np.float64)
    span = np.ptp(xyz, axis=0)
    volume = float(np.prod(np.maximum(span, 1e-9)))
    spacing = (volume / max(len(idx), 1)) ** (1.0 / xyz.shape[1])
    cell = max(spacing * 2.0, 1e-9)
    keys = np.floor(xyz / cell).astype(np.int64)
    buckets: dict[tuple[int, ...], list[int]] = {}
    for point, key in enumerate(map(tuple, keys)):
        buckets.setdefault(key, []).append(point)
    offsets = np.array(list(np.ndindex(*(3,) * xyz.shape[1])), dtype=np.int64) - 1
    flags = np.zeros(len(idx), dtype=bool)
    for point, key in enumerate(map(tuple, keys)):
        for offset in offsets:
            neighbours = buckets.get(tuple((np.asarray(key) + offset).tolist()))
            if neighbours is None:
                continue
            if np.any(sub[neighbours] != sub[point]):
                flags[point] = True
                break
    return idx[flags]


@register_metric("selection_boundary_f1")
def selection_boundary_f1(pred_mask: Any, gt_mask: Any, coords: Any, **kwargs: Any) -> float:
    return boundary_f1(pred_mask, gt_mask, coords, **kwargs)


# ---------------------------------------------------------------------------
# 理解类指标
# ---------------------------------------------------------------------------


@register_metric("bbox_iou_3d")
def bbox_iou_3d(box_a: Sequence[float] | Any, box_b: Sequence[float] | Any) -> float:
    """3D 轴对齐包围盒 IoU，输入为 ``[xmin, ymin, zmin, xmax, ymax, zmax]``。"""
    a = np.asarray(box_a, dtype=np.float64).reshape(6)
    b = np.asarray(box_b, dtype=np.float64).reshape(6)
    inter_min = np.maximum(a[:3], b[:3])
    inter_max = np.minimum(a[3:], b[3:])
    extents = np.clip(inter_max - inter_min, 0.0, None)
    inter = float(np.prod(extents))
    vol_a = float(np.prod(np.clip(a[3:] - a[:3], 0.0, None)))
    vol_b = float(np.prod(np.clip(b[3:] - b[:3], 0.0, None)))
    union = vol_a + vol_b - inter
    if union <= 0:
        return 1.0 if vol_a == vol_b == 0 else 0.0
    return inter / union


@register_metric("object_count_accuracy")
def object_count_accuracy(predicted: int, gt: int) -> float:
    if gt == 0:
        return 1.0 if predicted == 0 else 0.0
    return max(0.0, 1.0 - abs(float(predicted) - float(gt)) / float(gt))


@register_metric("spatial_relation_accuracy")
def spatial_relation_accuracy(predicted: Iterable[str], gt: Iterable[str]) -> float:
    pred = {str(p).lower() for p in predicted}
    truth = {str(g).lower() for g in gt}
    if not truth:
        return 1.0 if not pred else 0.0
    return len(pred & truth) / len(pred | truth)


@register_metric("attribute_estimation_error")
def attribute_estimation_error(predicted: Any, gt: Any) -> float:
    a = np.asarray(predicted, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: predicted {a.shape} vs gt {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.mean(np.abs(a - b)))


# ---------------------------------------------------------------------------
# 材料指标
# ---------------------------------------------------------------------------

MATERIAL_PARAMS = ("albedo", "roughness", "metallic")


def _material_values(container: Any, name: str, n: int | None) -> np.ndarray | None:
    """从 dict / GaussianAsset / GroundTruthView 中取出指定参数。"""
    if container is None:
        return None
    if isinstance(container, dict):
        value = container.get(name)
        if value is None:
            value = container.get(f"{name}_gt") if name != "albedo" else container.get("albedo_gt", container.get("base_color"))
    else:
        getter = getattr(container, "get", None)
        value = getter(name) if getter else None
        if value is None and hasattr(container, "material_gt"):
            mt = container.material_gt()
            value = mt.get(f"{name}_gt")
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if n is not None and arr.ndim == 2 and arr.shape[0] >= n:
        arr = arr[:n]
    return arr


def _is_container(value: Any) -> bool:
    """是否为「含多个参数的容器」（dict / 资产 / GT 视图），而不是单个数组。"""
    if isinstance(value, dict):
        return True
    return hasattr(value, "get") and hasattr(value, "array_names")


def _align(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if pred.shape != gt.shape:
        if pred.size == gt.size:
            pred = pred.reshape(gt.shape)
        elif pred.ndim == 1 and gt.ndim == 2 and gt.shape[1] == 1:
            pred = pred.reshape(-1, 1)
        elif gt.ndim == 1 and pred.ndim == 2 and pred.shape[1] == 1:
            gt = gt.reshape(-1, 1)
        else:
            raise ValueError(f"shape mismatch: predicted {pred.shape} vs gt {gt.shape}")
    if mask is not None:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.size != pred.shape[0]:
            raise ValueError("mask length does not match material arrays")
        pred = pred[m]
        gt = gt[m]
    return pred, gt


@register_metric("material_mae", higher_is_better=False)
def material_mae(
    predicted: Any,
    gt: Any,
    *,
    param: str | None = None,
    mask: Any | None = None,
) -> float | dict[str, float]:
    """材料平均绝对误差。

    * ``param`` 给定：只算该参数（albedo 为 N x 3，按通道平均）。
    * ``param=None`` 且输入是 dict / 资产：返回 ``{"albedo": .., "roughness": .., "metallic": ..}``，
      **不做跨参数平均**；``albedo`` 是三个通道的平均 MAE，另附 ``albedo_rgb`` 列表。
    """
    if param is not None:
        pred = _material_values(predicted, param, None) if _is_container(predicted) else np.asarray(predicted, dtype=np.float64)
        truth = _material_values(gt, param, None) if _is_container(gt) else np.asarray(gt, dtype=np.float64)
        if pred is None or truth is None:
            raise MetricUnavailable(f"parameter '{param}' not available on both sides")
        pred, truth = _align(pred, truth, mask)
        if pred.size == 0:
            return 0.0
        return float(np.mean(np.abs(pred - truth)))

    out: dict[str, Any] = {}
    for name in MATERIAL_PARAMS:
        pred = _material_values(predicted, name, None)
        truth = _material_values(gt, name, None)
        if pred is None or truth is None:
            continue
        pred, truth = _align(pred, truth, mask)
        if pred.size == 0:
            continue
        if name == "albedo":
            per_channel = np.mean(np.abs(pred - truth), axis=0)
            out["albedo"] = float(np.mean(per_channel))
            out["albedo_rgb"] = [float(v) for v in np.atleast_1d(per_channel)]
        else:
            out[name] = float(np.mean(np.abs(pred - truth)))
    if not out:
        raise MetricUnavailable("no common material parameters to compare")
    return out


@register_metric("material_rmse", higher_is_better=False)
def material_rmse(
    predicted: Any,
    gt: Any,
    *,
    params: Sequence[str] = MATERIAL_PARAMS,
    mask: Any | None = None,
) -> dict[str, Any]:
    """多参数联合误差。

    ``rmse`` 为所有参与参数（已各自归一化到 [0,1]）拼接后的统一 RMSE，
    ``per_param`` 给出各参数单独的 RMSE。
    """
    per_param: dict[str, float] = {}
    pred_all: list[np.ndarray] = []
    gt_all: list[np.ndarray] = []
    for name in params:
        pred = _material_values(predicted, name, None)
        truth = _material_values(gt, name, None)
        if pred is None or truth is None:
            continue
        pred, truth = _align(pred, truth, mask)
        if pred.size == 0:
            continue
        per_param[name] = float(np.sqrt(np.mean((pred - truth) ** 2)))
        pred_all.append(pred.reshape(-1))
        gt_all.append(truth.reshape(-1))
    if not per_param:
        raise MetricUnavailable("no common material parameters to compare")
    pf = np.concatenate(pred_all)
    gf = np.concatenate(gt_all)
    return {"rmse": float(np.sqrt(np.mean((pf - gf) ** 2))), "per_param": per_param}


# ---------------------------------------------------------------------------
# 编辑安全
# ---------------------------------------------------------------------------


@register_metric("umr", higher_is_better=False)
def unintended_modification_rate(changed_mask: Any, non_target_mask: Any) -> float:
    changed = _as_bool(changed_mask)
    non_target = _as_bool(non_target_mask)
    if changed is None or non_target is None:
        raise ValueError("unintended_modification_rate requires changed and non-target masks")
    denom = int(np.sum(non_target))
    if denom == 0:
        return 0.0
    return float(np.sum(changed & non_target)) / denom


@register_metric("target_modification_recall")
def target_modification_recall(changed_mask: Any, target_mask: Any) -> float:
    changed = _as_bool(changed_mask)
    target = _as_bool(target_mask)
    if changed is None or target is None:
        raise ValueError("target_modification_recall requires changed and target masks")
    denom = int(np.sum(target))
    if denom == 0:
        return 1.0
    return float(np.sum(changed & target)) / denom


# ---------------------------------------------------------------------------
# 运行级指标
# ---------------------------------------------------------------------------


@register_metric("osr")
def operation_success_rate(successful: int, attempted: int) -> float:
    if attempted <= 0:
        return 1.0
    return min(1.0, max(0.0, successful / attempted))


@register_metric("tcr")
def task_completion_rate(completed: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return completed / total


@register_metric("rsr")
def recovery_success_rate(recovered: int, recoverable: int) -> float:
    """无可恢复失败时记为 ``NaN``（不适用），避免「不犯错」被当成「恢复满分」。"""
    if recoverable <= 0:
        return float("nan")
    return recovered / recoverable


@register_metric("closed_loop_rate")
def closed_loop_rate(
    n_tasks: int,
    *,
    n_rendered: int,
    n_mutated: int,
    n_reverted: int,
) -> float:
    """闭环率：既做过渲染验证、又在修改后回退/重试过的任务比例。"""
    if n_tasks <= 0:
        return 0.0
    return min(1.0, n_reverted / max(n_mutated, 1)) * min(1.0, n_rendered / max(n_tasks, 1) * 3.0) if n_mutated else 0.0


@register_metric("avg_tool_calls", higher_is_better=False)
def average_tool_calls(counts: Sequence[int]) -> float:
    values = [c for c in counts if c is not None]
    if not values:
        return 0.0
    return float(np.mean(values))


@register_metric("avg_completion_time", higher_is_better=False)
def average_completion_time(times: Sequence[float]) -> float:
    values = [t for t in times if t is not None]
    if not values:
        return 0.0
    return float(np.mean(values))


@register_metric("observation_coverage")
def observation_coverage(
    observed_directions: Sequence[Sequence[float]],
    *,
    n_bins: int = 8,
    max_observations: int | None = None,
) -> float:
    """视角覆盖率：把观察方向投影到球面 ``n_bins x n_bins`` 的经纬网格，统计非空格。"""
    dirs = [np.asarray(d, dtype=np.float64).reshape(-1) for d in observed_directions if d is not None]
    dirs = [d for d in dirs if d.size >= 2]
    if not dirs:
        return 0.0
    points = np.array([d[:2] if d.size == 2 else _normalize_dir(d) for d in dirs])
    if points.shape[1] == 3:
        lon = np.arctan2(points[:, 1], points[:, 0])
        lat = np.arcsin(np.clip(points[:, 2], -1, 1))
    else:
        lon = points[:, 0]
        lat = points[:, 1]
    bi = np.clip(((lon + np.pi) / (2 * np.pi) * n_bins).astype(int), 0, n_bins - 1)
    bj = np.clip(((lat + np.pi / 2) / np.pi * n_bins).astype(int), 0, n_bins - 1)
    visited = set(zip(bi.tolist(), bj.tolist()))
    return len(visited) / (n_bins * n_bins)


def _normalize_dir(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])


@register_metric("view_efficiency")
def view_efficiency(
    *,
    information_gain: float,
    observations: int,
    reference_observations: int | None = None,
) -> float:
    """View Efficiency = 信息增益 / 观察次数，并按参考次数归一化到 [0, 1] 附近。"""
    if observations <= 0:
        return 0.0
    eff = float(information_gain) / float(observations)
    if reference_observations and reference_observations > 0:
        eff = eff * (reference_observations / max(observations, 1))
    return float(max(0.0, min(1.0, eff)))


@register_metric("information_gain")
def information_gain(renders: Sequence[np.ndarray], *, threshold: float = 1e-3) -> float:
    """以相邻渲染的差异度衡量每次新观察带来的信息量（归一化差异均值之和）。"""
    total = 0.0
    count = 0
    for prev, cur in zip(renders, renders[1:]):
        a = np.asarray(prev, dtype=np.float64)
        b = np.asarray(cur, dtype=np.float64)
        if a.shape != b.shape:
            continue
        total += float(np.mean(np.abs(a - b)))
        count += 1
    if count == 0:
        return 0.0
    return min(1.0, total / count / max(threshold, 1e-9))


@register_metric("uncertainty_reduction")
def uncertainty_reduction(baseline: float, after: float) -> float:
    if baseline <= 0:
        return 0.0
    return max(0.0, min(1.0, (baseline - after) / baseline))


# ---------------------------------------------------------------------------
# 图像指标
# ---------------------------------------------------------------------------


def _to_float_image(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
    else:
        arr = arr.astype(np.float64)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _match_shapes(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.shape == b.shape:
        return a, b
    if a.ndim == 3 and b.ndim == 3 and a.shape[:2] == b.shape[:2]:
        h, w = a.shape[:2]
        a = a.reshape(h, w, -1)[..., :1] if a.shape[2] == 1 else a
        b = b.reshape(h, w, -1)[..., :1] if b.shape[2] == 1 else b
        if a.shape[2] != b.shape[2]:
            raise ValueError(f"channel mismatch: {a.shape} vs {b.shape}")
        return a, b
    raise ValueError(f"image shape mismatch: {a.shape} vs {b.shape}")


def _apply_mask(a: np.ndarray, b: np.ndarray, mask: Any | None) -> tuple[np.ndarray, np.ndarray]:
    if mask is None:
        return a, b
    m = _as_bool(mask)
    assert m is not None
    if m.ndim == 2 and m.shape == a.shape[:2]:
        if a.ndim == 3:
            per_pixel = a[m].reshape(-1)
            return per_pixel, b[m].reshape(-1)
        return a[m], b[m]
    flat = m.reshape(-1)
    if flat.size == a.size:
        return a.reshape(-1)[flat], b.reshape(-1)[flat]
    if a.ndim == 3 and flat.size == a.shape[0] * a.shape[1]:
        expanded = np.repeat(flat, a.shape[2])
        return a.reshape(-1)[expanded], b.reshape(-1)[expanded]
    raise ValueError("mask shape does not match image")


@register_metric("psnr")
def psnr(a: Any, b: Any, *, data_range: float = 1.0, mask: Any | None = None) -> float:
    x, y = _match_shapes(_to_float_image(a), _to_float_image(b))
    x, y = _apply_mask(x, y, mask)
    if x.size == 0:
        return float("nan")
    mse = float(np.mean((x - y) ** 2))
    if mse == 0:
        return float("inf")
    return float(10.0 * math.log10((float(data_range) ** 2) / mse))


def novel_lighting_psnr(a: Any, b: Any, **kwargs: Any) -> float:
    return psnr(a, b, **kwargs)


def novel_view_psnr(a: Any, b: Any, **kwargs: Any) -> float:
    return psnr(a, b, **kwargs)


register_metric("psnr")(psnr)
register_metric("novel_lighting_psnr")(novel_lighting_psnr)
register_metric("novel_view_psnr")(novel_view_psnr)


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    return np.outer(g, g)


def _filter_valid(img: np.ndarray, window: np.ndarray) -> np.ndarray:
    size = window.shape[0]
    pad = size // 2
    out = np.zeros_like(img, dtype=np.float64)
    h, w = img.shape[:2]
    padded = np.pad(img.astype(np.float64), ((pad, pad), (pad, pad)), mode="edge")
    for y in range(h):
        for x in range(w):
            patch = padded[y : y + size, x : x + size]
            out[y, x] = float(np.sum(patch * window))
    return out


@register_metric("ssim")
def ssim(a: Any, b: Any, *, data_range: float = 1.0, mask: Any | None = None, k1: float = 0.01, k2: float = 0.03) -> float:
    x, y = _match_shapes(_to_float_image(a), _to_float_image(b))
    if x.ndim == 3:
        if x.shape[2] == 1:
            x, y = x[..., 0], y[..., 0]
        else:
            return float(
                np.mean([ssim(x[..., c], y[..., c], data_range=data_range, mask=mask, k1=k1, k2=k2) for c in range(x.shape[2])])
            )
    if mask is not None:
        m = _as_bool(mask)
        if m is not None and m.shape == x.shape:
            x, y = x[m], y[m]
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    window = _gaussian_window()
    if min(x.shape) < window.shape[0]:
        # 小图退化为全局统计量
        ux, uy = x.mean(), y.mean()
        vx, vy = x.var(), y.var()
        cxy = np.mean((x - ux) * (y - uy))
        s = ((2 * ux * uy + c1) * (2 * cxy + c2)) / ((ux**2 + uy**2 + c1) * (vx + vy + c2))
        return float(s)
    ux = _filter_valid(x, window)
    uy = _filter_valid(y, window)
    uxx = _filter_valid(x * x, window)
    uyy = _filter_valid(y * y, window)
    uxy = _filter_valid(x * y, window)
    vx = uxx - ux * ux
    vy = uyy - uy * uy
    cxy = uxy - ux * uy
    num = (2 * ux * uy + c1) * (2 * cxy + c2)
    den = (ux**2 + uy**2 + c1) * (vx + vy + c2)
    s_map = num / den
    pad = window.shape[0] // 2
    inner = s_map[pad:-pad, pad:-pad] if min(s_map.shape) > 2 * pad else s_map
    return float(np.mean(inner))


def novel_lighting_ssim(a: Any, b: Any, **kwargs: Any) -> float:
    return ssim(a, b, **kwargs)


register_metric("ssim")(ssim)
register_metric("novel_lighting_ssim")(novel_lighting_ssim)


@register_metric("lpips", higher_is_better=False)
def lpips_distance(
    a: Any,
    b: Any,
    *,
    net: str = "alex",
    version: str = "0.1",
    device: str = "cpu",
    mask: Any | None = None,
) -> float:
    """LPIPS 距离。必须显式指定网络（``alex``/``vgg``），并写入报告。"""
    try:
        import lpips  # type: ignore
        import torch
    except ImportError as exc:  # pragma: no cover - 取决于可选依赖
        raise MetricUnavailable(
            "LPIPS requires the optional 'lpips' extra (torch + lpips): pip install -e .[lpips]"
        ) from exc
    x, y = _match_shapes(_to_float_image(a), _to_float_image(b))
    if x.ndim == 2:
        x = x[..., None]
        y = y[..., None]
    if x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2)
        y = np.repeat(y, 3, axis=2)
    tx = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32) * 2 - 1).to(device)
    ty = torch.from_numpy(y.transpose(2, 0, 1)[None].astype(np.float32) * 2 - 1).to(device)
    model = lpips.LPIPS(net=net, version=version).to(device)
    with torch.no_grad():
        value = model(tx, ty)
    return float(value.reshape(-1).mean().item())


def novel_lighting_lpips(a: Any, b: Any, **kwargs: Any) -> float:
    return lpips_distance(a, b, **kwargs)


register_metric("novel_lighting_lpips")(novel_lighting_lpips)


@register_metric("image_mae", higher_is_better=False)
def image_mae(a: Any, b: Any, *, mask: Any | None = None) -> float:
    x, y = _match_shapes(_to_float_image(a), _to_float_image(b))
    x, y = _apply_mask(x, y, mask)
    if x.size == 0:
        return float("nan")
    return float(np.mean(np.abs(x - y)))


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------


def _student_t_975(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
        40: 2.021, 60: 2.000, 120: 1.980,
    }
    if df in table:
        return table[df]
    keys = sorted(table)
    for k in keys:
        if df < k:
            return table[k]
    return 1.960


@register_metric("confidence_interval")
def confidence_interval(values: Sequence[float], *, level: float = 0.95) -> dict[str, Any]:
    """均值与置信区间。忽略 NaN；``n < 2`` 时 CI 为 ``(None, None)`` 并标记 ``insufficient``。"""
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None, "level": level, "insufficient": True}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n < 2:
        return {"n": n, "mean": mean, "std": 0.0, "ci_low": None, "ci_high": None, "level": level, "insufficient": True}
    t = _student_t_975(n - 1) if abs(level - 0.95) < 1e-9 else 1.960
    half = t * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": std / math.sqrt(n),
        "ci_low": mean - half,
        "ci_high": mean + half,
        "level": level,
        "insufficient": False,
    }


def aggregate(values: Iterable[float], *, weights: Iterable[float] | None = None, ci_level: float = 0.95) -> dict[str, Any]:
    """加权均值 + 置信区间（置信区间始终按未加权样本计算并注明）。"""
    vals = [v for v in values if v is not None]
    stats = confidence_interval([float(v) for v in vals if not (isinstance(v, float) and math.isnan(v))], level=ci_level)
    if weights is None:
        stats["weighted_mean"] = stats.get("mean")
    else:
        w = np.asarray(list(weights), dtype=np.float64)
        v = np.asarray([float(x) if x is not None else np.nan for x in vals], dtype=np.float64)
        keep = ~np.isnan(v)
        if keep.any() and w[keep].sum() > 0:
            stats["weighted_mean"] = float(np.sum(v[keep] * w[keep]) / np.sum(w[keep]))
        else:
            stats["weighted_mean"] = None
    stats["missing"] = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
    return stats
