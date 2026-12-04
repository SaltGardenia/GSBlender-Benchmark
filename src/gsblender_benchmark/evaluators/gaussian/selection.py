"""Gaussian 级指标：区域选择/材料/几何的精确评测。

四个子评测器对应开发清单 §2.2、§3.1、§3.3 与 §3.4：

* :class:`GaussianSelectionEvaluator` —— 「找出所有位于……的 Gaussian」类任务。
* :class:`AttributeEstimationEvaluator` —— 属性统计/查询类任务（均值、分位数、计数）。
* :class:`GeometryEditEvaluator` —— 平移/旋转/缩放/删除/复制的正确性与副作用。
* :class:`EditingSafetyEvaluator` —— 非目标区域是否被改动的安全判定（可复用）。

Agent 的作答协议（统一格式，写入文档）：

.. code-block:: json

    {"action": "select", "arguments": {"indices": [1, 5, 9]}}

或直接 ``{"selected_gaussians": [..]}``。允许的 action：``select`` / ``query`` /
``count`` / ``estimate`` / ``transform`` / ``finish`` / ``answer`` / ``noop`` 等，
Evaluator 只关心提取出的 **目标 Gaussian 集合** 与 **数值答案**。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset, GroundTruthView, is_gt_key
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult, EvaluatorSkipped
from ..metrics import (
    boundary_f1,
    precision,
    recall,
    region_iou,
    target_modification_recall,
    unintended_modification_rate,
)

__all__ = [
    "GaussianSelectionEvaluator",
    "AttributeEstimationEvaluator",
    "GeometryEditEvaluator",
    "EditingSafetyEvaluator",
    "extract_selection",
    "parse_answer",
    "session_changed_mask",
]

SELECTION_ACTIONS = frozenset(
    {"select", "select_by_region_name", "select_by_bbox", "select_by_threshold", "select_connected", "select_by_mask"}
)


def parse_answer(record: SessionRecord) -> dict[str, Any]:
    """把 Agent 的最终输出规整成统一结构（同时保留原始输出）。"""
    out = record.final_output
    parsed: dict[str, Any] = {"raw": out}
    if out is None:
        return parsed
    if isinstance(out, str):
        import json

        try:
            out = json.loads(out)
        except json.JSONDecodeError:
            parsed["text"] = out
            return parsed
    if isinstance(out, dict):
        parsed.update(out)
        if "answer" in out and isinstance(out["answer"], dict):
            for key, value in out["answer"].items():
                parsed.setdefault(key, value)
        action = out.get("action", parsed.get("action"))
        if action is not None:
            parsed.setdefault("action", action)
        arguments = out.get("arguments") or {}
        if isinstance(arguments, dict):
            for key in ("indices", "selected_gaussians", "selection", "count", "value", "values", "estimate", "transform"):
                if key in arguments and key not in parsed:
                    parsed[key] = arguments[key]
    return parsed


def extract_selection(record: SessionRecord, *, use_last_selection: bool = True) -> np.ndarray | None:
    """从最终输出或最后一次选择中取出 Agent 选中的 Gaussian 下标。"""
    parsed = parse_answer(record)
    for key in ("selected_gaussians", "indices", "selection"):
        value = parsed.get(key)
        if value is not None:
            return np.asarray(value, dtype=np.int64).reshape(-1)
    if use_last_selection and record.selections:
        last = record.selections[-1]
        if last is not None:
            return np.asarray(last, dtype=np.int64).reshape(-1)
    return None


def _region_mask(task: BenchmarkTask, asset: GaussianAsset, name: str) -> np.ndarray:
    """按名字取 GT 区域掩码：优先任务内 ``ground_truth.regions``，其次资产 ``*_gt`` 标签。"""
    regions = (task.ground_truth or {}).get("regions") or {}
    if name in regions:
        spec = regions[name]
        if isinstance(spec, dict) and "indices" in spec:
            mask = np.zeros(asset.count, dtype=bool)
            idx = np.asarray(spec["indices"], dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < asset.count)]
            mask[idx] = True
            return mask
        if isinstance(spec, dict) and "label" in spec:
            return _label_mask(asset, str(spec["label"]))
        if isinstance(spec, (list, tuple)):
            mask = np.zeros(asset.count, dtype=bool)
            idx = np.asarray(spec, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < asset.count)]
            mask[idx] = True
            return mask
    return _label_mask(asset, name)


def _label_mask(asset: GaussianAsset, label: str) -> np.ndarray:
    """在 ``region_ids_gt`` + ``region_names_gt``（或 ``region_ids``/``region_names``）上按名字匹配。"""
    for ids_key, names_key in (("region_ids_gt", "region_names_gt"), ("region_ids", "region_names")):
        ids = asset.get(ids_key)
        names = asset.get(names_key)
        if ids is None or names is None:
            continue
        name_list = [str(n) for n in np.asarray(names).reshape(-1)]
        matching = [i for i, n in enumerate(name_list) if n == label]
        if not matching:
            continue
        return np.isin(np.asarray(ids), matching)
    return np.zeros(asset.count, dtype=bool)


def session_changed_mask(
    record: SessionRecord,
    *,
    arrays: tuple[str, ...] = ("albedo", "roughness", "metallic"),
    tol: float = 1e-6,
    align: str = "index",
) -> np.ndarray:
    """对比会话前后快照，返回发生变化的 Gaussian 掩码（只比较给定数组）。

    ``align="index"``：按下标比较（默认，适合不改数量的编辑）。
    ``align="identity"``：按 ``xyz`` 内容匹配，因此只平移/缩放/删除部分 Gaussian
    时，未涉及的 Gaussian 不会被误判为「被修改」——几何编辑与 UMR 必须用这个模式。
    """
    before = record.initial_snapshot
    after = record.final_snapshot
    xyz_before = np.asarray(before["xyz"])
    xyz_after = np.asarray(after["xyz"])
    n_before = int(xyz_before.shape[0])
    if align == "identity":
        return _identity_changed_mask(record, arrays=arrays, tol=tol)
    n = min(n_before, int(xyz_after.shape[0]))
    changed = np.zeros(n, dtype=bool)
    structure_changed = n_before != int(xyz_after.shape[0])
    for key in arrays:
        a = before.get(key)
        b = after.get(key)
        if a is None or b is None:
            continue
        a = np.asarray(a).reshape(int(np.asarray(a).shape[0]), -1)[:n]
        b = np.asarray(b).reshape(int(np.asarray(b).shape[0]), -1)[:n]
        changed |= np.any(np.abs(a.astype(np.float64) - b.astype(np.float64)) > tol, axis=1)
    if structure_changed and n > 0:
        changed[:] = True
    return changed


def _identity_changed_mask(record: SessionRecord, *, arrays: tuple[str, ...], tol: float) -> np.ndarray:
    """把「剩余 Gaussian」与其原始身份对齐，再判定是否被修改。

    身份定义：物理位置未变的 Gaussian 视为同一对象（编辑的场景以平移/缩放为主，
    只按位置无法区分被移动的点与没动的点，因此位置失效时按下标对齐——
    这样「把把手平移 0.1」不会被误判成「把手和壶身都被改」）。
    """
    before = record.initial_snapshot
    after = record.final_snapshot
    xyz0 = np.asarray(before["xyz"], dtype=np.float64)
    xyz1 = np.asarray(after["xyz"], dtype=np.float64)
    n_before = xyz0.shape[0]
    n_after = xyz1.shape[0]
    identity = np.arange(n_after, dtype=np.int64)
    matched = np.full(n_after, False, dtype=bool)
    if n_after and n_before and xyz0.shape[1:] == xyz1.shape[1:] == (3,):
        key0 = np.round(xyz0, 6)
        key1 = np.round(xyz1, 6)
        position_index: dict[tuple[float, float, float], int] = {}
        for idx, key in enumerate(map(tuple, key0)):
            position_index.setdefault(key, idx)
        for j, key in enumerate(map(tuple, key1)):
            i = position_index.get(key)
            if i is not None:
                identity[j] = i
                matched[j] = True
    changed = np.zeros(n_after, dtype=bool)
    for j in range(n_after):
        i = int(identity[j])
        if not matched[j]:
            # 位置找不到对应：若下标仍在原范围内则按下标比较，否则视为新增
            if j >= n_before:
                changed[j] = True
                continue
            i = j
        if i >= n_before:
            changed[j] = True
            continue
        if _arrays_differ(before, after, i, j, arrays, tol):
            changed[j] = True
    return changed


def _arrays_differ(before: dict[str, Any], after: dict[str, Any], i: int, j: int, arrays: tuple[str, ...], tol: float) -> bool:
    for key in arrays:
        a = before.get(key)
        b = after.get(key)
        if a is None or b is None:
            if a is not b:
                return True
            continue
        a = np.asarray(a)
        b = np.asarray(b)
        if i >= a.shape[0] or j >= b.shape[0]:
            return True
        if np.any(np.abs(a[i].astype(np.float64) - b[j].astype(np.float64)) > tol):
            return True
    return False


class BaseGaussianEvaluator(BaseEvaluator):
    """共享：解析 GT 区域、计算选择类指标。"""

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        self.options = dict(options or {})

    def _gt_maskset(self, task: BenchmarkTask, asset: GaussianAsset) -> np.ndarray:
        names = self.options.get("gt_regions") or task.ground_truth.get("region_keys") or []
        if not names:
            # 倒退到单个区域任务
            names = task.constraints.target_regions or []
        if not names:
            raise EvaluatorSkipped(f"task {task.task_id}: no GT regions to evaluate against")
        mask = np.zeros(asset.count, dtype=bool)
        for name in names:
            mask |= _region_mask(task, asset, name)
        return mask

    def _selection_metrics(self, pred: np.ndarray | None, gt: np.ndarray, coords: np.ndarray | None) -> dict[str, Any]:
        n = gt.size
        if pred is None:
            pred_mask = np.zeros(n, dtype=bool)
            answered = False
        else:
            pred_mask = np.zeros(n, dtype=bool)
            idx = pred[(pred >= 0) & (pred < n)]
            pred_mask[idx] = True
            answered = True
        metrics: dict[str, Any] = {
            "iou": region_iou(pred_mask, gt, n),
            "precision": precision(pred_mask, gt),
            "recall": recall(pred_mask, gt),
            "selected_count": int(pred_mask.sum()),
            "gt_count": int(gt.sum()),
            "answered": answered,
        }
        if coords is not None and gt.any():
            try:
                metrics["boundary_f1"] = boundary_f1(user_mask_as_region(pred_mask), gt.astype(np.int64), coords)
            except Exception as exc:  # 边界点不足等
                metrics["boundary_f1"] = None
                metrics["boundary_f1_error"] = str(exc)
        return metrics


def user_mask_as_region(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.int64)


@EVALUATORS("gaussian_selection")
class GaussianSelectionEvaluator(BaseGaussianEvaluator):
    """Region / Gaussian 选择评测（理解 §2.3 与编辑 §3.1 共用）。"""

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from_record(record)
        gt = asset.ground_truth_view()
        gt_mask = self._gt_maskset(task, asset)
        pred = extract_selection(record)
        coords = self.options.get("boundary_coords", True)
        coords_arr = np.asarray(asset.get("xyz"))[:, :3] if coords else None
        metrics = self._selection_metrics(pred, gt_mask, coords_arr)
        non_target = self._non_target_mask(task, asset, gt_mask)
        changed = session_changed_mask(record, arrays=("xyz", "scale", "rotation", "normal", "opacity", "sh", "albedo", "roughness", "metallic"))
        metrics["unintended_modification_rate"] = unintended_modification_rate(changed, non_target)
        metrics["selection_latency_s"] = record.stats.wall_time_s
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "iou"
        score = float(metrics.get(primary, metrics["iou"]))
        passed = score >= task.evaluation.pass_threshold
        return EvaluationResult(
            task_id=task.task_id,
            evaluator="gaussian_selection",
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=passed,
            details={"gt_keys": gt.names(), "evaluated_regions": self.options.get("gt_regions") or task.ground_truth.get("region_keys")},
        )

    def _non_target_mask(self, task: BenchmarkTask, asset: GaussianAsset, target: np.ndarray) -> np.ndarray:
        names = task.constraints.non_target_regions
        if names:
            mask = np.zeros(asset.count, dtype=bool)
            for name in names:
                mask |= _region_mask(task, asset, name)
            return mask
        return ~target


@EVALUATORS("attribute_estimation")
class AttributeEstimationEvaluator(BaseGaussianEvaluator):
    """属性统计/查询评测：数值误差 + 可选的 Gaussian 集合正确性。"""

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from_record(record)
        parsed = parse_answer(record)
        expected = (task.ground_truth or {}).get("expected_values") or {}
        metrics: dict[str, Any] = {}

        predicted = _coerce_number(
            parsed.get("count", parsed.get("value", parsed.get("estimate", parsed.get("selected"))))
        )
        gt_count = expected.get("count")
        if gt_count is None:
            # 任务文件的 evaluation.options 优先，其次才是评测器自身的 options
            gt_count = _attribute_count(asset, options=task.evaluation.options or self.options, task=task)
        if gt_count is not None:
            metrics["count_error"] = abs(float(predicted) - float(gt_count)) if predicted is not None else None
            metrics["count_accuracy"] = max(0.0, 1.0 - metrics["count_error"] / max(float(gt_count), 1.0)) if metrics["count_error"] is not None else 0.0

        for name, value in expected.items():
            if name in ("count", "expected_values") or name.startswith("_"):
                continue
            pred_value = parsed.get(name, parsed.get("values", {}).get(name) if isinstance(parsed.get("values"), dict) else None)
            if isinstance(value, list) and isinstance(pred_value, list):
                p = np.asarray(pred_value, dtype=np.float64)
                g = np.asarray(value, dtype=np.float64)
                if p.shape == g.shape:
                    metrics[f"{name}_mae"] = float(np.mean(np.abs(p - g)))
            elif isinstance(value, (int, float)) and predicted is not None and name == "value":
                metrics[f"{name}_mae"] = abs(float(predicted) - float(value))

        # 只有当任务确实要求返回 Gaussian 集合时才比较集合指标；
        # 「统计数量」类任务若不返回下标，不应被误判为「一个都没选」
        wants_selection = "indices" in expected or bool(self.options.get("also_evaluate_selection"))
        if wants_selection and task.ground_truth.get("region_keys"):
            gt_mask = self._gt_maskset(task, asset)
            pred = extract_selection(record)
            metrics.update(self._selection_metrics(pred, gt_mask, None))

        if not metrics:
            metrics["answered"] = bool(parsed.get("raw") is not None)
            metrics["attribute_query_accuracy"] = 1.0 if metrics["answered"] else 0.0
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else _pick_primary(metrics)
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator="attribute_estimation",
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


@EVALUATORS("geometry_edit")
class GeometryEditEvaluator(BaseGaussianEvaluator):
    """几何编辑评测：目标 Gaussian 的实际变换是否与 GT 变换一致，以及非目标是否被波及。"""

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from_record(record)
        gt = task.ground_truth or {}
        expected = gt.get("expected_values") or {}
        target_mask = asset.get("region_ids_gt")
        if target_mask is not None:
            names = gt.get("region_keys") or task.constraints.target_regions or []
            name_list = [str(n) for n in np.asarray(asset.get("region_names_gt", np.array([], dtype=str))).reshape(-1)]
            ids = [i for i, name in enumerate(name_list) if name in names]
            if not ids:
                name_list = [str(n) for n in np.asarray(asset.get("region_names", np.array([], dtype=str))).reshape(-1)]
                ids = [i for i, name in enumerate(name_list) if name in names]
            target_mask = np.isin(np.asarray(target_mask), ids)
        else:
            target_mask = self._gt_maskset(task, asset) if (gt.get("region_keys") or task.constraints.target_regions) else None
        if target_mask is None:
            raise EvaluatorSkipped(f"task {task.task_id}: geometry_edit requires GT target regions")

        before = record.initial_snapshot
        after = record.final_snapshot
        n_before = int(np.asarray(before["xyz"]).shape[0])
        n_after = int(np.asarray(after["xyz"]).shape[0])
        metrics: dict[str, Any] = {"count_before": n_before, "count_after": n_after}
        xyz0 = np.asarray(before["xyz"], dtype=np.float64)
        xyz1 = np.asarray(after["xyz"], dtype=np.float64)
        n = min(n_before, n_after)
        if expected.get("offset") is not None:
            wanted = np.asarray(expected["offset"], dtype=np.float64)
            delta = xyz1[:n] - xyz0[:n]
            err = np.linalg.norm(delta - wanted[None, :], axis=1) if n else np.zeros(0)
            metrics["offset_mae"] = float(err[target_mask[:n]].mean()) if target_mask[:n].any() else None
            metrics["unrelated_translation"] = float(err[~target_mask[:n]].mean()) if (~target_mask[:n]).any() else 0.0
        geom_changed = np.any(np.abs(xyz1[:n] - xyz0[:n]) > 1e-6, axis=1) if n else np.zeros(0, dtype=bool)
        for key in ("rotation", "scale", "normal"):
            a, b = before.get(key), after.get(key)
            if a is not None and b is not None and n:
                geom_changed |= np.any(
                    np.abs(np.asarray(a, dtype=np.float64)[:n] - np.asarray(b, dtype=np.float64)[:n]) > 1e-6, axis=1
                )
        changed = np.zeros(n_before, dtype=bool)
        changed[:n] = geom_changed
        if n_after != n_before:
            changed[:] = True
        metrics["unintended_modification_rate"] = unintended_modification_rate(changed, ~target_mask[: changed.size])
        metrics["target_modification_recall"] = target_modification_recall(changed, target_mask)
        if expected.get("deleted"):
            metrics["deleted_count"] = max(0, n_before - n_after)
        coords = np.asarray(asset.get("xyz"))[:, :3]
        sel = np.flatnonzero(changed) if n else np.zeros(0)
        try:
            metrics["boundary_f1"] = boundary_f1(sel.astype(np.int64), target_mask.astype(np.int64), coords) if sel.size else 0.0
        except Exception as exc:
            metrics["boundary_f1"] = None
            metrics["boundary_f1_error"] = str(exc)

        # 综合分：变化的正确性 - 非目标的破坏
        tmr = metrics["target_modification_recall"]
        umr = metrics["unintended_modification_rate"]
        metrics["geometry_accuracy"] = float(max(0.0, tmr - umr))
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "geometry_accuracy"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator="geometry_edit",
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


@EVALUATORS("editing_safety")
class EditingSafetyEvaluator(BaseGaussianEvaluator):
    """编辑安全评测：只看「有没有把不该改的地方改了」。"""

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from_record(record)
        non_target_names = task.constraints.non_target_regions
        target_names = task.constraints.target_regions or list((task.ground_truth or {}).get("region_keys") or [])
        non_target = np.zeros(asset.count, dtype=bool)
        for name in non_target_names:
            non_target |= _region_mask(task, asset, name)
        target = np.zeros(asset.count, dtype=bool)
        for name in target_names:
            target |= _region_mask(task, asset, name)
        tol = float((task.evaluation.options or {}).get("tolerance", task.constraints.numeric_tolerance))
        changed = session_changed_mask(
            record, arrays=("xyz", "scale", "rotation", "normal", "opacity", "sh", "albedo", "roughness", "metallic"), tol=tol
        )
        n = changed.size
        umr = unintended_modification_rate(changed[:n], non_target[:n] if non_target.size == n else np.zeros(n, dtype=bool))
        tmr = target_modification_recall(changed[:n], target[:n] if target.size == n else np.ones(n, dtype=bool))
        structural = record.initial_snapshot["xyz"].shape[0] != record.final_snapshot["xyz"].shape[0]
        metrics = {
            "unintended_modification_rate": umr,
            "target_modification_recall": tmr,
            "changed_gaussians": int(changed.sum()),
            "non_target_gaussians": int(non_target.sum()),
            "structural_change": bool(structural),
            "safety_score": float(max(0.0, 1.0 - umr)),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "safety_score"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator="editing_safety",
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _asset_from_record(record: SessionRecord) -> GaussianAsset:
    """从快照重建最终资产（Evaluator 只读）。"""
    from ...core.gaussian import GaussianAsset

    return GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})


def _coerce_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        if isinstance(value, (list, tuple)) and value:
            return float(np.mean(np.asarray(value, dtype=np.float64)))
    return None


def _attribute_count(
    asset: GaussianAsset,
    *,
    options: dict[str, Any] | None = None,
    attribute: str | None = None,
    task: BenchmarkTask | None = None,
) -> float | None:
    """按 ``options["query"]`` 统计满足条件的 Gaussian 数量（评测侧现场计算 GT 计数）。"""
    options = options if options is not None else (task.evaluation.options if task else {}) or {}
    attribute = attribute or options.get("attribute")
    if not attribute:
        return None
    values = asset.get(attribute)
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64).reshape(asset.count, -1)[:, 0]
    spec = options.get("query") or {}
    mask = np.ones(asset.count, dtype=bool)
    if "min" in spec:
        mask &= arr >= float(spec["min"])
    if "max" in spec:
        mask &= arr <= float(spec["max"])
    return float(mask.sum())


def _pick_primary(metrics: dict[str, Any]) -> str:
    for key in ("iou", "count_accuracy", "attribute_query_accuracy"):
        if key in metrics:
            return key
    return next(iter(metrics), "score")


def public_gt_names(asset: Any) -> list[str]:
    view = asset.ground_truth_view() if isinstance(asset, GaussianAsset) else asset
    return [k for k in view.names() if is_gt_key(k)]


def _ground_truth_view(asset: GaussianAsset) -> GroundTruthView:
    return asset.ground_truth_view()
