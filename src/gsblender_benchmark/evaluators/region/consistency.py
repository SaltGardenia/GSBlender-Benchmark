"""区域级评测：多视角一致性、边界质量、区域邻接关系。"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from ..gaussian.selection import _region_mask, extract_selection
from ..metrics import boundary_f1, precision, recall, region_iou

__all__ = ["MultiViewConsistencyEvaluator", "RegionBoundaryEvaluator", "AdjacencyRelationEvaluator"]

_REQUIRED_VIEWS = frozenset({"image", "images", "masks", "mask", "renders"})


@EVALUATORS("multi_view_consistency")
class MultiViewConsistencyEvaluator(BaseEvaluator):
    """同一 3D 区域在不同视角下是否被一致地选出来。

    需要的观察输入：``inputs`` 列表，每项含 ``camera`` 与 ``mask``（或 ``indices``）。
    指标为所有视角两两之间的区域一致性（用可见高斯下标集合的 Jaccard 平均）。
    """

    name = "multi_view_consistency"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        if asset is None:
            raise ValueError("multi_view_consistency requires the asset to resolve visible sets")
        obs_inputs = self.options.get("observations") or (task.ground_truth or {}).get("observations")
        if not obs_inputs:
            raise ValueError("task does not provide multi-view observations")
        cameras = [o.get("camera") for o in obs_inputs]
        masks = [o.get("indices", o.get("mask")) for o in obs_inputs]
        gt_name = self.options.get("region") or (task.constraints.target_regions or [None])[0]
        gt_mask = _region_mask(task, asset, gt_name) if gt_name else np.ones(asset.count, dtype=bool)
        sets = []
        for mask in masks:
            if mask is None:
                continue
            arr = np.asarray(mask)
            idx = np.flatnonzero(arr.astype(bool)) if arr.dtype == bool else arr.astype(np.int64).reshape(-1)
            sets.append(set(idx.tolist()) & set(np.flatnonzero(gt_mask).tolist()))
        pairs = 0
        score_sum = 0.0
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = sets[i] | sets[j]
                if not union:
                    score_sum += 1.0
                else:
                    score_sum += len(sets[i] & sets[j]) / len(union)
                pairs += 1
        consistency = score_sum / pairs if pairs else 0.0
        metrics = {
            "views": len(sets),
            "pairwise_consistency": consistency,
            "cameras": [c.get("position") if isinstance(c, dict) else None for c in cameras],
        }
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="pairwise_consistency",
            score=float(consistency),
            passed=consistency >= task.evaluation.pass_threshold,
        )


@EVALUATORS("region_boundary")
class RegionBoundaryEvaluator(BaseEvaluator):
    """区域边界识别：Boundary F1 + 选择 IoU/Precision/Recall。"""

    name = "region_boundary"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        if asset is None:
            raise ValueError("region_boundary requires the asset")
        gt_name = self.options.get("region") or (task.constraints.target_regions or [None])[0]
        gt_mask = _region_mask(task, asset, gt_name) if gt_name else np.zeros(asset.count, dtype=bool)
        pred = extract_selection(record)
        pred_mask = np.zeros(asset.count, dtype=bool)
        if pred is not None:
            pred = pred[(pred >= 0) & (pred < asset.count)]
            pred_mask[pred] = True
        coords = np.asarray(asset.get("xyz"))[:, :3]
        tol = float(self.options.get("boundary_tolerance", task.evaluation.options.get("boundary_tolerance", 0.05)))
        metrics = {
            "iou": region_iou(pred_mask, gt_mask),
            "precision": precision(pred_mask, gt_mask),
            "recall": recall(pred_mask, gt_mask),
            "boundary_f1": boundary_f1(pred_mask.astype(np.int64), gt_mask.astype(np.int64), coords, tolerance=tol),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "boundary_f1"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


@EVALUATORS("adjacency_relation")
class AdjacencyRelationEvaluator(BaseEvaluator):
    """区域邻接关系识别：预测的「区域A 是否与 区域B 相邻」。

    任务 GT 形如 ``{"adjacency": [["region_a", "region_b", true], ...]}``。
    Agent 输出 ``{"adjacency": [[a, b, bool], ...]}``。
    """

    name = "adjacency_relation"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = _parse_pairs((task.ground_truth or {}).get("adjacency") or [])
        if not gt:
            raise ValueError("adjacency_relation task needs ground_truth.adjacency")
        pred = _parse_pairs((record.final_output or {}).get("adjacency") if isinstance(record.final_output, dict) else [])
        keys = sorted(set(gt) | set(pred))
        correct = sum(1 for k in keys if pred.get(k) == gt.get(k))
        accuracy = correct / len(keys) if keys else 0.0
        tp = sum(1 for k, v in gt.items() if v and pred.get(k) is True)
        fp = sum(1 for k, v in gt.items() if not v and pred.get(k) is True)
        fn = sum(1 for k, v in gt.items() if v and pred.get(k) is not True)
        metrics = {
            "accuracy": accuracy,
            "graph_edge_precision": tp / (tp + fp) if tp + fp else (1.0 if not tp + fn else 0.0),
            "graph_edge_recall": tp / (tp + fn) if tp + fn else 1.0,
        }
        score = accuracy
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="accuracy",
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


def _parse_pairs(raw: Any) -> dict[tuple[str, str], bool]:
    out: dict[tuple[str, str], bool] = {}
    if not raw:
        return out
    for item in raw:
        if isinstance(item, dict):
            a = item.get("a") or item.get("region_a") or item.get("source")
            b = item.get("b") or item.get("region_b") or item.get("target")
            value = item.get("adjacent", item.get("value", item.get("connected")))
        else:
            a, b, value = item[0], item[1], item[2]
        if a is None or b is None:
            continue
        key = tuple(sorted((str(a), str(b))))  # type: ignore[assignment]
        out[key] = bool(value)
    return out
