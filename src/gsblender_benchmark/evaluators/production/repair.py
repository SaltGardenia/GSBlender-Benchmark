"""修复与优化类评测：扫描缺陷修复、多视角完整性修复、Gaussian 轻量化（P04–P06）。

原则（开发清单 §三 / §四）：

* 修复不能「全删了事」：细长结构（天线、支架）和透明零件很容易被判成离群点，
  因此单独报告真实结构区域的误删率，而不是只看整体离群点清除率；
* 多视角完整性修复必须先判断「这是真实缺失还是没被观察到」，再决定补观察/修复/标记缺失；
* 轻量化不只看压缩率，而是质量—性能 Pareto Front：压缩、文件大小、PSNR/SSIM、轮廓保持。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from ..rendering.quality import render_comparison
from .common import (
    assemble,
    chamfer_distance,
    deliverable_completeness,
    deliverable_payload,
    diag_of,
    loads_json,
    region_union,
)

__all__ = [
    "RepairEvaluator",
    "CompletenessEvaluator",
    "LightweightingEvaluator",
    "deleted_indices",
    "REPAIR_DIMENSION_MAP",
]

REPAIR_DIMENSION_MAP: dict[str, str | tuple[str, ...] | None] = {
    "structural_quality": ("repair_fidelity", "chamfer_quality", "structural_score"),
    "visual_quality": ("rendering_consistency", "psnr", "novel_view_consistency"),
    "physical_quality": ("normal_consistency", "physical_score"),
    "editability": None,
    "production_quality": ("deliverable_completeness", "report_quality", "export_success"),
}


def _asset(record: SessionRecord, asset: GaussianAsset | None) -> GaussianAsset:
    if asset is not None:
        return asset
    return GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})


def _snapshot_asset(record: SessionRecord) -> GaussianAsset:
    return GaussianAsset({k: np.array(v) for k, v in record.initial_snapshot.items()})


def deleted_indices(record: SessionRecord) -> tuple[np.ndarray, int]:
    """找回被删除的原始 Gaussian 下标。

    修复/轻量化只做「保留或删除」，保留下来的点位置不变，因此用位置做身份匹配：
    把删除容差设为 1e-6 倍物体尺度，避免把「移动过的点」误判成「未删除」。
    """
    before = np.asarray(record.initial_snapshot["xyz"], dtype=np.float64)
    after = np.asarray(record.final_snapshot["xyz"], dtype=np.float64)
    n_before = int(before.shape[0])
    if after.shape[0] == 0:
        return np.arange(n_before), n_before
    scale = max(diag_of(_snapshot_asset(record)), 1.0)
    quantum = 1e-9 * scale
    index: dict[tuple, int] = {}
    for idx, key in enumerate(map(tuple, np.round(before / quantum).astype(np.int64))):
        index.setdefault(key, idx)
    kept = np.zeros(n_before, dtype=bool)
    for key in map(tuple, np.round(after / quantum).astype(np.int64)):
        idx = index.get(key)
        if idx is not None:
            kept[idx] = True
    return np.flatnonzero(~kept), n_before


def _true_structure_mask(task: BenchmarkTask, asset: GaussianAsset) -> np.ndarray:
    gt = task.ground_truth or {}
    names = gt.get("true_structure_regions") or (task.evaluation.options or {}).get("true_structure_regions")
    mask = np.zeros(asset.count, dtype=bool)
    if names:
        mask |= region_union(task, asset, names)
    if gt.get("true_structure_indices") is not None:
        idx = np.asarray(gt["true_structure_indices"], dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < asset.count)]
        mask[idx] = True
    preserve = asset.get("preserve_gt")
    if preserve is not None:
        mask |= np.asarray(preserve, dtype=bool).reshape(-1)[: asset.count]
    return mask


def _artifact_flags(asset: GaussianAsset) -> np.ndarray:
    """资产自带的扫描伪影标记（仅 Evaluator 可见）。"""
    flags = asset.get("artifact_gt")
    if flags is None:
        return np.zeros(asset.count, dtype=bool)
    return np.asarray(flags, dtype=bool).reshape(-1)[: asset.count]


@EVALUATORS("repair")
class RepairEvaluator(BaseEvaluator):
    """P04 扫描资产缺陷自动修复。

    GT 来自已知退化过程：``artifact_gt`` 标记人造飞点/重影，真实结构标在
    ``preserve_gt``。因此可以区分「清得干净」和「没把真结构删掉」。
    """

    name = "repair"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _asset(record, asset)
        initial = _snapshot_asset(record)
        deleted, n_before = deleted_indices(record)
        deleted_mask = np.zeros(n_before, dtype=bool)
        deleted_mask[deleted] = True
        artifacts = _artifact_flags(initial)
        preserve = _true_structure_mask(task, initial)
        opts = task.evaluation.options or {}

        metrics: dict[str, Any] = {
            "initial_gaussians": n_before,
            "final_gaussians": int(final.count),
            "deleted": int(deleted.sum()),
        }
        n_art = int(artifacts.sum())
        n_pre = int(preserve.sum())
        if n_art:
            metrics["artifact_removal"] = float(np.sum(deleted_mask & artifacts)) / n_art
            metrics["residual_artifact_rate"] = 1.0 - metrics["artifact_removal"]
        if n_pre:
            metrics["unintended_deletion_rate"] = float(np.sum(deleted_mask & preserve)) / n_pre
            metrics["detail_preservation"] = 1.0 - metrics["unintended_deletion_rate"]

        # 拓扑保真：最终点云 vs 去掉伪影后的原资产
        remaining = ~deleted_mask
        if remaining.any() and final.count:
            reference_xyz = np.asarray(initial.get("xyz"), dtype=np.float64)[remaining]
            cd = chamfer_distance(np.asarray(final.get("xyz")), reference_xyz)
            scale = max(diag_of(initial), 1e-9)
            metrics["chamfer_distance"] = float(cd)
            metrics["chamfer_quality"] = float(np.clip(1.0 - 20.0 * cd / scale, 0.0, 1.0))
        else:
            metrics["chamfer_quality"] = 0.0

        normals = final.get("normal")
        if normals is not None and initial.get("normal") is not None:
            reference_normals = np.asarray(initial.get("normal"), dtype=np.float64)[remaining]
            metrics["normal_consistency"] = _normal_consistency(np.asarray(normals, dtype=np.float64), reference_normals)

        metrics["rendering_consistency"] = render_comparison(initial.view(remaining), final, record=record)["ssim"]
        metrics["repair_fidelity"] = float(
            0.5 * metrics.get("detail_preservation", 1.0) + 0.5 * metrics.get("artifact_removal", metrics["chamfer_quality"])
        )
        metrics["structural_score"] = float(
            0.6 * metrics.get("artifact_removal", 0.0) + 0.4 * metrics.get("detail_preservation", 0.0)
        )
        metrics["report_quality"] = _report_quality(record, task)
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["unintended_modification_rate"] = float(metrics.get("unintended_deletion_rate", 0.0))
        metrics["modification_scope_accuracy"] = 1.0 - metrics["unintended_modification_rate"]
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        _ = opts
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        return assemble(result, task, dimension_map=REPAIR_DIMENSION_MAP, record=record)


def _normal_consistency(normals: np.ndarray, reference: np.ndarray) -> float:
    """法线方向一致性：余弦相似度均值映射到 [0, 1]。"""
    n = min(normals.shape[0], reference.shape[0])
    if n == 0:
        return 0.0
    a = normals[:n] / (np.linalg.norm(normals[:n], axis=1, keepdims=True) + 1e-12)
    b = reference[:n] / (np.linalg.norm(reference[:n], axis=1, keepdims=True) + 1e-12)
    return float(np.clip((np.mean(np.sum(a * b, axis=1)) + 1.0) / 2.0, 0.0, 1.0))


def _report_quality(record: SessionRecord, task: BenchmarkTask) -> float:
    """质量报告：必须交代诊断结果、修复动作与遗留问题三类信息。"""
    report = loads_json(deliverable_payload(record).get("report"))
    if not isinstance(report, dict):
        return 0.0
    keys = ("diagnosis", "repairs", "remaining")
    present = sum(1 for key in keys if key in report)
    return present / len(keys)


@EVALUATORS("completeness_repair")
class CompletenessEvaluator(BaseEvaluator):
    """P05 多视角资产完整性修复。

    Agent 必须区分「可修复缺失」「不可恢复缺失」「未充分观察」三类区域，并给出
    「继续观察 / 修复 / 标记缺失」三种决策。评测同时看决策正确率与修复后的
    局部完备性，避免「一律标记缺失」或「一律补点」的取巧。
    """

    name = "completeness_repair"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _asset(record, asset)
        initial = _snapshot_asset(record)
        gt = task.ground_truth or {}
        payload = deliverable_payload(record)
        metrics: dict[str, Any] = {}

        regions = gt.get("completeness_regions") or {}
        decisions = _decisions(payload)
        per_region: dict[str, str] = {}
        correct = 0
        for name, spec in regions.items():
            decided = decisions.get(name, "unmarked")
            per_region[name] = decided
            correct += int(decided == str(spec.get("status")))
        metrics["region_decision_accuracy"] = correct / len(regions) if regions else 0.0
        metrics["decisions"] = per_region
        metrics["missing_regions"] = _marked(payload, "missing_regions")
        metrics["uncertainty_recorded"] = 1.0 if (payload.get("provenance") or payload.get("source_records")) else 0.0

        repairable = [name for name, spec in regions.items() if spec.get("status") in ("repairable", "recoverable")]
        if repairable:
            mask = region_union(task, initial, repairable)
            metrics["repair_region_coverage"] = _view_coverage(record)
            reference = np.asarray(initial.get("xyz"), dtype=np.float64)[mask]
            if reference.size and final.count:
                distance = _min_distance(np.asarray(final.get("xyz"), dtype=np.float64), reference)
                tolerance = 0.02 * max(diag_of(initial), 1e-9)
                metrics["completeness_after_repair"] = float(np.clip(1.0 - np.mean(distance) / tolerance, 0.0, 1.0))
            else:
                metrics["completeness_after_repair"] = 0.0
        else:
            metrics["repair_region_coverage"] = 1.0
            metrics["completeness_after_repair"] = 1.0

        # 不允许把「未观测区域」当地基乱补：真实结构不能被删
        preserve = _true_structure_mask(task, initial)
        deleted, _ = deleted_indices(record)
        if preserve.any():
            deleted_mask = np.zeros(initial.count, dtype=bool)
            deleted_mask[deleted] = True
            metrics["unintended_deletion_rate"] = float(np.sum(deleted_mask & preserve)) / float(preserve.sum())

        metrics["views_observed"] = len({_camera_key(o.camera) for o in record.observations if o.image is not None})
        metrics["observation_score"] = float(min(1.0, metrics["views_observed"] / 2.0))
        metrics["structural_score"] = float(
            0.45 * metrics["region_decision_accuracy"]
            + 0.30 * metrics["completeness_after_repair"]
            + 0.15 * metrics["observation_score"]
            + 0.10 * metrics["uncertainty_recorded"]
        )
        metrics["report_quality"] = _report_quality(record, task)
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["modification_scope_accuracy"] = 1.0 - float(metrics.get("unintended_deletion_rate", 0.0))
        metrics["rendering_consistency"] = render_comparison(initial, final, record=record)["ssim"]
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0

        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        dimension_map = dict(REPAIR_DIMENSION_MAP)
        dimension_map["editability"] = "observation_score"
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _decisions(payload: dict[str, Any]) -> dict[str, str]:
    value = loads_json(payload.get("region_decisions")) or loads_json(payload.get("decisions")) or {}
    if isinstance(value, list):
        result = {}
        for item in value:
            item = loads_json(item)
            if isinstance(item, dict) and "region" in item:
                result[str(item["region"])] = str(item.get("status", item.get("decision", "")))
        return result
    if isinstance(value, dict):
        return {str(k): str(v) if not isinstance(v, dict) else str(v.get("status", v.get("decision", ""))) for k, v in value.items()}
    return {}


def _marked(payload: dict[str, Any], key: str) -> list[str]:
    value = loads_json(payload.get(key)) or []
    if isinstance(value, dict):
        return [str(k) for k, v in value.items() if v]
    if isinstance(value, list):
        return [str(v if not isinstance(v, dict) else v.get("name", "")) for v in value]
    return []


def _camera_key(camera: dict[str, Any]) -> tuple:
    return tuple(round(float(v), 2) for v in (camera.get("position") or []))


def _view_coverage(record: SessionRecord) -> float:
    views = {_camera_key(o.camera) for o in record.observations if o.image is not None}
    return float(min(1.0, len(views) / 2.0))


def _min_distance(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    best = np.full(points.shape[0], np.inf)
    ref = reference[:: max(1, reference.shape[0] // 2000)]
    chunk = max(1, 2048 // max(ref.shape[0], 1))
    for start in range(0, points.shape[0], chunk):
        block = points[start : start + chunk]
        dist = np.sum((block[:, None, :] - ref[None, :, :]) ** 2, axis=-1)
        best[start : start + chunk] = dist.min(axis=1)
    return np.sqrt(best)


@EVALUATORS("lightweighting")
class LightweightingEvaluator(BaseEvaluator):
    """P06 资产轻量化与性能优化。

    评价质量—性能 Pareto Front，而不是只看压缩率：Gaussian 减少、文件大小、
    参考视角 PSNR/SSIM、轮廓保持，并用 ``compression_gate`` / ``quality_gate``
    阻止「把资产删空骗压缩率」。
    """

    name = "lightweighting"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _asset(record, asset)
        initial = _snapshot_asset(record)
        opts = task.evaluation.options or {}
        gt = task.ground_truth or {}
        metrics: dict[str, Any] = {"initial_gaussians": int(initial.count), "final_gaussians": int(final.count)}
        ratio = final.count / max(initial.count, 1)
        metrics["kept_ratio"] = ratio
        metrics["gaussian_count_reduction"] = float(1.0 - ratio)
        metrics["file_size_reduction"] = _byte_reduction(initial, final)
        target_ratio = float(opts.get("target_ratio", gt.get("target_ratio", 0.5)))
        metrics["target_ratio"] = target_ratio
        metrics["compression_gate"] = 1.0 if ratio <= target_ratio * 1.05 else 0.0

        compare = render_comparison(initial, final, record=record)
        metrics["psnr"] = compare["psnr"]
        metrics["ssim"] = compare["ssim"]
        metrics["silhouette_preservation"] = compare["silhouette_iou"]
        metrics["visual_quality"] = float(0.4 * compare["ssim"] + 0.3 * min(1.0, compare["psnr"] / 30.0) + 0.3 * compare["silhouette_iou"])
        metrics["quality_gate"] = 1.0 if compare["silhouette_iou"] >= float(opts.get("min_silhouette", 0.85)) else 0.0

        metrics["render_time_s"] = _render_time(record)
        metrics["performance_score"] = float(min(1.0, metrics["gaussian_count_reduction"] / max(1.0 - target_ratio, 1e-9)))
        metrics["structural_score"] = float(
            0.35 * metrics["visual_quality"]
            + 0.25 * metrics["silhouette_preservation"]
            + 0.25 * metrics["performance_score"]
            + 0.15 * deliverable_completeness(record, task)["deliverable_completeness"]
        )
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["editability_score"] = 1.0 if final.count > 0 else 0.0
        metrics["modification_scope_accuracy"] = 1.0
        metrics["report_quality"] = _report_quality(record, task)
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        dimension_map = {
            "structural_quality": ("silhouette_preservation", "structural_score"),
            "visual_quality": ("visual_quality", "psnr"),
            "physical_quality": None,
            "editability": ("editability_score",),
            "production_quality": ("performance_score", "deliverable_completeness"),
        }
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _byte_reduction(initial: GaussianAsset, final: GaussianAsset) -> float:
    """按数组字节数估算文件大小压缩率（不落盘，保证评测确定性）。"""
    def size(asset: GaussianAsset) -> int:
        return sum(int(arr.nbytes) for name in asset.array_names if hasattr(arr := asset.get(name), "nbytes"))

    before = size(initial)
    return float(max(0.0, 1.0 - size(final) / before)) if before else 0.0


def _render_time(record: SessionRecord) -> float:
    times = [call.finished_at - call.started_at for call in record.calls if call.tool in ("render_view", "observe") and call.ok]
    return float(np.mean(times)) if times else 0.0
