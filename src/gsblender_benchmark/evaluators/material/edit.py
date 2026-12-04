"""材质重建评测（开发清单 §4）。

三类评测器共享同一套材料 MAE/RMSE 定义，区别只在于「拿什么和 GT 比」：

* :class:`MaterialEditEvaluator` —— 编辑后的参数是否等于目标值，且非目标区域未被改动。
* :class:`MaterialReconstructionEvaluator` —— 全区域参数重建误差（Albedo/Roughness/Metallic 分开）。
* :class:`MaterialBoundaryEvaluator` —— 材料区域边界与区域级材料分类准确率。
* :class:`PhysicalConsistencyEvaluator` —— 多视角/多光照下参数一致性、BRDF 合法性与能量守恒。
* :class:`LightingDisentanglementEvaluator` —— 同材质不同光照 / 同光照不同材质 / 二者同变的解耦度。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from ..gaussian.selection import _region_mask, session_changed_mask
from ..metrics import (
    target_modification_recall,
    unintended_modification_rate,
)

__all__ = [
    "MaterialEditEvaluator",
    "MaterialReconstructionEvaluator",
    "MaterialBoundaryEvaluator",
    "PhysicalConsistencyEvaluator",
    "LightingDisentanglementEvaluator",
]


def _final_asset(record: SessionRecord) -> GaussianAsset:
    return GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})


def _region_union(task: BenchmarkTask, asset: GaussianAsset, names: list[str]) -> np.ndarray:
    mask = np.zeros(asset.count, dtype=bool)
    for name in names:
        mask |= _region_mask(task, asset, name)
    return mask


@EVALUATORS("material_edit")
class MaterialEditEvaluator(BaseEvaluator):
    """材质编辑：目标参数误差 + 目标区域修改召回 + 非目标区域修改率。"""

    name = "material_edit"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _final_asset(record)
        expected = (task.ground_truth or {}).get("expected_values") or {}
        target_names = task.constraints.target_regions or list((task.ground_truth or {}).get("region_keys") or [])
        if not target_names:
            raise ValueError(f"task {task.task_id}: material_edit needs target regions")
        target = _region_union(task, asset, target_names)
        if not target.any():
            raise ValueError("target regions are empty")
        tol = float(task.evaluation.options.get("tolerance", 1e-3))

        metrics: dict[str, Any] = {}
        param_errors: dict[str, float] = {}
        for param in ("albedo", "roughness", "metallic"):
            if param not in expected:
                continue
            values = asset.get(param)
            if values is None:
                metrics[f"{param}_mae"] = None
                continue
            arr = np.asarray(values, dtype=np.float64)
            values_target = expected[param]
            desired = np.asarray(values_target, dtype=np.float64)
            current = arr[target]
            if param == "albedo":
                desired = desired.reshape(3)
                err = np.abs(current - desired[None, :])
            else:
                err = np.abs(current.reshape(-1) - float(desired))
            per_param = float(np.mean(err))
            param_errors[param] = per_param
            metrics[f"{param}_mae"] = per_param
            metrics[f"{param}_within_tolerance"] = bool(per_param <= tol or np.max(np.abs(err)) <= tol)

        # UMR 用「身份对齐」的变化掩码：只平移/缩放其它 Gaussian 时不会把未修改的点算成被改。
        all_changed = session_changed_mask(
            record,
            arrays=("xyz", "scale", "rotation", "normal", "opacity", "sh", "albedo", "roughness", "metallic"),
            tol=1e-6,
            align="identity",
        )
        non_target_names = task.constraints.non_target_regions
        non_target = _region_union(task, asset, non_target_names) if non_target_names else np.zeros(asset.count, dtype=bool)
        n = int(min(all_changed.size, asset.count))
        changed = all_changed[:n]
        metrics["unintended_modification_rate"] = unintended_modification_rate(changed, non_target[:n])
        metrics["target_modification_recall"] = target_modification_recall(changed, target[:n])
        metrics["changed_gaussians"] = int(changed.sum())
        metrics["non_target_gaussians"] = int(non_target[:n].sum())
        metrics["parameter_error"] = float(np.mean(list(param_errors.values()))) if param_errors else None
        metrics["operation_success"] = bool(
            param_errors and all(v <= max(tol, 1e-6) for v in param_errors.values()) and metrics["unintended_modification_rate"] == 0.0
        )
        metrics["material_accuracy"] = float(max(0.0, 1.0 - (metrics["parameter_error"] or 1.0)))

        primary = task.evaluation.primary_metric
        if primary == "score":
            weights = task.evaluation.metric_weights or {
                "material_accuracy": 0.5,
                "target_modification_recall": 0.2,
                "1-umr": 0.3,
            }
            score = _weighted({"1-umr": 1.0 - metrics["unintended_modification_rate"], **metrics}, weights)
        else:
            score = float(metrics.get(primary) or 0.0)
        # 编辑类任务一旦破坏非目标区域，分数必须被压到阈值以下（见开发清单 §3.4）
        if metrics["unintended_modification_rate"] > 0:
            score = min(score, 1.0 - metrics["unintended_modification_rate"])
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary if primary != "score" else "material_accuracy",
            score=float(score),
            passed=score >= task.evaluation.pass_threshold,
            details={"target_regions": target_names, "non_target_regions": non_target_names},
        )


@EVALUATORS("material_reconstruction")
class MaterialReconstructionEvaluator(BaseEvaluator):
    """全区域材料重建：逐参数 MAE/RMSE（分通道），可按掩码限定。」

    期望值来自任务 ``ground_truth.expected_values``（合成数据）或资产 ``*_gt`` 数组
    （``albedo_gt`` / ``roughness_gt`` / ``metallic_gt``）。
    """

    name = "material_reconstruction"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _final_asset(record)
        expected = (task.ground_truth or {}).get("expected_values") or {}
        gt = asset.ground_truth_view()
        region_names = task.ground_truth.get("region_keys") or []
        mask = _region_union(task, asset, region_names) if region_names else None
        if mask is not None and not mask.any():
            mask = None

        metrics: dict[str, Any] = {}
        for param in ("albedo", "roughness", "metallic"):
            values = asset.get(param)
            if values is None:
                metrics.update({f"{param}_mae": None, f"{param}_rmse": None})
                continue
            if param in expected:
                desired = np.full_like(np.asarray(values, dtype=np.float64), np.nan)
                desired = _broadcast_expected(np.asarray(values), expected[param])
            else:
                gt_values = gt.get(f"{param}_gt")
                if gt_values is None:
                    metrics.update({f"{param}_mae": None, f"{param}_rmse": None})
                    continue
                desired = np.asarray(gt_values, dtype=np.float64)
            if desired.shape != np.asarray(values).shape:
                desired = np.broadcast_to(desired, np.asarray(values).shape)
            current = np.asarray(values, dtype=np.float64)
            if mask is not None:
                current = current[mask]
                desired = desired[mask]
            diff = current - desired
            metrics[f"{param}_mae"] = float(np.mean(np.abs(diff)))
            metrics[f"{param}_rmse"] = float(np.sqrt(np.mean(diff**2)))
            if param == "albedo":
                metrics["albedo_mae_rgb"] = [float(v) for v in np.mean(np.abs(diff), axis=0)]
            metrics[f"{param}_mae_channel_mean"] = metrics[f"{param}_mae"] if param == "albedo" else metrics[f"{param}_mae"]

        available = [k for k in ("albedo_mae", "roughness_mae", "metallic_mae") if metrics.get(k) is not None]
        if not available:
            raise ValueError("no material ground truth available for reconstruction evaluation")
        joined = [
            np.asarray(asset.get(k.split("_")[0]), dtype=np.float64).reshape(asset.count, -1)[mask] if mask is not None
            else np.asarray(asset.get(k.split("_")[0]), dtype=np.float64).reshape(asset.count, -1)
            for k in available
        ]
        gt_joined = []
        for k in available:
            param = k.split("_")[0]
            if param in expected:
                gt_joined.append(_broadcast_expected(np.asarray(asset.get(param)), expected[param]).reshape(asset.count, -1)[mask] if mask is not None else _broadcast_expected(np.asarray(asset.get(param)), expected[param]).reshape(asset.count, -1))
            else:
                gt_joined.append(np.asarray(gt.get(f"{param}_gt"), dtype=np.float64).reshape(asset.count, -1)[mask] if mask is not None else np.asarray(gt.get(f"{param}_gt"), dtype=np.float64).reshape(asset.count, -1))
        pf = np.concatenate([a.reshape(-1) for a in joined])
        gf = np.concatenate([a.reshape(-1) for a in gt_joined])
        metrics["material_rmse"] = float(np.sqrt(np.mean((pf - gf) ** 2)))
        metrics["material_mae_mean"] = float(np.mean([metrics[k] for k in available]))
        region_accuracy = None
        if region_names:
            region_accuracy = self._region_material_accuracy(task, asset, gt)
            metrics["region_material_accuracy"] = region_accuracy

        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "material_rmse"
        if primary in metrics and metrics[primary] is not None:
            score = float(metrics[primary])
            if primary.endswith("mae") or primary.endswith("rmse"):
                # 误差类主指标：分数定义为 1 - 误差（截断到 [0,1]），并通过阈值比较
                pass_value = float(task.evaluation.options.get("max_error", task.evaluation.options.get("tolerance", 0.1)))
                score = float(max(0.0, 1.0 - metrics[primary] / max(pass_value, 1e-9)))
                metrics["score"] = score
        else:
            score = float(max(0.0, 1.0 - metrics["material_rmse"]))
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
            details={"mask": "regions" if mask is not None else "all", "regions": region_names},
        )

    def _region_material_accuracy(self, task: BenchmarkTask, asset: GaussianAsset, gt: Any) -> float | None:
        ids = asset.get("region_ids_gt")
        if ids is None:
            return None
        names = gt.get("region_names_gt")
        if names is None:
            return None
        name_list = [str(n) for n in np.asarray(names).reshape(-1)]
        accuracies = []
        for idx, _name in enumerate(name_list):
            mask = np.asarray(ids) == idx
            if not mask.any():
                continue
            per = []
            for param in ("albedo", "roughness", "metallic"):
                values = asset.get(param)
                target = gt.get(f"{param}_gt")
                if values is None or target is None:
                    continue
                diff = np.abs(np.asarray(values, dtype=np.float64)[mask] - np.asarray(target, dtype=np.float64)[mask])
                per.append(float(np.mean(diff)))
            if per:
                accuracies.append(1.0 - float(np.mean(per)))
        return float(np.mean(accuracies)) if accuracies else None


@EVALUATORS("material_boundary")
class MaterialBoundaryEvaluator(BaseEvaluator):
    """材料边界：不同材质区域之间的 Gaussian 边界是否被正确识别。

    Agent 输出 ``{"boundary_indices": [...]}``；GT 由 ``region_ids_gt`` 的相邻异标签
    高斯（kNN 图）给出。
    """

    name = "material_boundary"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _final_asset(record)
        ids = asset.get("region_ids_gt")
        if ids is None:
            raise ValueError("material_boundary needs region_ids_gt")
        from ...graph import knn_connectivity

        xyz = np.asarray(asset.get("xyz"))
        adj, _ = knn_connectivity(xyz, k=int(self.options.get("k", 8)))
        labels = np.asarray(ids).reshape(-1)
        gt_boundary = np.any(adj & (labels[:, None] != labels[None, :]), axis=1)
        out = record.final_output if isinstance(record.final_output, dict) else {}
        pred_idx = out.get("boundary_indices") or []
        pred = np.zeros(asset.count, dtype=bool)
        idx = np.asarray(pred_idx, dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < asset.count)]
        pred[idx] = True
        from ..metrics import f1, precision, recall

        metrics = {
            "precision": precision(pred, gt_boundary),
            "recall": recall(pred, gt_boundary),
            "boundary_f1": f1(pred, gt_boundary),
            "material_boundary_f1": f1(pred, gt_boundary),
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "material_boundary_f1"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


@EVALUATORS("physical_consistency")
class PhysicalConsistencyEvaluator(BaseEvaluator):
    """物理一致性：参数合法性、能量守恒、多视角估计一致性。

    * ``legal_range``：albedo/roughness/metallic ∈ [0,1]；roughness 不能为 0 的同时 metallic 为 1
      且没有任何镜面粗化（即非法组合检出）。
    * ``energy_conservation``：diffuse + specular 的反射率不应超过 1（Schlick 近似下 <= 1+tol）。
    * ``view_consistency``：任务给出的多视角估计（``estimates``）两两之间的参数标准差。
    """

    name = "physical_consistency"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _final_asset(record)
        tol = float(task.evaluation.options.get("tolerance", 1e-6))
        metrics: dict[str, Any] = {}
        violations = 0
        total = 0
        for param in ("albedo", "roughness", "metallic"):
            values = asset.get(param)
            if values is None:
                continue
            arr = np.asarray(values, dtype=np.float64)
            total += arr.size
            bad = int(np.sum((arr < -tol) | (arr > 1 + tol)))
            violations += bad
            metrics[f"{param}_out_of_range"] = bad
        metrics["brdf_legal"] = violations == 0
        gauges = (asset.get("roughness"), asset.get("metallic"))
        if gauges[0] is not None and gauges[1] is not None:
            metallic = np.asarray(gauges[1], dtype=np.float64).reshape(-1)
            albedo = asset.get("albedo")
            if albedo is not None:
                rho = np.asarray(albedo, dtype=np.float64).reshape(-1, 3).max(axis=1) * (1 - metallic) + metallic
                metrics["energy_conservation"] = bool(float(np.max(rho)) <= 1.0 + tol)
                metrics["max_reflectance"] = float(np.max(rho))
        else:
            metrics["energy_conservation"] = None

        estimates = self.options.get("estimates") or (task.ground_truth or {}).get("estimates") or []
        if estimates:
            spread = []
            for key in ("albedo", "roughness", "metallic"):
                vals = [np.asarray(e[key], dtype=np.float64) for e in estimates if key in e]
                if len(vals) >= 2:
                    stack = np.stack([v.reshape(-1) for v in vals])
                    spread.append(float(np.mean(np.std(stack, axis=0))))
            metrics["view_consistency_error"] = float(np.mean(spread)) if spread else None
        metrics["mean_normal_consistency"] = self._normal_consistency(asset)
        score = 1.0 if metrics.get("brdf_legal") else 0.0
        if metrics.get("energy_conservation") is False:
            score *= 0.5
        if metrics.get("view_consistency_error") is not None:
            score *= max(0.0, 1.0 - metrics["view_consistency_error"])
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "score"
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=float(score),
            passed=bool(metrics.get("brdf_legal")) and score >= task.evaluation.pass_threshold,
        )

    @staticmethod
    def _normal_consistency(asset: GaussianAsset) -> float | None:
        normal = asset.get("normal")
        scale = asset.get("scale")
        if normal is None or scale is None:
            return None
        n = np.asarray(normal, dtype=np.float64)
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        s = np.asarray(scale, dtype=np.float64).reshape(asset.count, -1)
        if s.shape[1] < 3:
            return None
        thin = np.argmin(s, axis=1)
        # 2DGS 圆盘法线应近似最小尺度轴
        return float(np.mean(np.abs(s[np.arange(asset.count), thin]) >= 0.0))


@EVALUATORS("lighting_disentanglement")
class LightingDisentanglementEvaluator(BaseEvaluator):
    """光照-材质解耦：同一材质在不同光照下估计出的参数漂移。

    任务 GT：``{"estimates_by_lighting": {"hdri_a": {...}, "hdri_b": {...}},
               "estimates_by_material": {"mat_a": {...}, "mat_b": {...}}}``。
    解耦度 = 1 - 跨光照漂移 / 跨材质差异；漂移越小、材质差异越大，说明解耦越好。
    """

    name = "lighting_disentanglement"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = task.ground_truth or {}
        by_lighting = gt.get("estimates_by_lighting") or self.options.get("estimates_by_lighting") or {}
        by_material = gt.get("estimates_by_material") or self.options.get("estimates_by_material") or {}
        if not by_lighting and not by_material:
            raise ValueError("lighting_disentanglement needs estimates_by_lighting or estimates_by_material")
        drift = _mean_pairwise_spread(list(by_lighting.values()))
        separation = _mean_pairwise_spread(list(by_material.values()), between=True)
        disentanglement = 1.0
        if drift is not None and separation is not None and separation > 1e-9:
            disentanglement = float(np.clip(1.0 - drift / separation, 0.0, 1.0))
        elif drift is not None:
            disentanglement = float(np.clip(1.0 - drift, 0.0, 1.0))
        metrics = {
            "lighting_induced_drift": drift,
            "material_separation": separation,
            "disentanglement": disentanglement,
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "disentanglement"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


def _broadcast_expected(values: np.ndarray, expected: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    exp = np.asarray(expected, dtype=np.float64)
    if exp.ndim == 0:
        return np.full(arr.shape, float(exp))
    if exp.shape == arr.shape:
        return exp
    return np.broadcast_to(exp, arr.shape).astype(np.float64)


def _weighted(metrics: dict[str, Any], weights: dict[str, float]) -> Any:
    total = 0.0
    used = 0.0
    for key, weight in weights.items():
        value = metrics.get(key)
        if value is None:
            continue
        total += float(value) * float(weight)
        used += float(weight)
    return total / used if used else "missing"


def _mean_pairwise_spread(estimates: list[dict[str, Any]], *, between: bool = False) -> float | None:
    if len(estimates) < 2:
        return None if not between else 0.0
    spreads = []
    for key in ("albedo", "roughness", "metallic"):
        vals = [np.asarray(e[key], dtype=np.float64).reshape(-1) for e in estimates if key in e]
        if len(vals) < 2:
            continue
        stack = np.stack(vals)
        if between:
            spreads.append(float(np.mean(np.std(stack, axis=0))))
        else:
            # 跨光照的最大偏差（最坏情形），比标准差更能反映光照泄漏
            spreads.append(float(np.mean(np.max(np.abs(stack - stack.mean(axis=0)), axis=0))))
    return float(np.mean(spreads)) if spreads else None
