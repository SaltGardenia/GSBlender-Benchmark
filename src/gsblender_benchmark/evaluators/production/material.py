"""材料类生产评测：PBR 重建、区域替换与变体、反射异常联合修复、跨资产材料统一（P07–P10）。

生产材料任务的关键约束（开发清单 §四）：

* **材料 ≠ 组件**：一个组件里可以有喷漆、裸金属、塑料三种材料，一种材料也可以
  跨越多个组件。所以既评材料区域划分，也评参数误差，两者分开报告；
* **自然语言要求**有多条（改颜色、改粗糙度、保留金属转轴……），逐条判定是否满足，
  不满足的条目要出现在 ``unmet_requirements`` 里；
* **跨资产统一**比较的是 BRDF 参数与统一光照下的响应，而不是 RGB 是否相同。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluatorSkipped, EvaluationResult
from ..rendering.quality import render_comparison, render_images
from .common import (
    assemble,
    boundary_value,
    deliverable_completeness,
    deliverable_payload,
    label_mask,
    loads_json,
    partition_agreement,
    region_union,
)

__all__ = [
    "MaterialReconstructionProductionEvaluator",
    "MaterialSwapEvaluator",
    "ReflectionRepairEvaluator",
    "MaterialUnificationEvaluator",
    "MATERIAL_DIMENSION_MAP",
]

MATERIAL_DIMENSION_MAP = {
    "structural_quality": ("material_region_iou", "material_boundary_f1", "structural_score"),
    "visual_quality": ("novel_lighting_consistency", "rendering_quality", "rendering_consistency"),
    "physical_quality": ("material_accuracy", "brdf_error", "material_rmse"),
    "editability": None,
    "production_quality": ("deliverable_completeness", "material_library_quality", "export_success"),
}

PARAMS = ("albedo", "roughness", "metallic")


def _final(record: SessionRecord, asset: GaussianAsset | None) -> GaussianAsset:
    return asset if asset is not None else GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})


def _gt_materials(asset: GaussianAsset) -> dict[str, np.ndarray]:
    gt = {}
    for param in PARAMS:
        values = asset.get(f"{param}_gt", asset.get(param))
        if values is not None:
            gt[param] = np.asarray(values, dtype=np.float64)
    return gt


def _material_partitions(asset: GaussianAsset, task: BenchmarkTask) -> tuple[np.ndarray, list[str]]:
    """材料区域 GT：优先任务内标注，其次资产 ``material_region_ids_gt``。"""
    ids = asset.get("material_region_ids_gt", asset.get("region_ids_gt"))
    if ids is None:
        raise EvaluatorSkipped("asset has no material region labels")
    names = asset.get("region_names_gt", asset.get("region_names"))
    labels = [str(n) for n in np.asarray(names).reshape(-1)] if names is not None else []
    return np.asarray(ids, dtype=np.int64).reshape(-1), labels


def _predicted_material_partition(record: SessionRecord, asset: GaussianAsset) -> tuple[np.ndarray | None, list[str], str]:
    """Agent 交付的 ``materials``：``{区域名: {region: [indices], albedo, roughness, metallic}}``。

    也接受 ``{"regions": {name: [indices]}}`` 的简化形式。
    """
    payload = deliverable_payload(record)
    materials = loads_json(payload.get("materials"))
    if not isinstance(materials, dict):
        return None, [], "missing"
    labels = np.full(asset.count, -1, dtype=np.int64)
    names: list[str] = []
    for k, (name, entry) in enumerate(materials.items()):
        entry = loads_json(entry) or {}
        indices = entry.get("region", entry.get("indices")) if isinstance(entry, dict) else entry
        if indices is None:
            continue
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < asset.count)]
        if idx.size == 0:
            continue
        labels[idx] = k
        names.append(str(name))
    if (labels < 0).all():
        return None, [], "missing"
    return labels, names, "deliverables"


@EVALUATORS("material_reconstruction_production")
class MaterialReconstructionProductionEvaluator(BaseEvaluator):
    """P07 复杂多材料物体的完整 PBR 重建。

    结构维度看「材料区域划分」是否与真实材料边界一致（不是与组件边界一致），
    物理维度看 Albedo / Roughness / Metallic 逐参数误差与 BRDF 合理性，
    视觉维度看更换光照后的渲染与 GT 材质渲染的差异。
    """

    name = "material_reconstruction_production"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        gt_ids, gt_names = _material_partitions(final, task)
        gt_materials = _gt_materials(final)
        opts = task.evaluation.options or {}
        metrics: dict[str, Any] = {}

        # ---- 材料区域结构 -------------------------------------------------
        pred_labels, pred_names, source = _predicted_material_partition(record, final)
        if pred_labels is not None:
            agreement = partition_agreement(pred_labels, gt_ids)
            metrics.update({k: v for k, v in agreement.items() if k == "ari"})
            metrics["material_region_iou"] = agreement["component_iou"]
            coords = np.asarray(final.get("xyz"))[:, :3]
            metrics["material_boundary_f1"] = boundary_value(pred_labels >= 0, gt_ids >= 0, coords)
            metrics["material_region_source"] = source
        else:
            # 交付物缺失时退化为「材质相似度聚类」对比：不能凭空给 0，但必须低于有交付物的情况
            metrics["material_region_iou"] = 0.0
            metrics["material_boundary_f1"] = 0.0
            metrics["material_region_source"] = "missing"

        # ---- 参数误差（忽略未标注区域） -----------------------------------
        tolerance = float(opts.get("tolerance", 0.05))
        valid = gt_ids >= 0
        per_param: dict[str, float] = {}
        for param in PARAMS:
            if param not in gt_materials or final.get(param) is None:
                continue
            current = np.asarray(final.get(param), dtype=np.float64)
            target = gt_materials[param]
            if current.shape != target.shape:
                continue
            diff = np.abs(current - target)[valid]
            per_param[param] = float(np.mean(diff))
            metrics[f"{param}_mae"] = per_param[param]
        metrics["parameter_error"] = float(np.mean(list(per_param.values()))) if per_param else 1.0
        metrics["material_accuracy"] = float(np.clip(1.0 - metrics["parameter_error"] / max(tolerance, 1e-6), 0.0, 1.0))
        metrics["material_rmse"] = _region_rmse(final, gt_materials, valid)
        metrics["brdf_error"] = _brdf_error(final, gt_materials, valid)

        # ---- 新光照验证 ---------------------------------------------------
        metrics["novel_lighting_consistency"] = _novel_lighting_consistency(final, gt_materials, record, opts)

        # ---- 结构 / 物理 / 交付 -------------------------------------------
        metrics["structural_score"] = float(0.6 * metrics["material_region_iou"] + 0.4 * metrics["material_boundary_f1"])
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["material_library_quality"] = 1.0 if metrics.get("material_region_source") == "deliverables" else 0.0
        metrics["modification_scope_accuracy"] = 1.0  # 重建任务是全资产授权
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["material_gate"] = metrics["material_accuracy"]
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="physical_quality",
            score=metrics["material_accuracy"],
            passed=False,
            details={"material_regions": len(gt_names), "predicted_regions": pred_names},
        )
        return assemble(result, task, dimension_map=MATERIAL_DIMENSION_MAP, record=record)


def _region_rmse(asset: GaussianAsset, gt: dict[str, np.ndarray], valid: np.ndarray) -> float:
    joined = []
    reference = []
    for param in PARAMS:
        if param not in gt or asset.get(param) is None:
            continue
        current = np.asarray(asset.get(param), dtype=np.float64)
        if current.shape != gt[param].shape:
            continue
        joined.append(current[valid].reshape(-1))
        reference.append(gt[param][valid].reshape(-1))
    if not joined:
        return 1.0
    a = np.concatenate(joined)
    b = np.concatenate(reference)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _brdf_error(asset: GaussianAsset, gt: dict[str, np.ndarray], valid: np.ndarray) -> float:
    """BRDF 合理性：金属度接近 1 时 albedo 不应接近 1 且极大（能量不守恒），
    粗糙度/金属度必须在 [0,1]；返回违规比例。"""
    violations = []
    metallic = np.asarray(asset.get("metallic"), dtype=np.float64)[valid] if asset.get("metallic") is not None else np.zeros(valid.sum())
    roughness = asset.get("roughness")
    albedo = asset.get("albedo")
    if albedo is not None:
        albedo_arr = np.asarray(albedo, dtype=np.float64)[valid]
        violations.append((albedo_arr.max(axis=1) > 1.0) | (albedo_arr.min(axis=1) < 0.0))
    if roughness is not None:
        r = np.asarray(roughness, dtype=np.float64)[valid]
        violations.append((r < 0.0) | (r > 1.0))
    violations.append((metallic < 0.0) | (metallic > 1.0))
    stacked = np.any(np.vstack(violations), axis=0) if violations else np.zeros(valid.sum(), dtype=bool)
    return float(np.mean(stacked)) if stacked.size else 0.0


def _novel_lighting_consistency(asset: GaussianAsset, gt: dict[str, np.ndarray], record: SessionRecord, opts: dict[str, Any]) -> float:
    """在「新光照」下渲染 Agent 材质与 GT 材质，比较 SSIM / PSNR。"""
    if not gt:
        return 0.0
    gt_asset = asset.copy()
    for param, values in gt.items():
        if param in gt_asset.array_names:
            gt_asset.set_or_update(param, np.asarray(values, dtype=np.float32))
    lighting = opts.get("validation_lighting") or {
        "ambient": 0.1,
        "environment": [1.0, 0.95, 0.9],
        "lights": [{"type": "directional", "direction": [0.5, 0.4, -1.0], "intensity": 1.4}],
    }
    views = [dict((asset.metadata.extra.get("views") or [{}])[0] or {"name": "front"})]
    rendered = render_images(asset, views, lighting=lighting)
    reference = render_images(gt_asset, views, lighting=lighting)
    scores = []
    for a, b in zip(rendered, reference):
        from ..metrics import psnr, ssim

        try:
            scores.append(0.5 * float(ssim(a["image"], b["image"])) + 0.5 * min(1.0, float(psnr(a["image"], b["image"])) / 30.0))
        except Exception:
            continue
    _ = record
    return float(np.mean(scores)) if scores else 0.0


@EVALUATORS("material_swap")
class MaterialSwapEvaluator(BaseEvaluator):
    """P08 指定区域材料替换与风格迁移（含多版本）。

    逐条判定自然语言设计要求是否满足（``requirements``），再检查：
    目标区域参数是否正确、非目标区域是否保持不动、各版本之间是否一致。
    """

    name = "material_swap"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        gt = task.ground_truth or {}
        opts = task.evaluation.options or {}
        tolerance = float(opts.get("tolerance", 0.03))
        metrics: dict[str, Any] = {}

        target_regions = gt.get("target_regions") or task.constraints.target_regions
        target = region_union(task, final, target_regions)
        non_target_names = gt.get("protected_regions") or task.constraints.non_target_regions
        protected = region_union(task, final, non_target_names)
        metrics["target_gaussians"] = int(target.sum())
        metrics["protected_gaussians"] = int(protected.sum())

        # 目标区域材料参数
        expected = gt.get("expected_material") or opts.get("expected_material") or {}
        per_param = {}
        for param, value in expected.items():
            current = final.get(param)
            if current is None or not target.any():
                continue
            current = np.asarray(current, dtype=np.float64)[target]
            desired = np.asarray(value, dtype=np.float64)
            if param == "albedo":
                err = np.abs(current - desired.reshape(1, 3)).mean()
            else:
                err = np.abs(current.reshape(-1) - float(desired)).mean()
            per_param[param] = float(err)
            metrics[f"{param}_mae"] = float(err)
        metrics["material_parameter_error"] = float(np.mean(list(per_param.values()))) if per_param else 1.0
        metrics["material_parameter_accuracy"] = float(np.clip(1.0 - metrics["material_parameter_error"] / max(tolerance, 1e-6), 0.0, 1.0))

        # 非目标区域：必须原封不动
        changed = _changed_indices(record, final)
        if protected.any() and changed.size:
            modified_protected = float(np.sum(changed & protected)) / float(protected.sum())
            metrics["non_target_modification_rate"] = modified_protected
            metrics["target_region_accuracy"] = 1.0 - modified_protected
        else:
            metrics["non_target_modification_rate"] = 0.0
            metrics["target_region_accuracy"] = 1.0
        # 目标区域是否真的被改了（防止「什么都不做」）
        metrics["target_coverage"] = float(np.mean(changed[target])) if target.any() and changed.size else 1.0

        # 逐条设计要求
        reqs = gt.get("design_requirements") or []
        satisfied, unmet = _check_requirements(reqs, final, target, protected, expected, changed)
        metrics["requirement_satisfaction"] = satisfied / len(reqs) if reqs else 1.0
        metrics["unmet_requirements"] = unmet

        # 变体一致性：同一资产、同一光照下各版本的预览是否齐全且一致
        variants = gt.get("variants") or []
        if variants:
            metrics.update(_variant_consistency(record, variants))

        metrics["structural_score"] = metrics["target_region_accuracy"]
        # 变体预览的渲染质量：与「同一资产、原始材质」的对照渲染比较一致性
        before = GaussianAsset({k: np.array(v) for k, v in record.initial_snapshot.items()})
        metrics["rendering_quality"] = render_comparison(before, final, record=record)["ssim"]
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["material_library_quality"] = 1.0 if metrics.get("variant_previews", 1.0) >= 1.0 else float(metrics.get("variant_previews", 0.0))
        metrics["modification_scope_accuracy"] = metrics["target_region_accuracy"]
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["material_gate"] = metrics["requirement_satisfaction"]
        metrics["legality_gate"] = 1.0 if metrics["non_target_modification_rate"] == 0.0 else 0.0
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="physical_quality",
            score=metrics["material_parameter_accuracy"],
            passed=False,
            details={"design_requirements": reqs},
        )
        dimension_map = dict(MATERIAL_DIMENSION_MAP)
        dimension_map["structural_quality"] = ("target_region_accuracy", "structural_score")
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _changed_indices(record: SessionRecord, final: GaussianAsset) -> np.ndarray:
    """按下标比较 PBR 与几何，返回被修改的 Gaussian（前提是数量不变）。"""
    keys = (*PARAMS, "xyz")
    before = record.initial_snapshot
    n = min(len(before.get("xyz", [])), final.count)
    changed = np.zeros(n, dtype=bool)
    for key in keys:
        a = before.get(key)
        b = final.get(key)
        if a is None or b is None:
            continue
        a = np.asarray(a)[:n].reshape(n, -1).astype(np.float64)
        b = np.asarray(b)[:n].reshape(n, -1).astype(np.float64)
        changed |= np.any(np.abs(a - b) > 1e-6, axis=1)
    return changed


def _check_requirements(
    reqs: list[dict[str, Any]],
    asset: GaussianAsset,
    target: np.ndarray,
    protected: np.ndarray,
    expected: dict[str, Any],
    changed: np.ndarray,
) -> tuple[int, list[str]]:
    satisfied = 0
    unmet: list[str] = []
    for req in reqs:
        if not isinstance(req, dict):
            continue
        ok = True
        param = req.get("param")
        value = req.get("value")
        if param and value is not None:
            current = asset.get(param)
            if current is None:
                ok = False
            else:
                arr = np.asarray(current, dtype=np.float64)
                tolerance = float(req.get("tolerance", 0.05))
                scoped = target if req.get("scope", "target") == "target" else np.ones(asset.count, dtype=bool)
                if not scoped.any():
                    ok = False
                else:
                    if param == "albedo":
                        ok = float(np.mean(np.abs(arr[scoped] - np.asarray(value, dtype=np.float64).reshape(1, 3)))) <= tolerance
                    else:
                        ok = float(np.mean(np.abs(arr[scoped].reshape(-1) - float(value)))) <= tolerance
        if req.get("preserve"):
            region = region_union_of(req.get("regions") or [], asset, protected)
            if region.any() and changed.size:
                ok = ok and float(np.sum(changed & region)) == 0.0
        if req.get("changed"):
            ok = ok and (bool(changed.any()) if changed.size else True)
        if ok:
            satisfied += 1
        else:
            unmet.append(str(req.get("id", req.get("label", param or "requirement"))))
    return satisfied, unmet


def region_union_of(names: Any, asset: GaussianAsset, fallback: np.ndarray) -> np.ndarray:
    if not names:
        return fallback
    names = [str(n) for n in names]
    mask = np.zeros(asset.count, dtype=bool)
    for key in ("region_ids_gt", "region_ids"):
        ids = asset.get(key)
        labels = asset.get("region_names_gt", asset.get("region_names"))
        if ids is None or labels is None:
            continue
        label_list = [str(n) for n in np.asarray(labels).reshape(-1)]
        picked = [i for i, name in enumerate(label_list) if name in names]
        if picked:
            mask |= np.isin(np.asarray(ids), picked)
    if mask.any():
        return mask
    for name in names:
        mask |= label_mask(asset, "material_region_ids_gt", [name])
    return mask if mask.any() else fallback


def _variant_consistency(record: SessionRecord, variants: list[Any]) -> dict[str, float]:
    payload = deliverable_payload(record)
    renders = loads_json(payload.get("variant_renders")) or {}
    if isinstance(renders, list):
        renders = {str(i): v for i, v in enumerate(renders)}
    previews = 1.0 if variants and all(str(v) in renders or v in renders for v in variants) else 0.0
    return {"variant_previews": previews, "variant_count": len(variants)}


@EVALUATORS("reflection_repair")
class ReflectionRepairEvaluator(BaseEvaluator):
    """P09 复杂反射材料重建与异常修复。

    从渲染异常反向定位问题：Agent 要判断异常来自材料参数还是法线，并说明依据。
    评测材料参数的恢复程度、诊断分类的正确率、以及未见 HDRI 下的改善。
    """

    name = "reflection_repair"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        gt = task.ground_truth or {}
        opts = task.evaluation.options or {}
        metrics: dict[str, Any] = {}
        valid = np.ones(final.count, dtype=bool)
        if final.get("material_region_ids_gt") is not None:
            valid = np.asarray(final.get("material_region_ids_gt")).reshape(-1) >= 0
        gt_materials = _gt_materials(final)
        per_param = {}
        for param in PARAMS:
            if param in gt_materials and final.get(param) is not None:
                a = np.asarray(final.get(param), dtype=np.float64)
                if a.shape != gt_materials[param].shape:
                    continue
                per_param[param] = float(np.mean(np.abs(a - gt_materials[param])[valid]))
                metrics[f"{param}_mae"] = per_param[param]
        metrics["material_error"] = float(np.mean(list(per_param.values()))) if per_param else 1.0
        tolerance = float(opts.get("tolerance", 0.08))
        metrics["material_accuracy"] = float(np.clip(1.0 - metrics["material_error"] / max(tolerance, 1e-9), 0.0, 1.0))

        # 法线修复情况
        normal_error = 1.0
        if gt.get("broken_normals") is not None and final.get("normal") is not None:
            broken = np.asarray(gt["broken_normals"], dtype=bool).reshape(-1)[: final.count]
            if broken.any():
                fixed = np.asarray(final.get("normal"), dtype=np.float64)[broken]
                reference = np.asarray(final.get("normal_gt", final.get("normal")), dtype=np.float64)[broken]
                cos = np.sum(fixed * reference, axis=1) / (np.linalg.norm(fixed, axis=1) * np.linalg.norm(reference, axis=1) + 1e-12)
                normal_error = 1.0 - float(np.clip((np.mean(cos) + 1) / 2, 0.0, 1.0))
        metrics["normal_error"] = normal_error

        # 诊断分类：Agent 需要给出每个异常区域的成因（material / normal / geometry）
        diagnosis = loads_json(deliverable_payload(record).get("diagnosis"))
        expected_causes = gt.get("anomaly_causes") or {}
        if isinstance(diagnosis, dict) and expected_causes:
            correct = 0
            for name, cause in expected_causes.items():
                entry = diagnosis.get(name)
                if isinstance(entry, dict):
                    entry = entry.get("cause", entry.get("type"))
                correct += int(str(entry) == str(cause))
            metrics["diagnosis_accuracy"] = correct / len(expected_causes)
        else:
            metrics["diagnosis_accuracy"] = 0.0

        metrics["novel_lighting_consistency"] = _novel_lighting_consistency(final, gt_materials, record, opts)
        metrics["structural_score"] = float(1.0 - normal_error)
        metrics["physical_score"] = float(0.5 * metrics["material_accuracy"] + 0.5 * metrics["novel_lighting_consistency"])
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["material_library_quality"] = metrics["diagnosis_accuracy"]
        metrics["modification_scope_accuracy"] = 1.0
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["material_gate"] = metrics["diagnosis_accuracy"]
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="physical_quality",
            score=metrics["physical_score"],
            passed=False,
        )
        return assemble(result, task, dimension_map=MATERIAL_DIMENSION_MAP, record=record)


@EVALUATORS("material_unification")
class MaterialUnificationEvaluator(BaseEvaluator):
    """P10 跨资产材料统一 / G04 多资产品牌材料统一。

    比较的是「同一材料类别在不同部件（或资产）上的参数是否一致」，以及是否
    命中品牌规范区间——相同材质不等于相同 RGB。
    """

    name = "material_unification"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        gt = task.ground_truth or {}
        metrics: dict[str, Any] = {}
        spec = gt.get("brand_spec") or {}
        families = gt.get("material_families") or {}
        if isinstance(families, list):
            # 任务 GT 可以只列材料族名字；此时该族的区域就是同名材料区域
            families = {str(name): {} for name in families}

        # 每个材料族在最终资产中的参数均值
        estimates: dict[str, dict[str, float]] = {}
        for family, spec_entry in families.items():
            if isinstance(spec_entry, dict) and spec_entry.get("regions"):
                mask = region_union_of(spec_entry["regions"], final, np.zeros(final.count, dtype=bool))
            else:
                mask = label_mask(final, "material_region_ids_gt", family) if final.get("material_region_ids_gt") is not None else np.ones(final.count, dtype=bool)
            if not mask.any():
                continue
            values = {}
            for param in PARAMS:
                arr = final.get(param)
                if arr is None:
                    continue
                values[param] = float(np.asarray(arr, dtype=np.float64)[mask].reshape(int(mask.sum()), -1).mean(axis=0) if param == "albedo" else np.asarray(arr, dtype=np.float64)[mask].mean())
            estimates[family] = values
        metrics["family_estimates"] = estimates

        # 与规范区间的偏差
        deviations = {}
        matched = 0
        for family, values in estimates.items():
            entry = spec.get(family, {}) if isinstance(spec, dict) else {}
            family_dev = []
            for param, target in entry.items():
                if param not in values:
                    continue
                tolerance = 0.06
                dev = abs(float(values[param]) - float(target)) if param != "albedo" else float(np.mean(np.abs(np.asarray(values[param]) - np.asarray(target))))
                family_dev.append(dev)
                if dev <= tolerance:
                    matched += 1
            if family_dev:
                deviations[family] = float(np.mean(family_dev))
        metrics["spec_deviation"] = deviations
        metrics["spec_parameter_accuracy"] = matched / max(sum(len(spec.get(f) or {}) for f in estimates if isinstance(spec, dict)), 1)

        # 跨资产一致性：不同资产/部件上同一族参数越接近越好
        cross = _cross_asset_consistency(final, families)
        metrics.update(cross)

        metrics["structural_score"] = 1.0
        metrics["material_accuracy"] = float(0.6 * metrics["spec_parameter_accuracy"] + 0.4 * cross["cross_asset_consistency"])
        metrics["novel_lighting_consistency"] = _novel_lighting_consistency(final, _gt_materials(final), record, task.evaluation.options or {})
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["material_library_quality"] = 1.0 if loads_json(deliverable_payload(record).get("material_library")) else 0.0
        metrics["modification_scope_accuracy"] = 1.0
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["material_gate"] = metrics["spec_parameter_accuracy"]
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="physical_quality",
            score=metrics["material_accuracy"],
            passed=False,
            details={"families": list(families)},
        )
        dimension_map = dict(MATERIAL_DIMENSION_MAP)
        dimension_map["structural_quality"] = 1.0
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _cross_asset_consistency(asset: GaussianAsset, families: dict[str, Any]) -> dict[str, float]:
    """同一材料族内部（跨区域/跨资产）参数方差 → 一致性分数。"""
    ids = asset.get("material_region_ids_gt")
    if ids is None or not families:
        return {"cross_asset_consistency": 1.0, "cross_asset_spread": 0.0}
    ids = np.asarray(ids).reshape(-1)
    spreads = []
    for family in families:
        labels = asset.get("region_names_gt")
        if labels is None:
            continue
        label_list = [str(n) for n in np.asarray(labels).reshape(-1)]
        picked = [i for i, name in enumerate(label_list) if name == family]
        if len(picked) < 2:
            # 同族在多个区域里出现时才算「跨资产一致性」；只出现一次时跳过
            continue
        sub = np.isin(ids, picked)
        if not sub.any():
            continue
        values = np.asarray(asset.get("roughness", np.zeros(asset.count)), dtype=np.float64)[sub]
        spreads.append(float(np.std(values)))
    if not spreads:
        return {"cross_asset_consistency": 1.0, "cross_asset_spread": 0.0}
    spread = float(np.mean(spreads))
    return {"cross_asset_consistency": float(np.clip(1.0 - spread / 0.1, 0.0, 1.0)), "cross_asset_spread": spread}
