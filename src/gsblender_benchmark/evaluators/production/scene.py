"""场景 / 工程 / 创作类生产评测：P11–P16。

* **场景**（P11 / P12）：构图、曝光、光照合理性与「不能为了好看改材质」；
* **工程**（P13 / P16）：交付物跨平台后是否保留语义、材料与可编辑性；版本管理与回退；
* **创作**（P14 / P15）：动画的运动正确性 / 穿插检测，以及参考设计图的还原度。

图像类交付物从会话产物（``render_view(save_as=...)``）里取；拿不到图像时，
对应维度会以 0 分明确暴露「没有交付渲染」，而不是悄悄给满分。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from ..metrics import ssim
from ..rendering.quality import render_comparison
from .common import (
    assemble,
    deliverable_completeness,
    deliverable_payload,
    load_reference_image,
    loads_json,
    read_image,
    region_union,
)

__all__ = [
    "ProductSceneEvaluator",
    "MultiSceneEvaluator",
    "DeliveryEvaluator",
    "AnimationEvaluator",
    "ReferenceRedesignEvaluator",
    "VersioningEvaluator",
    "SCENE_DIMENSION_MAP",
    "ENGINEERING_DIMENSION_MAP",
    "CREATION_DIMENSION_MAP",
]

SCENE_DIMENSION_MAP = {
    "structural_quality": ("rendering_consistency", "silhouette_preservation"),
    "visual_quality": ("visual_score", "composition", "exposure"),
    "physical_quality": ("material_consistency", "scene_lighting_validity"),
    "editability": None,
    "production_quality": ("deliverable_completeness", "export_success"),
}

ENGINEERING_DIMENSION_MAP = {
    "structural_quality": ("semantic_preservation", "structure_preservation"),
    "visual_quality": ("appearance_preservation",),
    "physical_quality": ("material_preservation",),
    "editability": ("editability_preserved",),
    "production_quality": ("export_success", "deliverable_completeness"),
}

CREATION_DIMENSION_MAP = {
    "structural_quality": ("motion_accuracy", "pivot_accuracy", "structure_preservation"),
    "visual_quality": ("rendering_quality", "reference_similarity"),
    "physical_quality": ("material_consistency",),
    "editability": ("rig_quality", "animation_completion"),
    "production_quality": ("deliverable_completeness", "export_success"),
}


def _images(record: SessionRecord) -> list[dict[str, Any]]:
    """会话里所有渲染图（含交付渲染）。"""
    out = []
    for index, obs in enumerate(record.observations):
        if obs.image is None:
            continue
        name = (obs.artifact or {}).get("name") or f"observation_{index:04d}"
        out.append({"name": str(name), "image": np.asarray(obs.image, dtype=np.float32), "camera": obs.camera, "lighting": obs.lighting})
    return out


def _named(images: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for item in images:
        if name in item["name"] or (name in item["name"].replace("deliverable_", "")):
            return item
    return None


def _exposure_stats(image: np.ndarray) -> dict[str, float]:
    lum = image[..., :3].mean(axis=-1) if image.ndim == 3 else image
    return {
        "mean": float(lum.mean()),
        "overexposed": float(np.mean(lum >= 0.995)),
        "underexposed": float(np.mean(lum <= 0.02)),
        "foreground": float(np.mean(lum > 0.02)),
    }


def _composition_score(image: np.ndarray, subject_mask: np.ndarray | None = None) -> float:
    """构图：主体覆盖率落在 [0.15, 0.7] 区间内、且没有贴边裁切。"""
    h, w = image.shape[:2]
    if subject_mask is None:
        lum = image[..., :3].mean(axis=-1) if image.ndim == 3 else image
        subject_mask = lum > 0.03
    coverage = float(subject_mask.mean())
    if coverage <= 0:
        return 0.0
    target = 0.38
    coverage_score = float(np.clip(1.0 - abs(coverage - target) / target, 0.0, 1.0))
    border = float(np.mean(np.concatenate([subject_mask[0], subject_mask[-1], subject_mask[:, 0], subject_mask[:, -1]])))
    border_score = float(np.clip(1.0 - border * 4.0, 0.0, 1.0))
    return float(0.6 * coverage_score + 0.4 * border_score)


def _asset(record: SessionRecord) -> GaussianAsset:
    return GaussianAsset({k: np.array(v) for k, v in record.initial_snapshot.items()})


def _final(record: SessionRecord, asset: GaussianAsset | None) -> GaussianAsset:
    return asset if asset is not None else GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})


def _material_fingerprint(asset: GaussianAsset) -> np.ndarray:
    parts = []
    for param in ("albedo", "roughness", "metallic"):
        values = asset.get(param)
        if values is None:
            continue
        arr = np.asarray(values, dtype=np.float64).reshape(asset.count, -1)
        parts.append(arr.mean(axis=0))
    return np.concatenate(parts) if parts else np.zeros(0)


@EVALUATORS("product_scene")
class ProductSceneEvaluator(BaseEvaluator):
    """P11 电商级产品展示场景（G02 也复用它的渲染部分）。"""

    name = "product_scene"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        initial = _asset(record)
        gt = task.ground_truth or {}
        options = task.evaluation.options or {}
        images = _images(record)
        metrics: dict[str, Any] = {"renders": len(images)}

        required = gt.get("required_views") or [item if isinstance(item, str) else item.get("name") for item in task.input.deliverables or []]
        required = [str(name) for name in required if name]
        found = {name: _named(images, name) is not None for name in required if name not in ("blender_project", "report")}
        metrics["required_views"] = found
        metrics["views_delivered"] = (sum(found.values()) / len(found)) if found else 0.0

        stats = [_exposure_stats(item["image"]) for item in images] or [_exposure_stats(np.zeros((1, 1, 3)))]
        metrics.update(
            {
                "exposure": float(1.0 - max(s["overexposed"] for s in stats)),
                "black_level": float(1.0 - np.mean([s["underexposed"] for s in stats])),
                "mean_luminance": float(np.mean([s["mean"] for s in stats])),
            }
        )
        metrics["composition"] = float(np.mean([_composition_score(item["image"]) for item in images])) if images else 0.0

        # 材质不能被「灯光调色」改掉：与原始资产的材料参数必须一致
        before_fp = _material_fingerprint(initial)
        after_fp = _material_fingerprint(final)
        if before_fp.size == after_fp.size and before_fp.size:
            metrics["material_drift"] = float(np.max(np.abs(before_fp - after_fp)))
            metrics["material_consistency"] = 1.0 if metrics["material_drift"] <= 1e-6 else float(max(0.0, 1.0 - metrics["material_drift"] * 5))
        else:
            metrics["material_consistency"] = 0.0
        cross = render_comparison(initial, final, record=record)
        metrics["rendering_consistency"] = cross["ssim"]
        metrics["silhouette_preservation"] = cross["silhouette_iou"]

        lighting = _scene_lighting(payload=deliverable_payload(record))
        metrics["scene_lighting_validity"] = _lighting_validity(lighting, options)
        metrics["visual_score"] = float(
            0.35 * metrics["composition"] + 0.25 * metrics["views_delivered"] + 0.2 * metrics["exposure"] + 0.2 * metrics["black_level"]
        )
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["export_success"] = 1.0 if delivery["missing"] == [] else 0.0
        metrics["modification_scope_accuracy"] = metrics["material_consistency"]
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["quality_gate"] = metrics["views_delivered"]
        metrics["legality_gate"] = metrics["material_consistency"]
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="visual_score",
            score=metrics["visual_score"],
            passed=False,
        )
        return assemble(result, task, dimension_map=SCENE_DIMENSION_MAP, record=record)


def _scene_lighting(payload: dict[str, Any]) -> dict[str, Any]:
    value = loads_json(payload.get("lighting")) or loads_json(payload.get("scene")) or {}
    return value if isinstance(value, dict) else {}


def _lighting_validity(lighting: dict[str, Any], options: dict[str, Any]) -> float:
    """光照合理性：必须有至少一个光源或环境光，且各光源强度在预算内。"""
    if not lighting:
        return 0.0
    lights = lighting.get("lights") or []
    ambient = lighting.get("ambient")
    budget = float(options.get("light_intensity_budget", 8.0))
    total = float(ambient or 0.0) + sum(float(light.get("intensity", 1.0)) for light in lights if isinstance(light, dict))
    has_source = bool(lights) or (ambient is not None and isinstance(ambient, (int, float)) and float(ambient) > 0)
    return float(0.5 * float(has_source) + 0.5 * float(min(1.0, budget / max(total, 1e-9))))


@EVALUATORS("multi_scene")
class MultiSceneEvaluator(BaseEvaluator):
    """P12 多场景、多光照资产适配。

    三个场景共用一套材质、各自的环境光/相机；难点是区分「场景调整」与「材质修改」。
    """

    name = "multi_scene"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        initial = _asset(record)
        gt = task.ground_truth or {}
        payload = deliverable_payload(record)
        scenes = gt.get("scenes") or []
        layout = loads_json(payload.get("scene_layout")) or loads_json(payload.get("layout")) or {}
        presented = {}
        if isinstance(layout, dict):
            for scene in scenes:
                entry = layout.get(scene)
                if isinstance(entry, dict):
                    has_camera = bool(entry.get("camera"))
                    has_lighting = bool(entry.get("lighting"))
                    presented[scene] = 0.5 * has_camera + 0.5 * has_lighting
                elif entry is not None:
                    presented[scene] = 1.0
        metrics: dict[str, Any] = {
            "scenes_required": len(scenes),
            "scenes_presented": presented,
            "scene_completeness": float(np.mean(list(presented.values()))) if presented else 0.0,
        }
        images = _images(record)
        per_scene = {}
        for scene in scenes:
            image = _named(images, scene)
            per_scene[scene] = _exposure_stats(image["image"]) if image else None
        metrics["per_scene_exposure"] = per_scene
        delivered = sum(1 for v in per_scene.values() if v is not None)
        metrics["renders_delivered"] = delivered / len(scenes) if scenes else 0.0
        metrics["exposure"] = float(np.mean([1.0 - v["overexposed"] for v in per_scene.values() if v])) if delivered else 0.0

        # 材质只允许「副本」改，主版本必须保持原样；三次场景之间参数也要一致
        before_fp = _material_fingerprint(initial)
        after_fp = _material_fingerprint(final)
        metrics["material_consistency"] = 1.0 if before_fp.size == after_fp.size and np.max(np.abs(before_fp - after_fp)) <= 1e-6 else 0.0
        variants = loads_json(payload.get("scene_variants")) or {}
        metrics["scene_variants"] = float(len(variants)) / len(scenes) if scenes and isinstance(variants, dict) else 0.0
        metrics["visual_score"] = float(
            0.35 * metrics["scene_completeness"] + 0.35 * metrics["renders_delivered"] + 0.2 * metrics["exposure"] + 0.1 * metrics["scene_variants"]
        )
        metrics["rendering_consistency"] = render_comparison(initial, final, record=record)["ssim"]
        metrics["silhouette_preservation"] = 1.0
        metrics["scene_lighting_validity"] = 1.0 if metrics["scene_completeness"] >= 1.0 else metrics["scene_completeness"]
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["export_success"] = 1.0 if not delivery["missing"] else 0.0
        metrics["modification_scope_accuracy"] = metrics["material_consistency"]
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["legality_gate"] = metrics["material_consistency"]
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="visual_score",
            score=metrics["visual_score"],
            passed=False,
        )
        return assemble(result, task, dimension_map=SCENE_DIMENSION_MAP, record=record)


@EVALUATORS("delivery")
class DeliveryEvaluator(BaseEvaluator):
    """P13 多平台资产交付。

    评价重点不是「文件导出成功」，而是跨平台后**语义、材料、可编辑性**是否保留：
    Agent 给出的导出描述与 GT 结构比对（组件数、材质区域、PBR 参数、坐标系、单位）。
    """

    name = "delivery"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = task.ground_truth or {}
        payload = deliverable_payload(record)
        exports = loads_json(payload.get("exports")) or {}
        if isinstance(exports, list):
            exports = {str(i): e for i, e in enumerate(exports)}
        package = loads_json(payload.get("package")) or loads_json(payload.get("metadata")) or {}
        metadata = package.get("metadata", package) if isinstance(package, dict) else {}
        metrics: dict[str, Any] = {}

        targets = gt.get("export_targets") or ["blender", "web"]
        present = {target: bool(exports.get(target) or exports.get(f"{target}.glb") or exports.get(f"{target}.splat")) for target in targets}
        metrics["targets"] = present
        metrics["export_success"] = float(np.mean(list(present.values()))) if present else 0.0

        expected_components = gt.get("expected_components")
        reported_components = _count_components(metadata)
        if expected_components:
            metrics["structure_preservation"] = float(min(1.0, reported_components / expected_components))
        else:
            metrics["structure_preservation"] = 1.0

        expected_materials = gt.get("expected_materials")
        reported_materials = len(metadata.get("materials") or {}) if isinstance(metadata, dict) else 0
        if expected_materials:
            metrics["material_preservation"] = float(min(1.0, reported_materials / expected_materials))
        else:
            metrics["material_preservation"] = 1.0

        metrics["semantic_preservation"] = 1.0 if _has_semantics(metadata, gt) else 0.0
        metrics["units_present"] = 1.0 if isinstance(metadata, dict) and metadata.get("units") else 0.0
        metrics["coordinate_system_present"] = 1.0 if isinstance(metadata, dict) and (metadata.get("up_axis") or metadata.get("coordinate_system")) else 0.0

        # 重新导入后的外观：Agent 至少要在导出前后各渲染一次同视角
        images = _images(record)
        if len(images) >= 2:
            a, b = images[0]["image"], images[-1]["image"]
            metrics["appearance_preservation"] = float(ssim(a, b)) if a.shape == b.shape else 0.0
        else:
            metrics["appearance_preservation"] = 0.0
        metrics["editability_preserved"] = float(
            0.4 * metrics["structure_preservation"] + 0.3 * metrics["material_preservation"] + 0.3 * metrics["semantic_preservation"]
        )
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["modification_scope_accuracy"] = 1.0
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["delivery_gate"] = metrics["export_success"]
        metrics["legality_gate"] = metrics["semantic_preservation"]
        score = float(0.5 * metrics["export_success"] + 0.5 * metrics["editability_preserved"])
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="export_success",
            score=score,
            passed=False,
        )
        return assemble(result, task, dimension_map=ENGINEERING_DIMENSION_MAP, record=record)


def _count_components(metadata: Any) -> int:
    if not isinstance(metadata, dict):
        return 0
    comps = metadata.get("components")
    if isinstance(comps, (list, dict)):
        return len(comps)
    try:
        return int(metadata.get("component_count") or 0)
    except (TypeError, ValueError):
        return 0


def _has_semantics(metadata: Any, gt: dict[str, Any]) -> bool:
    if not isinstance(metadata, dict):
        return False
    for key in gt.get("required_metadata") or ("components", "material_regions"):
        if key in metadata and metadata[key]:
            continue
        if key.endswith("s") and key[:-1] in metadata and metadata[key[:-1]]:
            continue
        return False
    return True


@EVALUATORS("product_animation")
class AnimationEvaluator(BaseEvaluator):
    """P14 可交互产品动画制作 / G03 的动画部分。

    3DGS 没有骨骼，考察的是 Agent 能否构建合理的组件运动控制层：
    关键帧、Pivot、运动轴、穿插检测与时间一致性。
    """

    name = "product_animation"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = task.ground_truth or {}
        payload = deliverable_payload(record)
        animation = loads_json(payload.get("animation")) or loads_json(payload.get("timeline")) or {}
        tracks = _tracks(animation)
        metrics: dict[str, Any] = {"tracks": len(tracks)}

        expected = gt.get("animated_parts") or []
        metrics["animated_parts"] = sorted(tracks)
        metrics["motion_accuracy"] = float(len(set(expected) & set(tracks)) / len(expected)) if expected else 0.0

        axis_hits = 0
        for name, axis in (gt.get("motion_axes") or {}).items():
            track = tracks.get(name) or {}
            reported = track.get("axis") or track.get("rotation_axis") or track.get("direction")
            if reported is not None and _same_axis(np.asarray(reported, dtype=np.float64), np.asarray(axis, dtype=np.float64)):
                axis_hits += 1
        metrics["axis_accuracy"] = axis_hits / len(gt["motion_axes"]) if gt.get("motion_axes") else metrics["motion_accuracy"]

        pivots = gt.get("pivots") or {}
        pivot_hits = 0
        for name, pivot in pivots.items():
            reported = (tracks.get(name) or {}).get("pivot")
            if reported is not None and np.linalg.norm(np.asarray(reported, dtype=np.float64) - np.asarray(pivot, dtype=np.float64)) <= 0.05:
                pivot_hits += 1
        metrics["pivot_accuracy"] = pivot_hits / len(pivots) if pivots else 0.0

        collisions = _collision_rate(animation, gt.get("collision_pairs") or [])
        metrics["collision_rate"] = collisions
        metrics["collision_gate"] = 1.0 if collisions <= float(task.evaluation.options.get("max_collision_rate", 0.0)) else 0.0
        metrics["temporal_consistency"] = _temporal_consistency(tracks)
        images = _images(record)
        metrics["frames_delivered"] = float(min(1.0, len(images) / float(gt.get("expected_frames", 3))))
        metrics["rendering_quality"] = float(np.mean([_composition_score(i["image"]) for i in images])) if images else 0.0

        metrics["rig_quality"] = float(0.5 * metrics["axis_accuracy"] + 0.5 * metrics["pivot_accuracy"])
        metrics["animation_completion"] = float(0.5 * metrics["motion_accuracy"] + 0.5 * metrics["frames_delivered"])
        metrics["structure_preservation"] = metrics["motion_accuracy"]
        metrics["material_consistency"] = 1.0
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["export_success"] = 1.0 if not delivery["missing"] else 0.0
        metrics["modification_scope_accuracy"] = 1.0
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="motion_accuracy",
            score=float(0.5 * metrics["motion_accuracy"] + 0.3 * metrics["rig_quality"] + 0.2 * metrics["temporal_consistency"]),
            passed=False,
        )
        return assemble(result, task, dimension_map=CREATION_DIMENSION_MAP, record=record)


def _tracks(animation: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(animation, dict):
        return {}
    tracks = animation.get("tracks") or animation.get("components") or animation
    out: dict[str, dict[str, Any]] = {}
    if isinstance(tracks, dict):
        for name, value in tracks.items():
            if isinstance(value, dict):
                out[str(name)] = value
            elif isinstance(value, list):
                out[str(name)] = {"keyframes": value}
    elif isinstance(tracks, list):
        for item in tracks:
            if isinstance(item, dict) and "name" in item:
                out[str(item["name"])] = item
    return out


def _same_axis(a: np.ndarray, b: np.ndarray) -> bool:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return False
    return abs(float(np.dot(a / na, b / nb))) >= 0.95


def _collision_rate(animation: Any, pairs: list[Any]) -> float:
    if not pairs:
        return 0.0
    reported = animation.get("collisions") if isinstance(animation, dict) else None
    reported = loads_json(reported) or []
    if isinstance(reported, dict):
        reported = list(reported)
    hit = {tuple(sorted(str(x) for x in pair)) for pair in reported if isinstance(pair, (list, tuple)) and len(pair) == 2}
    expected = {tuple(sorted(str(x) for x in pair)) for pair in pairs if isinstance(pair, (list, tuple)) and len(pair) == 2}
    undetected = expected - hit
    spurious = hit - expected
    return float((len(undetected) + len(spurious)) / max(len(expected), 1))


def _temporal_consistency(tracks: dict[str, dict[str, Any]]) -> float:
    """关键帧时间单调、首尾姿态可复位、没有跳变。"""
    if not tracks:
        return 0.0
    scores = []
    for track in tracks.values():
        frames = track.get("keyframes") or track.get("keys") or []
        if not isinstance(frames, list) or len(frames) < 2:
            scores.append(0.0)
            continue
        times = [float(f.get("time", f.get("t", i))) for i, f in enumerate(frames) if isinstance(f, dict)]
        monotonic = all(b > a for a, b in zip(times, times[1:]))
        first, last = frames[0], frames[-1]
        resets = _same_pose(first, last) if isinstance(first, dict) and isinstance(last, dict) else False
        scores.append((0.5 if monotonic else 0.0) + (0.5 if resets else 0.0))
    return float(np.mean(scores))


def _same_pose(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("position", "translation", "rotation", "scale")
    for key in keys:
        if key in a and key in b:
            if not np.allclose(np.asarray(a[key], dtype=np.float64), np.asarray(b[key], dtype=np.float64), atol=1e-3):
                return False
    return True


@EVALUATORS("reference_redesign")
class ReferenceRedesignEvaluator(BaseEvaluator):
    """P15 基于参考设计图的 3DGS 外观改造。

    参考图只描述「目标外观」，不能通过修改非目标几何去凑相似度，
    因此同时评：参考视角相似度、目标/非目标修改范围、结构保持。
    """

    name = "reference_redesign"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = _final(record, asset)
        gt = task.ground_truth or {}
        opts = task.evaluation.options or {}
        metrics: dict[str, Any] = {}
        reference = load_reference_image(record, opts.get("reference_image")) or _reference_asset_image(task)
        images = _images(record)
        required = gt.get("reference_view") or "reference"
        render = _named(images, str(required)) or (images[-1] if images else None)
        if reference is not None and render is not None:
            metrics["reference_similarity"] = float(max(0.0, ssim(render["image"], reference)))
        else:
            metrics["reference_similarity"] = 0.0

        target = region_union(task, final, gt.get("target_regions") or task.constraints.target_regions)
        protected = region_union(task, final, gt.get("protected_regions") or task.constraints.non_target_regions)
        changed = _changed_final(record, final)
        if protected.any() and changed.size:
            metrics["non_target_modification_rate"] = float(np.sum(changed & protected)) / float(protected.sum())
        else:
            metrics["non_target_modification_rate"] = 0.0
        metrics["target_region_accuracy"] = 1.0 - metrics["non_target_modification_rate"]
        # 几何不能被改：只允许材质/属性变化
        geometry_before = np.asarray(record.initial_snapshot["xyz"], dtype=np.float64)
        geometry_after = np.asarray(final.get("xyz"), dtype=np.float64)
        metrics["structure_preservation"] = 1.0 if geometry_before.shape == geometry_after.shape and np.max(np.abs(geometry_before - geometry_after)) <= 1e-6 else 0.0

        expected = gt.get("expected_material") or {}
        errs = []
        for param, value in expected.items():
            arr = final.get(param)
            if arr is None or not target.any():
                continue
            current = np.asarray(arr, dtype=np.float64)[target]
            desired = np.asarray(value, dtype=np.float64)
            errs.append(float(np.mean(np.abs(current - desired.reshape(1, 3))) if param == "albedo" else np.mean(np.abs(current.reshape(-1) - float(desired)))))
        metrics["material_error"] = float(np.mean(errs)) if errs else 1.0
        metrics["material_consistency"] = float(np.clip(1.0 - metrics["material_error"] / 0.1, 0.0, 1.0))
        metrics["version_preserved"] = 1.0 if deliverable_payload(record).get("comparison_report") else 0.0
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["export_success"] = 1.0 if not delivery["missing"] else 0.0
        metrics["rendering_quality"] = metrics["reference_similarity"]
        metrics["modification_scope_accuracy"] = metrics["target_region_accuracy"]
        metrics["recovery_reproducibility"] = (record.recovered_failures / record.recoverable_failures) if record.recoverable_failures else 1.0
        metrics["legality_gate"] = metrics["structure_preservation"]
        score = float(0.5 * metrics["reference_similarity"] + 0.3 * metrics["target_region_accuracy"] + 0.2 * metrics["structure_preservation"])
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="reference_similarity",
            score=score,
            passed=False,
        )
        return assemble(result, task, dimension_map=CREATION_DIMENSION_MAP, record=record)


def _reference_asset_image(task: BenchmarkTask) -> np.ndarray | None:
    """参考图：优先任务 ``input.images``；路径相对任务文件解析。"""
    from pathlib import Path

    for entry in task.input.images or []:
        path = Path(entry)
        if not path.is_absolute() and task.source_path:
            path = Path(task.source_path).parent / path
        if path.is_file():
            return read_image(path)
    return None


def _changed_final(record: SessionRecord, final: GaussianAsset) -> np.ndarray:
    n = min(int(np.asarray(record.initial_snapshot["xyz"]).shape[0]), final.count)
    changed = np.zeros(n, dtype=bool)
    for key in ("albedo", "roughness", "metallic", "xyz"):
        a = record.initial_snapshot.get(key)
        b = final.get(key)
        if a is None or b is None:
            continue
        a = np.asarray(a)[:n].reshape(n, -1).astype(np.float64)
        b = np.asarray(b)[:n].reshape(n, -1).astype(np.float64)
        changed |= np.any(np.abs(a - b) > 1e-6, axis=1)
    return changed


@EVALUATORS("versioning")
class VersioningEvaluator(BaseEvaluator):
    """P16 多版本产品设计与资产管理（G02 的版本部分）。"""

    name = "versioning"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = task.ground_truth or {}
        payload = deliverable_payload(record)
        metrics: dict[str, Any] = {}
        versions = gt.get("versions") or []
        reported = loads_json(payload.get("versions")) or {}
        if isinstance(reported, list):
            reported = {str(v.get("name", i)): v for i, v in enumerate(reported) if isinstance(v, dict)}
        present = {name: name in reported for name in versions}
        metrics["versions"] = present
        metrics["version_completeness"] = float(np.mean(list(present.values()))) if present else 0.0

        renders = loads_json(payload.get("variant_renders")) or {}
        rendered = {name: name in (renders or {}) for name in versions}
        metrics["version_renders"] = float(np.mean(list(rendered.values()))) if rendered else 0.0

        history = loads_json(payload.get("history")) or []
        metrics["history_recorded"] = 1.0 if isinstance(history, list) and len(history) >= max(len(versions), 1) else 0.0
        rollback = loads_json(payload.get("rollback"))
        metrics["rollback_supported"] = 1.0 if rollback else 0.0

        # 版本差异：共享材料应一致，差异材料应不同
        shared = gt.get("shared_materials") or []
        diff = gt.get("differential_materials") or []
        consistency = _version_material_consistency(reported, shared, diff)
        metrics.update(consistency)

        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["export_success"] = 1.0 if not delivery["missing"] else 0.0
        metrics["semantic_preservation"] = metrics["version_completeness"]
        metrics["structure_preservation"] = 1.0
        metrics["material_preservation"] = consistency["shared_material_consistency"]
        metrics["editability_preserved"] = float(0.5 * metrics["rollback_supported"] + 0.5 * metrics["history_recorded"])
        metrics["appearance_preservation"] = metrics["version_renders"]
        metrics["modification_scope_accuracy"] = consistency["shared_material_consistency"]
        metrics["recovery_reproducibility"] = 1.0 if rollback else (record.recovered_failures / record.recoverable_failures if record.recoverable_failures else 0.0)
        metrics["delivery_gate"] = metrics["version_completeness"]
        metrics["quality_gate"] = metrics["version_renders"]
        score = float(np.mean([metrics["version_completeness"], metrics["version_renders"], metrics["editability_preserved"]]))
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="version_completeness",
            score=score,
            passed=False,
        )
        return assemble(result, task, dimension_map=ENGINEERING_DIMENSION_MAP, record=record)


def _version_material_consistency(reported: dict[str, Any], shared: list[str], diff: list[str]) -> dict[str, float]:
    """版本之间的材料差异是否「只动了该动的部分」。"""
    if not reported:
        return {"shared_material_consistency": 0.0, "variant_distinctness": 0.0}
    shared_ok = 0
    shared_total = 0
    diff_ok = 0
    diff_total = 0
    variants = {name: _flatten_materials(entry) for name, entry in reported.items()}
    names = list(variants)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = variants[names[i]], variants[names[j]]
            for material in shared:
                if material in a and material in b:
                    shared_total += 1
                    shared_ok += int(np.allclose(a[material], b[material], atol=1e-3))
            for material in diff:
                if material in a and material in b:
                    diff_total += 1
                    diff_ok += int(not np.allclose(a[material], b[material], atol=1e-3))
    return {
        "shared_material_consistency": shared_ok / shared_total if shared_total else 1.0,
        "variant_distinctness": diff_ok / diff_total if diff_total else 1.0,
    }


def _flatten_materials(entry: Any) -> dict[str, np.ndarray]:
    from .common import loads_json as _loads

    entry = _loads(entry)
    materials = entry.get("materials", entry) if isinstance(entry, dict) else {}
    out = {}
    if isinstance(materials, dict):
        for name, values in materials.items():
            values = _loads(values)
            if isinstance(values, dict):
                flat = []
                for param in ("albedo", "roughness", "metallic"):
                    if param in values:
                        flat.extend(np.asarray(values[param], dtype=np.float64).reshape(-1).tolist())
                out[str(name)] = np.asarray(flat, dtype=np.float64)
            elif isinstance(values, (list, tuple)):
                out[str(name)] = np.asarray(values, dtype=np.float64)
    return out
