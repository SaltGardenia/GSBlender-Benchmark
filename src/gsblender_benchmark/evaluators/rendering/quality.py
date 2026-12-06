"""渲染类评测：Appearance Quality / Novel Lighting / Novel View 与对照实验。

**Appearance Quality、Material Accuracy、Physical Consistency 是三个独立维度**，
这里只负责第一个。颜色空间、动态范围、曝光、色彩管理与采样配置必须由任务
``evaluation.options`` 显式声明，并被写入结果 ``details``，否则不同提交之间不可比。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.render import LightingRig, NumpyRenderer
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from ..metrics import MetricUnavailable, image_mae, lpips_distance, psnr, ssim

__all__ = [
    "RenderingQualityEvaluator",
    "NovelLightingEvaluator",
    "NovelViewEvaluator",
    "ReconstructionContrastEvaluator",
    "comparison_views",
    "render_images",
    "silhouette_iou",
    "render_comparison",
]

RENDER_PROTOCOL_KEYS = ("color_space", "data_range", "exposure", "color_management", "renderer", "samples", "camera", "lighting")


@EVALUATORS("novel_lighting")
class NovelLightingEvaluator(BaseEvaluator):
    """新光照下的渲染质量。

    GT 图像优先级：``ground_truth.rendered_images``（每项含 ``lighting`` 与 ``image``）
    → 任务 ``input.images``（``expected_output.gt_key`` 指定）→ 现场用 GT 材质渲染。
    最后一档只有在任务带 ``albedo_gt`` 等数值 GT 时才有意义，且会在 details 里标注 ``gt_source``。
    """

    name = "novel_lighting"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})
        opts = task.evaluation.options or {}
        gt_images = (task.ground_truth or {}).get("rendered_images") or []
        produced = _collected_renders(record)
        protocol = {k: opts.get(k) for k in RENDER_PROTOCOL_KEYS if k in opts}
        protocol.setdefault("color_space", opts.get("color_space", "sRGB"))
        protocol.setdefault("data_range", opts.get("data_range", 1.0))
        protocol.setdefault("lpips_net", opts.get("lpips_net", "alex"))

        pairs: list[tuple[np.ndarray, np.ndarray, str]] = []
        if gt_images:
            for item in gt_images:
                name = str(item.get("lighting", item.get("name", "lighting")))
                gt = _load_image(item.get("image"))
                pred = _find_render(produced, name)
                if gt is not None and pred is not None:
                    pairs.append((pred, gt, name))
        if not pairs and "image_path" in task.ground_truth:
            gt = _load_image(task.ground_truth["image_path"])
            pred = record.final_image() if hasattr(record, "final_image") else None
            if gt is not None and pred is not None:
                pairs.append((pred, gt, "reference"))
        gt_source = "rendered_images" if gt_images else "reference"
        if not pairs and (task.ground_truth or {}).get("expected_values") and asset.get("albedo_gt") is not None:
            pairs, gt_source = self._render_pairs(task, asset, opts)

        if not pairs:
            raise ValueError(
                "novel_lighting: no comparable renders. Provide ground_truth.rendered_images or numeric PBR GT, "
                "or make the agent render the evaluation lighting presets listed in task.input.lighting."
            )

        per: dict[str, Any] = {}
        for pred, gt, name in pairs:
            entry: dict[str, Any] = {"psnr": psnr(pred, gt, data_range=float(protocol["data_range"]))}
            entry["ssim"] = ssim(pred, gt, data_range=float(protocol["data_range"]))
            entry["image_mae"] = image_mae(pred, gt)
            if opts.get("use_lpips", False):
                try:
                    entry["lpips"] = lpips_distance(pred, gt, net=str(protocol["lpips_net"]))
                except MetricUnavailable as exc:
                    entry["lpips_error"] = str(exc)
            per[name] = entry
        metric_names = ["psnr", "ssim", "lpips", "image_mae"]
        metrics: dict[str, Any] = {}
        for name in metric_names:
            vals = [v[name] for v in per.values() if name in v]
            if vals:
                metrics[f"novel_lighting_{'psnr' if name == 'psnr' else name}" if name != "image_mae" else "image_mae"] = float(np.mean(vals))
        metrics["novel_lighting_psnr"] = float(np.mean([v["psnr"] for v in per.values()]))
        metrics["novel_lighting_ssim"] = float(np.mean([v["ssim"] for v in per.values()]))
        metrics["per_lighting"] = per
        metrics["num_lighting_conditions"] = len(per)
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "novel_lighting_ssim"
        score = float(metrics.get(primary) or 0.0)
        if primary.endswith("psnr"):
            cap = float(opts.get("psnr_cap", 40.0))
            score = float(np.clip(score / cap, 0.0, 1.0))
            metrics["normalized_score"] = score
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
            details={"protocol": protocol, "gt_source": gt_source, "note": "Appearance quality only; materials judged separately."},
        )

    def _render_pairs(
        self, task: BenchmarkTask, asset: GaussianAsset, opts: dict[str, Any]
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, str]], str]:
        gt_asset = GaussianAsset(
            {
                **{k: v for k, v in asset._arrays.items() if not k.endswith("_gt")},
                **{k.replace("_gt", ""): v for k, v in asset._arrays.items() if k.endswith("_gt") and k.split("_gt")[0] in ("albedo", "roughness", "metallic", "normal")},
            }
        )
        renderer = NumpyRenderer(opts.get("render_settings"))
        camera = task.input.camera or opts.get("camera") or {}
        lighting_presets = (task.input.lighting or {}).get("presets") or [task.input.lighting or {}]
        produced = _collected_renders_from_outputs(task, opts)
        pairs = []
        for preset in lighting_presets:
            name = str(preset.get("name", preset.get("hdri", "preset")))
            gt = renderer.render(gt_asset.view(writable=False), camera=camera, lighting=preset)["image"]
            pred = produced.get(name) if produced else None
            if pred is None:
                continue
            pairs.append((pred, gt, name))
        return pairs, "on_the_fly_gt_material_render"


@EVALUATORS("novel_view")
class NovelViewEvaluator(BaseEvaluator):
    """新视角渲染质量（固定光照、更换视角）。"""

    name = "novel_view"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt_images = (task.ground_truth or {}).get("rendered_images") or []
        produced = _collected_renders(record)
        opts = task.evaluation.options or {}
        data_range = float(opts.get("data_range", 1.0))
        per: dict[str, Any] = {}
        for item in gt_images:
            name = str(item.get("name", item.get("camera", "view")))
            gt = _load_image(item.get("image"))
            pred = _find_render(produced, name)
            if gt is None or pred is None:
                continue
            per[name] = {
                "psnr": psnr(pred, gt, data_range=data_range),
                "ssim": ssim(pred, gt, data_range=data_range),
                "image_mae": image_mae(pred, gt),
            }
        if not per:
            raise ValueError("novel_view: no comparable renders (ground_truth.rendered_images + agent renders)")
        metrics = {
            "novel_view_psnr": float(np.mean([v["psnr"] for v in per.values()])),
            "novel_view_ssim": float(np.mean([v["ssim"] for v in per.values()])),
            "per_view": per,
        }
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "novel_view_ssim"
        score = float(metrics.get(primary) or 0.0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
            details={"protocol": {"data_range": data_range, "color_space": opts.get("color_space", "sRGB")}},
        )


@EVALUATORS("reconstruction_contrast")
class ReconstructionContrastEvaluator(BaseEvaluator):
    """RGB 重建 vs PBR 重建 的对照实验（开发清单 §4.4 的必做对照）。

    任务把四种条件的评估结果预置在 ``ground_truth.contrast``（也可由 Runner 使用
    ``reconstruction_contras`` 配置在线计算后注入），本评测器计算「多光照 / 多视角
    带来的真实材料恢复收益」：
    ``gain = MAE(single-view) - MAE(multi-view+multi-lighting)``。
    """

    name = "reconstruction_contrast"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        contrast = (task.ground_truth or {}).get("contrast") or self.options.get("contrast")
        if not contrast:
            raise ValueError("reconstruction_contrast needs ground_truth.contrast with the four conditions")
        conditions = ("rgb_fit", "single_view_pbr", "multi_view_pbr", "multi_view_multi_lighting_pbr")
        missing = [c for c in conditions if c not in contrast]
        if missing:
            raise ValueError(f"contrast is missing conditions: {missing}")
        mae = {c: float(contrast[c].get("mae", contrast[c]) if isinstance(contrast[c], dict) else contrast[c]) for c in conditions}
        metrics = {f"{c}_mae": v for c, v in mae.items()}
        metrics["multi_view_gain"] = mae["single_view_pbr"] - mae["multi_view_pbr"]
        metrics["multi_lighting_gain"] = mae["multi_view_pbr"] - mae["multi_view_multi_lighting_pbr"]
        metrics["total_gain"] = mae["rgb_fit"] - mae["multi_view_multi_lighting_pbr"]
        rel = metrics["total_gain"] / mae["rgb_fit"] if mae["rgb_fit"] > 1e-9 else 0.0
        metrics["relative_gain"] = float(np.clip(rel, -1.0, 1.0))
        primary = task.evaluation.primary_metric if task.evaluation.primary_metric != "score" else "relative_gain"
        score = float(np.clip(metrics["relative_gain"], 0.0, 1.0)) if primary != "total_gain" else metrics["total_gain"]
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric=primary,
            score=score,
            passed=score >= task.evaluation.pass_threshold,
        )


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


@EVALUATORS("rendering_quality")
class RenderingQualityEvaluator(NovelLightingEvaluator):
    """通用外观质量（不区分是否新光照），与 novel_lighting 同一套 PSNR/SSIM/LPIPS 定义。"""

    name = "rendering_quality"


def _collected_renders(record: SessionRecord) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for obs in record.observations:
        if obs.image is None:
            continue
        name = str(obs.lighting.get("name") or obs.lighting.get("hdri") or obs.extra.get("name") or f"obs{obs.observation_id}")
        out[name] = np.asarray(obs.image)
    return out


def _collected_renders_from_outputs(task: BenchmarkTask, opts: dict[str, Any]) -> dict[str, np.ndarray]:
    renders = opts.get("agent_renders") or {}
    return {str(k): np.asarray(v) for k, v in renders.items()}


def _find_render(produced: dict[str, np.ndarray], name: str) -> np.ndarray | None:
    if name in produced:
        return produced[name]
    lowered = name.lower()
    for key, value in produced.items():
        if key.lower() == lowered or lowered in key.lower():
            return value
    return None


def _load_image(image: Any) -> np.ndarray | None:
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        return image.astype(np.float64) if image.dtype != np.uint8 else image.astype(np.float64) / 255.0
    if isinstance(image, dict) and "array" in image:
        return _load_image(image["array"])
    if isinstance(image, str):
        from pathlib import Path

        path = Path(image)
        if not path.is_file():
            return None
        if path.suffix == ".npy":
            return np.load(path)
        try:
            from PIL import Image  # type: ignore

            return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
        except ImportError as exc:  # pragma: no cover
            raise MetricUnavailable("reading image files requires Pillow: pip install pillow") from exc
    return np.asarray(image, dtype=np.float64)


def make_rig(preset: dict[str, Any] | None) -> LightingRig:
    return LightingRig.from_dict(preset)


# ---------------------------------------------------------------------------
# 生产评测共用的「前后对照渲染」
# ---------------------------------------------------------------------------

DEFAULT_COMPARISON_CAMERAS: tuple[dict[str, Any], ...] = (
    {"name": "front", "position": [0.0, -3.0, 0.8], "target": [0.0, 0.0, 0.0]},
    {"name": "side", "position": [3.0, 0.0, 0.8], "target": [0.0, 0.0, 0.0]},
    {"name": "three_quarter", "position": [2.1, -2.1, 1.4], "target": [0.0, 0.0, 0.0]},
)


def comparison_views(
    record: SessionRecord | None = None,
    extra: list[dict[str, Any]] | None = None,
    asset: GaussianAsset | None = None,
) -> list[dict[str, Any]]:
    """对照渲染用的相机：优先资产自带的标准视角，再补上 Agent 用过的视角。"""
    preset = (asset.metadata.extra.get("views") if asset is not None else None) or DEFAULT_COMPARISON_CAMERAS
    views = [{k: v for k, v in dict(cam).items() if k in ("name", "position", "target", "up", "focal")} for cam in preset[:3]]
    seen = {tuple(round(float(v), 2) for v in cam["position"]) for cam in views}
    for obs in (record.observations if record is not None else []):
        if obs.image is None or not obs.camera.get("position"):
            continue
        key = tuple(round(float(v), 2) for v in obs.camera["position"])
        if key in seen:
            continue
        seen.add(key)
        views.append({"name": f"agent_{len(views)}", "position": list(obs.camera["position"]), "target": list(obs.camera.get("target", [0, 0, 0]))})
    for cam in extra or []:
        views.append(dict(cam))
    return views


def render_images(asset: GaussianAsset, views: list[dict[str, Any]], *, lighting: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    renderer = NumpyRenderer()
    out = []
    for view in views:
        cam = {k: v for k, v in view.items() if k != "name"}
        try:
            payload = renderer.render(asset.view(writable=False), camera=cam, lighting=dict(lighting or {}))
            image = np.asarray(payload["image"], dtype=np.float32)
        except Exception:
            image = np.zeros((8, 8, 3), dtype=np.float32)
        out.append({"name": view.get("name", "view"), "image": image})
    return out


def silhouette_iou(image_a: Any, image_b: Any, *, threshold: float = 0.02) -> float:
    """轮廓保持：前景（非背景）像素集合的 IoU。"""
    a = np.asarray(image_a, dtype=np.float64)
    b = np.asarray(image_b, dtype=np.float64)
    if a.shape != b.shape:
        return 0.0
    fa = a.reshape(-1, a.shape[-1]).mean(axis=1) > threshold if a.ndim == 3 else a > threshold
    fb = b.reshape(-1, b.shape[-1]).mean(axis=1) > threshold if b.ndim == 3 else b > threshold
    union = np.sum(fa | fb)
    if union == 0:
        return 1.0
    return float(np.sum(fa & fb) / union)


def render_comparison(
    before: GaussianAsset,
    after: GaussianAsset,
    *,
    record: SessionRecord | None = None,
    lighting: dict[str, Any] | None = None,
    views: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """同一相机/光照下「修改前 vs 修改后」的对照渲染指标。

    这是所有「不能改动周围环境」类任务的共同验收信号：结构类任务要求接近 1，
    轻量化任务要求 PSNR/轮廓不塌，材料任务只看目标区域变化。
    """
    views = views or comparison_views(record, asset=before)
    light = dict(lighting or {})
    before_images = render_images(before, views, lighting=light)
    after_images = render_images(after, views, lighting=light)
    per_view = {}
    for a, b in zip(before_images, after_images):
        try:
            p = float(psnr(b["image"], a["image"]))
        except Exception:
            p = 0.0
        try:
            s = float(ssim(b["image"], a["image"]))
        except Exception:
            s = 0.0
        per_view[a["name"]] = {
            "psnr": p if np.isfinite(p) else 0.0,
            "ssim": s if np.isfinite(s) else 0.0,
            "silhouette_iou": silhouette_iou(a["image"], b["image"]),
        }
    return {
        "psnr": float(np.mean([v["psnr"] for v in per_view.values()])) if per_view else 0.0,
        "ssim": float(np.mean([v["ssim"] for v in per_view.values()])) if per_view else 0.0,
        "silhouette_iou": float(np.mean([v["silhouette_iou"] for v in per_view.values()])) if per_view else 0.0,
        "per_view": per_view,
    }
