"""结构类生产评测：组件分解、可编辑性改造、装配关系与爆炸图（P01–P03）。

这些评测的共同点是「资产结构」而不是外观：

* 组件划分是否正确（允许标签换序、允许合并/分裂，因此同时报告 IoU 与 ARI）；
* 层级与连接关系是否符合真实装配；
* Pivot 是否落在能让零件独立旋转/移动的位置；
* 拆分成独立 Object 之后，每个零件是否仍然能被独立变换（可编辑性）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluatorSkipped, EvaluationResult
from .common import (
    assemble,
    boundary_value,
    loads_json,
    connection_graph_f1,
    deliverable_completeness,
    deliverable_names,
    diag_of,
    graph_edge_f1,
    hierarchy_f1,
    partition_agreement,
    pivot_error,
    region_union,
)

__all__ = [
    "ComponentDecompositionEvaluator",
    "EditableAssetEvaluator",
    "AssemblyEvaluator",
    "StructureGrandChallengeEvaluator",
    "AssemblyStructureEvaluator",
]

#: 结构类任务的维度映射：结构分只在结构/装配任务上出现，视觉分用渲染一致性与轮廓保持。
STRUCTURE_DIMENSION_MAP = {
    "structural_quality": ("structural_score", "component_iou", "hierarchy_f1"),
    "visual_quality": ("rendering_consistency", "silhouette_preservation", "psnr"),
    "physical_quality": None,
    "editability": ("editability_score", "transform_success_rate"),
    "production_quality": ("deliverable_completeness", "export_success"),
}


def _ground_truth(task: BenchmarkTask, asset: GaussianAsset) -> np.ndarray:
    """组件 GT：优先任务内显式标注，其次资产 ``component_ids_gt``。"""
    gt = task.ground_truth or {}
    labels = gt.get("component_labels")
    if labels is not None:
        arr = np.asarray(labels, dtype=np.int64).reshape(-1)
        if arr.size == asset.count:
            return arr
    ids = asset.get("component_ids_gt")
    if ids is None:
        raise EvaluatorSkipped("asset has no component_ids_gt")
    return np.asarray(ids, dtype=np.int64).reshape(-1)


def _predicted_partition(record: SessionRecord, n: int, asset: GaussianAsset, task: BenchmarkTask) -> tuple[np.ndarray, str]:
    """从 Agent 的交付物 / 最终选择里还原「每个 Gaussian 属于哪个组件」。

    兼容三种表达（按可靠程度从高到低）：

    * ``components``：``{组件名: [indices] | [x, y, z]}`` 或 ``[{"name":..., "indices":[...]}]``；
    * ``component_labels``：长度 N 的标签数组；
    * 只返回了最后一次选择：退化为「选中 / 没选中」两区域（仍可评分，但会被扣分）。
    """
    from .common import answer, loads_json

    out = answer(record)
    components = loads_json(out.get("components"))
    if components is None:
        nested = loads_json(out.get("deliverables"))
        if isinstance(nested, dict):
            components = loads_json(nested.get("components"))
    labels = np.full(n, -1, dtype=np.int64)
    if isinstance(components, dict):
        for k, entry in enumerate(components.values()):
            labels[_entry_indices(entry, asset)] = k
        return labels, "deliverables"
    if isinstance(components, list):
        for k, item in enumerate(components):
            item = loads_json(item)
            if isinstance(item, dict):
                entry = item.get("indices", item.get("index"))
                if entry is None and "center" in item:
                    entry = item["center"]
                labels[_entry_indices(entry, asset)] = k
            elif isinstance(item, (list, tuple)):
                labels[_entry_indices(item, asset)] = k
        if (labels >= 0).any():
            return labels, "deliverables"
    raw_labels = loads_json(out.get("component_labels"))
    if raw_labels is not None:
        arr = np.asarray(raw_labels, dtype=np.int64).reshape(-1)
        if arr.size == n:
            return arr, "component_labels"
    selection = out.get("selected_gaussians") or out.get("indices")
    if selection is not None:
        idx = np.asarray(selection, dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < n)]
        if idx.size:
            labels[:] = 0
            labels[idx] = 1
            return labels, "selection"
    target = task.constraints.target_regions
    if target:
        mask = region_union(task, asset, target)
        if mask.any():
            labels[mask] = 0
            return labels, "target_regions"
    raise EvaluatorSkipped("agent returned no component partition")


def _entry_indices(entry: Any, asset: GaussianAsset) -> np.ndarray:
    entry = loads_json(entry)
    if isinstance(entry, dict):
        if "indices" in entry:
            entry = entry["indices"]
        elif "index" in entry:
            entry = entry["index"]
        elif "center" in entry:
            center = np.asarray(entry["center"], dtype=np.float64).reshape(3)
            xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(-1, 3)
            d = np.linalg.norm(xyz - center, axis=1)
            return np.flatnonzero(d <= max(np.percentile(d, 1.0), 1e-6))
        elif "bbox" in entry:
            return np.flatnonzero(_bbox_mask(asset, entry["bbox"]))
        else:
            return np.zeros(0, dtype=np.int64)
    if not isinstance(entry, (list, tuple, np.ndarray)):
        return np.zeros(0, dtype=np.int64)
    arr = np.asarray(entry)
    if arr.ndim == 1 and arr.size == 3 and not np.all(np.equal(np.mod(arr, 1), 0)):
        xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(-1, 3)
        return np.flatnonzero(np.linalg.norm(xyz - arr.astype(np.float64), axis=1) < 1e-3)
    idx = arr.astype(np.int64).reshape(-1)
    return idx[(idx >= 0) & (idx < asset.count)]


def _bbox_mask(asset: GaussianAsset, bbox: Any) -> np.ndarray:
    xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(-1, 3)
    if isinstance(bbox, dict):
        lo = np.asarray(bbox["min"], dtype=np.float64)
        hi = np.asarray(bbox["max"], dtype=np.float64)
    else:
        arr = np.asarray(bbox, dtype=np.float64)
        lo, hi = arr[0], arr[1]
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def _region_consistency(record: SessionRecord, asset: GaussianAsset) -> tuple[float, int]:
    """组件边界修复的检验：同一区域在拆分前后是否被完整保留（不丢点、不重复）。"""
    before = record.initial_snapshot.get("xyz")
    after = record.final_snapshot.get("xyz")
    if before is None or after is None:
        return 1.0, 0
    kept = after.shape[0] / max(before.shape[0], 1)
    return float(min(1.0, kept)), int(after.shape[0])


@EVALUATORS("component_decomposition")
class ComponentDecompositionEvaluator(BaseEvaluator):
    """P01 CAD 级组件分解。

    指标：Component IoU（贪心匹配）、ARI、边界 F1、层级 F1、连接图 F1、
    Pivot 误差、整体渲染一致性、独立变换成功（交付物里每个组件都有独立 Object/Pivot）。
    """

    name = "component_decomposition"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = task.ground_truth or {}
        asset = asset if asset is not None else _asset_from(record)
        gt_labels = _ground_truth(task, asset)
        pred_labels, source = _predicted_partition(record, asset.count, asset, task)
        agreement = partition_agreement(pred_labels, gt_labels)
        coords = np.asarray(asset.get("xyz"))[:, :3]
        valid = (pred_labels >= 0) & (gt_labels >= 0)
        boundary = boundary_value(pred_labels >= 0, gt_labels >= 0, coords) if valid.any() else 0.0

        metrics: dict[str, Any] = {**agreement, "boundary_f1": boundary, "partition_source": source}
        metrics["structural_score"] = float(0.45 * agreement["component_iou"] + 0.25 * metrics["boundary_f1"] + 0.30 * max(0.0, agreement["ari"]))

        if gt.get("hierarchy"):
            metrics["hierarchy_f1"] = hierarchy_f1(_component_edges(record, "hierarchy"), gt["hierarchy"])
        if gt.get("connections"):
            metrics["connection_graph_f1"] = connection_graph_f1(_component_edges(record, "connections"), gt["connections"])
        if gt.get("pivots"):
            metrics.update(pivot_error(_component_map(record, "pivots"), gt["pivots"], diag=diag_of(asset)))

        # 拆分后整体不能变：Gaussian 总量、整体包围盒
        kept, _ = _region_consistency(record, asset)
        before = np.asarray(record.initial_snapshot["xyz"], dtype=np.float64)
        after = np.asarray(record.final_snapshot["xyz"], dtype=np.float64)
        extent = float(np.linalg.norm(before.max(axis=0) - before.min(axis=0)))
        shift = float(np.linalg.norm(after.mean(axis=0) - before.mean(axis=0))) / max(extent, 1e-9)
        metrics["gaussians_kept"] = kept
        metrics["global_shift"] = shift
        metrics["rendering_consistency"] = float(np.clip(1.0 - 2.0 * shift, 0.0, 1.0) * kept)

        # 可编辑性：交付物中是否有独立 Object / Pivot / 旋转轴
        delivery = deliverable_completeness(record, task)
        components = _component_map(record, "components")
        pivots = _component_map(record, "pivots")
        axes = _component_map(record, "axes")
        expected = gt.get("expected_components") or (len(gt.get("pivots") or {}) or len(np.unique(gt_labels[gt_labels >= 0])))
        have_pivot = sum(1 for v in _pivot_values(pivots))
        transform_ok = min(1.0, have_pivot / expected) if expected else 0.0
        if gt.get("rotating_parts"):
            have_axis = sum(1 for name in gt["rotating_parts"] if name in axes)
            transform_ok = min(transform_ok, have_axis / max(len(gt["rotating_parts"]), 1))
        metrics["independent_transform_success"] = float(transform_ok)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["components_delivered"] = len(components)
        # 导出是否成功看交付协议，不看 ``final_output`` 是否非空：Agent 随便写句话
        # 也算非空，那会让 export_success 恒为 1，失去区分度。
        metrics["export_success"] = 1.0 if deliverable_names(record) else 0.0
        metrics["editability_score"] = float(0.6 * transform_ok + 0.4 * delivery["deliverable_completeness"])

        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        return assemble(result, task, dimension_map=STRUCTURE_DIMENSION_MAP, record=record)


def _component_edges(record: SessionRecord, key: str) -> list[tuple[str, str]]:
    """把交付物里的层级/连接关系整理成边列表。"""
    return _edge_pairs(_load_deliverable(record, key))


def _edge_pairs(value: Any) -> list[tuple[str, str]]:
    from .common import _edge_set

    if isinstance(value, dict):
        pairs: list[tuple[str, str]] = []
        for parent, children in value.items():
            if isinstance(children, (list, tuple)):
                for child in children:
                    pairs.append((str(parent), str(child)))
            elif isinstance(children, str):
                pairs.append((str(parent), children))
        return pairs
    return sorted(_edge_set(value))


def _component_map(record: SessionRecord, key: str) -> dict[str, Any]:
    value = _load_deliverable(record, key)
    if value is None and key == "pivots":
        components = _component_map(record, "components")
        if isinstance(components, dict):
            return {name: entry.get("pivot", entry.get("origin")) for name, entry in components.items() if isinstance(entry, dict)}
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {f"component_{i}": item for i, item in enumerate(value)}
    return {}


def _pivot_values(pivots: dict[str, Any]) -> list[Any]:
    values = []
    for entry in pivots.values():
        if entry is None:
            continue
        values.append(entry)
    return values


@EVALUATORS("editable_asset")
class EditableAssetEvaluator(BaseEvaluator):
    """P02 多组件物体的可编辑性改造。

    评测 Agent 是否把「草率分割」修成了真正可编辑的资产：组件划分正确、
    Pivot 合理、互补关系（父子轴对齐、零件不在父级内部漂移），以及
    随机移动/旋转/缩放后能回到原位。
    """

    name = "editable_asset"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from(record)
        gt = task.ground_truth or {}
        gt_labels = _ground_truth(task, asset)
        pred_labels, source = _predicted_partition(record, asset.count, asset, task)
        agreement = partition_agreement(pred_labels, gt_labels)
        metrics: dict[str, Any] = {**agreement, "partition_source": source}

        # 组件边界质量：用边界 F1 衡量「修复后的边界」是否贴合 GT
        coords = np.asarray(asset.get("xyz"))[:, :3]
        metrics["boundary_f1"] = boundary_value(pred_labels >= 0, gt_labels >= 0, coords)
        metrics["merge_split_penalty"] = float(
            abs(agreement.get("predicted_components", 0) - agreement.get("gt_components", 0)) / max(agreement.get("gt_components", 1), 1)
        )
        metrics["structural_score"] = float(
            0.5 * agreement["component_iou"] + 0.3 * metrics["boundary_f1"] + 0.2 * max(0.0, agreement["ari"])
        )

        if gt.get("pivots"):
            metrics.update(pivot_error(_component_map(record, "pivots"), gt["pivots"], diag=diag_of(asset)))
        if gt.get("hierarchy"):
            metrics["hierarchy_f1"] = hierarchy_f1(_edge_pairs(_load_deliverable(record, "hierarchy")), gt["hierarchy"])

        # 恢复原位（reassembly）：记录 Agent 是否在交付物里声明过 probe 结果，或是否结束在原始位置
        out = _answer(record)
        probes = _probes(out)
        if probes:
            metrics["transform_success_rate"] = float(np.mean([1.0 if p.get("restored", True) else 0.0 for p in probes]))
            metrics["movement_ok"] = float(np.mean([1.0 if p.get("ok", True) else 0.0 for p in probes]))
        else:
            # 没有主动探针时，退化为「最终资产与初始资产一致」
            before = np.asarray(record.initial_snapshot["xyz"], dtype=np.float64)
            after = np.asarray(record.final_snapshot["xyz"], dtype=np.float64)
            same_shape = before.shape == after.shape
            drift = float(np.max(np.abs(before - after))) if same_shape else 1.0
            metrics["residual_drift"] = drift
            metrics["transform_success_rate"] = 1.0 if drift <= 1e-4 else 0.0
            metrics["movement_ok"] = metrics["transform_success_rate"]
            metrics["probe_reported"] = False
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["editability_score"] = float(
            0.45 * metrics["transform_success_rate"] + 0.25 * metrics.get("pivot_accuracy", 0.0) + 0.30 * delivery["deliverable_completeness"]
        )
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        dimension_map = dict(STRUCTURE_DIMENSION_MAP)
        dimension_map["visual_quality"] = ("rendering_consistency", 1.0)
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _load_deliverable(record: SessionRecord, key: str) -> Any:
    from .common import answer

    out = answer(record)
    value = loads_json(out.get(key))
    if value is None:
        nested = loads_json(out.get("deliverables"))
        if isinstance(nested, dict):
            value = loads_json(nested.get(key))
    return value


def _answer(record: SessionRecord) -> dict[str, Any]:
    from .common import answer

    return answer(record)


def _probes(out: dict[str, Any]) -> list[dict[str, Any]]:

    value = loads_json(out.get("transform_probes")) or loads_json(out.get("probes"))
    if isinstance(value, list):
        return [p for p in value if isinstance(p, dict)]
    return []


@EVALUATORS("assembly_relations")
class AssemblyEvaluator(BaseEvaluator):
    """P03 机械装配关系恢复与爆炸图生成。

    机械约束的 GT 才有意义：任务必须给出可观测的连接类型与（可选）不可观测项说明。
    指标：组件划分、连接关系 F1（按连接类型分别计）、拆解顺序、爆炸图偏移方向、
    零件编号与装配对照视图。
    """

    name = "assembly_relations"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from(record)
        gt = task.ground_truth or {}
        metrics: dict[str, Any] = {}

        if gt.get("component_labels") is not None or asset.get("component_ids_gt") is not None:
            gt_labels = _ground_truth(task, asset)
            pred_labels, source = _predicted_partition(record, asset.count, asset, task)
            metrics.update(partition_agreement(pred_labels, gt_labels))
            metrics["partition_source"] = source

        connections = _load_deliverable(record, "connections")
        typed = gt.get("typed_connections") or {}
        if typed:
            per_type = {}
            for kind, edges in typed.items():
                pred_edges = _edges_of_type(connections, kind)
                per_type[kind] = graph_edge_f1(pred_edges, edges)["f1"]
            metrics["connection_f1_by_type"] = per_type
            metrics["connection_graph_f1"] = float(np.mean(list(per_type.values())))
            observed = gt.get("observable_connections", list(typed))
            metrics["observable_only"] = bool(task.evaluation.options.get("observable_only", False)) or set(observed) == set(typed)
        elif gt.get("connections"):
            metrics["connection_graph_f1"] = connection_graph_f1(_edge_pairs(connections), gt["connections"])
        else:
            metrics["connection_graph_f1"] = 0.0

        if gt.get("disassembly_order"):
            order = _as_names(_load_deliverable(record, "disassembly_order"))
            metrics["disassembly_order_score"] = _sequence_score(order, list(gt["disassembly_order"]))

        if gt.get("explode_offsets"):
            offsets = _component_map(record, "explode_offsets") or _component_map(record, "layout")
            metrics.update(_direction_accuracy(offsets, gt["explode_offsets"], asset))

        numbering = _load_deliverable(record, "numbering") or _load_deliverable(record, "part_numbers")
        metrics["numbering_completeness"] = _numbering_completeness(numbering, gt)
        view = _load_deliverable(record, "exploded_view") or _load_deliverable(record, "assembly_view")
        metrics["exploded_view_delivered"] = 1.0 if view else 0.0

        structure = 0.5 * metrics.get("connection_graph_f1", 0.0) + 0.25 * metrics.get("component_iou", 0.0) + 0.25 * metrics.get(
            "disassembly_order_score", 0.0
        )
        metrics["structural_score"] = float(structure)
        metrics["explode_score"] = float(metrics.get("direction_accuracy", 0.0))
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["editability_score"] = float(
            0.5 * metrics["deliverable_completeness"] + 0.5 * float(bool(_load_deliverable(record, "reset_animation")))
        )

        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        dimension_map = dict(STRUCTURE_DIMENSION_MAP)
        dimension_map["visual_quality"] = ("explode_score", "rendering_consistency")
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _edges_of_type(connections: Any, kind: str) -> list[tuple[str, str]]:
    pairs = _edge_pairs(connections)
    if isinstance(connections, dict):
        typed = connections.get("typed") or connections.get("types") or {}
        if isinstance(typed, dict) and kind in typed:
            return _edge_pairs(typed[kind])
        entries = connections.get("edges")
        if isinstance(entries, list):
            picked = []
            for entry in entries:
                if isinstance(entry, dict) and str(entry.get("type", "")) == kind and entry.get("source") and entry.get("target"):
                    picked.append((str(entry["source"]), str(entry["target"])))
            return picked
    return pairs


def _as_names(value: Any) -> list[str]:
    if isinstance(value, dict) and "order" in value:
        value = value["order"]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _sequence_score(pred: list[str], gt: list[str]) -> float:
    """拆解顺序：两两相对先后关系的打分（允许顺序里有多余项）。"""
    if not gt or not pred:
        return 0.0
    pos = {name: i for i, name in enumerate(pred)}
    total = 0
    good = 0
    for i in range(len(gt)):
        for j in range(i + 1, len(gt)):
            total += 1
            if gt[i] in pos and gt[j] in pos and pos[gt[i]] < pos[gt[j]]:
                good += 1
    return good / total if total else 0.0


def _direction_accuracy(offsets: dict[str, Any], gt_offsets: dict[str, Any], asset: GaussianAsset) -> dict[str, float]:
    correct = 0
    total = 0
    for name, gt_vec in gt_offsets.items():
        total += 1
        pred = offsets.get(name)
        if pred is None:
            continue
        if isinstance(pred, dict):
            pred = pred.get("offset", pred.get("direction"))
        if pred is None:
            continue
        p = np.asarray(pred, dtype=np.float64).reshape(-1)[:3]
        g = np.asarray(gt_vec, dtype=np.float64).reshape(-1)[:3]
        eps = 1e-3 * max(diag_of(asset), 1.0)
        if np.linalg.norm(p) < eps and np.linalg.norm(g) < eps:
            correct += 1
            continue
        if np.linalg.norm(p) > eps and np.linalg.norm(g) > eps:
            cos = float(np.dot(p / np.linalg.norm(p), g / np.linalg.norm(g)))
            if cos >= 0.8:
                correct += 1
    return {"direction_accuracy": correct / total if total else 0.0}


def _numbering_completeness(numbering: Any, gt: dict[str, Any]) -> float:
    expected = gt.get("expected_components")
    if not isinstance(expected, int):
        expected = len(gt.get("explode_offsets") or gt.get("disassembly_order") or [])
    if not expected:
        return 1.0 if numbering else 0.0
    count = len(numbering) if isinstance(numbering, (dict, list)) else 0
    metrics = (numbering or {}).get("metrics") if isinstance(numbering, dict) else None
    if isinstance(metrics, dict):
        count = len(metrics)
    return float(min(1.0, count / expected))


@EVALUATORS("structure_grand_challenge")
class StructureGrandChallengeEvaluator(BaseEvaluator):
    """G01 / G03：结构主线上的长流程任务。

    G01 从扫描资产到可编辑产品（结构 + 材料 + 渲染），G03 机械拆解到动画。
    两者都由多个子评测组成，最终按子任务权重汇总，并保留每个子项的 ``hard_gate``。
    """

    name = "structure_grand_challenge"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from(record)
        options = task.evaluation.options or {}
        parts = list(options.get("parts") or ["component_decomposition"])
        weights = dict(options.get("part_weights") or {})
        metrics: dict[str, Any] = {"parts": {}, "part_scores": {}}
        for part in parts:
            sub = _run_part(part, task, record, asset)
            metrics["part_scores"][part] = float(sub.score)
            metrics["parts"][part] = {
                key: value
                for key, value in sub.metrics.items()
                if isinstance(value, (int, float, bool)) and not isinstance(value, bool)
            }
            metrics[f"{part}_score"] = float(sub.score)
            if "rendering_consistency" in sub.metrics:
                metrics.setdefault("rendering_consistency", sub.metrics["rendering_consistency"])
        weight_sum = sum(weights.get(p, 1.0) for p in parts) or 1.0
        total = sum(metrics["part_scores"][p] * weights.get(p, 1.0) for p in parts) / weight_sum
        metrics["structural_score"] = float(total)
        gates = {}
        for name, value in (options.get("stage_gates") or {}).items():
            gates[name] = metrics["part_scores"].get(value)
        metrics["gates_registered"] = gates
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["editability_score"] = float(metrics["part_scores"].get("component_decomposition", total))
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=float(total),
            passed=False,
        )
        return assemble(result, task, dimension_map=STRUCTURE_DIMENSION_MAP, record=record)


def _run_part(part: str, task: BenchmarkTask, record: SessionRecord, asset: GaussianAsset):
    from ...core.registry import EVALUATORS as registry

    evaluator = registry.get(part)(task.evaluation.options)
    sub = evaluator.evaluate(task, record, asset=asset)
    return sub


@EVALUATORS("assembly_structure")
class AssemblyStructureEvaluator(BaseEvaluator):
    """长流程任务里的「结构阶段」：组件划分 + 层级 + Pivot 的一次性验收。

    它不评连接图（那是 P03 的专职），只回答 G01/G03 关心的问题：
    零件是否被正确拆开、层级是否正确、Pivot 是否可用于后续动画。
    """

    name = "assembly_structure"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else _asset_from(record)
        gt = task.ground_truth or {}
        metrics: dict[str, Any] = {}
        gt_labels = _ground_truth(task, asset)
        pred_labels, source = _predicted_partition(record, asset.count, asset, task)
        agreement = partition_agreement(pred_labels, gt_labels)
        metrics.update(agreement)
        metrics["partition_source"] = source
        edges = _edge_pairs(_load_deliverable(record, "hierarchy"))
        if gt.get("hierarchy"):
            metrics["hierarchy_f1"] = hierarchy_f1(edges, gt["hierarchy"])
        if gt.get("pivots"):
            metrics.update(pivot_error(_component_map(record, "pivots"), gt["pivots"], diag=diag_of(asset)))
        metrics["structural_score"] = float(
            0.6 * agreement["component_iou"] + 0.2 * metrics.get("hierarchy_f1", 0.0) + 0.2 * metrics.get("pivot_accuracy", 0.0)
        )
        metrics["editability_score"] = float(metrics.get("pivot_accuracy", 0.0))
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
        )
        return assemble(result, task, dimension_map=STRUCTURE_DIMENSION_MAP, record=record)


def _asset_from(record: SessionRecord) -> GaussianAsset:
    return GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})
