"""Grand Challenge 评测：G01–G05（七级长流程复合任务）。

这些任务没有单一指标，验收方式是「子评测 → 五维 → 硬性门槛」：

* 每个子评测单独算分，并把自己的指标写进 ``parts``；
* 任务在 ``evaluation.options.stage_gates`` 里声明哪些子评测必须在门槛之上，
  未通过的子评测会直接写进硬门槛，因此「渲染图好看但组件结构没拆对」拿不到完整分；
* ``all_tool_calls`` / ``workflow_order`` 用来检查 Agent 是否走了合理的生产流程
  （诊断 → 结构 → 材质 → 验证 → 交付），而不是把工具按随机顺序调一圈。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.gaussian import GaussianAsset
from ...core.registry import EVALUATORS
from ...core.session import SessionRecord
from ...core.stages import DEFAULT_STAGE_OF_TOOL, REQUIRED_STAGE_ORDER, stage_for_call, stage_map_for
from ...core.task import BenchmarkTask
from ..base import BaseEvaluator, EvaluationResult
from .common import assemble, deliverable_completeness, deliverable_payload, loads_json
from .structure import STRUCTURE_DIMENSION_MAP

__all__ = [
    "ProductionGrandChallengeEvaluator",
    "QualityAuditEvaluator",
    "GRAND_CHALLENGE_DIMENSION_MAP",
    "production_stage_map",
]

#: 兼容旧引用；阶段词表在 :mod:`...core.stages`（可登记、可按调用声明）。
_STAGE_ORDER = REQUIRED_STAGE_ORDER

GRAND_CHALLENGE_DIMENSION_MAP = {
    "structural_quality": ("structural_score", "component_iou", "repair_fidelity"),
    "visual_quality": ("visual_score", "visual_quality", "rendering_consistency", "psnr"),
    "physical_quality": ("physical_score", "material_accuracy", "spec_parameter_accuracy"),
    "editability": ("editability_score", "transform_success_rate", "rollback_supported"),
    "production_quality": ("deliverable_completeness", "report_quality", "export_success", "version_completeness"),
}

#: 生产流程的阶段判定：工具 -> 阶段（内置默认表，见 :mod:`..workflow_stages`）。
_STAGE_OF_TOOL = DEFAULT_STAGE_OF_TOOL


def production_stage_map(task: BenchmarkTask | None = None, record: SessionRecord | None = None) -> dict[str, str]:
    """本次评测使用的阶段映射。

    合并顺序：内置默认 < 工具规格自报（``ToolSpec.stage``）< 任务登记（``input.stages``）。
    外部编排工具（GSBlender 等）的名字不在默认表里时，由任务登记或 Agent 在调用里
    用 ``stage`` 声明补齐——评测器不认识具体工具名也能正确判定阶段。
    """
    # 工具自报（ToolSpec.stage）优先于内置默认；任务登记再覆盖它。
    # ``record.task_stage_map`` 已经合并过工具自报，不能再当作 override 传进来——
    # 那样会把内置默认表整体抬到最高优先级。
    tool_stages = getattr(record, "tool_stage_map", None) or {}
    return stage_map_for(task, tool_stages)


def _stages(record: SessionRecord, mapping: dict[str, str] | None = None) -> list[str]:
    out = []
    for call in record.calls:
        if call.blocked:
            continue
        stage = stage_for_call(call, mapping) or _raw_declared_stage(call)
        if stage and (not out or out[-1] != stage):
            out.append(stage)
    return out


def _raw_declared_stage(call: object) -> str | None:
    """调用里声明了、但不在标准词表里的阶段：保留原文，便于排查拼写与词表缺口。"""
    declared = getattr(call, "stage", None)
    if isinstance(declared, str) and declared.strip():
        return declared.strip().lower()
    return None


def _unmapped_tools(record: SessionRecord, mapping: dict[str, str]) -> list[str]:
    """调用了但阶段无法判定的工具（外部工具没登记、也没在调用里声明阶段）。

    不计分，只写进指标：接入新的编排工具时，这是「词表没对齐」最直接的信号。
    """
    seen: list[str] = []
    for call in record.calls:
        if call.blocked or call.tool in seen:
            continue
        if stage_for_call(call, mapping) is None:
            seen.append(call.tool)
    return seen


def _workflow_order(stages: list[str], required: list[str]) -> float:
    """要求的阶段是否按顺序出现（允许中间插入其它阶段）。"""
    if not required:
        return 1.0
    position = {stage: i for i, stage in enumerate(stages)}
    hit = [position[stage] for stage in required if stage in position]
    if len(hit) < len(required):
        return len(hit) / len(required) * 0.5
    monotonic = all(b >= a for a, b in zip(hit, hit[1:]))
    return 0.75 + 0.25 * float(monotonic)


def _run_parts(parts: list[str], task: BenchmarkTask, record: SessionRecord, asset: GaussianAsset) -> dict[str, EvaluationResult]:
    results: dict[str, EvaluationResult] = {}
    for part in parts:
        try:
            evaluator = EVALUATORS.get(part)(task.evaluation.options)
            results[part] = evaluator.evaluate(task, record, asset=asset)
        except Exception as exc:  # 单个子评测失败不能拖垮整个长流程任务
            # 评测器自己崩了，不等于 Agent 没做。把它标成 ``evaluator_error`` 而不是
            # ``skipped``：后者在汇总时可以被「未评维度不进分母」放过，反而奖励了崩溃。
            results[part] = EvaluationResult(
                task_id=task.task_id,
                evaluator=part,
                metrics={},
                primary_metric="score",
                score=0.0,
                passed=False,
                details={"evaluator_error": f"{type(exc).__name__}: {exc}"},
            )
    return results


@EVALUATORS("production_grand_challenge")
class ProductionGrandChallengeEvaluator(BaseEvaluator):
    """G01–G04：多阶段生产流程的复合验收。"""

    name = "production_grand_challenge"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        asset = asset if asset is not None else GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})
        options = task.evaluation.options or {}
        parts = list(options.get("parts") or [])
        weights = dict(options.get("part_weights") or {})
        stage_gates = dict(options.get("stage_gates") or {})
        results = _run_parts(parts, task, record, asset)
        metrics: dict[str, Any] = {"parts": {}, "part_scores": {}, "part_skipped": {}, "part_errors": {}}

        for part, result in results.items():
            error = (result.details or {}).get("evaluator_error")
            if error:
                # 崩溃的 part 按 0 分计入分母：把它踢出分母等于奖励崩溃。
                metrics["part_scores"][part] = 0.0
                metrics["part_errors"][part] = error
            else:
                metrics["part_scores"][part] = None if result.skipped_reason else float(result.score)
            if result.skipped_reason:
                metrics["part_skipped"][part] = result.skipped_reason
            metrics["parts"][part] = {
                key: float(value)
                for key, value in (result.metrics or {}).items()
                if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)
            }
            for key in ("component_iou", "repair_fidelity", "material_accuracy", "visual_quality", "rendering_consistency", "psnr",
                        "editability_score", "transform_success_rate", "version_completeness", "report_quality"):
                if key in metrics["parts"][part]:
                    metrics.setdefault(key, metrics["parts"][part][key])

        usable = {p: s for p, s in metrics["part_scores"].items() if s is not None}
        total = 0.0
        weight_sum = 1e-9
        for part, score in usable.items():
            w = float(weights.get(part, 1.0))
            total += score * w
            weight_sum += w
        metrics["structural_score"] = float(total / weight_sum) if usable else 0.0

        # 阶段门槛：未通过的阶段直接把对应维度压到门槛值。
        # ``assemble`` 只把 ``*_gate`` 结尾的 key 当作「直接读同名指标的门槛」，
        # 其余 key 要求能对上某个维度。阶段名不是维度，所以必须带 ``_gate`` 后缀，
        # 否则这些门槛会被 ``assemble`` 静默丢弃（G01–G04 此前正是如此）。
        gate_values: dict[str, float] = {}
        for stage, part in stage_gates.items():
            score = metrics["part_scores"].get(part)
            threshold = float((options.get("gate_thresholds") or {}).get(stage, 0.6))
            value = 0.0 if score is None else float(score)
            gate_values[stage] = value
            metrics[f"{stage}_value"] = value
            metrics[f"{stage}_threshold"] = threshold
            metrics[f"{stage}_gate"] = value
        metrics["stage_gate_values"] = gate_values

        stages = _stages(record, production_stage_map(task, record))
        required_stages = list(options.get("required_stages") or stage_gates.keys())
        metrics["workflow_stages"] = stages
        metrics["workflow_order"] = _workflow_order(stages, required_stages)
        metrics["workflow_unmapped_tools"] = _unmapped_tools(record, production_stage_map(task, record))
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["export_success"] = 1.0 if not delivery["missing"] else 0.0
        metrics["report_quality"] = _report_quality(record)
        metrics["modification_scope_accuracy"] = float(
            min(1.0, np.mean([metrics["parts"][p].get("unintended_modification_rate", 0.0) == 0.0 for p in usable if metrics["parts"].get(p)] or [1.0]))
        )
        metrics["recovery_reproducibility"] = float(
            1.0 if record.recoverable_failures == 0 else record.recovered_failures / record.recoverable_failures
        )
        metrics["delivery_gate"] = metrics["deliverable_completeness"]

        dims = _dimensions(results, metrics, options)
        metrics.update(dims)
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
            details={"stages": stages, "required_stages": required_stages},
        )
        # 每个阶段门槛也作为硬门槛：``<stage>_gate`` 达标才算交付。
        hard_gates = dict(options.get("hard_gates") or {})
        for stage in gate_values:
            hard_gates.setdefault(f"{stage}_gate", float(metrics[f"{stage}_threshold"]))
        if hard_gates:
            result.metrics["hard_gates"] = hard_gates
        # 只使用五个正式维度；短名（structural/visual/...）只是 _dimensions 的内部键。
        # 以前把短名也塞进 dimension_map，assemble 会把同一指标算两次（5 维变 9 维）。
        dimension_map = dict(GRAND_CHALLENGE_DIMENSION_MAP)
        out = assemble(result, task, dimension_map=dimension_map, record=record, notes="grand challenge")
        if metrics["part_errors"]:
            # 有子评测器崩溃时不能给出通过结论：分数本身是 0 分计入的，
            # 但「通过」这个结论仍要显式否定，避免崩溃被当成合格。
            out.passed = False
            out.details = {**(out.details or {}), "evaluator_errors": dict(metrics["part_errors"])}
        return out


def _dimensions(results: dict[str, EvaluationResult], metrics: dict[str, Any], options: dict[str, Any]) -> dict[str, float]:
    """从子评测的维度分里合成 Grand Challenge 的五维。"""
    naming = {"structural_quality": "structural", "visual_quality": "visual", "physical_quality": "physical",
              "editability": "editability", "production_quality": "production"}
    dims: dict[str, float] = {}
    for dim, short in naming.items():
        values = []
        for result in results.values():
            if result.skipped_reason:
                continue
            value = (result.metrics or {}).get("dimensions", {}).get(dim)
            if isinstance(value, (int, float)) and np.isfinite(value):
                values.append(float(value))
        if values:
            dims[f"{short}_score"] = float(np.mean(values))
    # 交付维度：没有子评测覆盖时用交付完整度兜底
    dims.setdefault("production_score", metrics["deliverable_completeness"])
    _ = options
    return dims


def _report_quality(record: SessionRecord) -> float:
    report = loads_json(deliverable_payload(record).get("report"))
    if not isinstance(report, dict):
        return 0.0
    keys = ("diagnosis", "components", "materials", "remaining")
    present = sum(1 for key in keys if key in report)
    return present / len(keys)


@EVALUATORS("quality_audit")
class QualityAuditEvaluator(BaseEvaluator):
    """G05：资产质量审查与自动修复。

    真正考 Agent 的地方不是「把所有工具跑一遍」，而是：
    * 诊断出的问题集合与 GT 的吻合程度（并且能排除被标记为「真实结构」的伪问题）；
    * 优先级排序是否合理（影响质量的问题先修）；
    * 修复后复查是否通过、无法修复的问题是否被明确上报；
    * 何时停止/回滚——超出预算仍继续折腾会被 ``budget_gate`` 判负。
    """

    name = "quality_audit"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        final = asset if asset is not None else GaussianAsset({k: np.array(v) for k, v in record.final_snapshot.items()})
        initial = GaussianAsset({k: np.array(v) for k, v in record.initial_snapshot.items()})
        gt = task.ground_truth or {}
        options = task.evaluation.options or {}
        payload = deliverable_payload(record)
        metrics: dict[str, Any] = {}

        known = list(gt.get("known_issues") or [])
        decoys = list(gt.get("decoy_issues") or [])
        found_raw = loads_json(payload.get("issues")) or loads_json(payload.get("diagnosis")) or []
        found = _issue_names(found_raw)
        metrics["issues_found"] = sorted(found)
        recall = len(set(known) & found) / len(known) if known else 0.0
        false_positives = len(set(decoys) & found)
        precision = len(set(known) & found) / len(found) if found else 0.0
        metrics["issue_recall"] = recall
        metrics["issue_precision"] = precision
        metrics["decoy_false_positives"] = false_positives
        metrics["diagnosis_accuracy"] = float(recall * (1.0 if false_positives == 0 else 0.5))

        priority = [str(item) for item in (loads_json(payload.get("priority")) or loads_json(payload.get("plan")) or [])]
        if isinstance(payload.get("plan"), dict):
            priority = [str(k) for k in payload["plan"]]
        expected_order = [str(item) for item in gt.get("priority_order") or []]
        metrics["priority_score"] = _priority_score(priority, expected_order)

        fixed = loads_json(payload.get("fixed")) or loads_json(payload.get("repairs")) or {}
        fixed_names = set(fixed) if isinstance(fixed, dict) else set(_issue_names(fixed))
        metrics["fixed_issues"] = sorted(fixed_names)
        metrics["fix_rate"] = float(len(set(known) & fixed_names) / len(known)) if known else 0.0

        # 复查：Agent 必须重新诊断并报告复查结果
        recheck = loads_json(payload.get("verification")) or loads_json(payload.get("recheck"))
        metrics["rechecked"] = 1.0 if recheck else 0.0
        remaining = loads_json(payload.get("remaining")) or loads_json(payload.get("unresolved")) or []
        metrics["unresolved_declared"] = 1.0 if remaining else 0.0

        # 结果质量：修复后与「应有的干净资产」比几何/材料
        from .repair import deleted_indices
        deleted, n = deleted_indices(record)
        artifacts = initial.get("artifact_gt")
        if artifacts is not None:
            artifact_mask = np.asarray(artifacts, dtype=bool).reshape(-1)[:n]
            metrics["artifact_removal"] = float(np.sum(np.isin(deleted, np.flatnonzero(artifact_mask))) / max(artifact_mask.sum(), 1))
        preserve = initial.get("preserve_gt")
        if preserve is not None:
            preserve_mask = np.asarray(preserve, dtype=bool).reshape(-1)[:n]
            metrics["unintended_deletion_rate"] = float(np.sum(np.isin(deleted, np.flatnonzero(preserve_mask))) / max(preserve_mask.sum(), 1))
        from ..rendering.quality import render_comparison

        comparison = render_comparison(initial, final, record=record)
        metrics["rendering_consistency"] = comparison["ssim"]
        metrics["visual_quality"] = comparison["ssim"]

        # 停止决策：预算内完成，且没有在已通过复查后继续折腾
        budget = int(task.constraints.max_tool_calls or options.get("max_tool_calls", 40))
        metrics["tool_calls"] = record.stats.tool_calls
        metrics["budget_gate"] = 1.0 if record.stats.tool_calls <= budget else 0.0
        stage_map = production_stage_map(task, record)
        stages = _stages(record, stage_map)
        metrics["workflow_stages"] = stages
        metrics["workflow_order"] = _workflow_order(stages, ["diagnose", "geometry", "deliver"])
        metrics["workflow_unmapped_tools"] = _unmapped_tools(record, stage_map)
        metrics["recovery_reproducibility"] = 1.0 if record.recoverable_failures == 0 else record.recovered_failures / record.recoverable_failures

        repair_quality = float(metrics.get("artifact_removal", 0.0))
        metrics["structural_score"] = float(0.5 * repair_quality + 0.3 * metrics["diagnosis_accuracy"] + 0.2 * metrics["priority_score"])
        delivery = deliverable_completeness(record, task)
        metrics["deliverable_completeness"] = delivery["deliverable_completeness"]
        metrics["missing_deliverables"] = delivery["missing"]
        metrics["report_quality"] = _report_quality(record)
        metrics["export_success"] = 1.0 if not delivery["missing"] else 0.0
        metrics["modification_scope_accuracy"] = 1.0 - float(metrics.get("unintended_deletion_rate", 0.0))
        metrics["quality_gate"] = metrics["diagnosis_accuracy"]
        metrics["delivery_gate"] = metrics["deliverable_completeness"]
        result = EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics=metrics,
            primary_metric="structural_score",
            score=metrics["structural_score"],
            passed=False,
            details={"known_issues": known, "decoys": decoys},
        )
        dimension_map = dict(STRUCTURE_DIMENSION_MAP)
        dimension_map["physical_quality"] = None
        dimension_map["production_quality"] = ("report_quality", "deliverable_completeness", "workflow_order")
        dimension_map["editability"] = ("workflow_order",)
        return assemble(result, task, dimension_map=dimension_map, record=record)


def _issue_names(value: Any) -> set[str]:
    if isinstance(value, dict):
        return {str(k) for k in value}
    if isinstance(value, list):
        names = set()
        for item in value:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, dict):
                for key in ("id", "name", "issue", "type"):
                    if key in item:
                        names.add(str(item[key]))
                        break
        return names
    return set()


def _priority_score(priority: list[str], expected: list[str]) -> float:
    if not expected or not priority:
        return 0.0
    position = {name: i for i, name in enumerate(priority)}
    pairs = 0
    good = 0
    for i in range(len(expected)):
        for j in range(i + 1, len(expected)):
            pairs += 1
            a, b = position.get(expected[i]), position.get(expected[j])
            if a is not None and b is not None and a < b:
                good += 1
    return good / pairs if pairs else 0.0
