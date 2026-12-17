"""外部 run → Benchmark 评测结果。

这是 M4 的核心入口：输入一个 Harness/第三方 Agent 的 ``run_dir``，输出一份
可复现的评测报告。它**只 ingest 证据**，不重放工具、不重渲染、不改资产。

证据等级（报告里必须显式给出）：

* ``E3``：最终资产 + GT + 轨迹 + 必需交付物齐全；
* ``E2``：最终资产 + GT + 轨迹（交付物不完整）；
* ``E1``：交付物 + 轨迹（没有最终资产）；
* ``E0``：没有可用证据 → ``not_evaluable``。

关键语义：

* ``not_evaluable`` 不是 0 分；``score`` 为 ``None``，并给出具体原因；
* ``benchmark_status`` 由 Benchmark 评测结果决定，不能直接从 Harness 的
  ``terminated`` / ``acceptance_failed`` 映射；
* 缺失的交付物维度不进分母；不会用 0 或 1 偷偷补。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from ..core.assets import AssetLibrary
from ..core.gaussian import GaussianAsset
from ..core.session import SessionRecord, SessionStats
from ..core.stages import stage_map_for
from ..core.task import BenchmarkTask, effective_budget
from ..evaluators import build_evaluator
from ..evaluators.base import EvaluationResult
from ..utils import load_json
from .asset_adapter import ExternalAsset, asset_diff, load_final_asset, summarize_asset_diff
from .deliverable_adapter import (
    deliverables_from_final_output,
    deliverables_from_trace,
    merge_deliverables,
    required_deliverable_names,
)
from .trace_adapter import TraceData, parse_trace

__all__ = [
    "EVIDENCE_LEVELS",
    "ExternalEvaluation",
    "ExternalRun",
    "ExternalRunAdapter",
    "ExternalRunError",
    "evaluate_external_run",
    "requires_final_asset",
]

EVIDENCE_LEVELS = ("E0", "E1", "E2", "E3")


class ExternalRunError(RuntimeError):
    """外部 run 结构非法/缺必需输入（不是任务失败）。"""


def _summary(run_report: Mapping[str, Any]) -> dict[str, Any]:
    summary = run_report.get("summary")
    return dict(summary) if isinstance(summary, Mapping) else {}


def _contract_field(contract: Any, key: str, default: Any = None) -> Any:
    if contract is None:
        return default
    if isinstance(contract, Mapping):
        return contract.get(key, default)
    return getattr(contract, key, default)


def requires_final_asset(task: BenchmarkTask) -> bool:
    """任务是否必须有最终资产才能评。

    优先看任务显式声明；没有声明时，只有「没有最终资产、但有交付物/轨迹」的
    运行允许降到 E1，避免把旧任务一概判死。
    """
    evidence = dict((task.evaluation.options or {}).get("evidence") or {})
    mode = str(evidence.get("mode") or "").lower()
    if evidence.get("require_asset_change") is False or mode in {"deliverables", "trace"}:
        return False
    if evidence.get("require_asset_change") is True or mode in {"asset_edit", "hybrid"}:
        return True
    return not task.constraints.read_only


@dataclass
class ExternalRun:
    """一次外部运行的可评测记录。"""

    task: BenchmarkTask
    run_dir: Path
    run_report: dict[str, Any]
    external_status: str
    initial_asset: GaussianAsset
    final_asset: ExternalAsset | None = None
    calls: list[Any] = field(default_factory=list)
    observations: list[Any] = field(default_factory=list)
    stats: SessionStats = field(default_factory=SessionStats)
    deliverables: list[dict[str, Any]] = field(default_factory=list)
    evidence_level: str = "E0"
    not_evaluable_reason: str | None = None
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, str] = field(default_factory=dict)
    asset_diff: dict[str, Any] = field(default_factory=dict)
    recoverable_failures: int = 0
    recovered_failures: int = 0
    required_missing: list[str] = field(default_factory=list)
    contract_hash: str = ""
    toolset_profile: str = ""
    tool_stage_map: dict[str, str] = field(default_factory=dict)

    # ---- 报告 -----------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_dir.name,
            "task_id": self.task.task_id,
            "external_status": self.external_status,
            "toolset_profile": self.toolset_profile,
            "asset_tier": str((self.initial_asset.metadata.extra or {}).get("tier") or "unknown"),
            "budget": effective_budget(self.task, self.toolset_profile),
            "contract_hash": self.contract_hash,
            "evidence_level": self.evidence_level,
            "not_evaluable_reason": self.not_evaluable_reason,
            "gaussian_count": self.final_asset.asset.count if self.final_asset else self.initial_asset.count,
            "asset": self.final_asset.to_dict() if self.final_asset else None,
            "asset_diff": dict(self.asset_diff),
            "stats": self.stats.to_dict(),
            "recoverable_failures": self.recoverable_failures,
            "recovered_failures": self.recovered_failures,
            "deliverables": [dict(item) for item in self.deliverables],
            "required_missing": list(self.required_missing),
            "provenance": dict(self.provenance),
            "warnings": list(self.warnings),
        }

    def to_session_record(self) -> SessionRecord:
        final_snapshot = self.final_asset.asset.snapshot() if self.final_asset else self.initial_asset.snapshot()
        record = SessionRecord(
            task_id=self.task.task_id,
            final_output=self.run_report.get("final_output"),
            initial_snapshot=self.initial_asset.snapshot(),
            final_snapshot=final_snapshot,
            calls=list(self.calls),
            observations=list(self.observations),
            stats=self.stats,
            recovered_failures=self.recovered_failures,
            recoverable_failures=self.recoverable_failures,
            task_fingerprint=self.task.fingerprint,
            tool_stage_map=dict(self.tool_stage_map),
            task_stage_map=stage_map_for(self.task, {}),
            deliverables=list(self.deliverables),
            run_source="harness",
            evidence_level=self.evidence_level,
            task_version=self.task.version,
            toolset_profile=self.toolset_profile,
            contract_hash=self.contract_hash,
            provenance=dict(self.provenance),
            warnings=list(self.warnings),
        )
        return record


@dataclass
class ExternalEvaluation:
    """一次外部评测的结果。"""

    run: ExternalRun
    result: EvaluationResult | None
    evaluation_status: str
    benchmark_status: str
    not_evaluable_reason: str | None = None
    error: str | None = None

    @property
    def score(self) -> float | None:
        return None if self.result is None or self.result.skipped_reason else float(self.result.score)

    def to_dict(self) -> dict[str, Any]:
        metrics = dict(self.result.metrics) if self.result else {}
        data = {
            **self.run.summary(),
            "benchmark_status": self.benchmark_status,
            "evaluation_status": self.evaluation_status,
            "not_evaluable_reason": self.not_evaluable_reason,
            "score": self.score,
            "passed": bool(self.result.passed) if self.result else False,
            "metrics": metrics,
            "dimensions": metrics.get("dimensions") if isinstance(metrics.get("dimensions"), Mapping) else {},
            "error": self.error,
        }
        if self.result is not None:
            data["evaluation"] = self.result.to_dict()
        return data

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p


class ExternalRunAdapter:
    """读取一个外部 ``run_dir``，构造 :class:`ExternalRun` 并调用 Evaluator。"""

    def __init__(
        self,
        task: BenchmarkTask,
        run_dir: str | Path,
        library: AssetLibrary,
        *,
        contract: Any = None,
        stage_map: Mapping[str, str] | None = None,
        profile: str | None = None,
        sidecar: str | Path | None = None,
        align: str = "xyz",
        atol: float = 1e-6,
    ) -> None:
        self.task = task
        self.run_dir = Path(run_dir)
        self.library = library
        self.contract = contract
        self.stage_map = dict(stage_map or {})
        self.profile_override = profile
        self.profile = profile or task.constraints.toolset_profile or "custom"
        self.sidecar = sidecar
        self.align = align
        self.atol = atol

    # ---- 读入 -----------------------------------------------------------
    def _read_run_report(self) -> dict[str, Any]:
        path = self.run_dir / "run_report.json"
        if not path.is_file():
            raise ExternalRunError(f"missing run_report.json in {self.run_dir}")
        report = load_json(path)
        if not isinstance(report, dict):
            raise ExternalRunError(f"run_report.json is not an object: {path}")
        return report

    def _read_trace(self) -> TraceData:
        path = self.run_dir / "trace.jsonl"
        if not path.is_file():
            return TraceData(warnings=["missing trace.jsonl"])
        return parse_trace(path, stage_map=self.stage_map or None)

    def _load_deliverables(self, run_report: Mapping[str, Any], trace: TraceData) -> list[dict[str, Any]]:
        # final_output 先放，protocol 后放：同名时 protocol 覆盖 legacy/auto。
        return merge_deliverables(
            deliverables_from_final_output(run_report.get("final_output")),
            deliverables_from_trace(trace.events),
        )

    def _evidence_level(
        self,
        *,
        has_final: bool,
        has_calls: bool,
        has_deliverables: bool,
        missing_required: list[str],
    ) -> str:
        if has_final and has_calls and not missing_required:
            return "E3"
        if has_final:
            return "E2"
        if has_calls or has_deliverables:
            return "E1"
        return "E0"

    # ---- 构造 -----------------------------------------------------------
    def load(self) -> ExternalRun:
        report = self._read_run_report()
        task_id = report.get("task_id")
        if task_id and not _task_id_matches(str(task_id), self.task.task_id):
            raise ExternalRunError(f"run_report task_id {task_id!r} != task {self.task.task_id!r}")
        if self.profile_override is None:
            # EXP2 的 Harness 任务以 ``*_gs`` 后缀标识 GSBlender 工具集。
            self.profile = "gsblender-311" if str(task_id or "").endswith("_gs") else (self.task.constraints.toolset_profile or "custom")
        initial = self.library.load_asset(self.task.asset_id)
        trace = self._read_trace()
        warnings = list(trace.warnings)
        final_asset: ExternalAsset | None = None
        alignment_error: str | None = None
        try:
            final_asset = load_final_asset(
                self.run_dir,
                initial,
                sidecar=self.sidecar,
                align=self.align,
                atol=self.atol,
            )
        except Exception as exc:  # 对齐失败是可解释的不可评，不是评测器崩溃
            alignment_error = f"{type(exc).__name__}: {exc}"
            warnings.append(f"final asset rejected: {alignment_error}")
        deliverables = self._load_deliverables(report, trace)
        required = required_deliverable_names(self.task)
        names = set(deliverable_names_in_list(deliverables))
        missing_required = [name for name in required if name not in names]

        has_final = final_asset is not None
        level = self._evidence_level(
            has_final=has_final,
            has_calls=bool(trace.calls),
            has_deliverables=bool(deliverables),
            missing_required=missing_required,
        )
        reason: str | None = None
        if alignment_error:
            reason = "asset_alignment_failed"
        elif has_final and final_asset is not None:
            # 原始资产的 GT 合并失败/为空时，至少报告里要明确；具体是否可评交给 Evaluator。
            if not final_asset.alignment or not final_asset.alignment.aligned:
                reason = "missing_ground_truth"
        elif not has_final and requires_final_asset(self.task) and not task_is_deliverable_only(self.task):
            reason = "missing_final_asset"
        elif level == "E0":
            reason = "no_evidence"

        summary = _summary(report)
        stats = SessionStats(
            tool_calls=int(trace.stats.tool_calls or summary.get("tool_calls") or 0),
            observation_calls=int(trace.stats.observation_calls or summary.get("observations") or 0),
            blocked_calls=int(trace.stats.blocked_calls or 0),
            failed_calls=int(trace.stats.failed_calls or 0),
            mutating_calls=int(trace.stats.mutating_calls or 0),
            cost=float(summary.get("cost") or 0.0),
            tokens_in=int(summary.get("tokens_in") or 0),
            tokens_out=int(summary.get("tokens_out") or 0),
            wall_time_s=float(summary.get("duration_s") or 0.0),
        )
        diff = asset_diff(initial, final_asset.asset) if final_asset else {}
        contract_hash = str(_contract_field(self.contract, "contract_hash", "") or "")
        contract_stage_map = dict(_contract_field(self.contract, "stage_map", {}) or {})
        combined_stage = dict(contract_stage_map)
        combined_stage.update(self.stage_map)
        provenance = {
            "run_report": str(self.run_dir / "run_report.json"),
            "trace": str(self.run_dir / "trace.jsonl") if (self.run_dir / "trace.jsonl").is_file() else "missing",
            "asset": str(final_asset.path) if final_asset else "missing",
            "gt": "row_aligned" if final_asset and final_asset.alignment else "missing",
            "deliverables": "protocol+harness" if deliverables else "missing",
        }
        return ExternalRun(
            task=self.task,
            run_dir=self.run_dir,
            run_report=report,
            external_status=str(report.get("status") or "unknown"),
            initial_asset=initial,
            final_asset=final_asset,
            calls=list(trace.calls),
            observations=list(trace.observations),
            stats=stats,
            deliverables=deliverables,
            evidence_level=level,
            not_evaluable_reason=reason,
            warnings=warnings,
            provenance=provenance,
            asset_diff=summarize_asset_diff(diff) if diff else {},
            recoverable_failures=int(trace.recoverable_failures or 0),
            recovered_failures=int(trace.recovered_failures or 0),
            required_missing=missing_required,
            contract_hash=contract_hash,
            toolset_profile=self.profile,
            tool_stage_map=stage_map_for(self.task, combined_stage),
        )

    # ---- 评测 -----------------------------------------------------------
    def evaluate(self) -> ExternalEvaluation:
        run = self.load()
        if run.not_evaluable_reason:
            return ExternalEvaluation(
                run=run,
                result=None,
                evaluation_status="not_evaluable",
                benchmark_status="skipped",
                not_evaluable_reason=run.not_evaluable_reason,
            )
        record = run.to_session_record()
        evaluator = build_evaluator(self.task.evaluation.evaluator, self.task.evaluation.options)
        try:
            result = evaluator(self.task, record, asset=run.final_asset.asset if run.final_asset else None)
        except Exception as exc:  # 评测器自身崩溃，不能算 Agent 失败
            return ExternalEvaluation(
                run=run,
                result=None,
                evaluation_status="evaluator_error",
                benchmark_status="evaluator_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        if result.skipped_reason:
            return ExternalEvaluation(
                run=run,
                result=result,
                evaluation_status="not_evaluable",
                benchmark_status="skipped",
                not_evaluable_reason=_skip_reason_code(result.skipped_reason),
            )
        evaluation_status = "evaluated" if run.evidence_level == "E3" else "partial"
        if result.passed:
            benchmark_status = "ok"
        elif run.external_status in {"budget_exceeded"}:
            benchmark_status = "timeout"
        elif float(result.score) > 0:
            benchmark_status = "partial"
        else:
            benchmark_status = "failed"
        return ExternalEvaluation(
            run=run,
            result=result,
            evaluation_status=evaluation_status,
            benchmark_status=benchmark_status,
        )


def _task_id_matches(run_task_id: str, task_id: str) -> bool:
    """允许外部运行在任务 ID 后加 profile 后缀（EXP2 的 ``*_gs``）。"""
    if run_task_id == task_id:
        return True
    return run_task_id.startswith(task_id + "_") or task_id.startswith(run_task_id + "_")


def deliverable_names_in_list(items: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("name")) for item in items if item.get("name")]


def task_is_deliverable_only(task: BenchmarkTask) -> bool:
    evidence = dict((task.evaluation.options or {}).get("evidence") or {})
    return str(evidence.get("mode") or "").lower() in {"deliverables", "trace"}


def _skip_reason_code(reason: str) -> str:
    text = str(reason).lower()
    if "ground_truth" in text or "ground truth" in text:
        return "missing_ground_truth"
    return "evaluator_skipped"


def evaluate_external_run(
    task: BenchmarkTask,
    run_dir: str | Path,
    library: AssetLibrary,
    **kwargs: Any,
) -> ExternalEvaluation:
    """便捷入口：构造 adapter 并评测。"""
    return ExternalRunAdapter(task, run_dir, library, **kwargs).evaluate()
