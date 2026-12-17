"""证据采集与硬门槛：把「有没有真的改、改对没改错」从分数里独立出来。

评测器可以给出很漂亮的维度分，但如果：

* 资产根本没变（空操作）；
* 目标区域没覆盖；
* 保护区域被改；
* 必需交付物只靠 Harness 自动 ``history/report`` 凑数；
* 阶段证据缺失（外部工具没登记阶段）；

那么「通过」这个结论就不成立。本模块只负责证据与门槛，不负责算领域指标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.deliverables import published_deliverables
from ..core.gaussian import GaussianAsset
from ..core.session import SessionRecord
from ..core.stages import stage_for_call, stage_map_for
from ..core.task import BenchmarkTask
from .gaussian.selection import _region_mask

__all__ = ["Evidence", "collect_evidence", "apply_evidence_gates"]

_MATERIAL_KEYS = ("albedo", "roughness", "metallic")
_GEOMETRY_KEYS = ("xyz", "scale", "rotation", "normal", "opacity", "sh")
#: 这些 kind 不是 Agent 的显式交付，不能用来满足 required deliverable。
_NON_EXPLICIT_KINDS = frozenset({"harness_auto", "harness_final_output", "legacy", "asset_derived"})


@dataclass
class Evidence:
    asset_available: bool
    asset_changed: bool
    material_changed: int = 0
    geometry_changed: int = 0
    changed_rows: int = 0
    target_gaussians: int = 0
    target_changed: int = 0
    target_coverage: float | None = None
    protected_gaussians: int = 0
    protected_changed: int = 0
    protected_change: float | None = None
    required: list[str] = field(default_factory=list)
    delivered: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    explicit: list[str] = field(default_factory=list)
    auto: list[str] = field(default_factory=list)
    legacy: list[str] = field(default_factory=list)
    derived: list[str] = field(default_factory=list)
    deliverable_protocol: str = "none"
    explicit_completeness: float = 0.0
    stage_available: bool = False
    stages: list[str] = field(default_factory=list)
    evidence_level: str = "E3"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_available": self.asset_available,
            "asset_changed": self.asset_changed,
            "material_changed": self.material_changed,
            "geometry_changed": self.geometry_changed,
            "changed_rows": self.changed_rows,
            "target_gaussians": self.target_gaussians,
            "target_changed": self.target_changed,
            "target_coverage": self.target_coverage,
            "protected_gaussians": self.protected_gaussians,
            "protected_changed": self.protected_changed,
            "protected_change": self.protected_change,
            "required": list(self.required),
            "delivered": list(self.delivered),
            "missing": list(self.missing),
            "explicit": list(self.explicit),
            "auto": list(self.auto),
            "legacy": list(self.legacy),
            "derived": list(self.derived),
            "deliverable_protocol": self.deliverable_protocol,
            "explicit_completeness": self.explicit_completeness,
            "stage_available": self.stage_available,
            "stages": list(self.stages),
            "evidence_level": self.evidence_level,
            "warnings": list(self.warnings),
        }

    @property
    def ok(self) -> bool:
        return self.asset_available and (self.asset_changed or not self.required)


def _changed_mask(before: dict[str, np.ndarray], after: dict[str, np.ndarray], tol: float) -> tuple[np.ndarray, int, int]:
    """返回 (changed, material_changed_count, geometry_changed_count)。"""
    n = min(len(before.get("xyz", [])), len(after.get("xyz", [])))
    changed_material = np.zeros(n, dtype=bool)
    changed_geometry = np.zeros(n, dtype=bool)
    for key in _MATERIAL_KEYS:
        a, b = before.get(key), after.get(key)
        if a is None or b is None:
            continue
        a = np.asarray(a)[:n].reshape(n, -1).astype(np.float64)
        b = np.asarray(b)[:n].reshape(n, -1).astype(np.float64)
        if a.shape == b.shape:
            changed_material |= np.any(np.abs(a - b) > tol, axis=1)
        elif n:
            changed_material[:] = True
    for key in _GEOMETRY_KEYS:
        a, b = before.get(key), after.get(key)
        if a is None or b is None:
            continue
        a = np.asarray(a)[:n].reshape(n, -1).astype(np.float64)
        b = np.asarray(b)[:n].reshape(n, -1).astype(np.float64)
        if a.shape == b.shape:
            changed_geometry |= np.any(np.abs(a - b) > tol, axis=1)
        elif n:
            changed_geometry[:] = True
    changed = changed_material | changed_geometry
    return changed, int(changed_material.sum()), int(changed_geometry.sum())


def _names(value: Any) -> list[str]:
    return [str(v) for v in np.asarray(value).reshape(-1)] if value is not None else []


def collect_evidence(task: BenchmarkTask, record: SessionRecord, *, evidence_level: str = "E3") -> Evidence:
    """从会话记录收集证据；任何一步失败都降级为 warning，而不是让评测崩溃。"""
    warnings: list[str] = []
    before = dict(record.initial_snapshot or {})
    after = dict(record.final_snapshot or {})
    try:
        final_asset = GaussianAsset({k: np.array(v) for k, v in after.items()})
        asset_available = True
    except Exception as exc:
        final_asset = None
        asset_available = False
        warnings.append(f"final asset not usable: {type(exc).__name__}: {exc}")
    changed = np.zeros(0, dtype=bool)
    material_changed = geometry_changed = 0
    if asset_available and before:
        changed, material_changed, geometry_changed = _changed_mask(before, after, float(task.constraints.numeric_tolerance))
    else:
        warnings.append("initial/final snapshot missing; asset change evidence unavailable")

    target_names = list(dict.fromkeys([*task.constraints.target_regions, *(task.ground_truth.get("target_regions") or [])]))
    protected_names = list(dict.fromkeys([*task.constraints.non_target_regions, *(task.ground_truth.get("protected_regions") or [])]))
    target = np.zeros(len(changed), dtype=bool)
    protected = np.zeros(len(changed), dtype=bool)
    if final_asset is not None and target_names:
        target = np.zeros(final_asset.count, dtype=bool)
        for name in target_names:
            target |= _region_mask(task, final_asset, name)
        if len(target) > len(changed):
            target = target[: len(changed)]
        elif len(target) < len(changed):
            target = np.pad(target, (0, len(changed) - len(target)))
    if final_asset is not None and protected_names:
        for name in protected_names:
            mask = _region_mask(task, final_asset, name)
            if len(mask) > len(protected):
                mask = mask[: len(protected)]
            elif len(mask) < len(protected):
                mask = np.pad(mask, (0, len(protected) - len(mask)))
            protected |= mask
    target_coverage = float(changed[target].mean()) if target.any() and changed.size else (None if not target.any() else 0.0)
    protected_change = float(changed[protected].mean()) if protected.any() and changed.size else (None if not protected.any() else 0.0)

    registry = published_deliverables(record)
    required = []
    for item in (task.input.deliverables or []):
        if isinstance(item, str):
            required.append(item)
        elif isinstance(item, dict) and item.get("name"):
            required.append(str(item["name"]))
    delivered = registry.names()
    missing = [name for name in required if name not in delivered]
    auto = [item.name for item in registry.items() if item.kind == "harness_auto"]
    legacy = [item.name for item in registry.items() if item.kind in {"harness_final_output", "legacy"}]
    derived = [item.name for item in registry.items() if item.kind == "asset_derived"]
    explicit = [name for name in delivered if name not in set(auto) | set(legacy) | set(derived)]
    explicit_completeness = (len(required) - len([n for n in required if n not in explicit])) / len(required) if required else 1.0
    if not delivered:
        protocol = "none"
    elif explicit and not (auto or legacy or derived):
        protocol = "protocol"
    elif auto and not (explicit or legacy or derived):
        protocol = "auto"
    else:
        protocol = "mixed"

    stages: list[str] = []
    mapping = stage_map_for(task, record.tool_stage_map or {})
    for call in record.calls:
        stage = stage_for_call(call, mapping)
        if stage and (not stages or stages[-1] != stage):
            stages.append(stage)
    stage_available = bool(stages or task.input.stages or record.tool_stage_map)
    return Evidence(
        asset_available=asset_available,
        asset_changed=bool(changed.any()) or (before.get("xyz") is not None and after.get("xyz") is not None and len(before["xyz"]) != len(after["xyz"])),
        material_changed=material_changed,
        geometry_changed=geometry_changed,
        changed_rows=int(changed.sum()),
        target_gaussians=int(target.sum()),
        target_changed=int((changed & target).sum()) if changed.size and target.size else 0,
        target_coverage=target_coverage,
        protected_gaussians=int(protected.sum()),
        protected_changed=int((changed & protected).sum()) if changed.size and protected.size else 0,
        protected_change=protected_change,
        required=required,
        delivered=delivered,
        missing=missing,
        explicit=explicit,
        auto=auto,
        legacy=legacy,
        derived=derived,
        deliverable_protocol=protocol,
        explicit_completeness=explicit_completeness,
        stage_available=stage_available,
        stages=stages,
        evidence_level=evidence_level,
        warnings=warnings,
    )


def _gate(value: float, threshold: float = 1.0) -> dict[str, Any]:
    return {"value": float(value), "threshold": float(threshold), "passed": bool(float(value) >= float(threshold))}


def apply_evidence_gates(
    metrics: dict[str, Any],
    task: BenchmarkTask,
    evidence: Evidence,
    *,
    gates: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], float | None]:
    """把证据门槛并入 ``gates``，返回 ``(gates, score_cap)``。

    只有任务显式声明了 ``evaluation.options.evidence`` 才启用门槛；否则只把证据
    写进指标，保持旧任务/旧测试的评分行为不变。
    """
    options = dict((task.evaluation.options or {}).get("evidence") or {})
    metrics["evidence"] = evidence.to_dict()
    metrics["asset_changed"] = evidence.asset_changed
    metrics["target_coverage"] = evidence.target_coverage
    metrics["protected_change"] = evidence.protected_change
    metrics["deliverable_protocol"] = evidence.deliverable_protocol
    metrics["explicit_deliverable_completeness"] = evidence.explicit_completeness
    metrics.setdefault("hard_gates", {})
    out = gates if gates is not None else dict(metrics.get("hard_gates") or {})
    if not options:
        return out, None
    caps: list[float] = []
    if options.get("require_asset_change") and not evidence.asset_changed:
        out["edit_evidence"] = _gate(0.0)
        metrics["task_completion"] = 0.0
        caps.append(float(options.get("no_edit_score_cap", 0.2)))
    if options.get("require_target_coverage"):
        threshold = float(options.get("target_coverage_threshold", 0.2))
        coverage = evidence.target_coverage if evidence.target_coverage is not None else 0.0
        if coverage < threshold:
            out["target_coverage_gate"] = _gate(coverage, threshold)
            caps.append(float(options.get("target_coverage_score_cap", 0.2)))
    if options.get("require_no_protected_change") and evidence.protected_changed:
        out["protected_region_gate"] = _gate(0.0)
        caps.append(0.0)
    if options.get("require_deliverable_protocol") and evidence.explicit_completeness < 1.0:
        out["deliverable_protocol_gate"] = _gate(evidence.explicit_completeness)
        caps.append(float(options.get("deliverable_protocol_score_cap", 0.6)))
    if options.get("require_stages") and not evidence.stage_available:
        out["stage_evidence_gate"] = _gate(0.0)
        caps.append(float(options.get("stage_evidence_score_cap", 0.6)))
    metrics["hard_gates"] = out
    return out, (min(caps) if caps else None)
