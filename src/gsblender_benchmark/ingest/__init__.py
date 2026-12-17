"""外部运行产物接入：把 Harness/第三方 Agent 的 run_dir 变成 Benchmark 可评测的记录。

这个包只做 **ingest**：解析 trace/run_report/final_asset/交付物，不重放工具、
不重渲染、不改资产。需要重新执行的任务走 ``replay``，两者不能混为同一种证据。
"""

from __future__ import annotations

from .asset_adapter import ExternalAsset, asset_diff, find_final_assets, load_final_asset
from .deliverable_adapter import (
    AUTO_DELIVERABLES,
    deliverables_from_final_output,
    deliverables_from_trace,
    merge_deliverables,
)
from .external_run import (
    EVIDENCE_LEVELS,
    ExternalEvaluation,
    ExternalRun,
    ExternalRunAdapter,
    ExternalRunError,
    evaluate_external_run,
)
from .trace_adapter import TraceData, parse_trace

__all__ = [
    "AUTO_DELIVERABLES",
    "EVIDENCE_LEVELS",
    "ExternalAsset",
    "ExternalEvaluation",
    "ExternalRun",
    "ExternalRunAdapter",
    "ExternalRunError",
    "TraceData",
    "asset_diff",
    "deliverables_from_final_output",
    "deliverables_from_trace",
    "evaluate_external_run",
    "find_final_assets",
    "load_final_asset",
    "merge_deliverables",
    "parse_trace",
]
