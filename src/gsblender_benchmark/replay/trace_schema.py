"""ReplayTrace 数据结构与 Schema 校验（开发清单 §7.2）。

轨迹文件是 Benchmark 的「实验原始记录」，必须满足：

1. 可独立阅读：记录 Agent、环境、初始/最终资产哈希、每次工具调用与观察；
2. 可独立重放：工具调用参数、相机、光照、渲染参数、状态版本齐全；
3. 可对比：执行状态、错误、失败原因与重试都有显式字段。

Schema 定义在 ``schemas/replay_trace.schema.json``，加载时做结构校验；
未安装 ``jsonschema`` 时使用内置的轻量校验器。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from ..utils import load_json, write_json_atomic

__all__ = [
    "SCHEMA_VERSION",
    "EVENT_TYPES",
    "ReplayEvent",
    "ReplayTrace",
    "load_replay_schema",
    "validate_trace",
    "event_type_for_tool",
]

SCHEMA_VERSION = "replay/v1"
SCHEMA_PATH = "schemas/replay_trace.schema.json"
REQUIRED_TOP_LEVEL = ("schema_version", "trace_id", "task_id", "agent", "environment", "initial_state", "events", "final_state")
REQUIRED_EVENT_FIELDS = ("event_id", "step", "type", "timestamp")
EVENT_TYPES = (
    "observation",
    "tool_call",
    "material_edit",
    "geometry_edit",
    "transaction",
    "error",
    "recovery",
    "final",
    "note",
)

_MATERIAL_TOOLS = ("set_material", "set_material_by_region", "restore_material")
_GEOMETRY_TOOLS = ("translate_gaussians", "rotate_gaussians", "scale_gaussians", "delete_gaussians", "duplicate_gaussians")
_TRANSACTION_TOOLS = ("commit_edit", "rollback")


def event_type_for_tool(tool: str) -> str:
    if tool in _MATERIAL_TOOLS:
        return "material_edit"
    if tool in _GEOMETRY_TOOLS:
        return "geometry_edit"
    if tool in _TRANSACTION_TOOLS:
        return "transaction"
    return "tool_call"


def load_replay_schema(path: str | Path | None = None) -> dict[str, Any]:
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    try:
        ref = resources.files("gsblender_benchmark").joinpath(SCHEMA_PATH)
        with ref.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, ModuleNotFoundError):
        schema_path = Path(__file__).resolve().parents[1] / "schemas" / "replay_trace.schema.json"
        with open(schema_path, encoding="utf-8") as fh:
            return json.load(fh)


def validate_trace(data: dict[str, Any], *, use_jsonschema: bool | None = None) -> list[str]:
    """返回错误列表；空列表表示通过。"""
    if use_jsonschema is None:
        try:
            import jsonschema  # noqa: F401

            use_jsonschema = True
        except ImportError:
            use_jsonschema = False
    if use_jsonschema:
        from jsonschema import validators

        schema = load_replay_schema()
        validator = validators.validator_for(schema)(schema)
        return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in validator.iter_errors(data)]
    if not isinstance(data, dict):
        return ["trace must be a JSON object"]
    errors: list[str] = []
    for key in REQUIRED_TOP_LEVEL:
        if key not in data:
            errors.append(f"missing '{key}'")
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be '{SCHEMA_VERSION}'")
    events = data.get("events")
    if events is not None and not isinstance(events, list):
        errors.append("'events' must be an array")
        events = []
    for idx, event in enumerate(events or []):
        if not isinstance(event, dict):
            errors.append(f"events[{idx}] must be an object")
            continue
        for key in REQUIRED_EVENT_FIELDS:
            if key not in event:
                errors.append(f"events[{idx}] missing '{key}'")
        if event.get("type") not in EVENT_TYPES:
            errors.append(f"events[{idx}] unknown type '{event.get('type')}'")
        if not isinstance(event.get("step", 0), int):
            errors.append(f"events[{idx}] step must be an integer")
    for key in ("agent", "environment", "initial_state", "final_state"):
        if key in data and not isinstance(data[key], dict):
            errors.append(f"'{key}' must be an object")
    return errors


_EVENT_FIELDS = frozenset(
    {
        "event_id", "step", "type", "timestamp", "status", "tool", "arguments", "result", "camera_pose",
        "lighting", "render_settings", "artifacts", "state_version", "asset_refs", "error", "selection",
        "material_delta", "extra",
    }
)


@dataclass
class ReplayEvent:
    event_id: str
    step: int
    type: str
    timestamp: float
    status: str = "ok"
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    camera_pose: dict[str, Any] = field(default_factory=dict)
    lighting: dict[str, Any] = field(default_factory=dict)
    render_settings: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    state_version: int | None = None
    asset_refs: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    selection: list[int] | None = None
    material_delta: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


    def to_dict(self) -> dict[str, Any]:
        out = {
            "event_id": self.event_id,
            "step": self.step,
            "type": self.type,
            "timestamp": round(float(self.timestamp), 6),
            "status": self.status,
            "tool": self.tool,
            "arguments": self.arguments,
            "result": self.result,
            "camera_pose": self.camera_pose,
            "lighting": self.lighting,
            "render_settings": self.render_settings,
            "artifacts": self.artifacts,
            "state_version": self.state_version,
            "asset_refs": self.asset_refs,
            "error": self.error,
            "selection": self.selection,
            "material_delta": self.material_delta,
            "extra": self.extra,
        }
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayEvent:
        return cls(
            event_id=str(data.get("event_id", f"evt-{data.get('step', 0)}")),
            step=int(data.get("step", 0)),
            type=str(data.get("type", "tool_call")),
            timestamp=float(data.get("timestamp", 0.0)),
            status=str(data.get("status", "ok")),
            tool=data.get("tool"),
            arguments=dict(data.get("arguments") or {}),
            result=dict(data.get("result") or {}),
            camera_pose=dict(data.get("camera_pose") or {}),
            lighting=dict(data.get("lighting") or {}),
            render_settings=dict(data.get("render_settings") or {}),
            artifacts=list(data.get("artifacts") or []),
            state_version=data.get("state_version"),
            asset_refs=dict(data.get("asset_refs") or {}),
            error=data.get("error"),
            selection=data.get("selection"),
            material_delta=data.get("material_delta"),
            extra={**dict(data.get("extra") or {}), **{k: v for k, v in data.items() if k not in _EVENT_FIELDS}},
        )


@dataclass
class ReplayTrace:
    trace_id: str
    task_id: str
    agent: dict[str, Any]
    environment: dict[str, Any]
    initial_state: dict[str, Any]
    final_state: dict[str, Any]
    events: list[ReplayEvent] = field(default_factory=list)
    result: dict[str, Any] | None = None
    final_output: Any = None
    failure: dict[str, Any] | None = None
    session_stats: dict[str, Any] = field(default_factory=dict)
    deterministic: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    created_at: float = 0.0
    task: dict[str, Any] = field(default_factory=dict)
    #: 评测所需的任务定义（含 GT）。轨迹本身不对 Agent 公开，重放时才用它重新评测。
    scoring_task: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "created_at": self.created_at,
            "agent": self.agent,
            "environment": self.environment,
            "initial_state": self.initial_state,
            "events": [e.to_dict() for e in self.events],
            "final_state": self.final_state,
            "result": self.result,
            "final_output": self.final_output,
            "failure": self.failure,
            "session_stats": self.session_stats,
            "deterministic": self.deterministic,
            "notes": self.notes,
            "task": self.task,
            "scoring_task": self.scoring_task,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, validate: bool = True) -> ReplayTrace:
        if validate:
            errors = validate_trace(data)
            if errors:
                raise ValueError("invalid ReplayTrace: " + "; ".join(errors))
        return cls(
            trace_id=str(data["trace_id"]),
            task_id=str(data["task_id"]),
            agent=dict(data.get("agent") or {}),
            environment=dict(data.get("environment") or {}),
            initial_state=dict(data.get("initial_state") or {}),
            final_state=dict(data.get("final_state") or {}),
            events=[ReplayEvent.from_dict(e) for e in data.get("events") or []],
            result=data.get("result"),
            final_output=data.get("final_output"),
            failure=data.get("failure"),
            session_stats=dict(data.get("session_stats") or {}),
            deterministic=dict(data.get("deterministic") or {}),
            notes=list(data.get("notes") or []),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            created_at=float(data.get("created_at", 0.0)),
            task=dict(data.get("task") or {}),
            scoring_task=dict(data.get("scoring_task") or {}),
        )

    @classmethod
    def load(cls, source: str | Path | dict[str, Any], *, validate: bool = True) -> ReplayTrace:
        data = load_json(source) if not isinstance(source, dict) else source
        return cls.from_dict(data, validate=validate)

    def save(self, path: str | Path) -> Path:
        return write_json_atomic(path, self.to_dict())

    # ---- 查询 -----------------------------------------------------------
    def tool_events(self) -> list[ReplayEvent]:
        return [e for e in self.events if e.type in ("tool_call", "material_edit", "geometry_edit", "transaction")]

    def observation_events(self) -> list[ReplayEvent]:
        return [e for e in self.events if e.type == "observation"]

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)
