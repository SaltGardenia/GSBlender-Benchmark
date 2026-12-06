"""轨迹记录器（开发清单 §7.1）。

记录粒度：
* 初始资产快照（哈希 + 形状），初始 Blender 场景 / 相机 / 光照（若后端提供）；
* 每次工具调用的参数、结果、耗时、起始状态版本；
* 每次观察的相机位姿、光照、渲染参数与 artifact 引用；
* 每次物料/几何编辑前后的参数差异摘要（不存全量数组，太大）；
* 失败、重试、回滚与终止原因。

**不会**记录任何 GT 数据：初始快照只取非 ``*_gt`` 数组。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..core.gaussian import GaussianAsset, is_gt_key
from ..core.session import Observation, SessionRecord, ToolCallRecord
from ..utils import ensure_dir
from .trace_schema import ReplayEvent, ReplayTrace, event_type_for_tool

__all__ = ["TraceRecorder", "asset_state_summary", "OBSERVATION_TOOLS"]

#: 渲染/观察类工具：记录为 ``observation`` 事件而不是 ``tool_call``。
OBSERVATION_TOOLS = frozenset({"render_view", "observe", "list_views"})


def asset_state_summary(asset: GaussianAsset) -> dict[str, Any]:
    # 只暴露数组名与形状（即使是 GT 也只出现在这里作为「有哪些 GT」的列表时也不行）
    arrays = {k: v for k, v in asset._arrays.items() if not is_gt_key(k)}
    return {
        "asset_id": asset.metadata.asset_id,
        "asset_hash": asset.digest(),
        "representation": asset.metadata.representation,
        "num_gaussians": asset.count,
        "version": asset.version,
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "blend_file": asset.metadata.blend_file,
    }


class TraceRecorder:
    def __init__(
        self,
        task: Any,
        *,
        environment: dict[str, Any] | None = None,
        renderer: Any = None,
        trace_id: str | None = None,
    ) -> None:
        self.task = task
        self.environment = dict(environment or {})
        self.renderer = renderer
        self.trace_id = trace_id or f"replay_{task.task_id}_{int(time.time() * 1000) % 1000000:06d}"
        self.agent: dict[str, Any] = {}
        self.created_at = time.time()
        self._events: list[ReplayEvent] = []
        self._counter = 0
        self._initial_state: dict[str, Any] | None = None
        self._session: Any = None
        self._material_before: dict[str, np.ndarray] | None = None
        #: 重放时继承原轨迹的确定性设置（种子、模式），避免重放基线被重写。
        self.deterministic: dict[str, Any] | None = None
        self._observation_step = 0

    # ---- 配置 -----------------------------------------------------------
    def set_agent(self, info: dict[str, Any]) -> None:
        self.agent = dict(info)

    def bind_session(self, session: Any) -> None:
        """拿资产快照；同时记录渲染后端名与光照默认值。"""
        self._session = session
        asset = session.asset
        self._initial_state = {
            **asset_state_summary(asset),
            "lighting": _public_dict(getattr(self.task.input, "lighting", {})),
            "camera": _public_dict(getattr(self.task.input, "camera", {})),
            "scene": {"renderer": getattr(self.renderer, "name", type(self.renderer).__name__) if self.renderer else None},
        }
        self._material_before = _material_snapshot(asset)
        self._add(
            type="note",
            status="ok",
            step=0,
            extra={"message": "session started", "asset_hash": self._initial_state["asset_hash"]},
        )

    # ---- 事件 -----------------------------------------------------------
    def _add(self, *, type: str, status: str = "ok", step: int | None = None, **kwargs: Any) -> ReplayEvent:
        """追加事件。``step`` 优先沿用会话里的工具步骤号，保证重放可逐条对齐。"""
        self._counter += 1
        event = ReplayEvent(
            event_id=f"evt-{self._counter:05d}",
            step=step if step is not None else self._next_step(),
            type=type,
            timestamp=time.time() - self.created_at,
            status=status,
            **kwargs,
        )
        self._events.append(event)
        return event

    def _next_step(self) -> int:
        steps = [e.step for e in self._events]
        return (max(steps) + 1) if steps else 1



    def record_tool_call(self, record: ToolCallRecord, *, asset: GaussianAsset | None = None) -> ReplayEvent:
        if record.tool in OBSERVATION_TOOLS:
            return self.record_tool_observation(record)
        event_type = event_type_for_tool(record.tool)
        status = "blocked" if record.blocked else ("ok" if record.ok else "failed")
        selection = None
        artifact = record.result.data.get("artifact") if isinstance(record.result.data, dict) else None
        artifacts = [artifact] if artifact else []
        material_delta = None
        if asset is not None and self._material_before is not None and event_type == "material_edit":
            after = _material_snapshot(asset)
            material_delta = _material_delta(self._material_before, after, record.arguments)
            self._material_before = after
        if isinstance(record.result.data, dict) and "indices" in record.result.data:
            selection = list(record.result.data.get("indices") or [])[:512]
        event = self._add(
            type=event_type,
            status=status,
            step=record.step,
            tool=record.tool,
            arguments=_public_dict(record.arguments),
            result=_public_dict(record.result.to_dict()),
            state_version=record.result.version,
            error=None if record.ok else {"type": record.result.error_type, "message": record.result.error},
            selection=selection,
            material_delta=material_delta,
            artifacts=artifacts,
            extra={"started_at": record.started_at - self.created_at, "finished_at": record.finished_at - self.created_at},
        )
        return event

    def record_tool_observation(self, record: ToolCallRecord) -> ReplayEvent:
        """渲染类工具调用：只记一条 ``observation`` 事件，结果并进该事件。

        渲染工具的返回值就是一次观察，若再单独记一条观察事件会让时间线出现
        重复步骤，重放时也无法逐条对齐。
        """
        data = record.result.data if isinstance(record.result.data, dict) else {}
        status = "blocked" if record.blocked else ("ok" if record.ok else "failed")
        return self._add(
            type="observation",
            status=status,
            step=record.step,
            tool=record.tool,
            arguments=_public_dict(record.arguments),
            camera_pose=_public_dict(data.get("camera") or record.arguments.get("camera") or {}),
            lighting=_public_dict(data.get("lighting") or record.arguments.get("lighting") or {}),
            render_settings=_public_dict(record.arguments.get("render_settings") or {}),
            state_version=record.result.version,
            artifacts=[data["artifact"]] if isinstance(data.get("artifact"), dict) else [],
            error=None if record.ok else {"type": record.result.error_type, "message": record.result.error},
            result={"ok": record.ok, "observation_id": data.get("observation_id"), "rendered": data.get("rendered")},
            extra={"image_shape": data.get("image_shape")},
        )

    def record_observation(self, obs: Observation) -> ReplayEvent:
        """观察事件只由渲染工具触发；会话内自动生成的上下文/验证观察不单独记事件。

        渲染工具（``render_view`` / ``observe``）的事件已经在 ``record_tool_call`` 里
        以同一 step 记过，这里必须跳过，否则时间线会多出一条重复观察。
        """
        if not obs.rendered:
            return None  # type: ignore[return-value]
        if obs.tool in OBSERVATION_TOOLS:
            return None  # type: ignore[return-value]
        return self._add_observation(obs)

    def _add_observation(self, obs: Observation) -> ReplayEvent:
        return self._add(
            type="observation",
            # 会话在构造 Observation 之前通过 next_observation_step() 预留了步骤号，
            # 用它保证「工具调用」与「观察」在时间线上是同一步。
            step=self._observation_step or self._next_step(),
            tool=obs.tool,
            camera_pose=_public_dict(obs.camera),
            lighting=_public_dict(obs.lighting),
            render_settings=_public_dict(obs.render_settings),
            state_version=obs.state_version,
            artifacts=[obs.artifact] if obs.artifact else [],
            extra={
                "kind": obs.kind,
                "rendered": obs.rendered,
                "image_shape": list(np.asarray(obs.image).shape) if obs.image is not None else None,
            },
        )

    def next_observation_step(self) -> int:
        """由会话在构造 Observation 之前调用，把步骤号与工具调用计数对齐。"""
        self._observation_step = (
            int(self._session.stats.tool_calls) + 1 if self._session is not None else self._next_step()
        )
        return self._observation_step

    def record_final(self, record: SessionRecord, final_output: Any, result: Any = None) -> None:
        # 评测结果里的 details 可能列出 GT 数组名（如 gt_keys），轨迹不对 Agent 公开这些信息，
        # 因此只保留可公开的指标与判定。
        public_result = None
        if hasattr(result, "to_dict"):
            public_result = result.to_dict()
            public_result.pop("details", None)
        self._add(
            type="final",
            status="failed" if record.failure else "ok",
            error=_public_dict(record.failure) if record.failure else None,
            result=public_result or {},
            extra={
                "final_output": _public_dict(final_output),
                "recoverable_failures": record.recoverable_failures,
                "recovered_failures": record.recovered_failures,
            },
        )

    # ---- 输出 -----------------------------------------------------------
    def build(self, record: SessionRecord, result: Any = None, final_output: Any = None) -> ReplayTrace:
        self.record_final(record, final_output, result)
        final_summary = (
            asset_state_summary(self._session.asset)
            if self._session is not None
            else {"asset_hash": "sha256:" + "0" * 64, "num_gaussians": 0}
        )
        initial = self._initial_state or {
            "asset_id": self.task.asset_id,
            "asset_hash": "sha256:" + "0" * 64,
            "num_gaussians": int(np.asarray(record.initial_snapshot.get("xyz", np.zeros((0, 3)))).shape[0]),
        }
        deterministic = self.deterministic or {
            "mode": "recorded",
            "seeds": {"task": int(getattr(self.task, "seed", 0))},
            "tolerances": {"asset_hash": "exact", "metrics": float((self.task.evaluation.options or {}).get("tolerance", 1e-6))},
        }
        return ReplayTrace(
            trace_id=self.trace_id,
            task_id=self.task.task_id,
            agent=self.agent,
            environment=self.environment,
            initial_state=initial,
            final_state={
                "asset_hash": final_summary["asset_hash"],
                "version": final_summary.get("version"),
                "num_gaussians": final_summary.get("num_gaussians"),
                "material_state": _material_snapshot_dict(self._material_before) if self._material_before else None,
            },
            events=list(self._events),
            result=_public_result(result),
            final_output=_public_dict(final_output),
            failure=_public_dict(record.failure) if record.failure else None,
            session_stats=record.stats.to_dict(),
            deterministic=deterministic,
            created_at=self.created_at,
            task=self.task.to_dict(include_ground_truth=False),
            scoring_task=self.task.to_dict(include_ground_truth=True),
        )

    def write(self, path: str | Path) -> Path:
        """把当前已知事件写成一份「不完整」轨迹（用于崩溃恢复）。"""
        path = Path(path)
        ensure_dir(path.parent)
        trace = ReplayTrace(
            trace_id=self.trace_id,
            task_id=self.task.task_id,
            agent=self.agent,
            environment=self.environment,
            initial_state=self._initial_state or {"asset_id": self.task.asset_id, "asset_hash": "sha256:" + "0" * 64},
            final_state={"asset_hash": (self._session.asset.digest() if self._session else "sha256:" + "0" * 64)},
            events=list(self._events),
            created_at=self.created_at,
            task=self.task.to_dict(include_ground_truth=False),
            scoring_task=self.task.to_dict(include_ground_truth=True),
        )
        return trace.save(path)


def _public_result(result: Any) -> Any:
    if not hasattr(result, "to_dict"):
        return result
    payload = result.to_dict()
    payload.pop("details", None)
    return payload


def _public_dict(value: Any) -> Any:
    """过滤 GT 并转成可 JSON 化的结构。"""
    import json

    from ..utils import dumps_json

    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 1024 else {"shape": list(value.shape), "omit": "too_large"}
    try:
        return json.loads(dumps_json(value, indent=None))
    except Exception:
        return str(value)


def _material_snapshot(asset: GaussianAsset) -> dict[str, np.ndarray]:
    out = {}
    for key in ("albedo", "roughness", "metallic"):
        value = asset.get(key)
        if value is not None:
            out[key] = np.array(value, copy=True)
    return out


def _material_snapshot_dict(snapshot: dict[str, np.ndarray]) -> dict[str, Any]:
    out = {}
    for key, value in snapshot.items():
        arr = np.asarray(value, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()) if arr.size else None,
            "min": float(arr.min()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }
    return out


def _material_delta(before: dict[str, np.ndarray], after: dict[str, np.ndarray], arguments: dict[str, Any]) -> dict[str, Any]:
    delta: dict[str, Any] = {"requested": {k: v for k, v in arguments.items() if k in ("albedo", "roughness", "metallic")}}
    for key in sorted(set(before) | set(after)):
        a = before.get(key)
        b = after.get(key)
        if a is None or b is None:
            delta[key] = {"changed": True, "reason": "array created/removed"}
            continue
        a = np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)
        b = np.asarray(b, dtype=np.float64).reshape(b.shape[0], -1)
        if a.shape != b.shape:
            delta[key] = {"changed": True, "reason": "shape changed"}
            continue
        mask = np.any(np.abs(a - b) > 1e-9, axis=1)
        delta[key] = {
            "changed_count": int(mask.sum()),
            "mean_before": float(a[mask].mean()) if mask.any() else None,
            "mean_after": float(b[mask].mean()) if mask.any() else None,
        }
    return delta
