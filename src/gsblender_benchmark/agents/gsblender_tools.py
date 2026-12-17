"""GSBlender 工具适配层：把 GSBlender 的 ``TOOL_SPECS`` 接到 Benchmark 的工具会话上。

Benchmark 与 GSBlender 各有一套工具注册表，接入时要解决三件事：

1. **名称**：Benchmark 内置工具名（``describe_asset``、``render_view``）与 GSBlender 的
   工具名（``get_scene_info``、``render_rgb``、``diagnose_scene``）不同，阶段判定也
   认不出后者。本模块用 :data:`NAME_ALIASES` 把常用 GSBlender 工具对齐到内置名，
   其余工具保持原名并按 GSBlender ``TOOL_SPECS`` 的 ``group`` 登记默认阶段——
   Benchmark 不需要逐个认识工具名。
2. **参数**：GSBlender 的 ``TOOL_SPECS`` 只描述工具（id / layer / group / mutates），
   参数 schema 由 Python SDK 签名推出。本模块接受显式的 ``parameters``，也接受
   「工具名 -> 签名」映射或 SDK 对象，用 :func:`schema_from_signature` 生成 JSON schema；
   ``ArgumentAdapter`` 负责两套参数命名的换算。
3. **权限**：``mutates`` → ``mutating``，``reversible`` / ``destructive`` → 能否撤销，
   ``group`` → 默认阶段。被拒绝的调用同样计入 ``max_tool_calls``（会话层统一计数）。

用法::

    from gsblender.agent_interface.python_sdk import GSBlender, TOOL_SPECS
    from gsblender_benchmark.agents.gsblender_tools import GSBlenderToolSource

    sdk = GSBlender(workdir="runs")
    sdk.load_asset("kettle.ply")
    agent = PythonAgentAdapter(MyAgent(), tool_source=GSBlenderToolSource(TOOL_SPECS, sdk, timeout_s=120))

会话里每次调用都会成为 ``ToolCallRecord``，因此轮次、预算、只读拒绝对 GSBlender
工具与内置工具完全一致。GSBlender 返回的 dict 原样交给 Agent；若需要把渲染结果
并入观察预算，可传 ``observe_tools={"render_rgb", ...}``（默认 :data:`OBSERVE_TOOLS`）。

本模块**不依赖** GSBlender：``TOOL_SPECS`` 可以是 `pip install gsblender` 后的真实
注册表，也可以是 YAML/JSON 导出的快照；没有安装 GSBlender 也能跑测试与离线回放。
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Collection, Iterable, Mapping, MutableSequence, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from types import UnionType
from typing import Any, Union, get_args, get_origin

from ..core.session import ToolContext, ToolSpec, ToolError, tool_spec_from_mapping
from ..core.stages import normalize_stage
from ..core.tools import LEGACY_ALIASES

__all__ = [
    "NAME_ALIASES",
    "OBSERVE_TOOLS",
    "DESTRUCTIVE_TOOLS",
    "MUTATES_OVERRIDES",
    "GSBLENDER_DEFAULT_STAGE",
    "schema_from_signature",
    "ArgumentAdapter",
    "GSBlenderToolSource",
    "build_gsblender_tools",
    "dispatch_sdk",
]

#: GSBlender 工具名 → Benchmark 内置工具名。两套注册表的「同一件事」在这里对齐，
#: 对齐后 Agent 看到的内置名会按 Benchmark 的语义参与阶段判定与权限检查。
NAME_ALIASES: dict[str, str] = {
    "get_scene_info": "describe_asset",
    "get_object_info": "describe_asset",
    "get_gaussian_statistics": "get_stats",
    "get_gaussian_count": "get_stats",
    "get_selected_objects": "get_selection_info",
    "get_material": "get_material",
    "set_material": "set_material",
    "render_rgb": "render_view",
    "render_current_scene": "render_view",
    "select_by_region_id": "select_by_region_name",
    "set_position": "translate_gaussians",
    "set_rotation": "rotate_gaussians",
    "set_scale": "scale_gaussians",
    "delete_gaussians": "delete_gaussians",
    "duplicate_gaussians": "duplicate_gaussians",
    "restore_material_region": "restore_material",
    "create_checkpoint": "commit_edit",
    "undo_action": "rollback",
    "finish_task": "finish",
}

#: 会消耗一次观察的工具（渲染 / 读图）。可用 ``observe_tools`` 覆盖。
OBSERVE_TOOLS: tuple[str, ...] = (
    "render_rgb",
    "render_depth",
    "render_normal",
    "render_alpha",
    "render_albedo",
    "render_roughness",
    "render_metallic",
    "render_current_scene",
    "render_material_preview",
    "render_novel_view",
    "render_novel_lighting",
    "render_region_closeup",
    "render_rgb_deliverable",
)

#: GSBlender 目录里漏标 ``mutates`` 的写工具（已核对实现：它们会改写会话状态）。
#: GSBlender 升级后若补上 ``mutates``，以注册表为准。
MUTATES_OVERRIDES: frozenset[str] = frozenset(
    {
        # 恢复检查点会覆盖当前位置 / 删除位 / 材质（只留一份「被替换状态」供撤销）
        "restore_checkpoint",
        "restore_previous",
        "restore_version",
    }
)

#: 不可撤销的写工具：删除、重建，以及「恢复检查点」这类覆盖已发生编辑的操作。
#: 与 GSBlender ``gsblender.safety.safety.DESTRUCTIVE_TOOLS`` 对齐；这里独立维护，
#: 避免运行时依赖 GSBlender。
DESTRUCTIVE_TOOLS: frozenset[str] = frozenset(
    {
        "delete_gaussians",
        "delete_gaussians_scored",
        "delete_region",
        "repair_gaussians",
        "repair_scan_artifacts",
        "reconstruct_material",
        "reconstruct_region_material",
        "restore_checkpoint",
        "restore_version",
        "rollback_iteration",
        "stop_task",
    }
)

#: GSBlender ``group`` → 默认生产阶段。未列出的 group 留空，
#: 由任务登记或调用里的 ``stage`` 声明补齐（评测用 ``workflow_unmapped_tools`` 暴露缺口）。
GSBLENDER_DEFAULT_STAGE: dict[str, str] = {
    # 诊断
    "diagnose": "diagnose",
    "scene": "diagnose",
    "gaussian": "diagnose",
    "audit": "diagnose",
    "quality": "diagnose",
    "scan": "diagnose",
    "joint": "diagnose",
    "evaluate": "diagnose",
    "identity": "diagnose",
    "safety": "diagnose",
    "approval": "diagnose",
    "scope": "diagnose",
    "preview": "diagnose",
    # 观察 / 渲染
    "camera": "inspect",
    "views": "inspect",
    "render": "inspect",
    "irgs": "inspect",
    "relight": "inspect",
    "light": "inspect",
    "lighting": "inspect",
    "diff": "inspect",
    "verify": "inspect",
    # 结构 / 选区
    "select": "structure",
    "visual": "structure",
    "semantic": "structure",
    "region": "structure",
    "regions": "structure",
    "component": "structure",
    "graph": "structure",
    "grounding": "structure",
    # 几何
    "geometry": "geometry",
    "2dgs": "geometry",
    "animation": "geometry",
    # 材质
    "read": "material",
    "material": "material",
    "material_graph": "material",
    "reconstruct": "material",
    "procedural": "material",
    "bake": "material",
    "edit": "material",
    # 交付
    "deliver": "deliver",
    "export": "deliver",
    "import": "deliver",
    "version": "deliver",
    "convert": "deliver",
    "control": "deliver",
    "checkpoint": "deliver",
    "report": "diagnose",
    # 恢复
    "history": "recover",
    "repair": "recover",
}

#: 参数命名换算：Benchmark 名 → GSBlender 名（全局级；按工具覆盖见 ``ArgumentAdapter.per_tool``）。
_GLOBAL_ARGUMENT_ALIASES: dict[str, str] = {
    "names": "region_id",
    "fill": "albedo",
}


def schema_from_signature(fn: Callable[..., Any]) -> dict[str, Any]:
    """从 Python 函数签名生成 JSON schema（类型取自注解，``Optional`` 视为非必需）。

    与 GSBlender MCP 服务器用签名暴露工具的做法一致，但把 ``Optional[...]`` 处理成
    非必需参数，避免 Agent 被要求填所有字段。
    """
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return {"type": "object", "properties": {}}
    annotations = getattr(fn, "__annotations__", {}) or {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, parameter in signature.parameters.items():
        if param_name in ("self", "cls") or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = annotations.get(param_name, parameter.annotation)
        properties[param_name] = {"type": _json_type(annotation), "description": param_name}
        if parameter.default is inspect.Parameter.empty and not _is_optional(annotation):
            required.append(param_name)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _is_optional(annotation: Any) -> bool:
    if _strip_optional(annotation) is not annotation:
        return True
    text = str(annotation)
    return "Optional" in text or "None" in text or "| None" in text


def _strip_optional(annotation: Any) -> Any:
    """``Optional[X]`` / ``X | None`` → ``X``（对字符串注解做同样的语法处理）。"""
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        return args[0] if len(args) == 1 else annotation
    if isinstance(annotation, str):
        text = annotation.strip()
        while text.startswith("Optional[") and text.endswith("]"):
            text = text[len("Optional["):-1].strip()
        parts = [t.strip() for t in text.split("|") if t.strip() not in ("None", "NoneType")]
        return parts[0] if len(parts) == 1 else annotation
    return annotation


def _json_type(annotation: Any) -> str:
    annotation = _strip_optional(annotation)
    if annotation is bool:
        return "boolean"
    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    origin = get_origin(annotation)
    if annotation is dict or origin is dict:
        return "object"
    if origin is not None:
        # list[X] / set[X] / tuple[X, ...] / Sequence[X] / Iterable[X]
        if isinstance(origin, type) and issubclass(origin, (list, tuple, set, frozenset)) or origin in (
            Sequence,
            MutableSequence,
            Iterable,
            Collection,
            set,
            frozenset,
        ):
            return "array"
        if isinstance(origin, type) and issubclass(origin, (dict, Mapping)):
            return "object"
    if annotation in (list, tuple, set, frozenset):
        return "array"
    if isinstance(annotation, str):
        text = annotation
        for prefix in ("list[", "List[", "Sequence[", "tuple[", "Tuple[", "set[", "Iterable[", "Collection["):
            if text.startswith(prefix):
                return "array"
        if text.startswith(("dict", "Dict", "Mapping")):
            return "object"
        if text.startswith("bool"):
            return "boolean"
        if text.startswith("int"):
            return "integer"
        if text.startswith("float"):
            return "number"
        return "string"
    return "string"


@dataclass
class ArgumentAdapter:
    """两套注册表的参数换算：Benchmark 名 ↔ GSBlender 名。

    * ``rename``：全局 ``{benchmark_name: gsblender_name}``；
    * ``per_tool``：``{tool: {benchmark_name: gsblender_name}}``，优先级更高；
    * ``defaults``：按工具补默认参数（例如 ``object_id``）；
    * ``stage_argument``：是否保留调用里的 ``stage`` 声明交给 GSBlender（默认丢弃，
      只作为 Benchmark 的阶段标注——GSBlender 的工具签名里没有这个参数）。
    """

    rename: dict[str, str] = field(default_factory=dict)
    per_tool: dict[str, dict[str, str]] = field(default_factory=dict)
    defaults: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_argument: bool = False

    def to_provider(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        mapping = {**_GLOBAL_ARGUMENT_ALIASES, **self.rename, **self.per_tool.get(name, {})}
        out = dict(self.defaults.get(name, {}))
        for key, value in arguments.items():
            if key == "stage" and not self.stage_argument:
                continue  # Benchmark 的阶段标注，不是 GSBlender 参数
            out[mapping.get(key, key)] = value
        return out

    def from_provider(self, name: str, payload: Any) -> Any:
        """GSBlender 返回值原样交给 Agent；需要改写返回值时在子类覆盖。"""
        return payload

    def tool_specs(self, specs: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """给每个工具的 schema 补上可选的 ``stage`` 声明参数，让 Agent 能主动标注阶段。"""
        out: dict[str, dict[str, Any]] = {}
        for name, spec in specs.items():
            parameters = dict(spec.get("parameters") or {})
            properties = dict(parameters.get("properties") or {})
            if "stage" not in properties:
                properties["stage"] = {
                    "type": "string",
                    "description": "Optional production stage for Benchmark workflow scoring "
                    "(diagnose / inspect / structure / geometry / material / deliver).",
                }
                parameters["properties"] = properties
            out[name] = {**spec, "parameters": parameters}
        return out


@dataclass
class GSBlenderToolSource:
    """一个可通过 ``build_toolset`` 使用的工具源：GSBlender ``TOOL_SPECS`` → ``ToolSpec``。

    ``specs`` 是 GSBlender 的 ``TOOL_SPECS``（或同结构 dict）；``target`` 是
    实际执行工具的对象——GSBlender SDK 实例、``MCPToolServer``、或任何带同名方法的对象。
    ``parameters`` 提供参数 schema（``{tool: schema}`` 或 ``{tool: 函数签名}``）；
    缺省时从 ``target.<tool>`` 的签名推断，推断不出就用空 schema。
    """

    specs: Mapping[str, dict[str, Any]]
    target: Any = None
    parameters: Mapping[str, Any] | None = None
    adapter: ArgumentAdapter = field(default_factory=ArgumentAdapter)
    aliases: Mapping[str, str] = field(default_factory=lambda: dict(NAME_ALIASES))
    only: Iterable[str] | None = None
    groups: Iterable[str] | None = None
    observe_tools: Iterable[str] = field(default_factory=lambda: OBSERVE_TOOLS)
    timeout_s: float | None = None
    max_workers: int = 1
    stage_defaults: Mapping[str, str] = field(default_factory=lambda: dict(GSBLENDER_DEFAULT_STAGE))
    extra: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    contract: Any = None
    _executor: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.only is None and not isinstance(self.specs, Mapping):
            self.specs = dict(self.specs)  # 兼容 TOOL_SPECS 导出的列表

    # ---- 工具集 ---------------------------------------------------------
    def tool_specs(self) -> dict[str, ToolSpec]:
        only = set(self.only) if self.only is not None else None
        groups = set(self.groups) if self.groups is not None else None
        observed = set(self.observe_tools)
        out: dict[str, ToolSpec] = {}
        contract_tools: Mapping[str, dict[str, Any]] = {}
        if self.contract is not None:
            from .contract_source import load_contract

            contract_tools = load_contract(self.contract).tools
        for provider_name, raw in self.specs.items():
            entry = {**raw, **contract_tools.get(provider_name, {}), **self.extra.get(provider_name, {})}
            if only is not None and provider_name not in only:
                continue
            if groups is not None and entry.get("group") not in groups:
                continue
            name = self.benchmark_name(provider_name)
            flags = self.write_flags(provider_name, entry)
            merged = dict(entry)
            merged["mutates"] = flags["mutating"]
            merged.setdefault("reversible", flags["reversible"])
            merged.setdefault("destructive", not flags["reversible"])
            merged.setdefault("observed", provider_name in observed)
            merged.setdefault("stage", self.default_stage(provider_name, entry))
            merged.setdefault("category", entry.get("layer") or entry.get("group"))
            if self.parameters is not None:
                merged["parameters"] = self.parameters_for(provider_name)
            else:
                merged.setdefault("parameters", self._signature_schema(provider_name))
            out[name] = tool_spec_from_mapping(name, merged, self._handler(name, provider_name))
        return out

    def build_toolset(self, names: Iterable[str] | None = None) -> dict[str, ToolSpec]:
        """按名字取工具；返回的键是**实际可调用的工具名**（别名会解析成规范名）。

        ``allowed_tools`` 里写 GSBlender 原名（``render_rgb``）或 Benchmark 名都行，
        但会话只认返回的键，因此别名统一解析后再返回，避免 Agent 拿到一个
        名字不在工具集里的 spec。
        """
        specs = self.tool_specs()
        if names is None:
            return specs
        selected: dict[str, ToolSpec] = {}
        for requested in names:
            name = self.benchmark_name(requested) if requested in self.specs else requested
            if name in specs:
                selected[name] = specs[name]
            elif requested in LEGACY_ALIASES and LEGACY_ALIASES[requested] in specs:
                selected[LEGACY_ALIASES[requested]] = specs[LEGACY_ALIASES[requested]]
            else:
                raise KeyError(f"unknown tool '{requested}'")
        return selected

    def benchmark_name(self, provider_name: str) -> str:
        return self.aliases.get(provider_name, provider_name)

    def default_stage(self, provider_name: str, entry: Mapping[str, Any]) -> str | None:
        explicit = entry.get("stage") or entry.get("phase")
        if explicit:
            return normalize_stage(explicit) or str(explicit)
        if provider_name.endswith("_deliverable") or entry.get("group") == "deliver":
            return "deliver"
        return self.stage_defaults.get(str(entry.get("group") or ""))

    def _signature_schema(self, provider_name: str) -> dict[str, Any]:
        fn = getattr(self.target, provider_name, None) if self.target is not None else None
        return schema_from_signature(fn) if callable(fn) else {"type": "object", "properties": {}}

    def parameters_for(self, provider_name: str) -> dict[str, Any]:
        assert self.parameters is not None
        value = self.parameters.get(provider_name)
        if value is None:
            value = self.parameters.get(self.benchmark_name(provider_name))
        if isinstance(value, Mapping):
            return dict(value)
        if callable(value):
            return schema_from_signature(value)
        return self._signature_schema(provider_name)

    def write_flags(self, provider_name: str, entry: Mapping[str, Any]) -> dict[str, bool]:
        """写权限标注：``mutates`` / ``read_only`` → ``mutating``，``reversible`` / ``destructive`` → 能否撤销。"""
        mutating = bool(entry.get("mutates") or entry.get("mutating") or entry.get("writes"))
        if "read_only" in entry or "readonly" in entry:
            mutating = not bool(entry.get("read_only", entry.get("readonly")))
        if not mutating and (provider_name in MUTATES_OVERRIDES or self.benchmark_name(provider_name) in MUTATES_OVERRIDES):
            mutating = True
        reversible = entry.get("reversible")
        if reversible is None:
            reversible = entry.get("undoable")
        if reversible is None:
            destructive = entry.get("destructive")
            reversible = (not destructive) if destructive is not None else provider_name not in DESTRUCTIVE_TOOLS
        # 只读工具谈不上「撤销」，统一记为可逆，避免出现「只读但破坏性」的矛盾标注。
        return {"mutating": mutating, "reversible": bool(reversible) or not mutating}

    # ---- 执行 -----------------------------------------------------------
    def _handler(self, name: str, provider_name: str) -> Callable[[ToolContext, dict[str, Any]], Any]:
        def handler(ctx: ToolContext, args: dict[str, Any]) -> Any:
            arguments = self.adapter.to_provider(provider_name, args)
            self._ensure_target()
            method = getattr(self.target, provider_name, None)
            if callable(method):
                payload = self._invoke(provider_name, method, arguments)
            elif isinstance(self.target, Mapping) and callable(self.target.get(provider_name)):  # pragma: no cover - 防御
                payload = self._invoke(provider_name, self.target[provider_name], arguments)
            else:
                raise ToolError(f"tool '{provider_name}' is not executable on {type(self.target).__name__}")
            return self.adapter.from_provider(provider_name, payload)

        return handler

    def _ensure_target(self) -> None:
        if self.target is None:
            raise ToolError("GSBlender tool source has no target to execute tools on")

    def _invoke(self, provider_name: str, method: Callable[..., Any], arguments: dict[str, Any]) -> Any:
        if self.timeout_s is None:
            return dispatch_sdk(method, arguments)
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=max(1, int(self.max_workers)), thread_name_prefix="gsblender-tool")
        future = self._executor.submit(dispatch_sdk, method, arguments)
        try:
            return future.result(timeout=self.timeout_s)
        except TimeoutError as exc:
            raise ToolError(f"tool '{provider_name}' timed out after {self.timeout_s}s") from exc

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None


def dispatch_sdk(method: Callable[..., Any], arguments: Mapping[str, Any]) -> Any:
    """按 GSBlender 的函数签名把 dict 参数展开成调用。

    未知参数直接报 ``ToolError``（而不是 TypeError 冒到 Runner），Agent 能看到
    「参数名不对」并自行改正——和内置工具的参数错误行为一致。
    """
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return method(**dict(arguments))
    params = signature.parameters
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kwargs: dict[str, Any] = {}
    for key, value in arguments.items():
        if key in params or accepts_kwargs:
            kwargs[key] = value
        else:
            expected = ", ".join(p.name for p in positional if p.name != "self") or "(none)"
            raise ToolError(f"unexpected argument '{key}' (expected: {expected})")
    missing = [
        p.name
        for p in positional
        if p.name != "self" and p.default is inspect.Parameter.empty and p.name not in kwargs
    ]
    if missing:
        raise ToolError(f"missing argument(s): {', '.join(missing)}")
    try:
        return method(**kwargs)
    except ToolError:
        raise
    except Exception as exc:  # GSBlender 的异常统一转成工具失败，隔离到单次调用
        raise ToolError(f"{type(exc).__name__}: {exc}") from exc


def build_gsblender_tools(
    specs: Mapping[str, dict[str, Any]],
    target: Any = None,
    *,
    names: Iterable[str] | None = None,
    **options: Any,
) -> dict[str, ToolSpec]:
    """便捷入口：``build_gsblender_tools(TOOL_SPECS, sdk)`` 直接得到工具集。"""
    return GSBlenderToolSource(specs, target, **options).build_toolset(names)
