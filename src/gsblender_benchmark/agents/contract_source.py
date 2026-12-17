"""工具契约（``contract.json``）加载与 ToolSpec 构造。

GSBlender 的 ``TOOL_SPECS`` 只给工具名/分组/是否写，参数 schema 靠签名推断，
结果 list/dict/枚举参数成批猜错。本模块把「契约优先」落成代码：

* 有 ``parameters`` 就直接用，不再调用签名推断；
* ``effect`` 区分 ``read / asset / session / external``，只有 ``asset`` 才算资产编辑；
* ``preconditions`` / ``enums`` / ``approval`` / ``stage`` 随工具一起交给编排层；
* 契约文件带 ``contract_hash``，报告用它做可比性指纹。

契约格式见 ``docs/external_run_protocol.md``。没有契约时，调用方应保留签名推断
并显式标记 ``contract_source=signature_fallback``，不能把猜测当正式契约。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.session import ToolContext, ToolError, ToolSpec, tool_spec_from_mapping
from .gsblender_tools import dispatch_sdk

__all__ = [
    "CONTRACT_SCHEMA_VERSION",
    "ContractError",
    "Contract",
    "load_contract",
    "contract_stage_map",
    "contract_capabilities",
    "ContractToolSource",
]

CONTRACT_SCHEMA_VERSION = "gsblender-contract/v1"
_VALID_EFFECTS = frozenset({"read", "asset", "session", "external"})


class ContractError(ValueError):
    """契约格式非法或缺少必需字段。"""


def _stable_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Contract:
    """一份已加载并校验的工具契约。"""

    tools: dict[str, dict[str, Any]]
    contract_hash: str
    schema_version: str = CONTRACT_SCHEMA_VERSION
    capabilities: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str | None = None

    @property
    def stage_map(self) -> dict[str, str]:
        return contract_stage_map(self)

    def tool(self, name: str) -> dict[str, Any]:
        try:
            return self.tools[name]
        except KeyError as exc:
            raise ContractError(f"contract has no tool '{name}'") from exc


def _normalize_contract(raw: Mapping[str, Any], *, source: str | None = None) -> Contract:
    if not isinstance(raw, Mapping):
        raise ContractError("contract must be a JSON object")
    schema = str(raw.get("schema_version") or CONTRACT_SCHEMA_VERSION)
    if schema != CONTRACT_SCHEMA_VERSION:
        raise ContractError(f"unsupported contract schema_version: {schema!r}")
    tools_raw = raw.get("tools")
    if not isinstance(tools_raw, Mapping) or not tools_raw:
        raise ContractError("contract.tools must be a non-empty object")
    tools: dict[str, dict[str, Any]] = {}
    for name, entry in tools_raw.items():
        if not isinstance(entry, Mapping):
            raise ContractError(f"tool '{name}' contract entry must be an object")
        item = dict(entry)
        effect = str(item.get("effect") or ("asset" if item.get("mutates") else "read")).lower()
        if effect not in _VALID_EFFECTS:
            raise ContractError(f"tool '{name}' has invalid effect {effect!r}")
        params = item.get("parameters")
        if params is not None and not isinstance(params, Mapping):
            raise ContractError(f"tool '{name}'.parameters must be a JSON schema object")
        item["effect"] = effect
        item.setdefault("parameters", {"type": "object", "properties": {}})
        item.setdefault("preconditions", [])
        item.setdefault("approval", "none")
        item.setdefault("enums", {})
        tools[str(name)] = item
    caps_raw = raw.get("capabilities") or {}
    if not isinstance(caps_raw, Mapping):
        raise ContractError("contract.capabilities must be an object")
    capabilities = {
        str(name): [str(tool) for tool in tools_list]
        for name, tools_list in caps_raw.items()
        if isinstance(tools_list, (list, tuple))
    }
    known = {"schema_version", "contract_hash", "tools", "capabilities", "metadata"}
    metadata = {k: v for k, v in raw.items() if k not in known}
    if isinstance(raw.get("metadata"), Mapping):
        metadata.update(dict(raw["metadata"]))
    contract_hash = str(raw.get("contract_hash") or _stable_hash({"tools": tools, "capabilities": capabilities}))
    return Contract(
        tools=tools,
        contract_hash=contract_hash,
        schema_version=schema,
        capabilities=capabilities,
        metadata=metadata,
        source=source,
    )


def load_contract(source: str | Path | Mapping[str, Any] | Contract) -> Contract:
    """从路径/对象加载契约；已加载的 :class:`Contract` 原样返回。"""
    if isinstance(source, Contract):
        return source
    if isinstance(source, Mapping):
        return _normalize_contract(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"contract not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ContractError(f"contract is not valid JSON: {path}: {exc}") from exc
    return _normalize_contract(raw, source=str(path))


def contract_stage_map(contract: Contract | Mapping[str, Any]) -> dict[str, str]:
    if not isinstance(contract, Contract):
        contract = load_contract(contract)
    return {
        name: str(entry["stage"])
        for name, entry in contract.tools.items()
        if isinstance(entry, Mapping) and entry.get("stage")
    }


def contract_capabilities(contract: Contract | Mapping[str, Any]) -> dict[str, list[str]]:
    if not isinstance(contract, Contract):
        contract = load_contract(contract)
    return {name: list(tools) for name, tools in contract.capabilities.items()}


@dataclass
class ContractToolSource:
    """把契约转成可运行的 ``ToolSpec`` 集合。

    ``target`` 为空时只提供元数据（参数/schema/effect），handler 调用会明确报错；
    这允许在没有 GSBlender 安装的 CI 里校验契约。
    """

    contract: Contract
    target: Any = None
    only: Iterable[str] | None = None
    append_stage_argument: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.contract, Contract):
            self.contract = load_contract(self.contract)

    def tool_specs(self) -> dict[str, ToolSpec]:
        only = set(self.only) if self.only is not None else None
        out: dict[str, ToolSpec] = {}
        for name, entry in self.contract.tools.items():
            if only is not None and name not in only:
                continue
            merged = dict(entry)
            merged["contract_source"] = "contract"
            merged.setdefault("mutates", entry.get("effect") in {"asset", "session"})
            parameters = dict(entry.get("parameters") or {})
            if self.append_stage_argument:
                properties = dict(parameters.get("properties") or {})
                properties.setdefault("stage", {"type": "string", "description": "optional production stage"})
                parameters["properties"] = properties
            merged["parameters"] = parameters
            out[name] = tool_spec_from_mapping(name, merged, self._handler(name))
        return out

    def build_toolset(self, names: Iterable[str] | None = None) -> dict[str, ToolSpec]:
        specs = self.tool_specs()
        if names is None:
            return specs
        selected: dict[str, ToolSpec] = {}
        for name in names:
            if name in specs:
                selected[name] = specs[name]
            else:
                raise KeyError(f"unknown tool '{name}' in contract")
        return selected

    def _handler(self, name: str) -> Callable[[ToolContext, dict[str, Any]], Any]:
        def handler(ctx: ToolContext, args: dict[str, Any]) -> Any:
            if self.target is None:
                raise ToolError(f"contract tool '{name}' has no execution target")
            method = getattr(self.target, name, None)
            if not callable(method):
                raise ToolError(f"target {type(self.target).__name__} has no method '{name}'")
            arguments = {k: v for k, v in args.items() if k != "stage"}
            return dispatch_sdk(method, arguments)

        return handler

    @property
    def stage_map(self) -> dict[str, str]:
        return self.contract.stage_map

    @property
    def contract_hash(self) -> str:
        return self.contract.contract_hash

    @property
    def capabilities(self) -> dict[str, list[str]]:
        return {name: list(tools) for name, tools in self.contract.capabilities.items()}
