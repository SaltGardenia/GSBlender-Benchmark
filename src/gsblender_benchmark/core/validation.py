"""JSON Schema 与任务加载校验。

两层校验：
1. 若安装了 ``jsonschema``，用 ``schemas/task.schema.json`` 做完整的 draft 2020-12 校验；
   未安装时退化为内置的轻量结构校验（字段类型、枚举、必填）。
2. 无论哪种方式，都执行 :class:`TaskValidator` 的语义检查，其中最重要的是
   **GT 泄漏检查**：``input`` 中一旦出现 GT 语义的键，加载直接失败。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from .deliverables import load_deliverable_registry
from .task import (
    LATENT_GT_KEYS,
    TASK_ID_RE,
    TOOLSET_PROFILES,
    BenchmarkTask,
    Category,
    Difficulty,
    EvaluationMode,
    Representation,
    Variant,
)

__all__ = [
    "ValidationError",
    "ValidationResult",
    "load_task_schema",
    "TaskValidator",
    "load_task",
    "load_tasks",
    "iter_task_files",
    "DEFAULT_SCHEMA_PATH",
]

DEFAULT_SCHEMA_PATH = "schemas/task.schema.json"
REQUIRED_FIELDS = ("task_id", "category", "asset_id", "representation", "input", "evaluation")


class ValidationError(ValueError):
    """任务文件不符合 Schema 或违反语义约束。"""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = list(errors)
        self.source = source
        prefix = f"{source}: " if source else ""
        super().__init__(prefix + "; ".join(self.errors))


@dataclass
class ValidationResult:
    task_id: str | None
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_task_schema(path: str | Path | None = None) -> dict[str, Any]:
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    try:
        ref = resources.files("gsblender_benchmark").joinpath(DEFAULT_SCHEMA_PATH)
        with ref.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, ModuleNotFoundError):
        schema_path = Path(__file__).resolve().parents[1] / "schemas" / "task.schema.json"
        with open(schema_path, encoding="utf-8") as fh:
            return json.load(fh)


def _walk_keys(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.append((path, str(key)))
            out.extend(_walk_keys(value, path))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            out.extend(_walk_keys(value, f"{prefix}[{idx}]"))
    return out


def _maps_to_current_value(field: str, value: Any) -> bool:
    try:
        if field == "category":
            Category(value)
        elif field == "difficulty":
            Difficulty(value)
        else:
            Variant(value)
    except ValueError:
        return False
    return True


class TaskValidator:
    """任务校验器。

    Parameters
    ----------
    use_jsonschema:
        ``None`` 表示自动检测；``False`` 强制只用内置轻量校验（便于测试两条路径一致）。
    """

    def __init__(self, schema: dict[str, Any] | None = None, *, use_jsonschema: bool | None = None) -> None:
        self.schema = schema or load_task_schema()
        if use_jsonschema is None:
            try:
                import jsonschema  # noqa: F401

                use_jsonschema = True
            except ImportError:
                use_jsonschema = False
        self.use_jsonschema = use_jsonschema

    # ---- 结构校验 -------------------------------------------------------
    def _validate_schema(self, data: dict[str, Any]) -> list[str]:
        if self.use_jsonschema:
            from jsonschema import validators

            validator_cls = validators.validator_for(self.schema)
            validator = validator_cls(self.schema)
            errors = []
            for err in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path)):
                location = "/".join(str(p) for p in err.absolute_path) or "<root>"
                if err.validator == "enum" and location in ("category", "difficulty", "variant"):
                    # 旧值到新值的映射由各枚举类负责（见 core/task.py）；仅放行确实可以映射的值。
                    if _maps_to_current_value(location, err.instance):
                        continue
                errors.append(f"{location}: {err.message}")
            return errors
        return self._validate_schema_builtin(data)

    def _validate_schema_builtin(self, data: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        for name in REQUIRED_FIELDS:
            if name not in data:
                errors.append(f"missing required field '{name}'")
        if errors:
            return errors
        task_id = data["task_id"]
        if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
            errors.append(f"task_id '{task_id}' must match {TASK_ID_RE.pattern}")
        if data["category"] not in {c.value for c in Category}:
            errors.append(f"category '{data['category']}' not in {[c.value for c in Category]}")
        if data["representation"] not in {r.value for r in Representation}:
            errors.append(f"representation '{data['representation']}' not in {[r.value for r in Representation]}")
        if not isinstance(data["asset_id"], str) or not data["asset_id"]:
            errors.append("asset_id must be a non-empty string")
        if "difficulty" in data and data["difficulty"] not in {d.value for d in Difficulty}:
            errors.append(f"difficulty '{data['difficulty']}' not in {[d.value for d in Difficulty]}")
        if "evaluation_mode" in data and data["evaluation_mode"] not in {m.value for m in EvaluationMode}:
            errors.append(f"evaluation_mode '{data['evaluation_mode']}' not in {[m.value for m in EvaluationMode]}")
        if "variant" in data and data["variant"] not in {v.value for v in Variant}:
            errors.append(f"variant '{data['variant']}' not in {[v.value for v in Variant]}")
        inp = data["input"]
        if not isinstance(inp, dict):
            errors.append("input must be an object")
        elif not isinstance(inp.get("instruction"), str) or not inp["instruction"].strip():
            errors.append("input.instruction must be a non-empty string")
        ev = data["evaluation"]
        if not isinstance(ev, dict):
            errors.append("evaluation must be an object")
        elif not isinstance(ev.get("evaluator"), str) or not ev["evaluator"]:
            errors.append("evaluation.evaluator must be a non-empty string")
        weight = data.get("weight", 1.0)
        if not isinstance(weight, (int, float)) or weight < 0:
            errors.append("weight must be a number >= 0")
        if not isinstance(data.get("seed", 0), int):
            errors.append("seed must be an integer")
        return errors

    # ---- 语义校验 -------------------------------------------------------
    def check_ground_truth_isolation(self, data: dict[str, Any]) -> list[str]:
        """GT 泄漏检查。

        ``input`` 中键名等于 GT 语义名（``albedo``/``metallic``/``answer``…）一律拒绝。
        例外只有一种：任务显式传给 Agent 的 **目标值**，因为编辑类任务必须告诉
        Agent「要改成什么」，否则任务不可完成。这类值放在 ``input.expected_material``
        或 ``constraints.expected_material`` 之下，不会告诉 Agent 当前/正确的
        材质标签，因此不是数据泄漏。报告里会把这一例外标出来。
        """
        errors: list[str] = []
        allow = ("expected_material.", "target_material.")
        for path, key in _walk_keys(data.get("input") or {}):
            if key.lower() not in LATENT_GT_KEYS:
                continue
            if any(path.startswith(prefix) or f".{prefix}" in path for prefix in allow):
                continue
            errors.append(f"ground-truth leakage: input.{path} looks like GT data ('{key}')")
        for name in ("expected_output",):
            for path, key in _walk_keys(data.get(name) or {}):
                if key.lower() in LATENT_GT_KEYS:
                    errors.append(f"ground-truth leakage: {name}.{path} looks like GT data ('{key}')")
        return errors

    def validate(self, data: dict[str, Any], source: str | None = None, *, task_id_hint: str | None = None) -> ValidationResult:
        errors = self._validate_schema(data)
        if not errors:
            errors.extend(self.check_ground_truth_isolation(data))
        warnings: list[str] = []
        if not errors:
            if not data.get("ground_truth"):
                warnings.append("task has no ground_truth; evaluators relying on GT will be skipped")
            constraints = data.get("constraints") or {}
            if constraints.get("read_only", False) and not constraints.get("allowed_tools"):
                warnings.append("read_only task without allowed_tools list")
            profile = constraints.get("toolset_profile")
            if profile is not None and profile not in TOOLSET_PROFILES:
                errors.append(f"constraints.toolset_profile '{profile}' not in {sorted(TOOLSET_PROFILES)}")
            budget_policy = constraints.get("budget_policy", "official")
            if budget_policy not in {"official", "integration"}:
                errors.append(f"constraints.budget_policy '{budget_policy}' must be official or integration")
            registry = load_deliverable_registry()
            known_deliverables = set((registry.get("deliverables") or {}).keys())
            if known_deliverables:
                for item in data.get("input", {}).get("deliverables") or []:
                    name = item if isinstance(item, str) else (item.get("name") if isinstance(item, dict) else None)
                    if name and str(name) not in known_deliverables:
                        errors.append(f"unknown deliverable '{name}' (not in benchmark/deliverables/registry.json)")
            evaluation_options = (data.get("evaluation") or {}).get("options") or {}
            evidence = evaluation_options.get("evidence")
            if evidence is not None and not isinstance(evidence, dict):
                errors.append("evaluation.options.evidence must be an object")
            elif isinstance(evidence, dict):
                mode = evidence.get("mode")
                if mode is not None and mode not in {"asset_edit", "deliverables", "trace", "hybrid"}:
                    errors.append(f"evaluation.options.evidence.mode '{mode}' is not supported")
                if evidence.get("require_target_coverage") and not (
                    constraints.get("target_regions") or constraints.get("target_assets") or data.get("ground_truth", {}).get("target_assets")
                ):
                    warnings.append("evidence.require_target_coverage is on but task has no target_regions/target_assets")
            # 生产任务必须是复合任务：K 次工具调用之内无法完成（开发清单 §一 核心思路）。
            min_calls = (data.get("ground_truth") or {}).get("min_tool_calls")
            if isinstance(min_calls, int) and min_calls < 2:
                errors.append("ground_truth.min_tool_calls must be >= 2: production tasks are composite by definition")
            evaluation = data.get("evaluation") or {}
            if evaluation.get("primary_metric") == "score":
                warnings.append("evaluation.primary_metric defaults to 'score'; set an explicit metric name")
            if not data.get("spec_id"):
                warnings.append("task has no spec_id (P01–P16 / G01–G05); it will not appear in the task matrix")
        return ValidationResult(
            task_id=data.get("task_id") or task_id_hint,
            valid=not errors,
            errors=errors,
            warnings=warnings,
        )


def load_task(
    path: str | Path,
    *,
    validator: TaskValidator | None = None,
    defaults: dict[str, Any] | None = None,
) -> BenchmarkTask:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValidationError(["task file must contain a JSON object"], str(path))
    validator = validator or TaskValidator()
    result = validator.validate(data, source=str(path))
    if not result.valid:
        raise ValidationError(result.errors, str(path))
    task = BenchmarkTask.from_dict(data, source_path=str(path), defaults=defaults)
    task.metadata_warnings = list(result.warnings)  # type: ignore[attr-defined]
    return task


def iter_task_files(root: str | Path, pattern: str = "*.json") -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob(pattern) if p.is_file())


def load_tasks(
    paths: str | Path | list[str | Path],
    *,
    validator: TaskValidator | None = None,
    defaults: dict[str, Any] | None = None,
    strict: bool = True,
) -> tuple[list[BenchmarkTask], list[ValidationError]]:
    """加载一批任务。``strict=False`` 时收集错误并跳过非法任务。"""
    if isinstance(paths, (str, Path)):
        paths = iter_task_files(paths)
    validator = validator or TaskValidator()
    tasks: list[BenchmarkTask] = []
    failures: list[ValidationError] = []
    seen: dict[str, str] = {}
    for path in paths:
        try:
            task = load_task(path, validator=validator, defaults=defaults)
        except ValidationError as exc:
            if strict:
                raise
            failures.append(exc)
            continue
        if task.task_id in seen:
            exc = ValidationError([f"duplicate task_id '{task.task_id}' (also in {seen[task.task_id]})"], str(path))
            if strict:
                raise exc
            failures.append(exc)
            continue
        seen[task.task_id] = str(path)
        tasks.append(task)
    return tasks, failures
