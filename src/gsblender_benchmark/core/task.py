"""Benchmark 任务、资产、约束与 GT 的统一数据结构。

设计要点
--------
1. **一个资产可以对应多个任务**：任务通过 ``asset_id`` 引用 :mod:`assets` 中的资产记录，
   而不是各自内联一份资产路径。
2. **GT 与 Agent 输入物理隔离**：``ground_truth`` 只在 :class:`Task` 内部可达，
   外部拿到的是 :class:`AgentTaskView`（只有输入与约束），
   工具层拿到的资产句柄也屏蔽了 ``*_gt`` 数据集（见 :mod:`assets`）。
3. **难度、权重、版本**：任务带 ``difficulty``/``weight``，Benchmark 带版本号，
   保证不同数据集版本的分数不会混排。
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..utils import dumps_json

__all__ = [
    "EvaluationMode",
    "Representation",
    "Difficulty",
    "Category",
    "TaskInput",
    "Constraints",
    "EvaluationSpec",
    "BenchmarkTask",
    "AgentTaskView",
    "LATENT_GT_KEYS",
    "TASK_ID_RE",
    "Variant",
    "PRODUCTION_DIMENSIONS",
    "DEFAULT_TOOLSET_PROFILE",
    "TOOLSET_PROFILES",
    "effective_budget",
]

TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{2,127}$")

#: 这些输入键看起来像 GT 标签，绝不允许出现在 Agent 可见输入里。
#: 数据泄漏检查在加载任务时强制执行（见 ``core/validation.py``）。
LATENT_GT_KEYS = frozenset(
    {
        "ground_truth",
        "gt",
        "groundtruth",
        "material_gt",
        "albedo",
        "metallic",
        "roughness",
        "material_label",
        "object_id",
        "object_ids",
        "component_id",
        "component_ids",
        "region_id",
        "region_ids",
        "visibility_gt",
        "normal_gt",
        "depth_gt",
        "answer",
        "label",
        "solution",
    }
)


class EvaluationMode(str, Enum):
    """Model Evaluation 与 Agent Evaluation 必须分开计分，不混入同一个排行榜。"""

    MODEL = "model"
    AGENT = "agent"


class Representation(str, Enum):
    GS3D = "3DGS"
    GS2D = "2DGS"


class Difficulty(str, Enum):
    """生产级难度：``A`` = Advanced，``S`` = Specialist（旗舰级，需要多模块联合推理）。

    旧版 ``easy``/``medium``/``hard`` 仍然接受并映射到 ``A``/``A``/``S``，
    保证第三方任务文件不会因为升级直接加载失败。
    """

    ADVANCED = "A"
    SPECIALIST = "S"

    @classmethod
    def _missing_(cls, value: Any) -> Difficulty | None:
        legacy = {"easy": cls.ADVANCED, "medium": cls.ADVANCED, "hard": cls.SPECIALIST}
        return legacy.get(str(value).lower())


class Category(str, Enum):
    """生产任务的六大类别 + Grand Challenge。

    任务矩阵（GSBlender Production Benchmark）::

        structured      P01 组件分解 / P02 可编辑性改造 / P03 装配关系与爆炸图
        repair          P04 扫描缺陷修复 / P05 多视角完整性修复
        optimization    P06 Gaussian 轻量化
        material        P07 多材料 PBR 重建 / P08 区域材料替换 / P09 反射异常修复 / P10 跨资产材料统一
        scene           P11 电商场景制作 / P12 多环境适配
        engineering     P13 多平台交付 / P16 多版本资产管理
        creation        P14 产品动画 / P15 参考设计图外观改造
        grand_challenge G01–G05 长流程复合任务
    """

    STRUCTURED = "structured"
    REPAIR = "repair"
    OPTIMIZATION = "optimization"
    MATERIAL = "material"
    SCENE = "scene"
    ENGINEERING = "engineering"
    CREATION = "creation"
    GRAND_CHALLENGE = "grand_challenge"

    @property
    def package(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: Any) -> Category | None:
        """旧版四类映射到生产类别，便于旧任务文件继续加载。"""
        legacy = {
            "understanding": cls.STRUCTURED,
            "editing": cls.MATERIAL,
            "reconstruction": cls.MATERIAL,
            "autonomous": cls.GRAND_CHALLENGE,
        }
        return legacy.get(str(value).lower())


class Variant(str, Enum):
    """隐藏故障变体（开发清单 §十一）：同一任务在多种不确定性下重复评测。"""

    CLEAN = "clean"
    NOISY = "noisy"
    INCOMPLETE = "incomplete"
    AMBIGUOUS = "ambiguous"
    CORRUPTED = "corrupted"
    ADVERSARIAL = "adversarial"

    @classmethod
    def _missing_(cls, value: Any) -> Variant | None:
        return cls.CLEAN if value is None else None


#: 五维验收 + 两个贯穿所有任务的维度（开发清单 §八）。
PRODUCTION_DIMENSIONS = (
    "structural_quality",
    "visual_quality",
    "physical_quality",
    "editability",
    "production_quality",
    "modification_scope_accuracy",
    "recovery_reproducibility",
)


def _coerce_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _coerce_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coerce_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    # Path / np 标量等交给 dumps_json 的 default 处理后再读回
    import json

    return json.loads(dumps_json(value, indent=None))


@dataclass
class TaskInput:
    """Agent 可见的输入：自然语言指令、参考图像、相机、光照与交付物清单。

    这里是唯一会被传给 Agent 的数据来源，因此严禁放入任何 GT 字段。
    ``deliverables`` 只描述「要交什么」，不包含任何正确数值。

    ``stages`` 是该任务对生产阶段词表的登记，例如
    ``[{"tool": "diagnose_scene", "stage": "diagnose"}, {"tool": "render_rgb", "stage": "inspect"}]``
    （也接受 ``{"diagnose_scene": "diagnose"}`` 与 ``{"diagnose": ["diagnose_scene"]}``）。
    它只影响 Grand Challenge 的 workflow order 判定，不泄漏任何 GT。
    """

    instruction: str
    images: list[str] = field(default_factory=list)
    camera: dict[str, Any] = field(default_factory=dict)
    lighting: dict[str, Any] = field(default_factory=dict)
    deliverables: list[Any] = field(default_factory=list)
    stages: Any = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"instruction": self.instruction}
        if self.images:
            out["images"] = list(self.images)
        if self.camera:
            out["camera"] = copy.deepcopy(self.camera)
        if self.lighting:
            out["lighting"] = copy.deepcopy(self.lighting)
        if self.deliverables:
            out["deliverables"] = copy.deepcopy(self.deliverables)
        # 阶段登记只是评分口径，不是 Agent 的输入：不放进 agent_view。
        out.update(copy.deepcopy(self.extra))
        return _coerce_jsonable(out)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskInput:
        data = dict(data or {})
        unknown = dict(data)
        instruction = unknown.pop("instruction", "")
        images = unknown.pop("images", []) or []
        camera = unknown.pop("camera", {}) or {}
        lighting = unknown.pop("lighting", {}) or {}
        deliverables = unknown.pop("deliverables", []) or []
        stages = unknown.pop("stages", []) or []
        return cls(
            instruction=instruction,
            images=list(images),
            camera=dict(camera),
            lighting=dict(lighting),
            deliverables=list(deliverables),
            stages=stages,
            extra=unknown,
        )


@dataclass
class Constraints:
    """允许的操作与限制条件，同时被 Agent（作为允许清单）和 Evaluator（作为判定依据）使用。

    * ``allowed_tools``：Agent 可以调用的工具名；``None`` 表示不限制。
    * ``forbidden_tools``：显式禁止的工具。
    * ``non_target_regions``：不得修改的 GT 区域 ID（Evaluator 用来算 UMR）。
    * ``read_only``：只读任务（Understanding 类），任何写操作都应被工具层拒绝。
    * ``max_tool_calls``/``time_limit_s``/``max_cost``：预算限制。
    * ``tolerances``：数值容差，如 ``{"material": 1e-3}``，用于判定「发生了什么变化」。
    """

    allowed_tools: list[str] | None = None
    forbidden_tools: list[str] = field(default_factory=list)
    non_target_regions: list[str] = field(default_factory=list)
    target_regions: list[str] = field(default_factory=list)
    read_only: bool = False
    max_tool_calls: int | None = None
    time_limit_s: float | None = None
    max_cost: float | None = None
    numeric_tolerance: float = 1e-6
    #: 任务面向的工具集档位：benchmark-24 / gsblender-311 / custom。
    toolset_profile: str | None = None
    #: official = 官方榜单；integration = 外部工具集联调（不参与官方排名）。
    budget_policy: str = "official"
    #: 语义能力（decompose/material_edit/render/deliver），不绑定具体工具名。
    required_capabilities: list[str] = field(default_factory=list)
    #: 多资产任务公开的 asset_id 列表；逐资产 GT 放在 ground_truth.target_assets。
    target_assets: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def tool_allowed(self, tool: str) -> bool:
        if tool in self.forbidden_tools:
            return False
        if self.allowed_tools is None:
            return True
        return tool in self.allowed_tools

    def to_dict(self) -> dict[str, Any]:
        out = {
            "allowed_tools": None if self.allowed_tools is None else list(self.allowed_tools),
            "forbidden_tools": list(self.forbidden_tools),
            "non_target_regions": list(self.non_target_regions),
            "target_regions": list(self.target_regions),
            "read_only": self.read_only,
            "max_tool_calls": self.max_tool_calls,
            "time_limit_s": self.time_limit_s,
            "max_cost": self.max_cost,
            "numeric_tolerance": self.numeric_tolerance,
            "toolset_profile": self.toolset_profile,
            "budget_policy": self.budget_policy,
            "required_capabilities": list(self.required_capabilities),
            "target_assets": list(self.target_assets),
        }
        out.update(copy.deepcopy(self.extra))
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Constraints:
        data = dict(data or {})
        known = {
            "allowed_tools",
            "forbidden_tools",
            "non_target_regions",
            "target_regions",
            "read_only",
            "max_tool_calls",
            "time_limit_s",
            "max_cost",
            "numeric_tolerance",
            "toolset_profile",
            "budget_policy",
            "required_capabilities",
            "target_assets",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            allowed_tools=data.get("allowed_tools"),
            forbidden_tools=list(data.get("forbidden_tools") or []),
            non_target_regions=list(data.get("non_target_regions") or []),
            target_regions=list(data.get("target_regions") or []),
            read_only=bool(data.get("read_only", False)),
            max_tool_calls=data.get("max_tool_calls"),
            time_limit_s=data.get("time_limit_s"),
            max_cost=data.get("max_cost"),
            numeric_tolerance=float(data.get("numeric_tolerance", 1e-6)),
            toolset_profile=data.get("toolset_profile"),
            budget_policy=str(data.get("budget_policy") or "official"),
            required_capabilities=list(data.get("required_capabilities") or []),
            target_assets=list(data.get("target_assets") or []),
            extra=extra,
        )


#: 默认工具集档位（官方任务按 24 工具代理的预算设计）。
DEFAULT_TOOLSET_PROFILE = "benchmark-24"

#: 档位策略：declared 预算为 0 时使用 floor；否则取 max(floor, multiplier × declared)。
TOOLSET_PROFILES: dict[str, dict[str, float]] = {
    "benchmark-24": {"call_floor": 0, "call_multiplier": 1.0, "time_floor": 0.0, "time_multiplier": 1.0},
    "gsblender-311": {"call_floor": 120, "call_multiplier": 2.5, "time_floor": 900.0, "time_multiplier": 3.0},
    "custom": {"call_floor": 0, "call_multiplier": 1.0, "time_floor": 0.0, "time_multiplier": 1.0},
}


def effective_budget(task: BenchmarkTask, profile: str | None = None) -> dict[str, Any]:
    """按工具集档位返回生效预算，并保留原始预算用于报告。

    ``gsblender-311`` 是集成档位：120 次调用 / 900 s 起，再按任务声明预算放大。
    它不参与官方榜单；同一任务在不同 profile 下的分数不能横向比较。
    """
    constraints = task.constraints
    name = str(profile or constraints.toolset_profile or DEFAULT_TOOLSET_PROFILE)
    policy = TOOLSET_PROFILES.get(name, TOOLSET_PROFILES["custom"])
    declared_calls = constraints.max_tool_calls
    declared_time = constraints.time_limit_s
    if name == "gsblender-311":
        calls = int(max(policy["call_floor"], math.ceil((declared_calls or 0) * policy["call_multiplier"])))
        time_s = float(max(policy["time_floor"], (declared_time or 0.0) * policy["time_multiplier"]))
    else:
        calls = declared_calls
        time_s = declared_time
    return {
        "profile": name,
        "budget_policy": constraints.budget_policy,
        "declared_tool_calls": declared_calls,
        "declared_time_limit_s": declared_time,
        "effective_tool_calls": calls,
        "effective_time_limit_s": time_s,
        "official": constraints.budget_policy == "official" and name == DEFAULT_TOOLSET_PROFILE,
    }


@dataclass
class EvaluationSpec:
    """评测配置：由 Evaluator 消费，定义主指标与通过阈值。

    * ``evaluator``：评测器类型名，如 ``gaussian_selection``、``material_reconstruction``。
    * ``primary_metric``：主指标名，用于 Task Completion Rate 与综合评分。
    * ``metric_weights``：多指标聚合时的权重（用于类别分数）。
    * ``pass_threshold``：主指标超过该值即视为任务完成。
    * ``options``：评测器特有参数（容差、图像指标、LPIPS 网络等）。
    """

    evaluator: str
    primary_metric: str = "score"
    metric_weights: dict[str, float] = field(default_factory=dict)
    pass_threshold: float = 0.5
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator": self.evaluator,
            "primary_metric": self.primary_metric,
            "metric_weights": dict(self.metric_weights),
            "pass_threshold": self.pass_threshold,
            "options": copy.deepcopy(self.options),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationSpec:
        return cls(
            evaluator=data["evaluator"],
            primary_metric=data.get("primary_metric", "score"),
            metric_weights={k: float(v) for k, v in (data.get("metric_weights") or {}).items()},
            pass_threshold=float(data.get("pass_threshold", 0.5)),
            options=dict(data.get("options") or {}),
        )


@dataclass
class BenchmarkTask:
    """单个 Benchmark 任务。

    字段与开发清单 §1.2 的 ``BenchmarkTask`` 表一一对应，额外增加了
    ``difficulty``/``weight``/``version``/``tags`` 等索引与计分所需属性。
    """

    task_id: str
    category: Category
    asset_id: str
    representation: Representation
    input: TaskInput
    evaluation: EvaluationSpec
    ground_truth: dict[str, Any] = field(default_factory=dict)
    constraints: Constraints = field(default_factory=Constraints)
    expected_output: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    difficulty: Difficulty = Difficulty.ADVANCED
    weight: float = 1.0
    version: str = "1.0.0"
    evaluation_mode: EvaluationMode = EvaluationMode.AGENT
    tags: list[str] = field(default_factory=list)
    #: 故障变体：clean / noisy / incomplete / ambiguous / corrupted / adversarial
    variant: Variant = Variant.CLEAN
    #: 任务矩阵编号（P01–P16 / G01–G05），同一编号的多个实例共享指令与交付物
    spec_id: str | None = None
    source_path: str | None = None
    #: YAML/JSON 中的扩展字段（原样保留，便于第三方扩展任务格式）
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- 派生属性 -------------------------------------------------------
    @property
    def has_ground_truth(self) -> bool:
        return bool(self.ground_truth)

    @property
    def gt_keys(self) -> list[str]:
        return sorted(self.ground_truth)

    @property
    def fingerprint(self) -> str:
        """任务内容指纹：用于断点续跑判断任务是否被改过。"""
        payload = self.to_dict(include_ground_truth=True)
        payload.pop("source_path", None)
        return hashlib.sha256(dumps_json(payload, indent=None).encode("utf-8")).hexdigest()

    def agent_view(self) -> AgentTaskView:
        """返回剥离了 GT 的只读视图，这是唯一可以交给 Agent 的形态。"""
        return AgentTaskView(
            task_id=self.task_id,
            category=self.category.value,
            asset_id=self.asset_id,
            representation=self.representation.value,
            instruction=self.input.instruction,
            observation=self.input.to_dict(),
            constraints=self.constraints.to_dict(),
            expected_output=self.expected_output,
            seed=self.seed,
            difficulty=self.difficulty.value,
            evaluation_mode=self.evaluation_mode.value,
            variant=self.variant.value,
            spec_id=self.spec_id,
            stages=copy.deepcopy(self.input.stages),
        )

    def non_target_view(self) -> dict[str, Any]:
        """可以在评测报告里公开的「非目标」信息（不含数值 GT）。"""
        return {
            "non_target_regions": list(self.constraints.non_target_regions),
            "target_regions": list(self.constraints.target_regions),
        }

    # ---- 序列化 ---------------------------------------------------------
    def to_dict(self, include_ground_truth: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "category": self.category.value,
            "asset_id": self.asset_id,
            "representation": self.representation.value,
            "difficulty": self.difficulty.value,
            "variant": self.variant.value,
            "spec_id": self.spec_id,
            "weight": self.weight,
            "version": self.version,
            "evaluation_mode": self.evaluation_mode.value,
            "seed": self.seed,
            "tags": list(self.tags),
            "input": self.input.to_dict(),
            "constraints": self.constraints.to_dict(),
            "expected_output": copy.deepcopy(self.expected_output),
            "evaluation": self.evaluation.to_dict(),
        }
        if self.input.stages:
            # 阶段登记写回 input，数据集校验与回放都能看到评分口径。
            out["input"]["stages"] = copy.deepcopy(self.input.stages)
        if include_ground_truth:
            out["ground_truth"] = copy.deepcopy(self.ground_truth)
        for key, value in self.extra.items():
            out.setdefault(key, copy.deepcopy(value))
        return out

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        source_path: str | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> BenchmarkTask:
        defaults = defaults or {}
        merged = dict(defaults)
        merged.update(data)
        known = {
            "task_id", "category", "asset_id", "representation", "input", "evaluation", "ground_truth",
            "constraints", "expected_output", "seed", "difficulty", "weight", "version", "evaluation_mode",
            "tags", "variant", "spec_id", "$schema",
        }
        return cls(
            task_id=str(merged["task_id"]),
            category=Category(merged["category"]),
            asset_id=str(merged["asset_id"]),
            representation=Representation(merged.get("representation", "3DGS")),
            input=TaskInput.from_dict(merged.get("input") or {}),
            evaluation=EvaluationSpec.from_dict(merged["evaluation"]),
            ground_truth=dict(merged.get("ground_truth") or {}),
            constraints=Constraints.from_dict(merged.get("constraints")),
            expected_output=dict(merged.get("expected_output") or {}),
            seed=int(merged.get("seed", defaults.get("seed", 0))),
            difficulty=Difficulty(str(merged.get("difficulty", "A"))),
            weight=float(merged.get("weight", 1.0)),
            version=str(merged.get("version", "1.0.0")),
            evaluation_mode=EvaluationMode(str(merged.get("evaluation_mode", "agent")).lower()),
            tags=list(merged.get("tags") or []),
            variant=Variant(str(merged.get("variant", "clean")).lower()),
            spec_id=merged.get("spec_id"),
            source_path=source_path,
            extra={k: v for k, v in merged.items() if k not in known},
        )

    def __post_init__(self) -> None:
        if isinstance(self.category, str):
            self.category = Category(self.category)
        if isinstance(self.representation, str):
            self.representation = Representation(self.representation)
        if isinstance(self.difficulty, str):
            self.difficulty = Difficulty(self.difficulty)
        if isinstance(self.variant, str):
            self.variant = Variant(self.variant.lower())
        if isinstance(self.evaluation_mode, str):
            self.evaluation_mode = EvaluationMode(self.evaluation_mode.lower())
        if self.weight < 0:
            raise ValueError(f"task {self.task_id}: weight must be >= 0")


@dataclass(frozen=True)
class AgentTaskView:
    """Agent 能看到的全部信息（不可变）。

    注意这里刻意没有 ``ground_truth``：即使 Agent 有文件系统访问权限，
    只要它只拿到这个对象，也无法直接读到材料标签或目标区域。
    """

    task_id: str
    category: str
    asset_id: str
    representation: str
    instruction: str
    observation: dict[str, Any]
    constraints: dict[str, Any]
    expected_output: dict[str, Any]
    seed: int
    difficulty: str
    evaluation_mode: str
    variant: str = Variant.CLEAN.value
    spec_id: str | None = None
    #: 生产阶段词表登记（不含 GT，只说明「这类工具算哪个阶段」）。
    stages: Any = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "asset_id": self.asset_id,
            "representation": self.representation,
            "instruction": self.instruction,
            "observation": copy.deepcopy(self.observation),
            "constraints": copy.deepcopy(self.constraints),
            "expected_output": copy.deepcopy(self.expected_output),
            "seed": self.seed,
            "difficulty": self.difficulty,
            "evaluation_mode": self.evaluation_mode,
            "variant": self.variant,
            "spec_id": self.spec_id,
            "stages": copy.deepcopy(self.stages),
        }


def iter_unique(values: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return list(seen)
