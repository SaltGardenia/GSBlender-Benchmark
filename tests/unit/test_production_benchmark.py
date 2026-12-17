"""生产级评测器与生产数据集的行为测试。

覆盖三层：

1. 数据集完整性：21 个任务、16 个主资产 + 变体都能加载，GT 与资产对齐；
2. 隐藏故障：变体只改「可观测输入」，不破坏 GT 结构；
3. 评测器：五维汇总、硬性门槛、以及几条关键的生产约束
   （修复不能删真结构、轻量化不能被压缩率骗分、MSA 在越权修改时为 0）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gsblender_benchmark.core.gaussian import GaussianAsset
from gsblender_benchmark.core.production_assets import (
    ASSET_SPECS,
    SPECS,
    build_asset,
    build_variant,
)
from gsblender_benchmark.core.session import AgentSession, SessionRecord, SessionStats
from gsblender_benchmark.core.task import PRODUCTION_DIMENSIONS, BenchmarkTask, Category, Difficulty, Variant
from gsblender_benchmark.core.tools import build_toolset
from gsblender_benchmark.evaluators import build_evaluator
from gsblender_benchmark.evaluators.base import EvaluationResult
from gsblender_benchmark.evaluators.production.common import assemble

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "benchmark/tasks"


# ---------------------------------------------------------------- dataset


def test_task_matrix_is_complete():
    files = sorted(TASKS.rglob("*.json"))
    assert len(files) == 21
    tasks = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    assert {t["spec_id"] for t in tasks} == set(SPECS)
    assert {t["category"] for t in tasks} == {c.value for c in Category}
    assert {t["difficulty"] for t in tasks} <= {"A", "S"}


def test_every_task_has_composite_requirements_and_deliverables():
    for path in TASKS.rglob("*.json"):
        task = json.loads(path.read_text(encoding="utf-8"))
        assert task["constraints"]["max_tool_calls"] >= 20, task["task_id"]
        assert len(task["input"]["deliverables"]) >= 2, task["task_id"]
        assert task["ground_truth"]["min_tool_calls"] >= 2
        assert task["evaluation"]["primary_metric"] == "overall"
        # 指令不能泄漏 GT 数值（材料参数只允许通过 expected_material 交给 Agent）
        instruction = task["input"]["instruction"]
        for leak in ("albedo", "metallic=", "roughness="):
            assert leak not in instruction.lower(), (task["task_id"], leak)


def test_gt_component_labels_align_with_assets():
    for path in TASKS.rglob("*.json"):
        task = json.loads(path.read_text(encoding="utf-8"))
        asset = build_asset(task["asset_id"])
        labels = task["ground_truth"]["component_labels"]
        assert len(labels) == asset.count, task["task_id"]
        components = task["ground_truth"]["components"]
        present = {int(v) for v in np.asarray(labels) if v >= 0}
        assert present == set(range(len(components))), task["task_id"]


def test_production_assets_carry_full_gt():
    for asset_id in ASSET_SPECS:
        asset = build_asset(asset_id)
        for key in ("component_ids_gt", "material_region_ids_gt", "albedo_gt", "roughness_gt", "metallic_gt", "normal_gt", "visible_gt", "preserve_gt", "artifact_gt"):
            assert key in asset, (asset_id, key)
        graph = asset.metadata.extra["gt_graph"]
        assert graph["hierarchy"] and graph["pivots"]
        # 材料标签覆盖每个点（允许 -1 表示不属于任何材料，例如扫描伪影）
        ids = np.asarray(asset.get("material_region_ids_gt")).reshape(-1)
        assert ids.shape[0] == asset.count
        assert ids.min() >= -1


@pytest.mark.parametrize("variant", [v.value for v in Variant if v.value != "clean"])
def test_variants_preserve_gt_structure(variant):
    """隐藏故障只改可观测输入：组件 GT、材料标签长度、Pivots 的语义都保持有效。"""
    base = build_asset("prod_drill")
    variant_id, asset = build_variant("prod_drill", variant)
    assert asset.metadata.asset_id == variant_id
    assert np.asarray(asset.get("material_region_ids_gt")).shape[0] == asset.count
    graph = asset.metadata.extra["gt_graph"]
    if variant != "corrupted":  # corrupted 故意给出错误初始分割
        assert set(graph["pivots"]) == set(base.metadata.extra["gt_graph"]["pivots"])
        variant_ids = np.asarray(asset.get("component_ids_gt"))
        base_ids = np.asarray(base.get("component_ids_gt"))
        if variant != "incomplete":  # incomplete 会真的删掉未观察到的点
            assert np.array_equal(variant_ids[: base.count], base_ids)
        else:
            assert len(np.unique(variant_ids)) == len(np.unique(base_ids))
    assert len(np.unique(np.asarray(asset.get("component_ids_gt")))) > 1


def test_scan_asset_marks_artifacts_and_real_structure():
    asset = build_asset("prod_lamp_scan")
    artifacts = np.asarray(asset.get("artifact_gt")).reshape(-1)
    preserve = np.asarray(asset.get("preserve_gt")).reshape(-1)
    assert artifacts.sum() > 0  # 飞点/重影
    assert preserve.sum() > 0  # 细天线 + 透明灯罩
    assert not np.any(artifacts & preserve)
    counts = asset.metadata.extra["artifact_counts"]
    assert counts["outliers"] > 0 and counts["ghosts"] > 0


def test_reference_image_for_p15():
    """参考图能渲染出来；仓库已生成时顺带核对落盘文件（CI 里资产不入库，只校验渲染）。"""
    from gsblender_benchmark.core.reference import make_reference_image

    asset = build_asset("prod_headphones_ref")
    image = make_reference_image(asset, material_overrides={"shell_l": "chrome", "shell_r": "chrome"})
    assert image.ndim == 3 and image.shape[-1] == 3
    assert float(image.mean()) > 0
    path = REPO / "benchmark/datasets/synthetic/3dgs/prod_headphones_ref/reference.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            assert data["image"].shape == image.shape


# ---------------------------------------------------------------- evaluators


def _record(before: GaussianAsset, after: GaussianAsset, *, final_output=None, deleted: np.ndarray | None = None) -> SessionRecord:
    return SessionRecord(
        task_id="t",
        final_output=final_output,
        initial_snapshot=before.snapshot(),
        final_snapshot=after.snapshot(),
        stats=SessionStats(tool_calls=5, wall_time_s=1.0),
    )


def _task(evaluator: str, **gt) -> BenchmarkTask:
    return BenchmarkTask.from_dict(
        {
            "task_id": "unit_prod_001",
            "category": "repair",
            "asset_id": "unit",
            "representation": "3DGS",
            "input": {"instruction": "x", "deliverables": ["report"]},
            "evaluation": {"evaluator": evaluator, "primary_metric": "overall", "pass_threshold": 0.5, "options": {}},
            "ground_truth": gt,
            "difficulty": "S",
            "variant": "noisy",
            "spec_id": "P04",
        }
    )


def _without(asset: GaussianAsset, keep: np.ndarray) -> GaussianAsset:
    arrays = {}
    for key in asset.array_names:
        value = np.asarray(asset.get(key))
        if value.ndim and value.shape[0] == asset.count and not key.endswith("_names"):
            arrays[key] = value[keep]
        else:
            arrays[key] = value
    return GaussianAsset(arrays, asset.metadata)


def test_assemble_reports_dimensions_and_hard_gates():
    from gsblender_benchmark.evaluators.base import EvaluationResult

    task = _task("repair")
    result = EvaluationResult(
        task_id=task.task_id,
        evaluator="x",
        metrics={"structural_score": 0.9, "visual_quality": 0.4},
        primary_metric="structural_score",
        score=0.9,
        passed=False,
    )
    out = assemble(result, task, dimension_map={"structural_quality": "structural_score", "visual_quality": "visual_quality"})
    # 映射里只声明了两个维度时，其余维度用主指标兜底（production_quality）或不出现，不会凭空出现 1.0
    assert {"structural_quality", "visual_quality", "overall"} <= set(out.metrics["dimensions"])
    assert set(out.metrics["dimensions"]) <= set(PRODUCTION_DIMENSIONS) | {"overall"}
    assert out.metrics["dimensions"]["structural_quality"] == pytest.approx(0.9)
    assert out.metrics["dimensions"]["overall"] < 0.9  # 视觉维度拉低均值
    assert out.metrics["hard_gates_passed"] is False  # 视觉 0.4 < 默认门槛 0.5
    assert out.passed is False


def test_repair_evaluator_rewards_cleaning_outliers_only():
    asset = build_asset("prod_lamp_scan")
    artifacts = np.asarray(asset.get("artifact_gt")).reshape(-1)
    task = _task("repair", true_structure_indices=np.flatnonzero(np.asarray(asset.get("preserve_gt")).reshape(-1)).tolist())

    good = _without(asset, ~artifacts)
    result = build_evaluator("repair", {}).evaluate(task, _record(asset, good, final_output={"report": {}}), asset=good)
    assert result.metrics["artifact_removal"] == pytest.approx(1.0)
    assert result.metrics["unintended_deletion_rate"] == 0.0

    # 连真结构一起删掉 → 细节保持下降，硬门槛不过
    preserve = np.asarray(asset.get("preserve_gt")).reshape(-1)
    bad = _without(asset, ~(artifacts | preserve))
    result_bad = build_evaluator("repair", {}).evaluate(task, _record(asset, bad, final_output={}), asset=bad)
    assert result_bad.metrics["unintended_deletion_rate"] > 0.5
    assert result_bad.score < result.score
    assert result_bad.passed is False


def test_lightweighting_needs_compression_and_quality():
    asset = build_asset("prod_mug_dense")
    task = _task("lightweighting")
    task.evaluation.options.update({"target_ratio": 0.6, "min_silhouette": 0.8})
    keep = np.zeros(asset.count, dtype=bool)
    keep[::4] = True  # 保留 25%，超过目标压缩率
    compressed = _without(asset, keep)
    result = build_evaluator("lightweighting", task.evaluation.options).evaluate(
        task, _record(asset, compressed), asset=compressed
    )
    assert result.metrics["compression_gate"] == 1.0
    assert result.metrics["gaussian_count_reduction"] == pytest.approx(0.75, abs=0.01)
    assert 0.0 <= result.score <= 1.0

    # 只删 5% → 压缩不达标
    keep2 = np.ones(asset.count, dtype=bool)
    keep2[: int(asset.count * 0.05)] = False
    barely = _without(asset, keep2)
    result2 = build_evaluator("lightweighting", task.evaluation.options).evaluate(task, _record(asset, barely), asset=barely)
    assert result2.metrics["compression_gate"] == 0.0
    assert result2.passed is False


def test_material_swap_penalises_protected_modification():
    asset = build_asset("prod_headphones")
    names = [str(n) for n in np.asarray(asset.get("region_names_gt")).reshape(-1)]
    ids = np.asarray(asset.get("component_ids_gt")).reshape(-1)
    target = np.isin(ids, [names.index("shell_l"), names.index("shell_r")])
    protected = np.isin(ids, [names.index("hinge_l")])

    edited = _without(asset, np.ones(asset.count, dtype=bool))
    albedo = np.asarray(edited.get("albedo")).copy()
    albedo[target] = np.array([0.92, 0.90, 0.86], dtype=np.float32)
    edited.update("albedo", albedo.astype(np.float32))
    albedo_bad = albedo.copy()
    albedo_bad[protected] = np.array([0.1, 0.1, 0.1], dtype=np.float32)  # 越权改了金属转轴
    overreach = _without(asset, np.ones(asset.count, dtype=bool))
    overreach.update("albedo", albedo_bad.astype(np.float32))

    task = _task("material_swap")
    task.constraints.target_regions = ["shell_l", "shell_r"]
    task.constraints.non_target_regions = ["hinge_l"]
    task.ground_truth.update(
        {
            "target_regions": ["shell_l", "shell_r"],
            "protected_regions": ["hinge_l"],
            "expected_material": {"albedo": [0.92, 0.90, 0.86]},
            "design_requirements": [],
            "variants": ["black", "white", "champagne"],
        }
    )
    ok = build_evaluator("material_swap", {}).evaluate(task, _record(asset, edited, final_output={"materials": {}}), asset=edited)
    bad = build_evaluator("material_swap", {}).evaluate(task, _record(asset, overreach, final_output={"materials": {}}), asset=overreach)
    assert ok.metrics["non_target_modification_rate"] == 0.0
    assert bad.metrics["non_target_modification_rate"] > 0.5
    assert bad.score < ok.score
    assert bad.metrics["hard_gates_passed"] is False


def test_component_decomposition_scores_partition():
    asset = build_asset("prod_drill")
    names = [str(n) for n in np.asarray(asset.get("region_names_gt")).reshape(-1)]
    ids = np.asarray(asset.get("component_ids_gt")).reshape(-1)
    components = {name: np.flatnonzero(ids == i).tolist() for i, name in enumerate(names)}
    final_output = {
        "components": components,
        "hierarchy": (asset.metadata.extra["gt_graph"]["hierarchy"]),
        "pivots": asset.metadata.extra["gt_graph"]["pivots"],
    }
    task = _task("component_decomposition")
    task.ground_truth.update(
        {
            "hierarchy": asset.metadata.extra["gt_graph"]["hierarchy"],
            "pivots": asset.metadata.extra["gt_graph"]["pivots"],
            "expected_components": len(names),
        }
    )
    result = build_evaluator("component_decomposition", {}).evaluate(
        task, _record(asset, asset, final_output=final_output), asset=asset
    )
    assert result.metrics["component_iou"] == pytest.approx(1.0)
    assert result.metrics["hierarchy_f1"] == pytest.approx(1.0)
    assert result.metrics["pivot_accuracy"] == pytest.approx(1.0)


def test_each_production_evaluator_runs_on_its_own_task():
    """21 个任务各自的 evaluator 都能在「空交付」的会话上给出结果（不崩溃）。"""
    from gsblender_benchmark.datasets.loader import Dataset

    dataset = Dataset.load(root=REPO, asset_library_path=None)
    # 资产由生成器在内存里构建：CI 检出里没有 benchmark/datasets/synthetic/ 下的 npz
    for task in dataset.tasks:
        asset = build_asset(task.asset_id)
        session = AgentSession(
            task_id=task.task_id,
            asset=asset,
            tools=build_toolset(),
            constraints=task.constraints,
            renderer=None,
        )
        record = session.finish({"action": "finish"})
        evaluator = build_evaluator(task.evaluation.evaluator, task.evaluation.options)
        result = evaluator.evaluate(task, record, asset=asset)
        assert 0.0 <= result.score <= 1.0, task.task_id
        assert result.metrics.get("dimensions"), task.task_id


def test_difficulty_and_variant_enums_are_production_ready():
    assert Difficulty("A") is Difficulty.ADVANCED
    assert Difficulty("S") is Difficulty.SPECIALIST
    assert Difficulty("easy") is Difficulty.ADVANCED  # 旧值映射
    assert Variant("corrupted") is Variant.CORRUPTED


# ------------------------------------------------- grand challenge 汇总口径


def _gc_task(spec_id: str) -> BenchmarkTask:
    path = next((TASKS / "grand_challenge").glob(f"{spec_id}_*.json"))
    return BenchmarkTask.from_dict(json.loads(path.read_text(encoding="utf-8")))


def test_stage_gates_actually_reach_assemble():
    """阶段门槛必须真的生效：三个阶段全 0 分时，别的 part 再高也不能判通过。

    ``assemble`` 只把 ``*_gate`` 结尾的 key 当作「直接读同名指标的门槛」，
    其余的必须能对上某个维度。阶段名不是维度，此前写成 ``<stage>_value``
    导致 G01–G04 的阶段门槛被静默丢弃，全 0 分也能拿到 passed=True。
    """
    task = _gc_task("g01")
    options = task.evaluation.options
    metrics: dict[str, object] = {"structural_score": 0.9, "hard_gates": {}}
    for stage in options["stage_gates"]:
        metrics[f"{stage}_value"] = 0.0
        metrics[f"{stage}_gate"] = 0.0
        metrics[f"{stage}_threshold"] = float(options["gate_thresholds"][stage])
        metrics["hard_gates"][f"{stage}_gate"] = float(options["gate_thresholds"][stage])

    result = assemble(
        EvaluationResult(task_id=task.task_id, evaluator="production_grand_challenge", metrics=metrics,
                         primary_metric="structural_score", score=0.9, passed=False),
        task,
        dimension_map={"production_quality": "structural_score"},
    )
    gates = result.metrics["hard_gates"]
    assert gates, "阶段门槛没有进入硬门槛表"
    assert set(gates) == {f"{stage}_gate" for stage in options["stage_gates"]}
    assert result.metrics["hard_gates_passed"] is False
    assert result.passed is False
    # 门槛不过，聚合分要被压下去，而不是原样保留 0.9。
    assert result.metrics["dimensions"]["overall"] < 0.9


class _FakeRegistry:
    """只实现评测器注册表被用到的那一个方法。"""

    def __init__(self, overrides: dict[str, type]) -> None:
        self._overrides = overrides

    def get(self, name: str):
        return self._overrides[name]


def _gc_record(task: BenchmarkTask) -> SessionRecord:
    session = AgentSession(
        task_id=task.task_id,
        asset=build_asset(task.asset_id),
        tools=build_toolset(),
        constraints=task.constraints,
        renderer=None,
    )
    return session.finish({"action": "finish"})


def test_crashed_part_scores_zero_instead_of_being_dropped(monkeypatch):
    """子评测器崩溃必须按 0 分留在分母里。

    回归点：此前崩溃被记成 ``skipped``，而 ``skipped`` 的 part 会从
    ``structural_score`` 的加权分母里剔除——「其余 part 全对、修复子评测崩了」
    会拿到 1.0，比诚实打 0 分的 0.7368 还高。崩溃不能比失败更划算。
    """
    from gsblender_benchmark.evaluators.production import grand_challenge as gc

    class _Boom:
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, *args, **kwargs):
            raise RuntimeError("kaboom")

    monkeypatch.setattr(gc, "EVALUATORS", _FakeRegistry({"repair": _Boom}))

    task = _gc_task("g01")
    results = gc._run_parts(list(task.evaluation.options["parts"]), task, _gc_record(task), build_asset(task.asset_id))

    boom = results["repair"]
    assert boom.skipped_reason is None, "崩溃不能伪装成 skipped"
    assert boom.score == 0.0
    assert "kaboom" in str((boom.details or {}).get("evaluator_error"))


def test_grand_challenge_marks_crashed_part_as_zero_and_fails(monkeypatch):
    """端到端：任一 part 崩溃，该 part 以 0 分入表，整体不判通过。"""
    from gsblender_benchmark.evaluators.production import grand_challenge as gc

    class _Boom:
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, *args, **kwargs):
            raise RuntimeError("kaboom")

    real = gc.EVALUATORS

    class _Registry:
        def get(self, name: str):
            return _Boom if name == "repair" else real.get(name)

    monkeypatch.setattr(gc, "EVALUATORS", _Registry())

    task = _gc_task("g01")
    result = gc.ProductionGrandChallengeEvaluator().evaluate(task, _gc_record(task), asset=build_asset(task.asset_id))

    assert result.metrics["part_errors"], "崩溃没有被记录"
    assert result.metrics["part_scores"]["repair"] == 0.0
    assert result.passed is False


# ------------------------------------------------------------- M3：可观测


def test_report_surfaces_internal_evaluator_errors():
    """评测器崩溃不能只体现在「分低」上。

    崩溃的任务既不是 ``failed`` 也不带 reason，报告里和「模型做得差」长得一样。
    ``ScoreBoard.evaluator_errors`` 把它单独列出来，归因才有依据。
    """
    from gsblender_benchmark.core.runner import TaskOutcome
    from gsblender_benchmark.reports.metrics import compute_scores

    task = _gc_task("g01")
    broken = EvaluationResult(
        task_id=task.task_id,
        evaluator="production_grand_challenge",
        metrics={"parts": {}, "part_errors": {"repair": "RuntimeError: kaboom"}},
        primary_metric="structural_score",
        score=0.0,
        passed=False,
    )
    clean = EvaluationResult(task_id="p01", evaluator="x", metrics={}, primary_metric="s", score=1.0, passed=True)
    board = compute_scores(
        [TaskOutcome(task=task, status="ok", result=broken), TaskOutcome(task=task, status="ok", result=clean)]
    )

    assert board.evaluator_errors == {task.task_id: {"repair": "RuntimeError: kaboom"}}
    assert board.to_dict()["evaluator_errors"][task.task_id]["repair"] == "RuntimeError: kaboom"


def test_report_surfaces_coverage_evidence_and_profile():
    """S_total 必须和覆盖率一起报：not_evaluable 不能被平均成低分。"""
    from gsblender_benchmark.core.runner import TaskOutcome
    from gsblender_benchmark.reports.metrics import compute_scores

    task = _gc_task("g01")
    ok = EvaluationResult(
        task_id=task.task_id,
        evaluator="x",
        metrics={"evidence": {"evidence_level": "E3"}},
        primary_metric="overall",
        score=0.8,
        passed=True,
    )
    skipped = EvaluationResult.skipped(task.task_id, "x", "missing_final_asset")
    board = compute_scores(
        [
            TaskOutcome(task=task, status="ok", result=ok, environment={"asset_tier": "synthetic"}),
            TaskOutcome(
                task=task,
                status="skipped",
                result=skipped,
                reason="missing_final_asset",
                environment={"asset_tier": "production"},
            ),
        ]
    )

    assert board.scoreable_rate == 0.5
    assert board.evaluation_coverage == 0.5
    assert board.not_evaluable_reasons == {"missing_final_asset": 1}
    assert board.evidence_levels == {"E3": 1, "unknown": 1}
    assert board.toolset_profiles == {task.constraints.toolset_profile: 2}
    assert board.asset_tiers == {"production": 1, "synthetic": 1}
    assert board.tier_mixed is True
    data = board.to_dict()
    assert data["scoreable_rate"] == 0.5
    assert data["not_evaluable_reasons"]["missing_final_asset"] == 1
    assert data["asset_tiers"] == {"production": 1, "synthetic": 1}
    assert data["tier_mixed"] is True


def test_grand_challenge_evaluation_is_reproducible():
    """同一份 record 跑两次必须得到完全相同的分数与指标。

    grand challenge 汇总了 4 个子评测，任何一个引入随机性或依赖遍历顺序
    都会让同一个 Agent 跑出不同结论——评测结论必须是确定性的。
    """
    task = _gc_task("g02")
    record = _gc_record(task)
    asset = build_asset(task.asset_id)

    first = build_evaluator(task.evaluation.evaluator, task.evaluation.options).evaluate(task, record, asset=asset)
    second = build_evaluator(task.evaluation.evaluator, task.evaluation.options).evaluate(task, record, asset=asset)

    assert first.score == second.score
    assert first.passed == second.passed
    assert first.metrics["part_scores"] == second.metrics["part_scores"]


def test_every_task_forbids_rollback():
    """所有任务都禁止 ``rollback``：它让 Agent 能撤回自己的编辑。

    允许撤销的话，改坏了回滚一次就能让 UMR/结构检查看不到痕迹，
    「做过什么」这件事就无法从会话记录里判定。
    """
    for path in sorted(TASKS.rglob("*.json")):
        task = BenchmarkTask.from_dict(json.loads(path.read_text(encoding="utf-8")))
        assert "rollback" in task.constraints.forbidden_tools, task.task_id
        assert not task.constraints.tool_allowed("rollback"), task.task_id
