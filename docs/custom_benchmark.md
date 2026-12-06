# 自定义 Benchmark / 评测器 / 排行榜

## 1. 新增一类任务

1. 在 `benchmark/tasks/<category>/` 下写任务 JSON（`category` 用生产八类之一即可复用评测器；完整矩阵见 `task_matrix.md`）；
2. 如果语义新到需要新评测器，按下节注册；
3. `python scripts/validate_dataset.py` 确认能加载。

## 2. 新增评测器

```python
from gsblender_benchmark.core.registry import EVALUATORS
from gsblender_benchmark.core.gaussian import GaussianAsset
from gsblender_benchmark.core.session import SessionRecord
from gsblender_benchmark.core.task import BenchmarkTask
from gsblender_benchmark.evaluators.base import BaseEvaluator, EvaluationResult
from gsblender_benchmark.evaluators.metrics import region_iou


@EVALUATORS("my_evaluator")
class MyEvaluator(BaseEvaluator):
    name = "my_evaluator"

    def evaluate(self, task: BenchmarkTask, record: SessionRecord, *, asset: GaussianAsset | None = None) -> EvaluationResult:
        gt = asset.ground_truth_view()                 # 只有评测器能读 GT
        pred = ...                                     # 从 record 里取 Agent 的输出
        iou = region_iou(pred, gt.get("object_ids_gt") == 0)
        return EvaluationResult(
            task_id=task.task_id,
            evaluator=self.name,
            metrics={"iou": iou},
            primary_metric="iou",
            score=float(iou),
            passed=float(iou) >= task.evaluation.pass_threshold,
        )
```

要点：

- 只读：不要修改 `asset`；
- `options` 从 `task.evaluation.options` 传入（Runner 构造评测器时自动传入）；
- 失败要抛异常或 `EvaluatorSkipped`，Runner 会把它记为 `skipped` 而不是让整个运行失败；
- `details` 会被写进 `TaskOutcome.result.details`（报告/CSV 可见），**不要放 GT 数值**；
- 用 `@EVALUATORS("name")` 注册后，任务里写 `"evaluator": "name"` 即可。

导入路径：第三方包在 `AGENTS`/`EVALUATORS` 注册时需要保证被 import 到。
最简单的做法是加一个 `my_benchmark/__init__.py`，在里面 import 注册模块，然后在配置里先 import 它
（或在 `configs/benchmark/*.yaml` 的 `plugins:` 列表里列出来——见 `RunConfig.extra`）。

## 3. 新增指标

```python
from gsblender_benchmark.evaluators.metrics import register_metric

@register_metric("my_metric", higher_is_better=False)
def my_metric(pred, gt):
    ...
```

注册后会自动出现在 `gsbench list metrics`，报告里的取值方向按注册时的 `higher_is_better` 处理。

## 4. 新增工具

```python
from gsblender_benchmark.core.tools import register_tool
from gsblender_benchmark.core.session import ToolContext, ToolResult, ToolError


@register_tool(
    "set_emissive",
    "Set an emission strength on the selected gaussians.",
    {"type": "object", "properties": {"strength": {"type": "number"}}},
    category="material",
    mutating=True,
)
def set_emissive(ctx: ToolContext, args):
    idx = ctx.ensure_selection(args)          # 支持 indices / use_current_selection
    if float(args["strength"]) < 0:
        raise ToolError("strength must be >= 0")   # 会变成可感知的失败结果
    current = ctx.session.asset.get("emissive", ...)
    ...
    ctx.session.asset.set_or_update("emissive", current)
    version = ctx.session.asset.commit(reason="set_emissive", tool="set_emissive")
    return ToolResult(ok=True, data={"strength": args["strength"]}, version=version)
```

注意：

- 写工具要调用 `commit()`（若不调用，Runner 会自动补一次 commit 并推进版本）；
- 读取 GT 数组会抛 `GroundTruthAccessError`；
- 新工具名要加入任务 `constraints.allowed_tools`（默认全部允许）。

## 5. Agent Replay 适配新工具

`replay.trace_schema.event_type_for_tool` 把工具名映射到事件类型。新工具默认记为 `tool_call`，
Exact Replay 会按原参数调用它，无需额外适配。如果新工具是**观测**类（消耗一次观察预算），
请把它加到 `replay/recorder.py::OBSERVATION_TOOLS`。

## 6. 自定义排行榜

```python
from gsblender_benchmark.reports.leaderboard import Leaderboard, validate_submission

board = Leaderboard("leaderboard.json")
errors = validate_submission(payload)      # 先校验：版本、评测模式、agent、scoreboard、environment
entry = board.submit(payload, visibility="public")
table = board.to_markdown(benchmark_version="1.0.0", evaluation_mode="agent")
```

- 不同 `benchmark_version` / `dataset_version` 的条目不会进入同一个榜；
- `evaluation_mode` 分 `model` / `agent` 两个榜；
- `efficiency` 榜按平均工具调用数与耗时排序。

## 7. 自定义渲染后端

```python
class MyRenderer:
    name = "my-renderer"

    def render(self, asset, *, camera=None, lighting=None, settings=None):
        # asset: AssetView（读不到 GT）
        image = ...  # (H, W, 3) float
        return {
            "image": image,
            "camera": camera or {},
            "lighting": lighting or {},
            "render_settings": settings or {},
            "visibility": visibility_mask,   # 可选
        }
```

`BenchmarkRunner(..., renderer=MyRenderer())` 或配置 `run.renderer`。
接入 GSBlender 时用 `core/render.py::RendererBackend(prefer_blender=True)`。

## 8. 自定义 Runner 行为

`RunConfig` 支持的开关：`mode`、`split`、`timeout`、`max_tool_calls`、`max_observations`、
`on_missing_asset`、`save_traces`、`save_snapshots`、`record_images`、`max_tasks`、筛选用的
`categories/difficulties/tags/task_ids`、`evaluation_mode`、`renderer`、`seed`、`fail_fast`。
其它键会进入 `RunConfig.extra`，你可以自行读取。
