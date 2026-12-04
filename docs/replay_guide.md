# Agent Replay 使用指南

## 1. 轨迹里有什么

每次任务运行都会写 `runs/<run_id>/traces/<task_id>.json`（`replay/v1`）：

- 初始资产快照：`asset_hash`、数组形状、相机、光照、渲染器；
- 每次工具调用：工具名、参数、结果、状态版本、耗时、成功/失败/被拒；
- 每次观察：相机位姿、光照、渲染参数、artifact 引用；
- 每次材质编辑：请求参数 + 变化摘要（哪些参数变了多少）；
- 失败、重试、回滚、终止原因；
- 最终资产哈希、评测结果（不含 `details`）、会话统计；
- `task`（Agent 可见）与 `scoring_task`（含 GT，仅供评测）。

轨迹校验：`ReplayTrace.load(path)` 默认校验 Schema；非法文件会抛 `ValueError` 并列出错误。

## 2. 三种模式

| 模式 | 命令 | 做什么 | 验证什么 |
| --- | --- | --- | --- |
| Exact Replay | `gsbench replay <trace>` | 按原参数逐步重放每个工具调用 | 环境与工具执行的一致性 |
| Agent Replay | `gsbench replay <trace> --mode agent --agent cfg.yaml` | 同一 Agent 重新决策 | 模型决策的可重复性 |
| Cross-Agent Replay | `gsbench replay <trace> --mode cross --agent other.yaml` | 换一个 Agent 完成同一任务 | 不同 Agent 的能力差异 |

**三者不是同一种实验**，报告时不要混称。

### Exact Replay 的执行语义

1. 校验初始资产哈希与渲染器（不一致直接标记 `incomparable`）；
2. 逐条重放 `tool_call` / `material_edit` / `geometry_edit` / `transaction` 事件；
3. 渲染类事件按原参数调用同名工具（保证 `state_version` 一致）；
4. 重放结束后用 GT 重新评测，并与原结果逐指标比较。

```bash
gsbench replay runs/run-xxx/traces/editing_material_handle_001.json --report out/replay.md
```

输出示例（`docs` 中的真实 demo 结果）：

```
[exact] consistency=strict passed=True
divergences: 0
report -> out/replay.md
```

### 单步执行 / 从指定步骤继续

```python
from gsblender_benchmark.replay.replay_engine import ReplayEngine

engine = ReplayEngine(task, asset)
for step in engine.stepwise(trace, until=3):   # 生成器：每次 next() 执行一步
    print(step.index, step.event.tool, step.ok)
part = engine.exact_replay(trace, start_step=3, pause_at=5)  # 暂停在第 5 步
```

## 3. 确定性分级

| 级别 | 含义 | 判定 |
| --- | --- | --- |
| `strict` | 工具序列、参数、结果、最终资产哈希、指标全部一致 | 实测 CPU 渲染 + 固定种子时可达 |
| `tolerant` | 执行路径一致、指标在容差内 | GPU 渲染、外部 API |
| `divergent` | 指标超出容差 |
| `incomparable` | 初始资产哈希或渲染器不一致 |

**不能承诺 bitwise 确定性**。Benchmark 区分：

- 严格确定性：资产哈希与指标完全一致；
- 数值容差一致性：指标差异 ≤ 容差（默认 1e-6）；
- 决策可重复性：同一 Agent 在不同时刻对同一任务做出一致决策。

每次都固定：Python / NumPy / PyTorch 种子（`task.seed + config.seed`）、渲染采样、相机、
光照、资产文件哈希、外部模型版本与推理参数（写在轨迹 `agent.options` 里）。
无法固定的部分（GPU 浮点、模型采样）记录在 `deterministic` 字段并在报告中注明。

## 4. 对比与失败定位

```bash
gsbench compare trace_a.json trace_b.json          # 打印逐项差异
```

```python
from gsblender_benchmark.replay import compare_traces, ReplayEngine

report = compare_traces(original, replayed)
print(report.consistency, report.passed)
for d in report.divergences[:10]:
    print(d.step, d.field, d.expected, "->", d.actual)

engine.locate_failures(outcome)     # 失败/漂移的步骤
engine.export_report(outcome, "out/replay.md")
engine.comparison_report(original, [other_run], "out/compare.json")
```

## 5. 可视化

`reports.visualization` 提供纯 numpy 的图（需要 Pillow 才能存 PNG，否则存 `.npy`）：

```python
from gsblender_benchmark.reports.visualization import render_step_view, render_side_by_side, render_timeline, save_image
from gsblender_benchmark.replay.comparison import timeline

save_image(render_timeline(timeline(trace)), "out/timeline.png")
save_image(render_step_view(xyz, selected=indices, camera=camera), "out/step_3.png")
save_image(render_side_by_side([img_before, img_after]), "out/before_after.png")
```

数据侧提供：完整时间线（`timeline`）、每步相机位置、选择范围大小、材料变化、状态版本、
成败结果——可以直接喂给任意前端做 Replay Viewer。

## 6. 报告与分享

- 报告（`report.md`）里每个失败任务都带 `traces/<task_id>.json` 链接；
- 提交排行榜时可以附带轨迹，第三方可自行 `gsbench replay` 验证；
- 轨迹中不含 GT；`scoring_task` 含 GT 时请在分享前评估是否需要保留
  （去掉后仍可 Exact Replay，但不能重新评测）。
