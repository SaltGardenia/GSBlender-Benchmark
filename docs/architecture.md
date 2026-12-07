# 架构

## 目录结构

```
GSBlender-Benchmark/
├── src/gsblender_benchmark/
│   ├── core/                 # 任务、资产、会话、工具、Runner、渲染后端
│   │   ├── task.py           # BenchmarkTask / TaskInput / Constraints / EvaluationSpec / AgentTaskView
│   │   ├── validation.py     # JSON Schema + 语义校验（含 GT 泄漏检查）
│   │   ├── gaussian.py       # GaussianAsset / AssetView / GroundTruthView / 版本快照
│   │   ├── assets.py         # AssetLibrary（asset_id → 磁盘资产）
│   │   ├── session.py        # AgentSession：工具调用、预算、观察、日志
│   │   ├── stages.py         # 生产阶段词表：工具 → 阶段（可登记、可按调用声明）
│   │   ├── tools.py          # 内置工具集
│   │   ├── render.py         # 确定性 numpy 渲染器 + GSBlender 后端封装
│   │   ├── runner.py         # BenchmarkRunner：单任务/任务集/完整、超时、隔离、续跑
│   │   ├── registry.py       # Agent / Evaluator / Renderer / Dataset 注册表
│   │   ├── production_assets.py  # 生产资产（P01–P16 / G01–G05）的确定性生成器 + GT
│   │   └── reference.py      # P15 参考设计图渲染
│   ├── agents/               # BenchmarkAgent 接口、适配器、Baseline
│   │   └── gsblender_tools.py # GSBlender TOOL_SPECS → ToolSpec 适配层（名称/参数/权限）
│   ├── evaluators/           # 统一指标 + 通用 Evaluator + production/（生产任务）
│   │   ├── metrics.py
│   │   ├── gaussian/         # 选择 / 属性 / 几何 / 安全
│   │   ├── region/           # 边界 / 多视角一致性 / 邻接
│   │   ├── material/         # 编辑 / 重建 / 边界 / 物理一致性 / 光照解耦
│   │   ├── rendering/        # 外观质量 / 新光照 / 新视角 / 对照实验
│   │   ├── autonomous/       # 任务完成 / 主动感知 / 闭环 / 恢复 / 效率
│   │   └── production/       # 组件分解 / 修复 / 轻量化 / 材料 / 场景 / 交付 / 动画 / 版本 / Grand Challenge
│   ├── replay/               # ReplayTrace、Recorder、Engine、对比
│   ├── reports/              # 指标聚合、报告生成、可视化、Leaderboard
│   ├── datasets/             # 清单、划分、加载、GT 质检
│   ├── tasks/                # 任务包（任务 JSON 在仓库 benchmark/tasks/）
│   ├── schemas/              # task.schema.json / replay_trace.schema.json
│   ├── cli.py                # gsbench
│   └── utils.py
├── benchmark/
│   ├── tasks/{structured,repair,optimization,material,scene,engineering,creation,grand_challenge}/*.json
│   └── datasets/             # 占位 + 清单 + 划分 + 资产库（资产不入库）
├── configs/{benchmark,agents,renderers}/
├── scripts/                  # run_benchmark / evaluate_results / replay_trace / generate_report ...
├── examples/run_demo.py
├── tests/{unit,integration,end_to_end}/
└── docs/
```

## 数据流

```
任务 JSON ──validate──> BenchmarkTask ──agent_view()──> AgentTaskView（无 GT）
                              │                              │
                              │                              ▼
                      asset_id                     BenchmarkAgent.initialize
                              │                              │
                  AssetLibrary.load_asset                     │
                              ▼                              ▼
                      GaussianAsset ──view()──> AgentToolProxy ──> AgentSession
                              │  （屏蔽 *_gt）        （权限/预算/只读）      │
                              │                              │ 每次工具调用
                              │                              ├─> ToolCallRecord（参数/结果/版本/耗时）
                              │                              └─> Observation（相机/光照/渲染参数）
                              ▼                              ▼
                      Evaluator（读 GT）<──────────── SessionRecord（前后快照 + 调用 + 观察）
                              │
                              ▼
                     EvaluationResult ──> TaskOutcome ──> ReplayTrace
                              │                                  │
                              ▼                                  ▼
                     ReportGenerator                     ReplayEngine / Leaderboard
```

## 关键设计取舍

**1. GT 与 Agent 输入物理隔离**

- `BenchmarkTask.agent_view()` 只返回 `AgentTaskView`，这个对象里没有 `ground_truth` 字段；
- 工具拿到的资产句柄是 `AssetView`，读取 `*_gt` 数组直接抛 `GroundTruthAccessError`；
- 加载任务时 `TaskValidator` 会拒绝 `input` / `expected_output` 中任何 GT 语义的键
  （唯一例外是 `expected_material`：编辑任务必须告诉 Agent「改成什么」）；
- 轨迹里 Agent 可见部分不含 GT，评测用的任务定义单独放在 `scoring_task`。

**2. 工具执行放在 Benchmark 内部（numpy）**

为了让「评测协议」本身可复现，内置工具与渲染器是纯 numpy 的：同样的输入在 CPU 上逐位一致。
接入 GSBlender 时把同名工具换成 SDK/MCP 实现即可，Agent 与 Evaluator 不用改。
numpy 渲染器是简化 BRDF 的 splatting，**不适合拿来发布外观质量榜单**——正式评测应使用
`configs/renderers/irgs.yaml`，两者返回相同 payload 结构。

**2.1 外部编排工具（GSBlender）的接入边界**

Benchmark 内置 24 个工具，GSBlender 有 300+ 个。两者不是同一套注册表，对接点固定在三处：

| 维度 | Benchmark | GSBlender | 换算位置 |
| --- | --- | --- | --- |
| 名称 | `TOOL_REGISTRY` | `TOOL_SPECS` | `NAME_ALIASES`（常用语义对齐）+ 原名保留 |
| 参数 | `ToolSpec.parameters`（JSON schema） | SDK 函数签名 | `schema_from_signature` + `ArgumentAdapter` |
| 写权限 | `mutating` / `requires_write` | `mutates`（安全层另有 destructive 分类） | `ToolSpec.read_only` / `reversible` |
| 阶段 | 内置 24 个工具的工具→阶段表 | 无 | `DEFAULT_STAGE_OF_TOOL` + `group` 默认表 + 任务登记 + 调用声明 |

Agent 通过 `tool_source` 声明自己的注册表，Runner、重放与评测都用同一来源构建工具集
（见 [agent_adapter.md](agent_adapter.md#7-接入外部编排工具gsblender)）。权限、预算与只读
仍由 `AgentSession` 统一执行，因此**被拒绝的调用同样计入 `max_tool_calls`**。

**3. Evaluator 只读**

Evaluator 拿到的是任务（含 GT）、会话记录与最终资产，全部只读。它不会修改资产，
也不会把 GT 写进 `details`（`details` 会进报告）。

**4. 版本化与续跑**

- `GaussianAsset` 每次写操作 `commit()` 生成新版本快照，`state_version` 单调递增；
- 结果文件带任务指纹与环境哈希，`resume=true` 时只有两者都一致才复用。

**5. 分数可比性**

- Task 带 `version`，Benchmark / 数据集带版本；Leaderboard 以版本为键分榜；
- 生产八类分数 `S_total = Σ w_c S_c / Σ w_c`，外加五维验收与两个贯穿维度；权重来源标记为`provisional`；
- Appearance Quality / Material Accuracy / Physical Consistency 在报告里分列，不合并。
