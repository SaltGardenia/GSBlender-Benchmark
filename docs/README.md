# GSBlender Benchmark 文档

> ⚠️ 本文件目录由开发清单自动生成，只作为入口；内容见各章节链接。

## 索引

| 文档 | 内容 |
| --- | --- |
| [quickstart.md](quickstart.md) | 安装、环境配置、第一个可跑通的 Demo（无需 GPU / Blender / 数据集） |
| [architecture.md](architecture.md) | 模块划分、数据流、设计取舍（为什么 GT 隔离、为什么 numpy 渲染后端） |
| [task_schema.md](task_schema.md) | Task / ReplayTrace JSON Schema、字段语义、GT 泄漏规则 |
| [agent_adapter.md](agent_adapter.md) | Agent 接口、四类适配器、接入第三方 Agent / MCP / SDK |
| [dataset_guide.md](dataset_guide.md) | 数据集目录、资产格式、清单与划分、数据集制作流程 |
| [ground_truth_guide.md](ground_truth_guide.md) | GT 标注规范、Synthetic / Real-world / Pseudo GT 的区别、质检清单 |
| [evaluation_metrics.md](evaluation_metrics.md) | 指标定义（公式）、计算口径、边界情况、评价规范 |
| [replay_guide.md](replay_guide.md) | 轨迹记录、三种重放模式、确定性分级、可视化与报告 |
| [custom_benchmark.md](custom_benchmark.md) | 自定义任务 / 评测器 / Agent / 排行榜接入 |
| [reproduce.md](reproduce.md) | 完整实验复现教程（从干净环境到发布结果） |
| [faq.md](faq.md) | 常见问题排查 |

## 状态（V1.0 开发进度）

| 板块 | 状态 |
| --- | --- |
| 统一 Task Schema + JSON Schema 校验 + GT 隔离 | ✅ 已实现 |
| Benchmark Runner / 三种运行模式 / 超时 / 失败隔离 / 断点续跑 | ✅ 已实现 |
| Agent Adapter（Python 对象/函数、SDK、MCP、VLM）与统一工具协议 | ✅ 已实现 |
| 生产任务 Evaluator（structured / repair / optimization / material / scene / engineering / creation / grand_challenge） | ✅ 已实现（21 个任务的专用 Evaluator + 旧版通用 Evaluator） |
| 统一指标（Region IoU、P/R/F1、Boundary F1、材料 MAE/RMSE、PSNR/SSIM/LPIPS、UMR、OSR、TCR、RSR、覆盖率、View Efficiency、置信区间） | ✅ 已实现 |
| Exact Replay / Agent Replay / Cross-Agent Replay + 轨迹 Schema | ✅ 已实现 |
| 报告（JSON / Markdown / CSV）、可视化数据、Leaderboard、综合评分 | ✅ 已实现 |
| Baseline：Random / Rule-based / Single-step VLM / Multi-step VLM / Closed-loop | ✅ 已实现 |
| 测试（单元 / 集成 / 端到端）与 CI | ✅ 206 个测试通过（CI 先确定性生成资产再跑测试），GitHub Actions 双平台 |
| **生产任务集（P01–P16 / G01–G05）** | ✅ 21 个复合任务 + 16 个生产资产 + 隐藏故障变体（[task_matrix.md](task_matrix.md)） |
| **Benchmark Dataset（外部真实资产集）** | ⏳ **待下载后登记**（仓库内仅有可重建的合成生产资产） |
| 真实资产的人工 GT 标注 | ⏳ 待数据集到位后进行 |
| Novel Lighting 的大规模 LPIPS 评测 | ⏳ 需要 `[lpips]` 依赖（torch），当前 CI 不安装 |
| 综合评分的正式权重 | ⏳ provisional，需由实验确定后发布 |

## 与开发清单的对应关系

| 开发清单章节 | 落点 |
| --- | --- |
| §1.1 Benchmark 核心架构 | `src/gsblender_benchmark/core/runner.py`、`session.py`、`registry.py` |
| §1.2 统一任务描述格式 | `core/task.py`、`core/validation.py`、`schemas/task.schema.json` |
| §1.3 Agent 适配接口 | `agents/base.py`、`agents/adapters.py` |
| §2 Understanding | `evaluators/gaussian/selection.py`、`evaluators/region/consistency.py` |
| §3 Editing | `evaluators/gaussian/selection.py`（GeometryEdit / EditingSafety）、`evaluators/material/edit.py`（MaterialEdit） |
| §4 Reconstruction | `evaluators/material/edit.py`、`evaluators/rendering/quality.py` |
| §5 Autonomous | `evaluators/autonomous/tasks.py` |
| 生产任务 P01–P16 / G01–G05 | `docs/task_matrix.md`、`evaluators/production/` |
| §6 统一指标 | `evaluators/metrics.py` |
| §7 Agent Replay | `replay/` |
| §8 数据集 | `benchmark/datasets/`、`datasets/loader.py` |
| §9 报告与排行榜 | `reports/` |
| §10 工程质量与开源 | `tests/`、`.github/workflows/tests.yml`、`scripts/` |
| §11 Baseline | `agents/random_agent.py`、`agents/rule_based.py`、`agents/vlm.py` |
| §12 路线图 | Phase 1/2/3 的代码能力已就位；Phase 4（数据集发布）待数据到位 |
| §13 目录结构 | 见 `architecture.md`（与清单一致，额外把任务 JSON 放在 `benchmark/tasks/`） |
| §14 发布清单 | 见本文档「状态」表 |
