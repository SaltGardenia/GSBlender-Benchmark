# 快速开始

本文档带你从零跑到第一个完整评测闭环。**不需要 GPU、不需要 Blender、不需要下载数据集**——
仓库内置的 16 个生产合成资产（带精确 GT）会在需要时自动生成。

## 1. 环境要求

| 项 | 要求 |
| --- | --- |
| Python | ≥ 3.10（CI 覆盖 3.10 / 3.12） |
| 操作系统 | Linux / macOS / Windows（Windows 的超时控制实现见 `core/runner.py::timeout_guard`） |
| 依赖 | `numpy`、`pyyaml`（核心）；`jsonschema`、`pytest`、`ruff`（开发）；`torch`+`lpips`（仅 LPIPS 指标） |
| 可选 | Blender ≥ 4.x 与 GSBlender（只在使用 `renderer: gsblender` 时需要） |

## 2. 安装

```bash
git clone https://github.com/SaltGardenia/GSBlender-Benchmark.git
cd GSBlender-Benchmark

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -e ".[dev]"        # 核心 + 开发依赖
# 需要 LPIPS 指标时：
# pip install -e ".[lpips]"
```

可选：配置代理（中国大陆网络环境）：

```bash
# Git Bash
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
# PowerShell
$env:https_proxy="http://127.0.0.1:7897"
```

## 3. 生成生产资产

```bash
python scripts/generate_production_data.py --scan
```

生成 21 个生产任务用到的 16 个主资产 + 隐藏故障变体 + P15 参考图（可随时重建，已在 `.gitignore` 中）。
完整清单见 [task_matrix.md](task_matrix.md)。每个资产都带 Agent 可见的 `region_ids`/`region_names`
与仅 Evaluator 可见的 `*_gt` 数组（组件、材料区域、层级、连接、Pivot、伪影标记、可见性）。

任务定义本身也是生成出来的（GT 直接读资产，避免手工抄写出错）：

```bash
python scripts/generate_production_tasks.py
```

## 4. 自检

```bash
python scripts/validate_dataset.py
python -m pytest -q            # 206 个测试，约 17 秒
```

## 5. 跑一次 Benchmark

```bash
# 方式 A：配置文件（test split，rule-based baseline，跑完直接出报告）
python scripts/run_benchmark.py --config configs/benchmark/demo.yaml --report

# 方式 B：只跑结构类任务（P01–P03，第一优先级）
python scripts/run_benchmark.py --tasks benchmark/tasks/structured --agent rule-based --report

# 方式 C：随机 baseline
python scripts/run_benchmark.py --split test --agent configs/agents/random.yaml --report
```

输出：

```
runs/run-YYYYmmdd-HHMMSS/
├── environment.json      # Python / Blender / GSBlender / Renderer / CUDA / GPU
├── manifest.json         # 配置、Agent 信息、评测模式、版本
├── results/<task_id>.json# 单任务结果（含指标与指纹，支持断点续跑）
├── traces/<task_id>.json # ReplayTrace
└── artifacts/<task_id>/  # 渲染图像等
reports/run-.../
├── summary.json  summary.txt  report.md  tasks.csv  metrics.csv
```

## 6. 一键端到端 Demo

```bash
python examples/run_demo.py
```

它会依次执行：生成资产 → Rule-based 与 Random 两个 baseline → 生成报告 → 对一次运行做 Exact Replay，
最后打印重放一致性（`strict` 表示逐条工具调用与最终资产哈希完全一致）。

## 7. 使用命令行

```bash
gsbench run --config configs/benchmark/demo.yaml --report
gsbench report runs/run-20260101-120000 --output-dir reports
gsbench replay runs/.../traces/p01_component_decomposition.json --report out/replay.md
gsbench compare trace_a.json trace_b.json
gsbench leaderboard --ingest reports/demo-rule-based --benchmark-version 1.0.0
gsbench validate
gsbench list tasks|agents|evaluators|metrics|datasets
```

## 8. 接入正式数据集

1. 按 `benchmark/datasets/README.md` 的目录约定放好资产；
2. 在 `benchmark/datasets/asset_library.json` 登记（或 `python scripts/generate_production_data.py --scan` 自动扫描）；
3. `python scripts/validate_dataset.py --strict` 确认 GT 标注质量；
4. 把 `configs/benchmark/full_test.yaml` 里的 `split: test` 保持固定，再运行：

```bash
python scripts/run_benchmark.py --config configs/benchmark/full_test.yaml --report
```

数据集未下载时，缺失资产的任务会被 `on_missing_asset: skip` 跳过，报告里会单列「跳过任务」。

## 9. 下一步

- 想接入自己的 Agent：看 [agent_adapter.md](agent_adapter.md)
- 想理解指标口径：看 [evaluation_metrics.md](evaluation_metrics.md)
- 想复现论文实验：看 [reproduce.md](reproduce.md)
