# 完整实验复现教程

目标：从一台干净机器开始，得到可以直接贴进论文的结果表与可分享的 Replay。

## 0. 准备

```bash
git clone https://github.com/SaltGardenia/GSBlender-Benchmark.git
cd GSBlender-Benchmark
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,lpips]"                        # 需要 LPIPS 时才装 lpips（含 torch）
```

固定硬件与软件：

```bash
python -c "from gsblender_benchmark.core.runner import collect_environment; import json; print(json.dumps(collect_environment(), indent=2))"
```

Runner 会把同样的信息写进每次运行的 `environment.json`。

## 1. 数据

- **demo / 冒烟**：`python scripts/generate_production_data.py --scan`
- **正式数据集**：按 `docs/dataset_guide.md` 放入目录并在 `asset_library.json` 登记，然后：

```bash
python scripts/validate_dataset.py --strict
```

## 2. 选定评测协议（写进配置，不要临场改）

```yaml
# configs/benchmark/full_test.yaml
run:
  mode: full
  split: test            # 冻结的 test 划分
  task_timeout_s: 600
  max_tool_calls: 40
  renderer: gsblender    # 正式结果请用 IRGS，并固定 renderer/samples/exposure
  seed: 0
agent:
  type: multi-step-vlm
  model: <model-version>
```

必须固定的项：Benchmark 版本、数据集版本、渲染器与采样配置、曝光与色彩管理、
Agent 模型版本与推理参数、超时与预算。这些都会写进 `manifest.json` 与报告。

## 3. 运行

```bash
gsbench run --config configs/benchmark/full_test.yaml --report
```

- 中断后重跑同一条命令即断点续跑（`resume: true`，指纹与环境一致才复用）；
- 单个任务超时/崩溃不会中断整体，结果里标记 `timeout` / `failed`；
- 数据集缺失的任务标记 `skipped`，报告单列。

多次实验（多个种子）建议用不同的 `run_name`：

```bash
for seed in 0 1 2; do
  gsbench run --config configs/benchmark/full_test.yaml --run-name "multi-step-seed$seed" --report
done
```

## 4. 生成报告与汇总

```bash
gsbench report runs/multi-step-seed0 --output-dir reports
```

得到 `summary.json` / `report.md` / `tasks.csv` / `metrics.csv` / `summary.txt`。
多个种子的结果合并：把多个 run 的 `results/*.json` 放进同一目录即可（或自行汇总 `metrics.csv`），
报告会给出每个指标的均值、标准差与 95% CI。

## 5. Replay 验证

```bash
# 挑一次成功运行做 Exact Replay
gsbench replay runs/multi-step-seed0/traces/<task_id>.json --report out/replay.md
# 失败案例：直接打开报告里的 trace 链接，或
gsbench compare trace_a.json trace_b.json
```

`consistency=strict` 说明评测环境与工具执行完全可复现；`tolerant` 说明指标在容差内；
`incomparable` 说明初始资产或渲染器不一致（需要检查数据集哈希）。

## 6. 发布结果

```bash
gsbench leaderboard --ingest reports/*/summary.json --benchmark-version 1.0.0 --out leaderboard.md
```

排行榜条目必须来自同一 `benchmark_version` + `dataset_version` + `evaluation_mode`。

## 7. 常见复现失败原因

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 重放 `incomparable` | 资产哈希不同 / 渲染器不同 | 核对数据集版本与 `renderer` 配置 |
| 指标差异大 | GPU 渲染非确定性、采样数不同 | 固定 `render_settings`，或用 CPU 渲染核对 |
| 任务全部 `skipped` | 资产未下载 | `python scripts/validate_dataset.py` 查看 |
| 分数为 `nan` | 评测器不适用（缺 GT） | 报告「跳过」列；或补 GT |
| 新任务直接失败 | 缺少 `expected_material` / `read_only` 配置 | 参考 `docs/task_schema.md` |
