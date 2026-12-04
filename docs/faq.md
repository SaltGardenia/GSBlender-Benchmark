# 常见问题排查

## 安装与导入

**`ModuleNotFoundError: gsblender_benchmark`**
用 `pip install -e .`（可编辑安装），或运行脚本时设置 `PYTHONPATH=src`。

**`ImportError: attempted relative import beyond top-level package`**
这是早期版本的循环导入问题；请确认包目录结构与仓库一致（`src/gsblender_benchmark/...`）。

**没有安装 `jsonschema`**
会自动退化为内置轻量校验器（结构 + 语义检查）。需要完整的 draft 2020-12 校验时
`pip install -e ".[schema]"`。

## 运行

**任务全部被 `skipped`**
资产没下载或路径不对。运行 `python scripts/validate_dataset.py` 查看每个 asset 的状态；
`asset_library.json` 里的相对路径是相对仓库根目录的。

**任务 `timeout`**
默认单任务超时 300s（`RunConfig.task_timeout_s`），任务可覆盖 `constraints.time_limit_s`。
Windows 下超时用 `sys.settrace` 实现，只能打断 Python 代码与阻塞调用；纯 C 扩展的
`while True` 需要改用任务级 `time_limit_s` 或外部进程隔离。

**Agent 一直循环**
`capabilities.max_rounds` 默认 32，且不超过「工具调用预算 + 1」。设置任务的
`constraints.max_tool_calls` 或 `RunConfig.max_tool_calls`。

**工具调用被拒（`PermissionDenied`）**
检查任务 `constraints.allowed_tools` / `forbidden_tools` / `read_only`。
注意：理解类任务通常是 `read_only: true`，写工具必然被拒。

**`BudgetExceeded`**
工具调用次数、观察次数、成本或截止时间超限。观察类工具（`render_view`/`observe`）
每个都消耗一次观察预算。

## 评测

**分数是 `nan`**
评测器返回 `skipped`（通常是缺 GT 或依赖缺失），报告中会写明原因。

**`MetricUnavailable`**
LPIPS 需要 `pip install -e ".[lpips]"`（装 torch）。没有依赖时评测器会标记该项不可用，
而不是伪造一个分数。

**UMR 不为 0 但我觉得只改了目标区域**
检查：
1. 是否修改了 `xyz`/`scale`（几何变化也算修改）；
2. 是否新增/删除 Gaussian（结构变化会让整体掩码为 True）；
3. `non_target_regions` 是否配置正确（未配置时默认没有非目标区域，UMR 恒为 0）。

**边界 F1 报错**
需要 `coords`。`region_boundary` 评测器会自动传入资产坐标；手写测试时记得传。

## Replay

**`trace does not embed the task definition`**
轨迹里没有 `task`/`scoring_task`。用 Runner 生成的轨迹（`runs/<run>/traces/*.json`）即可。

**重放 `incomparable`**
初始资产哈希或渲染器名不一致。检查数据集版本与 `run.renderer` 配置。

**重放 `tolerant` 而不是 `strict`**
正常现象：GPU 渲染、外部 API 都会引入非确定性。报告里会列出每个漂移步骤。

## 数据集

**`holdout ... must belong to the test split`**
`splits.json` 的 `holdout` 里列出的资产必须同时出现在 `test` 中。

**`asset ... appears in both train and test`**
按物体实例划分：同一资产只能在一个 split。

**质检报 `region labels cover only X%`**
GT 区域标注覆盖率不足，补齐后再发布。

## 贡献

```bash
python -m ruff check src tests scripts examples
python -m pytest -q
```

两者都必须通过。新增评测器/指标请同时补单测（见 `tests/unit/test_metrics.py` 与
`tests/unit/test_evaluators.py` 的写法）。
