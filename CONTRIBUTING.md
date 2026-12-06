# 贡献指南

## 开发流程

1. 从 `dev` 拉分支：`git switch -c feat/<scope> dev`；
2. 改动 + 测试 + lint；
3. 提交信息遵循 Conventional Commits（`feat:` / `fix:` / `docs:` / `chore:` …），
   PR 标题会被 `pr-labels` workflow 校验并按类型打标签；
4. 向 `dev` 提 PR。`dev` 是集成分支，release-please 会在 `dev` 上累积版本 PR。

## 本地检查

```bash
pip install -e ".[dev]"
python -m ruff check src tests scripts examples
python -m pytest -q
python scripts/generate_production_data.py --scan && python scripts/validate_dataset.py && python scripts/validate_dataset.py
```

## 可以贡献什么

- 新任务（`benchmark/tasks/<category>/`）或新数据集子集（附清单与划分）；
- 新评测器 / 新指标（请附单测，验证手算可得的小例子）；
- 新 Agent 适配器或 Baseline（请附配置与结果）；
- 文档修正。

## 代码约定

- 核心路径只依赖 numpy（不在 import 期引入 torch / bpy）；
- 评测器只读，不得修改资产，不得把 GT 写进 `details`；
- 所有随机性必须使用任务种子或显式传入的 seed；
- 新增抽象时优先复用 `core/registry.py` 注册，而不是改 Runner。

## 报告问题

请附上：运行命令、`runs/<run>/environment.json`、失败任务的 `traces/<task_id>.json`（可去除 `scoring_task`）。
