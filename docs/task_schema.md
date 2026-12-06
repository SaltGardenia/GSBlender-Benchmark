# Task Schema 与 ReplayTrace Schema

两套 Schema 都随包发布（`src/gsblender_benchmark/schemas/`），并有内置轻量校验器作为兜底
（未安装 `jsonschema` 时自动退化为结构检查 + 语义检查）。

## 1. BenchmarkTask

文件位置：`benchmark/tasks/<category>/<name>.json`。一个文件一个任务；一个资产可对应多个任务。

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `task_id` | string | ✅ | 唯一 ID，`^[A-Za-z0-9][A-Za-z0-9_.\-]{2,127}$`，建议 `<category>_<subtask>_<编号>` |
| `category` | enum | ✅ | `structured` / `repair` / `optimization` / `material` / `scene` / `engineering` / `creation` / `grand_challenge`（旧四类会自动映射，见 `core/task.py`） |
| `asset_id` | string | ✅ | 引用 `asset_library.json` 中的资产 |
| `representation` | enum | ✅ | `3DGS` / `2DGS` |
| `difficulty` | enum | | `A`（Advanced）/ `S`（Specialist），默认 `A`；旧 `easy`/`medium`/`hard` 映射到 `A`/`A`/`S` |
| `variant` | enum | | `clean` / `noisy` / `incomplete` / `ambiguous` / `corrupted` / `adversarial`，默认 `clean` |
| `spec_id` | string | | 任务矩阵编号 `P01`–`P16` / `G01`–`G05` |
| `weight` | number ≥ 0 | | 计分权重，默认 1 |
| `version` | string | | 所属 Benchmark 版本，默认 `1.0.0` |
| `evaluation_mode` | enum | | `model` / `agent`，默认 `agent`（两个榜单分开） |
| `seed` | integer | | 随机种子，Runner 会据此固定 Python / NumPy / Torch |
| `tags` | string[] | | 自由标签（用于筛选） |
| `input` | object | ✅ | Agent 可见输入，见下 |
| `constraints` | object | | 允许操作与限制，见下 |
| `expected_output` | object | | 预期输出形态（不含 GT 数值） |
| `evaluation` | object | ✅ | 评测配置，见下 |
| `ground_truth` | object | | **仅 Evaluator 可见** |

### input

| 字段 | 含义 |
| --- | --- |
| `instruction` | 自然语言指令（必填） |
| `images` | 参考图像路径 |
| `camera` | 初始相机 `{position, target, up, focal}` |
| `lighting` | 初始光照；`presets` 为测试光照列表；`required_observations` 用于主动感知评测 |
| 其它 | 任意扩展字段，但**键名不允许命中 GT 词表** |

GT 词表（`core/task.py::LATENT_GT_KEYS`）包括 `albedo`、`metallic`、`roughness`、`answer`、`label`、
`region_id(s)`、`object_id(s)`、`component_id(s)`、`visibility`、`normal_gt`、`depth_gt` 等。
唯一例外是 `expected_material`（编辑任务的目标值），可以放在 `input` 或 `constraints` 下。

```json
"input": {
  "instruction": "将水壶的把手设置为金属材质……",
  "expected_material": {"albedo": [0.72, 0.73, 0.76], "roughness": 0.25, "metallic": 0.95}
}
```

### constraints

| 字段 | 含义 |
| --- | --- |
| `allowed_tools` | 允许调用的工具名；`null` 表示全部 |
| `forbidden_tools` | 显式禁止 |
| `read_only` | 只读任务，写工具会被拒绝 |
| `target_regions` / `non_target_regions` | 目标/非目标 GT 区域名（用于 UMR） |
| `max_tool_calls` / `time_limit_s` / `max_cost` | 预算 |
| `numeric_tolerance` | 判定「发生了变化」的数值容差 |

### evaluation

```json
{
  "evaluator": "material_edit",
  "primary_metric": "material_accuracy",
  "pass_threshold": 0.95,
  "metric_weights": {"material_accuracy": 0.5, "unintended_modification_rate": 0.3},
  "options": {"tolerance": 0.001}
}
```

`evaluator` 必须已在 `EVALUATORS` 注册（`gsbench list evaluators`）。`primary_metric` 决定
「任务是否完成」（Task Completion Rate）与类别分数；`options` 由各评测器自行解释。

### ground_truth 常用结构

```json
"ground_truth": {
  "region_keys": ["handle"],                        // 要预测的区域名
  "regions": {"handle": {"label": "handle"}},       // 区域定义：label 或 indices
  "expected_values": {"roughness": 0.25},           // 期望的具体数值
  "rendered_images": [{"lighting": "studio", "image": "path.npy"}],
  "expected_values": {"count": null}                // null → 评测器现场计算
}
```

资产内的 GT 标签（`region_ids_gt` + `region_names_gt` 等）优先于任务内联定义。

## 2. 校验规则

`TaskValidator` 执行两类检查：

1. **结构**：必填字段、类型、枚举、ID 格式（有 `jsonschema` 时用正式 Schema）；
2. **语义**：
   - GT 泄漏（`input` / `expected_output` 中的 GT 键）；
   - `weight < 0`、未知 category / difficulty / evaluation_mode；
   - 提示（warning）：缺少 `ground_truth`、理解类任务没有 `read_only`、未显式指定 `primary_metric`。

`strict=True`（默认）下第一个非法任务就抛 `ValidationError`；CLI 与数据集加载用 `strict=False`
收集错误并跳过，报告里单列。

## 3. Split

`splits.json`：

```json
{
  "train": ["asset_a"],
  "val": [],
  "test": ["asset_b"],
  "holdout": {"unseen_objects": ["asset_b"], "unseen_lighting": ["asset_b"]}
}
```

规则：同一 `asset_id` 只能出现在一个 split；`holdout` 里的资产必须属于 `test`；`test` 不能为空。
`"test": ["*"]` 表示不划分（仅用于内部调试）。

## 4. ReplayTrace

见 `schemas/replay_trace.schema.json`，字段说明：

| 字段 | 含义 |
| --- | --- |
| `schema_version` | 固定 `replay/v1` |
| `trace_id` / `task_id` | 轨迹 ID / 任务 ID |
| `agent` | `{name, model, framework, capabilities, options}` |
| `environment` | Python / Blender / GSBlender / Renderer / CUDA / GPU / 种子 |
| `initial_state` | `asset_id`、`asset_hash`、数组形状、相机、光照 |
| `events[]` | 见下 |
| `final_state` | 最终 `asset_hash`、版本、材质摘要 |
| `result` | 评测结果（不含 `details`，避免泄漏 GT 信息） |
| `deterministic` | 种子、容差、模式 |
| `task` | Agent 可见任务定义（无 GT） |
| `scoring_task` | 评测用任务定义（含 GT），只给 Replay/Evaluator 用 |

`events[].type` 取值：`observation` / `tool_call` / `material_edit` / `geometry_edit` /
`transaction` / `error` / `recovery` / `final` / `note`。

`events[].status`：`ok` / `failed` / `blocked` / `skipped`。
