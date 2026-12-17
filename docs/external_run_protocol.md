# 外部运行评测协议（External Run Protocol）

本文定义 Benchmark 如何评测一个**不是由 `BenchmarkRunner` 自己跑出来**的 Agent 运行，
例如 Harness GUI → in-process GSBlender 的 `run_dir`。目标是把“执行工具”和“评测证据”
分开：Benchmark 只消费运行产物，不重放、不重渲染、不改资产。

## 1. 输入目录

```
<run_dir>/
  run_report.json                         # 必需：状态、summary、final_output
  trace.jsonl                             # 推荐：tool_execution / recovery / ...
  final_asset.npz                         # 可选：GSBlender 风格最终资产
  final_asset.gsblender.regions.json      # 可选：区域 sidecar
  deliverables/                           # 可选：落盘交付物
```

`run_report.json` 最少包含：

```json
{
  "task_id": "g01_scan_to_editable_asset_gs",
  "status": "terminated",
  "summary": {"tool_calls": 19, "duration_s": 132.7, "tokens_in": 72178, "tokens_out": 13791},
  "final_output": {"deliverables": {"materials": {}, "report": {}}}
}
```

`trace.jsonl` 的第一行是 header，其余是 `{"type": "event", ...}`。外部桥只读：

| event_type | 用途 |
| --- | --- |
| `tool_execution` | 调用记录、成功/失败、版本、阶段 |
| `asset_observation` | 观察次数 |
| `recovery` / `retry` | 可恢复失败与恢复次数 |

## 2. 资产交换

GSBlender 资产用 `position`，Benchmark 内部用 `xyz`；GSBlender 的 SH 拆成
`sh_dc` + `sh_rest`，Benchmark 用 `sh`。转换集中在
`gsblender_benchmark.core.exchange`：

* `load_external_asset()`：`position -> xyz`、SH 拼接、sidecar 区域；
* `merge_ground_truth()`：从原始 Benchmark 资产按行合并 `*_gt`；
* `export_external_asset()`：反向导出，默认不写 GT。

**行对齐是硬约束**：`N` 与 `xyz` 必须逐行一致（默认 `atol=1e-6`），否则
`asset_alignment_failed`，任务不可评，不允许“差不多”地错位打分。

最终资产本身没有 `*_gt`，所以 GT 必须从原始资产补；sidecar 的区域只是
Agent 编辑后的区域标注（非 GT）。

## 3. 证据等级

| 等级 | 证据 | 评分 |
| --- | --- | --- |
| `E3` | 最终资产 + GT + 轨迹 + 必需交付物齐全 | `evaluated` |
| `E2` | 最终资产 + GT + 轨迹（交付物不完整） | `partial` |
| `E1` | 交付物 + 轨迹（没有最终资产） | `partial` |
| `E0` | 没有可用证据 | `not_evaluable`，`score=null` |

`not_evaluable` 不是 0 分；报告必须给出原因（`missing_final_asset` /
`asset_alignment_failed` / `missing_ground_truth` / `no_evidence`）。

## 4. 交付物协议

交付物有三种来源，报告必须分开统计：

| kind | 来源 | 是否算显式交付 |
| --- | --- | --- |
| `protocol` | Agent 调用 `publish_deliverable` | 是 |
| `harness_final_output` | Harness 从最终输出整理 | 否（legacy） |
| `harness_auto` | Harness 自动附加的 `history` / `report` | 否 |
| `asset_derived` | 从最终资产 sidecar 派生 | 否（降级，分数有上限） |

任务 `input.deliverables` 声明 required 名称；评测器只把 `protocol`（或任务显式允许
的 legacy）算作满足 required。`benchmark/deliverables/registry.json` 是唯一的
名称/类型/别名注册表。

## 5. 硬门槛

任务可在 `evaluation.options.evidence` 声明：

```json
{
  "mode": "hybrid",
  "require_asset_change": true,
  "require_target_coverage": true,
  "require_no_protected_change": true,
  "require_deliverable_protocol": true,
  "require_stages": true,
  "target_coverage_threshold": 0.2
}
```

未满足时写入 `hard_gates`，并按 `*_score_cap` 压分：

| 门槛 | 默认分数上限 |
| --- | --- |
| 空操作（无资产变化） | 0.2 |
| 目标覆盖不足 | 0.2 |
| 保护区域被改 | 0.0 |
| 显式交付不完整 | 0.6 |
| 阶段证据缺失 | 0.6 |

没有声明 `evidence` 的旧任务不会启用这些门槛，只把证据写进 `metrics.evidence`，
保持向后兼容。

## 6. CLI

```bash
python scripts/evaluate_external_run.py \
  --task benchmark/tasks/grand_challenge/g01_scan_to_editable_asset.json \
  --run-dir EXP2/runs/gs_gui_v9/gui_20261217_035732 \
  --asset-library benchmark/datasets/asset_library.json \
  --contract contracts/gsblender-0.7.1.json \
  --profile gsblender-311 \
  --out reports/exp2/g01.json
```

退出码：

* `0`：成功评测（分数可以是 0）；
* `2`：`not_evaluable`；
* `3`：`evaluator_error`；
* `1`：输入/IO 错误。

## 7. 不可做的事

* 不重放工具、不重渲染、不改资产；需要重渲染走 Replay，并标记 `re-rendered=true`；
* 不把 `terminated` 直接映射成 0 分；先看证据，再看评测；
* 不把 Harness acceptance 当作 Benchmark `S_total`；
* 不把不同 `toolset_profile` / `contract_hash` / `asset_hash` 的分数合并榜单。
