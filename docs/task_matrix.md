# 生产任务矩阵（GSBlender Production Benchmark）

GSBlender Benchmark 评测的不是「能不能调用一个 3DGS 编辑工具」，而是
**能否把真实的 3DGS 扫描资产加工成符合交付要求、可继续编辑的 Blender 资产**。

因此每一个任务都是**复合任务**：包含多个相互依赖的编辑操作，有明确的交付物、质量约束与
验收门槛，**不可能通过一次工具调用完成**。任务文件里 `ground_truth.min_tool_calls >= 2`
由校验器强制检查。

## 1. 任务矩阵

| ID | 任务 | 类别 | 难度 | 资产 | 评测器 | 工具预算 |
| --- | --- | --- | --- | --- | --- | --- |
| P01 | 扫描物体的 CAD 级组件分解 | structured | S | `prod_drill` | `component_decomposition` | 24 |
| P02 | 多组件物体的可编辑性改造 | structured | S | `prod_chair` | `editable_asset` | 24 |
| P03 | 机械装配关系恢复与爆炸图生成 | structured | S | `prod_pump` | `assembly_relations` | 28 |
| P04 | 扫描资产缺陷自动修复 | repair | S | `prod_lamp_scan` | `repair` | 30 |
| P05 | 多视角资产完整性修复 | repair | A | `prod_cup_partial` | `completeness_repair` | 24 |
| P06 | 资产轻量化与性能优化 | optimization | A | `prod_mug_dense` | `lightweighting` | 20 |
| P07 | 复杂多材料物体的完整 PBR 重建 | material | S | `prod_coffee` | `material_reconstruction_production` | 28 |
| P08 | 指定区域材料替换与风格迁移 | material | A | `prod_headphones` | `material_swap` | 30 |
| P09 | 复杂反射材料重建与异常修复 | material | S | `prod_kettle` | `reflection_repair` | 30 |
| P10 | 跨资产材料统一 | material | S | `prod_brand_batch` | `material_unification` | 30 |
| P11 | 电商级产品展示场景 | scene | A | `prod_toaster` | `product_scene` | 30 |
| P12 | 多场景、多光照资产适配 | scene | A | `prod_thermos` | `multi_scene` | 30 |
| P13 | 3DGS 资产的多平台交付 | engineering | A | `prod_handoff` | `delivery` | 24 |
| P14 | 可交互产品动画制作 | creation | S | `prod_speaker_anim` | `product_animation` | 30 |
| P15 | 基于参考设计图的外观改造 | creation | S | `prod_headphones_ref` | `reference_redesign` | 30 |
| P16 | 多版本产品设计与资产管理 | engineering | A | `prod_lamp_versions` | `versioning` | 32 |
| G01 | 完整扫描资产 → 可编辑产品资产 | grand_challenge | S | `prod_lamp_scan` | `production_grand_challenge` | 48 |
| G02 | 产品改款（参考图 + 多版本 + 场景） | grand_challenge | S | `prod_toaster` | `production_grand_challenge` | 44 |
| G03 | 机械拆解与动态展示动画 | grand_challenge | S | `prod_pump` | `production_grand_challenge` | 48 |
| G04 | 多资产品牌材料统一 | grand_challenge | S | `prod_brand_batch` | `production_grand_challenge` | 48 |
| G05 | 资产审查与自动修复 | grand_challenge | S | `prod_lamp_scan` | `quality_audit` | 32 |

难度：`A` = Advanced，`S` = Specialist。

## 2. 生产资产

全部资产都在仓库内按固定种子生成（`scripts/generate_production_data.py`），带精确 GT：

| 资产 | 产品 | 组件 | 关键 GT |
| --- | --- | --- | --- |
| `prod_drill` | 电钻 | 外壳 / 握把 / 电池 / 扳机 / 夹头 / 装饰环 / 按钮 / 螺丝 ×2 | 多材料握把（塑料 + 橡胶），旋转轴，细螺丝 |
| `prod_chair` | 椅子 | 座面 / 靠背 / 扶手 ×2 / 椅腿 ×4 | 铰链式靠背 Pivot（face_min） |
| `prod_pump` | 小型泵 | 壳体 / 端盖 / 螺栓 ×4 / 密封圈 | 带类型的连接（screw / thread / press_fit） |
| `prod_lamp_scan` | 台灯（扫描） | 底座 / 立柱 / 灯臂 / 灯罩 / 开关 / 天线 | `artifact_gt`（飞点/重影/法线翻转）、`preserve_gt`（细天线/透明罩） |
| `prod_cup_partial` | 杯子（缺视角） | 杯身 / 把手 | 可见性 GT + 三类缺失区域 |
| `prod_mug_dense` | 高密度杯子 | 杯身 / 把手 / 杯口高光边 | 每件 Gaussian 数 + 轮廓敏感区 |
| `prod_coffee` | 咖啡机 | 外壳 / 按钮 / 底座 / 水箱 / 装饰件 | 6 个材料区域，外壳含喷漆段与裸金属段 |
| `prod_headphones` | 耳机 | 头梁 / 外壳 ×2 / 转轴 / 耳垫 ×2 | 可换色外壳 + 受保护金属转轴 |
| `prod_kettle` | 金属水壶 | 壶身 / 壶盖 / 壶嘴 / 装饰环 | 两段金属材质 + `broken_normals_gt` |
| `prod_brand_batch` | 品牌系列 | 耳机 ×3 件 / 音箱 ×3 件 / 台灯 ×3 件 | 品牌材料族（塑料 / 金属 / 橡胶） |
| `prod_toaster` | 烤面包机 | 机身 / 槽口 / 旋钮 / 压杆 / 底座 / 装饰条 | 场景任务的主视觉主体 |
| `prod_thermos` | 保温瓶 | 瓶身 / 瓶盖 / 装饰环 | 三种场景共用同一材质 |
| `prod_handoff` | 交付台灯 | 底座 / 灯臂 / 灯头 / 灯泡 | 组件、材质、单位、坐标系元数据 |
| `prod_speaker_anim` | 智能音箱 | 机身 / 旋钮 / 翻盖 / 指示灯 / 脚垫 | 运动轴与 Pivot（可动画部件） |
| `prod_headphones_ref` | 参考改款耳机 | 同 `prod_headphones` | 参考图 `reference.npz` |
| `prod_lamp_versions` | 多版本台灯 | 底座 / 灯杆 / 灯罩 / 开关 | 版本共享材料 / 差异材料 |

## 3. 隐藏故障变体

每个任务都可以在多种「不确定性」下重复评测（开发清单 §十一）。变体只改**可观测输入**，
GT 结构保持已知；`benchmark/tasks/` 里的主任务是 `clean` 版本，变体通过同一 spec 的 `asset_id`
切换（`<asset>__<variant>`）。

| 变体 | 含义 | 当前覆盖 |
| --- | --- | --- |
| `clean` | 干净资产，测基础工作流 | 全部 21 个任务 |
| `noisy` | 扫描噪声 + 离群飞点 + 重影 | `prod_drill` / `prod_lamp_scan` / `prod_kettle` |
| `incomplete` | 局部缺失 / 未观察区域 | `prod_lamp_scan` |
| `ambiguous` | 组件粘连、材料近似 | `prod_drill` / `prod_coffee` / `prod_headphones` |
| `corrupted` | 错误初始分割、错误 Pivot | `prod_drill` / `prod_chair` / `prod_pump` / `prod_coffee` / `prod_kettle` |
| `adversarial` | 细长结构 + 透明零件诱导误删 | `prod_drill` / `prod_lamp_scan` |

`benchmark/datasets/splits/splits.json` 的 `test` 列出主资产与变体，`holdout` 标记从未见物体
/ 未见材料 / 未见光照 / 未见视角四个维度，报告里会按这些维度单独汇报。

## 4. 验收：五维 + 两个贯穿维度

| 维度 | 核心问题 | 主要指标 |
| --- | --- | --- |
| `structural_quality` | 资产结构是否正确 | Component IoU / ARI / Hierarchy F1 / Pivot Error |
| `visual_quality` | 外观是否达到要求 | 渲染一致性、轮廓保持、PSNR / SSIM |
| `physical_quality` | 材料和光照是否正确 | 材料 MAE、Novel Lighting 一致性、BRDF 合法性 |
| `editability` | 是否真正可编辑 | 独立变换成功、Pivot 精度、装配/版本可回退 |
| `production_quality` | 是否达到交付标准 | 交付物完整度、元数据、报告质量 |
| `modification_scope_accuracy` | 是否只改了被授权的对象 | 越权修改率（MPR） |
| `recovery_reproducibility` | 出错能否恢复、结果能否重放 | Recovery Rate、Exact Replay 一致性 |

每个任务用自己的 evaluator 计算领域指标，再通过
`evaluators/production/common.py::assemble` 汇总成上述维度，并写出**硬性门槛**结论
（`evaluation.options.hard_gates` / 阶段门槛）。门槛未通过时分数被压到门槛惩罚以下，
即使渲染图再好看也拿不到完整交付分。

## 5. 文件布局

```
benchmark/tasks/
├── structured/       P01–P03
├── repair/           P04–P05
├── optimization/     P06
├── material/         P07–P10
├── scene/            P11–P12
├── engineering/      P13, P16
├── creation/         P14–P15
└── grand_challenge/  G01–G05
```

任务 JSON **不手写**：`scripts/generate_production_tasks.py` 从对应的合成资产里读出 GT
（组件标签、材料参数、层级、连接类型、Pivot）再写出文件，保证资产改了 GT 跟着改。
