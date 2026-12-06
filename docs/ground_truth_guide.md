# Ground Truth 标注指南

## 1. 三类 GT

| 类型 | 来源 | 用途 | 注意 |
| --- | --- | --- | --- |
| **Synthetic GT** | 程序化生成的资产，几何/材质/光照参数精确已知 | 材料重建、物理一致性、Novel Lighting | 必须记录生成参数与随机种子 |
| **Real-world Annotation** | 人工标注 + 测量（分光测色仪、卡尺等）或其他可靠手段 | 真实资产的所有类别 | 记录标注者、工具、主观部分的一致性（如双人标注 + 仲裁） |
| **Pseudo GT** | 由其他算法产生（分割模型、单视角反照率估计等） | 只能用于对照实验 | **不能**当作真实 GT 发布；必须在 `dataset_manifest.json` 中标注 |

任务里的 `ground_truth` 与资产里的 `*_gt` 数组都属于前两类；Pseudo GT 建议单独放
`pseudo_gt/` 目录并在清单里标明，默认不参与排行榜。

## 2. 标注内容

| 标注 | 资产数组 | 说明 |
| --- | --- | --- |
| 物体 ID | `object_ids_gt` | 同一物体（含所有组件）一个 ID |
| 组件 ID | `component_ids_gt` | 可独立操作的部件（把手、盖子、底座） |
| 材质区域 ID | `material_region_ids_gt` + `region_names_gt` | 区域名必须语义化（`handle`、`table_top`） |
| 材质参数 | `albedo_gt` / `roughness_gt` / `metallic_gt` | 参数化表示须写明（如 roughness 是否为感知粗糙度） |
| 法线 | `normal_gt` | 2DGS 圆盘法线与渲染法线一致 |
| 可见性 | `visible_gt` | 在多视角遮罩下是否有贡献 |
| 表面邻接 | 任务 `ground_truth.adjacency` | `[[a, b, true], ...]` |
| 多视角 2D Mask | 任务 `ground_truth.observations` | 每视角 `{camera, mask}` |
| 标准相机内外参 | 任务 `input.camera` / 资产 `meta.views` | 内参 `focal`，外参 `position/target/up` |
| 标准环境光 | 任务 `input.lighting` | 曝光、色彩管理必须固定 |
| 标准渲染 | 任务 `ground_truth.rendered_images` | 固定渲染器版本、采样、分辨率 |

## 3. 标注规则（材质区域）

1. **区域以可操作性划分**：Agent 能作为整体修改的部件就是一个区域（把手、壶身）；
2. **边界 Gaussian 归属唯一**：不允许一个 Gaussian 同时属于两个材质区域；
   过渡区域要么划给主体，要么显式建一个 `transition` 区域；
3. **区域名可读**：Agent 可见 `region_names`，名字要能对应到自然语言描述；
4. **不泄露语义**：不要把材质类型写进 Agent 可见的名字（例如用 `handle` 而不是 `metal_handle`），
   否则材质识别任务会退化成字符串匹配；材质类型信息只放在 GT 里；
5. **覆盖所有可见 Gaussian**：除背景外不应有未标注 Gaussian，覆盖率低于 50% 会在质检中报警。

## 4. 材质参数 GT

- 记录参数表示：例如 Principled BSDF 的 `Base Color` / `Roughness` / `Metallic`；
- 合成数据：直接从生成脚本写回，确保 `albedo_gt` 与 `albedo` 一致（生产资产 `production_assets.py` 就是这样生成的）；
- 真实数据：写明测量方式；同一材质多处采样取均值，并用 `albedo_gt_std` 之类的扩展数组记录方差；
- 不允许把渲染拟合结果直接当 GT（那是 Pseudo GT）。

## 5. 质检清单

```bash
python scripts/validate_dataset.py
```

自动检查（`datasets.loader.check_ground_truth_quality`）：

- [ ] 存在 `xyz`、`opacity`；
- [ ] `opacity/roughness/metallic/albedo` 在 `[0,1]`；
- [ ] 存在 GT 数组；
- [ ] 区域 ID 与区域名数量一致、无重复名、无空区域；
- [ ] 区域覆盖率 ≥ 50%。

人工检查：

- [ ] 随机抽 20 个 Gaussian 检查区域归属；
- [ ] 边界区域在三个视角下视觉一致（多视角一致性）；
- [ ] 材质参数与视觉感受一致（例如金属把手 high metallic、低 roughness）；
- [ ] 同一材质在不同资产的参数分布在合理范围；
- [ ] 未见材质集里确实没有与训练集相同的材质。

## 6. 版本与变更

- GT 修正属于**数据集变更**，必须升版本并写 `changelog`；
- 已发布 test 集冻结后不再修改 GT；若发现错误，记录为已知问题并在下个版本修正；
- 历史上一次运行对应的 GT 版本必须能从 `dataset_version` 追溯（报告与轨迹里都有）。
