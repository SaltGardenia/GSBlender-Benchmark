# 数据集制作指南

## 1. 目录约定

```
benchmark/datasets/
├── asset_library.json              # asset_id → 路径 + 元数据
├── manifests/dataset_manifest.json # 数据集版本、子集、许可证、更新记录
├── splits/splits.json              # train/val/test + holdout
├── annotations/                    # 如需把任务放在数据集目录时使用（默认任务在 benchmark/tasks/）
├── synthetic/{3dgs,2dgs}/<asset_id>/asset.npz (+ .meta.json / .blend)
└── real_world/{3dgs,2dgs}/<asset_id>/asset.npz
```

大文件（`.npz`、`.ply`、`.splat`、`.hdr` 等）被 `.gitignore` 忽略，**只提交清单与标注**。

## 2. 资产格式

`asset.npz`（`np.savez_compressed`）中的数组：

| 数组 | 形状 | Agent 可见 | 说明 |
| --- | --- | --- | --- |
| `xyz` | (N,3) | ✅ | 高斯中心（必需） |
| `opacity` | (N,) | ✅ | 0..1（必需） |
| `scale` | (N,3) | ✅ | 各向异性尺度；2DGS 可为 (N,2) |
| `rotation` | (N,4) | ✅ | 四元数 (w,x,y,z) |
| `sh` | (N,C,3) | ✅ | SH 系数（C = 1/4/9/16） |
| `normal` | (N,3) | ✅ | 2DGS 圆盘法线 |
| `albedo` | (N,3) | ✅ | PBR 基色 |
| `roughness` | (N,) | ✅ | PBR 粗糙度 |
| `metallic` | (N,) | ✅ | PBR 金属度 |
| `region_ids` | (N,) | ✅ | 区域索引（与 `region_names` 对应） |
| `region_names` | (R,) | ✅ | 区域名（与 Gaussian 数量无关） |
| `object_ids_gt` | (N,) | ❌ | 物体级 ID |
| `component_ids_gt` | (N,) | ❌ | 组件级 ID |
| `material_region_ids_gt` | (N,) | ❌ | 材质区域 ID |
| `region_names_gt` | (R,) | ❌ | GT 区域名 |
| `albedo_gt` / `roughness_gt` / `metallic_gt` | 同 PBR | ❌ | 材质 GT |
| `normal_gt` | (N,3) | ❌ | 法线 GT |
| `visible_gt` | (N,) bool | ❌ | 可见性 GT |

约定：

- **所有 GT 数组以 `_gt` 结尾**，工具层与 `AssetView` 会拒绝读取；
- Agent 可见的语义标签用 `region_ids` + `region_names`（不带 `_gt`），
  这样「名字可见、GT 映射不可见」；
- 数值必须落在合法区间：`opacity/roughness/metallic/albedo ∈ [0,1]`；
- 4 元组旋转保持归一化。

可选的 `asset.meta.json`：

```json
{
  "asset_id": "demo_vase",
  "representation": "3DGS",
  "renderer": "numpy",
  "tags": ["synthetic", "multi_material"],
  "views": [{"name": "front", "position": [0,-3,0.6], "target": [0,0,0]}],
  "lighting_presets": [{"name": "studio", "ambient": 0.2, "lights": [...]}]
}
```

`views` / `lighting_presets` 会通过 `list_views` 工具暴露给 Agent（只是候选视角，不含 GT）。

## 3. 登记资产

在 `asset_library.json` 中加入：

```json
{
  "asset_id": "kettle_001",
  "representation": "3DGS",
  "kind": "real_world",
  "path": "benchmark/datasets/real_world/3dgs/kettle_001/asset.npz",
  "renderer": "IRGS",
  "tags": ["real", "kitchen"],
  "license": "CC BY-NC 4.0"
}
```

或者把资产放进约定目录后运行：

```bash
python scripts/generate_demo_data.py --scan --no-generate
```

## 4. 数据集清单与版本

`manifests/dataset_manifest.json`：

```json
{
  "name": "gsblender-benchmark",
  "version": "1.0.0",
  "released": "2026-06-01",
  "license": "CC BY 4.0",
  "frozen_test": true,
  "subsets": [{"name": "synthetic-3dgs", "version": "1.0.0", "representation": "3DGS", "kind": "synthetic", "root": "..."}],
  "changelog": [{"version": "1.0.0", "date": "...", "changes": ["..."]}]
}
```

规则：

- 一旦发布，`test` 划分冻结（`frozen_test: true`），只允许在 `val` 增加新资产；
- 每次更新 `version` 并写 `changelog`；
- Leaderboard 以 `benchmark_version + dataset_version` 为键，不同版本不混排。

## 5. 划分

- **按物体实例划分**：同一个资产（甚至同一物体的不同视角）不能跨 split；
- 至少保留一个真正的 **未见测试集**；
- 用 `holdout` 标注未见物体 / 材质 / 光照 / 视角 / 跨表示：

```json
"holdout": {
  "unseen_objects": ["kettle_007"],
  "unseen_materials": ["velvet_003"],
  "unseen_lighting": ["kettle_007"],
  "unseen_views": ["kettle_007"],
  "cross_representation": ["table_2dgs_002"]
}
```

`check_splits()` 会校验泄漏与 holdout 位置。

## 6. 规模与难度

| 难度 | 场景特征 | 建议 |
| --- | --- | --- |
| Easy | 单物体、≤2 材质、低遮挡 | 2k–20k 高斯 |
| Medium | 多组件、多材质、部分遮挡 | 20k–200k 高斯 |
| Hard | 复杂表面、相似材质、强反射、复杂光照 | ≥200k 高斯 |

另外建议覆盖不同高斯数量等级（small < 10k / medium < 100k / large）与不同视角数量等级
（少视角 3–8 / 中 10–30 / 多 >30）。

## 7. 质检

```bash
python scripts/validate_dataset.py --strict
```

检查内容：

- 任务结构、GT 泄漏、重复 ID；
- split 泄漏与 holdout 位置；
- 资产能否加载、必需数组是否齐全、属性区间是否合法；
- 区域标签覆盖率、空区域、重复区域名；
- 未下载资产会显示为 `SKIP`（不作为失败）。

## 8. 许可证与发布

- 代码与数据集许可证分开声明（`LICENSE` + `dataset_manifest.json.license`）；
- 真实资产需注明来源与许可，禁止再分发的资产只发布标注与脚本；
- 发布时同步更新 `docs/README.md` 的「状态」表。
