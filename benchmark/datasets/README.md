"""数据集占位目录说明。

本仓库**不包含** Benchmark 数据（体量大、许可各异）。仓库只提供：

* ``asset_library.json`` —— asset_id → 资产路径的注册表；
* ``manifests/dataset_manifest.json`` —— 数据集版本、子集、许可证与更新记录；
* ``splits/splits.json`` —— train/val/test 划分与 holdout 标记；
* ``annotations/`` —— 任务定义（JSON），每个文件一个或多个任务；
* ``synthetic`` / ``real_world`` —— 下载后的资产放在这里（已被 ``.gitignore`` 忽略）。

## 目录约定

```
benchmark/datasets/
├── asset_library.json
├── manifests/dataset_manifest.json
├── splits/splits.json
├── annotations/{easy,medium,hard,...}.json
├── synthetic/{3dgs,2dgs}/<asset_id>/asset.npz (+ .meta.json / .blend 可选)
└── real_world/{3dgs,2dgs}/<asset_id>/asset.npz
```

## 资产格式（``asset.npz``）

必需：``xyz`` (N,3), ``opacity`` (N)
可选：``scale``, ``rotation``, ``sh``, ``normal``, ``albedo``, ``roughness``, ``metallic``
GT（仅 Evaluator 可见）：所有以 ``_gt`` 结尾的数组，如 ``object_ids_gt``、
``component_ids_gt``、``material_region_ids_gt``、``albedo_gt``、``roughness_gt``、
``metallic_gt``、``normal_gt``、``visible_gt``、``region_names_gt``。

Agent 可见的语义标签使用不带后缀的 ``region_ids`` + ``region_names``。

## 下载后如何接入

1. 把资产放进上面的目录（或任意路径）；
2. 在 ``asset_library.json`` 里登记 ``{"asset_id": ..., "path": "...", "representation": "3DGS"}``；
   若放在约定目录，也可以直接运行 ``python scripts/generate_production_data.py --scan`` 自动登记；
3. 运行 ``python scripts/validate_dataset.py`` 检查资产与 GT 标注质量；
4. 运行 ``python scripts/run_benchmark.py --split test --agent configs/agents/rule_based.yaml``。
"""
