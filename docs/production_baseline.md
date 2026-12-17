# 生产资产基线（production smoke v1）

本基线记录 **生产规模 3DGS 资产** 在本仓库无 GPU / 无 Blender 环境下的
`load → convert → edit → render → evaluate` 闭环。它回答两个问题：

1. 生产 PLY 能否被正确读成 Benchmark 资产（行数、SH、opacity/scale 语义）；
2. 已知生产规模下，各阶段的时间与内存量级是多少，哪些指标会先撞墙。

数据来自本机 `data/assets/ply`，**不入库**；聚合结果见
[`benchmark/baselines/production_smoke_v1.json`](../benchmark/baselines/production_smoke_v1.json)。
复现命令：

```bash
python scripts/production_smoke.py --out reports/production_smoke.json
```

## 1. 环境

| 项 | 值 |
| --- | --- |
| 平台 | Windows 11 (10.0.26200) |
| CPU | Intel64 Family 6 Model 183，32 逻辑核 |
| Python | 3.12.10 |
| GPU / Blender | 无 |
| 渲染 | `NumpyRenderer`，48×48，1 sample |
| 资产清单 | `benchmark/datasets/manifests/production_smoke.json` |

## 2. 结果

### 2.1 对象资产：typewriter，262,144 gaussians

| 阶段 | 秒 | tracemalloc 峰值 MB | 进程 RSS MB |
| --- | ---: | ---: | ---: |
| 读 PLY 头 | 0.001 | 0.13 | 33.8 |
| load（PLY → GaussianAsset） | 0.464 | 246.5 | 162.4 |
| save_npz（Benchmark 格式） | 2.182 | 146.8 | 163.6 |
| roundtrip_ply（写回 3DGS PLY） | 0.462 | 317.6 | 163.7 |
| 一次材质编辑 | 0.090 | 325.8 | 361.3 |
| 两视角渲染 | 0.542 | 426.7 | 361.7 |
| 评测器 | 6.157 | 1027.2 | 542.6 |

### 2.2 场景资产：InteriorGS 0001，927,067 gaussians

| 阶段 | 秒 | tracemalloc 峰值 MB | 进程 RSS MB |
| --- | ---: | ---: | ---: |
| 读 PLY 头 | 0.031 | 17.5 | 79.6 |
| load（PLY → GaussianAsset） | 1.763 | 888.4 | 533.3 |
| save_npz（Benchmark 格式） | 25.636 | 506.8 | 533.2 |
| roundtrip_ply（写回 3DGS PLY） | 2.266 | 1138.7 | 329.0 |
| 一次材质编辑 | 0.398 | 1164.3 | 994.8 |
| 两视角渲染 | 2.291 | 1519.9 | 741.6 |
| 评测器 | 12.707 | 3588.7 | 976.2 |

评测本身是**自洽冒烟**：区域由几何分位生成、GT 与 Agent 侧结果同源，因此分数
固定为 1.0、证据等级 E3。它验证的是管线与门槛，不代表模型能力，也不进入官方榜单。

## 3. 观察与修复

### 3.1 边界指标不再是 O(N²)

第一版 `boundary_f1` 直接构建 `Q×R` 的距离矩阵；26 万点资产上边界点上万，
仅这一步就会申请数 GB 内存并长时间不返回。现在：

* `_region_boundary_points` 对小数据保留精确稠密 kNN，超过 4,000 点改走
  `cKDTree`（安装 scipy 时）或空间格（无 scipy 兜底），不再分配 `N×N` 邻接；
* `boundary_f1` 的点匹配也优先走 `cKDTree`，小数据仍用精确向量化；
* 回归测试 `tests/unit/test_ply.py::test_boundary_f1_scales_to_large_inputs`
  用 6,000 点验证不会退化为 O(N²)。

### 3.2 转换成本主要在 `save_npz`

927k gaussians 的 `np.savez_compressed` 需要 25.6 s，是整条链路最慢的一步；
PLY 读入只需 1.8 s。后续若要批量转换生产资产，应优先考虑：

* 默认不压缩或分片写 `.npz`；
* 把 `sh_rest` 转为 `float16` / 按需裁剪 SH 阶数；
* 资产缓存（按源文件 hash + 转换参数）而不是每次重转。

### 3.3 评测器内存

927k 资产的评测阶段 tracemalloc 峰值 3.6 GB，主要来自：

* `collect_evidence` 对初始/最终快照做逐数组比较；
* `boundary_f1` 的边界点集合与 KD-tree；
* 两次新光照渲染。

当前机器可用；若要在 8 GB 机器上跑百万级资产，应：

* 用 `--max-gaussians` 截断做冒烟；
* 对边界点做确定性下采样（需在任务里声明）；
* 把证据比较改成分块/流式。

## 4. 限制

* 生产资产**没有语义区域 GT**，因此不能直接作为官方任务资产；本冒烟只验证格式、
  性能与评测管线。
* 48×48 的 NumPy 渲染不是生产级外观验证；视觉指标只在同一渲染器内可比。
* 时间/内存是本机单次测量，不作为跨机器硬门槛；CI 不跑该脚本（`data/` 不入库）。
* 生产资产与合成资产**禁止合并榜单**：报告按 `asset_tier` / profile 分开统计。
