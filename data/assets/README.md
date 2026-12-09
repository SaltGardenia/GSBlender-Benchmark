# PLY 测试资产集（20 个）

固定的 20 个已训练 3DGS PLY，用于 GSBlender 的编辑 / 选择 / 变换 / 拆分测试。
**原始文件按原样保存，不做统一降采样**——这样才能判断编辑操作是否真正保持了 Gaussian 数据完整性。

资产本身（PLY / `.splat` / 标注）和预览图都不入库，只保留构建脚本与本说明。

## 数据来源

| 分类 | 数量 | 来源 | 说明 |
| --- | --- | --- | --- |
| 多组件物体 | 10 | [Gaussian Splat Objects Dataset](https://marcelpadilla.com/Gaussian_Splat_Object_Dataset/)（Marcel Padilla） | `splatset` 包免审批下载；原始 `.splat` 与转换后的标准 3DGS PLY 都保留 |
| 室内场景 | 10 | [`spatialverse/InteriorGS`](https://huggingface.co/datasets/spatialverse/InteriorGS) | gated 仓库；压缩 PLY 解压为标准 3DGS PLY，附带语义 / 结构标注 |

### 物体

10 个物体都是 `image-to-3d-generation` 类型（单图生成，固定 262144 个 splat），挑选标准是
「有明确可拆分的机械 / 家具 / 电子结构」。它们在 `splatset` 清单里的许可是 **As-is (no warranty)**，
只能用于内部研究评测，不要对外分发或发布。

| # | 资产 | `splatset` id | 测试定位 |
| --- | --- | --- | --- |
| 1 | 打字机 | `typewriter_generated` | 键盘、滚筒、字锤、外壳 |
| 2 | 折叠相机 | `folding_camera_generated` | 镜头、皮腔、取景器、机身 |
| 3 | 留声机 | `gramophone_generated` | 喇叭、唱臂、转盘、箱体 |
| 4 | 摩托车 | `vintage_motorcycle_generated` | 车轮、车架、油箱、座椅 |
| 5 | 显微镜 | `brass_microscope_generated` | 镜筒、物镜、载物台、调焦旋钮 |
| 6 | 骑兵头盔 | `cavalry_helmet_generated` | 盔体、帽檐、面罩、连接件 |
| 7 | 温莎椅 | `windsor_chair_generated` | 靠背、座面、椅腿、横撑 |
| 8 | 拖拉机 | `tractor_generated` | 车轮、发动机罩、驾驶座、前桥 |
| 9 | 玩具手风琴 | `toy_accordion_generated` | 风箱、键盘、按键、壳体 |
| 10 | 保险箱 | `strongbox_generated` | 箱体、箱门、锁具、提手 |

### 场景

| # | InteriorGS 场景 | 说明 |
| --- | --- | --- |
| 11 | `0001_839920` | 官方展示场景，室内完整（带语义 / 结构标注） |
| 12 | `0002_839955` | 官方展示场景，室内完整（带语义 / 结构标注） |
| 13 | `0334_840467` | 中小型室内场景 |
| 14 | `0377_840223` | 最小档室内场景（约 22 MB 压缩） |
| 15 | `0249_840835` | 中小型室内场景 |
| 16 | `0157_840072` | 中小型室内场景 |
| 17 | `0041_839887` | 中型室内场景 |
| 18 | `0522_840461` | 中小型室内场景 |
| 19 | `0091_839959` | 较大室内场景（约 60 MB 压缩） |
| 20 | `0074_839938` | 最大档室内场景（约 134 MB 压缩、229 万 splat） |

场景覆盖约 39 万到 229 万 splat，便于在编辑压力上分层测试。

## 目录

```
data/assets/ply/
├── splatset-objects/<asset_id>/
│   ├── src/<obj_id>.splat          # 原始 32 字节/splat 文件
│   ├── <obj_id>.ply                # 标准 3DGS PLY（转换结果）
│   └── <obj_id>.meta.json          # splatset 清单条目（许可、作者、来源方式）
└── interiorgs-scenes/<asset_id>/<scene>/
    ├── 3dgs_compressed.ply         # 原始压缩件
    ├── 3dgs.ply                    # 标准 3DGS PLY（解压结果）
    ├── labels.json                 # 实例语义标注与包围盒
    ├── structure.json              # 房间轮廓 / 墙线
    └── occupancy.json              # 占据栅格信息
```

## 构建

```bash
pip install -U "huggingface_hub[hf_xet]" splatset

python scripts/download_ply_assets.py --root data/assets/ply --workers 6   # 下载 + 转换 + 解压
python scripts/render_asset_previews.py --root data/assets/ply --out data/assets/previews
```

`download_ply_assets.py` 需要环境变量 `HF_TOKEN`（InteriorGS 为 gated 仓库，需先在页面上通过访问审批）；
物体部分走 `splatset` 的公开 CDN，不需要 token。

## 格式约定

所有 PLY 都是 `binary_little_endian 1.0`，字段顺序与 INRIA 训练产物一致：

```
x y z, f_dc_0..2, f_rest_0..44, opacity, scale_0..2, rot_0..3
```

* `scale_*` 是 log 尺度，使用前取 `exp`；
* `opacity` 是 logit，使用前取 `sigmoid`；
* `rot_*` 是 `wxyz` 顺序的四元数（可能未归一化，读取时归一化即可）；
* `.splat → PLY` 的换算口径：
  `scale = log(scale)`、
  `f_dc = (rgb/255 − 0.5) / 0.2820948`、
  `opacity = logit(alpha/255)`、
  `rotation = (v − 128) / 128` 后归一化。该数据集不含高阶 SH，`f_rest_*` 全为 0。

## 数据质量

* InteriorGS 解压后旋转严格归一化；`opacity` 出现 `+inf` 表示 alpha 量化到 255 的不透明 splat，
  属正常量化结果，不是损坏。
* InteriorGS 有约 40%–50% 的单轴极薄 splat（细针），是重建头本身的特性。
* 原始压缩件头部是 `splat-transform` 的转载格式（`element chunk`），文件工具会误判为二进制；
  导入 Blender 请使用解压后的 `3dgs.ply`。
