# 评价指标文档

所有指标只有一份实现：`src/gsblender_benchmark/evaluators/metrics.py`。
本文说明**每个指标的输入、输出、计算范围与边界情况**，以及评价规范。

## 1. 粒度

| 粒度 | 指标 |
| --- | --- |
| Gaussian 级 | Region IoU、Precision、Recall、F1、Boundary F1、材料 MAE/RMSE、UMR、Target Modification Recall |
| 像素/图像级 | PSNR、SSIM、LPIPS、Image MAE |
| 任务/运行级 | Operation Success Rate、Task Completion Rate、Recovery Success Rate、Average Tool Calls、Average Completion Time、Observation Coverage、View Efficiency |

报告不会把不同粒度混成一个数。

## 2. Gaussian 级

### Region IoU

\[ IoU = \frac{|R_{pred} \cap R_{gt}|}{|R_{pred} \cup R_{gt}|} \]

- 输入：两个等长布尔掩码（或下标集合）；
- 边界：两边都为空 → `1.0`（都没选，视为一致）；只有一边为空 → `0.0`；
- 长度不一致时以较长者为准截断（并应在报告中提示）。

### Gaussian Selection Precision / Recall / F1

\[ P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F1=\frac{2PR}{P+R} \]

- `TP=|P∩G|`，`FP=|P−G|`，`FN=|G−P|`；
- 未作答（没有选择）按「空选择」处理：Precision 视为 0（GT 非空时）；
- 双空 → 1，单空 → 0。

### Boundary F1

1. 在 Gaussian 的 kNN 图上求「区域边界点」：掩码内且邻居中有掩码外的点；
2. 两组边界点之间按欧氏距离匹配，`tolerance` 内命中；
3. `Precision = 命中预测边界/预测边界数`，`Recall = 命中 GT 边界/GT 边界数`，取 F1。

边界必须提供几何坐标；没有 `coords` 会直接报错，而不是返回一个看似合理的数。

### Material MAE

\[ MAE_{albedo} = \frac{1}{3}\sum_{c \in \{R,G,B\}} \frac{1}{N}\sum_i |A_{i,c}^{pred} - A_{i,c}^{gt}| \]

- Albedo **按 RGB 通道分别计算并报告**（`albedo_mae_rgb`），均值另外给出；
- Roughness、Metallic **各自单独计算**；
- 绝不把三种参数混成一个 MAE（函数在输入是容器时会拒绝返回单一数值）。

可选 `mask` 限定区域；`params` 可指定参与计算的参数。

### Material RMSE

```json
{"rmse": 0.12, "per_param": {"albedo": 0.11, "roughness": 0.14, "metallic": 0.08}}
```

`rmse` 为所有参与参数（各自已归一化到 `[0,1]`）拼接后的统一 RMSE。

### Unintended Modification Rate

\[ UMR = \frac{|G_{changed} \cap G_{non\text{-}target}|}{|G_{non\text{-}target}|} \]

- `G_changed`：会话前后 PBR 数组（以及几何数组）发生变化的 Gaussian，
  以「身份对齐」计算：位置未变的 Gaussian 视为同一对象，被整体平移的点不会把整个区域误判为被修改；
- `G_non-target`：任务 `constraints.non_target_regions` 定义的区域；
- 分母为 0 时返回 0（任务没有非目标区域）；
- 编辑类评测中，**UMR > 0 会直接把分数压到阈值以下**——因为开发清单强调：
  「即使最终图像看起来更好，也不应视为成功操作」。

### Target Modification Recall

\[ TMR = \frac{|G_{changed} \cap G_{target}|}{|G_{target}|} \]

与 UMR 同时报告，防止「什么都不改」刷低 UMR。

## 3. 图像级

| 指标 | 口径 |
| --- | --- |
| PSNR | `[0,1]` 浮点或 uint8，`data_range` 可配；`mse=0` 返回 `inf`；可选 `mask` 排除背景 |
| SSIM | 11×11 高斯窗 σ=1.5、`K1=0.01`、`K2=0.03`；多通道分别计算后取均值；小图退化为全局统计 |
| LPIPS | 必须显式指定 `net`（`alex`/`vgg`）并写入报告；未安装依赖抛 `MetricUnavailable`，不会静默给 0 |
| Image MAE | 平均绝对误差，可选 `mask` |

**配色空间与动态范围**由任务 `evaluation.options` 声明（`color_space`、`data_range`、`exposure`、
`color_management`、`renderer`、`samples`），并写入结果 `details.protocol`。没有这些声明的结果不可横向比较。

## 4. 任务/运行级

| 指标 | 定义 | 备注 |
| --- | --- | --- |
| OSR | `N_successful_operations / N_attempted_operations` | 按工具调用统计，attempted 为 0 时记 1 |
| TCR | `N_completed_tasks / N_total_tasks` | 完成 = 主指标达到 `pass_threshold` 且无副作用 |
| RSR | `N_recovered / N_recoverable` | 无可恢复失败时记 `NaN`（不适用），避免「不犯错=满分」 |
| Average Tool Calls | 工具调用均值 | 含被拒绝的调用 |
| Average Completion Time | 墙钟时间均值 | 秒 |
| Observation Coverage | 观察方向在球面经纬网格上的非空格比例 | 默认 4×4 或 8×8 |
| View Efficiency | 信息增益 / 观察次数（可按参考次数归一化） | ∈ [0,1] |
| Information Gain | 相邻渲染差异均值 | 衡量新视角带来的信息量 |
| Uncertainty Reduction | `(before − after)/before` | 由 Baseline 提供估计值 |

## 5. 统计

- 所有均值都附 `n`、`std`、`sem` 与 **95% 置信区间**（t 分布；`n<2` 时标记 `insufficient`）；
- 缺失/不适用（`NaN`）不参与均值，但会单独计数（`missing`）；
- 报告按类别、难度、表示分别给出均值与 CI。

## 6. 评价规范（必须写进论文/榜单）

1. **输入输出**：每个指标的输入（掩码/数组/图像）、输出范围、计算粒度；
2. **归一化**：材料参数是否归一化、归一化区间；
3. **无效 Gaussian**：如何处理退化的 Gaussian（这里一律参与评测，除非任务显式给掩码）；
4. **PSNR**：颜色空间（sRGB/线性）、动态范围（`[0,1]`/`[0,255]`）、是否用 mask；
5. **LPIPS**：网络（alex/vgg）、版本、输入预处理；
6. **背景**：是否用 mask 排除背景；
7. **多次实验**：报告均值、标准差与置信区间（建议 ≥3 次不同种子）；
8. **缺失 GT**：哪些指标不适用、是否跳过任务；
9. **失败任务**：失败任务计入 TCR 分母，但主指标不计入均值（报告中单列失败清单）。

## 7. 三个独立维度

- **Appearance Quality**：PSNR / SSIM / LPIPS；
- **Material Accuracy**：材料 MAE / RMSE / 区域材料准确率；
- **Physical Consistency**：多视角/多光照一致性、BRDF 合法性、能量守恒。

图像拟合得好不代表材料数值正确；材料数值接近 GT 也不代表渲染器中的物理响应正确。
报告里三者分开列，综合评分只按类别聚合，不做跨维度加权。

## 8. 指标注册表

```bash
gsbench list metrics
```

会列出所有已注册指标及方向（higher/lower-is-better）。第三方新增指标：

```python
from gsblender_benchmark.evaluators.metrics import register_metric

@register_metric("my_metric", higher_is_better=True)
def my_metric(pred, gt):
    ...
```
