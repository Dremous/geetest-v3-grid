[返回 README](../README.md)

# 评测结果

## 49 张真实样本

49 张真实样本（原 38 张 + 2026-12-30 新增 7 张 + 2026-12-31 新增 4 张，共 127 个正确格子）、`dot` + 最多 5 格：

| 模型 | 配置 | 精确匹配 | F1 | TopK 全中 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| `clip-vit-base-patch32` | 默认 `dot` T=150，absolute 0.003 | 37/49 | 0.905 | 43/49 | 现有基线 |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 39/49 | 0.921 | 44/49 | 基线最佳阈值；2026-12-31 新增 4 张全部精确匹配 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1268 | 47/49 | 0.980 | 48/49 | 轻量对照；2026-12-31 新增 4 张全部精确匹配 |
| `siglip-base-patch16-224` | `dot` T=200，absolute 0.0027 | 47/49 | 0.980 | 48/49 | 轻量对照；2026-12-31 新增 4 张全部精确匹配 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **48/49** | **0.984** | 48/49 | 主候选；2026-12-31 新增 4 张全部精确匹配，全部 49 张中仅 1 张未完全匹配 |
| `mobileclip-s0` | `direct`，absolute 0.493094 | 45/49 | 0.964 | 47/49 | fp32 视觉 + int8 文本；`gap` 为 44/49，更快候选 |
| `mobileclip-s1` | `direct`，absolute 0.503018 | 45/49 | 0.964 | 47/49 | `gap` 为 46/49，但生产配置仅支持 absolute/relative_max |
| `mobileclip-s2` | `direct`，absolute 0.517186 | 46/49 | 0.976 | 48/49 | `gap` 为 47/49，但生产配置仅支持 absolute/relative_max |
| `resnet18` | `direct`，relative 0.6452 | 20/49 | 0.651 | 26/49 | 仓库内置对照模型；91 维特征余弦相似度，无文本模型 |

2026-12-31 新增 4 张样本（rabbit、bridge、gloves、bowl）在三个模型的最佳配置下均 4/4 精确到格。

注意：`siglip2-base-patch16-224` 的 `vision_model_quantized.onnx`（int8）会严重损伤线框图标识别，旧 38 张评测只有 12/38；改用 `vision_model_fp16.onnx` 后为 37/38（当前 49 张为 48/49）。因此 SigLIP2 评测配置固定使用 fp16 视觉塔。

代码中的初始默认值仍是 `dot` T=10、absolute 0.003，直接使用默认值在 49 张上 SigLIP/SigLIP2 分别只有 8/49 和 10/49，接入时必须显式配置已验证的 T 和阈值。

MobileCLIP 使用 `direct` 余弦相似度（`T` 不参与打分），推荐阈值分别为 S0 0.493094、S1 0.503018、S2 0.517186（absolute）。首次接入若使用 int8 视觉塔 `vision_model_quantized.onnx`，49 张仅约 2–4/49 且速度更慢；切换为 fp32 `vision_model.onnx` 并将文本 padding 改为 EOS 49407 后达到上表成绩。`eval_grid` 中的 `gap` 规则在 S1/S2 上略高（46/49、47/49），生产 `GridSolver` 尚未支持该规则，因此默认配置使用 absolute。

## 740 张统一数据集评测

`eval-dataset-grid` 工作流运行 `scripts/eval_raw.py`，默认评测全部 740 张，并输出总指标与分来源指标；每个模型使用 49 张真实样本上的推荐配置。合并后已触发一次 `clip-vit-base-patch32` 验证运行：

| 模型 | 配置 | 数据集 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 | 平均耗时 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | `all` | 533/740 | 0.896 | 0.837 | 0.866 | 2.40 | 620/740 | 1716/1899 | 169.0 ms/张 |
| `clip-vit-base-patch32` | 同上 | `grid` | 39/49 | 0.928 | 0.913 | 0.921 | 2.55 | 44/49 | 120/127 | — |
| `clip-vit-base-patch32` | 同上 | `hf-geetest-v3-nine` | 494/691 | 0.894 | 0.832 | 0.862 | 2.39 | 576/691 | 1596/1772 | — |
| `resnet18` | `direct`，relative 0.6452 | `all` | 268/740 | 0.661 | 0.696 | 0.678 | 2.70 | 407/740 | 1414/1899 | 202.6 ms/张 |
| `resnet18` | 同上 | `grid` | 20/49 | 0.641 | 0.661 | 0.651 | 2.67 | 26/49 | 93/127 | — |
| `resnet18` | 同上 | `hf-geetest-v3-nine` | 248/691 | 0.663 | 0.698 | 0.680 | 2.70 | 381/691 | 1321/1772 | — |
| `mobileclip-s0` | `direct`，absolute 0.493094 | `all` | 620/740 | 0.955 | 0.916 | 0.935 | 2.46 | 689/740 | 1815/1899 | 795.2 ms/张 |
| `mobileclip-s0` | 同上 | `grid` | 45/49 | 0.984 | 0.945 | 0.964 | 2.49 | 47/49 | — | — |
| `mobileclip-s0` | 同上 | `hf-geetest-v3-nine` | 575/691 | 0.953 | 0.914 | 0.933 | 2.46 | 642/691 | — | — |
| `mobileclip-s1` | `direct`，absolute 0.503018 | `all` | 654/740 | 0.961 | 0.936 | 0.948 | 2.50 | 697/740 | 1827/1899 | 735.5 ms/张 |
| `mobileclip-s1` | 同上 | `grid` | 45/49 | 0.984 | 0.945 | 0.964 | 2.49 | 47/49 | — | — |
| `mobileclip-s1` | 同上 | `hf-geetest-v3-nine` | 609/691 | 0.959 | 0.935 | 0.947 | 2.50 | 650/691 | — | — |
| `mobileclip-s2` | `direct`，absolute 0.517186 | `all` | 653/740 | 0.963 | 0.945 | 0.954 | 2.52 | 711/740 | 1846/1899 | 755.8 ms/张 |
| `mobileclip-s2` | 同上 | `grid` | 46/49 | 0.984 | 0.969 | 0.976 | 2.55 | 48/49 | — | — |
| `mobileclip-s2` | 同上 | `hf-geetest-v3-nine` | 607/691 | 0.961 | 0.944 | 0.952 | 2.52 | 663/691 | — | — |

参考运行：[Actions #53111951596](https://github.com/Dremous/geetest-v3-grid/actions/runs/53111951596)；`resnet18` 全量评测 [Actions #53147765070](https://github.com/Dremous/geetest-v3-grid/actions/runs/53147765070)。MobileCLIP 全量评测：[S0 #53271629907](https://github.com/Dremous/geetest-v3-grid/actions/runs/53271629907)、[S1 #53271633422](https://github.com/Dremous/geetest-v3-grid/actions/runs/53271633422)、[S2 #53271636568](https://github.com/Dremous/geetest-v3-grid/actions/runs/53271636568)。MobileCLIP 的 740 张平均耗时为原图解码 + 几何检测 + 编码 + 打分，共享 runner 负载影响较大，不能与仅计视觉编码的速度基准直接比较。CLIP 在 740 张上的最新参数搜索结果见 [模型参数搜索](search.md)。

`resnet18` 使用仓库内置的 `models/resnet18.onnx`（SHA-256 `2085490e...b99bedc`），输入固定为 10 张 224×224 图片（1 张提示图 + 9 个格子），输出 10×91 特征；默认评分为提示向量与 9 格向量的余弦相似度（`direct`）。其 49 张推荐阈值 relative 0.6452 来自真实样本扫描，未在 740 张上重新调参；结果显著低于 CLIP/SigLIP/SigLIP2，作为兼容性对照保留。

### 合并前 691 张 raw 子集评测（历史）

合并前曾对 691 张 HF raw 子集单独评测；以下结果保留作为历史记录，当前工作流默认评测全部 740 张合并集：

| 模型 | 配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 | 平均耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 494/691 | 0.894 | 0.832 | 0.862 | 2.39 | 576/691 | 1596/1772 | 330.9 ms/张 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1268 | 597/691 | 0.945 | 0.944 | 0.944 | 2.56 | 666/691 | 1724/1772 | 1249.9 ms/张 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **650/691** | **0.972** | **0.971** | **0.971** | 2.56 | **672/691** | **1731/1772** | 1856.4 ms/张 |

- 三个模型在 691 张图片上均无推理失败样本；SigLIP2 有 41 张未完全匹配，SigLIP 有 94 张，CLIP 有 197 张。
- 阈值来自 49 张真实样本上的推荐配置，未在这 691 张数据上重新扫描或选优。
- 691 张 HF raw 标注来源见 [统一数据集](datasets.md#标注来源)。
- 耗时包含原图解码、几何检测、编码和打分，受共享 runner 负载影响，绝对值不宜与仅计视觉编码的“速度对比”表直接比较。
- 691 张历史评测的预测点击分布（1/2/3/4/5 格）：CLIP 240/144/132/150/25，SigLIP 168/167/174/164/18，SigLIP2 173/156/166/192/4。

参考运行：[Actions #53100657151](https://github.com/Dremous/geetest-v3-grid/actions/runs/53100657151)。
