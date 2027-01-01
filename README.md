# geetest-v3-grid

极验 v3 九宫格（3×3 图片点选）求解器模型评测仓库。

从 `captcha-gateway` 抽出的独立评测工程，用于在同一批 49 张真实九宫格样本（127 个正确格子）上比较零样本模型；另收录 HuggingFace 数据集 691 张 raw 截图，并已为全部 691 张补齐 `labels_full.json` 完整标注。

## 评测结果

49 张真实样本（原 38 张 + 2026-12-30 新增 7 张 + 2026-12-31 新增 4 张，共 127 个正确格子）、`dot` + 最多 5 格：

| 模型 | 配置 | 精确匹配 | F1 | TopK 全中 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| `clip-vit-base-patch32` | 默认 `dot` T=150，absolute 0.003 | 37/49 | 0.905 | 43/49 | 现有基线 |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 39/49 | 0.921 | 44/49 | 基线最佳阈值；2026-12-31 新增 4 张全部精确匹配 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1268 | 47/49 | 0.980 | 48/49 | 轻量对照；2026-12-31 新增 4 张全部精确匹配 |
| `siglip-base-patch16-224` | `dot` T=200，absolute 0.0027 | 47/49 | 0.980 | 48/49 | 轻量对照；2026-12-31 新增 4 张全部精确匹配 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **48/49** | **0.984** | 48/49 | 主候选；2026-12-31 新增 4 张全部精确匹配，全部 49 张中仅 1 张未完全匹配 |

2026-12-31 新增 4 张样本（rabbit、bridge、gloves、bowl）在三个模型的最佳配置下均 4/4 精确到格。

注意：`siglip2-base-patch16-224` 的 `vision_model_quantized.onnx`（int8）会严重损伤线框图标识别，旧 38 张评测只有 12/38；改用 `vision_model_fp16.onnx` 后为 37/38（当前 49 张为 48/49）。因此 SigLIP2 评测配置固定使用 fp16 视觉塔。

代码中的初始默认值仍是 `dot` T=10、absolute 0.003，直接使用默认值在 49 张上 SigLIP/SigLIP2 分别只有 8/49 和 10/49，接入时必须显式配置已验证的 T 和阈值。

## CLIP 参数搜索

`search-clip` 工作流（`search_clip.py`）对 `clip-vit-base-patch32` 做细粒度搜索：`dot`/`hist` 温度 50–300 共 25 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`max_matches` 固定 5。

以下搜索在合并 2026-12-31 的 4 张新样本前的 45 张样本上进行：

| 配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dot` T=200，absolute 0.0040 | **35/45** | 0.919 | 0.903 | **0.911** | 2.47 | 40/45 |
| `dot` T=220，absolute 0.0042 | **35/45** | 0.919 | 0.903 | **0.911** | 2.47 | **41/45** |
| `dot` T=190，absolute 0.0040 | 35/45 | 0.918 | 0.894 | 0.906 | 2.44 | 40/45 |
| `hist` T=275，absolute 0.0397 | 35/45 | 0.919 | 0.805 | 0.858 | 2.20 | 41/45 |
| `dot` T=250，relative_max 0.0950 | 34/45 | 0.892 | 0.947 | 0.918 | 2.67 | 41/45 |

推荐配置仍为 **`dot` T=200，absolute 0.0040**。它在 T=190–300 上形成 25 档全部 35/45 的平台（不是单点偶然值），且复核最稳定：

- 新增 7 张：4/7，F1 0.759；
- HF 45 张留出集：39/45，F1 0.924；
- 5 折交叉验证（每折重扫阈值）：33/45，F1 0.898；
- 只用旧 38 张调参会在 `dot` T=250、relative_max 0.0949 取得 31/38，但新 7 张仅 3/7、HF 仅 37/45，说明相对阈值在 CLIP 上迁移不如 absolute 0.004 稳定。

结论：CLIP 在 45 张搜索集上最多 35/45，相对默认配置提升约 2 张；并入 2026-12-31 新增 4 张后，该配置在 49 张上为 39/49（F1 0.921，TopK 44/49），新增 4 张全部精确匹配。与 SigLIP 的 47/49、SigLIP2 的 48/49 仍有明显差距。CLIP 适合作为轻量兜底，建议使用 `dot` T=200、absolute 0.004。

## 速度对比

同一台 GitHub Actions runner（AMD EPYC 9V74，4 vCPU；`GRID_ORT_THREADS=2`，CPUExecutionProvider），每模型预热后跑 2 轮 × 38 题。视觉计时包含每题 10 张裁切图的 resize/normalize/ONNX 推理，不含原图解码与几何检测；打分是 9 个格子对 1971 个标签的矩阵相似度计算。

| 模型 | vision 文件 | text 文件 | 3942 条文本冷编码 | 单题视觉中位数 | P95 | 打分中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | 85.0 MB | 61.5 MB | 39.8s | 311ms（约 31ms/图） | 353ms | 8.90ms |
| `siglip-base-patch16-224` | 94.9 MB | 106.3 MB | 79.1s | 1240ms（约 124ms/图） | 1288ms | 8.61ms |
| `siglip2-base-patch16-224` | 177.4 MB | 270.3 MB | 78.0s | 1816ms（约 182ms/图） | 1866ms | 8.79ms |

相对 CLIP 基线，SigLIP 单题视觉中位数约为 **3.99 倍**，SigLIP2 fp16 约为 **5.84 倍**；SigLIP2 比 SigLIP 约慢 **1.46 倍**。三个模型的标签打分耗时都约 9ms，不是瓶颈。

文本编码只在首次启动或词表变化时发生；部署时可在镜像构建期预计算 photo/icon 两套标签向量并缓存，在线请求不再加载 text 模型或支付 39–79s 冷编码。视觉会话加载约 0.1–0.4s。共享 CI runner 的绝对值会随负载变化，跨运行比较应以同一次作业为准。

复现：手动触发 `benchmark-grid` 工作流，或运行 `python benchmark_grid.py`。参考运行：[Actions #52655447906](https://github.com/Dremous/geetest-v3-grid/actions/runs/52655447906)。

## HuggingFace 留出集结果

外部数据：[`Yiffyi/dataset-geetest-v3-nine-pic`](https://huggingface.co/datasets/Yiffyi/dataset-geetest-v3-nine-pic)，固定 revision `813831140ece61d4ef9d1420240757686d0e5945`。该数据集没有现成标注文件；`prepare_hf_dataset.py` 从 `hint_*_{cid}.jpg`、`option_{label}_{cid}_{cell}.jpg` 和 `option_unk_{cid}_{cell}.jpg` 文件名还原答案。502 个有标注痕迹的 challenge 中，**45 个具有完整 9 格、正负标注不重叠且存在原始截图**，共 107 个正确格；答案数分布为 1 格 11 张、2 格 12 张、3 格 16 张、4 格 6 张。

这 45 张与原 38 张样本没有相同文件或近重复图片，但属于同一类 v3 九宫格分布，因此仍不能替代真实服务器通过率验证。以下阈值全部来自旧 38 张样本，**没有在 HF 数据上重新扫描**：

| 模型 | 预声明配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | T=200，absolute 0.004 | 39/45 | 0.942 | 0.907 | 0.924 | 2.29 | 41/45 | 101/107 |
| `siglip-base-patch16-224` | T=200，absolute 0.0017 | **44/45** | 1.000 | 0.991 | 0.995 | 2.36 | 45/45 | 107/107 |
| `siglip-base-patch16-224` | T=150，relative 0.1458 | **44/45** | 1.000 | 0.981 | 0.991 | 2.33 | 45/45 | 107/107 |
| `siglip2-base-patch16-224` | T=200，absolute 0.002 | **45/45** | 1.000 | 1.000 | **1.000** | 2.38 | 45/45 | 107/107 |

SigLIP base 的 absolute 配置仅漏 `301.jpg` 的一个轮椅格（预测 `[6]`，答案 `[3,6]`）；relative 配置仅在 `246.jpg` 少选两个救护车格。SigLIP2 fp16 在该留出集上全部精确匹配。

注意：代码里 SigLIP/SigLIP2 的初始默认值仍是 T=10、absolute 0.003，未按这些结果更新；直接使用默认值分别只有 6/45 和 10/45。接入服务时必须通过显式配置或新的模型默认值使用已验证的温度/阈值。

数据集未声明许可证；当前仓库已按用户要求提交全部 691 张 raw 截图、`raw_images.json` 与 691 张全量标注 `labels_full.json`。

## raw 全量样本评测

`tests/external/hf-geetest-v3-nine/raw/` 收录了 `raw.zip` 的全部 691 张原始截图（`0–689.jpg` 及无元数据记录的 `690.jpg`）和 `raw_images.json`；`labels_full.json` 提供覆盖 `raw/0.jpg–raw/690.jpg` 的全部 691 条 `matches` 标注。`eval-dataset-grid` 工作流在同一作业内依次运行 `eval_holdout.py`（45 张留出集）和 `eval_raw.py`（读取 `labels_full.json` 评测全部 691 张）；每个模型使用 49 张真实样本上的推荐配置：

| 模型 | 配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 | 平均耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 494/691 | 0.894 | 0.832 | 0.862 | 2.39 | 576/691 | 1596/1772 | 330.9 ms/张 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1268 | 597/691 | 0.945 | 0.944 | 0.944 | 2.56 | 666/691 | 1724/1772 | 1249.9 ms/张 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **650/691** | **0.972** | **0.971** | **0.971** | 2.56 | **672/691** | **1731/1772** | 1856.4 ms/张 |

- 三个模型在 691 张图片上均无推理失败样本；SigLIP2 有 41 张未完全匹配，SigLIP 有 94 张，CLIP 有 197 张。
- 阈值仍来自 49 张真实样本，未在这 691 张数据上重新扫描或选优。
- `labels_full.json` 的 691 张标注来源：499 张由 HF `option_{label}_{cid}_{cell}.jpg` 正例文件名还原，其中 12 张经人工复核修正；另 192 张原本无可用标注（188 张无任何标注、3 张仅有 hint、以及无元数据的 `690.jpg`），逐张看图复核。最终 487 条为 `hf_positive_files`、12 条为 `audit_corrected`、192 条为 `visual_review`；答案格数分布（1/2/3/4 格）为 169/160/165/197，与既有 `labels.json` 的 45 条记录完全一致。
- 耗时包含原图解码、几何检测、编码和打分，受共享 runner 负载影响，绝对值不宜与仅计视觉编码的“速度对比”表直接比较。
- 691 张全量评测的预测点击分布（1/2/3/4/5 格）：CLIP 240/144/132/150/25，SigLIP 168/167/174/164/18，SigLIP2 173/156/166/192/4。

参考运行：[Actions #53100657151](https://github.com/Dremous/geetest-v3-grid/actions/runs/53100657151)。

## 模型配置

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照（vision int8 约 95 MB，text int8 约 106 MB）
- `siglip2-base-patch16-224`：主候选（vision fp16 约 177 MB，text int8 约 270 MB）

## 运行

通过 GitHub Actions 手动触发：

- `eval-grid`：当前 45 张真实样本评测，可选择模型；
- `eval-dataset-grid`：在同一工作流内评测 HF 45 张留出集与 691 张 raw 全量样本（`labels_full.json`），三个模型并行；
- `search-clip`：CLIP 细粒度参数搜索与稳健性复核；
- `benchmark-grid`：同一作业内顺序对比 CPU 速度。

本地运行（需先准备模型缓存）：

```bash
pip install -r requirements.txt
python eval_grid.py --model siglip2-base-patch16-224

python prepare_hf_dataset.py
python eval_holdout.py \
  --model siglip2-base-patch16-224 \
  --data-dir tests/external/hf-geetest-v3-nine

python eval_raw.py \
  --model siglip2-base-patch16-224 \
  --data-dir tests/external/hf-geetest-v3-nine \
  --labels-file labels_full.json
```

真实样本标注在 `tests/samples/grid/labels.json`；HF 留出集的完整标注在 `tests/external/hf-geetest-v3-nine/labels.json`，691 张 raw 截图的全量标注在 `tests/external/hf-geetest-v3-nine/labels_full.json`；691 张原始截图、`raw_images.json` 同目录随仓库分发。`tests/external/` 在运行时仍可由 `prepare_hf_dataset.py` 补充下载。
