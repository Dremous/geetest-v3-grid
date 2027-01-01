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

## 模型参数搜索

`search-clip` 工作流（`search_clip.py`）支持通过 `model` 输入选择要搜索参数的模型：`clip-vit-base-patch32`（默认）、`siglip-base-patch16-224`、`siglip2-base-patch16-224`。搜索在 691 张 raw 全量样本（`labels_full.json`，1772 个正确格）上进行：`dot`/`hist` 温度 50–300 共 25 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`max_matches` 固定 5。阈值扫描使用事件扫描实现，结果与逐候选阈值全量评估一致。

手动触发时可通过 `model` 指定模型，不传时默认使用 `clip-vit-base-patch32`：

```bash
gh workflow run search-clip.yml --ref main -f model=siglip-base-patch16-224
```

以下为默认模型 `clip-vit-base-patch32` 在 691 张上的搜索结果：

| 配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dot` T=190，absolute 0.0032 | **501/691** | 0.888 | 0.843 | 0.865 | 2.44 | 578/691 |
| `dot` T=180，absolute 0.0032 | 500/691 | 0.885 | 0.841 | 0.863 | 2.44 | 579/691 |
| `dot` T=160，absolute 0.0032 | 499/691 | 0.889 | 0.837 | 0.863 | 2.42 | 578/691 |
| `dot` T=200，absolute 0.0029 | 498/691 | 0.885 | 0.846 | 0.865 | 2.45 | 577/691 |
| `dot` T=175，absolute 0.0030 | 498/691 | 0.885 | 0.844 | 0.864 | 2.45 | 578/691 |
| `dot` T=210，absolute 0.0026 | 497/691 | 0.883 | 0.852 | **0.867** | 2.47 | 576/691 |

推荐配置：**`dot` T=190，absolute 0.0032**，精确匹配 501/691，F1 0.865，TopK 全中 578/691、TopK 格子命中 1599/1772。此前在 49 张样本上使用的 `dot` T=200、absolute 0.004 在 691 张上为 494/691（F1 0.862），新配置在 691 张上多匹配 7 张。

- 5 折交叉验证（固定 method/T/mode，每折在训练折重扫阈值）：推荐配置验证 499/691，F1 0.864；Top 8 配置验证 F1 为 0.860–0.866，T=210 的验证 F1 最高（0.866，495/691）。
- 温度稳定性（同方法、absolute 最优阈值）：T=150–300 均至少 495/691；T=170–200 为 498–501/691、F1 0.863–0.867，T=190 为峰值；T=50 仅 399/691，低温明显退化。
- 结论：CLIP 在 691 张上的最优配置为 `dot` T=190、absolute 0.0032，相比旧配置提升 7 张；但相比 SigLIP 的 597/691、SigLIP2 的 650/691 仍有明显差距，CLIP 继续作为轻量兜底。
- 完整 Top 30、温度曲线与失败样本见 `search-clip` 工作流 artifact `search-results-<model>`（按所选模型命名）。

参考运行：[Actions #53104701991](https://github.com/Dremous/geetest-v3-grid/actions/runs/53104701991)。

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

## raw 全量样本评测

`tests/external/hf-geetest-v3-nine/raw/` 收录了 `raw.zip` 的全部 691 张原始截图（`0–689.jpg` 及无元数据记录的 `690.jpg`）和 `raw_images.json`；`labels_full.json` 提供覆盖 `raw/0.jpg–raw/690.jpg` 的全部 691 条 `matches` 标注。数据集未声明许可证；当前仓库已按用户要求提交全部 691 张 raw 截图、`raw_images.json` 与 691 张全量标注 `labels_full.json`。`eval-dataset-grid` 工作流只运行 `eval_raw.py`（读取 `labels_full.json` 评测全部 691 张）；每个模型使用 49 张真实样本上的推荐配置：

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
- `eval-dataset-grid`：对 691 张 raw 全量样本（`labels_full.json`）评测，三个模型并行；
- `search-clip`：模型参数搜索（可选 `clip-vit-base-patch32`、`siglip-base-patch16-224`、`siglip2-base-patch16-224`，默认 CLIP）与稳健性复核；
- `benchmark-grid`：同一作业内顺序对比 CPU 速度。

本地运行（需先准备模型缓存）：

```bash
pip install -r requirements.txt
python eval_grid.py --model siglip2-base-patch16-224

python eval_raw.py \
  --model siglip2-base-patch16-224 \
  --data-dir tests/external/hf-geetest-v3-nine \
  --labels-file labels_full.json

python search_clip.py --model siglip-base-patch16-224
```

真实样本标注在 `tests/samples/grid/labels.json`；691 张 raw 截图的全量标注在 `tests/external/hf-geetest-v3-nine/labels_full.json`；691 张原始截图、`raw_images.json` 同目录随仓库分发。
