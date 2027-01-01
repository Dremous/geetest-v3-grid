# geetest-v3-grid

极验 v3 九宫格（3×3 图片点选）求解器模型评测仓库。

从 `captcha-gateway` 抽出的独立评测工程，使用统一九宫格数据集 `tests/samples/nine`：包含 49 张真实样本（127 个正确格子）和 691 张 HuggingFace raw 截图（1772 个正确格子），共 740 张 / 1899 个正确格子，统一标注为 `labels.json`。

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

`search-clip` 工作流（`search_clip.py`）支持通过 `model` 输入选择要搜索参数的模型：`clip-vit-base-patch32`（默认）、`siglip-base-patch16-224`、`siglip2-base-patch16-224`；搜索默认使用统一数据集 `tests/samples/nine/labels.json` 的全部 740 张样本（1899 个正确格），也可以通过脚本参数 `--dataset all|grid|hf-geetest-v3-nine` 过滤来源。搜索范围为 `dot`/`hist`/`sigmoid` 温度 5–500 共 43 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`absolute` 阈值按当前样本全部原始分数的相邻中点动态扫描，覆盖 min−0.01 至 max+0.01 的完整区间，阈值保留 6 位小数；`max_matches` 固定 5。阈值扫描使用事件扫描实现，结果与逐候选阈值全量评估一致。

CI 中依赖由 `requirements.txt` 固定为精确版本（Python 3.12 / onnxruntime 1.32.0 / NumPy 2.6.0 / Pillow 13.0.0 / tokenizers 0.23.3），所有九宫格评测工作流的 `GRID_ORT_THREADS` 统一设为 `1`，并在摘要中记录 runner 镜像、CPU 型号和依赖版本指纹。实测单线程可消除线程调度造成的差异，但不同 CPU 型号仍可能带来少量推理数值差异（Top 配置约 0–4 张、部分低温或 `relative_max` 配置最多约 12 张），因此权威参数结果使用三 runner 共识搜索。

手动触发方式：

```bash
gh workflow run search-clip.yml --ref main -f model=siglip-base-patch16-224
gh workflow run search-clip-consensus.yml --ref main -f model=clip-vit-base-patch32
```

共识流程 `search-clip-consensus.yml` 在 3 个独立 runner 上并行执行搜索，再按“最差 exact 优先，其次平均 exact、平均 F1、平均点击更少”汇总候选配置。

以下为默认模型 `clip-vit-base-patch32` 在 740 张合并集上的 3 次共识搜索结果：

| 配置 | 各次 exact | 最差/中位/平均 exact | 平均 F1 | 平均点击 | 阈值中位（各次） |
| --- | --- | --- | ---: | ---: | --- |
| `dot` T=180，absolute 0.003033 | 539 / 538 / 539 | **538 / 539 / 538.67** | 0.868 | 2.46 | 0.003033（0.003033 / 0.003193 / 0.003033） |
| `dot` T=185，absolute 0.003246 | 538 / 538 / 538 | **538 / 538 / 538.00** | 0.868 | 2.45 | 0.003246（0.003246 / 0.003089 / 0.003246） |
| `dot` T=175，absolute 0.003120 | 540 / 536 / 540 | 536 / 540 / 538.67 | 0.868 | 2.45 | 0.003120（0.003120 / 0.003357 / 0.003120） |
| `dot` T=190，absolute 0.003255 | 536 / 540 / 536 | 536 / 536 / 537.33 | 0.869 | 2.45 | 0.003255（0.003255 / 0.003110 / 0.003255） |
| `dot` T=195，absolute 0.003278 | 536 / 539 / 536 | 536 / 536 / 537.00 | 0.868 | 2.45 | 0.003278（0.003278 / 0.003166 / 0.003278） |

共识推荐：**`dot` T=180，absolute 0.003033**，3 次精确匹配为 539 / 538 / 539（最差/中位/平均 538 / 539 / 538.67），平均 P=0.886、R=0.851、F1=0.868，平均点击 2.46，平均 TopK 全中 622.3/740、平均 TopK 格子命中 1720.7/1899。`dot` T=185 在 3 次中均为 538/740，是波动最小的次选。单次搜索的峰值 `dot` T=175 在两次 Intel runner 上为 540/740，但在 AMD EPYC 7763 上为 536/740，因此没有被共识流程选为最终配置。

- 3 次运行的 CPU 分别为 Intel Xeon Platinum 8573C、AMD EPYC 7763、Intel Xeon 6975P-C；依赖版本一致。
- 另外两次连续单次验证（Intel Xeon Platinum 8573C 与 AMD EPYC 9V45）结果完全一致（`dot` T=175、absolute 0.003120、540/740），说明单线程已消除线程调度差异，但 CPU 型号不同仍需要共识流程兜底。
- 共识推荐平均精确匹配 538.67/740，高于此前旧配置 `dot` T=200、absolute 0.004 的 533/740；相比此前 691 张上 SigLIP 的 597/691、SigLIP2 的 650/691 仍有明显差距，CLIP 继续作为轻量兜底。
- 单次搜索的完整 Top 30、温度曲线、5 折交叉验证和失败样本见 artifact `search-results-<model>`；共识结果（含各次运行环境、全部候选配置汇总与 Top 15）见 artifact `search-consensus-results-<model>`。

参考运行：共识搜索 [Actions #53119143558](https://github.com/Dremous/geetest-v3-grid/actions/runs/53119143558)；单次一致性验证 [#53117610207](https://github.com/Dremous/geetest-v3-grid/actions/runs/53117610207)、[#53118584541](https://github.com/Dremous/geetest-v3-grid/actions/runs/53118584541)。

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

## 统一数据集评测

`tests/samples/nine/` 是合并后的统一九宫格数据集：

- `real/`：49 张真实样本（`dataset: "grid"`，127 个正确格）；
- `raw/`：691 张 HF raw 截图（`dataset: "hf-geetest-v3-nine"`，1772 个正确格），包含 `0–689.jpg` 及无元数据记录的 `690.jpg`；
- `labels.json`：740 条合并标注（共 1899 个正确格），每条带 `dataset` 字段；
- `metadata/raw_images.json`：HF 原始元数据；`metadata/raw_holdout_labels.json`：历史 45 张 holdout 标注（已归档，不再参与工作流）。

数据集未声明许可证；当前仓库已提交全部 740 张截图与统一标注。`eval-dataset-grid` 工作流运行 `eval_raw.py`，默认评测全部 740 张，并输出总指标与分来源指标；每个模型使用 49 张真实样本上的推荐配置。合并后已触发一次 `clip-vit-base-patch32` 验证运行：

| 模型 | 配置 | 数据集 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 | 平均耗时 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | `all` | 533/740 | 0.896 | 0.837 | 0.866 | 2.40 | 620/740 | 1716/1899 | 169.0 ms/张 |
| `clip-vit-base-patch32` | 同上 | `grid` | 39/49 | 0.928 | 0.913 | 0.921 | 2.55 | 44/49 | 120/127 | — |
| `clip-vit-base-patch32` | 同上 | `hf-geetest-v3-nine` | 494/691 | 0.894 | 0.832 | 0.862 | 2.39 | 576/691 | 1596/1772 | — |

参考运行：[Actions #53111951596](https://github.com/Dremous/geetest-v3-grid/actions/runs/53111951596)。

### 合并前 691 张 raw 子集评测（历史）

合并前曾对 691 张 HF raw 子集单独评测；以下结果保留作为历史记录，当前工作流默认评测全部 740 张合并集：

| 模型 | 配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 | 平均耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 494/691 | 0.894 | 0.832 | 0.862 | 2.39 | 576/691 | 1596/1772 | 330.9 ms/张 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1268 | 597/691 | 0.945 | 0.944 | 0.944 | 2.56 | 666/691 | 1724/1772 | 1249.9 ms/张 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **650/691** | **0.972** | **0.971** | **0.971** | 2.56 | **672/691** | **1731/1772** | 1856.4 ms/张 |

- 三个模型在 691 张图片上均无推理失败样本；SigLIP2 有 41 张未完全匹配，SigLIP 有 94 张，CLIP 有 197 张。
- 阈值来自 49 张真实样本上的推荐配置，未在这 691 张数据上重新扫描或选优。
- 合并前 HF raw 691 张标注（现为 `labels.json` 中 `dataset = "hf-geetest-v3-nine"` 部分）来源：499 张由 HF `option_{label}_{cid}_{cell}.jpg` 正例文件名还原，其中 12 张经人工复核修正；另 192 张原本无可用标注（188 张无任何标注、3 张仅有 hint、以及无元数据的 `690.jpg`），逐张看图复核。最终 487 条为 `hf_positive_files`、12 条为 `audit_corrected`、192 条为 `visual_review`；答案格数分布（1/2/3/4 格）为 169/160/165/197，与归档的 `metadata/raw_holdout_labels.json` 中 45 条记录完全一致。
- 耗时包含原图解码、几何检测、编码和打分，受共享 runner 负载影响，绝对值不宜与仅计视觉编码的“速度对比”表直接比较。
- 691 张历史评测的预测点击分布（1/2/3/4/5 格）：CLIP 240/144/132/150/25，SigLIP 168/167/174/164/18，SigLIP2 173/156/166/192/4。

参考运行：[Actions #53100657151](https://github.com/Dremous/geetest-v3-grid/actions/runs/53100657151)。

## 模型配置

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照（vision int8 约 95 MB，text int8 约 106 MB）
- `siglip2-base-patch16-224`：主候选（vision fp16 约 177 MB，text int8 约 270 MB）

## 运行

通过 GitHub Actions 手动触发：

- `eval-grid`：49 张真实样本子集调试评测（`--dataset grid`），可选择模型；
- `eval-dataset-grid`：对 740 张统一数据集评测，默认三个模型并行，也可选择单个模型；
- `search-clip`：模型参数搜索（可选 `clip-vit-base-patch32`、`siglip-base-patch16-224`、`siglip2-base-patch16-224`，默认 CLIP；默认搜索全部 740 张）与稳健性复核；
- `benchmark-grid`：同一作业内顺序对比 CPU 速度。

本地运行（需先准备模型缓存）：

```bash
pip install -r requirements.txt
python eval_grid.py --model siglip2-base-patch16-224 --dataset grid

python eval_raw.py \
  --model siglip2-base-patch16-224 \
  --data-dir tests/samples/nine \
  --labels-file labels.json \
  --dataset all

python search_clip.py --model siglip-base-patch16-224 --dataset all
```

统一数据集位于 `tests/samples/nine/`，标注为 `labels.json`；`metadata/` 下保留 `raw_images.json` 与归档的 `raw_holdout_labels.json`。`eval_grid.py`、`eval_raw.py` 与 `search_clip.py` 均支持 `--dataset all|grid|hf-geetest-v3-nine` 过滤来源。
