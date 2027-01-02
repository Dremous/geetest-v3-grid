# geetest-v3-grid

极验 v3 九宫格（3×3 图片点选）求解器模型评测仓库。

从 `captcha-gateway` 抽出的独立评测工程，使用统一九宫格数据集 `tests/samples/nine`：包含 49 张真实样本（127 个正确格子）和 691 张 HuggingFace raw 截图（1772 个正确格子），共 740 张 / 1899 个正确格子，统一标注为 `labels.json`。

## 当前结论

- **49 张真实样本**：主候选 `siglip2-base-patch16-224`（`dot` T=200，absolute 0.002）达到 **48/49**，F1 0.984；`siglip-base-patch16-224` 为 47/49，CLIP 基线为 39/49。
- **比 CLIP 更快且更准的候选**：`mobileclip-s0`（fp32 视觉塔 + int8 文本塔，`direct`，absolute 0.493094）49 张真实样本 45/49，F1 0.964，同一作业单题视觉中位数 523 ms，比 CLIP（39/49，588 ms）更快。`mobileclip-s1`、`mobileclip-s2` 精度更高（49 张 absolute 下 45/49、46/49），但单题视觉 979 ms、1586 ms，慢于 CLIP。
- **MobileCLIP 740 张统一数据集**：`mobileclip-s0` 620/740（F1 0.935），`mobileclip-s1` 654/740（F1 0.948），`mobileclip-s2` 653/740（F1 0.954）；均显著高于 CLIP 共识配置的 538.67/740（F1 0.868）。
- **740 张统一数据集**：CLIP 三 runner 共识推荐 `dot` T=180、absolute 0.003033，平均精确匹配 538.67/740，F1 0.868，平均点击 2.46；`dot` T=185 在三次运行中均为 538/740，是波动最小的次选。
- **691 张历史 raw 子集**：SigLIP2 650/691，SigLIP 597/691，CLIP 494/691。
- **自带 ResNet18 对照模型**：仓库内置 `models/resnet18.onnx`（43 MB，固定 batch 10、输出 91 维特征），49 张真实样本 20/49（F1 0.651），740 张统一数据集 268/740（F1 0.678），低于现有复现模型，仅作为对照保留。
- **速度**：49 张 × 2 轮单线程单题视觉中位数：CLIP 588 ms、MobileCLIP S0 523 ms / S1 979 ms / S2 1586 ms（与 CLIP 同一作业），SigLIP 2439 ms、SigLIP2 fp16 3548 ms、ResNet18 319 ms；标签打分 0.08–0.82 ms，不是瓶颈。
- **可复现性**：`requirements.txt` 固定精确依赖版本，九宫格评测工作流统一 `GRID_ORT_THREADS=1`，摘要记录 runner 镜像、CPU 和依赖指纹；权威参数结果使用三 runner 共识流程。

## 快速开始

### GitHub Actions

| 工作流 | 用途 |
| --- | --- |
| `eval-grid` | 49 张真实样本子集调试评测，可选择模型，上传摘要 artifact |
| `eval-dataset-grid` | 740 张统一数据集评测，默认全部模型并行（可用 `model` 指定单个模型） |
| `search-clip` | 模型参数搜索（默认全部 740 张）与稳健性复核 |
| `search-clip-consensus` | 3 个独立 runner 并行搜索并汇总共识参数 |
| `benchmark-grid` | 同一作业内顺序对比 CPU 速度，可选模型，上传摘要与 JSON artifact |

```bash
gh workflow run search-clip-consensus.yml --ref main -f model=clip-vit-base-patch32
gh workflow run benchmark-grid.yml --ref main -f models=resnet18 -f repeats=1
```

### 本地运行

```bash
pip install -r requirements.txt
python scripts/eval_raw.py \
  --model siglip2-base-patch16-224 \
  --data-dir tests/samples/nine \
  --labels-file labels.json \
  --dataset all
```

更多命令见 [模型配置与运行](docs/running.md)。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `scripts/` | 评测、搜索、速度基准与数据重建脚本；统一从仓库根目录运行 |
| `models/` | 仓库内置 ResNet18 模型，仅此模型纳入版本控制 |
| `tests/samples/nine/` | 740 张统一数据集、`labels.json` 与元数据 |
| `.github/workflows/` | 五个手动触发的评测与搜索工作流 |
| `docs/` | 评测结果、参数搜索、数据集、速度与运行说明 |
| `labels.txt` | CLIP/SigLIP 共用 1971 条标签词表 |

## 结果摘要：49 张真实样本

| 模型 | 最佳配置 | 精确匹配 | F1 | TopK 全中 |
| --- | --- | ---: | ---: | ---: |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 39/49 | 0.921 | 44/49 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1268（或 `dot` T=200，absolute 0.0027） | 47/49 | 0.980 | 48/49 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **48/49** | **0.984** | 48/49 |
| `mobileclip-s0` | `direct`，absolute 0.493094 | 45/49 | 0.964 | 47/49 |
| `mobileclip-s1` | `direct`，absolute 0.503018 | 45/49 | 0.964 | 47/49 |
| `mobileclip-s2` | `direct`，absolute 0.517186 | 46/49 | 0.976 | 48/49 |
| `resnet18` | `direct`，relative 0.6452 | 20/49 | 0.651 | 26/49 |

## 模型来源

除特别说明外，模型均来自 HuggingFace 公开仓库，按固定 revision 下载；具体文件、大小与 SHA-256 固定在 `scripts/grid_solver.py` 的 `MODEL_SPECS` 中，同仓库的 `tokenizer.json` 与 `preprocessor_config.json` 也会一并校验下载。

| 模型 | 来源仓库 | Revision | 使用文件 |
| --- | --- | --- | --- |
| `clip-vit-base-patch32` | [`Xenova/clip-vit-base-patch32`](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) | `6b7c523` | `onnx/vision_model_quantized.onnx`、`onnx/text_model_quantized.onnx` |
| `siglip-base-patch16-224` | [`Xenova/siglip-base-patch16-224`](https://huggingface.co/Xenova/siglip-base-patch16-224/tree/4649052661e53c7000355844105f8a1792088239) | `4649052` | `onnx/vision_model_quantized.onnx`、`onnx/text_model_quantized.onnx` |
| `siglip2-base-patch16-224` | [`onnx-community/siglip2-base-patch16-224-ONNX`](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/tree/dedd1e35000301332db9d8d769b3c0f9d5af72ad) | `dedd1e3` | `onnx/vision_model_fp16.onnx`、`onnx/text_model_quantized.onnx` |
| `mobileclip-s0` | [`Xenova/mobileclip_s0`](https://huggingface.co/Xenova/mobileclip_s0/tree/757d59c9c6870a76a4b0306f05f5061bca15c39f) | `757d59c` | `onnx/vision_model.onnx`（fp32）、`onnx/text_model_quantized.onnx` |
| `mobileclip-s1` | [`Xenova/mobileclip_s1`](https://huggingface.co/Xenova/mobileclip_s1/tree/48c0a9f89ff272544d1f2595483011a183fd1a52) | `48c0a9f` | `onnx/vision_model.onnx`（fp32）、`onnx/text_model_quantized.onnx` |
| `mobileclip-s2` | [`Xenova/mobileclip_s2`](https://huggingface.co/Xenova/mobileclip_s2/tree/0c311c620b36a2270b851db7bef9135f3eaae5d7) | `0c311c6` | `onnx/vision_model.onnx`（fp32）、`onnx/text_model_quantized.onnx` |
| `resnet18` | 仓库内置 `models/resnet18.onnx` | — | 外部提供的固定 batch=10 图像分类 ONNX，SHA-256 `2085490e...b99bedc` |

## 注意事项

- `siglip2-base-patch16-224` 必须使用 fp16 视觉塔：int8 版本在旧 38 张上仅 12/38，fp16 为 37/38（当前 49 张为 48/49）。
- `resnet18` 为外部提供的固定 batch=10（提示图 + 9 格）图像分类模型，输出 10×91 特征；按原项目 v3 适配方式裁切左下角 40×40 提示框，并把 112×112 格子先缩放到 100×86 宽高比。仓库自带模型文件，无需下载文本模型或标签向量。
- CLIP/SigLIP/SigLIP2 的代码初始默认值仍是 `dot` T=10、absolute 0.003；直接使用默认配置在 49 张上 SigLIP/SigLIP2 只有 8/49 和 10/49，接入时必须显式配置已验证的 T 和阈值。MobileCLIP 的已验证配置已写入 `grid_solver.py` 与 `eval_raw.py`（`direct` + absolute）；其视觉塔必须使用 fp32 `vision_model.onnx`（int8 视觉塔精度严重下降且推理更慢），文本 tokenizer 使用 EOS 49407 padding。`eval_grid` 中的 `gap` 选格结果略高（S1 46/49、S2 47/49），但生产 `GridSolver` 目前只支持 `absolute`/`relative_max`，上表列出的是可直接落地的配置。
- GitHub 托管 runner 的单线程结果仍可能因 CPU 型号出现少量数值差异，最终参数以共识搜索为准。
- 数据集未声明许可证；当前仓库已提交全部 740 张截图与统一标注，标注来源见 [统一数据集](docs/datasets.md)。

## 文档导航

- [评测结果](docs/evaluation.md)：49 张真实样本完整结果、740 张合并集评测、历史 691 张 raw 评测与失败统计。
- [模型参数搜索](docs/search.md)：搜索范围、`absolute` 精细扫描、依赖固定与单线程、三 runner 共识结果和 Actions 链接。
- [统一数据集](docs/datasets.md)：`tests/samples/nine` 目录结构、标注文件、历史 holdout、许可证与标注来源。
- [速度对比](docs/benchmark.md)：各模型文件大小、视觉/文本编码与打分耗时、计时规则。
- [模型配置与运行](docs/running.md)：模型配置、工作流列表、脚本职责、本地命令与 `--dataset` 参数。
