[返回 README](../README.md)

# 模型配置与运行

## 模型配置

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照（vision int8 约 95 MB，text int8 约 106 MB）
- `siglip2-base-patch16-224`：主候选（vision fp16 约 177 MB，text int8 约 270 MB）
- `mobileclip-s0`：比 CLIP 更快的候选（vision fp32 约 43 MB，text int8 约 41 MB）
- `mobileclip-s1`：高精度候选（vision fp32 约 82 MB，text int8 约 61 MB）
- `mobileclip-s2`：高精度候选（vision fp32 约 136 MB，text int8 约 61 MB）
- `resnet18`：仓库内置对照模型（`models/resnet18.onnx`，约 43 MB，固定输入 `[10, 3, 224, 224]`，输出 `[10, 91]`；使用 ImageNet mean/std，无文本模型与标签向量）

所有脚本统一放在 `scripts/`，从仓库根目录运行；脚本内部按自身位置定位仓库根目录，`models/`、`labels.txt` 与 `tests/samples/nine` 不依赖当前工作目录。

## GitHub Actions

通过 GitHub Actions 手动触发：

- `eval-grid`：49 张真实样本子集调试评测（`--dataset grid`），可选择模型并上传摘要 artifact；
- `eval-dataset-grid`：对 740 张统一数据集评测，默认全部模型并行，也可选择单个模型；
- `search-clip`：模型参数搜索（可选 `clip-vit-base-patch32`、`siglip-base-patch16-224`、`siglip2-base-patch16-224`、`resnet18`、`mobileclip-s0`、`mobileclip-s1`、`mobileclip-s2`，默认 CLIP；默认搜索全部 740 张）与稳健性复核；
- `search-clip-consensus`：在 3 个独立 runner 上并行执行 `search-clip`，汇总并选出跨 runner 的共识参数配置；
- `benchmark-grid`：同一作业内顺序对比 CPU 速度，可通过 `models` 指定单个/多个模型（如 `resnet18`），通过 `repeats` 指定轮数，上传摘要、JSON 与运行环境 artifact。

## 脚本职责

| 脚本 | 用途 |
| --- | --- |
| `scripts/grid_solver.py` | 九宫格求解核心：几何检测、模型文件校验/复制、视觉与文本推理、打分与选格 |
| `scripts/eval_grid.py` | 49 张真实样本子集评测（`--dataset grid`），可切换模型与配置 |
| `scripts/eval_raw.py` | 统一数据集（740 张）评测，输出分来源指标与失败样本 |
| `scripts/search_clip.py` | 参数搜索：method/温度/选格规则与 `absolute` 阈值扫描、5 折交叉验证 |
| `scripts/search_consensus.py` | 汇总三 runner 搜索结果并选出共识配置 |
| `scripts/benchmark_grid.py` | 同作业内多模型 CPU 速度基准 |
| `scripts/prepare_hf_dataset.py` | 从 HuggingFace 重建 HF raw 子集到独立目录；拒绝覆盖 `tests/samples/nine` |
| `scripts/eval_holdout.py` | 历史阈值迁移脚本（旧 38 张操作点），不在当前 740 张主工作流中 |

## 本地运行

本地运行（CLIP/SigLIP 需先准备模型缓存；`resnet18` 直接使用仓库内置的 `models/resnet18.onnx`）：

```bash
pip install -r requirements.txt
python scripts/eval_grid.py --model siglip2-base-patch16-224 --dataset grid

python scripts/eval_raw.py \
  --model siglip2-base-patch16-224 \
  --data-dir tests/samples/nine \
  --labels-file labels.json \
  --dataset all

python scripts/search_clip.py --model siglip-base-patch16-224 --dataset all

python scripts/benchmark_grid.py --models resnet18 --repeats 1
```

统一数据集位于 `tests/samples/nine/`，标注为 `labels.json`；`metadata/` 下保留 `raw_images.json` 与归档的 `raw_holdout_labels.json`。`eval_grid.py`、`eval_raw.py` 与 `search_clip.py` 均支持 `--dataset all|grid|hf-geetest-v3-nine` 过滤来源；`GRID_ORT_THREADS` 代码默认值与 CI 一致为 `1`。
