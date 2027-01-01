[返回 README](../README.md)

# 模型配置与运行

## 模型配置

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照（vision int8 约 95 MB，text int8 约 106 MB）
- `siglip2-base-patch16-224`：主候选（vision fp16 约 177 MB，text int8 约 270 MB）
- `resnet18`：仓库内置对照模型（`models/resnet18.onnx`，约 43 MB，固定输入 `[10, 3, 224, 224]`，输出 `[10, 91]`；使用 ImageNet mean/std，无文本模型与标签向量）

## GitHub Actions

通过 GitHub Actions 手动触发：

- `eval-grid`：49 张真实样本子集调试评测（`--dataset grid`），可选择模型；
- `eval-dataset-grid`：对 740 张统一数据集评测，默认四个模型并行，也可选择单个模型；
- `search-clip`：模型参数搜索（可选 `clip-vit-base-patch32`、`siglip-base-patch16-224`、`siglip2-base-patch16-224`、`resnet18`，默认 CLIP；默认搜索全部 740 张）与稳健性复核；
- `search-clip-consensus`：在 3 个独立 runner 上并行执行 `search-clip`，汇总并选出跨 runner 的共识参数配置；
- `benchmark-grid`：同一作业内顺序对比 CPU 速度。

## 本地运行

本地运行（CLIP/SigLIP 需先准备模型缓存；`resnet18` 直接使用仓库内置的 `models/resnet18.onnx`）：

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
