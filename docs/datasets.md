[返回 README](../README.md)

# 统一数据集

`tests/samples/nine/` 是合并后的统一九宫格数据集：

- `real/`：49 张真实样本（`dataset: "grid"`，127 个正确格）；
- `raw/`：691 张 HF raw 截图（`dataset: "hf-geetest-v3-nine"`，1772 个正确格），包含 `0–689.jpg` 及无元数据记录的 `690.jpg`；
- `labels.json`：740 条合并标注（共 1899 个正确格），每条带 `dataset` 字段；
- `metadata/raw_images.json`：HF 原始元数据；`metadata/raw_holdout_labels.json`：历史 45 张 holdout 标注（已归档，不再参与工作流）。

数据集未声明许可证；当前仓库已提交全部 740 张截图与统一标注。

`scripts/eval_grid.py`、`scripts/eval_raw.py` 与 `scripts/search_clip.py` 均支持 `--dataset all|grid|hf-geetest-v3-nine` 过滤来源。`scripts/prepare_hf_dataset.py` 重建 HF raw 子集时必须输出到独立目录，脚本会拒绝覆盖本目录的 `labels.json`。

## 标注来源

合并前 HF raw 691 张标注（现为 `labels.json` 中 `dataset = "hf-geetest-v3-nine"` 部分）来源：499 张由 HF `option_{label}_{cid}_{cell}.jpg` 正例文件名还原，其中 12 张经人工复核修正；另 192 张原本无可用标注（188 张无任何标注、3 张仅有 hint、以及无元数据的 `690.jpg`），逐张看图复核。最终 487 条为 `hf_positive_files`、12 条为 `audit_corrected`、192 条为 `visual_review`；答案格数分布（1/2/3/4 格）为 169/160/165/197，与归档的 `metadata/raw_holdout_labels.json` 中 45 条记录完全一致。
