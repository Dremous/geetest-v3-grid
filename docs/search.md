[返回 README](../README.md)

# 模型参数搜索

`search-clip` 工作流（`scripts/search_clip.py`）支持通过 `model` 输入选择要搜索参数的模型：`clip-vit-base-patch32`（默认）、`siglip-base-patch16-224`、`siglip2-base-patch16-224`、`resnet18`、`mobileclip-s0`、`mobileclip-s1`、`mobileclip-s2`；搜索默认使用统一数据集 `tests/samples/nine/labels.json` 的全部 740 张样本（1899 个正确格），也可以通过脚本参数 `--dataset all|grid|hf-geetest-v3-nine` 过滤来源。搜索范围为 `dot`/`hist`/`sigmoid` 温度 5–500 共 43 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`absolute` 阈值按当前样本全部原始分数的相邻中点动态扫描，覆盖 min−0.01 至 max+0.01 的完整区间，阈值保留 6 位小数；`max_matches` 固定 5。阈值扫描使用事件扫描实现，结果与逐候选阈值全量评估一致。

CI 中依赖由 `requirements.txt` 固定为精确版本（Python 3.12 / onnxruntime 1.32.0 / NumPy 2.6.0 / Pillow 13.0.0 / tokenizers 0.23.3），所有九宫格评测工作流的 `GRID_ORT_THREADS` 统一设为 `1`，并在摘要中记录 runner 镜像、CPU 型号和依赖版本指纹。实测单线程可消除线程调度造成的差异，但不同 CPU 型号仍可能带来少量推理数值差异（Top 配置约 0–4 张、部分低温或 `relative_max` 配置最多约 12 张），因此权威参数结果使用三 runner 共识搜索。

手动触发方式：

```bash
gh workflow run search-clip.yml --ref main -f model=siglip-base-patch16-224
gh workflow run search-clip-consensus.yml --ref main -f model=clip-vit-base-patch32
```

共识流程 `search-clip-consensus.yml` 在 3 个独立 runner 上并行执行搜索，再按“最差 exact 优先，其次平均 exact、平均 F1、平均点击更少”汇总候选配置。

## 默认模型 CLIP 共识结果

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
