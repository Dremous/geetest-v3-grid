# geetest-v3-grid

极验 v3 九宫格（3×3 图片点选）求解器模型评测仓库。

从 `captcha-gateway` 抽出的独立评测工程，用于在同一批 38 张真实九宫格样本（100 个正确格子）上比较零样本模型。

## 评测结果

38 张真实样本、`dot` + 最多 5 格：

| 模型 | 最佳配置 | 精确匹配 | F1 | 说明 |
| --- | --- | ---: | ---: | --- |
| `clip-vit-base-patch32` | 默认 `dot` T=150，absolute 0.003 | 29/38 | 0.913 | 现有基线 |
| `clip-vit-base-patch32` | `dot` T=200，absolute 0.004 | 31/38 | 0.933 | 基线最佳阈值 |
| `siglip-base-patch16-224` | `dot` T=150，relative 0.1458 | 36/38 | 0.975 | 轻量对照 |
| `siglip-base-patch16-224` | `dot` T=200，absolute 0.0017 | 36/38 | 0.975 | 轻量对照 |
| `siglip2-base-patch16-224` | `dot` T=200，absolute 0.002 | **37/38** | **0.980** | 主候选；仅 `095311_click_02.jpg` 未完全匹配 |

注意：`siglip2-base-patch16-224` 的 `vision_model_quantized.onnx`（int8）会严重损伤线框图标识别，评测只有 12/38；改用 `vision_model_fp16.onnx` 后为 37/38。因此 SigLIP2 评测配置固定使用 fp16 视觉塔。

## 模型配置

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照（vision int8 约 95 MB，text int8 约 106 MB）
- `siglip2-base-patch16-224`：主候选（vision fp16 约 177 MB，text int8 约 270 MB）

## 运行

通过 GitHub Actions 手动触发 `eval-grid` 工作流并选择模型；评测摘要会写入 Actions Summary。

本地运行（需先准备模型缓存）：

```bash
pip install -r requirements.txt
python eval_grid.py --model siglip2-base-patch16-224
```

样本标注在 `tests/samples/grid/labels.json`。
