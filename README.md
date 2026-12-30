# geetest-v3-grid

极验 v3 九宫格（3×3 图片点选）求解器模型评测仓库。

从 `captcha-gateway` 抽出的独立评测工程，用于在同一批 38 张真实九宫格样本（100 个正确格子）上比较零样本模型：

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照
- `siglip2-base-patch16-224`：候选主模型

## 运行

通过 GitHub Actions 手动触发 `eval-grid` 工作流并选择模型；评测摘要会写入 Actions Summary。

本地运行（需先准备模型缓存）：

```bash
pip install -r requirements.txt
python eval_grid.py --model siglip2-base-patch16-224
```

样本标注在 `tests/samples/grid/labels.json`。
