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

## 模型配置

- `clip-vit-base-patch32`：现有基线
- `siglip-base-patch16-224`：轻量对照（vision int8 约 95 MB，text int8 约 106 MB）
- `siglip2-base-patch16-224`：主候选（vision fp16 约 177 MB，text int8 约 270 MB）

## 运行

通过 GitHub Actions 手动触发 `eval-grid` 工作流并选择模型；评测摘要会写入 Actions Summary。速度基准使用 `benchmark-grid` 工作流，一次作业内顺序对比三个模型。

本地运行（需先准备模型缓存）：

```bash
pip install -r requirements.txt
python eval_grid.py --model siglip2-base-patch16-224
```

样本标注在 `tests/samples/grid/labels.json`。
