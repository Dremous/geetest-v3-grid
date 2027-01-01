[返回 README](../README.md)

# 速度对比

同一次 GitHub Actions 作业（AMD EPYC 9V74，CPUExecutionProvider；`GRID_ORT_THREADS=1`），每模型预热后跑 2 轮 × 49 张真实九宫格。视觉计时包含每题 10 张裁切图的 resize/normalize/ONNX 推理，不含原图解码与几何检测；打分阶段 CLIP/SigLIP 为 9 个格子对 1971 个标签的矩阵相似度计算，ResNet18 为 91 维特征 L2 归一化与余弦相似度。

| 模型 | vision 文件 | text 文件 | vision 加载 | text 加载 | 3942 条文本冷编码 | 单题视觉均值 | 中位数 | P95 | 打分中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | 85.0 MB | 61.5 MB | 0.20s | 0.17s | 79.7s | 585 ms | 585 ms | 589 ms | 0.65 ms |
| `siglip-base-patch16-224` | 94.9 MB | 106.3 MB | 0.12s | 0.15s | 142.7s | 2437 ms | 2439 ms | 2460 ms | 0.82 ms |
| `siglip2-base-patch16-224` | 177.4 MB | 270.3 MB | 0.44s | 1.14s | 147.1s | 3545 ms | 3548 ms | 3569 ms | 0.76 ms |
| `resnet18` | 42.8 MB | — | 0.02s | — | — | 319 ms | 319 ms | 320 ms | 0.08 ms |

相对 CLIP 基线，SigLIP 单题视觉中位数约为 **4.17 倍**，SigLIP2 fp16 约为 **6.06 倍**，SigLIP2 比 SigLIP 约慢 **1.45 倍**；ResNet18 约为 CLIP 的 **0.55 倍**（快约 1.84 倍），但准确率显著低于三个文本-视觉模型，仅作为仓库内置对照保留。四个模型的打分耗时都低于 1 ms，不是瓶颈。

视觉输入规则：CLIP/SigLIP `batch_size=4`，ResNet18 固定 `batch=10`。文本编码只在首次启动或词表变化时发生；部署时可在镜像构建期预计算 photo/icon 两套标签向量并缓存，在线请求不再加载 text 模型或支付 80–147s 冷编码。视觉会话加载约 0.02–0.44s。共享 CI runner 的绝对值会随 CPU 型号和负载变化，跨运行比较应以同一次作业为准。

复现：手动触发 `benchmark-grid` 工作流（`models` 可只填一个模型，`repeats` 控制轮数），或运行 `python scripts/benchmark_grid.py`。工作流会上传 `benchmark-summary.md`、`benchmark-results.json` 与 `runtime.json`。参考运行：[Actions #53153119023](https://github.com/Dremous/geetest-v3-grid/actions/runs/53153119023)。
