[返回 README](../README.md)

# 速度对比

同一次 GitHub Actions 作业（AMD EPYC 9V74，CPUExecutionProvider；`GRID_ORT_THREADS=1`），每模型预热后跑 2 轮 × 49 张真实九宫格。视觉计时包含每题 10 张裁切图的 resize/normalize/ONNX 推理，不含原图解码与几何检测；打分阶段 CLIP/SigLIP 为 9 个格子对 1971 个标签的矩阵相似度计算，ResNet18 为 91 维特征 L2 归一化与余弦相似度。

| 模型 | vision 文件 | text 文件 | vision 加载 | text 加载 | 3942 条文本冷编码 | 单题视觉均值 | 中位数 | P95 | 打分中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | 85.0 MB | 61.5 MB | 0.19s | 0.17s | 78.2s | 588 ms | 588 ms | 591 ms | 0.66 ms |
| `mobileclip-s0` | 43.4 MB | 40.8 MB | 0.05s | 0.10s | 77.4s | 524 ms | 523 ms | 528 ms | 0.65 ms |
| `mobileclip-s1` | 82.1 MB | 61.1 MB | 0.07s | 0.14s | 79.8s | 980 ms | 979 ms | 987 ms | 0.65 ms |
| `mobileclip-s2` | 136.4 MB | 61.1 MB | 0.14s | 0.13s | 79.9s | 1585 ms | 1586 ms | 1592 ms | 0.66 ms |
| `siglip-base-patch16-224` | 94.9 MB | 106.3 MB | 0.12s | 0.15s | 142.7s | 2437 ms | 2439 ms | 2460 ms | 0.82 ms |
| `siglip2-base-patch16-224` | 177.4 MB | 270.3 MB | 0.44s | 1.14s | 147.1s | 3545 ms | 3548 ms | 3569 ms | 0.76 ms |
| `resnet18` | 42.8 MB | — | 0.02s | — | — | 319 ms | 319 ms | 320 ms | 0.08 ms |

MobileCLIP 与 CLIP 为同一次作业结果：`mobileclip-s0` 单题视觉中位数 523 ms，约为 CLIP 的 **0.89 倍**（快约 11%），且 49 张精度为 45/49（CLIP 39/49）；`mobileclip-s1` 979 ms、`mobileclip-s2` 1586 ms，分别为 CLIP 的 **1.66 倍、2.70 倍**，精度更高（absolute 45/49、46/49）但速度不满足“比 CLIP 更快”。相对 CLIP 基线，SigLIP 单题视觉中位数约为 **4.17 倍**，SigLIP2 fp16 约为 **6.06 倍**，SigLIP2 比 SigLIP 约慢 **1.45 倍**；ResNet18 约为 CLIP 的 **0.55 倍**（快约 1.84 倍），但准确率显著低于文本-视觉模型，仅作为仓库内置对照保留。所有模型的打分耗时都低于 1 ms，不是瓶颈。

视觉输入规则：CLIP/SigLIP/MobileCLIP `batch_size=4`，ResNet18 固定 `batch=10`。文本编码只在首次启动或词表变化时发生；部署时可在镜像构建期预计算 photo/icon 两套标签向量并缓存，在线请求不再加载 text 模型或支付 80–147s 冷编码。视觉会话加载约 0.02–0.44s。共享 CI runner 的绝对值会随 CPU 型号和负载变化，跨运行比较应以同一次作业为准。

复现：手动触发 `benchmark-grid` 工作流（`models` 可只填一个模型，`repeats` 控制轮数），或运行 `python scripts/benchmark_grid.py`。工作流会上传 `benchmark-summary.md`、`benchmark-results.json` 与 `runtime.json`。参考运行：CLIP 与 MobileCLIP 同作业对比 [Actions #53254416912](https://github.com/Dremous/geetest-v3-grid/actions/runs/53254416912)；历史 SigLIP/SigLIP2/ResNet18 对比 [Actions #53153119023](https://github.com/Dremous/geetest-v3-grid/actions/runs/53153119023)。
