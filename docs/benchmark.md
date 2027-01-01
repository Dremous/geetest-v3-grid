[返回 README](../README.md)

# 速度对比

同一台 GitHub Actions runner（AMD EPYC 9V74，4 vCPU；`GRID_ORT_THREADS=2`，CPUExecutionProvider），每模型预热后跑 2 轮 × 38 题。视觉计时包含每题 10 张裁切图的 resize/normalize/ONNX 推理，不含原图解码与几何检测；打分是 9 个格子对 1971 个标签的矩阵相似度计算。

| 模型 | vision 文件 | text 文件 | 3942 条文本冷编码 | 单题视觉中位数 | P95 | 打分中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-base-patch32` | 85.0 MB | 61.5 MB | 39.8s | 311ms（约 31ms/图） | 353ms | 8.90ms |
| `siglip-base-patch16-224` | 94.9 MB | 106.3 MB | 79.1s | 1240ms（约 124ms/图） | 1288ms | 8.61ms |
| `siglip2-base-patch16-224` | 177.4 MB | 270.3 MB | 78.0s | 1816ms（约 182ms/图） | 1866ms | 8.79ms |

相对 CLIP 基线，SigLIP 单题视觉中位数约为 **3.99 倍**，SigLIP2 fp16 约为 **5.84 倍**；SigLIP2 比 SigLIP 约慢 **1.46 倍**。三个模型的标签打分耗时都约 9ms，不是瓶颈。

文本编码只在首次启动或词表变化时发生；部署时可在镜像构建期预计算 photo/icon 两套标签向量并缓存，在线请求不再加载 text 模型或支付 39–79s 冷编码。视觉会话加载约 0.1–0.4s。共享 CI runner 的绝对值会随负载变化，跨运行比较应以同一次作业为准。

复现：手动触发 `benchmark-grid` 工作流，或运行 `python benchmark_grid.py`。参考运行：[Actions #52655447906](https://github.com/Dremous/geetest-v3-grid/actions/runs/52655447906)。
