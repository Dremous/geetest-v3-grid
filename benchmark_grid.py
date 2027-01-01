#!/usr/bin/env python3
"""在 GitHub Actions 上对比九宫格模型的 CPU 耗时。

生产环境会预计算并缓存标签文本向量，因此核心在线指标是单题 10 张图
（1 张提示图标 + 9 个格子）的视觉编码耗时；文本编码作为冷启动/构建期指标单列。
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from grid_solver import (
    MODEL_SPECS,
    ClipBackbone,
    _softmax,
    detect_grid_layout,
    ensure_model_files,
    extract_views,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "tests" / "samples" / "nine"


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def load_samples(data_dir: Path) -> list[dict]:
    entries = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    entries = [entry for entry in entries if entry.get("dataset") == "grid"]
    for entry in entries:
        entry["path"] = data_dir / entry["file"]
    return entries


def dir_file_sizes(model_dir: Path) -> dict[str, float]:
    out = {}
    for name in ("vision_model.onnx", "text_model.onnx", "tokenizer.json"):
        path = model_dir / name
        out[name] = path.stat().st_size / 1024 / 1024 if path.exists() else 0.0
    return out


def benchmark_model(model_name: str, samples: list[dict], repeats: int) -> dict:
    spec = MODEL_SPECS[model_name]
    model_dir = Path.home() / ".cache" / "grid-bench" / model_name
    ensure_model_files(model_name, model_dir)
    sizes = dir_file_sizes(model_dir)

    t0 = time.perf_counter()
    backbone = ClipBackbone(model_name, model_dir)
    vision_load_s = time.perf_counter() - t0

    labels = [
        line.strip()
        for line in (ROOT / "labels.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    t0 = time.perf_counter()
    text_session, tokenizer = backbone._ensure_text()
    text_load_s = time.perf_counter() - t0

    photo_texts = [spec["photo_template"].format(x) for x in labels]
    icon_texts = [spec["icon_template"].format(x) for x in labels]
    t0 = time.perf_counter()
    text_photo = backbone.embed_texts(photo_texts, batch_size=32)
    text_icon = backbone.embed_texts(icon_texts, batch_size=32)
    text_encode_s = time.perf_counter() - t0

    def views_for(path: Path):
        image = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
        layout = detect_grid_layout(image)
        if layout is None:
            raise RuntimeError(f"geometry detection failed: {path.name}")
        prompt, cells = extract_views(image, layout)
        return [prompt] + cells

    # 预热 ONNX 图优化、线程池和缓存。
    for sample in samples[:3]:
        views = views_for(sample["path"])
        backbone.embed_images(views, batch_size=4)

    vision_ms: list[float] = []
    score_ms: list[float] = []
    for _ in range(repeats):
        for sample in samples:
            views = views_for(sample["path"])
            t0 = time.perf_counter()
            vis = backbone.embed_images(views, batch_size=4)
            vision_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            prompt_cos = text_icon @ vis[0]
            cell_cos = vis[1:] @ text_photo.T
            prompt_probs = _softmax(prompt_cos * spec["default_temperature"])
            cell_probs = _softmax(cell_cos * spec["default_temperature"], axis=1)
            _ = cell_probs @ prompt_probs
            score_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": model_name,
        "vision_mb": sizes["vision_model.onnx"],
        "text_mb": sizes["text_model.onnx"],
        "vision_load_s": vision_load_s,
        "text_load_s": text_load_s,
        "text_encode_s": text_encode_s,
        "text_count": len(photo_texts) + len(icon_texts),
        "vision_mean_ms": statistics.mean(vision_ms),
        "vision_median_ms": statistics.median(vision_ms),
        "vision_p95_ms": percentile(vision_ms, 0.95),
        "score_median_ms": statistics.median(score_ms),
        "captchas": len(samples) * repeats,
    }


def render_markdown(results: list[dict], repeats: int) -> str:
    lines = [
        "## 九宫格模型速度基准",
        "",
        "- 评测样本：38 张真实九宫格",
        f"- 每模型计时题次：{results[0]['captchas'] if results else 0}（{repeats} 轮 × 38 张）",
        "- 视觉计时从裁切后的提示图和格子图开始，包含 resize/normalize/ONNX 推理，不含原图解码与网格几何检测",
        "- 视觉输入：每题 10 张图，`batch_size=4`，`GRID_ORT_THREADS=2`，CPUExecutionProvider",
        "- 文本编码为 2 × 1971 条标签模板；生产环境可在镜像构建期预计算并缓存",
        "",
        "| 模型 | vision 文件 | text 文件 | vision 加载 | text 加载 | 3942 条文本编码 | 单题视觉均值 | 中位数 | P95 | 打分中位数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['model']}` | {r['vision_mb']:.1f} MB | {r['text_mb']:.1f} MB | "
            f"{r['vision_load_s']:.2f}s | {r['text_load_s']:.2f}s | {r['text_encode_s']:.1f}s | "
            f"{r['vision_mean_ms']:.0f} ms | {r['vision_median_ms']:.0f} ms | "
            f"{r['vision_p95_ms']:.0f} ms | {r['score_median_ms']:.2f} ms |"
        )
    lines.extend([
        "",
        "说明：GitHub Actions 共享 runner 的 CPU 型号和负载会变化，跨运行的绝对值仅供同一次作业内横向比较。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="clip-vit-base-patch32,siglip-base-patch16-224,siglip2-base-patch16-224",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--summary-file", default="benchmark-summary.md")
    args = parser.parse_args()

    print("Python:", platform.python_version())
    print("Platform:", platform.platform())
    samples = load_samples(DATA_DIR)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    results = []
    for model in models:
        print(f"\n=== benchmark {model} ===", flush=True)
        result = benchmark_model(model, samples, args.repeats)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    markdown = render_markdown(results, args.repeats)
    Path(args.summary_file).write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
