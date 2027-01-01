#!/usr/bin/env python3
"""在 GitHub Actions 上对比九宫格模型的 CPU 耗时。

生产环境会预计算并缓存标签文本向量，因此核心在线指标是单题 10 张图
（1 张提示图标 + 9 个格子）的视觉编码耗时；文本编码作为冷启动/构建期指标单列。
"""

用法：
    python scripts/benchmark_grid.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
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
    extract_classifier_views,
    extract_views,
)

ROOT = Path(__file__).resolve().parent.parent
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


def dir_file_sizes(model_name: str, model_dir: Path) -> dict[str, float]:
    spec = MODEL_SPECS[model_name]
    if spec.get("architecture") == "classifier":
        model_path = model_dir / spec.get("model_filename", "resnet18.onnx")
        size = model_path.stat().st_size / 1024 / 1024 if model_path.exists() else 0.0
        return {"vision": size, "text": 0.0}
    out = {}
    for key, name in (
        ("vision", "vision_model.onnx"),
        ("text", "text_model.onnx"),
        ("tokenizer", "tokenizer.json"),
    ):
        path = model_dir / name
        out[key] = path.stat().st_size / 1024 / 1024 if path.exists() else 0.0
    return out


def benchmark_model(model_name: str, samples: list[dict], repeats: int) -> dict:
    spec = MODEL_SPECS[model_name]
    model_dir = Path.home() / ".cache" / "grid-bench" / model_name
    ensure_model_files(model_name, model_dir)
    sizes = dir_file_sizes(model_name, model_dir)
    is_classifier = spec.get("architecture") == "classifier"

    t0 = time.perf_counter()
    backbone = ClipBackbone(model_name, model_dir)
    vision_load_s = time.perf_counter() - t0

    text_load_s = 0.0
    text_encode_s = 0.0
    text_count = 0
    text_photo = text_icon = None
    if not is_classifier:
        labels = [
            line.strip()
            for line in (ROOT / "labels.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        t0 = time.perf_counter()
        backbone._ensure_text()
        text_load_s = time.perf_counter() - t0

        photo_texts = [spec["photo_template"].format(x) for x in labels]
        icon_texts = [spec["icon_template"].format(x) for x in labels]
        t0 = time.perf_counter()
        text_photo = backbone.embed_texts(photo_texts, batch_size=32)
        text_icon = backbone.embed_texts(icon_texts, batch_size=32)
        text_encode_s = time.perf_counter() - t0
        text_count = len(photo_texts) + len(icon_texts)

    def views_for(path: Path):
        image = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
        layout = detect_grid_layout(image)
        if layout is None:
            raise RuntimeError(f"geometry detection failed: {path.name}")
        if is_classifier:
            prompt, cells = extract_classifier_views(image, layout)
        else:
            prompt, cells = extract_views(image, layout)
        return [prompt] + cells

    # 预热 ONNX 图优化、线程池和缓存。
    for sample in samples[:3]:
        views = views_for(sample["path"])
        if is_classifier:
            raw = backbone.embed_raw_images(views)
            backbone._normalize(raw)
        else:
            backbone.embed_images(views, batch_size=4)

    vision_ms: list[float] = []
    score_ms: list[float] = []
    for _ in range(repeats):
        for sample in samples:
            views = views_for(sample["path"])
            if is_classifier:
                t0 = time.perf_counter()
                raw = backbone.embed_raw_images(views)
                vision_ms.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                vis = backbone._normalize(raw)
                _ = vis[1:] @ vis[0]
                score_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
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
        "kind": "classifier" if is_classifier else "text_image",
        "vision_mb": sizes["vision"],
        "text_mb": sizes["text"],
        "vision_load_s": vision_load_s,
        "text_load_s": text_load_s,
        "text_encode_s": text_encode_s,
        "text_count": text_count,
        "vision_mean_ms": statistics.mean(vision_ms),
        "vision_median_ms": statistics.median(vision_ms),
        "vision_p95_ms": percentile(vision_ms, 0.95),
        "score_median_ms": statistics.median(score_ms),
        "captchas": len(samples) * repeats,
    }


def render_markdown(results: list[dict], repeats: int, sample_count: int) -> str:
    threads = os.getenv("GRID_ORT_THREADS", "1")
    lines = [
        "## 九宫格模型速度基准",
        "",
        f"- 评测样本：{sample_count} 张真实九宫格",
        f"- 每模型计时题次：{results[0]['captchas'] if results else 0}（{repeats} 轮 × {sample_count} 张）",
        "- 视觉计时从裁切后的提示图和格子图开始，包含 resize/normalize/ONNX 推理，不含原图解码与网格几何检测",
        f"- 视觉输入：每题 10 张图；CLIP/SigLIP `batch_size=4`，ResNet18 固定 `batch=10`；`GRID_ORT_THREADS={threads}`，CPUExecutionProvider",
        "- 文本编码为 2 × 1971 条标签模板（仅 CLIP/SigLIP；ResNet18 无文本模型）；生产环境可在镜像构建期预计算并缓存",
        "",
        "| 模型 | vision 文件 | text 文件 | vision 加载 | text 加载 | 3942 条文本编码 | 单题视觉均值 | 中位数 | P95 | 打分中位数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        if r.get("kind") == "classifier":
            text_mb = text_load = text_encode = "—"
        else:
            text_mb = f"{r['text_mb']:.1f} MB"
            text_load = f"{r['text_load_s']:.2f}s"
            text_encode = f"{r['text_encode_s']:.1f}s"
        lines.append(
            f"| `{r['model']}` | {r['vision_mb']:.1f} MB | {text_mb} | "
            f"{r['vision_load_s']:.2f}s | {text_load} | {text_encode} | "
            f"{r['vision_mean_ms']:.0f} ms | {r['vision_median_ms']:.0f} ms | "
            f"{r['vision_p95_ms']:.0f} ms | {r['score_median_ms']:.2f} ms |"
        )
    lines.extend([
        "",
        "说明：GitHub Actions 共享 runner 的 CPU 型号和负载会变化，跨运行的绝对值仅供同一次作业内横向比较；`resnet18` 的打分阶段为 91 维特征 L2 归一化与余弦相似度。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default=",".join(MODEL_SPECS),
        help="逗号分隔的模型列表，默认按 MODEL_SPECS 顺序评测全部模型",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--summary-file", default="benchmark-summary.md")
    parser.add_argument("--json-file", default="")
    args = parser.parse_args()

    print("Python:", platform.python_version())
    print("Platform:", platform.platform())
    samples = load_samples(DATA_DIR)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    unknown = [m for m in models if m not in MODEL_SPECS]
    if unknown:
        raise SystemExit(f"unknown models: {', '.join(unknown)}")
    results = []
    for model in models:
        print(f"\n=== benchmark {model} ===", flush=True)
        result = benchmark_model(model, samples, args.repeats)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    markdown = render_markdown(results, args.repeats, len(samples))
    Path(args.summary_file).write_text(markdown, encoding="utf-8")
    if args.json_file:
        Path(args.json_file).write_text(
            json.dumps(
                {
                    "sample_count": len(samples),
                    "repeats": args.repeats,
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print("\n" + markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
