#!/usr/bin/env python3
"""在统一九宫格数据集（默认 740 张：49 张真实 + 691 张 HF raw）上评测模型。

读取 labels.json 的完整标注，可用 --dataset 按来源过滤；用各模型在 49 张真实样本上
选出的推荐配置计算精确匹配、P/R/F1、平均点击和 TopK 指标，并输出分来源指标。
无法解码、检测或编码的样本按预测为空计入指标，并在结果中列出失败原因。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from eval_grid import _cells_text, compute_scores
from grid_solver import MODEL_SPECS, GridSolver, select_matches

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "tests" / "samples" / "nine"

# 49 张真实测试样本上选出的推荐配置（不是在本数据集上重新调参）。
RECOMMENDED_CONFIGS: dict[str, dict] = {
    "clip-vit-base-patch32": {
        "method": "dot",
        "temperature": 200.0,
        "mode": "absolute",
        "threshold": 0.004,
    },
    "siglip-base-patch16-224": {
        "method": "dot",
        "temperature": 150.0,
        "mode": "relative_max",
        "threshold": 0.1268,
    },
    "siglip2-base-patch16-224": {
        "method": "dot",
        "temperature": 200.0,
        "mode": "absolute",
        "threshold": 0.002,
    },
    "resnet18": {
        "method": "direct",
        "temperature": 10.0,
        "mode": "relative_max",
        "threshold": 0.6452,
    },
    # MobileCLIP 候选的临时配置；待 49 张真实样本搜索结果确认后再更新。
    "mobileclip-s0": {
        "method": "dot",
        "temperature": 10.0,
        "mode": "absolute",
        "threshold": 0.003,
    },
    "mobileclip-s1": {
        "method": "dot",
        "temperature": 10.0,
        "mode": "absolute",
        "threshold": 0.003,
    },
    "mobileclip-s2": {
        "method": "dot",
        "temperature": 10.0,
        "mode": "absolute",
        "threshold": 0.003,
    },
}


def evaluate_labeled(
    labeled: list[dict],
    predictions: dict[str, list[int]],
    scores_by_name: dict[str, object],
) -> dict:
    exact = tp = fp = fn = 0
    topk_exact = topk_hit = topk_total = 0
    clicks = 0
    true_cells = 0
    failures: list[dict] = []
    for entry in labeled:
        name = Path(entry["file"]).name
        true = {int(x) for x in entry["matches"]}
        pred = set(predictions.get(name, []))
        clicks += len(pred)
        true_cells += len(true)
        exact += int(pred == true)
        tp += len(pred & true)
        fp += len(pred - true)
        fn += len(true - pred)

        scores = scores_by_name.get(name)
        k = len(true)
        topk_total += k
        if scores is None:
            topk_pred: set[int] = set()
        else:
            order = sorted(range(9), key=lambda i: float(scores[i]), reverse=True)[:k]
            topk_pred = set(order)
        topk_exact += int(topk_pred == true)
        topk_hit += len(topk_pred & true)

        if pred != true:
            failures.append(
                {
                    "file": entry["file"],
                    "challenge_id": entry.get("challenge_id"),
                    "true": sorted(true),
                    "predicted": sorted(pred),
                }
            )

    n = len(labeled)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "true_cells": true_cells,
        "exact": exact,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_clicks": clicks / n if n else 0.0,
        "topk_exact": topk_exact,
        "topk_hit": topk_hit,
        "topk_total": topk_total,
        "failures": failures,
    }


def render_markdown(payload: dict) -> str:
    cfg = payload["config"]
    mode = cfg["mode"]
    rule = (
        f"`relative_max` × {cfg['threshold']:.4f}"
        if mode == "relative_max"
        else f"`absolute` {cfg['threshold']:.4f}"
    )
    m = payload["metrics"]
    lines = [
        f"## 九宫格数据集评测（{m['n']} 张）",
        "",
        f"- **模型**：`{payload['model']}`",
        f"- **配置**：`{cfg['method']}` · T={cfg['temperature']:g} · {rule} · max_matches={payload['max_matches']}",
        f"- **数据集过滤**：`{payload['dataset']}`",
        f"- **样本**：{m['n']} 张 / {m['true_cells']} 个正确格子（`{payload['labels_file']}`）",
        f"- **预测点击分布**：{payload['click_distribution_text']}",
        f"- **平均耗时**：{payload['avg_ms_per_image']:.1f} ms/张（几何检测 + 编码 + 打分；模型初始化 {payload['init_seconds']:.1f} s 另计）",
        "",
        "| 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {m['exact']}/{m['n']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
        f"{m['avg_clicks']:.2f} | {m['topk_exact']}/{m['n']} | {m['topk_hit']}/{m['topk_total']} |",
    ]

    by_dataset = payload.get("metrics_by_dataset") or {}
    if by_dataset:
        lines.extend(
            [
                "",
                "### 分来源指标",
                "",
                "| 数据集 | 样本 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, dm in by_dataset.items():
            lines.append(
                f"| `{name}` | {dm['n']} | {dm['exact']}/{dm['n']} | {dm['precision']:.3f} | "
                f"{dm['recall']:.3f} | {dm['f1']:.3f} | {dm['avg_clicks']:.2f} | "
                f"{dm['topk_exact']}/{dm['n']} |"
            )

    if payload["inference_errors"]:
        lines.extend(["", f"### 推理失败（{len(payload['inference_errors'])}）", ""])
        for item in payload["inference_errors"][:30]:
            lines.append(f"- `{item['file']}`: {item['error']}")
        if len(payload["inference_errors"]) > 30:
            lines.append(f"- 其余 {len(payload['inference_errors']) - 30} 张见 JSON 结果")

    lines.extend(
        [
            "",
            f"<details><summary><b>未完全匹配：{len(m['failures'])} 张</b></summary>",
            "",
            "| 样本 | 正确答案 | 预测 |",
            "| --- | --- | --- |",
        ]
    )
    if m["failures"]:
        for item in m["failures"]:
            lines.append(
                f"| `{item['file']}` | {_cells_text(item['true'])} | {_cells_text(item['predicted'])} |"
            )
    else:
        lines.append("| — | 全部匹配 | — |")
    lines.extend(["", "</details>", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="包含 raw/、real/ 与 labels.json 的统一数据集目录",
    )
    parser.add_argument(
        "--labels-file",
        default="labels.json",
        help="数据目录下的标注文件名（默认 labels.json）",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "grid", "hf-geetest-v3-nine"],
        help="按来源过滤评测样本（默认 all，即 740 张合并集）",
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--summary-file", default="")
    parser.add_argument("--json-file", default="")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    labeled_path = data_dir / args.labels_file
    if not labeled_path.exists():
        raise SystemExit(f"未找到标注文件: {labeled_path}")
    labeled = json.loads(labeled_path.read_text(encoding="utf-8"))
    if not labeled:
        raise SystemExit(f"标注文件为空: {labeled_path}")
    if args.dataset != "all":
        labeled = [e for e in labeled if e.get("dataset") == args.dataset]
        if not labeled:
            raise SystemExit(f"过滤 dataset={args.dataset} 后没有样本")

    cfg = RECOMMENDED_CONFIGS[args.model]
    model_dir = args.model_dir or str(Path.home() / ".cache" / "grid-models" / args.model)

    t_init = time.perf_counter()
    solver = GridSolver(model_name=args.model, model_dir=model_dir, auto_download=True)
    init_seconds = time.perf_counter() - t_init

    predictions: dict[str, list[int]] = {}
    scores_by_name: dict[str, object] = {}
    inference_errors: list[dict] = []
    click_counter: Counter[int] = Counter()
    total_seconds = 0.0
    total = len(labeled)

    for index, entry in enumerate(labeled, 1):
        rel_file = entry["file"]
        path = data_dir / rel_file
        name = path.name
        t0 = time.perf_counter()
        try:
            encoded = solver.encode_grid(path.read_bytes())
            scores = compute_scores(encoded, cfg["method"], cfg["temperature"])
            selected = select_matches(
                scores,
                cfg["threshold"],
                max_matches=solver.max_matches,
                mode=cfg["mode"],
            )
            predictions[name] = sorted(selected)
            scores_by_name[name] = scores
            click_counter[len(selected)] += 1
        except Exception as exc:
            inference_errors.append(
                {"file": rel_file, "error": f"{type(exc).__name__}: {exc}"}
            )
        total_seconds += time.perf_counter() - t0
        if index % 100 == 0 or index == total:
            print(
                f"进度 {index}/{total}: ok={len(predictions)} errors={len(inference_errors)}",
                flush=True,
            )

    metrics = evaluate_labeled(labeled, predictions, scores_by_name)
    metrics_by_dataset = {}
    for dataset_name in sorted({e.get("dataset") for e in labeled if e.get("dataset")}):
        subset = [e for e in labeled if e.get("dataset") == dataset_name]
        sub_metrics = evaluate_labeled(subset, predictions, scores_by_name)
        sub_metrics.pop("failures", None)
        metrics_by_dataset[dataset_name] = sub_metrics
    click_distribution = {str(k): click_counter[k] for k in sorted(click_counter)}
    click_distribution_text = "，".join(f"{k} 格 {v} 张" for k, v in click_distribution.items()) or "无"

    payload = {
        "model": args.model,
        "data_dir": str(data_dir),
        "labels_file": args.labels_file,
        "dataset": args.dataset,
        "config": cfg,
        "max_matches": solver.max_matches,
        "labeled_total": len(labeled),
        "click_distribution": click_distribution,
        "click_distribution_text": click_distribution_text,
        "init_seconds": init_seconds,
        "total_seconds": total_seconds,
        "avg_ms_per_image": total_seconds / total * 1000 if total else 0.0,
        "metrics": metrics,
        "metrics_by_dataset": metrics_by_dataset,
        "inference_errors": inference_errors,
        "predictions": [
            {
                "file": entry["file"],
                "predicted": predictions.get(Path(entry["file"]).name),
            }
            for entry in labeled
        ],
    }

    markdown = render_markdown(payload)
    if args.summary_file:
        Path(args.summary_file).write_text(markdown, encoding="utf-8")
    else:
        print(markdown)

    if args.json_file:
        Path(args.json_file).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(
        f"{args.model}: exact={metrics['exact']}/{metrics['n']} "
        f"F1={metrics['f1']:.3f} errors={len(inference_errors)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
