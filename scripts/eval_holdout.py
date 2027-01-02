#!/usr/bin/env python3
"""在独立留出集上评测九宫格模型（历史阈值迁移脚本）。

与 eval_grid.py 不同，本脚本不在新数据集上扫描阈值。下列阈值均来自此前
38 张样本的评测结果，用于检验阈值迁移效果；TopK 指标只按真实答案数量取前 k，
不依赖阈值校准。

注意：当前 740 张统一数据集的主工作流不再使用本脚本；它仅用于对独立留出集
做历史阈值迁移复核，不参与 eval-grid / eval-dataset-grid / search-clip 工作流。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval_grid import _cells_text, compute_scores
from grid_solver import MODEL_SPECS, GridSolver, select_matches

ROOT = Path(__file__).resolve().parent.parent

# 这些是旧 38 张样本上选出的操作点，不是在 HF 留出集上重新优化的结果。
PREDECLARED_CONFIGS: dict[str, list[dict]] = {
    "clip-vit-base-patch32": [
        {
            "name": "old38-best-absolute",
            "method": "dot",
            "temperature": 200.0,
            "mode": "absolute",
            "threshold": 0.004,
        },
        {"name": "code-default", "use_solver_default": True},
    ],
    "siglip-base-patch16-224": [
        {
            "name": "old38-best-absolute",
            "method": "dot",
            "temperature": 200.0,
            "mode": "absolute",
            "threshold": 0.0017,
        },
        {
            "name": "old38-best-relative",
            "method": "dot",
            "temperature": 150.0,
            "mode": "relative_max",
            "threshold": 0.1458,
        },
        {"name": "code-default", "use_solver_default": True},
    ],
    "siglip2-base-patch16-224": [
        {
            "name": "old38-best-absolute",
            "method": "dot",
            "temperature": 200.0,
            "mode": "absolute",
            "threshold": 0.002,
        },
        {"name": "code-default", "use_solver_default": True},
    ],
    "resnet18": [
        {"name": "code-default", "use_solver_default": True},
    ],
    "mobileclip-s0": [
        {"name": "code-default", "use_solver_default": True},
    ],
    "mobileclip-s1": [
        {"name": "code-default", "use_solver_default": True},
    ],
    "mobileclip-s2": [
        {"name": "code-default", "use_solver_default": True},
    ],
}


def load_samples(data_dir: Path) -> list[dict]:
    entries = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    for entry in entries:
        entry["path"] = data_dir / entry["file"]
        entry["matches"] = {int(x) for x in entry["matches"]}
    return entries


def evaluate_config(
    samples: list[dict],
    encoded_list: list[dict | None],
    *,
    method: str,
    temperature: float,
    mode: str,
    threshold: float,
    max_matches: int,
) -> dict:
    exact = 0
    tp = fp = fn = 0
    clicks = 0
    topk_exact = 0
    topk_hit = 0
    topk_total = 0
    predicted_rows: list[list[int]] = []

    for sample, encoded in zip(samples, encoded_list):
        true = sample["matches"]
        k = len(true)
        topk_total += k

        if encoded is None:
            pred: set[int] = set()
            topk_order: list[int] = []
        else:
            scores = compute_scores(encoded, method, temperature)
            pred = set(
                select_matches(
                    scores,
                    threshold,
                    max_matches=max_matches,
                    mode=mode,
                )
            )
            topk_order = sorted(range(9), key=lambda i: float(scores[i]), reverse=True)[:k]

        predicted_rows.append(sorted(pred))
        clicks += len(pred)
        exact += int(pred == true)
        tp += len(pred & true)
        fp += len(pred - true)
        fn += len(true - pred)

        topk_pred = set(topk_order)
        topk_exact += int(topk_pred == true)
        topk_hit += len(topk_pred & true)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = len(samples)

    failures = []
    for sample, pred in zip(samples, predicted_rows):
        if set(pred) != sample["matches"]:
            failures.append(
                {
                    "file": sample["file"],
                    "challenge_id": sample.get("challenge_id"),
                    "true": sorted(sample["matches"]),
                    "predicted": pred,
                }
            )

    return {
        "method": method,
        "temperature": temperature,
        "mode": mode,
        "threshold": threshold,
        "exact": exact,
        "n": n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_clicks": clicks / n if n else 0.0,
        "topk_exact": topk_exact,
        "topk_hit": topk_hit,
        "topk_total": topk_total,
        "failures": failures,
        "predicted": predicted_rows,
    }


def render_markdown(
    model: str,
    dataset_name: str,
    revision: str,
    samples: list[dict],
    results: list[dict],
    encode_errors: list[dict],
) -> str:
    total_cells = sum(len(s["matches"]) for s in samples)
    lines = [
        "## HF 九宫格留出集评测",
        "",
        f"- **模型**：`{model}`",
        f"- **数据集**：[{dataset_name}](https://huggingface.co/datasets/{dataset_name}) @ `{revision[:10]}`",
        f"- **完整样本**：{len(samples)} 张 / {total_cells} 个正确格子",
        "- **阈值口径**：使用旧 38 张样本上的预声明操作点，未在本留出集重新扫描或选优",
        "- **TopK**：按每题真实答案数取前 k，只衡量排序能力",
        "",
        "| 配置 | 温度 | 选格规则 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for result in results:
        if result["mode"] == "relative_max":
            rule = f"relative_max × {result['threshold']:.4f}"
        else:
            rule = f"absolute {result['threshold']:.4f}"
        lines.append(
            f"| `{result['name']}` | {result['temperature']:g} | {rule} | "
            f"{result['exact']}/{result['n']} | {result['precision']:.3f} | "
            f"{result['recall']:.3f} | {result['f1']:.3f} | {result['avg_clicks']:.2f} | "
            f"{result['topk_exact']}/{result['n']} | "
            f"{result['topk_hit']}/{result['topk_total']} |"
        )

    if encode_errors:
        lines.extend(["", f"### 编码/几何失败（{len(encode_errors)}）", ""])
        for err in encode_errors:
            lines.append(f"- `{err['file']}`: {err['error']}")

    for result in results:
        failures = result["failures"]
        lines.extend(
            [
                "",
                f"<details><summary><b>{result['name']}</b> 未完全匹配：{len(failures)} 张</summary>",
                "",
                "| 样本 | 正确答案 | 预测 |",
                "| --- | --- | --- |",
            ]
        )
        if failures:
            for item in failures:
                lines.append(
                    f"| `{item['file']}` | {_cells_text(item['true'])} | "
                    f"{_cells_text(item['predicted'])} |"
                )
        else:
            lines.append("| — | 全部匹配 | — |")
        lines.extend(["", "</details>"])

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--summary-file", default="")
    parser.add_argument("--json-file", default="")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    samples = load_samples(data_dir)
    model_dir = args.model_dir or str(Path.home() / ".cache" / "grid-models" / args.model)

    print(f"模型: {args.model}")
    print(f"数据: {data_dir} ({len(samples)} samples)")
    solver = GridSolver(model_name=args.model, model_dir=model_dir, auto_download=True)

    encoded_list: list[dict | None] = []
    encode_errors: list[dict] = []
    for sample in samples:
        try:
            encoded_list.append(solver.encode_grid(sample["path"].read_bytes()))
        except Exception as exc:  # 保留为失败样本，不让单张图中断整个评测
            print(f"!! encode failed {sample['file']}: {type(exc).__name__}: {exc}")
            encoded_list.append(None)
            encode_errors.append({"file": sample["file"], "error": f"{type(exc).__name__}: {exc}"})

    results = []
    for cfg in PREDECLARED_CONFIGS[args.model]:
        if cfg.get("use_solver_default"):
            method = solver.method
            temperature = solver.temperature
            mode = solver.threshold_mode
            threshold = solver.threshold
            name = cfg["name"]
        else:
            method = cfg["method"]
            temperature = float(cfg["temperature"])
            mode = cfg["mode"]
            threshold = float(cfg["threshold"])
            name = cfg["name"]

        metrics = evaluate_config(
            samples,
            encoded_list,
            method=method,
            temperature=temperature,
            mode=mode,
            threshold=threshold,
            max_matches=solver.max_matches,
        )
        metrics["name"] = name
        results.append(metrics)
        print(
            f"{name}: exact={metrics['exact']}/{metrics['n']} "
            f"F1={metrics['f1']:.3f} P={metrics['precision']:.3f} "
            f"R={metrics['recall']:.3f} topk={metrics['topk_exact']}/{metrics['n']}"
        )

    revision = samples[0].get("source_revision", "unknown") if samples else "unknown"
    dataset_name = samples[0].get("source", "unknown") if samples else "unknown"
    markdown = render_markdown(
        args.model, dataset_name, revision, samples, results, encode_errors
    )
    if args.summary_file:
        Path(args.summary_file).write_text(markdown, encoding="utf-8")
    else:
        print(markdown)

    if args.json_file:
        payload = {
            "model": args.model,
            "dataset": dataset_name,
            "revision": revision,
            "n": len(samples),
            "encode_errors": encode_errors,
            "results": results,
        }
        Path(args.json_file).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
