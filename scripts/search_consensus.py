#!/usr/bin/env python3
"""汇总多次 search-clip 运行结果，生成跨 runner 的共识参数配置。"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def load_runs(root: Path) -> list[dict[str, Any]]:
    paths = sorted(root.rglob("search-results.json"))
    if not paths:
        raise SystemExit(f"未找到 search-results.json：{root}")
    runs: list[dict[str, Any]] = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        runtime_path = path.parent / "runtime.json"
        runtime = (
            json.loads(runtime_path.read_text(encoding="utf-8"))
            if runtime_path.exists()
            else {}
        )
        candidates = data.get("candidates") or data.get("top") or []
        if not candidates:
            raise SystemExit(f"结果缺少 candidates/top：{path}")
        runs.append(
            {
                "path": str(path),
                "data": data,
                "runtime": runtime,
                "candidates": candidates,
            }
        )
    return runs


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys_by_run = []
    for run in runs:
        keys_by_run.append(
            {
                (row["method"], float(row["temperature"]), row["mode"])
                for row in run["candidates"]
            }
        )
    common_keys = set.intersection(*keys_by_run)
    if not common_keys:
        raise SystemExit("多次运行没有共同的参数配置")

    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = {
        key: [] for key in common_keys
    }
    for run in runs:
        for row in run["candidates"]:
            key = (row["method"], float(row["temperature"]), row["mode"])
            if key in grouped:
                grouped[key].append(row)

    consensus: list[dict[str, Any]] = []
    for (method, temperature, mode), rows in grouped.items():
        exacts = [int(row["exact"]) for row in rows]
        f1s = [float(row["f1"]) for row in rows]
        precisions = [float(row["precision"]) for row in rows]
        recalls = [float(row["recall"]) for row in rows]
        clicks = [float(row["avg_clicks"]) for row in rows]
        topk_exacts = [int(row["topk_exact"]) for row in rows]
        topk_hits = [int(row["topk_hit"]) for row in rows]
        topk_totals = [int(row["topk_total"]) for row in rows]
        thresholds = [
            float(row["threshold"])
            for row in rows
            if row.get("threshold") is not None
        ]
        consensus.append(
            {
                "n": int(rows[0]["n"]),
                "method": method,
                "temperature": temperature,
                "mode": mode,
                "n_runs": len(rows),
                "exact_by_run": exacts,
                "exact_min": min(exacts),
                "exact_median": float(statistics.median(exacts)),
                "exact_mean": mean([float(x) for x in exacts]),
                "exact_max": max(exacts),
                "precision_mean": mean(precisions),
                "recall_mean": mean(recalls),
                "f1_mean": mean(f1s),
                "avg_clicks_mean": mean(clicks),
                "topk_exact_mean": mean([float(x) for x in topk_exacts]),
                "topk_hit_mean": mean([float(x) for x in topk_hits]),
                "topk_total_mean": mean([float(x) for x in topk_totals]),
                "thresholds": thresholds,
                "threshold_median": (
                    float(statistics.median(thresholds)) if thresholds else None
                ),
            }
        )

    consensus.sort(
        key=lambda row: (
            row["exact_min"],
            round(row["exact_mean"], 4),
            round(row["f1_mean"], 4),
            -round(row["avg_clicks_mean"], 4),
            row["method"],
            row["temperature"],
            row["mode"],
        ),
        reverse=True,
    )
    return consensus


def fmt_rule(row: dict[str, Any], threshold: float | None = None) -> str:
    if row["mode"] == "gap":
        return "gap"
    value = row["threshold"] if threshold is None else threshold
    if value is None:
        return row["mode"]
    if row["mode"] == "relative_max":
        return f"relative_max {value:.4f}"
    return f"absolute {value:.6f}"


def fmt_config(row: dict[str, Any], threshold: float | None = None) -> str:
    return f"`{row['method']}` T={row['temperature']:g}，{fmt_rule(row, threshold)}"


def fmt_thresholds(row: dict[str, Any]) -> str:
    if row["mode"] == "gap":
        return "gap"
    values = row["thresholds"]
    if not values:
        return "-"
    fmt = (
        (lambda value: f"{value:.4f}")
        if row["mode"] == "relative_max"
        else (lambda value: f"{value:.6f}")
    )
    median_text = fmt(row["threshold_median"])
    each_text = " / ".join(fmt(value) for value in values)
    return f"{median_text}（{each_text}）"


def fmt_runtime(runtime: dict[str, Any]) -> tuple[str, str, str]:
    image = f"{runtime.get('runner_image', 'unknown')} / {runtime.get('runner_image_version', 'unknown')}"
    cpu = runtime.get("cpu_model", "unknown")
    env = (
        f"Python {runtime.get('python', '?')} · ORT {runtime.get('onnxruntime', '?')} · "
        f"NumPy {runtime.get('numpy', '?')} · Pillow {runtime.get('pillow', '?')} · "
        f"tokenizers {runtime.get('tokenizers', '?')}"
    )
    return image, cpu, env


def render_summary(
    *,
    model: str,
    runs: list[dict[str, Any]],
    consensus: list[dict[str, Any]],
    samples: int,
    total_cells: int,
) -> str:
    lines = [
        f"## {model} 多次运行共识搜索（{len(runs)} 次）",
        "",
        f"- 评测集：{samples} 张 / {total_cells} 个正确格",
        "- 搜索范围：`dot`/`hist`/`sigmoid` T∈[5,500] 共 43 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`max_matches` 固定 5",
        "- 排序：最差 exact 优先，其次平均 exact、平均 F1、平均点击更少",
        "- 说明：`absolute` 阈值按各次运行的最优阈值取中位数；部署前应在目标设备复核阈值。",
        "",
        "### 各次运行",
        "",
        "| 运行 | Runner 镜像 | CPU | 环境版本 | 该次最优配置 | 最优 exact | 最优 F1 |",
        "| ---: | --- | --- | --- | --- | ---: | ---: |",
    ]
    for index, run in enumerate(runs, 1):
        image, cpu, env = fmt_runtime(run["runtime"])
        best = run["data"].get("recommended") or {}
        lines.append(
            f"| {index} | `{image}` | {cpu} | {env} | "
            f"{fmt_config(best)} | {best.get('exact', '?')}/{best.get('n', samples)} | "
            f"{float(best.get('f1', 0.0)):.3f} |"
        )

    best = consensus[0]
    lines.extend(
        [
            "",
            "### 共识推荐",
            "",
            f"- 配置：{fmt_config(best, best.get('threshold_median'))}",
            f"- 各次 exact：{' / '.join(str(x) for x in best['exact_by_run'])}",
            f"- 最差 / 中位 / 平均 exact：{best['exact_min']} / {best['exact_median']:g} / {best['exact_mean']:.2f}",
            f"- 平均 P / R / F1：{best['precision_mean']:.3f} / {best['recall_mean']:.3f} / {best['f1_mean']:.3f}",
            f"- 平均点击：{best['avg_clicks_mean']:.2f}",
            f"- 平均 TopK 全中：{best['topk_exact_mean']:.1f}/{best['n']}，"
            f"平均 TopK 格子命中：{best['topk_hit_mean']:.1f}/{best['topk_total_mean']:.0f}",
            "",
            "### 共识 Top 15",
            "",
            "| # | 配置 | 各次 exact | 最差/中位/平均 exact | 平均 F1 | 平均点击 | 阈值中位（各次） | 平均 TopK 全中 |",
            "| ---: | --- | --- | --- | ---: | ---: | --- | ---: |",
        ]
    )
    for index, row in enumerate(consensus[:15], 1):
        lines.append(
            f"| {index} | {fmt_config(row, row['threshold_median'])} | "
            f"{' / '.join(str(x) for x in row['exact_by_run'])} | "
            f"{row['exact_min']}/{row['exact_median']:g}/{row['exact_mean']:.2f} | "
            f"{row['f1_mean']:.3f} | {row['avg_clicks_mean']:.2f} | "
            f"{fmt_thresholds(row)} | {row['topk_exact_mean']:.1f}/{row['n']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact-root", default="consensus-artifacts")
    parser.add_argument("--summary-file", default="consensus-summary.md")
    parser.add_argument("--json-file", default="consensus-results.json")
    args = parser.parse_args()

    runs = load_runs(Path(args.artifact_root))
    for run in runs:
        data = run["data"]
        if data.get("model") != args.model:
            raise SystemExit(
                f"模型不一致：期望 {args.model}，实际 {data.get('model')}（{run['path']}）"
            )
    sample_counts = {int(run["data"]["samples"]) for run in runs}
    if len(sample_counts) != 1:
        raise SystemExit(f"样本数不一致：{sorted(sample_counts)}")
    total_cells_counts = {int(run["data"].get("total_cells", 0)) for run in runs}
    if len(total_cells_counts) != 1:
        raise SystemExit(f"正确格数量不一致：{sorted(total_cells_counts)}")
    samples = sample_counts.pop()
    total_cells = total_cells_counts.pop()

    consensus = aggregate(runs)
    markdown = render_summary(
        model=args.model,
        runs=runs,
        consensus=consensus,
        samples=samples,
        total_cells=total_cells,
    )
    Path(args.summary_file).write_text(markdown, encoding="utf-8")
    print(markdown)

    payload = {
        "model": args.model,
        "samples": samples,
        "total_cells": total_cells,
        "run_count": len(runs),
        "runs": [
            {
                "path": run["path"],
                "runtime": run["runtime"],
                "recommended": run["data"].get("recommended"),
            }
            for run in runs
        ],
        "consensus": consensus,
        "best": consensus[0],
    }
    Path(args.json_file).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
