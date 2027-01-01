#!/usr/bin/env python3
"""在统一九宫格数据集（默认 740 张：49 张真实 + 691 张 HF raw）上做参数搜索与稳健性复核。

支持通过 --model 选择 clip-vit-base-patch32 / siglip-base-patch16-224 /
siglip2-base-patch16-224（默认 clip-vit-base-patch32），通过 --dataset 选择
all / grid / hf-geetest-v3-nine（默认 all）。
搜索维度：method（dot/hist/sigmoid/direct）、temperature（5–500 共 43 档，适用于
dot/hist/sigmoid）、选格规则（absolute / relative_max / gap）。
max_matches 固定为 5，遵循项目安全上限。数据读取统一 labels.json 的完整标注；
除全量最优配置外，还输出 5 折交叉验证与温度稳定性曲线。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from eval_grid import _cells_text, compute_scores, gap_metrics, gap_select, topk_metrics
from grid_solver import MODEL_SPECS, GridSolver, select_matches

DEFAULT_MODEL = "clip-vit-base-patch32"
MAX_MATCHES = 5

TEMPERATURES = [
    5.0,
    10.0,
    15.0,
    20.0,
    25.0,
    30.0,
    35.0,
    40.0,
    45.0,
    50.0,
    60.0,
    70.0,
    75.0,
    80.0,
    90.0,
    100.0,
    110.0,
    120.0,
    130.0,
    140.0,
    150.0,
    160.0,
    170.0,
    175.0,
    180.0,
    185.0,
    190.0,
    195.0,
    200.0,
    205.0,
    210.0,
    215.0,
    220.0,
    225.0,
    230.0,
    240.0,
    250.0,
    260.0,
    275.0,
    300.0,
    350.0,
    400.0,
    500.0,
]


def load_samples(data_dir: Path, labels_file: str, dataset: str = "all") -> list[dict]:
    entries = json.loads((data_dir / labels_file).read_text(encoding="utf-8"))
    if dataset != "all":
        entries = [entry for entry in entries if entry.get("dataset") == dataset]
    if not entries:
        raise SystemExit(f"没有可用样本：dataset={dataset}，labels_file={labels_file}")
    for entry in entries:
        entry["path"] = data_dir / entry["file"]
        entry["matches"] = {int(x) for x in entry["matches"]}
    return entries


def build_variants() -> list[tuple[str, float]]:
    variants: list[tuple[str, float]] = []
    for method in ("dot", "hist", "sigmoid"):
        for temp in TEMPERATURES:
            variants.append((method, temp))
    variants.append(("direct", 10.0))
    return variants


def _metric_fields(exact: int, tp: int, fp: int, fn: int, clicks: int, n: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "exact": exact,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_clicks": clicks / n if n else 0.0,
    }


def _initial_counts(samples: list[dict], pred_sets: list[set[int]]) -> tuple[int, int, int, int, int]:
    exact = tp = fp = fn = clicks = 0
    for sample, pred in zip(samples, pred_sets):
        true = sample["matches"]
        exact += int(pred == true)
        tp += len(pred & true)
        fp += len(pred - true)
        fn += len(true - pred)
        clicks += len(pred)
    return exact, tp, fp, fn, clicks


def sweep_threshold_fast(
    samples: list[dict], scores_list: list[np.ndarray], max_matches: int = MAX_MATCHES
) -> dict:
    """与 sweep_threshold 结果一致的事件扫描实现，避免 691 张样本下反复全量评估候选阈值。"""
    all_scores = sorted({round(float(v), 4) for scores in scores_list for v in scores})
    candidates = [round(all_scores[0] - 0.01, 4)] if all_scores else [0.0]
    for a, b in zip(all_scores, all_scores[1:]):
        candidates.append(round((a + b) / 2.0, 4))
    if all_scores:
        candidates.append(round(all_scores[-1] + 0.01, 4))

    pred_sets: list[set[int]] = []
    events: list[tuple[float, int, int]] = []
    for i, (sample, scores) in enumerate(zip(samples, scores_list)):
        pred_sets.append(set(select_matches(scores, float(candidates[0]), max_matches=max_matches)))
        order = sorted(range(len(scores)), key=lambda j: float(scores[j]), reverse=True)
        for r in range(1, min(max_matches, len(order))):
            cell = order[r]
            events.append((float(scores[cell]), i, cell))

    events.sort(key=lambda item: item[0])
    exact, tp, fp, fn, clicks = _initial_counts(samples, pred_sets)

    best = None
    event_idx = 0
    for th in candidates:
        while event_idx < len(events) and events[event_idx][0] < th:
            _, sample_idx, cell = events[event_idx]
            event_idx += 1
            pred = pred_sets[sample_idx]
            if cell not in pred:
                continue
            true = samples[sample_idx]["matches"]
            old_exact = pred == true
            pred.remove(cell)
            clicks -= 1
            if cell in true:
                tp -= 1
                fn += 1
            else:
                fp -= 1
            exact += int(pred == true) - int(old_exact)

        metrics = _metric_fields(exact, tp, fp, fn, clicks, len(samples))
        key = (exact, round(metrics["f1"], 4), -abs(th - 0.5))
        if best is None or key > best[0]:
            best = (key, th, metrics)

    assert best is not None
    _, best_th, metrics = best
    metrics["threshold"] = float(best_th)
    metrics["max_matches"] = max_matches
    metrics["predicted"] = [
        set(select_matches(scores, float(best_th), max_matches=max_matches))
        for scores in scores_list
    ]
    return metrics


def sweep_relative_fast(
    samples: list[dict], scores_list: list[np.ndarray], max_matches: int = MAX_MATCHES
) -> dict:
    """与 sweep_relative 结果一致的事件扫描实现。"""
    ratios = {0.0}
    for scores in scores_list:
        top = float(max(scores))
        if top > 0:
            ratios.update(round(float(x) / top, 4) for x in scores)
    ratios_sorted = sorted(ratios)
    cands = [(ratios_sorted[i] + ratios_sorted[i + 1]) / 2 for i in range(len(ratios_sorted) - 1)]
    if ratios_sorted:
        cands.append(ratios_sorted[-1])
    candidates = sorted(set(round(x, 4) for x in cands))

    pred_sets: list[set[int]] = []
    events: list[tuple[float, int, int]] = []
    for i, (sample, scores) in enumerate(zip(samples, scores_list)):
        pred_sets.append(
            set(
                select_matches(
                    scores, float(candidates[0]), max_matches=max_matches, mode="relative_max"
                )
            )
        )
        values = [float(x) for x in scores]
        top = max(values) if values else 0.0
        order = sorted(range(len(values)), key=lambda j: values[j], reverse=True)
        for r in range(1, min(max_matches, len(order))):
            cell = order[r]
            value = values[cell]
            event_value = value / top if top > 0 else value
            events.append((event_value, i, cell))

    events.sort(key=lambda item: item[0])
    exact, tp, fp, fn, clicks = _initial_counts(samples, pred_sets)

    best = None
    event_idx = 0
    for ratio in candidates:
        while event_idx < len(events) and events[event_idx][0] < ratio:
            _, sample_idx, cell = events[event_idx]
            event_idx += 1
            pred = pred_sets[sample_idx]
            if cell not in pred:
                continue
            true = samples[sample_idx]["matches"]
            old_exact = pred == true
            pred.remove(cell)
            clicks -= 1
            if cell in true:
                tp -= 1
                fn += 1
            else:
                fp -= 1
            exact += int(pred == true) - int(old_exact)

        metrics = _metric_fields(exact, tp, fp, fn, clicks, len(samples))
        key = (exact, round(metrics["f1"], 4), ratio)
        if best is None or key > best[0]:
            best = (key, ratio, metrics)

    assert best is not None
    _, best_ratio, metrics = best
    metrics["threshold"] = float(best_ratio)
    metrics["max_matches"] = max_matches
    metrics["predicted"] = [
        set(
            select_matches(
                scores, float(best_ratio), max_matches=max_matches, mode="relative_max"
            )
        )
        for scores in scores_list
    ]
    return metrics


def evaluate_detailed(
    samples: list[dict],
    encoded: list[dict],
    *,
    method: str,
    temperature: float,
    mode: str,
    threshold: float | None,
) -> dict[str, Any]:
    exact = tp = fp = fn = clicks = 0
    topk_exact = topk_hit = topk_total = 0
    failures = []

    for sample, enc in zip(samples, encoded):
        scores = compute_scores(enc, method, temperature)
        true = sample["matches"]
        if mode == "gap":
            pred = gap_select(scores, max_matches=MAX_MATCHES)
        else:
            pred = set(
                select_matches(scores, float(threshold), max_matches=MAX_MATCHES, mode=mode)
            )
        k = len(true)
        topk_total += k
        order = sorted(range(9), key=lambda i: float(scores[i]), reverse=True)[:k]
        topk_pred = set(order)

        clicks += len(pred)
        exact += int(pred == true)
        tp += len(pred & true)
        fp += len(pred - true)
        fn += len(true - pred)
        topk_exact += int(topk_pred == true)
        topk_hit += len(topk_pred & true)
        if pred != true:
            failures.append(
                {
                    "file": sample["file"],
                    "true": sorted(true),
                    "predicted": sorted(pred),
                }
            )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = len(samples)
    return {
        "n": n,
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


def rank_key(row: dict) -> tuple:
    # exact 优先，其次 F1，再少点击，最后取更稳定的简单数值。
    return (
        row["exact"],
        round(row["f1"], 4),
        -round(row["avg_clicks"], 4),
    )


def search_candidates(
    samples: list[dict],
    scores_by_variant: dict[tuple[str, float], list[np.ndarray]],
) -> list[dict]:
    candidates: list[dict] = []
    for (method, temp), scores_list in scores_by_variant.items():
        abs_best = sweep_threshold_fast(samples, scores_list)
        rel_best = sweep_relative_fast(samples, scores_list)
        gap_best = gap_metrics(samples, scores_list, max_matches=MAX_MATCHES)
        topk_exact, topk_hit, topk_total = topk_metrics(samples, scores_list)

        for mode, best in (
            ("absolute", abs_best),
            ("relative_max", rel_best),
            ("gap", gap_best),
        ):
            threshold = None if mode == "gap" else float(best["threshold"])
            candidates.append(
                {
                    "n": len(samples),
                    "method": method,
                    "temperature": float(temp),
                    "mode": mode,
                    "threshold": threshold,
                    "exact": int(best["exact"]),
                    "precision": float(best["precision"]),
                    "recall": float(best["recall"]),
                    "f1": float(best["f1"]),
                    "avg_clicks": float(best["avg_clicks"]),
                    "topk_exact": int(topk_exact),
                    "topk_hit": int(topk_hit),
                    "topk_total": int(topk_total),
                }
            )
    candidates.sort(key=rank_key, reverse=True)
    return candidates


def scores_for(samples: list[dict], encoded: list[dict], variants) -> dict[tuple[str, float], list[np.ndarray]]:
    out = {}
    for method, temp in variants:
        out[(method, temp)] = [compute_scores(enc, method, temp) for enc in encoded]
    return out


def fmt_rule(row: dict) -> str:
    if row["mode"] == "gap":
        return "gap"
    if row["mode"] == "relative_max":
        return f"relative_max {row['threshold']:.4f}"
    return f"absolute {row['threshold']:.4f}"


def fmt_config(row: dict) -> str:
    return f"`{row['method']}` T={row['temperature']:g}，{fmt_rule(row)}"


def cv_evaluate(
    samples: list[dict],
    scores_by_variant: dict[tuple[str, float], list[np.ndarray]],
    row: dict,
    *,
    folds: int = 5,
    seed: int = 20261230,
) -> dict:
    """固定 method/T/mode，每折在训练折重扫阈值，在测试折评估。"""
    method = row["method"]
    temp = row["temperature"]
    mode = row["mode"]
    scores_list = scores_by_variant[(method, temp)]
    indices = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    fold_indices = [indices[i::folds] for i in range(folds)]

    exact = tp = fp = fn = n = 0
    for test_idx in fold_indices:
        test_set = set(test_idx)
        train_idx = [i for i in range(len(samples)) if i not in test_set]
        train_samples = [samples[i] for i in train_idx]
        train_scores = [scores_list[i] for i in train_idx]
        if mode == "gap":
            threshold = None
        elif mode == "absolute":
            threshold = sweep_threshold_fast(train_samples, train_scores)["threshold"]
        else:
            threshold = sweep_relative_fast(train_samples, train_scores)["threshold"]

        for i in test_idx:
            sample = samples[i]
            true = sample["matches"]
            if mode == "gap":
                pred = gap_select(scores_list[i], max_matches=MAX_MATCHES)
            else:
                pred = set(
                    select_matches(
                        scores_list[i], float(threshold), max_matches=MAX_MATCHES, mode=mode
                    )
                )
            n += 1
            exact += int(pred == true)
            tp += len(pred & true)
            fp += len(pred - true)
            fn += len(true - pred)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "folds": folds,
        "exact": exact,
        "n": n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def render_markdown(
    *,
    model: str,
    dataset: str,
    samples: list[dict],
    labels_file: str,
    top: list[dict],
    best: dict,
    temp_curve: list[dict],
    cv_results: list[dict],
) -> str:
    total_cells = sum(len(s["matches"]) for s in samples)
    lines = [
        f"## {model} 参数搜索（{len(samples)} 张样本）",
        "",
        f"- 评测集：{len(samples)} 张 / {total_cells} 个正确格（`{labels_file}`，dataset=`{dataset}`）",
        f"- 搜索范围：`dot`/`hist`/`sigmoid` T∈[5,500] 共 {len(TEMPERATURES)} 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`max_matches` 固定 5",
        "- 排序：精确匹配优先，其次 F1，再平均点击更少",
        "",
        f"### {len(samples)} 张样本全量 Top 15",
        "",
        "| # | 配置 | 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, row in enumerate(top[:15], 1):
        lines.append(
            f"| {i} | {fmt_config(row)} | {row['exact']}/{row['n']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | "
            f"{row['avg_clicks']:.2f} | {row['topk_exact']}/{row['n']} |"
        )

    lines.extend(
        [
            "",
            "### 推荐配置复核",
            "",
            f"- 推荐配置：{fmt_config(best)}",
            f"- 精确匹配：{best['exact']}/{best['n']}，P={best['precision']:.3f}，"
            f"R={best['recall']:.3f}，F1={best['f1']:.3f}，平均点击={best['avg_clicks']:.2f}",
            f"- TopK 全中：{best['topk_exact']}/{best['n']}，"
            f"TopK 格子命中：{best['topk_hit']}/{best['topk_total']}",
            "",
            "### 5 折交叉验证（固定 method/T/mode，每折重扫阈值）",
            "",
            "| 配置 | 验证 exact | 验证 F1 |",
            "| --- | ---: | ---: |",
        ]
    )
    for item in cv_results:
        lines.append(
            f"| {fmt_config(item['config'])} | {item['cv']['exact']}/{item['cv']['n']} | {item['cv']['f1']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### 温度稳定性（同方法、同选格规则，absolute 最优阈值）",
            "",
            "| 温度 | 精确匹配 | F1 |",
            "| ---: | ---: | ---: |",
        ]
    )
    for item in temp_curve:
        lines.append(f"| {item['temperature']:g} | {item['exact']}/{item['n']} | {item['f1']:.3f} |")

    failures = best.get("failures") or []
    lines.extend(
        [
            "",
            f"### 推荐配置在 {len(samples)} 张上的失败样本（{len(failures)} 张）",
            "",
            "| 样本 | 正确答案 | 预测 |",
            "| --- | --- | --- |",
        ]
    )
    if failures:
        for fail in failures:
            lines.append(
                f"| `{fail['file']}` | {_cells_text(fail['true'])} | {_cells_text(fail['predicted'])} |"
            )
    else:
        lines.append("| — | 全部匹配 | — |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="tests/samples/nine")
    parser.add_argument("--labels-file", default="labels.json")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "grid", "hf-geetest-v3-nine"],
        help="按来源过滤搜索样本（默认 all，即 740 张合并集）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODEL_SPECS),
        help="要搜索参数的九宫格模型",
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--summary-file", default="clip-search-summary.md")
    parser.add_argument("--json-file", default="clip-search.json")
    args = parser.parse_args()

    samples = load_samples(Path(args.data_dir), args.labels_file, args.dataset)
    print(f"模型: {args.model}，数据集: {args.dataset}，样本: {len(samples)}（{args.labels_file}）")
    model_dir = args.model_dir or str(Path.home() / ".cache" / "grid-models" / args.model)
    solver = GridSolver(model_name=args.model, model_dir=model_dir, auto_download=True)

    encoded = [solver.encode_grid(s["path"].read_bytes()) for s in samples]

    variants = build_variants()
    print(f"评估 {len(variants)} 个 method/T 组合 ...", flush=True)
    scores_all = scores_for(samples, encoded, variants)

    top = search_candidates(samples, scores_all)
    print("Top 5:")
    for row in top[:5]:
        print(
            f"  {row['method']} T={row['temperature']:g} {row['mode']} {row['threshold']} -> "
            f"exact={row['exact']}/{row['n']} F1={row['f1']:.3f}"
        )

    best = top[0]
    best_main = evaluate_detailed(
        samples,
        encoded,
        method=best["method"],
        temperature=best["temperature"],
        mode=best["mode"],
        threshold=best["threshold"],
    )
    best["failures"] = best_main["failures"]

    # 5 折交叉验证：取前 8 个去重后的 (method,T,mode) 配置，每折在训练折重扫阈值。
    cv_results = []
    seen_cv = set()
    for row in top:
        k = (row["method"], row["temperature"], row["mode"])
        if k in seen_cv:
            continue
        seen_cv.add(k)
        cv_results.append(
            {"config": row, "cv": cv_evaluate(samples, scores_all, row)}
        )
        if len(cv_results) >= 8:
            break

    # 温度稳定性：最佳方法 + 最佳选格规则的 absolute 曲线
    curve = []
    if best["mode"] == "absolute":
        curve_mode = "absolute"
    elif best["mode"] == "relative_max":
        curve_mode = "relative_max"
    else:
        curve_mode = "absolute"
    for temp in TEMPERATURES:
        key = (best["method"], temp)
        if key not in scores_all:
            continue
        if curve_mode == "absolute":
            b = sweep_threshold_fast(samples, scores_all[key])
        else:
            b = sweep_relative_fast(samples, scores_all[key])
        curve.append(
            {
                "temperature": temp,
                "exact": int(b["exact"]),
                "f1": float(b["f1"]),
                "n": len(samples),
                "threshold": float(b["threshold"]),
            }
        )

    markdown = render_markdown(
        model=args.model,
        dataset=args.dataset,
        samples=samples,
        labels_file=args.labels_file,
        top=top,
        best=best,
        temp_curve=curve,
        cv_results=cv_results,
    )
    Path(args.summary_file).write_text(markdown, encoding="utf-8")
    print("\n" + markdown)

    payload = {
        "model": args.model,
        "data_dir": args.data_dir,
        "labels_file": args.labels_file,
        "dataset": args.dataset,
        "samples": len(samples),
        "total_cells": sum(len(s["matches"]) for s in samples),
        "variants": [list(v) for v in variants],
        "top": top[:30],
        "recommended": best,
        "cv": cv_results,
        "temperature_curve": curve,
    }
    Path(args.json_file).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
