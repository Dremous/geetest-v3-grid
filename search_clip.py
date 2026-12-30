#!/usr/bin/env python3
"""为 CLIP 九宫格求解器做细粒度参数搜索与稳健性复核。

搜索维度：method（dot/hist/direct）、temperature、选格规则（absolute / relative_max / gap）。
max_matches 固定为 5，遵循项目安全上限。

除全量 45 张样本的最优配置外，还输出：
- 仅用旧 38 张调参、在新增 7 张上验证的结果；
- 最优配置在 HuggingFace 45 张留出集上的结果；
- 5 折交叉验证（每折重扫阈值）；
- 最优方法/规则附近的温度稳定性曲线。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from eval_grid import (
    _cells_text,
    compute_scores,
    gap_metrics,
    gap_select,
    sweep_relative,
    sweep_threshold,
    threshold_metrics,
    relative_threshold_metrics,
    topk_metrics,
)
from grid_solver import MODEL_SPECS, GridSolver, select_matches

MODEL = "clip-vit-base-patch32"
MAX_MATCHES = 5
NEW_PREFIX = "20261230-"

TEMPERATURES = [
    50.0,
    60.0,
    75.0,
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
    190.0,
    200.0,
    210.0,
    220.0,
    225.0,
    230.0,
    240.0,
    250.0,
    260.0,
    275.0,
    300.0,
]


def load_samples(data_dir: Path) -> list[dict]:
    entries = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    for entry in entries:
        entry["path"] = data_dir / entry["file"]
        entry["matches"] = {int(x) for x in entry["matches"]}
    return entries


def load_hf_samples(data_dir: Path) -> list[dict]:
    path = data_dir / "labels.json"
    if not path.exists():
        return []
    return load_samples(data_dir)


def build_variants() -> list[tuple[str, float]]:
    variants: list[tuple[str, float]] = []
    for method in ("dot", "hist"):
        for temp in TEMPERATURES:
            variants.append((method, temp))
    variants.append(("direct", 10.0))
    return variants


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
        abs_best = sweep_threshold(samples, scores_list, max_matches=MAX_MATCHES)
        rel_best = sweep_relative(samples, scores_list, max_matches=MAX_MATCHES)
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
            threshold = sweep_threshold(train_samples, train_scores, max_matches=MAX_MATCHES)["threshold"]
        else:
            threshold = sweep_relative(train_samples, train_scores, max_matches=MAX_MATCHES)["threshold"]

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
    main_samples: list[dict],
    new_samples: list[dict],
    hf_samples: list[dict],
    top: list[dict],
    old38_best: dict,
    old38_fit: dict,
    old38_new7: dict,
    old38_hf: dict,
    best_new7: dict,
    best_hf: dict,
    temp_curve: list[dict],
    cv_results: list[dict],
) -> str:
    total_cells = sum(len(s["matches"]) for s in main_samples)
    lines = [
        "## CLIP base patch32 参数搜索",
        "",
        f"- 主评测集：{len(main_samples)} 张 / {total_cells} 个正确格（原 {len(main_samples)-len(new_samples)} 张 + 新增 {len(new_samples)} 张）",
        f"- 外部留出集（HF）：{len(hf_samples)} 张",
        "- 搜索范围：`dot`/`hist` T∈[50,300] 共 25 档 + `direct`；选格规则 `absolute`/`relative_max`/`gap`；`max_matches` 固定 5",
        "- 排序：精确匹配优先，其次 F1，再平均点击更少",
        "",
        "### 主评测集（45 张）Top 15",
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

    best = top[0]
    lines.extend(
        [
            "",
            "### 推荐配置复核",
            "",
            f"- 推荐配置：{fmt_config(best)}",
            f"- 主 45 张：exact={best['exact']}/{best['n']}，F1={best['f1']:.3f}",
            f"- 新增 7 张：exact={best_new7['exact']}/{best_new7['n']}，F1={best_new7['f1']:.3f}",
            f"- HF 留出集：exact={best_hf['exact']}/{best_hf['n']}，F1={best_hf['f1']:.3f}",
            "",
            "### 旧 38 张调参 → 新 7 张验证",
            "",
            f"- 旧 38 张最优：{fmt_config(old38_best)}（旧 38 张 exact={old38_fit['exact']}/{old38_fit['n']}，F1={old38_fit['f1']:.3f}）",
            f"- 新 7 张：exact={old38_new7['exact']}/{old38_new7['n']}，F1={old38_new7['f1']:.3f}",
            f"- HF 留出集：exact={old38_hf['exact']}/{old38_hf['n']}，F1={old38_hf['f1']:.3f}",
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
            f"### 推荐配置在主 45 张上的失败样本（{len(failures)} 张）",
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
    parser.add_argument("--data-dir", default="tests/samples/grid")
    parser.add_argument("--hf-dir", default="tests/external/hf-geetest-v3-nine")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--summary-file", default="clip-search-summary.md")
    parser.add_argument("--json-file", default="clip-search.json")
    args = parser.parse_args()

    main_samples = load_samples(Path(args.data_dir))
    new_indices = [i for i, s in enumerate(main_samples) if s["file"].startswith(NEW_PREFIX)]
    old_indices = [i for i, s in enumerate(main_samples) if not s["file"].startswith(NEW_PREFIX)]
    new_samples = [main_samples[i] for i in new_indices]
    old_samples = [main_samples[i] for i in old_indices]
    hf_samples = load_hf_samples(Path(args.hf_dir))

    print(
        f"样本: 主 {len(main_samples)}（旧 {len(old_samples)} + 新 {len(new_samples)}）, "
        f"HF {len(hf_samples)}"
    )
    model_dir = args.model_dir or str(Path.home() / ".cache" / "grid-models" / MODEL)
    solver = GridSolver(model_name=MODEL, model_dir=model_dir, auto_download=True)

    encoded = [solver.encode_grid(s["path"].read_bytes()) for s in main_samples]
    encoded_hf = [solver.encode_grid(s["path"].read_bytes()) for s in hf_samples] if hf_samples else []

    variants = build_variants()
    print(f"评估 {len(variants)} 个 method/T 组合 ...", flush=True)
    scores_all = scores_for(main_samples, encoded, variants)
    scores_old = {
        key: [scores[i] for i in old_indices] for key, scores in scores_all.items()
    }
    scores_new = {
        key: [scores[i] for i in new_indices] for key, scores in scores_all.items()
    }

    top = search_candidates(main_samples, scores_all)
    print("Top 5:")
    for row in top[:5]:
        print(
            f"  {row['method']} T={row['temperature']:g} {row['mode']} {row['threshold']} -> "
            f"exact={row['exact']}/{row['n']} F1={row['f1']:.3f}"
        )

    best = top[0]
    best_main = evaluate_detailed(
        main_samples,
        encoded,
        method=best["method"],
        temperature=best["temperature"],
        mode=best["mode"],
        threshold=best["threshold"],
    )
    best["failures"] = best_main["failures"]
    best_new7 = evaluate_detailed(
        new_samples,
        [encoded[i] for i in new_indices],
        method=best["method"],
        temperature=best["temperature"],
        mode=best["mode"],
        threshold=best["threshold"],
    )
    best_hf = evaluate_detailed(
        hf_samples,
        encoded_hf,
        method=best["method"],
        temperature=best["temperature"],
        mode=best["mode"],
        threshold=best["threshold"],
    ) if hf_samples else {"n": 0, "exact": 0, "precision": 0, "recall": 0, "f1": 0, "avg_clicks": 0, "failures": []}

    old38 = search_candidates(old_samples, scores_old)[0]
    old38_fit = evaluate_detailed(
        old_samples,
        [encoded[i] for i in old_indices],
        method=old38["method"],
        temperature=old38["temperature"],
        mode=old38["mode"],
        threshold=old38["threshold"],
    )
    old38_new7 = evaluate_detailed(
        new_samples,
        [encoded[i] for i in new_indices],
        method=old38["method"],
        temperature=old38["temperature"],
        mode=old38["mode"],
        threshold=old38["threshold"],
    )
    old38_hf = evaluate_detailed(
        hf_samples,
        encoded_hf,
        method=old38["method"],
        temperature=old38["temperature"],
        mode=old38["mode"],
        threshold=old38["threshold"],
    ) if hf_samples else {"n": 0, "exact": 0, "precision": 0, "recall": 0, "f1": 0, "avg_clicks": 0, "failures": []}

    # 5 折交叉验证：取前 8 个去重后的 (method,T,mode) 配置，每折在训练折重扫阈值。
    cv_results = []
    seen_cv = set()
    for row in top:
        k = (row["method"], row["temperature"], row["mode"])
        if k in seen_cv:
            continue
        seen_cv.add(k)
        cv_results.append(
            {"config": row, "cv": cv_evaluate(main_samples, scores_all, row)}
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
            b = sweep_threshold(main_samples, scores_all[key], max_matches=MAX_MATCHES)
        else:
            b = sweep_relative(main_samples, scores_all[key], max_matches=MAX_MATCHES)
        curve.append(
            {
                "temperature": temp,
                "exact": int(b["exact"]),
                "f1": float(b["f1"]),
                "n": len(main_samples),
                "threshold": float(b["threshold"]),
            }
        )

    markdown = render_markdown(
        main_samples=main_samples,
        new_samples=new_samples,
        hf_samples=hf_samples,
        top=top,
        old38_best=old38,
        old38_fit=old38_fit,
        old38_new7=old38_new7,
        old38_hf=old38_hf,
        best_new7=best_new7,
        best_hf=best_hf,
        temp_curve=curve,
        cv_results=cv_results,
    )
    Path(args.summary_file).write_text(markdown, encoding="utf-8")
    print("\n" + markdown)

    payload = {
        "model": MODEL,
        "main_samples": len(main_samples),
        "old_samples": len(old_samples),
        "new_samples": len(new_samples),
        "hf_samples": len(hf_samples),
        "variants": [list(v) for v in variants],
        "top": top[:30],
        "recommended": best,
        "recommended_new7": best_new7,
        "recommended_hf": best_hf,
        "old38_best": old38,
        "old38_fit": old38_fit,
        "old38_new7": old38_new7,
        "old38_hf": old38_hf,
        "cv": cv_results,
        "temperature_curve": curve,
    }
    Path(args.json_file).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())