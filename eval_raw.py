#!/usr/bin/env python3
"""在 HuggingFace raw 九宫格全量截图上检查几何/编码覆盖率并评测有标注子集。

raw.zip 只有截图与 raw_images.json（category_id / annoted_dir），没有正确格子
答案；其中 45 张与已有完整标注的 HF 留出集一致，用于计算准确率指标；全量
691 张的完整标注另见 labels_full.json，其余图片在默认运行中只检查几何检测、
编码与推理覆盖率。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from eval_grid import _cells_text, compute_scores
from grid_solver import (
    MODEL_SPECS,
    GridSolver,
    detect_grid_layout,
    extract_views,
    select_matches,
)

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
}


def load_raw_images(data_dir: Path) -> list[Path]:
    raw_dir = data_dir / "raw"
    return sorted(raw_dir.glob("*.jpg"), key=lambda p: int(p.stem))


def inspect_geometry(path: Path) -> tuple[bool, bool, str]:
    """返回 (decode_ok, geometry_ok, error)。"""
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
    except Exception as exc:  # 解码失败
        return False, False, f"{type(exc).__name__}: {exc}"
    try:
        layout = detect_grid_layout(image)
        if layout is None:
            return True, False, "not a 3x3 grid captcha"
        _, cells = extract_views(image, layout)
        if len(cells) != 9:
            return True, False, f"expected 9 cells, got {len(cells)}"
        return True, True, ""
    except Exception as exc:
        return True, False, f"{type(exc).__name__}: {exc}"


def evaluate_labeled(
    labeled: list[dict],
    predictions: dict[str, list[int]],
    scores_by_name: dict[str, object],
    *,
    max_matches: int,
) -> dict:
    exact = tp = fp = fn = 0
    topk_exact = topk_hit = topk_total = 0
    clicks = 0
    failures: list[dict] = []
    for entry in labeled:
        name = Path(entry["file"]).name
        true = {int(x) for x in entry["matches"]}
        pred = set(predictions.get(name, []))
        clicks += len(pred)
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
    total = payload["images_total"]
    geom = payload["geometry_ok"]
    encoded = payload["encode_ok"]
    lines = [
        "## HF raw 全量九宫格样本测试",
        "",
        f"- **模型**：`{payload['model']}`",
        f"- **配置**：`{cfg['method']}` · T={cfg['temperature']:g} · {rule} · max_matches={payload['max_matches']}",
        f"- **样本**：{total} 张原始截图；当前评测读取 {payload['labeled_total']} 张留出集完整标注，其余 {total - payload['labeled_total']} 张仅检查覆盖率与稳定性（全量 691 张标注见 `labels_full.json`）",
        f"- **元数据**：`raw_images.json` {payload['metadata_records']} 条；无元数据图片：{', '.join(payload['extra_images']) or '无'}",
        "",
        "| 阶段 | 成功 | 失败 | 成功率 |",
        "| --- | ---: | ---: | ---: |",
        f"| 图片解码 | {payload['decode_ok']}/{total} | {total - payload['decode_ok']} | {payload['decode_ok'] / total * 100:.1f}% |",
        f"| 九宫格几何检测与 9 格切分 | {geom}/{total} | {total - geom} | {geom / total * 100:.1f}% |",
        f"| 模型编码 | {encoded}/{total} | {total - encoded} | {encoded / total * 100:.1f}% |",
        f"| 推理选格 | {payload['predicted']}/{total} | {total - payload['predicted']} | {payload['predicted'] / total * 100:.1f}% |",
        "",
        f"- **预测点击分布**：{payload['click_distribution_text']}",
        f"- **平均耗时**：{payload['avg_ms_per_image']:.1f} ms/张（几何检测 + 编码 + 打分；模型初始化 {payload['init_seconds']:.1f} s 另计）",
    ]

    if payload["geometry_failures"]:
        lines.extend(["", f"### 几何检测失败（{len(payload['geometry_failures'])}）", ""])
        for item in payload["geometry_failures"][:30]:
            lines.append(f"- `{item['file']}`: {item['error']}")
        if len(payload["geometry_failures"]) > 30:
            lines.append(f"- 其余 {len(payload['geometry_failures']) - 30} 张见 JSON 结果")
    if payload["encode_errors"]:
        lines.extend(["", f"### 编码失败（{len(payload['encode_errors'])}）", ""])
        for item in payload["encode_errors"][:30]:
            lines.append(f"- `{item['file']}`: {item['error']}")
        if len(payload["encode_errors"]) > 30:
            lines.append(f"- 其余 {len(payload['encode_errors']) - 30} 张见 JSON 结果")

    m = payload["labeled_metrics"]
    lines.extend(
        [
            "",
            f"### {m['n']} 张有标注子集（HF 留出集）",
            "",
            "| 精确匹配 | P | R | F1 | 平均点击 | TopK 全中 | TopK 格子命中 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| {m['exact']}/{m['n']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['avg_clicks']:.2f} | {m['topk_exact']}/{m['n']} | {m['topk_hit']}/{m['topk_total']} |",
        ]
    )

    lines.extend(
        [
            "",
            f"<details><summary><b>有标注子集未完全匹配：{len(m['failures'])} 张</b></summary>",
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
        default="tests/external/hf-geetest-v3-nine",
        help="包含 raw/ 与 labels.json 的目录",
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--summary-file", default="")
    parser.add_argument("--json-file", default="")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    images = load_raw_images(data_dir)
    if not images:
        raise SystemExit(f"未找到 raw/*.jpg: {data_dir}")

    metadata_path = data_dir / "raw_images.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else []
    metadata_names = {Path(item["path"]).name for item in metadata}
    extra_images = [p.name for p in images if p.name not in metadata_names]

    labeled_path = data_dir / "labels.json"
    labeled = json.loads(labeled_path.read_text(encoding="utf-8")) if labeled_path.exists() else []

    cfg = RECOMMENDED_CONFIGS[args.model]
    model_dir = args.model_dir or str(Path.home() / ".cache" / "grid-models" / args.model)

    t_init = time.perf_counter()
    solver = GridSolver(model_name=args.model, model_dir=model_dir, auto_download=True)
    init_seconds = time.perf_counter() - t_init

    decode_ok = geometry_ok = 0
    geometry_failures: list[dict] = []
    encode_errors: list[dict] = []
    predictions: dict[str, list[int]] = {}
    scores_by_name: dict[str, object] = {}
    click_counter: Counter[int] = Counter()
    total_seconds = 0.0

    for path in images:
        name = path.name
        t0 = time.perf_counter()
        d_ok, g_ok, geom_error = inspect_geometry(path)
        decode_ok += int(d_ok)
        geometry_ok += int(g_ok)
        if not g_ok:
            geometry_failures.append({"file": f"raw/{name}", "error": geom_error})
        if g_ok:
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
                encode_errors.append(
                    {"file": f"raw/{name}", "error": f"{type(exc).__name__}: {exc}"}
                )
        total_seconds += time.perf_counter() - t0
        if len(predictions) + len(encode_errors) == len(images) or len(predictions) % 100 == 0 and len(predictions):
            print(
                f"进度 {len(predictions)}/{len(images)}: ok={geometry_ok} encode_fail={len(encode_errors)}",
                flush=True,
            )

    labeled_metrics = evaluate_labeled(
        labeled, predictions, scores_by_name, max_matches=solver.max_matches
    )
    click_distribution = {str(k): click_counter[k] for k in sorted(click_counter)}
    click_distribution_text = "，".join(f"{k} 格 {v} 张" for k, v in click_distribution.items()) or "无"

    payload = {
        "model": args.model,
        "data_dir": str(data_dir),
        "config": cfg,
        "max_matches": solver.max_matches,
        "images_total": len(images),
        "metadata_records": len(metadata),
        "extra_images": extra_images,
        "labeled_total": len(labeled),
        "unlabeled_total": len(images) - len(labeled),
        "decode_ok": decode_ok,
        "geometry_ok": geometry_ok,
        "geometry_failures": geometry_failures,
        "encode_ok": len(predictions),
        "encode_errors": encode_errors,
        "predicted": len(predictions),
        "click_distribution": click_distribution,
        "click_distribution_text": click_distribution_text,
        "init_seconds": init_seconds,
        "total_seconds": total_seconds,
        "avg_ms_per_image": total_seconds / len(images) * 1000 if images else 0.0,
        "labeled_metrics": labeled_metrics,
        "predictions": [
            {"file": f"raw/{p.name}", "predicted": predictions.get(p.name)}
            for p in images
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
        f"{args.model}: decode={decode_ok}/{len(images)} geometry={geometry_ok}/{len(images)} "
        f"encode={len(predictions)}/{len(images)} labeled={labeled_metrics['exact']}/{labeled_metrics['n']} "
        f"F1={labeled_metrics['f1']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
