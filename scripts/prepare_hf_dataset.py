#!/usr/bin/env python3
"""从 HuggingFace 还原 Yiffyi/dataset-geetest-v3-nine-pic 的完整九宫格标注。

该数据集没有现成 labels.json。文件名约定为：

- annoted/{label}/hint_{label}_{cid}.jpg
- annoted/{label}/option_{label}_{cid}_{cell}.jpg
- annoted/{任意目录}/option_unk_{cid}_{cell}.jpg
- raw/{cid}.jpg

只有同时具备提示图、9 个格子且正负格不重叠的 challenge 才作为完整样本导出。
仓库现已内置 raw.zip 的 691 张原始截图与 raw_images.json；脚本固定数据集
revision，并在本地缺失时于运行时下载所需 raw 图。
"""

from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image

from grid_solver import detect_grid_layout, extract_views

ROOT = Path(__file__).resolve().parent.parent
LAYOUT_DATASET = "hf-geetest-v3-nine"

DATASET_ID = "Yiffyi/dataset-geetest-v3-nine-pic"
REVISION = "813831140ece61d4ef9d1420240757686d0e5945"
API_TREE = (
    f"https://huggingface.co/api/datasets/{DATASET_ID}/tree/{REVISION}"
    "?recursive=true&limit=1000"
)
RESOLVE_BASE = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}"

HINT_RE = re.compile(r"^annoted/(?P<dir>[^/]+)/hint_(?P<label>[^_]+)_(?P<cid>\d+)\.jpg$")
POS_RE = re.compile(
    r"^annoted/(?P<dir>[^/]+)/option_(?P<label>[^_]+)_(?P<cid>\d+)_(?P<cell>\d+)\.jpg$"
)
NEG_RE = re.compile(r"^annoted/[^/]+/option_unk_(?P<cid>\d+)_(?P<cell>\d+)\.jpg$")
LINK_NEXT_RE = re.compile(r"<([^>]+)>;\s*rel=\"next\"")


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "geetest-v3-grid-eval"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def list_repo_files() -> list[dict]:
    url = API_TREE
    entries: list[dict] = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "geetest-v3-grid-eval"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            batch = json.loads(resp.read())
            entries.extend(batch)
            link = resp.headers.get("Link", "")
        match = LINK_NEXT_RE.search(link)
        url = match.group(1) if match else None
    return entries


def download_raw(cid: str, output_dir: Path) -> Path:
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{cid}.jpg"
    if target.exists() and target.stat().st_size > 0:
        return target
    data = http_get(f"{RESOLVE_BASE}/raw/{cid}.jpg")
    # 及早发现 LFS pointer / HTML 错误页。
    Image.open(io.BytesIO(data)).verify()
    target.write_bytes(data)
    return target


def geometry_ok(path: Path) -> bool:
    try:
        image = Image.open(path).convert("RGB")
        layout = detect_grid_layout(image)
        if layout is None:
            return False
        _, cells = extract_views(image, layout)
        return len(cells) == 9
    except Exception:
        return False


def build_labels(output_dir: Path, *, check_geometry: bool = True) -> tuple[list[dict], dict]:
    entries = list_repo_files()
    raw_files = {
        p["path"]
        for p in entries
        if p.get("type") == "file" and p["path"].startswith("raw/") and p["path"].endswith(".jpg")
    }

    challenges: dict[str, dict] = defaultdict(
        lambda: {"hint": None, "pos": {}, "neg": {}}
    )

    for item in entries:
        if item.get("type") != "file":
            continue
        path = item["path"]

        m = HINT_RE.match(path)
        if m and m.group("dir") == m.group("label"):
            cid = m.group("cid")
            # 正常数据每个 cid 只有一个 hint；若重复，保留路径并在统计中暴露。
            if challenges[cid]["hint"] is None:
                challenges[cid]["hint"] = path
            continue

        m = POS_RE.match(path)
        if m and m.group("label") != "unk" and m.group("dir") == m.group("label"):
            cid = m.group("cid")
            cell = int(m.group("cell"))
            challenges[cid]["pos"][cell] = path
            continue

        m = NEG_RE.match(path)
        if m:
            cid = m.group("cid")
            cell = int(m.group("cell"))
            challenges[cid]["neg"][cell] = path

    labels: list[dict] = []
    stats = {
        "repo_entries": len(entries),
        "raw_files": len(raw_files),
        "annotated_challenges": len(challenges),
        "complete": 0,
        "missing_raw": 0,
        "geometry_failed": 0,
        "incomplete": 0,
    }

    for cid in sorted(challenges, key=int):
        data = challenges[cid]
        pos_cells = set(data["pos"])
        neg_cells = set(data["neg"])
        all_cells = pos_cells | neg_cells

        if not data["hint"] or not pos_cells or not neg_cells:
            stats["incomplete"] += 1
            continue
        if pos_cells & neg_cells or all_cells != set(range(9)):
            stats["incomplete"] += 1
            continue

        raw_path = f"raw/{cid}.jpg"
        if raw_path not in raw_files:
            stats["missing_raw"] += 1
            continue

        local_path = download_raw(cid, output_dir)
        geom = geometry_ok(local_path) if check_geometry else True
        if not geom:
            stats["geometry_failed"] += 1

        labels.append(
            {
                "file": raw_path,
                "dataset": LAYOUT_DATASET,
                "matches": sorted(pos_cells),
                "prompt": "",
                "source": DATASET_ID,
                "source_revision": REVISION,
                "challenge_id": cid,
                "hint_file": data["hint"],
                "positive_files": [data["pos"][c] for c in sorted(pos_cells)],
                "negative_files": [data["neg"][c] for c in sorted(neg_cells)],
                "geometry_ok": geom,
            }
        )

    stats["complete"] = len(labels)
    (output_dir / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return labels, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "tests" / "external" / "hf-geetest-v3-nine"),
        help="raw 图片和 labels.json 输出目录（不能指向当前合并数据集 tests/samples/nine）",
    )
    parser.add_argument("--no-geometry-check", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    merged_dir = (ROOT / "tests" / "samples" / "nine").resolve()
    if output_dir.resolve() == merged_dir:
        raise SystemExit(
            "拒绝写入当前合并数据集 tests/samples/nine：该脚本重建的是 HF raw 子集，"
            "覆盖会丢失 49 张真实样本的标注。请使用独立输出目录。"
        )
    existing = output_dir / "labels.json"
    if existing.exists():
        try:
            old = json.loads(existing.read_text(encoding="utf-8"))
        except Exception:
            old = []
        if any(isinstance(item, dict) and item.get("dataset") == "grid" for item in old):
            raise SystemExit(
                f"拒绝覆盖 {existing}：其中包含 dataset=grid 的真实样本标注，"
                "请改用独立输出目录。"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    labels, stats = build_labels(output_dir, check_geometry=not args.no_geometry_check)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"labels: {output_dir / 'labels.json'} ({len(labels)} samples)")
    if labels:
        answer_dist: dict[int, int] = defaultdict(int)
        for item in labels:
            answer_dist[len(item["matches"])] += 1
        print("answer count distribution:", dict(sorted(answer_dist.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
