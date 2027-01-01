#!/usr/bin/env python3
"""输出 CI 运行环境指纹，便于追踪跨 runner 的数值差异。"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def runtime_info() -> dict:
    return {
        "runner_image": os.environ.get("ImageOS", "unknown"),
        "runner_image_version": os.environ.get("ImageVersion", "unknown"),
        "cpu_model": cpu_model(),
        "python": platform.python_version(),
        "onnxruntime": package_version("onnxruntime"),
        "numpy": package_version("numpy"),
        "pillow": package_version("pillow"),
        "tokenizers": package_version("tokenizers"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "github_sha": os.environ.get("GITHUB_SHA", ""),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", help="同时写入 JSON 文件")
    args = parser.parse_args()

    info = runtime_info()
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"- Runner 镜像：`{info['runner_image']}` / `{info['runner_image_version']}`")
    print(f"- CPU：{info['cpu_model']}")
    print(
        f"- 环境：Python {info['python']} · onnxruntime {info['onnxruntime']} · "
        f"NumPy {info['numpy']} · Pillow {info['pillow']} · tokenizers {info['tokenizers']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
