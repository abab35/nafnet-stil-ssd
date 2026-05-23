#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from stil_denoise.utils.visualization import save_waveform_panel


def parse_indices(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    # 定义输入结果文件、输出目录和可视化数量。
    parser = argparse.ArgumentParser(description="Visualize STIL waveform denoising results.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num", type=int, default=12)
    parser.add_argument("--indices", default=None, help="Comma-separated sample indices, e.g. 0,5,20")
    return parser.parse_args()


def main() -> None:
    # 读取 predictions.npz，并逐张保存波形对比图。
    args = parse_args()
    data = np.load(args.input)
    noisy = data["noisy"]
    denoised = data["denoised"]
    # clean 只有合成数据或带真值的数据里才会有。
    clean = data["clean"] if "clean" in data else None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    indices = parse_indices(args.indices) or list(range(min(args.num, len(noisy))))
    for i in indices:
        if i < 0 or i >= len(noisy):
            print(f"skip index {i}: valid range is 0-{len(noisy) - 1}")
            continue
        save_waveform_panel(
            noisy[i],
            denoised[i],
            out / f"waveform_{i:03d}.png",
            None if clean is None else clean[i],
        )
    print(f"saved figures to {out}")


if __name__ == "__main__":
    # 只有直接运行 visualize_waveforms.py 时才生成图片。
    main()
