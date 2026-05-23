#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from stil_denoise.utils.metrics import psnr, snr_db


def parse_args() -> argparse.Namespace:
    # 指定一个包含 clean/noisy/denoised 的 npz 文件。
    parser = argparse.ArgumentParser(description="Evaluate denoised STIL waveforms when clean data exists.")
    parser.add_argument("--input", required=True)
    return parser.parse_args()


def main() -> None:
    # 读取数据并检查是否有 clean 真值。
    args = parse_args()
    data = np.load(args.input)
    if "clean" not in data:
        raise SystemExit("No clean array found. Evaluation requires synthetic or calibrated reference data.")
    # 转成 torch.Tensor，方便直接复用 metrics 函数。
    clean = torch.from_numpy(data["clean"]).float()
    noisy = torch.from_numpy(data["noisy"]).float()
    denoised = torch.from_numpy(data["denoised"]).float()
    # 分别输出 noisy 和 denoised 相对于 clean 的指标。
    print(f"noisy_snr_db: {snr_db(clean, noisy).mean().item():.3f}")
    print(f"denoised_snr_db: {snr_db(clean, denoised).mean().item():.3f}")
    print(f"noisy_psnr_db: {psnr(clean, noisy, data_range=float(clean.max())).mean().item():.3f}")
    print(f"denoised_psnr_db: {psnr(clean, denoised, data_range=float(clean.max())).mean().item():.3f}")


if __name__ == "__main__":
    # 只有直接运行 evaluate.py 时才计算指标。
    main()
