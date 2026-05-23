from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_waveform_panel(
    noisy: np.ndarray,
    denoised: np.ndarray,
    output: str | Path,
    clean: np.ndarray | None = None,
) -> None:
    # 保存一张图：上面显示二维波形图像，下面显示平均时间波形曲线。
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ncols = 3 if clean is not None else 2
    fig, axes = plt.subplots(2, ncols, figsize=(4.5 * ncols, 6), constrained_layout=True)
    # 如果有 clean，就同时展示 clean；真实数据通常只有 noisy 和 denoised。
    images = [noisy, denoised] if clean is None else [noisy, denoised, clean]
    titles = ["Noisy", "Denoised"] if clean is None else ["Noisy", "Denoised", "Clean"]
    vmin = min(float(np.nanmin(img)) for img in images)
    vmax = max(float(np.nanmax(img)) for img in images)
    for ax, img, title in zip(axes[0], images, titles):
        # 第一行：二维 STIL 图像，横轴是时间 t，纵轴是空间 x。
        im = ax.imshow(img, cmap="magma", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("time bin t")
        ax.set_ylabel("spatial coordinate x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    for ax, img, title in zip(axes[1], images, titles):
        # 第二行：沿空间方向平均后的一维波形，方便看峰值和脉宽。
        ax.plot(img.mean(axis=0), lw=1.5)
        ax.set_title(f"{title} mean waveform")
        ax.set_xlabel("time bin t")
        ax.set_ylabel("intensity")
    fig.savefig(output, dpi=180)
    plt.close(fig)
