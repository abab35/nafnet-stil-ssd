from __future__ import annotations

import torch


def snr_db(signal: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    # SNR 越高，说明估计结果相对噪声越干净。
    noise = signal - estimate
    signal_power = torch.mean(signal**2, dim=(-2, -1))
    noise_power = torch.mean(noise**2, dim=(-2, -1))
    return 10.0 * torch.log10((signal_power + 1e-8) / (noise_power + 1e-8))


def psnr(signal: torch.Tensor, estimate: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    # PSNR 是图像恢复常用指标，越高越好。
    mse = torch.mean((signal - estimate) ** 2, dim=(-2, -1))
    return 20.0 * torch.log10(torch.tensor(data_range, device=signal.device)) - 10.0 * torch.log10(mse + 1e-8)
