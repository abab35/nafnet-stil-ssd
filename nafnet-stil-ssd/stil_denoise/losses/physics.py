from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PhysicsLossConfig:
    """损失函数权重配置：控制每一项约束在总损失中的重要程度。"""

    lambda_n2n: float = 1.0
    lambda_peak: float = 0.05
    lambda_fft: float = 0.02
    lambda_tv: float = 0.0005
    lambda_sn2n_self: float = 0.0
    peak_temperature: float = 0.08
    tv_weight_x: float = 0.35
    tv_weight_t: float = 1.0


def soft_peak_position(x: torch.Tensor, temperature: float = 0.08) -> torch.Tensor:
    """Differentiable peak location along time axis t."""
    # 用 softmax 近似找峰值位置，这样可以反向传播训练网络。
    weights, t = _soft_waveform_weights(x, temperature)
    return (weights * t).sum(dim=-1)


def _soft_waveform_weights(x: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    # 先沿空间方向 x 求平均，得到一条时间波形曲线。
    profile = x.mean(dim=-2)
    # 把波形拉到 0 到 1，避免不同亮度影响峰值位置估计。
    profile = profile - profile.amin(dim=-1, keepdim=True)
    profile = profile / (profile.amax(dim=-1, keepdim=True) + 1e-6)
    # temperature 越小，softmax 越接近真正的 argmax。
    weights = torch.softmax(profile / max(temperature, 1e-6), dim=-1)
    # t 是归一化后的时间坐标，范围 0 到 1。
    t = torch.linspace(0, 1, profile.shape[-1], device=x.device, dtype=x.dtype)
    return weights, t


def soft_pulse_width(x: torch.Tensor, temperature: float = 0.08) -> torch.Tensor:
    """Soft temporal pulse width proxy proportional to FWHM for Gaussian echoes."""
    # 对高斯脉冲来说，标准差和 FWHM 成正比，所以这里用软标准差近似脉宽。
    weights, t = _soft_waveform_weights(x, temperature)
    center = (weights * t).sum(dim=-1, keepdim=True)
    variance = (weights * (t - center) ** 2).sum(dim=-1)
    return torch.sqrt(variance + 1e-8)


def peak_preserving_loss(pred: torch.Tensor, ref: torch.Tensor, temperature: float) -> torch.Tensor:
    # 保持峰值位置，避免去噪后目标距离/到达时间偏移。
    pos = F.l1_loss(soft_peak_position(pred, temperature), soft_peak_position(ref, temperature))
    # 保持脉冲宽度，避免波形被过度平滑或变尖。
    width = F.l1_loss(soft_pulse_width(pred, temperature), soft_pulse_width(ref, temperature))
    pred_profile = pred.mean(dim=-2)
    ref_profile = ref.mean(dim=-2)
    # 保持总能量分布，避免网络凭空增强或削弱回波。
    energy = F.l1_loss(pred_profile.sum(dim=-1), ref_profile.sum(dim=-1))
    return pos + width + 0.01 * energy


def fft_consistency_loss(pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # FFT 约束让去噪结果在频域上仍然接近输入的真实物理频率结构。
    pred_fft = torch.fft.rfft2(pred, norm="ortho")
    ref_fft = torch.fft.rfft2(ref, norm="ortho")
    # log1p 压缩大频率分量，避免少数强信号支配损失。
    return F.l1_loss(torch.log1p(torch.abs(pred_fft)), torch.log1p(torch.abs(ref_fft)))


def anisotropic_tv_loss(x: torch.Tensor, weight_x: float = 0.35, weight_t: float = 1.0) -> torch.Tensor:
    # TV 损失鼓励图像平滑，但 x/t 两个方向可以设置不同强度。
    dx = torch.abs(x[..., 1:, :] - x[..., :-1, :]).mean()
    dt = torch.abs(x[..., :, 1:] - x[..., :, :-1]).mean()
    return weight_x * dx + weight_t * dt


def denoising_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    noisy_ref: torch.Tensor,
    cfg: PhysicsLossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Noise2Noise 主损失：让一个 noisy 输入的输出接近另一个独立 noisy 观测。
    n2n = F.l1_loss(pred, target)
    # 物理约束使用 noisy_ref 作为参考，防止网络生成不存在的结构。
    peak = peak_preserving_loss(pred, noisy_ref, cfg.peak_temperature)
    fft = fft_consistency_loss(pred, noisy_ref)
    tv = anisotropic_tv_loss(pred, cfg.tv_weight_x, cfg.tv_weight_t)
    # 总损失是各项加权求和。
    total = (
        cfg.lambda_n2n * n2n
        + cfg.lambda_peak * peak
        + cfg.lambda_fft * fft
        + cfg.lambda_tv * tv
    )
    # parts 方便训练时打印每一项损失，判断是哪一项在变化。
    parts = {
        "loss": float(total.detach().cpu()),
        "n2n": float(n2n.detach().cpu()),
        "peak": float(peak.detach().cpu()),
        "fft": float(fft.detach().cpu()),
        "tv": float(tv.detach().cpu()),
    }
    return total, parts


def sn2n_symmetric_loss(
    pred_a: torch.Tensor,
    pred_b: torch.Tensor,
    input_a: torch.Tensor,
    input_b: torch.Tensor,
    cfg: PhysicsLossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SN2N self-constrained loss: A->B, B->A, and output consistency."""
    loss_ab = F.l1_loss(pred_a, input_b)
    loss_ba = F.l1_loss(pred_b, input_a)
    consistency = F.l1_loss(pred_a, pred_b)
    sn2n = (loss_ab + loss_ba + cfg.lambda_sn2n_self * consistency) / (2.0 + cfg.lambda_sn2n_self)

    peak = peak_preserving_loss(pred_a, input_a, cfg.peak_temperature)
    fft = fft_consistency_loss(pred_a, input_a)
    tv = anisotropic_tv_loss(pred_a, cfg.tv_weight_x, cfg.tv_weight_t)
    total = (
        cfg.lambda_n2n * sn2n
        + cfg.lambda_peak * peak
        + cfg.lambda_fft * fft
        + cfg.lambda_tv * tv
    )
    parts = {
        "loss": float(total.detach().cpu()),
        "n2n": float(sn2n.detach().cpu()),
        "sn2n_ab": float(loss_ab.detach().cpu()),
        "sn2n_ba": float(loss_ba.detach().cpu()),
        "sn2n_self": float(consistency.detach().cpu()),
        "peak": float(peak.detach().cpu()),
        "fft": float(fft.detach().cpu()),
        "tv": float(tv.detach().cpu()),
    }
    return total, parts
