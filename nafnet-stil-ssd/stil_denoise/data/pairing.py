from __future__ import annotations

import torch
import torch.nn.functional as F


def jitter_pair(frame: torch.Tensor, max_shift_x: int = 1, max_shift_t: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Create two noisy views from one frame by tiny shifts and blind-pixel replacement."""
    # 对只有一张 noisy 图的情况，构造两个轻微不同的视图用于自监督训练。
    a = frame.clone()
    b = frame.clone()
    # 随机小幅平移，模拟重复采集时可能存在的微小位置差异。
    shift_x = int(torch.randint(-max_shift_x, max_shift_x + 1, (1,)).item())
    shift_t = int(torch.randint(-max_shift_t, max_shift_t + 1, (1,)).item())
    b = torch.roll(b, shifts=(shift_x, shift_t), dims=(-2, -1))
    return blind_pixel_view(a), blind_pixel_view(b)


def blind_pixel_view(frame: torch.Tensor, mask_prob: float = 0.025) -> torch.Tensor:
    """Replace random pixels with local neighbor values to reduce identity shortcut risk."""
    # blind-pixel 思想：随机遮住少量像素，避免网络只学会复制输入。
    if mask_prob <= 0:
        return frame
    mask = torch.rand_like(frame) < mask_prob
    # 用 3x3 邻域平均值替换被遮住的像素。
    neighbors = F.avg_pool2d(frame.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    return torch.where(mask, neighbors, frame)


def sn2n_diagonal_pair(frame: torch.Tensor, interpolation: str = "bilinear") -> tuple[torch.Tensor, torch.Tensor]:
    """SN2N-style diagonal resampling pair from one noisy frame.

    The two views are made from alternating diagonal pixels:
    view A = average(upper-left, lower-right)
    view B = average(upper-right, lower-left)
    """
    h, w = frame.shape[-2:]
    h_even = h - (h % 2)
    w_even = w - (w % 2)
    frame = frame[..., :h_even, :w_even]

    upper_left = frame[..., 0::2, 0::2]
    upper_right = frame[..., 0::2, 1::2]
    lower_right = frame[..., 1::2, 1::2]
    lower_left = frame[..., 1::2, 0::2]

    left = 0.5 * (upper_left + lower_right)
    right = 0.5 * (upper_right + lower_left)

    mode = "bicubic" if interpolation == "bicubic" else "bilinear"
    left = F.interpolate(left.unsqueeze(0), size=(h_even, w_even), mode=mode, align_corners=False).squeeze(0)
    right = F.interpolate(right.unsqueeze(0), size=(h_even, w_even), mode=mode, align_corners=False).squeeze(0)
    return left, right
