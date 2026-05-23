from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .pairing import blind_pixel_view, jitter_pair, sn2n_diagonal_pair


def _normalize(x: np.ndarray, mode: str, lo: float, hi: float) -> np.ndarray:
    # 归一化能让不同强度范围的数据更容易训练。
    if mode == "none":
        return x.astype(np.float32)
    if mode == "percentile":
        # 用百分位数避免极端亮点影响整体缩放。
        a, b = np.percentile(x, [lo, hi])
        x = (x - a) / max(b - a, 1e-6)
        return np.clip(x, 0, 1).astype(np.float32)
    raise ValueError(f"Unknown normalize mode: {mode}")


class STILNoisyPairDataset(Dataset):
    """读取 STIL noisy-only 或 noisy-pair 数据，并返回训练用的成对样本。"""

    def __init__(
        self,
        path: str | Path,
        input_key: str = "noisy",
        normalize: str = "percentile",
        percentile_low: float = 0.1,
        percentile_high: float = 99.9,
        pair_mode: str = "blindspot_jitter",
        crop_size: tuple[int, int] | None = None,
        adjacent_window: int = 5,
        adjacent_reduce: str = "mean",
        sn2n_interpolation: str = "bilinear",
    ) -> None:
        # path 指向 .npz 文件，里面可以只有 noisy，也可以有 noisy_a/noisy_b。
        self.path = Path(path)
        self.is_tif_dir = self.path.is_dir()
        self.clean = None
        self.noisy_b = None
        self.has_pairs = False
        self.normalize = normalize
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high
        self.pair_mode = pair_mode
        self.crop_size = crop_size
        self.adjacent_window = adjacent_window
        self.adjacent_reduce = "median" if pair_mode == "adjacent5_median" else adjacent_reduce
        self.sn2n_interpolation = sn2n_interpolation

        if self.is_tif_dir:
            # 如果 path 是文件夹，就直接读取里面的 .tif/.tiff 原始 STIL 图像。
            candidates = sorted(
                list(self.path.glob("*.tif"))
                + list(self.path.glob("*.tiff"))
                + list(self.path.glob("*.TIF"))
                + list(self.path.glob("*.TIFF"))
            )
            # macOS 拷贝到 Windows 时可能出现 ._xxx.tif 资源文件，它不是图像，必须忽略。
            self.files = [p for p in candidates if not p.name.startswith("._")]
            if not self.files:
                raise FileNotFoundError(f"No TIF files found in {self.path}")
            self.noisy = None
            return

        data = np.load(self.path)
        # clean 只在合成数据或有参考真值时存在，真实 noisy-only 数据通常没有。
        self.clean = data["clean"] if "clean" in data else None
        self.has_pairs = "noisy_a" in data and "noisy_b" in data
        if self.has_pairs:
            # 如果有重复采集的真实 noisy pair，就优先使用真实 pair。
            noisy = data["noisy_a"]
            noisy_b = data["noisy_b"]
        else:
            # 如果只有 noisy，就后面用 blindspot_jitter 自动构造 pair。
            noisy = data[input_key]
            noisy_b = None
        # 对输入和目标使用同样的归一化策略。
        self.noisy = _normalize(noisy, normalize, percentile_low, percentile_high)
        self.noisy_b = (
            _normalize(noisy_b, normalize, percentile_low, percentile_high)
            if noisy_b is not None
            else None
        )
        self.clean = (
            _normalize(self.clean, normalize, percentile_low, percentile_high)
            if self.clean is not None
            else None
        )
        self.pair_mode = pair_mode
        self.crop_size = crop_size
        self.adjacent_window = adjacent_window
        self.adjacent_reduce = "median" if pair_mode == "adjacent5_median" else adjacent_reduce
        self.sn2n_interpolation = sn2n_interpolation

    def __len__(self) -> int:
        # 数据集长度就是帧数 N。
        if self.is_tif_dir:
            return len(self.files)
        return int(self.noisy.shape[0])

    def _load_tif(self, idx: int) -> torch.Tensor:
        # 读取一张 16-bit TIF，并按单张图自身的百分位数归一化到 0-1。
        path = self.files[idx]
        try:
            arr = np.array(Image.open(path)).astype(np.float32)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read TIF image: {path}. "
                "The file may be incomplete, corrupted, or not a real TIF image."
            ) from exc
        arr = _normalize(
            arr,
            self.normalize,
            self.percentile_low,
            self.percentile_high,
        )
        return torch.from_numpy(arr).unsqueeze(0)

    def _adjacent_indices(self, idx: int) -> list[int]:
        # 取 idx 附近的连续帧，比如窗口为 5 时就是 idx-2 到 idx+2。
        half = self.adjacent_window // 2
        start = max(0, idx - half)
        end = min(len(self) - 1, idx + half)
        indices = list(range(start, end + 1))
        # 边界处不足 5 张时，用边界帧补齐，保证每个样本窗口大小一致。
        while len(indices) < self.adjacent_window:
            if indices[0] > 0:
                indices.insert(0, indices[0] - 1)
            else:
                indices.append(indices[-1])
        return indices[: self.adjacent_window]

    def _reduce_adjacent(self, frames: torch.Tensor) -> torch.Tensor:
        # 把相邻多帧合成一个更稳定的参考目标，mean 更平滑，median 更抗异常点。
        if self.adjacent_reduce == "median":
            return frames.median(dim=0).values
        if self.adjacent_reduce == "mean":
            return frames.mean(dim=0)
        raise ValueError(f"Unknown adjacent_reduce: {self.adjacent_reduce}")

    def _tif_adjacent_pair(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # 输入用当前帧，目标用相邻窗口的平均/中位数帧。
        a = self._load_tif(idx)
        frames = torch.stack([self._load_tif(i) for i in self._adjacent_indices(idx)], dim=0)
        b = self._reduce_adjacent(frames)
        return blind_pixel_view(a), b

    def _sample_adjacent_target_index(self, idx: int) -> int:
        # 从相邻 5 张里随机拿一张当 noisy_b，尽量避开当前输入帧本身。
        candidates = [i for i in self._adjacent_indices(idx) if i != idx]
        if not candidates:
            return idx
        choice = torch.randint(0, len(candidates), (1,)).item()
        return candidates[choice]

    def _tif_adjacent_random_pair(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Noise2Noise 风格：当前帧做输入，相邻另一帧做目标。
        a = self._load_tif(idx)
        b = self._load_tif(self._sample_adjacent_target_index(idx))
        return blind_pixel_view(a), blind_pixel_view(b)

    def _array_adjacent_pair(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # .npz 数据也支持相邻 5 帧模式，方便以后处理已经打包的数据。
        a = torch.from_numpy(self.noisy[idx]).unsqueeze(0)
        frames = torch.stack(
            [torch.from_numpy(self.noisy[i]).unsqueeze(0) for i in self._adjacent_indices(idx)],
            dim=0,
        )
        b = self._reduce_adjacent(frames)
        return blind_pixel_view(a), b

    def _array_adjacent_random_pair(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # .npz 数据的相邻随机帧版本。
        a = torch.from_numpy(self.noisy[idx]).unsqueeze(0)
        target_idx = self._sample_adjacent_target_index(idx)
        b = torch.from_numpy(self.noisy[target_idx]).unsqueeze(0)
        return blind_pixel_view(a), blind_pixel_view(b)

    def _crop(self, *frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # 随机裁剪可以节省显存，也能增强数据多样性。
        if self.crop_size is None:
            return frames
        ch, cw = self.crop_size
        h, w = frames[0].shape[-2:]
        if ch > h or cw > w:
            return frames
        # 所有相关帧必须裁同一个位置，保证 noisy_a/noisy_b/clean 对齐。
        y = torch.randint(0, h - ch + 1, (1,)).item()
        x = torch.randint(0, w - cw + 1, (1,)).item()
        return tuple(f[..., y : y + ch, x : x + cw] for f in frames)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.is_tif_dir:
            # 真实 TIF 没有 clean/noisy_b，就从同一张图构造 noisy-only 自监督 pair。
            if self.pair_mode == "sn2n_diagonal":
                a, b = sn2n_diagonal_pair(self._load_tif(idx), self.sn2n_interpolation)
            elif self.pair_mode == "adjacent5_random":
                a, b = self._tif_adjacent_random_pair(idx)
            elif self.pair_mode in {"adjacent5_mean", "adjacent5_median", "adjacent_window"}:
                a, b = self._tif_adjacent_pair(idx)
            else:
                a = self._load_tif(idx)
            if self.pair_mode == "blindspot_jitter":
                a, b = jitter_pair(a)
            elif self.pair_mode not in {"sn2n_diagonal", "adjacent5_random", "adjacent5_mean", "adjacent5_median", "adjacent_window"}:
                b = a.clone()
            a, b = self._crop(a, b)
            return {"noisy_a": a, "noisy_b": b, "clean": torch.empty(0)}

        # PyTorch 卷积需要 channel 维度，所以从 [H,W] 变成 [1,H,W]。
        if self.noisy_b is None and self.pair_mode == "sn2n_diagonal":
            a = torch.from_numpy(self.noisy[idx]).unsqueeze(0)
            a, b = sn2n_diagonal_pair(a, self.sn2n_interpolation)
        elif self.noisy_b is None and self.pair_mode == "adjacent5_random":
            a, b = self._array_adjacent_random_pair(idx)
        elif self.noisy_b is None and self.pair_mode in {"adjacent5_mean", "adjacent5_median", "adjacent_window"}:
            a, b = self._array_adjacent_pair(idx)
        else:
            a = torch.from_numpy(self.noisy[idx]).unsqueeze(0)
        if self.noisy_b is not None:
            b = torch.from_numpy(self.noisy_b[idx]).unsqueeze(0)
        elif self.pair_mode == "blindspot_jitter":
            # 从单张 noisy 图构造自监督 pair。
            a, b = jitter_pair(a)
        elif self.pair_mode in {"sn2n_diagonal", "adjacent5_random", "adjacent5_mean", "adjacent5_median", "adjacent_window"}:
            pass
        else:
            b = a.clone()

        if self.clean is not None:
            # 如果有 clean，就一起返回，方便验证 SNR/PSNR。
            clean = torch.from_numpy(self.clean[idx]).unsqueeze(0)
            a, b, clean = self._crop(a, b, clean)
        else:
            a, b = self._crop(a, b)
            clean = torch.empty(0)
        return {"noisy_a": a, "noisy_b": b, "clean": clean}


def create_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    # 根据 YAML 配置创建训练集和验证集 DataLoader。
    data_cfg = cfg["data"]
    crop = data_cfg.get("crop_size")
    crop_size = tuple(crop) if crop else None
    # train/val 共用的数据处理参数。
    common = dict(
        input_key=data_cfg.get("input_key", "noisy"),
        normalize=data_cfg.get("normalize", "percentile"),
        percentile_low=data_cfg.get("percentile_low", 0.1),
        percentile_high=data_cfg.get("percentile_high", 99.9),
        pair_mode=data_cfg.get("pair_mode", "blindspot_jitter"),
        crop_size=crop_size,
        adjacent_window=data_cfg.get("adjacent_window", 5),
        adjacent_reduce=data_cfg.get("adjacent_reduce", "mean"),
        sn2n_interpolation=data_cfg.get("sn2n_interpolation", "bilinear"),
    )
    train_ds = STILNoisyPairDataset(data_cfg["train_path"], **common)
    val_ds = STILNoisyPairDataset(data_cfg["val_path"], **common)
    # shuffle=True 只用于训练，让每个 epoch 的顺序不同。
    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg.get("batch_size", 8),
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 2),
        pin_memory=torch.cuda.is_available(),
    )
    # 验证集不打乱，方便复现实验结果。
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg.get("batch_size", 8),
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 2),
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
