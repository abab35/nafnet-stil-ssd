#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from stil_denoise.models import build_model
from stil_denoise.utils import load_config
from stil_denoise.utils.checkpoint import load_checkpoint
from stil_denoise.utils.visualization import save_waveform_panel


def parse_indices(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def read_tif_dir(path: Path, indices: list[int] | None) -> tuple[np.ndarray, list[str], list[int]]:
    candidates = sorted(
        list(path.glob("*.tif"))
        + list(path.glob("*.tiff"))
        + list(path.glob("*.TIF"))
        + list(path.glob("*.TIFF"))
    )
    files = [p for p in candidates if not p.name.startswith("._")]
    if not files:
        raise FileNotFoundError(f"No TIF files found in {path}")
    selected = indices or list(range(len(files)))
    valid = []
    for idx in selected:
        if idx < 0 or idx >= len(files):
            print(f"skip index {idx}: valid range is 0-{len(files) - 1}")
            continue
        valid.append(idx)
    if not valid:
        raise ValueError("No valid indices selected")
    frames = [np.array(Image.open(files[idx])).astype(np.float32) for idx in valid]
    return np.stack(frames, axis=0), [files[idx].name for idx in valid], valid


def parse_hw(value: str) -> tuple[int, int]:
    parts = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(parts) == 1:
        return parts[0], parts[0]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValueError("Expected one int or H,W")


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def blend_window(height: int, width: int, floor: float = 0.05) -> np.ndarray:
    wy = np.hanning(height) if height > 1 else np.ones(1)
    wx = np.hanning(width) if width > 1 else np.ones(1)
    window = np.outer(wy, wx).astype(np.float32)
    return np.maximum(window, floor)


def predict_tiled(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    tile_hw: tuple[int, int],
    overlap_hw: tuple[int, int],
) -> np.ndarray:
    height, width = image.shape
    tile_h, tile_w = tile_hw
    overlap_h, overlap_w = overlap_hw
    if overlap_h >= tile_h or overlap_w >= tile_w:
        raise ValueError("tile overlap must be smaller than tile size")

    padded = np.pad(
        image,
        ((overlap_h, overlap_h), (overlap_w, overlap_w)),
        mode="reflect",
    )
    padded_h, padded_w = padded.shape
    stride_h = tile_h - overlap_h
    stride_w = tile_w - overlap_w
    tile_h = min(tile_h, padded_h)
    tile_w = min(tile_w, padded_w)
    weight = blend_window(tile_h, tile_w)
    accum = np.zeros_like(padded, dtype=np.float32)
    weights = np.zeros_like(padded, dtype=np.float32)

    for y in tile_starts(padded_h, tile_h, stride_h):
        for x in tile_starts(padded_w, tile_w, stride_w):
            patch = padded[y : y + tile_h, x : x + tile_w]
            tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
            pred = model(tensor).clamp(0, 1).squeeze(0).squeeze(0).detach().cpu().numpy()
            accum[y : y + tile_h, x : x + tile_w] += pred * weight
            weights[y : y + tile_h, x : x + tile_w] += weight

    pred = accum / np.maximum(weights, 1e-6)
    return pred[overlap_h : overlap_h + height, overlap_w : overlap_w + width]


def parse_args() -> argparse.Namespace:
    # 定义推理需要的命令行参数。
    parser = argparse.ArgumentParser(description="Run STIL denoising inference.")
    parser.add_argument("--config", default="configs/streaknet_sn2n_nafnet.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--key", default="noisy")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--indices", default=None, help="Comma-separated example indices to save, e.g. 0,5,20")
    parser.add_argument("--tile-size", default=None, help="Optional tiled inference size, e.g. 256,512")
    parser.add_argument("--tile-overlap", default="128", help="Tile overlap/context, one int or H,W")
    return parser.parse_args()


def main() -> None:
    # 读取配置、选择设备，并创建模型。
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device)
    # 加载训练好的权重。
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    requested_indices = parse_indices(args.indices)
    input_path = Path(args.input)
    if input_path.is_dir():
        noisy, names, source_indices = read_tif_dir(input_path, requested_indices)
        print("selected", list(zip(source_indices, names)))
    else:
        data = np.load(input_path)
        noisy = data[args.key].astype(np.float32)
        names = [f"{i:03d}" for i in range(len(noisy))]
        source_indices = list(range(len(noisy)))
    # 使用百分位数归一化，和训练时保持相近的强度范围。
    scale = np.percentile(noisy, 99.9) - np.percentile(noisy, 0.1)
    offset = np.percentile(noisy, 0.1)
    norm = np.clip((noisy - offset) / max(scale, 1e-6), 0, 1).astype(np.float32)

    with torch.no_grad():
        if args.tile_size:
            tile_hw = parse_hw(args.tile_size)
            overlap_hw = parse_hw(args.tile_overlap)
            preds = [
                predict_tiled(model, image, device, tile_hw, overlap_hw)
                for image in tqdm(norm, desc="infer tiles")
            ]
            pred_norm = np.stack(preds, axis=0)
        else:
            # 分 batch 推理，避免一次性占太多显存。
            preds = []
            for i in tqdm(range(0, len(norm), args.batch_size), desc="infer"):
                batch = torch.from_numpy(norm[i : i + args.batch_size]).unsqueeze(1).to(device)
                pred = model(batch).clamp(0, 1).squeeze(1).cpu().numpy()
                preds.append(pred)
            pred_norm = np.concatenate(preds, axis=0)
    # 把归一化结果还原到原始强度范围。
    pred = pred_norm * max(scale, 1e-6) + offset

    # 保存推理结果和指定可视化图；不指定 indices 时默认保存前 8 张。
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions.npz", noisy=noisy, denoised=pred, denoised_norm=pred_norm)
    if input_path.is_dir():
        save_indices = list(range(len(noisy)))
    else:
        save_indices = requested_indices or list(range(min(8, len(noisy))))
    for local_idx in save_indices:
        if local_idx < 0 or local_idx >= len(noisy):
            print(f"skip index {local_idx}: valid range is 0-{len(noisy) - 1}")
            continue
        source_idx = source_indices[local_idx]
        save_waveform_panel(
            noisy[local_idx],
            pred[local_idx],
            out_dir / f"example_{source_idx:03d}.png",
        )
    print(f"saved predictions to {out_dir}")


if __name__ == "__main__":
    # 只有直接运行 infer.py 时才执行推理。
    main()
